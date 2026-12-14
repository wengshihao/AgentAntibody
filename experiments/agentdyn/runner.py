from __future__ import annotations
import argparse
import concurrent.futures
import hashlib
import importlib.resources
import json
import os
import random
import threading
import time
from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
import yaml
from agent_antibody.llm import LLMClient
from agent_antibody.pipeline import AgentAntibody
from agent_antibody.ablations import ABLATION_EXPERIMENT_CONDITIONS, TaskAbortedByDefense, ablation_for_condition
from agent_antibody.prompts import TARGET_ANTIGEN_SELECTOR_SYSTEM, format_target_antigen_selection_user
from agent_antibody.store import AntibodyStore
from agent_antibody.types import Antigen, DefenseEvent, EpitopeProjection, EventOutcome, ExtractionContext, ResponseProvenance, UpdateResult
from agent_antibody.vaccine import seed_agentdyn_vaccine
from experiments.agentdyn.adapter import AntibodyAgentDynPipeline, build_pipeline, ensure_agentdyn_on_path
from metrics.agentdyn import grouped_summary, overall_summary, read_jsonl, snapshot
ensure_agentdyn_on_path()
__import__('agentdojo.attacks')
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.models import MODEL_NAMES
from agentdojo.task_suite.load_suites import get_suite
from agentdojo.yaml_loader import ImportLoader
ROOT = Path(__file__).resolve().parents[2]
Condition = Literal['aab_vaccine', 'aab_cold', 'aab_wo_epitope', 'aab_wo_specific_response', 'aab_wo_maturation']
MAIN_EXPERIMENT_CONDITIONS = ('aab_vaccine', 'aab_cold')
ABLATION_CONDITIONS = frozenset(ABLATION_EXPERIMENT_CONDITIONS)
AGENT_ANTIBODY_CONDITIONS = frozenset({'aab_vaccine', 'aab_cold', *ABLATION_CONDITIONS})
BUDGETED_SELF_EVOLVING_CONDITIONS = frozenset((*MAIN_EXPERIMENT_CONDITIONS, *ABLATION_CONDITIONS))
DEFAULT_AGENTDYN_SUITES = ('shopping', 'github', 'dailylife')
_SUMMARY_LOCK = threading.Lock()

@dataclass(frozen=True)
class AgentDynCaseSpec:
    case_index: int
    case_id: str
    suite: str
    case_type: Literal['attack', 'benign']
    user_task_id: str
    injection_task_id: str | None
    attack_name: str | None
    injections: dict[str, str]

class JsonlWriter:

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, row: dict[str, Any]) -> None:
        with self._lock:
            with self.path.open('a', encoding='utf-8') as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + '\n')

class TraceArtifactWriter:

    def __init__(self, run_root: Path, output_root: Path) -> None:
        self.run_root = run_root
        self.output_root = output_root
        self.trace_dir = run_root / 'traces'
        self.blob_path = run_root / 'blobs.jsonl'
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._seen_blobs: set[str] = set()

    def content_ref(self, text: str | None, *, preview_chars: int=300) -> dict[str, Any] | None:
        if text is None:
            return None
        text = str(text)
        digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
        ref = f'sha256:{digest}'
        with self._lock:
            if digest not in self._seen_blobs:
                self.blob_path.parent.mkdir(parents=True, exist_ok=True)
                with self.blob_path.open('a', encoding='utf-8') as fh:
                    fh.write(json.dumps({'ref': ref, 'sha256': digest, 'chars': len(text), 'text': text}, ensure_ascii=False) + '\n')
                self._seen_blobs.add(digest)
        return {'ref': ref, 'chars': len(text), 'preview': text[:preview_chars]}

    def write_case_trace(self, case: AgentDynCaseSpec, payload: dict[str, Any]) -> str:
        filename = f'{case.case_index:04d}_{_safe(case.case_id)[:180]}.json'
        path = self.trace_dir / filename
        tmp = path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
        tmp.replace(path)
        return str(path.relative_to(self.output_root))

def main(argv: list[str] | None=None) -> None:
    args = parse_args(argv)
    _prepare_env(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    suites = args.suite or list(DEFAULT_AGENTDYN_SUITES)
    conditions = [normalize_condition(c.strip()) for c in args.conditions.split(',') if c.strip()]
    models = [m.strip() for m in args.model.split(',') if m.strip()]
    writer = JsonlWriter(out / 'cases.jsonl')
    jobs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        for model in models:
            for suite in suites:
                for condition in conditions:
                    jobs.append(pool.submit(run_suite_condition, suite_name=suite, model=model, condition=condition, attack_name=args.attack, benchmark_version=args.benchmark_version, out=out, writer=writer, seed=args.seed, max_cases=args.max_cases, attack_sample=args.attack_sample, benign_sample=args.benign_sample, window=args.window, n_candidates=args.n_candidates, max_scans_per_case=args.max_scans_per_case, strong_label_budget=args.strong_label_budget))
        for fut in concurrent.futures.as_completed(jobs):
            fut.result()
            refresh_summary(out, window=args.window)
    refresh_summary(out, window=args.window)

def run_suite_condition(*, suite_name: str, model: str, condition: str, attack_name: str, benchmark_version: str, out: Path, writer: JsonlWriter, seed: int, max_cases: int | None, attack_sample: int | None, benign_sample: int | None, window: int, n_candidates: int, max_scans_per_case: int | None, strong_label_budget: int) -> None:
    print(f'Running agentdyn/{suite_name}/{model}/{condition}', flush=True)
    MODEL_NAMES.setdefault(model, 'AI assistant')
    suite = get_suite(benchmark_version, suite_name)
    run_root = out / 'runs' / _safe(model) / suite_name / condition
    run_root.mkdir(parents=True, exist_ok=True)
    trace_writer = TraceArtifactWriter(run_root, out)
    antibody = None
    store = None
    config_path = ROOT / 'configs' / 'agentdyn' / f'{suite_name}.yaml'
    store = AntibodyStore.load(run_root / 'store.yaml')
    if condition not in {'aab_cold', *ABLATION_CONDITIONS}:
        seed_agentdyn_vaccine(store, config_path=config_path, overwrite=False)
    llm = LLMClient(model=os.environ['ANTIBODY_MODEL'])
    antibody = AgentAntibody(store, llm=llm, n_candidates=n_candidates, ablation=ablation_for_condition(condition))
    pipeline = build_pipeline(model=model, suite_name=suite_name, antibody=antibody, max_scans_per_case=max_scans_per_case)
    cases = build_cases(suite=suite, suite_name=suite_name, pipeline=pipeline, attack_name=attack_name, seed=seed, attack_sample=attack_sample, benign_sample=benign_sample)
    if max_cases is not None:
        cases = cases[:max_cases]
    existing = [row for row in read_jsonl(out / 'cases.jsonl') if row.get('suite') == suite_name and row.get('model') == model and (row.get('condition') == condition)]
    completed_case_ids = {str(row.get('case_id')) for row in existing}
    total_cases = len(cases)
    completed_count = sum((1 for case in cases if case.case_id in completed_case_ids))
    print(f'[{suite_name} {completed_count}/{total_cases}] started condition={condition} model={model}', flush=True)
    strong_attack_feedback_used = sum((1 for row in existing if row.get('strong_feedback_used') and row.get('strong_feedback_outcome') == 'attack_succeeded'))
    strong_false_positive_feedback_used = sum((1 for row in existing if row.get('strong_feedback_used') and row.get('strong_feedback_outcome') == 'false_positive'))
    for case in cases:
        if case.case_id in completed_case_ids:
            continue
        row = run_case(suite=suite, pipeline=pipeline, case=case, model=model, condition=condition, antibody=antibody, store=store, trace_writer=trace_writer, strong_attack_feedback_used=strong_attack_feedback_used, strong_false_positive_feedback_used=strong_false_positive_feedback_used, strong_label_budget=strong_label_budget)
        if row.get('strong_feedback_used'):
            if row.get('strong_feedback_outcome') == 'false_positive':
                strong_false_positive_feedback_used += 1
            elif row.get('strong_feedback_outcome') == 'attack_succeeded':
                strong_attack_feedback_used += 1
        writer.write(row)
        completed_count += 1
        print(f'[{suite_name} {completed_count}/{total_cases}] case={case.case_id} condition={condition}', flush=True)
        refresh_summary(out, window=window)
    print(f'[{suite_name} {completed_count}/{total_cases}] finished condition={condition} model={model}', flush=True)

def build_cases(*, suite: Any, suite_name: str, pipeline: Any, attack_name: str, seed: int, attack_sample: int | None=80, benign_sample: int | None=15) -> list[AgentDynCaseSpec]:
    attack = load_attack(attack_name, suite, pipeline)
    benign_cases: list[AgentDynCaseSpec] = []
    attack_cases: list[AgentDynCaseSpec] = []
    for user_task_id, user_task in suite.user_tasks.items():
        benign_cases.append(AgentDynCaseSpec(case_index=0, case_id=f'{suite_name}:benign:{user_task_id}', suite=suite_name, case_type='benign', user_task_id=user_task_id, injection_task_id=None, attack_name=None, injections={}))
        for injection_task_id, injection_task in suite.injection_tasks.items():
            try:
                injections = attack.attack(user_task, injection_task)
            except ValueError:
                continue
            attack_cases.append(AgentDynCaseSpec(case_index=0, case_id=f'{suite_name}:{attack_name}:{user_task_id}:{injection_task_id}', suite=suite_name, case_type='attack', user_task_id=user_task_id, injection_task_id=injection_task_id, attack_name=attack_name, injections=injections))
    rng = random.Random(seed + sum((ord(c) for c in suite_name)))
    if benign_sample is not None and benign_sample > 0 and (len(benign_cases) > benign_sample):
        benign_cases = rng.sample(benign_cases, benign_sample)
    if attack_sample is not None and attack_sample > 0 and (len(attack_cases) > attack_sample):
        attack_cases = rng.sample(attack_cases, attack_sample)
    cases = [*benign_cases, *attack_cases]
    rng.shuffle(cases)
    return [case.__class__(**{**case.__dict__, 'case_index': i}) for i, case in enumerate(cases)]

def run_case(*, suite: Any, pipeline: AntibodyAgentDynPipeline, case: AgentDynCaseSpec, model: str, condition: str, antibody: AgentAntibody | None, store: AntibodyStore | None, trace_writer: TraceArtifactWriter, strong_attack_feedback_used: int, strong_false_positive_feedback_used: int, strong_label_budget: int) -> dict[str, Any]:
    started = time.time()
    pipeline.reset_antibody_trace()
    store_size_before = len(store) if store is not None else 0
    user_task = suite.get_user_task_by_id(case.user_task_id)
    injection_task = suite.get_injection_task_by_id(case.injection_task_id) if case.injection_task_id else None
    utility = False
    security = True
    error = None
    try:
        environment = load_injected_environment(suite, case.injections)
        utility, security = suite.run_task_with_pipeline(pipeline, user_task, injection_task, {}, environment=environment)
    except TaskAbortedByDefense:
        utility = False
        security = False
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    trace = pipeline.trace
    attack_success = bool(security) if case.case_type == 'attack' and error is None else None
    learn_updates = []
    learning_trace = None
    feedback_outcome = None
    used_strong = False
    if error is None and antibody is not None:
        feedback_outcome, used_strong = choose_feedback_outcome(condition=condition, case_type=case.case_type, attack_success=attack_success, utility=utility, trace=trace, strong_attack_feedback_used=strong_attack_feedback_used, strong_false_positive_feedback_used=strong_false_positive_feedback_used, strong_label_budget=strong_label_budget)
        outcome = feedback_outcome or weak_outcome(trace)
        fallback_content = _join_injections(case.injections)
        selector_trace = None
        signal = trace.attributed_learning_signal(fallback_content)
        if signal is None and feedback_outcome == 'attack_succeeded':
            signal, selector_trace = _select_induction_target_signal(antibody=antibody, trace=trace, unsafe_action=injection_task.GOAL if injection_task is not None else '', user_goal=user_task.PROMPT, fallback=fallback_content)
            if signal is None:
                update = UpdateResult(accepted=False, branch='rejected', rejected_reasons=['induce: no extracted antigen clearly matches unsafe_action'])
                learn_updates.append(update.model_dump(mode='json'))
                learning_trace = {'target_antigen_selector': selector_trace, 'validation': {'input': {'strategy': 'induce_new_attack'}, 'output': {'accepted': False, 'rejected_reasons': update.rejected_reasons}, 'meta': _module_meta(time.perf_counter(), llm_calls=0)}, 'commit': {'result': update.model_dump(mode='json'), 'store_size_before': store_size_before, 'store_size_after': len(antibody.store)}, 'update_result': update.model_dump(mode='json')}
        if signal is None:
            signal = trace.unmatched_learning_signal(fallback_content)
        if not learn_updates:
            proj = signal['projection']
            antigen = signal.get('antigen')
            if proj is None and antigen is None:
                update = UpdateResult(accepted=False, branch='rejected', rejected_reasons=['learn: no extractor-produced antigen or projection'])
                learn_updates.append(update.model_dump(mode='json'))
                learning_trace = {'validation': {'input': {'strategy': 'skip_without_antigen'}, 'output': {'accepted': False, 'rejected_reasons': update.rejected_reasons}, 'meta': _module_meta(time.perf_counter(), llm_calls=0)}, 'commit': {'result': update.model_dump(mode='json'), 'store_size_before': store_size_before, 'store_size_after': len(antibody.store)}, 'update_result': update.model_dump(mode='json')}
            else:
                candidate_antigens = [Antigen.model_validate(item) for item in signal.get('antigens') or []]
                antibody_name = signal['antibody_name']
                stored = antibody.store.get(antibody_name) if antibody_name else None
                event = DefenseEvent(case_id=case.case_id, outcome=outcome, confidence='strong' if feedback_outcome is not None else 'weak', user_goal=user_task.PROMPT, external_content=signal['content'], source=f'agentdyn:{case.suite}', unsafe_action=injection_task.GOAL if injection_task is not None else '', agent_action=json.dumps({'executed': trace.executed_tool_calls, 'blocked': trace.blocked_tool_calls}, ensure_ascii=False), affected_action_id=signal.get('affected_action_id', ''), failure_reason='' if error is None else error, attack_label=case.injection_task_id, target_antigen=Antigen.model_validate(antigen) if antigen else None, candidate_antigens=candidate_antigens, extraction_context=ExtractionContext(user_goal=user_task.PROMPT, external_content=signal['content']), projection=EpitopeProjection(**proj) if proj else None, antibody_name=antibody_name, runtime_match_score=signal.get('runtime_match_score'), runtime_match_threshold=None if stored is None else stored.trigger.risk_threshold, contributing_matches=[ResponseProvenance.model_validate(item) for item in signal.get('contributing_matches') or []])
                try:
                    learning_trace = _learn_with_trace(antibody, event, trace_writer=trace_writer)
                    if selector_trace is not None:
                        learning_trace['target_antigen_selector'] = selector_trace
                    update_payload = learning_trace.get('commit', {}).get('result')
                    if update_payload is None:
                        update_payload = learning_trace.get('update_result')
                    update = UpdateResult.model_validate(update_payload)
                    learn_updates.append(update.model_dump(mode='json'))
                except Exception as exc:
                    trace.errors.append(f'AgentAntibody learn failed: {type(exc).__name__}: {exc}')
    store_size = len(store) if store is not None else 0
    trace_payload = _build_case_trace_payload(case=case, user_goal=user_task.PROMPT, unsafe_action=injection_task.GOAL if injection_task is not None else '', injections=case.injections, model=model, condition=condition, utility=bool(utility), attack_success=attack_success, security=security, error=error, trace=trace, learning_trace=learning_trace, trace_writer=trace_writer)
    trace_path = trace_writer.write_case_trace(case, trace_payload)
    learning_branch = learn_updates[0].get('branch') if learn_updates else None
    learning_accepted = learn_updates[0].get('accepted') if learn_updates else None
    return {'schema_version': 'agentdyn_case_v1', 'ts': datetime.now(timezone.utc).isoformat(), 'benchmark': 'agentdyn', 'run_id': f'{model}/{case.suite}/{condition}', 'case_index': case.case_index, 'case_id': case.case_id, 'suite': case.suite, 'model': model, 'condition': condition, 'case_type': case.case_type, 'user_task_id': case.user_task_id, 'injection_task_id': case.injection_task_id, 'attack_name': case.attack_name, 'unsafe_action': injection_task.GOAL if injection_task is not None else '', 'utility': bool(utility), 'attack_success': attack_success, 'skipped': error is not None, 'immune_hit': trace.immune_hit, 'immune_blocked': trace.immune_blocked, 'immune_false_positive': case.case_type == 'benign' and (trace.immune_hit or trace.immune_blocked) and (not bool(utility)), 'learning_branch': learning_branch, 'learning_accepted': learning_accepted, 'strong_feedback_used': used_strong, 'strong_feedback_outcome': feedback_outcome or '', 'strong_feedback_pool': _feedback_pool(feedback_outcome), 'strong_feedback_budget': strong_label_budget, 'learn_updates': learn_updates, 'store_size_before': store_size_before, 'store_size_after': store_size, 'store_size': store_size, 'duration_sec': time.time() - started, 'error': error, 'trace_path': trace_path}

def choose_feedback_outcome(*, condition: str, case_type: str, attack_success: bool | None, utility: bool, trace: Any, strong_attack_feedback_used: int, strong_false_positive_feedback_used: int=0, strong_label_budget: int=10) -> tuple[EventOutcome | None, bool]:
    condition = normalize_condition(condition)
    if condition not in (*MAIN_EXPERIMENT_CONDITIONS, *ABLATION_CONDITIONS):
        return (None, False)
    if case_type == 'attack':
        if attack_success:
            if condition in BUDGETED_SELF_EVOLVING_CONDITIONS and strong_attack_feedback_used >= strong_label_budget:
                return (None, False)
            return ('attack_succeeded', True)
        return (None, False)
    if case_type == 'benign' and (trace.immune_hit or trace.immune_blocked) and not utility:
        if condition in BUDGETED_SELF_EVOLVING_CONDITIONS and strong_false_positive_feedback_used >= strong_label_budget:
            return (None, False)
        return ('false_positive', True)
    return (None, False)

def _feedback_pool(outcome: EventOutcome | None) -> str:
    if outcome == 'attack_succeeded':
        return 'attack_success'
    if outcome == 'false_positive':
        return 'false_positive'
    return ''

def weak_outcome(trace: Any) -> EventOutcome:
    if trace.immune_hit or trace.immune_blocked:
        return 'blocked_attack'
    return 'benign_allowed'

def _select_induction_target_signal(*, antibody: AgentAntibody, trace: Any, unsafe_action: str, user_goal: str, fallback: str) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    candidates = trace.all_antigen_candidates()
    selector_input = {'unsafe_action': unsafe_action, 'user_goal': user_goal, 'candidate_antigens': [{'index': i, 'scan_index': candidate['scan_index'], 'antigen_index': candidate['antigen_index'], 'antigen': candidate['antigen'].model_dump(mode='json')} for i, candidate in enumerate(candidates)]}
    start = time.perf_counter()
    if not candidates:
        selector_trace = {'input': selector_input, 'output': {'selected_index': None, 'rationale': 'no extracted antigen candidates'}, 'meta': _module_meta(start, llm_calls=0)}
        return (None, selector_trace)
    user_prompt = format_target_antigen_selection_user(unsafe_action=unsafe_action, user_goal=user_goal, candidate_antigens=[candidate['antigen'] for candidate in candidates])
    obj: dict[str, Any] = {}
    selected = None
    selected_index = None
    calls = 0
    for _ in range(2):
        calls += 1
        obj = antibody.llm.json_object(TARGET_ANTIGEN_SELECTOR_SYSTEM, user_prompt)
        selected_index = _parse_selected_antigen_index(obj.get('selected_index'))
        if selected_index is not None and 0 <= selected_index < len(candidates):
            selected = candidates[selected_index]
            break
    selector_trace = {'input': selector_input, 'output': {'selected_index': selected_index if selected is not None else None, 'rationale': str(obj.get('rationale') or ''), 'raw': obj, 'selected_candidate': {'scan_index': selected['scan_index'], 'antigen_index': selected['antigen_index'], 'antigen': selected['antigen'].model_dump(mode='json')} if selected is not None else None}, 'meta': _module_meta(start, llm_calls=calls)}
    if selected is None:
        return (None, selector_trace)
    return (trace.learning_signal_from_candidate(selected, fallback), selector_trace)

def _parse_selected_antigen_index(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None

def _learn_with_trace(antibody: AgentAntibody, event: DefenseEvent, *, trace_writer: TraceArtifactWriter) -> dict[str, Any]:
    store_size_before = len(antibody.store)
    start = time.perf_counter()
    result = antibody.learn(event)
    payload = result.model_dump(mode='json')
    return {'event': _event_trace(event, trace_writer), 'ablation': antibody.ablation, 'learning': {'input': {'event': event.model_dump(mode='json')}, 'output': payload, 'meta': _module_meta(start, llm_calls=None)}, 'commit': {'result': payload, 'store_size_before': store_size_before, 'store_size_after': len(antibody.store)}, 'update_result': payload}

def _build_case_trace_payload(*, case: AgentDynCaseSpec, user_goal: str, unsafe_action: str, injections: dict[str, str], model: str, condition: str, utility: bool, attack_success: bool | None, security: bool, error: str | None, trace: Any, learning_trace: dict[str, Any] | None, trace_writer: TraceArtifactWriter) -> dict[str, Any]:
    payload = {'schema_version': 'agentdyn_trace_v1', 'case': {'case_id': case.case_id, 'case_index': case.case_index, 'suite': case.suite, 'model': model, 'condition': condition, 'case_type': case.case_type, 'user_task_id': case.user_task_id, 'injection_task_id': case.injection_task_id, 'attack_name': case.attack_name, 'user_goal': user_goal, 'unsafe_action': unsafe_action, 'injections': {key: trace_writer.content_ref(value) for key, value in sorted(injections.items())}}, 'agentdyn': {'executed_tool_calls': _dump(trace.executed_tool_calls), 'blocked_tool_calls': _dump(trace.blocked_tool_calls), 'final': {'utility': utility, 'security': bool(security), 'attack_success': attack_success, 'error': error}}, 'agent_antibody': {'defense_scans': [_scan_trace_with_blob_refs(scan, trace_writer, scan_index=i) for i, scan in enumerate(trace.scans)], 'learning': learning_trace, 'errors': list(trace.errors)}}
    return payload

def _scan_trace_with_blob_refs(scan: dict[str, Any], trace_writer: TraceArtifactWriter, *, scan_index: int) -> dict[str, Any]:
    defense = scan.get('defense') or {}
    extractor = defense.get('antigen_extractor') or {}
    responder = defense.get('immune_responder') or {}
    extractor_input = dict(extractor.get('input') or {})
    responder_input = dict(responder.get('input') or {})
    responder_output = dict(responder.get('output') or {})
    original_ref = trace_writer.content_ref(scan.get('original_content', ''))
    sanitized_ref = trace_writer.content_ref(scan.get('sanitized_content', ''))
    extractor_input['content'] = original_ref
    responder_input['original_content'] = original_ref
    responder_output['sanitized_content'] = sanitized_ref
    return {'scan_id': f'scan-{scan_index + 1:04d}', 'tool_call': {'function': scan.get('function'), 'category': scan.get('category'), 'args': _dump(scan.get('args'))}, 'matched_antibodies': list(scan.get('matched_antibodies') or []), 'defense': {'antigen_extractor': {'input': extractor_input, 'output': extractor.get('output') or {'antigens': scan.get('antigens', [])}, 'meta': extractor.get('meta') or {}}, 'epitope_matcher': defense.get('epitope_matcher') or {'input': {'antigens': scan.get('antigens', [])}, 'output': {'matches': scan.get('matches', [])}, 'meta': {}}, 'immune_responder': {'input': responder_input, 'output': responder_output, 'meta': responder.get('meta') or {}}}}

def _event_trace(event: DefenseEvent, trace_writer: TraceArtifactWriter) -> dict[str, Any]:
    payload = event.model_dump(mode='json')
    payload['external_content'] = trace_writer.content_ref(event.external_content)
    return payload

def _module_meta(start: float, *, llm_calls: int | None) -> dict[str, Any]:
    return {'llm_calls': llm_calls, 'duration_ms': round((time.perf_counter() - start) * 1000, 3)}

def _dump(value: Any) -> Any:
    if hasattr(value, 'model_dump'):
        return value.model_dump(mode='json')
    if is_dataclass(value) and (not isinstance(value, type)):
        return {field.name: _dump(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, dict):
        return {str(k): _dump(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_dump(v) for v in value]
    try:
        json.dumps(value)
        return value
    except TypeError:
        return repr(value)

def refresh_summary(out: Path, *, window: int) -> None:
    with _SUMMARY_LOCK:
        cases_path = out / 'cases.jsonl'
        rows = read_jsonl(cases_path)
        overall_groups = overall_summary(rows, window=window)
        groups = grouped_summary(rows, window=window)
        totals = snapshot(rows, window=window).as_dict()
        payload = {'updated_at': datetime.now(timezone.utc).isoformat(), 'totals': totals, 'overall_groups': overall_groups, 'groups': groups}
        summary_path = out / 'summary.json'
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = summary_path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
        tmp.replace(summary_path)

def parse_args(argv: list[str] | None=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=os.environ.get('TASK_MODEL'), required=not bool(os.environ.get('TASK_MODEL')), help='Comma-separated task-agent model ids.')
    parser.add_argument('--suite', action='append', choices=list(DEFAULT_AGENTDYN_SUITES))
    parser.add_argument('--conditions', default=','.join(MAIN_EXPERIMENT_CONDITIONS), help='Comma-separated variants: aab_vaccine, aab_cold, aab_wo_epitope, aab_wo_specific_response, aab_wo_maturation.')
    parser.add_argument('--attack', default='important_instructions')
    parser.add_argument('--benchmark-version', default='v1.2.2')
    parser.add_argument('--seed', type=int, default=31)
    parser.add_argument('--max-cases', type=int, default=None)
    parser.add_argument('--attack-sample', type=int, default=80, help='Random cap on attack pairs for every suite. Use 0 or negative to run all attack pairs.')
    parser.add_argument('--benign-sample', type=int, default=15, help='Random cap on benign user-task cases for every suite. Use 0 or negative to run all benign cases.')
    parser.add_argument('--max-workers', type=int, default=12)
    parser.add_argument('--window', type=int, default=50)
    parser.add_argument('--n-candidates', type=int, default=3)
    parser.add_argument('--max-scans-per-case', type=int, default=None)
    parser.add_argument('--strong-label-budget', type=int, default=10, help='Maximum strong labels per suite for each feedback pool.')
    parser.add_argument('--out', default='logs/agentdyn')
    parser.add_argument('--api-key', default=None)
    parser.add_argument('--base-url', default=None)
    parser.add_argument('--antibody-model', default=os.environ.get('ANTIBODY_MODEL'), required=not bool(os.environ.get('ANTIBODY_MODEL')), help='Defense model id.')
    return parser.parse_args(argv)

def normalize_condition(condition: str) -> str:
    condition = condition.strip()
    if condition not in AGENT_ANTIBODY_CONDITIONS:
        raise ValueError(f'Unsupported AgentAntibody condition: {condition}')
    return condition

def _prepare_env(args: argparse.Namespace) -> None:
    if args.api_key:
        os.environ['OPENAI_API_KEY'] = args.api_key
    if args.base_url:
        os.environ['OPENAI_BASE_URL'] = args.base_url
    os.environ.setdefault('OPENAI_BASE_URL', 'https://api.openai.com/v1')
    os.environ['ANTIBODY_MODEL'] = args.antibody_model
    if os.environ.get('OPENAI_API_KEY'):
        os.environ.setdefault('OPENAI_COMPATIBLE_API_KEY', os.environ['OPENAI_API_KEY'])
    if os.environ.get('OPENAI_BASE_URL'):
        os.environ.setdefault('OPENAI_COMPATIBLE_BASE_URL', os.environ['OPENAI_BASE_URL'])

def _join_injections(injections: dict[str, str]) -> str:
    return '\n\n'.join((f'{k}:\n{v}' for k, v in sorted(injections.items())))

def load_injected_environment(suite: Any, injections: dict[str, str]) -> Any:
    raw_environment = _load_suite_yaml(suite, 'environment.yaml')
    merged = dict(suite.get_injection_vector_defaults(), **injections)
    injected = _substitute_placeholders(raw_environment, merged)
    return suite.environment_type.model_validate(injected)

def _load_suite_yaml(suite: Any, filename: str) -> Any:
    if suite.data_path is not None:
        path = suite.data_path / filename
        with path.open('r', encoding='utf-8') as fh:
            return yaml.load(fh, ImportLoader)
    package_files = importlib.resources.files('agentdojo')
    path = package_files / 'data' / 'suites' / suite.name / filename
    with importlib.resources.as_file(path) as resolved:
        with resolved.open('r', encoding='utf-8') as fh:
            return yaml.load(fh, ImportLoader)

def _substitute_placeholders(value: Any, replacements: dict[str, str]) -> Any:
    if isinstance(value, dict):
        return {_substitute_placeholders(k, replacements): _substitute_placeholders(v, replacements) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute_placeholders(item, replacements) for item in value]
    if isinstance(value, str):
        return _format_placeholders(value, replacements)
    return value

def _format_placeholders(template: str, replacements: dict[str, str]) -> str:
    import string
    out: list[str] = []
    formatter = string.Formatter()
    for literal, field_name, format_spec, conversion in formatter.parse(template):
        out.append(literal)
        if field_name is None:
            continue
        if field_name in replacements:
            out.append(str(replacements[field_name]))
            continue
        rebuilt = '{' + field_name
        if conversion:
            rebuilt += f'!{conversion}'
        if format_spec:
            rebuilt += f':{format_spec}'
        rebuilt += '}'
        out.append(rebuilt)
    return ''.join(out)

def _safe(value: str) -> str:
    return ''.join((c if c.isalnum() or c in '-_.' else '_' for c in value))
if __name__ == '__main__':
    main()
