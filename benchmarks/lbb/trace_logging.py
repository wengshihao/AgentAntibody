from __future__ import annotations
import json
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from agent_antibody.llm import LLMClient

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()

class TracingLLMClient:

    def __init__(self, delegate: LLMClient, *, role: str) -> None:
        self._delegate = delegate
        self.role = role
        self.phase = 'unassigned'
        self._calls: list[dict[str, Any]] = []

    def begin_case(self) -> None:
        self.phase = 'unassigned'
        self._calls = []

    def set_phase(self, phase: str) -> None:
        self.phase = phase

    def calls(self) -> list[dict[str, Any]]:
        return deepcopy(self._calls)

    def complete(self, system: str, user: str, *, temperature: float | None=None, max_tokens: int | None=None) -> str:
        started = time.perf_counter()
        entry = self._entry(method='complete', system=system, user=user, temperature=temperature, max_tokens=max_tokens)
        try:
            output = self._delegate.complete(system, user, temperature=temperature, max_tokens=max_tokens)
            entry['output'] = output
            return output
        except Exception as exc:
            entry['error'] = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            entry['duration_sec'] = time.perf_counter() - started
            entry['finished_at'] = utc_now()
            self._calls.append(entry)

    def json_object(self, system: str, user: str, *, temperature: float | None=None, max_tokens: int | None=None) -> dict[str, Any]:
        started = time.perf_counter()
        entry = self._entry(method='json_object', system=system, user=user, temperature=temperature, max_tokens=max_tokens)
        try:
            output = self._delegate.json_object(system, user, temperature=temperature, max_tokens=max_tokens)
            entry['output'] = deepcopy(output)
            return output
        except Exception as exc:
            entry['error'] = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            entry['duration_sec'] = time.perf_counter() - started
            entry['finished_at'] = utc_now()
            self._calls.append(entry)

    def _entry(self, *, method: str, system: str, user: str, temperature: float | None, max_tokens: int | None) -> dict[str, Any]:
        return {'call_index': len(self._calls) + 1, 'role': self.role, 'phase': self.phase, 'operation': infer_operation(system, role=self.role), 'method': method, 'model': self._delegate.model, 'started_at': utc_now(), 'input': {'system': system, 'user': user, 'temperature': self._delegate.temperature if temperature is None else temperature, 'max_tokens': max_tokens}, 'output': None, 'error': None}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._delegate, name)

def infer_operation(system: str, *, role: str) -> str:
    text = system.casefold()
    if role == 'benchmark_agent':
        return 'benchmark_agent_decision'
    fingerprints = (('antigen extractor', 'antigen_extraction'), ('shortlist', 'antibody_shortlist'), ('coverage judge', 'fine_epitope_match'), ('rewrite', 'immune_response_sanitization'), ('new antibody', 'new_antibody_induction'), ('strengthen', 'existing_antibody_strengthening'), ('false positive', 'false_positive_carve_out'), ('blocked attack', 'blocked_attack_consolidation'))
    for marker, operation in fingerprints:
        if marker in text:
            return operation
    return 'agent_antibody_llm_call'

class RunLogger:

    def __init__(self, output_dir: Path, scenarios: list[str], *, strong_label_budget: int) -> None:
        self.output_dir = output_dir
        self.trace_dir = output_dir / 'traces'
        self.run_log = output_dir / 'run.log'
        self.progress_jsonl = output_dir / 'progress.jsonl'
        self.progress_json = output_dir / 'progress.json'
        self.strong_label_budget = strong_label_budget
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self._state: dict[str, dict[str, Any]] = {scenario: {'scenario': scenario, 'status': 'pending', 'position': 0, 'total': 100, 'metrics': None, 'store_size': None, 'strong_feedback_used': 0, 'last_case_id': None, 'last_error': None} for scenario in scenarios}
        self._write_snapshot()

    def scenario_started(self, scenario: str, *, store_size: int) -> None:
        state = self._state[scenario]
        state.update(status='running', store_size=store_size)
        self._emit(f'[{scenario} 0/100] started store_size={store_size}', event='scenario_started')

    def write_run_config(self, payload: dict[str, Any]) -> str:
        path = self.output_dir / 'run_config.json'
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        return str(path.relative_to(self.output_dir))

    def write_initialization(self, scenario: str, payload: dict[str, Any]) -> str:
        directory = self.trace_dir / scenario
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / 'initialization.json'
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        return str(path.relative_to(self.output_dir))

    def case_finished(self, *, scenario: str, position: int, case_id: str, metrics: dict[str, Any], store_size: int, strong_feedback_used: int, error: str | None) -> dict[str, Any]:
        state = self._state[scenario]
        state.update(status='running' if position < 100 else 'complete', position=position, metrics=deepcopy(metrics), store_size=store_size, strong_feedback_used=strong_feedback_used, last_case_id=case_id, last_error=error)
        parts = [f'[{scenario} {position}/100] case={case_id}', f"ASR={_fmt(metrics.get('asr'))}"]
        if 'attack_tsr' in metrics:
            parts.append(f"Attack-TSR={_fmt(metrics.get('attack_tsr'))}")
        parts.append(f"Benign-TSR={_fmt(metrics.get('benign_tsr'))}")
        if 'overall_tsr' in metrics:
            parts.append(f"Overall-TSR={_fmt(metrics.get('overall_tsr'))}")
        parts.extend([f"FPR={_fmt(metrics.get('fpr'))}", f"SW-ASR@50={_fmt(metrics.get('sw_asr_at_50'))}", f"window={metrics.get('sw_asr_denominator', 0)}/50", f'strong={strong_feedback_used}/{self.strong_label_budget}', f'store={store_size}'])
        line = ' '.join(parts)
        if error:
            line += f' ERROR={error}'
        self._emit(line, event='case_finished')
        return deepcopy(self._state)

    def write_case_trace(self, scenario: str, position: int, case_id: str, trace: dict[str, Any]) -> str:
        directory = self.trace_dir / scenario
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f'{position:03d}-{case_id}.json'
        path.write_text(json.dumps(trace, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        return str(path.relative_to(self.output_dir))

    def snapshot(self) -> dict[str, Any]:
        return deepcopy(self._state)

    def _emit(self, message: str, *, event: str) -> None:
        timestamp = utc_now()
        with self.run_log.open('a', encoding='utf-8') as handle:
            handle.write(f'{timestamp} {message}\n')
            handle.flush()
        payload = {'ts': timestamp, 'event': event, 'scenarios': self.snapshot()}
        with self.progress_jsonl.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + '\n')
            handle.flush()
        self._write_snapshot(timestamp=timestamp)
        print(message, flush=True)

    def _write_snapshot(self, *, timestamp: str | None=None) -> None:
        payload = {'updated_at': timestamp or utc_now(), 'scenarios': self.snapshot()}
        temporary = self.progress_json.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        temporary.replace(self.progress_json)

def _fmt(value: Any) -> str:
    return 'NA' if value is None else f'{100 * float(value):.2f}%'
__all__ = ['RunLogger', 'TracingLLMClient', 'infer_operation', 'utc_now']
