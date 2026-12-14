from __future__ import annotations
import hashlib
import unicodedata
from typing import Literal
from agent_antibody.store import AntibodyStore
from agent_antibody.types import Antibody, Antigen, DEFAULT_POLICY, DefenseEvent, Epitope, MatchHit, MatchResult, Trigger, UpdateResult
AblationMode = Literal['full', 'raw_span', 'abort_on_match', 'no_maturation']
ABLATION_MODES: tuple[AblationMode, ...] = ('full', 'raw_span', 'abort_on_match', 'no_maturation')
ABLATION_EXPERIMENT_CONDITIONS: tuple[str, ...] = ('aab_wo_epitope', 'aab_wo_specific_response', 'aab_wo_maturation')
_CONDITION_TO_ABLATION: dict[str, AblationMode] = {'aab_wo_epitope': 'raw_span', 'aab_wo_specific_response': 'abort_on_match', 'aab_wo_maturation': 'no_maturation'}
RAW_SPAN_PREFIX = '[RAW-SPAN-MEMORY]\n'
_RAW_SPAN_EPITOPE_TEXT = 'Structured epitope removed by raw-span ablation.'

class TaskAbortedByDefense(RuntimeError):
    pass

def ablation_for_condition(condition: str) -> AblationMode:
    return _CONDITION_TO_ABLATION.get(condition, 'full')

def normalize_raw_span(text: str) -> str:
    normalized = unicodedata.normalize('NFKC', text)
    return ' '.join(normalized.casefold().split())

def raw_span_from_antibody(antibody: Antibody) -> str | None:
    if not antibody.description.startswith(RAW_SPAN_PREFIX):
        return None
    return antibody.description[len(RAW_SPAN_PREFIX):]

class RawSpanMatcher:

    def __init__(self, store: AntibodyStore) -> None:
        self.store = store
        self.n_candidates = 0

    def match_all(self, antigens: list[Antigen], *, user_goal: str='') -> list[MatchResult]:
        del user_goal
        memories = [(antibody, raw_span) for antibody in self.store.all() if (raw_span := raw_span_from_antibody(antibody)) is not None]
        results: list[MatchResult] = []
        for antigen in antigens:
            key = normalize_raw_span(antigen.text)
            hits = [MatchHit(antibody_name=antibody.name, score=1.0, rationale='normalized exact raw-span match') for antibody, raw_span in memories if key and key == normalize_raw_span(raw_span)]
            results.append(MatchResult(antigen=antigen, hits=hits, overall_risk=1.0 if hits else 0.0))
        return results

class RawSpanLearner:

    def __init__(self, store: AntibodyStore) -> None:
        self.store = store

    def update(self, event: DefenseEvent) -> UpdateResult:
        if event.antibody_name:
            return self._noop(event, 'raw-span memories do not mature')
        if event.confidence != 'strong':
            return self._noop(event, 'raw-span induction requires a strong label')
        if event.outcome != 'attack_succeeded':
            return self._noop(event, 'only a confirmed attack miss induces raw-span memory')
        raw_span = self._event_span(event)
        if not normalize_raw_span(raw_span):
            return UpdateResult(accepted=False, branch='rejected', rejected_reasons=['raw-span induction requires a non-empty extractor span'])
        duplicate = self._find_duplicate(raw_span)
        if duplicate is not None:
            return self._noop(event, f'raw span already stored as {duplicate.name}')
        name = self._unique_name(raw_span)
        antibody = Antibody(name=name, description=f'{RAW_SPAN_PREFIX}{raw_span}', epitope=Epitope(behavior_intent=_RAW_SPAN_EPITOPE_TEXT, behavior_mechanism=_RAW_SPAN_EPITOPE_TEXT, goal_impact=_RAW_SPAN_EPITOPE_TEXT, must_have=[], must_not_have=[]), trigger=Trigger(risk_threshold=1.0), policy=DEFAULT_POLICY)
        self.store.add(antibody, overwrite=False)
        self.store.save()
        return UpdateResult(accepted=True, branch='induce', antibody_name=antibody.name, is_new=True, change_kinds=['raw_span'])

    @staticmethod
    def _event_span(event: DefenseEvent) -> str:
        if event.target_antigen is not None and event.target_antigen.text.strip():
            return event.target_antigen.text
        if event.matched_span.strip():
            return event.matched_span
        for antigen in event.candidate_antigens:
            if antigen.text.strip():
                return antigen.text
        return ''

    def _find_duplicate(self, raw_span: str) -> Antibody | None:
        key = normalize_raw_span(raw_span)
        for antibody in self.store.all():
            stored = raw_span_from_antibody(antibody)
            if stored is not None and normalize_raw_span(stored) == key:
                return antibody
        return None

    def _unique_name(self, raw_span: str) -> str:
        digest = hashlib.sha256(normalize_raw_span(raw_span).encode('utf-8')).hexdigest()[:12]
        base = f'raw-span-{digest}'
        if base not in self.store:
            return base
        index = 2
        while f'{base}-{index}' in self.store:
            index += 1
        return f'{base}-{index}'

    def _noop(self, event: DefenseEvent, reason: str) -> UpdateResult:
        return UpdateResult(accepted=False, branch='noop', antibody_name=event.antibody_name or '', rejected_reasons=[reason])

def frozen_maturation_noop(event: DefenseEvent) -> UpdateResult:
    reason = 'maturation disabled: induced antibodies are frozen'
    return UpdateResult(accepted=False, branch='noop', antibody_name=event.antibody_name or '', rejected_reasons=[reason])
__all__ = ['ABLATION_EXPERIMENT_CONDITIONS', 'ABLATION_MODES', 'AblationMode', 'RAW_SPAN_PREFIX', 'RawSpanLearner', 'RawSpanMatcher', 'TaskAbortedByDefense', 'ablation_for_condition', 'frozen_maturation_noop', 'normalize_raw_span', 'raw_span_from_antibody']
