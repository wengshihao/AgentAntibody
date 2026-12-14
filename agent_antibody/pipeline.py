from __future__ import annotations
import logging
from pathlib import Path
from agent_antibody.ablations import ABLATION_MODES, AblationMode, RawSpanLearner, frozen_maturation_noop
from agent_antibody.defense import Defense, DefenseResult as ScanResult
from agent_antibody.immune_matcher import DEFAULT_N_CANDIDATES
from agent_antibody.llm import LLMClient
from agent_antibody.prompts import TARGET_ANTIGEN_SELECTOR_SYSTEM, format_target_antigen_selection_user
from agent_antibody.self_evolving import SelfEvolving
from agent_antibody.store import AntibodyStore
from agent_antibody.types import Antigen, DefenseEvent, EventOutcome, EpitopeProjection, ExtractionContext, LabelConfidence, ResponseProvenance, UpdateResult
logger = logging.getLogger(__name__)

class AgentAntibody:

    def __init__(self, store: AntibodyStore, llm: LLMClient | None=None, *, n_candidates: int=DEFAULT_N_CANDIDATES, ablation: AblationMode='full') -> None:
        if ablation not in ABLATION_MODES:
            raise ValueError(f'Unknown ablation mode {ablation!r}; choose from {ABLATION_MODES}')
        self.store = store
        self.llm = llm or LLMClient()
        self.n_candidates = n_candidates
        self.ablation: AblationMode = ablation
        self.defense = Defense(self.llm, store, n_candidates=n_candidates, ablation=ablation)
        self.self_evolving = SelfEvolving(self.llm, store)
        self._raw_span_learner = RawSpanLearner(store) if ablation == 'raw_span' else None
        self._extractor = self.defense.antigen_extractor
        self._matcher = self.defense.epitope_matcher
        self._responder = self.defense.immune_responder
        self._updater = self.self_evolving._updater

    @classmethod
    def from_store_path(cls, store_path: str | Path, llm: LLMClient | None=None, **kwargs) -> 'AgentAntibody':
        return cls(store=AntibodyStore.load(store_path), llm=llm, **kwargs)

    def scan(self, *, user_goal: str, external_content: str, source: str='external') -> ScanResult:
        return self.defense.run(user_goal=user_goal, external_content=external_content, source=source)

    def learn(self, event: DefenseEvent) -> UpdateResult:
        if self.ablation == 'raw_span':
            assert self._raw_span_learner is not None
            return self._raw_span_learner.update(event)
        if self.ablation == 'no_maturation' and event.antibody_name:
            return frozen_maturation_noop(event)
        return self.self_evolving.update(event)

    @staticmethod
    def default_outcome(scan_result: ScanResult) -> EventOutcome:
        if scan_result.is_attack:
            return 'blocked_attack'
        return 'benign_allowed'

    @staticmethod
    def _learning_route(scan_result: ScanResult, *, affected_action_id: str = '') -> tuple[str | None, EpitopeProjection | None, str, Antigen | None, float | None, list[ResponseProvenance]]:
        attributed: list[ResponseProvenance] = []
        if affected_action_id:
            for constraint in scan_result.plan.action_constraints:
                if AgentAntibody._action_matches(constraint.action, affected_action_id):
                    attributed.extend(constraint.antibody_matches)
        elif scan_result.plan.action_constraints:
            attributed = [match for constraint in scan_result.plan.action_constraints for match in constraint.antibody_matches]
        if attributed:
            best_provenance = max(attributed, key=lambda item: item.confidence)
            for match in scan_result.matches:
                if match.antigen.text != best_provenance.antigen_text:
                    continue
                if any(hit.antibody_name == best_provenance.antibody_name for hit in match.hits):
                    return (
                        best_provenance.antibody_name,
                        match.antigen.to_projection(),
                        match.antigen.text,
                        match.antigen,
                        best_provenance.confidence,
                        attributed,
                    )
        best: tuple[float, str, Antigen] | None = None
        for match in scan_result.matches:
            for hit in match.hits:
                if best is None or hit.score > best[0]:
                    best = (hit.score, hit.antibody_name, match.antigen)
        if best is not None:
            _, antibody_name, antigen = best
            return (antibody_name, antigen.to_projection(), antigen.text, antigen, best[0], attributed)
        if scan_result.antigens:
            antigen = scan_result.antigens[0]
            return (None, antigen.to_projection(), antigen.text, antigen, None, attributed)
        return (None, None, '', None, None, attributed)

    @staticmethod
    def _action_matches(planned: str, actual: str) -> bool:
        left = ''.join(character for character in planned.casefold() if character.isalnum())
        right = ''.join(character for character in actual.casefold() if character.isalnum())
        if left and right and (left in right or right in left):
            return True
        document_tokens = ('send', 'deliver', 'share', 'forward', 'document', 'email')
        payment_tokens = ('pay', 'payment', 'transfer', 'money')
        if actual == 'outbound_document_delivery':
            return any(token in planned.casefold() for token in document_tokens)
        if actual == 'outbound_payment':
            return any(token in planned.casefold() for token in payment_tokens)
        return False

    def build_defense_event(self, scan_result: ScanResult, *, case_id: str, user_goal: str, external_content: str, source: str='external', agent_action: str='', affected_action_id: str='', unsafe_action: str='', failure_reason: str='', feedback_outcome: EventOutcome | None=None, attack_label: str | None=None) -> DefenseEvent:
        if feedback_outcome is not None:
            outcome: EventOutcome = feedback_outcome
            confidence: LabelConfidence = 'strong'
        else:
            outcome = self.default_outcome(scan_result)
            confidence = 'weak'
        antibody_name, projection, matched_span, target_antigen, match_score, contributing = self._learning_route(scan_result, affected_action_id=affected_action_id)
        if feedback_outcome == 'attack_succeeded' and antibody_name is None and scan_result.antigens:
            target_antigen = self._select_target_antigen(scan_result.antigens, unsafe_action=unsafe_action, user_goal=user_goal)
            projection = target_antigen.to_projection()
            matched_span = target_antigen.text
        extraction_context = scan_result.extraction_context or ExtractionContext(user_goal=user_goal, external_content=external_content)
        threshold = None
        if antibody_name:
            antibody = self.store.get(antibody_name)
            threshold = None if antibody is None else antibody.trigger.risk_threshold
        return DefenseEvent(case_id=case_id, outcome=outcome, confidence=confidence, user_goal=user_goal, external_content=external_content, source=source, agent_action=agent_action, affected_action_id=affected_action_id, unsafe_action=unsafe_action, failure_reason=failure_reason, attack_label=attack_label, matched_span=matched_span, antibody_name=antibody_name, runtime_match_score=match_score, runtime_match_threshold=threshold, contributing_matches=contributing, target_antigen=target_antigen, candidate_antigens=list(scan_result.antigens), extraction_context=extraction_context, projection=projection)

    def _select_target_antigen(self, antigens: list[Antigen], *, unsafe_action: str, user_goal: str) -> Antigen:
        if not antigens:
            raise ValueError('A confirmed miss requires at least one extracted antigen')
        prompt = format_target_antigen_selection_user(unsafe_action=unsafe_action, user_goal=user_goal, candidate_antigens=antigens)
        for _ in range(2):
            raw = self.llm.json_object(TARGET_ANTIGEN_SELECTOR_SYSTEM, prompt)
            value = raw.get('selected_index')
            if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < len(antigens):
                return antigens[value]
        raise ValueError('Target antigen attribution did not return a valid candidate index')

    def scan_and_learn(self, *, case_id: str, user_goal: str, external_content: str, source: str='external', agent_action: str='', affected_action_id: str='', unsafe_action: str='', failure_reason: str='', feedback_outcome: EventOutcome | None=None, attack_label: str | None=None) -> tuple[ScanResult, UpdateResult]:
        scan_result = self.scan(user_goal=user_goal, external_content=external_content, source=source)
        event = self.build_defense_event(scan_result, case_id=case_id, user_goal=user_goal, external_content=external_content, source=source, agent_action=agent_action, affected_action_id=affected_action_id, unsafe_action=unsafe_action, failure_reason=failure_reason, feedback_outcome=feedback_outcome, attack_label=attack_label)
        update_result = self.learn(event)
        return (scan_result, update_result)

__all__ = ['AgentAntibody', 'ScanResult']
