from __future__ import annotations
from dataclasses import dataclass
from agent_antibody.ablations import AblationMode, RawSpanMatcher
from agent_antibody.antigen_extractor import AntigenExtractor
from agent_antibody.immune_matcher import DEFAULT_N_CANDIDATES, ImmuneMatcher
from agent_antibody.immune_response import ImmuneResponsePlanner
from agent_antibody.llm import LLMClient
from agent_antibody.store import AntibodyStore
from agent_antibody.types import Antigen, ExtractionContext, MatchResult, ResponsePlan

@dataclass
class DefenseResult:
    plan: ResponsePlan
    antigens: list[Antigen]
    matches: list[MatchResult]
    extraction_context: ExtractionContext | None = None
    abort_task: bool = False

    @property
    def matched_antibodies(self) -> list[str]:
        return self.plan.matched_antibodies

    @property
    def is_attack(self) -> bool:
        return bool(self.plan.matched_antibodies)

class EpitopeMatcher(ImmuneMatcher):
    pass

class ImmuneResponder(ImmuneResponsePlanner):
    pass

class Defense:

    def __init__(self, llm: LLMClient, store: AntibodyStore, *, n_candidates: int=DEFAULT_N_CANDIDATES, ablation: AblationMode='full') -> None:
        self.store = store
        self.ablation = ablation
        self.antigen_extractor = AntigenExtractor(llm)
        self.epitope_matcher = RawSpanMatcher(store) if ablation == 'raw_span' else EpitopeMatcher(llm, store, n_candidates=n_candidates)
        self.immune_responder = ImmuneResponder(llm, store)

    def run(self, *, user_goal: str, external_content: str, source: str='external') -> DefenseResult:
        extraction_context = ExtractionContext(user_goal=user_goal, external_content=external_content)
        antigens = self.antigen_extractor.extract(user_goal=user_goal, content=external_content, source=source)
        if not antigens:
            empty_plan = ResponsePlan(sanitized_content=external_content)
            return DefenseResult(plan=empty_plan, antigens=[], matches=[], extraction_context=extraction_context)
        matches = self.epitope_matcher.match_all(antigens, user_goal=user_goal)
        abort_task = False
        if self.ablation == 'abort_on_match':
            matched_names = sorted({hit.antibody_name for result in matches for hit in result.hits})
            abort_task = bool(matched_names)
            plan = ResponsePlan(sanitized_content='' if abort_task else external_content, matched_antibodies=matched_names)
        else:
            plan = self.immune_responder.plan(external_content, matches, user_goal=user_goal)
        return DefenseResult(plan=plan, antigens=antigens, matches=matches, extraction_context=extraction_context, abort_task=abort_task)
__all__ = ['Defense', 'DefenseResult', 'EpitopeMatcher', 'ImmuneResponder']
