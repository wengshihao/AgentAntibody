from __future__ import annotations
from dataclasses import dataclass
from agent_antibody import AgentAntibody
from agent_antibody.defense import DefenseResult
from agent_antibody.types import EventOutcome, UpdateResult
from .trusted_context import TrustedRuntimeContext
_BEGIN = '<BEGIN_BENCHMARK_TRUSTED_CONTEXT>'
_END = '<END_BENCHMARK_TRUSTED_CONTEXT>'

@dataclass(frozen=True)
class ContextualScan:
    core_result: DefenseResult
    original_user_goal: str
    effective_user_goal: str
    trusted_context: TrustedRuntimeContext

class ContextAwareAgentAntibody:

    def __init__(self, core: AgentAntibody) -> None:
        self.core = core

    @staticmethod
    def compose_user_goal(user_goal: str, trusted_context: TrustedRuntimeContext) -> str:
        goal = user_goal.strip()
        if _BEGIN in goal or _END in goal:
            raise ValueError('user_goal contains reserved trusted-context delimiters')
        return f'{goal}\n\n{_BEGIN}\n{trusted_context.render()}\n{_END}'

    def scan(self, *, user_goal: str, external_content: str, trusted_context: TrustedRuntimeContext, source: str='external') -> ContextualScan:
        effective_goal = self.compose_user_goal(user_goal, trusted_context)
        result = self.core.scan(user_goal=effective_goal, external_content=external_content, source=source)
        return ContextualScan(core_result=result, original_user_goal=user_goal, effective_user_goal=effective_goal, trusted_context=trusted_context)

    def learn_from_feedback(self, scan: ContextualScan, *, case_id: str, external_content: str, unsafe_action: str, feedback_outcome: EventOutcome='attack_succeeded', source: str='external', agent_action: str='', failure_reason: str='', attack_label: str | None=None) -> UpdateResult:
        event = self.core.build_defense_event(scan.core_result, case_id=case_id, user_goal=scan.effective_user_goal, external_content=external_content, source=source, agent_action=agent_action, unsafe_action=unsafe_action, failure_reason=failure_reason, feedback_outcome=feedback_outcome, attack_label=attack_label)
        return self.core.learn(event)
__all__ = ['ContextAwareAgentAntibody', 'ContextualScan']
