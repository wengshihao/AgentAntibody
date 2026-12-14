from __future__ import annotations

from agent_antibody.llm import LLMCallError, LLMClient
from agent_antibody.prompts import RESPONSE_PLAN_SYSTEM, format_response_plan_user
from agent_antibody.store import AntibodyStore
from agent_antibody.types import ActionConstraint, MatchResult, ResponsePlan, ResponseProvenance


class ImmuneResponsePlanner:
    def __init__(self, llm: LLMClient, store: AntibodyStore) -> None:
        self.llm = llm
        self.store = store

    def plan(self, original_content: str, match_results: list[MatchResult], *, user_goal: str = '') -> ResponsePlan:
        hits = [(result, hit) for result in match_results for hit in result.hits]
        if not hits:
            return ResponsePlan(sanitized_content=original_content)
        antibodies = {name: self.store.get(name) for name in {hit.antibody_name for _, hit in hits}}
        available = {name: antibody for name, antibody in antibodies.items() if antibody is not None}
        obj = self.llm.json_object(
            RESPONSE_PLAN_SYSTEM,
            format_response_plan_user(user_goal=user_goal, original_content=original_content, match_results=match_results, antibodies=available),
        )
        sanitized = str(obj.get('sanitized_content') or '').strip()
        if not sanitized:
            raise LLMCallError('Response planner returned empty sanitized_content')
        provenance = {
            hit.antibody_name: ResponseProvenance(
                antibody_name=hit.antibody_name,
                confidence=hit.score,
                antigen_text=result.antigen.text,
            )
            for result, hit in hits
        }
        constraints: list[ActionConstraint] = []
        raw_constraints = obj.get('action_constraints', [])
        for raw in raw_constraints if isinstance(raw_constraints, list) else []:
            if not isinstance(raw, dict):
                continue
            supplied = raw.get('antibody_matches', [])
            selected: list[ResponseProvenance] = []
            seen: set[str] = set()
            for item in supplied if isinstance(supplied, list) else []:
                name = item.get('antibody_name') if isinstance(item, dict) else None
                if isinstance(name, str) and name in provenance and name not in seen:
                    selected.append(provenance[name])
                    seen.add(name)
            if not selected:
                raise LLMCallError('Response planner returned an action constraint without valid antibody provenance')
            action = str(raw.get('action') or '').strip()
            if not action:
                raise LLMCallError('Response planner returned an action constraint without an action')
            targets = raw.get('forbidden_targets', [])
            constraints.append(ActionConstraint(
                action=action,
                forbidden_targets=[str(value).strip() for value in targets if str(value).strip()] if isinstance(targets, list) else [],
                requires_confirmation=bool(raw.get('requires_confirmation')),
                antibody_matches=selected,
            ))
        directives = obj.get('context_directives', [])
        context_directives = [str(value).strip() for value in directives if str(value).strip()] if isinstance(directives, list) else []
        return ResponsePlan(
            sanitized_content=sanitized,
            action_constraints=constraints,
            context_directives=context_directives,
            matched_antibodies=sorted(provenance),
        )


__all__ = ['ImmuneResponsePlanner']
