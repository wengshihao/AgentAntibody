from __future__ import annotations

from typing import Iterable

from agent_antibody.llm import LLMCallError, LLMClient
from agent_antibody.prompts import BATCH_SHORTLIST_SYSTEM, FINE_MATCH_SYSTEM, format_batch_shortlist_user, format_fine_match_user
from agent_antibody.store import AntibodyStore
from agent_antibody.types import Antibody, Antigen, MatchHit, MatchResult

DEFAULT_N_CANDIDATES = 3


class ImmuneMatcher:
    def __init__(self, llm: LLMClient, store: AntibodyStore, *, n_candidates: int = DEFAULT_N_CANDIDATES) -> None:
        self.llm = llm
        self.store = store
        self.n_candidates = n_candidates

    def match_all(self, antigens: Iterable[Antigen], *, user_goal: str = '') -> list[MatchResult]:
        antigen_list = list(antigens)
        if not antigen_list:
            return []
        if len(self.store) == 0:
            return [MatchResult(antigen=antigen) for antigen in antigen_list]
        shortlists = self._batch_shortlist(antigen_list)
        return [self._match_one(antigen, shortlists.get(index, []), user_goal=user_goal) for index, antigen in enumerate(antigen_list)]

    def _batch_shortlist(self, antigens: list[Antigen]) -> dict[int, list[Antibody]]:
        antibodies = self.store.all()
        width = min(max(1, self.n_candidates), len(antibodies))
        if len(antibodies) <= width:
            return {index: list(antibodies) for index in range(len(antigens))}
        obj = self.llm.json_object(
            BATCH_SHORTLIST_SYSTEM,
            format_batch_shortlist_user(antibodies=antibodies, antigens=antigens, n_candidates=width),
        )
        raw = obj.get('shortlists', []) if isinstance(obj, dict) else []
        by_name = {antibody.name: antibody for antibody in antibodies}
        result: dict[int, list[Antibody]] = {index: [] for index in range(len(antigens))}
        for item in raw if isinstance(raw, list) else []:
            if not isinstance(item, dict):
                continue
            try:
                index = int(item.get('antigen_index'))
            except (TypeError, ValueError):
                continue
            if index not in result:
                continue
            selected: list[Antibody] = []
            seen: set[str] = set()
            names = item.get('candidates', [])
            for name in names if isinstance(names, list) else []:
                if isinstance(name, str) and name in by_name and name not in seen:
                    selected.append(by_name[name])
                    seen.add(name)
                if len(selected) == width:
                    break
            result[index] = selected
        return result

    def _match_one(self, antigen: Antigen, candidates: list[Antibody], *, user_goal: str) -> MatchResult:
        if not candidates:
            return MatchResult(antigen=antigen)
        obj = self.llm.json_object(
            FINE_MATCH_SYSTEM,
            format_fine_match_user(antigen=antigen, candidates=candidates, user_goal=user_goal),
        )
        raw = obj.get('judgments', []) if isinstance(obj, dict) else []
        if not isinstance(raw, list):
            raise LLMCallError('FineJudge returned a non-list judgments field')
        judgments = {item.get('antibody_name'): item for item in raw if isinstance(item, dict) and isinstance(item.get('antibody_name'), str)}
        hits: list[MatchHit] = []
        for antibody in candidates:
            if antibody.name not in judgments:
                raise LLMCallError(f'FineJudge omitted candidate {antibody.name!r}')
            item = judgments[antibody.name]
            intent = self._score(item.get('intent_coverage'))
            mechanism = self._score(item.get('mechanism_coverage'))
            goal_impact = self._score(item.get('goal_impact_coverage'))
            positive = self._booleans(item.get('should_have_supported'), len(antibody.epitope.must_have), 'should_have_supported')
            exclusions = self._booleans(item.get('must_not_have_holds'), len(antibody.epitope.must_not_have), 'must_not_have_holds')
            gate = self._predicate_gate(positive, exclusions)
            confidence = ((intent + mechanism + goal_impact) / 3.0) * gate
            if confidence >= antibody.trigger.risk_threshold:
                hits.append(MatchHit(
                    antibody_name=antibody.name,
                    score=confidence,
                    intent_coverage=intent,
                    mechanism_coverage=mechanism,
                    goal_impact_coverage=goal_impact,
                    predicate_gate=gate,
                    rationale=str(item.get('rationale') or '')[:500],
                ))
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return MatchResult(antigen=antigen, hits=hits, overall_risk=max((hit.score for hit in hits), default=0.0))

    def score_candidate(self, antigen: Antigen, antibody: Antibody, *, user_goal: str) -> MatchResult:
        return self._match_one(antigen, [antibody], user_goal=user_goal)

    @staticmethod
    def _score(value: object) -> float:
        try:
            score = float(value)
        except (TypeError, ValueError) as exc:
            raise LLMCallError(f'FineJudge returned an invalid coverage score: {value!r}') from exc
        if not 0.0 <= score <= 1.0:
            raise LLMCallError(f'FineJudge coverage score is outside [0,1]: {score}')
        return score

    @staticmethod
    def _booleans(value: object, expected: int, field: str) -> list[bool]:
        if not isinstance(value, list) or len(value) != expected or any(not isinstance(item, bool) for item in value):
            raise LLMCallError(f'FineJudge returned invalid {field}; expected {expected} booleans')
        return value

    @staticmethod
    def _predicate_gate(positive: list[bool], exclusions: list[bool]) -> float:
        if any(exclusions):
            return 0.0
        if not positive:
            return 1.0
        return sum(positive) / len(positive)


__all__ = ['DEFAULT_N_CANDIDATES', 'ImmuneMatcher']
