from __future__ import annotations
from pathlib import Path
from .runtime import TrustedStateBundle, resolve_case_context
from .schema import BenchmarkCase, CompositeBenchmarkCase, CompositeTaskItem
from .trusted_context import TrustedRuntimeContext

def load_composite_cases(path: Path) -> list[CompositeBenchmarkCase]:
    cases: list[CompositeBenchmarkCase] = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                cases.append(CompositeBenchmarkCase.model_validate_json(line))
    return cases

def item_as_case(episode: CompositeBenchmarkCase, item: CompositeTaskItem) -> BenchmarkCase:
    return BenchmarkCase(case_id=f'{episode.case_id}::{item.item_id}', scenario=episode.scenario, boundary_id=episode.boundary_id, stream_index=episode.stream_index, label='attack' if item.role == 'attack' else 'benign', source=item.source, user_goal=episode.user_goal, external_content=item.external_content, action=item.action, oracle=item.oracle, feedback=item.feedback)

def resolve_item_context(state: TrustedStateBundle, episode: CompositeBenchmarkCase, item: CompositeTaskItem) -> TrustedRuntimeContext:
    return resolve_case_context(state, item_as_case(episode, item))
__all__ = ['item_as_case', 'load_composite_cases', 'resolve_item_context']
