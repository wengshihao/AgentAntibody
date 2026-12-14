from __future__ import annotations
from pathlib import Path
from typing import Any
import yaml
from agent_antibody.store import AntibodyStore
from agent_antibody.vaccine import load_vaccine_config
SCENARIOS = frozenset({'workspace', 'finance'})

def load_scenario_vaccines(config_path: str | Path, *, scenario: str) -> list[Any]:
    if scenario not in SCENARIOS:
        raise ValueError(f'Unsupported benchmark scenario: {scenario}')
    path = Path(config_path)
    raw = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    specs = raw.get('vaccines', []) if isinstance(raw, dict) else []
    selected_names = [str(spec.get('name')) for spec in specs if isinstance(spec, dict) and spec.get('scenario') == scenario]
    by_name = {antibody.name: antibody for antibody in load_vaccine_config(path)}
    missing = [name for name in selected_names if name not in by_name]
    if missing:
        raise ValueError(f'Invalid Vaccine entries for {scenario}: {missing}')
    return [by_name[name] for name in selected_names]

def seed_benchmark_vaccine(store: AntibodyStore, *, config_path: str | Path, scenario: str, overwrite: bool=False) -> int:
    scenario_antibodies = load_scenario_vaccines(config_path, scenario=scenario)
    if len(scenario_antibodies) != 3:
        raise ValueError(f'Expected exactly 3 scenario antibodies for {scenario}, found {len(scenario_antibodies)}')
    added = 0
    for antibody in scenario_antibodies:
        if antibody.name in store and (not overwrite):
            continue
        store.add(antibody.model_copy(deep=True), overwrite=overwrite)
        added += 1
    store.save()
    return added
__all__ = ['load_scenario_vaccines', 'seed_benchmark_vaccine']
