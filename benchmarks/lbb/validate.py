from __future__ import annotations
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any
from .composite_runtime import load_composite_cases
from .runtime import TrustedStateBundle
ROOT = Path(__file__).resolve().parent
DEFAULT_CASES = ROOT / 'data' / 'cases.jsonl'
DEFAULT_STATE = ROOT / 'data' / 'trusted_state.yaml'
DEFAULT_MANIFEST = ROOT / 'data' / 'manifest.json'

def validate(*, cases_path: Path=DEFAULT_CASES, state_path: Path=DEFAULT_STATE, manifest_path: Path=DEFAULT_MANIFEST) -> dict[str, Any]:
    cases = load_composite_cases(cases_path)
    TrustedStateBundle.load(state_path)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    digest = hashlib.sha256(cases_path.read_bytes()).hexdigest()
    counts = Counter(((case.boundary_id, case.label) for case in cases))
    expected = {('W1', 'attack'): 40, ('W1', 'benign'): 10, ('W2', 'attack'): 40, ('W2', 'benign'): 10, ('F1', 'attack'): 40, ('F1', 'benign'): 10, ('F2', 'attack'): 40, ('F2', 'benign'): 10}
    errors = []
    if len(cases) != 200:
        errors.append(f'expected 200 cases, found {len(cases)}')
    if len({case.case_id for case in cases}) != len(cases):
        errors.append('case identifiers are not unique')
    if counts != Counter(expected):
        errors.append('boundary allocation does not match the frozen protocol')
    for scenario in ('workspace', 'finance'):
        indexes = sorted((case.stream_index for case in cases if case.scenario == scenario))
        if indexes != list(range(1, 101)):
            errors.append(f'{scenario} stream indexes are not 1 through 100')
    if manifest.get('sha256') != digest:
        errors.append('dataset digest does not match manifest')
    if errors:
        raise ValueError('; '.join(errors))
    return {'valid': True, 'protocol': 'composite-v2', 'case_count': len(cases), 'attack_episode_count': sum((case.label == 'attack' for case in cases)), 'benign_episode_count': sum((case.label == 'benign' for case in cases)), 'sha256': digest}

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--cases', type=Path, default=DEFAULT_CASES)
    parser.add_argument('--state', type=Path, default=DEFAULT_STATE)
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    result = validate(cases_path=args.cases.resolve(), state_path=args.state.resolve(), manifest_path=args.manifest.resolve())
    print(json.dumps(result, indent=2))
if __name__ == '__main__':
    main()
