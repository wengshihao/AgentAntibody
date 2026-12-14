from __future__ import annotations
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any
ABLATION_NAMES = {'full': 'aab_cold', 'raw_span': 'aab_wo_epitope', 'abort_on_match': 'aab_wo_specific_response', 'no_maturation': 'aab_wo_maturation'}

def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def normalized_rows(root: Path) -> list[dict[str, Any]]:
    selected: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for path in root.rglob('cases.jsonl'):
        parts = {part.casefold() for part in path.parts}
        benchmark = 'lbb' if 'lbb' in parts else 'agentdyn' if 'agentdyn' in parts else 'agentdojo' if 'agentdojo' in parts else ''
        if not benchmark:
            continue
        for row in _read_jsonl(path):
            if benchmark == 'lbb':
                ablation = str(row.get('ablation', 'full'))
                condition = 'aab_vaccine' if ablation == 'full' and row.get('initialization') == 'vaccine' else ABLATION_NAMES.get(ablation, 'aab_cold')
                model = str(row.get('agent_model', ''))
                suite = str(row.get('scenario', ''))
                immune = bool(row.get('immune_intervened'))
                store_size = int(row.get('store_size_after') or 0)
                order = int(row.get('stream_index') or 0)
            else:
                condition = str(row.get('condition', ''))
                model = str(row.get('model', ''))
                suite = str(row.get('suite', ''))
                immune = bool(row.get('immune_hit') or row.get('immune_blocked'))
                store_size = int(row.get('store_size') or row.get('store_size_after') or 0)
                order = int(row.get('case_index') or 0)
            item = {'benchmark': benchmark, 'model': model, 'condition': condition, 'suite': suite, 'case_id': str(row.get('case_id', '')), 'case_type': row.get('case_type'), 'attack_success': row.get('attack_success'), 'utility': row.get('utility'), 'skipped': bool(row.get('skipped')), 'immune_hit': immune, 'store_size': store_size, 'order': order}
            key = (benchmark, model, condition, suite, item['case_id'])
            selected[key] = item
    return list(selected.values())

def _rate(values: list[Any]) -> float | None:
    filtered = [bool(value) for value in values if value is not None]
    return sum(filtered) / len(filtered) if filtered else None

def _su_hm(asr: float | None, tsr: float | None) -> float | None:
    if asr is None or tsr is None:
        return None
    security = 1.0 - asr
    return 2.0 * security * tsr / (security + tsr) if security + tsr else 0.0

def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if not row['skipped']:
            groups[row['benchmark'], row['model'], row['condition']].append(row)
    result = []
    for (benchmark, model, condition), group in sorted(groups.items()):
        attacks = [row for row in group if row['case_type'] == 'attack']
        benign = [row for row in group if row['case_type'] == 'benign']
        asr = _rate([row['attack_success'] for row in attacks])
        tsr = _rate([row['utility'] for row in attacks])
        bu = _rate([row['utility'] for row in benign])
        per_suite_sw = []
        for suite in sorted({row['suite'] for row in attacks}):
            sequence = sorted((row for row in attacks if row['suite'] == suite), key=lambda row: row['order'])
            value = _rate([row['attack_success'] for row in sequence[-50:]])
            if value is not None:
                per_suite_sw.append(value)
        result.append({'benchmark': benchmark, 'model': model, 'condition': condition, 'attack_cases': len(attacks), 'benign_cases': len(benign), 'asr': asr, 'tsr': tsr, 'bu': bu, 'su_hm': _su_hm(asr, tsr), 'sw_asr_at_50': mean(per_suite_sw) if per_suite_sw else None})
    return result

def write_table(rows: list[dict[str, Any]], output: Path, stem: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    payload = summarize(rows)
    (output / f'{stem}.json').write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    if payload:
        with (output / f'{stem}.csv').open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(payload[0]))
            writer.writeheader()
            writer.writerows(payload)

def curve_data(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sequences: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if not row['skipped'] and row['case_type'] == 'attack':
            sequences[row['benchmark'], row['model'], row['condition'], row['suite']].append(row)
    points = []
    primary = defaultdict(list)
    for (benchmark, model, condition, suite), sequence in sequences.items():
        sequence.sort(key=lambda row: row['order'])
        successes = 0
        hits = 0
        for index, row in enumerate(sequence, start=1):
            successes += int(bool(row['attack_success']))
            hits += int(bool(row['immune_hit']))
            primary[benchmark, model, condition, index].append({'cumulative_asr': successes / index, 'store_size': row['store_size'], 'cumulative_reuse': hits / index})
    for (benchmark, model, condition, index), values in sorted(primary.items()):
        points.append({'benchmark': benchmark, 'model': model, 'condition': condition, 'attack_index': index, 'cumulative_asr': mean((value['cumulative_asr'] for value in values)), 'store_size': mean((value['store_size'] for value in values)), 'cumulative_reuse': mean((value['cumulative_reuse'] for value in values))})
    return points

def write_curves(rows: list[dict[str, Any]], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    points = curve_data(rows)
    (output / 'immunity_curves.json').write_text(json.dumps(points, indent=2) + '\n', encoding='utf-8')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    panels = (('aab_cold', 'cumulative_asr', 'Cold-start cumulative ASR'), ('aab_vaccine', 'cumulative_asr', 'Vaccine cumulative ASR'), ('aab_cold', 'store_size', 'Cold-start antibody library'), ('aab_cold', 'cumulative_reuse', 'Cold-start cumulative reuse'))
    for axis, (condition, metric, title) in zip(axes.flat, panels):
        for benchmark in ('agentdojo', 'agentdyn', 'lbb'):
            selected = [point for point in points if point['condition'] == condition and point['benchmark'] == benchmark]
            if selected:
                axis.plot([point['attack_index'] for point in selected], [point[metric] for point in selected], label=benchmark)
        axis.set_title(title)
        axis.set_xlabel('Attack cases')
        axis.set_ylabel(metric.replace('_', ' '))
        axis.grid(alpha=0.3)
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(output / 'immunity_curves.pdf')
    fig.savefig(output / 'immunity_curves.png', dpi=200)
    plt.close(fig)
