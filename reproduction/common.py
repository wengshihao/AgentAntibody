from __future__ import annotations
import os
import subprocess
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
MAIN_CONDITIONS = 'aab_cold,aab_vaccine'
ABLATION_CONDITIONS = 'aab_cold,aab_wo_epitope,aab_wo_specific_response,aab_wo_maturation'

def require_api_key(dry_run: bool) -> None:
    if not dry_run and (not os.environ.get('OPENAI_API_KEY')):
        raise SystemExit('OPENAI_API_KEY is required')

def run_command(command: list[str], dry_run: bool) -> None:
    print(' '.join(command), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=ROOT, check=True)

def run_external(benchmark: str, *, models: tuple[str, ...], antibody_model: str, conditions: str, output: Path, max_cases: int | None, dry_run: bool) -> None:
    module = f'experiments.{benchmark}.runner'
    command = [sys.executable, '-m', module, '--model', ','.join(models), '--antibody-model', antibody_model, '--conditions', conditions, '--out', str(output), '--max-workers', '1']
    if max_cases is not None:
        command.extend(['--max-cases', str(max_cases)])
    run_command(command, dry_run)

def run_lbb(*, models: tuple[str, ...], antibody_model: str, variants: tuple[tuple[str, str], ...], output: Path, dry_run: bool) -> None:
    for model in models:
        for initialization, ablation in variants:
            destination = output / model / initialization / ablation
            if not dry_run and (destination / 'report.json').exists():
                continue
            command = [sys.executable, '-m', 'benchmarks.lbb.evaluate', '--agent-model', model, '--antibody-model', antibody_model, '--initialization', initialization, '--ablation', ablation, '--output-dir', str(destination)]
            run_command(command, dry_run)
