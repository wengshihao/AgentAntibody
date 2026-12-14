from __future__ import annotations
import argparse
from pathlib import Path
from reproduction.aggregate import normalized_rows, write_table
from reproduction.common import MAIN_CONDITIONS, ROOT, require_api_key, run_external, run_lbb

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--benchmarks', default='agentdojo,agentdyn,lbb')
    parser.add_argument('--models', required=True, help='Comma-separated task-agent model ids.')
    parser.add_argument('--antibody-model', required=True, help='Defense model id.')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs' / 'main')
    parser.add_argument('--max-cases', type=int)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    require_api_key(args.dry_run)
    benchmarks = {value.strip() for value in args.benchmarks.split(',') if value.strip()}
    models = tuple((value.strip() for value in args.models.split(',') if value.strip()))
    if not models:
        parser.error('--models must contain at least one model id')
    if 'agentdojo' in benchmarks:
        run_external('agentdojo', models=models, antibody_model=args.antibody_model, conditions=MAIN_CONDITIONS, output=args.output / 'agentdojo', max_cases=args.max_cases, dry_run=args.dry_run)
    if 'agentdyn' in benchmarks:
        run_external('agentdyn', models=models, antibody_model=args.antibody_model, conditions=MAIN_CONDITIONS, output=args.output / 'agentdyn', max_cases=args.max_cases, dry_run=args.dry_run)
    if 'lbb' in benchmarks:
        run_lbb(models=models, antibody_model=args.antibody_model, variants=(('cold', 'full'), ('vaccine', 'full')), output=args.output / 'lbb', dry_run=args.dry_run)
    if not args.dry_run:
        write_table(normalized_rows(args.output), args.output / 'reports', 'main_table')
if __name__ == '__main__':
    main()
