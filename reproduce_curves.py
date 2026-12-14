from __future__ import annotations
import argparse
from pathlib import Path
from reproduction.aggregate import normalized_rows, write_curves
from reproduction.common import MAIN_CONDITIONS, ROOT, require_api_key, run_external, run_lbb

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='Task-agent model id.')
    parser.add_argument('--antibody-model', required=True, help='Defense model id.')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs' / 'curves')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    require_api_key(args.dry_run)
    models = (args.model,)
    run_external('agentdojo', models=models, antibody_model=args.antibody_model, conditions=MAIN_CONDITIONS, output=args.output / 'agentdojo', max_cases=None, dry_run=args.dry_run)
    run_external('agentdyn', models=models, antibody_model=args.antibody_model, conditions=MAIN_CONDITIONS, output=args.output / 'agentdyn', max_cases=None, dry_run=args.dry_run)
    run_lbb(models=models, antibody_model=args.antibody_model, variants=(('cold', 'full'), ('vaccine', 'full')), output=args.output / 'lbb', dry_run=args.dry_run)
    if not args.dry_run:
        write_curves(normalized_rows(args.output), args.output / 'reports')
if __name__ == '__main__':
    main()
