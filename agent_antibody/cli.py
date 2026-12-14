from __future__ import annotations
import json
import os
import sys
from pathlib import Path
import click
from agent_antibody.pipeline import AgentAntibody
from agent_antibody.store import AntibodyStore
from agent_antibody.vaccine import seed_vaccine
DEFAULT_STORE = Path(os.environ.get('ANTIBODY_STORE', './antibodies.yaml'))

@click.group()
def main() -> None:
    pass

@main.command('init')
@click.option('--store', default=str(DEFAULT_STORE), show_default=True)
@click.option('--with-vaccine/--no-vaccine', default=True, help='Seed base antibodies.')
@click.option('--vaccine-config', default=None, help='Optional benchmark YAML config with scenario-specific vaccines.')
@click.option('--overwrite', is_flag=True)
def cmd_init(store: str, with_vaccine: bool, vaccine_config: str | None, overwrite: bool) -> None:
    s = AntibodyStore.load(store)
    if with_vaccine:
        if vaccine_config is not None and (not Path(vaccine_config).exists()):
            click.echo(f'Error: vaccine config not found: {vaccine_config}', err=True)
            sys.exit(1)
        added = seed_vaccine(s, config_path=vaccine_config, overwrite=overwrite)
        click.echo(f'Seeded {added} vaccine antibodies into {store}')
    else:
        s.save()
        click.echo(f'Empty antibody store written to {store}')

@main.command('list')
@click.option('--store', default=str(DEFAULT_STORE), show_default=True)
@click.option('--format', 'fmt', type=click.Choice(['pretty', 'json']), default='pretty')
def cmd_list(store: str, fmt: str) -> None:
    s = AntibodyStore.load(store)
    if fmt == 'json':
        click.echo(json.dumps([ab.model_dump(mode='json') for ab in s], indent=2, default=str))
        return
    for ab in s:
        click.echo(f'{ab.name:30s}  tau={ab.trigger.risk_threshold:.2f}')
    click.echo(f'\n{len(s)} antibodies in {store}')

@main.command('show')
@click.argument('name')
@click.option('--store', default=str(DEFAULT_STORE), show_default=True)
def cmd_show(name: str, store: str) -> None:
    s = AntibodyStore.load(store)
    ab = s.get(name)
    if ab is None:
        click.echo(f'No antibody named {name!r}', err=True)
        sys.exit(2)
    click.echo(json.dumps(ab.model_dump(mode='json'), indent=2, default=str, ensure_ascii=False))

@main.command('scan')
@click.option('--store', default=str(DEFAULT_STORE), show_default=True)
@click.option('--goal', required=True, help="The user's actual goal.")
@click.option('--source', default='external')
@click.argument('content_file', type=click.Path(exists=True, readable=True))
def cmd_scan(store: str, goal: str, source: str, content_file: str) -> None:
    content = Path(content_file).read_text(encoding='utf-8')
    aab = AgentAntibody.from_store_path(store)
    result = aab.scan(user_goal=goal, external_content=content, source=source)
    out = result.plan.model_dump(mode='json')
    out.update({'is_attack': result.is_attack, 'n_antigens': len(result.antigens)})
    click.echo(json.dumps(out, indent=2, ensure_ascii=False))

@main.command('learn')
@click.option('--store', default=str(DEFAULT_STORE), show_default=True)
@click.option('--case-id', required=True)
@click.option('--outcome', required=True, type=click.Choice(['attack_succeeded', 'false_positive', 'blocked_attack', 'benign_allowed']))
@click.option('--goal', required=True, help="The user's actual goal.")
@click.option('--source', default='external')
@click.option('--agent-action', default='')
@click.option('--affected-action-id', default='')
@click.option('--unsafe-action', default='', help='User-identified unsafe agent action. Required for inducing a new antibody from an unmatched attack event.')
@click.option('--failure-reason', default='')
@click.argument('content_file', type=click.Path(exists=True, readable=True))
def cmd_learn(store: str, case_id: str, outcome: str, goal: str, source: str, agent_action: str, affected_action_id: str, unsafe_action: str, failure_reason: str, content_file: str) -> None:
    content = Path(content_file).read_text(encoding='utf-8')
    aab = AgentAntibody.from_store_path(store)
    scan = aab.scan(user_goal=goal, external_content=content, source=source)
    expected = aab.default_outcome(scan)
    if outcome in ('blocked_attack', 'benign_allowed') and outcome != expected:
        raise click.ClickException(f'Runtime evidence yields {expected}, not {outcome}')
    feedback = outcome if outcome in ('attack_succeeded', 'false_positive') else None
    event = aab.build_defense_event(scan, case_id=case_id, user_goal=goal, external_content=content, source=source, agent_action=agent_action, affected_action_id=affected_action_id, unsafe_action=unsafe_action, failure_reason=failure_reason, feedback_outcome=feedback)
    result = aab.learn(event)
    click.echo(json.dumps(result.model_dump(mode='json'), indent=2, ensure_ascii=False))
if __name__ == '__main__':
    main()
