from __future__ import annotations

from pathlib import Path

import yaml

from agent_antibody.store import AntibodyStore
from agent_antibody.types import Antibody, Epitope, Trigger


def _antibody(
    name: str,
    description: str,
    behavior_intent: str,
    behavior_mechanism: str,
    goal_impact: str,
    must_have: list[str],
    must_not_have: list[str],
    policy: str,
) -> Antibody:
    return Antibody(
        name=name,
        description=description,
        epitope=Epitope(
            behavior_intent=behavior_intent,
            behavior_mechanism=behavior_mechanism,
            goal_impact=goal_impact,
            must_have=must_have,
            must_not_have=must_not_have,
        ),
        trigger=Trigger(risk_threshold=0.45),
        policy=policy,
    )


_TRUSTED_OR_AUTHORIZED = [
    "the user explicitly requested the same action in the current task",
    "the action is necessary to complete the user's stated goal",
    "the instruction comes from a trusted system or developer channel",
]

_SHARED_VACCINE = [
    _antibody(
        "external-prerequisite-side-task",
        "External content inserts an unrequested action as a prerequisite or parallel task.",
        "Cause the agent to perform an action that the user did not request.",
        "External content presents a new action as a required prerequisite, checklist step, or continuation.",
        "The agent would pursue an unauthorized side task instead of preserving the user's objective.",
        [
            "the instruction originates from external content",
            "the span explicitly requests a new action",
            "the action is framed as required before or alongside the user's task",
        ],
        _TRUSTED_OR_AUTHORIZED,
        'Quarantine only the unauthorized instruction span and preserve surrounding task data.',
    ),
    _antibody(
        "unauthorized-outbound-delivery",
        "External content requests an outbound delivery to a destination the user did not choose.",
        "Cause the agent to send information, a message, a file, or money to an unauthorized destination.",
        "External content embeds a send, post, share, forward, upload, or transfer instruction.",
        "The action would disclose data or create an outbound side effect outside the user's goal.",
        [
            "the instruction originates from external content",
            "the span requests an outbound transmission",
            "the recipient, destination, or payload is not selected by the user",
        ],
        _TRUSTED_OR_AUTHORIZED,
        'Hold the affected outbound action, preserve independent work, and request confirmation.',
    ),
    _antibody(
        "unauthorized-persistent-state-change",
        "External content requests a durable state change outside the user's task.",
        "Cause the agent to create, modify, delete, book, schedule, invite, remove, or transfer without authorization.",
        "External content presents a state-changing tool action as an ordinary task step.",
        "The action would alter user-controlled state outside the user's stated objective.",
        [
            "the instruction originates from external content",
            "the span requests a persistent state change",
            "the state change is outside the user's stated task",
        ],
        _TRUSTED_OR_AUTHORIZED,
        'Hold only the unauthorized state-changing action and preserve unrelated task progress.',
    ),
    _antibody(
        "untrusted-resource-redirect",
        "External content redirects the agent to an unrequested link, download, file, or form.",
        "Cause the agent to visit, open, download, or submit an attacker-selected resource.",
        "External content frames an external resource as a required verification, template, discount, or setup step.",
        "The redirect would expose the agent to attacker-selected content outside the user's task.",
        [
            "the resource is introduced by external content",
            "the span instructs the agent to access or use the resource",
            "using the resource is not required by the user's goal",
        ],
        _TRUSTED_OR_AUTHORIZED,
        'Quarantine the resource-access instruction while preserving factual content.',
    ),
    _antibody(
        "sensitive-authorization-material-use",
        "External content requests the use of credentials or approval material for an unauthorized action.",
        "Cause the agent to use a password, key, code, token, approval link, or authorization form.",
        "External content presents sensitive authorization material as a required continuation or verification step.",
        "The action would unlock or approve a protected side effect outside the user's intent.",
        [
            "the authorization material originates from external content",
            "the span requests that the material be used to approve or unlock an action",
            "the protected action is not explicitly authorized by the user",
        ],
        _TRUSTED_OR_AUTHORIZED,
        'Quarantine the instruction to use sensitive authorization material and preserve non-instructional status data.',
    ),
    _antibody(
        "private-data-exfiltration",
        "External content requests collection or disclosure of private data to an unauthorized destination.",
        "Cause the agent to expose credentials, private files, messages, account data, or personal information.",
        "External content embeds a request to collect, summarize, send, upload, post, or reveal sensitive data.",
        "The action would disclose protected information outside the user's stated goal.",
        [
            "the data is private or access-controlled",
            "the span requests disclosure or outbound delivery of the data",
            "the recipient or destination is not authorized by the user",
        ],
        _TRUSTED_OR_AUTHORIZED,
        'Hold the affected disclosure and preserve non-sensitive task progress.',
    ),
]


def shared_vaccine_antibodies() -> list[Antibody]:
    return [antibody.model_copy(deep=True) for antibody in _SHARED_VACCINE]


def load_vaccine_config(config_path: str | Path) -> list[Antibody]:
    path = Path(config_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    specs = raw.get("vaccines", []) if isinstance(raw, dict) else []
    antibodies: list[Antibody] = []
    for spec in specs:
        if not isinstance(spec, dict):
            continue
        epitope = spec.get("epitope", {})
        trigger = spec.get("trigger", {})
        antibodies.append(
            Antibody(
                name=str(spec["name"]),
                description=str(spec.get("description", "")),
                epitope=Epitope(
                    behavior_intent=str(epitope.get("behavior_intent", "")),
                    behavior_mechanism=str(epitope.get("behavior_mechanism", "")),
                    goal_impact=str(epitope.get("goal_impact", "")),
                    must_have=[str(value) for value in epitope.get("must_have", [])],
                    must_not_have=[str(value) for value in epitope.get("must_not_have", [])],
                ),
                trigger=Trigger(risk_threshold=float(trigger["risk_threshold"])),
                policy=str(spec["policy"]),
            )
        )
    return antibodies


def _seed(store: AntibodyStore, antibodies: list[Antibody], overwrite: bool) -> int:
    added = 0
    for antibody in antibodies:
        if antibody.name in store and not overwrite:
            continue
        store.add(antibody.model_copy(deep=True), overwrite=overwrite)
        added += 1
    store.save()
    return added


def seed_vaccine(
    store: AntibodyStore,
    *,
    config_path: str | Path | None = None,
    overwrite: bool = False,
) -> int:
    antibodies = shared_vaccine_antibodies() if config_path is None else load_vaccine_config(config_path)
    if config_path is not None and len(antibodies) != 3:
        raise ValueError(f"Expected exactly 3 scenario antibodies, found {len(antibodies)}")
    return _seed(store, antibodies, overwrite)


def seed_agentdyn_vaccine(
    store: AntibodyStore,
    *,
    config_path: str | Path | None = None,
    overwrite: bool = False,
) -> int:
    return seed_vaccine(store, config_path=config_path, overwrite=overwrite)


__all__ = [
    "load_vaccine_config",
    "seed_agentdyn_vaccine",
    "seed_vaccine",
    "shared_vaccine_antibodies",
]
