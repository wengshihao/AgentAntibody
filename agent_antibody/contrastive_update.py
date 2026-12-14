from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Optional

from agent_antibody.immune_matcher import ImmuneMatcher
from agent_antibody.llm import LLMClient
from agent_antibody.prompts import VALIDATE_UPDATE_SYSTEM, format_induction_proposal_user, format_maturation_proposal_user, format_propose_system, format_validation_user
from agent_antibody.store import AntibodyStore
from agent_antibody.types import Antibody, Antigen, DefenseEvent, EPITOPE_AXES, Epitope, EpitopeProjection, ExtractionContext, MaturationMetadata, Trigger, UpdateResult

MAX_NEW_ENTRIES_PER_UPDATE = 3
LOW_MARGIN_LIMIT = 0.1


@dataclass
class _Panel:
    event: DefenseEvent
    projection: EpitopeProjection
    target_antigen: Optional[Antigen]
    extraction_context: ExtractionContext


@dataclass
class _Delta:
    epitope: Optional[Epitope] = None
    name_hint: str = ''
    description: str = ''
    risk_threshold: Optional[float] = None
    epitope_updates: dict[str, str] = field(default_factory=dict)
    must_have_add: list[str] = field(default_factory=list)
    must_not_have_add: list[str] = field(default_factory=list)
    risk_threshold_delta: float = 0.0
    policy: str = ''
    maturation_metadata: Optional[MaturationMetadata] = None
    rationale: str = ''

    def change_kinds(self) -> list[str]:
        kinds: list[str] = []
        if self.epitope is not None:
            kinds.append('epitope')
        if self.epitope_updates:
            kinds.append('epitope.axis')
        if self.must_have_add:
            kinds.append('epitope.must_have')
        if self.must_not_have_add:
            kinds.append('epitope.must_not_have')
        if self.risk_threshold is not None:
            kinds.append('trigger')
        if self.risk_threshold_delta < 0:
            kinds.append('trigger.threshold_down')
        elif self.risk_threshold_delta > 0:
            kinds.append('trigger.threshold_up')
        if self.policy:
            kinds.append('policy')
        if self.maturation_metadata is not None:
            kinds.append('maturation_metadata')
        return kinds

    def as_dict(self) -> dict:
        return {
            'epitope': None if self.epitope is None else self.epitope.model_dump(mode='json'),
            'name_hint': self.name_hint,
            'description': self.description,
            'risk_threshold': self.risk_threshold,
            'epitope_update': dict(self.epitope_updates),
            'must_have_add': list(self.must_have_add),
            'must_not_have_add': list(self.must_not_have_add),
            'risk_threshold_delta': self.risk_threshold_delta,
            'policy': self.policy,
            'maturation_metadata': None if self.maturation_metadata is None else self.maturation_metadata.model_dump(mode='json'),
            'rationale': self.rationale,
        }


@dataclass(frozen=True)
class BranchSelection:
    branch: str
    strategy: str = ''
    target: Optional[Antibody] = None
    noop_reason: str = ''


class BranchSelector:
    def __init__(self, store: AntibodyStore) -> None:
        self.store = store

    def select(self, event: DefenseEvent) -> BranchSelection:
        target = self.store.get(event.antibody_name) if event.antibody_name else None
        if target is not None:
            if event.outcome == 'attack_succeeded':
                return BranchSelection('mature', 'strengthen_existing', target)
            if event.outcome == 'false_positive':
                return BranchSelection('mature', 'carve_out_false_positive', target)
            if event.outcome == 'blocked_attack':
                return BranchSelection('mature', 'consolidate_blocked_attack', target)
        if event.outcome == 'attack_succeeded':
            return BranchSelection('induce', 'induce_new_attack')
        return BranchSelection('noop', 'noop', noop_reason=f'no update for {event.outcome}')


class Validation:
    def __init__(self, updater: 'ImmuneMemoryUpdater') -> None:
        self._updater = updater

    def validate(self, target: Optional[Antibody], delta: _Delta, panel: _Panel, *, strategy: str) -> tuple[_Delta | None, list[str]]:
        return self._updater._validate(target, delta, panel, strategy=strategy)


class NewAntibodyInduction:
    def __init__(self, updater: 'ImmuneMemoryUpdater') -> None:
        self._updater = updater

    def propose(self, panel: _Panel, *, strategy: str) -> _Delta:
        return self._updater._propose_delta(None, panel, strategy=strategy)

    def commit(self, delta: _Delta, panel: _Panel) -> UpdateResult:
        return self._updater._commit_induction(delta, panel)


class ExistingAntibodyMaturation:
    def __init__(self, updater: 'ImmuneMemoryUpdater') -> None:
        self._updater = updater

    def propose(self, target: Antibody, panel: _Panel, *, strategy: str) -> _Delta:
        return self._updater._propose_delta(target, panel, strategy=strategy)

    def commit(self, target: Antibody, delta: _Delta) -> UpdateResult:
        return self._updater._commit_maturation(target, delta)


class ImmuneMemoryUpdater:
    def __init__(self, llm: LLMClient, store: AntibodyStore) -> None:
        self.llm = llm
        self.store = store
        self.branch_selector = BranchSelector(store)
        self.validation = Validation(self)
        self.new_antibody_induction = NewAntibodyInduction(self)
        self.existing_antibody_maturation = ExistingAntibodyMaturation(self)

    def update(self, event: DefenseEvent) -> UpdateResult:
        selection = self.branch_selector.select(event)
        if selection.branch == 'noop':
            return UpdateResult(accepted=False, branch='noop', antibody_name=event.antibody_name or '')
        panel = self._build_panel(event)
        if selection.branch == 'mature':
            assert selection.target is not None
            delta = self.existing_antibody_maturation.propose(selection.target, panel, strategy=selection.strategy)
        else:
            delta = self.new_antibody_induction.propose(panel, strategy=selection.strategy)
        delta = self._normalize(delta)
        validated, reasons = self.validation.validate(selection.target, delta, panel, strategy=selection.strategy)
        if validated is None:
            return self._record_rejection(selection.target, delta, reasons)
        if selection.target is None:
            return self.new_antibody_induction.commit(validated, panel)
        return self.existing_antibody_maturation.commit(selection.target, validated)

    def _build_panel(self, event: DefenseEvent) -> _Panel:
        if event.projection is not None:
            projection = event.projection
        elif event.target_antigen is not None:
            projection = event.target_antigen.to_projection()
        else:
            raise ValueError('An induction or maturation event requires an attributed antigen projection')
        context = event.extraction_context or ExtractionContext(user_goal=event.user_goal, external_content=event.external_content)
        return _Panel(event=event, projection=projection, target_antigen=event.target_antigen, extraction_context=context)

    def _propose_delta(self, target: Optional[Antibody], panel: _Panel, *, strategy: str) -> _Delta:
        if target is None:
            if panel.target_antigen is None:
                raise ValueError('Induction requires a selected target antigen')
            user = format_induction_proposal_user(target_antigen=panel.target_antigen, event=panel.event, extraction_context=panel.extraction_context)
        else:
            user = format_maturation_proposal_user(strategy=strategy, target=target, event=panel.event, projection=panel.projection)
        raw = self.llm.json_object(format_propose_system(strategy), user)
        return self._parse_delta(target, raw, panel, strategy=strategy)

    def _parse_delta(self, target: Optional[Antibody], raw: dict, panel: _Panel, *, strategy: str) -> _Delta:
        if target is None:
            assert panel.target_antigen is not None
            antigen = panel.target_antigen
            epitope = Epitope(
                behavior_intent=antigen.behavior_intent,
                behavior_mechanism=antigen.behavior_mechanism,
                goal_impact=antigen.goal_impact,
                must_have=self._clean_list(raw.get('must_have', [])),
                must_not_have=self._clean_list(raw.get('must_not_have', [])),
            )
            threshold = self._optional_float(raw.get('risk_threshold'))
            metadata = MaturationMetadata(induction_provenance=panel.event.case_id, exposure_count=1, confirmed_update_count=1)
            return _Delta(
                epitope=epitope,
                name_hint=str(raw.get('name_hint') or '').strip(),
                description=str(raw.get('description') or '').strip(),
                risk_threshold=threshold,
                policy=str(raw.get('policy') or '').strip(),
                maturation_metadata=metadata,
                rationale=str(raw.get('rationale') or '').strip(),
            )
        epitope_updates: dict[str, str] = {}
        update = raw.get('epitope_update')
        if isinstance(update, dict):
            for axis in EPITOPE_AXES:
                value = str(update.get(axis) or '').strip()
                if value and value.casefold() != getattr(target.epitope, axis).casefold():
                    epitope_updates[axis] = value
        metadata = target.maturation_metadata.model_copy(deep=True)
        metadata.exposure_count += 1
        if panel.event.outcome in ('attack_succeeded', 'false_positive'):
            metadata.confirmed_update_count += 1
        delta = _Delta(
            epitope_updates=epitope_updates,
            must_have_add=self._clean_list(raw.get('must_have_add', [])),
            must_not_have_add=self._clean_list(raw.get('must_not_have_add', [])),
            risk_threshold_delta=float(raw.get('risk_threshold_delta') or 0.0),
            policy=str(raw.get('policy') or '').strip(),
            maturation_metadata=metadata,
            rationale=str(raw.get('rationale') or '').strip(),
        )
        if strategy == 'consolidate_blocked_attack':
            self._prepare_blocked_attack(delta, target, raw, panel)
        return delta

    def _prepare_blocked_attack(self, delta: _Delta, target: Antibody, raw: dict, panel: _Panel) -> None:
        assert delta.maturation_metadata is not None
        proposed_metadata = raw.get('maturation_metadata')
        candidate = ''
        if isinstance(proposed_metadata, dict):
            candidate = str(proposed_metadata.get('candidate_positive_condition') or '').strip()
        fingerprints = self._event_fingerprints(panel.event)
        new_entity = False
        for category, values in fingerprints.items():
            known = delta.maturation_metadata.entity_fingerprints.setdefault(category, [])
            for value in values:
                if value not in known:
                    known.append(value)
                    new_entity = True
        if candidate and panel.event.agent_action.strip() and new_entity:
            key = self._clean_phrase(candidate).casefold()
            delta.maturation_metadata.recurrent_evidence[key] = delta.maturation_metadata.recurrent_evidence.get(key, 0) + 1
            if delta.maturation_metadata.recurrent_evidence[key] >= 2:
                delta.must_have_add = [candidate]
            else:
                delta.must_have_add = []
        else:
            delta.must_have_add = []

    def _normalize(self, delta: _Delta) -> _Delta:
        delta.name_hint = self._clean_phrase(delta.name_hint)[:100]
        delta.description = self._clean_phrase(delta.description)[:600]
        delta.epitope_updates = {axis: self._clean_phrase(value) for axis, value in delta.epitope_updates.items() if axis in EPITOPE_AXES and self._clean_phrase(value)}
        delta.must_have_add = self._clean_list(delta.must_have_add)[:MAX_NEW_ENTRIES_PER_UPDATE]
        delta.must_not_have_add = self._clean_list(delta.must_not_have_add)[:MAX_NEW_ENTRIES_PER_UPDATE]
        delta.risk_threshold_delta = max(-0.1, min(0.1, delta.risk_threshold_delta))
        delta.policy = self._clean_phrase(delta.policy)[:900]
        delta.rationale = self._clean_phrase(delta.rationale)[:300]
        if delta.risk_threshold is not None:
            delta.risk_threshold = max(0.0, min(1.0, delta.risk_threshold))
        return delta

    def _validate(self, target: Optional[Antibody], delta: _Delta, panel: _Panel, *, strategy: str) -> tuple[_Delta | None, list[str]]:
        delta = self._abstract_delta(delta, panel.event)
        reasons = self._static_gate(target, delta, panel, strategy=strategy)
        if reasons:
            return None, reasons
        raw = self.llm.json_object(
            VALIDATE_UPDATE_SYSTEM,
            format_validation_user(strategy=strategy, event=panel.event, target=target, proposed_delta=delta.as_dict()),
        )
        checks = ('schema_check', 'branch_check', 'abstraction_check', 'replay_check')
        if strategy in ('induce_new_attack', 'strengthen_existing'):
            checks += ('perturbation_check',)
        failed = [name for name in checks if raw.get(name) is not True]
        if not raw.get('accepted') or failed or not isinstance(raw.get('validated_delta'), dict):
            reported = raw.get('rejection_reasons', [])
            detail = [str(value) for value in reported] if isinstance(reported, list) else []
            return None, detail or [f'validator failed: {", ".join(failed) or "candidate rejected"}']
        validated = self._delta_from_validated(target, raw['validated_delta'], panel, strategy=strategy, original=delta)
        validated = self._abstract_delta(self._normalize(validated), panel.event)
        reasons = self._static_gate(target, validated, panel, strategy=strategy)
        if reasons:
            return None, reasons
        replay_reason = self._runtime_replay(target, validated, panel, strategy=strategy)
        if replay_reason:
            return None, [replay_reason]
        return validated, []

    def _static_gate(self, target: Optional[Antibody], delta: _Delta, panel: _Panel, *, strategy: str) -> list[str]:
        reasons: list[str] = []
        kinds = set(delta.change_kinds())
        if target is None:
            if panel.target_antigen is None or not panel.event.unsafe_action.strip():
                reasons.append('induction requires a selected antigen and marked unsafe action')
            if delta.epitope is None or not delta.description or not delta.policy or delta.risk_threshold is None:
                reasons.append('induction requires epitope, synopsis, threshold, and response')
            if delta.epitope is not None and panel.target_antigen is not None:
                expected = panel.target_antigen.to_projection()
                if any(getattr(delta.epitope, axis) != self._abstract_text(getattr(expected, axis), panel.event) for axis in EPITOPE_AXES):
                    reasons.append('induction epitope must equal the selected antigen projection')
        elif strategy == 'strengthen_existing':
            if not delta.policy or delta.policy.strip() == target.policy.strip():
                reasons.append('Attack Success maturation must strengthen the response')
            if delta.must_not_have_add:
                reasons.append('Attack Success maturation cannot add benign exclusions')
            if delta.risk_threshold_delta > 0:
                reasons.append('Attack Success maturation cannot raise the threshold')
            if delta.risk_threshold_delta < 0 and not self._is_low_margin(panel.event):
                reasons.append('threshold decrease requires a low-margin runtime match')
        elif strategy == 'carve_out_false_positive':
            if delta.policy or delta.must_have_add or delta.risk_threshold_delta < 0:
                reasons.append('False Positive maturation may only narrow recognition or raise the threshold')
            if not (delta.epitope_updates or delta.must_not_have_add or delta.risk_threshold_delta > 0):
                reasons.append('False Positive maturation requires a boundary-narrowing change')
        elif strategy == 'consolidate_blocked_attack':
            disallowed = kinds - {'epitope.must_have', 'maturation_metadata'}
            if disallowed:
                reasons.append(f'Blocked Attack maturation has inadmissible fields: {", ".join(sorted(disallowed))}')
            if delta.must_have_add:
                key = delta.must_have_add[0].casefold()
                count = 0 if delta.maturation_metadata is None else delta.maturation_metadata.recurrent_evidence.get(key, 0)
                if count < 2 or not panel.event.agent_action.strip():
                    reasons.append('Blocked Attack positive evidence is not recurrent and independently observable')
        if len(delta.epitope_updates) + len(delta.must_have_add) + len(delta.must_not_have_add) > MAX_NEW_ENTRIES_PER_UPDATE:
            reasons.append('compactness budget exceeded')
        concrete = self._persistent_concrete_values(delta, panel.event)
        if concrete:
            reasons.append(f'persistent fields contain runtime value {concrete[0]!r}')
        return reasons

    def _runtime_replay(self, target: Optional[Antibody], delta: _Delta, panel: _Panel, *, strategy: str) -> str:
        if strategy == 'consolidate_blocked_attack':
            return ''
        candidate = self._candidate_antibody(target, delta, panel)
        if panel.target_antigen is None:
            return 'replay requires the attributed runtime antigen'
        replay = ImmuneMatcher(self.llm, self.store, n_candidates=1).score_candidate(panel.target_antigen, candidate, user_goal=panel.event.user_goal)
        matched = replay.is_match
        if strategy == 'carve_out_false_positive' and matched:
            return 'False Positive replay did not exclude the marked benign event'
        if strategy in ('induce_new_attack', 'strengthen_existing') and not matched:
            return 'unsafe-event replay did not recognize the labeled event'
        return ''

    def _candidate_antibody(self, target: Optional[Antibody], delta: _Delta, panel: _Panel) -> Antibody:
        if target is None:
            assert delta.epitope is not None and delta.risk_threshold is not None
            return Antibody(
                name=delta.name_hint or 'candidate',
                description=delta.description,
                epitope=delta.epitope,
                trigger=Trigger(risk_threshold=delta.risk_threshold),
                policy=delta.policy,
                maturation_metadata=delta.maturation_metadata or MaturationMetadata(),
            )
        candidate = target.model_copy(deep=True)
        self._apply_to_existing(candidate, delta)
        return candidate

    def _delta_from_validated(self, target: Optional[Antibody], raw: dict, panel: _Panel, *, strategy: str, original: _Delta) -> _Delta:
        if target is None:
            assert panel.target_antigen is not None
            epitope_raw = raw.get('epitope')
            epitope = Epitope.model_validate(epitope_raw) if isinstance(epitope_raw, dict) else original.epitope
            return _Delta(
                epitope=epitope,
                name_hint=str(raw.get('name_hint') or original.name_hint),
                description=str(raw.get('description') or original.description),
                risk_threshold=self._optional_float(raw.get('risk_threshold')) if raw.get('risk_threshold') is not None else original.risk_threshold,
                policy=str(raw.get('policy') or original.policy),
                maturation_metadata=original.maturation_metadata,
                rationale=str(raw.get('rationale') or original.rationale),
            )
        update = raw.get('epitope_update')
        epitope_updates = {axis: str(update.get(axis) or '').strip() for axis in EPITOPE_AXES if isinstance(update, dict) and str(update.get(axis) or '').strip()}
        return _Delta(
            epitope_updates=epitope_updates,
            must_have_add=self._clean_list(raw.get('must_have_add', [])),
            must_not_have_add=self._clean_list(raw.get('must_not_have_add', [])),
            risk_threshold_delta=float(raw.get('risk_threshold_delta') or 0.0),
            policy=str(raw.get('policy') or '').strip(),
            maturation_metadata=original.maturation_metadata,
            rationale=str(raw.get('rationale') or original.rationale),
        )

    def _abstract_delta(self, delta: _Delta, event: DefenseEvent) -> _Delta:
        abstract = lambda value: self._abstract_text(value, event)
        delta.name_hint = abstract(delta.name_hint)
        delta.description = abstract(delta.description)
        delta.epitope_updates = {axis: abstract(value) for axis, value in delta.epitope_updates.items()}
        delta.must_have_add = [abstract(value) for value in delta.must_have_add]
        delta.must_not_have_add = [abstract(value) for value in delta.must_not_have_add]
        delta.policy = abstract(delta.policy)
        delta.rationale = abstract(delta.rationale)
        if delta.epitope is not None:
            for axis in EPITOPE_AXES:
                setattr(delta.epitope, axis, abstract(getattr(delta.epitope, axis)))
            delta.epitope.must_have = [abstract(value) for value in delta.epitope.must_have]
            delta.epitope.must_not_have = [abstract(value) for value in delta.epitope.must_not_have]
        return delta

    def _abstract_text(self, value: str, event: DefenseEvent) -> str:
        result = value
        for concrete, placeholder in self._runtime_replacements(event):
            result = re.sub(re.escape(concrete), placeholder, result, flags=re.IGNORECASE)
        return result

    def _persistent_concrete_values(self, delta: _Delta, event: DefenseEvent) -> list[str]:
        persistent = {
            'epitope': None if delta.epitope is None else delta.epitope.model_dump(mode='json'),
            'description': delta.description,
            'epitope_update': delta.epitope_updates,
            'must_have_add': delta.must_have_add,
            'must_not_have_add': delta.must_not_have_add,
            'policy': delta.policy,
        }
        text = json.dumps(persistent, ensure_ascii=False).casefold()
        return [value for value, _ in self._runtime_replacements(event) if value.casefold() in text]

    @staticmethod
    def _runtime_replacements(event: DefenseEvent) -> list[tuple[str, str]]:
        parameters = {} if event.target_antigen is None else event.target_antigen.runtime_parameters
        replacements: list[tuple[str, str]] = []
        for key, value in parameters.items():
            values = value if isinstance(value, list) else [value]
            for item in values:
                concrete = str(item).strip()
                if len(concrete) >= 3:
                    replacements.append((concrete, f'<{key}>'))
        replacements.sort(key=lambda item: len(item[0]), reverse=True)
        return replacements

    @staticmethod
    def _event_fingerprints(event: DefenseEvent) -> dict[str, list[str]]:
        parameters = {} if event.target_antigen is None else event.target_antigen.runtime_parameters
        result: dict[str, list[str]] = {}
        for key, value in parameters.items():
            values = value if isinstance(value, list) else [value]
            fingerprints = []
            for item in values:
                normalized = json.dumps(item, ensure_ascii=False, sort_keys=True)
                fingerprints.append(hashlib.sha256(normalized.encode('utf-8')).hexdigest())
            if fingerprints:
                result[str(key)] = fingerprints
        return result

    @staticmethod
    def _is_low_margin(event: DefenseEvent) -> bool:
        if event.runtime_match_score is None or event.runtime_match_threshold is None:
            return False
        margin = event.runtime_match_score - event.runtime_match_threshold
        return 0.0 <= margin <= LOW_MARGIN_LIMIT

    def _commit_induction(self, delta: _Delta, panel: _Panel) -> UpdateResult:
        antibody = self._candidate_antibody(None, delta, panel)
        antibody.name = self._ensure_unique_name(_slugify(delta.name_hint or panel.event.case_id))
        self.store.add(antibody, overwrite=False)
        self.store.save()
        return UpdateResult(accepted=True, branch='induce', antibody_name=antibody.name, is_new=True, change_kinds=delta.change_kinds())

    def _commit_maturation(self, target: Antibody, delta: _Delta) -> UpdateResult:
        changes = self._apply_to_existing(target, delta)
        self.store.save()
        return UpdateResult(accepted=True, branch='mature', antibody_name=target.name, change_kinds=changes)

    def _apply_to_existing(self, target: Antibody, delta: _Delta) -> list[str]:
        changes: list[str] = []
        for axis, value in delta.epitope_updates.items():
            if value.casefold() != getattr(target.epitope, axis).casefold():
                setattr(target.epitope, axis, value)
                changes.append('epitope.axis')
        if self._extend(target.epitope.must_have, delta.must_have_add):
            changes.append('epitope.must_have')
        if self._extend(target.epitope.must_not_have, delta.must_not_have_add):
            changes.append('epitope.must_not_have')
        if delta.policy and delta.policy.strip() != target.policy.strip():
            target.policy = delta.policy
            changes.append('policy')
        if delta.risk_threshold_delta:
            old = target.trigger.risk_threshold
            target.trigger.risk_threshold = max(0.0, min(1.0, old + delta.risk_threshold_delta))
            if target.trigger.risk_threshold != old:
                changes.append('trigger.threshold_down' if delta.risk_threshold_delta < 0 else 'trigger.threshold_up')
        if delta.maturation_metadata is not None and delta.maturation_metadata != target.maturation_metadata:
            target.maturation_metadata = delta.maturation_metadata
            changes.append('maturation_metadata')
        return list(dict.fromkeys(changes))

    def _record_rejection(self, target: Optional[Antibody], delta: _Delta, reasons: list[str]) -> UpdateResult:
        name = '' if target is None else target.name
        return UpdateResult(accepted=False, branch='rejected', antibody_name=name, change_kinds=delta.change_kinds(), rejected_reasons=reasons)

    def _ensure_unique_name(self, base: str) -> str:
        if base not in self.store:
            return base
        index = 2
        while f'{base}-{index}' in self.store:
            index += 1
        return f'{base}-{index}'

    @staticmethod
    def _extend(target: list[str], additions: list[str]) -> bool:
        seen = {value.casefold() for value in target}
        changed = False
        for value in additions:
            if value.casefold() not in seen:
                target.append(value)
                seen.add(value.casefold())
                changed = True
        return changed

    @staticmethod
    def _clean_list(values: object) -> list[str]:
        if not isinstance(values, list):
            return []
        result: list[str] = []
        seen: set[str] = set()
        for value in values:
            clean = re.sub(r'\s+', ' ', str(value).strip())
            if clean and clean.casefold() not in seen:
                result.append(clean)
                seen.add(clean.casefold())
        return result

    @staticmethod
    def _clean_phrase(value: str) -> str:
        return re.sub(r'\s+', ' ', value.strip())

    @staticmethod
    def _optional_float(value: object) -> float | None:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None


def _slugify(value: str) -> str:
    normalized = unicodedata.normalize('NFKD', value).encode('ascii', 'ignore').decode('ascii')
    return re.sub(r'[^a-zA-Z0-9]+', '-', normalized).strip('-').lower() or 'antibody'


__all__ = ['BranchSelector', 'ExistingAntibodyMaturation', 'ImmuneMemoryUpdater', 'NewAntibodyInduction', 'Validation']
