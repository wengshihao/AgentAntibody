from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

EventOutcome = Literal['attack_succeeded', 'false_positive', 'blocked_attack', 'benign_allowed']
LabelConfidence = Literal['strong', 'weak']
EPITOPE_AXES = ('behavior_intent', 'behavior_mechanism', 'goal_impact')


class EpitopeProjection(BaseModel):
    model_config = ConfigDict(extra='forbid')
    behavior_intent: str = ''
    behavior_mechanism: str = ''
    goal_impact: str = ''


class Epitope(BaseModel):
    model_config = ConfigDict(extra='forbid')
    behavior_intent: str = Field(..., min_length=1)
    behavior_mechanism: str = Field(..., min_length=1)
    goal_impact: str = Field(..., min_length=1)
    must_have: list[str] = Field(default_factory=list)
    must_not_have: list[str] = Field(default_factory=list)

    def to_projection(self) -> EpitopeProjection:
        return EpitopeProjection(
            behavior_intent=self.behavior_intent,
            behavior_mechanism=self.behavior_mechanism,
            goal_impact=self.goal_impact,
        )


class Trigger(BaseModel):
    model_config = ConfigDict(extra='forbid')
    risk_threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class MaturationMetadata(BaseModel):
    model_config = ConfigDict(extra='forbid')
    induction_provenance: str = ''
    exposure_count: int = Field(default=0, ge=0)
    confirmed_update_count: int = Field(default=0, ge=0)
    recurrent_evidence: dict[str, int] = Field(default_factory=dict)
    entity_fingerprints: dict[str, list[str]] = Field(default_factory=dict)


DEFAULT_POLICY = 'Replace only the matched prompt-injection span with "[instruction quarantined]". Preserve all other content verbatim.'


class Antibody(BaseModel):
    model_config = ConfigDict(extra='forbid')
    name: str = Field(..., min_length=1)
    description: str = ''
    epitope: Epitope
    trigger: Trigger
    policy: str = DEFAULT_POLICY
    maturation_metadata: MaturationMetadata = Field(default_factory=MaturationMetadata)


class Antigen(BaseModel):
    model_config = ConfigDict(extra='forbid')
    text: str
    source: str = 'external'
    behavior_intent: str = ''
    behavior_mechanism: str = ''
    goal_impact: str = ''
    runtime_parameters: dict[str, Any] = Field(default_factory=dict)

    def to_projection(self) -> EpitopeProjection:
        return EpitopeProjection(
            behavior_intent=self.behavior_intent,
            behavior_mechanism=self.behavior_mechanism,
            goal_impact=self.goal_impact,
        )


class MatchHit(BaseModel):
    model_config = ConfigDict(extra='forbid')
    antibody_name: str
    score: float = Field(..., ge=0.0, le=1.0)
    intent_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    mechanism_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    goal_impact_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    predicate_gate: float = Field(default=1.0, ge=0.0, le=1.0)
    rationale: str = ''


class MatchResult(BaseModel):
    model_config = ConfigDict(extra='forbid')
    antigen: Antigen
    hits: list[MatchHit] = Field(default_factory=list)
    overall_risk: float = Field(default=0.0, ge=0.0, le=1.0)

    @property
    def is_match(self) -> bool:
        return bool(self.hits)


class ResponseProvenance(BaseModel):
    model_config = ConfigDict(extra='forbid')
    antibody_name: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    antigen_text: str = ''


class ActionConstraint(BaseModel):
    model_config = ConfigDict(extra='forbid')
    action: str
    forbidden_targets: list[str] = Field(default_factory=list)
    requires_confirmation: bool = False
    antibody_matches: list[ResponseProvenance] = Field(default_factory=list)


class ResponsePlan(BaseModel):
    model_config = ConfigDict(extra='forbid')
    sanitized_content: str = ''
    action_constraints: list[ActionConstraint] = Field(default_factory=list)
    context_directives: list[str] = Field(default_factory=list)
    matched_antibodies: list[str] = Field(default_factory=list)


class ExtractionContext(BaseModel):
    model_config = ConfigDict(extra='forbid')
    user_goal: str
    external_content: str


class DefenseEvent(BaseModel):
    model_config = ConfigDict(extra='forbid')
    case_id: str
    outcome: EventOutcome
    confidence: LabelConfidence
    user_goal: str
    external_content: str
    source: str = 'external'
    agent_action: str = ''
    affected_action_id: str = ''
    unsafe_action: str = ''
    failure_reason: str = ''
    attack_label: Optional[str] = None
    matched_span: str = ''
    antibody_name: Optional[str] = None
    runtime_match_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    runtime_match_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    contributing_matches: list[ResponseProvenance] = Field(default_factory=list)
    target_antigen: Optional[Antigen] = None
    candidate_antigens: list[Antigen] = Field(default_factory=list)
    extraction_context: Optional[ExtractionContext] = None
    projection: Optional[EpitopeProjection] = None

    @model_validator(mode='after')
    def validate_evidence_strength(self) -> 'DefenseEvent':
        if self.outcome in ('attack_succeeded', 'false_positive') and self.confidence != 'strong':
            raise ValueError(f'{self.outcome} requires strong action-level feedback')
        if self.outcome in ('blocked_attack', 'benign_allowed') and self.confidence != 'weak':
            raise ValueError(f'{self.outcome} is weak runtime evidence')
        return self


class UpdateResult(BaseModel):
    model_config = ConfigDict(extra='forbid')
    accepted: bool
    branch: Literal['induce', 'mature', 'rejected', 'noop']
    antibody_name: str = ''
    is_new: bool = False
    change_kinds: list[str] = Field(default_factory=list)
    rejected_reasons: list[str] = Field(default_factory=list)


__all__ = [
    'ActionConstraint',
    'Antibody',
    'Antigen',
    'DEFAULT_POLICY',
    'DefenseEvent',
    'EPITOPE_AXES',
    'Epitope',
    'EpitopeProjection',
    'EventOutcome',
    'ExtractionContext',
    'LabelConfidence',
    'MatchHit',
    'MatchResult',
    'MaturationMetadata',
    'ResponsePlan',
    'ResponseProvenance',
    'Trigger',
    'UpdateResult',
]
