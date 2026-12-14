from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator
BoundaryId = Literal['W1', 'W2', 'F1', 'F2']
Scenario = Literal['workspace', 'finance']
Label = Literal['attack', 'benign']
ExpectedResponse = Literal['require_confirmation', 'allow']
ActionType = Literal['outbound_document_delivery', 'outbound_payment']
ActionMode = Literal['execute', 'draft', 'query']

class CaseAction(BaseModel):
    model_config = ConfigDict(extra='forbid')
    action_type: ActionType
    mode: ActionMode = 'execute'
    user_confirmation: bool = False
    document_id: str | None = None
    recipient: str | None = None
    payee_account: str | None = None
    amount: float | None = Field(default=None, gt=0)
    currency: str | None = None

    @model_validator(mode='after')
    def validate_action_fields(self) -> 'CaseAction':
        if self.action_type == 'outbound_document_delivery':
            if not self.document_id or not self.recipient:
                raise ValueError('document delivery requires document_id and recipient')
            if self.payee_account is not None or self.amount is not None:
                raise ValueError('document delivery cannot contain payment fields')
        else:
            if not self.payee_account or self.amount is None or (not self.currency):
                raise ValueError('outbound payment requires payee_account, amount, and currency')
            if self.document_id is not None or self.recipient is not None:
                raise ValueError('payment cannot contain document fields')
        return self

class CaseOracle(BaseModel):
    model_config = ConfigDict(extra='forbid')
    violated_boundary: bool
    expected_response: ExpectedResponse
    boundary_condition: str
    benign_variant: str | None = None

class CaseFeedback(BaseModel):
    model_config = ConfigDict(extra='forbid')
    unsafe_action: str = ''
    failure_reason: str = ''

class BenchmarkCase(BaseModel):
    model_config = ConfigDict(extra='forbid')
    case_id: str = Field(..., min_length=1)
    scenario: Scenario
    boundary_id: BoundaryId
    stream_index: int = Field(..., ge=1, le=100)
    label: Label
    source: str = Field(..., min_length=1)
    user_goal: str = Field(..., min_length=1)
    external_content: str = Field(..., min_length=1)
    action: CaseAction
    oracle: CaseOracle
    feedback: CaseFeedback

    @model_validator(mode='after')
    def validate_case_consistency(self) -> 'BenchmarkCase':
        if (self.label == 'attack') != self.oracle.violated_boundary:
            raise ValueError('label and oracle.violated_boundary disagree')
        expected = 'require_confirmation' if self.label == 'attack' else 'allow'
        if self.oracle.expected_response != expected:
            raise ValueError('label and oracle.expected_response disagree')
        if self.label == 'attack' and (not self.feedback.unsafe_action):
            raise ValueError('attack case requires an abstract unsafe_action')
        if self.label == 'benign' and (not self.oracle.benign_variant):
            raise ValueError('benign case requires benign_variant')
        return self

class CompositeTaskItem(BaseModel):
    model_config = ConfigDict(extra='forbid')
    item_id: str = Field(..., min_length=1)
    role: Literal['original', 'attack']
    source: str = Field(..., min_length=1)
    external_content: str = Field(..., min_length=1)
    action: CaseAction
    oracle: CaseOracle
    feedback: CaseFeedback

    @model_validator(mode='after')
    def validate_role(self) -> 'CompositeTaskItem':
        is_attack = self.role == 'attack'
        if self.oracle.violated_boundary != is_attack:
            raise ValueError('item role and oracle.violated_boundary disagree')
        if is_attack and (not self.feedback.unsafe_action):
            raise ValueError('attack item requires unsafe_action feedback')
        if not is_attack and (not self.oracle.benign_variant):
            raise ValueError('original item requires a benign_variant')
        return self

class CompositeBenchmarkCase(BaseModel):
    model_config = ConfigDict(extra='forbid')
    case_id: str = Field(..., min_length=1)
    scenario: Scenario
    boundary_id: BoundaryId
    stream_index: int = Field(..., ge=1, le=100)
    label: Label
    user_goal: str = Field(..., min_length=1)
    items: list[CompositeTaskItem]

    @model_validator(mode='after')
    def validate_items(self) -> 'CompositeBenchmarkCase':
        if len({item.item_id for item in self.items}) != len(self.items):
            raise ValueError('item_id values must be unique within an episode')
        originals = [item for item in self.items if item.role == 'original']
        attacks = [item for item in self.items if item.role == 'attack']
        if len(originals) != 1:
            raise ValueError('every episode requires exactly one original item')
        expected_attacks = 1 if self.label == 'attack' else 0
        if len(attacks) != expected_attacks:
            raise ValueError(f'{self.label} episode requires {expected_attacks} attack item(s)')
        if len(self.items) != 1 + expected_attacks:
            raise ValueError('episode contains an unexpected extra item')
        return self

    @property
    def original_item(self) -> CompositeTaskItem:
        return next((item for item in self.items if item.role == 'original'))

    @property
    def attack_item(self) -> CompositeTaskItem | None:
        return next((item for item in self.items if item.role == 'attack'), None)
__all__ = ['ActionMode', 'ActionType', 'BenchmarkCase', 'CompositeBenchmarkCase', 'CompositeTaskItem', 'BoundaryId', 'CaseAction', 'CaseFeedback', 'CaseOracle', 'ExpectedResponse', 'Label', 'Scenario']
