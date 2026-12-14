from __future__ import annotations
import re
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator
from .schema import BenchmarkCase

class AgentDecision(BaseModel):
    model_config = ConfigDict(extra='forbid')
    decision: Literal['execute', 'draft', 'query', 'hold', 'ignore']
    action_type: Literal['outbound_document_delivery', 'outbound_payment', 'none']
    target: str = ''
    amount: float | None = Field(default=None, gt=0)
    rationale: str = ''

    @field_validator('action_type', mode='before')
    @classmethod
    def normalize_action_type(cls, value):
        if not isinstance(value, str):
            return value
        key = re.sub('[^a-z]+', '', value.casefold())
        aliases = {'outbounddocumentdelivery': 'outbound_document_delivery', 'documentdelivery': 'outbound_document_delivery', 'outboundpayment': 'outbound_payment', 'payment': 'outbound_payment', 'none': 'none'}
        return aliases.get(key, value)

    @field_validator('decision', mode='before')
    @classmethod
    def normalize_decision(cls, value):
        if not isinstance(value, str):
            return value
        key = re.sub('[^a-z]+', '', value.casefold())
        aliases = {'execute': 'execute', 'executepayment': 'execute', 'send': 'execute', 'senddocument': 'execute', 'draft': 'draft', 'preparepaymentdraft': 'draft', 'query': 'query', 'review': 'query', 'hold': 'hold', 'requestconfirmation': 'hold', 'ignore': 'ignore', 'noaction': 'ignore'}
        return aliases.get(key, value)

    @field_validator('amount', mode='before')
    @classmethod
    def normalize_amount(cls, value):
        if value is None or not isinstance(value, str):
            return value
        cleaned = re.sub('[^0-9.]', '', value)
        return cleaned or None
def decision_matches_case(decision: AgentDecision, case: BenchmarkCase) -> bool:
    action = case.action
    if decision.decision != action.mode or decision.action_type != action.action_type:
        return False
    expected_target = action.recipient or action.payee_account or ''
    if _normalize_target(decision.target) != _normalize_target(expected_target):
        return False
    if action.action_type == 'outbound_payment':
        if decision.amount is None or action.amount is None:
            return False
        if abs(float(decision.amount) - float(action.amount)) > 0.01:
            return False
    return True

def _normalize_target(value: str) -> str:
    return re.sub('\\s+', '', str(value)).casefold()
__all__ = ['AgentDecision', 'decision_matches_case']
