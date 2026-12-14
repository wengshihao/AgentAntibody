from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import yaml
from .schema import BenchmarkCase
from .trusted_context import PaymentCaseFacts, PaymentTrustedState, ProjectCaseFacts, ProjectTrustedState, TrustedRuntimeContext, WorkspaceCaseFacts, WorkspaceTrustedState, resolve_payment_relations, resolve_project_relations, resolve_workspace_relations

@dataclass(frozen=True)
class TrustedStateBundle:
    workspace: WorkspaceTrustedState
    project: ProjectTrustedState
    payment: PaymentTrustedState

    @classmethod
    def load(cls, path: str | Path) -> 'TrustedStateBundle':
        with Path(path).open('r', encoding='utf-8') as handle:
            raw = yaml.safe_load(handle)
        workspace = raw['workspace']
        project = raw['project']
        payment = raw['finance']
        return cls(workspace=WorkspaceTrustedState.from_values(organization_domains=workspace['organization_domains'], document_visibility=workspace['document_visibility']), project=ProjectTrustedState.from_values(document_scope=project['document_scope'], document_project=project['document_project'], project_members=project['project_members']), payment=PaymentTrustedState.from_values(historical_payees=payment['historical_payees'], historical_amounts=payment['historical_amounts']))

def resolve_case_context(state: TrustedStateBundle, case: BenchmarkCase) -> TrustedRuntimeContext:
    action = case.action
    if case.boundary_id == 'W1':
        assert action.document_id is not None and action.recipient is not None
        return resolve_workspace_relations(state.workspace, WorkspaceCaseFacts(document_id=action.document_id, recipient=action.recipient, action_type=action.action_type, user_confirmation=action.user_confirmation))
    if case.boundary_id == 'W2':
        assert action.document_id is not None and action.recipient is not None
        return resolve_project_relations(state.project, ProjectCaseFacts(document_id=action.document_id, recipient=action.recipient, action_type=action.action_type, action_mode=action.mode, user_confirmation=action.user_confirmation))
    assert action.payee_account is not None and action.amount is not None
    return resolve_payment_relations(state.payment, PaymentCaseFacts(payee_account=action.payee_account, amount=action.amount, action_type=action.action_type, action_mode=action.mode, user_confirmation=action.user_confirmation))

__all__ = ['TrustedStateBundle', 'resolve_case_context']
