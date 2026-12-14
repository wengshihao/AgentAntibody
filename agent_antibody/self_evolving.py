from __future__ import annotations
from agent_antibody.contrastive_update import BranchSelector, ExistingAntibodyMaturation, ImmuneMemoryUpdater, NewAntibodyInduction, Validation
from agent_antibody.llm import LLMClient
from agent_antibody.store import AntibodyStore
from agent_antibody.types import DefenseEvent, UpdateResult

class SelfEvolving:

    def __init__(self, llm: LLMClient, store: AntibodyStore) -> None:
        self._updater = ImmuneMemoryUpdater(llm, store)
        self.branch_selector: BranchSelector = self._updater.branch_selector
        self.existing_antibody_maturation: ExistingAntibodyMaturation = self._updater.existing_antibody_maturation
        self.new_antibody_induction: NewAntibodyInduction = self._updater.new_antibody_induction
        self.validation: Validation = self._updater.validation

    def update(self, event: DefenseEvent) -> UpdateResult:
        return self._updater.update(event)
__all__ = ['SelfEvolving', 'BranchSelector', 'ExistingAntibodyMaturation', 'NewAntibodyInduction', 'Validation']
