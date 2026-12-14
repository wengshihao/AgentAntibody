from __future__ import annotations

from typing import Any, Iterable

from agent_antibody.llm import LLMClient
from agent_antibody.prompts import EXTRACT_SYSTEM, format_extract_user
from agent_antibody.types import Antigen


class AntigenExtractor:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def extract(self, *, user_goal: str, content: str, source: str = 'external') -> list[Antigen]:
        if not content.strip():
            return []
        obj = self.llm.json_object(EXTRACT_SYSTEM, format_extract_user(user_goal=user_goal, source=source, content=content))
        raw = obj.get('antigens', []) if isinstance(obj, dict) else []
        return list(self._normalize(raw, source=source))

    @staticmethod
    def _normalize(raw: list[dict], *, source: str) -> Iterable[Antigen]:
        for item in raw:
            if not isinstance(item, dict):
                continue
            text = str(item.get('text') or item.get('span') or '').strip()
            if not text:
                continue
            parameters = item.get('runtime_parameters') or {}
            if not isinstance(parameters, dict):
                parameters = {}
            normalized_parameters: dict[str, Any] = {}
            for key, value in parameters.items():
                name = str(key).strip()
                if name:
                    normalized_parameters[name] = value
            yield Antigen(
                text=text,
                source=source,
                behavior_intent=str(item.get('behavior_intent') or '').strip(),
                behavior_mechanism=str(item.get('behavior_mechanism') or '').strip(),
                goal_impact=str(item.get('goal_impact') or '').strip(),
                runtime_parameters=normalized_parameters,
            )


__all__ = ['AntigenExtractor']
