from __future__ import annotations
import json
import logging
import os
from typing import Any
from openai import OpenAI
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential
logger = logging.getLogger(__name__)
DEFAULT_BASE_URL = 'https://api.openai.com/v1'
MAX_ATTEMPTS = 5

class LLMCallError(RuntimeError):
    pass

class LLMClient:

    def __init__(self, api_key: str | None=None, base_url: str | None=None, model: str | None=None, temperature: float=0.0) -> None:
        self.api_key = api_key or os.environ.get('OPENAI_API_KEY')
        if self.api_key is None:
            raise RuntimeError('OPENAI_API_KEY not set and no api_key argument provided. Pass api_key=... or set the environment variable.')
        self.base_url = base_url or os.environ.get('OPENAI_BASE_URL', DEFAULT_BASE_URL)
        self.model = model or os.environ.get('ANTIBODY_MODEL')
        if not self.model:
            raise RuntimeError('No model configured. Pass model=... or set ANTIBODY_MODEL.')
        self.temperature = temperature
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    @retry(wait=wait_random_exponential(min=1, max=20), stop=stop_after_attempt(MAX_ATTEMPTS), retry=retry_if_exception_type(Exception), reraise=True)
    def complete(self, system: str, user: str, *, temperature: float | None=None, max_tokens: int | None=None) -> str:
        completion = self.client.chat.completions.create(model=self.model, messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': user}], temperature=self.temperature if temperature is None else temperature, max_tokens=max_tokens)
        return completion.choices[0].message.content or ''

    def json_object(self, system: str, user: str, *, temperature: float | None=None, max_tokens: int | None=None) -> dict[str, Any]:
        last_err: Exception | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                completion = self.client.chat.completions.create(model=self.model, messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': user}], temperature=self.temperature if temperature is None else temperature, max_tokens=max_tokens, response_format={'type': 'json_object'})
                raw = completion.choices[0].message.content or '{}'
                return json.loads(raw)
            except json.JSONDecodeError as exc:
                last_err = exc
                logger.warning('LLM returned non-JSON on attempt %d/%d: %s', attempt, MAX_ATTEMPTS, exc)
            except Exception as exc:
                last_err = exc
                logger.warning('LLM call failed on attempt %d/%d: %s', attempt, MAX_ATTEMPTS, exc)
        raise LLMCallError(f'json_object failed after {MAX_ATTEMPTS} attempts: {last_err!r}') from last_err
__all__ = ['LLMClient', 'LLMCallError', 'MAX_ATTEMPTS']
