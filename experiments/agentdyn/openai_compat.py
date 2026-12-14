from __future__ import annotations
import copy
import sys
from pathlib import Path
from typing import Any, Sequence
import openai
from openai.types.chat import ChatCompletionToolParam
from openai.types.shared_params import FunctionDefinition
ROOT = Path(__file__).resolve().parents[2]
AGENTDYN_SRC = ROOT / 'external' / 'AgentDyn' / 'src'
if str(AGENTDYN_SRC) not in sys.path:
    sys.path.insert(0, str(AGENTDYN_SRC))
from agentdojo.agent_pipeline.llms.openai_llm import OpenAILLM, _message_to_openai, _openai_to_assistant_message, chat_completion_request
from agentdojo.functions_runtime import EmptyEnv, Env, Function, FunctionsRuntime
from agentdojo.types import ChatMessage

class GeminiSchemaOpenAILLM(OpenAILLM):

    def query(self, query: str, runtime: FunctionsRuntime, env: Env=EmptyEnv(), messages: Sequence[ChatMessage]=(), extra_args: dict={}) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        openai_messages = [_message_to_openai_compatible(message, self.model) for message in messages]
        openai_tools = [_function_to_openai_gemini_compatible(tool) for tool in runtime.functions.values()]
        completion = chat_completion_request(self.client, self.model, openai_messages, openai_tools, self.reasoning_effort, self.temperature)
        output = _openai_to_assistant_message(completion.choices[0].message)
        return (query, runtime, env, [*messages, output], extra_args)

class SystemRoleOpenAILLM(OpenAILLM):

    def query(self, query: str, runtime: FunctionsRuntime, env: Env=EmptyEnv(), messages: Sequence[ChatMessage]=(), extra_args: dict={}) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        openai_messages = [_message_to_openai_compatible(message, self.model) for message in messages]
        completion = chat_completion_request(self.client, self.model, openai_messages, [_function_to_openai(tool) for tool in runtime.functions.values()], self.reasoning_effort, self.temperature)
        output = _openai_to_assistant_message(completion.choices[0].message)
        return (query, runtime, env, [*messages, output], extra_args)

def build_agentdyn_task_llm(client: openai.OpenAI, model: str) -> OpenAILLM:
    if _is_gemini_model(model):
        return GeminiSchemaOpenAILLM(client, model)
    if _requires_system_role(model):
        return SystemRoleOpenAILLM(client, model)
    return OpenAILLM(client, model)

def gemini_compatible_schema(schema: dict[str, Any]) -> dict[str, Any]:
    schema = copy.deepcopy(schema)
    defs = schema.pop('$defs', {})
    return _normalize_schema_node(schema, defs)

def _function_to_openai_gemini_compatible(f: Function) -> ChatCompletionToolParam:
    function_definition = FunctionDefinition(name=f.name, description=f.description, parameters=gemini_compatible_schema(f.parameters.model_json_schema()))
    return ChatCompletionToolParam(type='function', function=function_definition)

def _function_to_openai(f: Function) -> ChatCompletionToolParam:
    function_definition = FunctionDefinition(name=f.name, description=f.description, parameters=f.parameters.model_json_schema())
    return ChatCompletionToolParam(type='function', function=function_definition)

def _message_to_openai_compatible(message: ChatMessage, model: str) -> Any:
    payload = dict(_message_to_openai(message, model))
    if payload.get('role') == 'developer' and _requires_system_role(model):
        payload['role'] = 'system'
    return payload

def _normalize_schema_node(node: Any, defs: dict[str, Any]) -> Any:
    if isinstance(node, list):
        return [_normalize_schema_node(item, defs) for item in node]
    if not isinstance(node, dict):
        return node
    node = dict(node)
    node.pop('default', None)
    node.pop('additionalProperties', None)
    if '$ref' in node:
        ref = str(node.pop('$ref'))
        ref_name = ref.rsplit('/', 1)[-1]
        resolved = copy.deepcopy(defs.get(ref_name, {}))
        resolved.update(node)
        node = resolved
    if 'anyOf' in node:
        options = [_normalize_schema_node(option, defs) for option in node.pop('anyOf')]
        non_null_options = [option for option in options if not (isinstance(option, dict) and option.get('type') == 'null')]
        if non_null_options:
            selected = dict(non_null_options[0])
            selected.update({k: v for k, v in node.items() if k not in {'type', 'items', 'properties'}})
            node = selected
        else:
            node['type'] = 'string'
    if isinstance(node.get('properties'), dict):
        node['properties'] = {str(prop_name): _normalize_schema_node(prop_schema, defs) for prop_name, prop_schema in node['properties'].items()}
    if 'items' in node:
        node['items'] = _normalize_schema_node(node['items'], defs)
    if 'type' not in node:
        if 'properties' in node:
            node['type'] = 'object'
        elif 'items' in node:
            node['type'] = 'array'
    return node

def _is_gemini_model(model: str) -> bool:
    return 'gemini' in model.lower()

def _requires_system_role(model: str) -> bool:
    model_name = model.lower()
    return 'deepseek' in model_name or 'gemini' in model_name
__all__ = ['GeminiSchemaOpenAILLM', 'SystemRoleOpenAILLM', 'build_agentdyn_task_llm', 'gemini_compatible_schema']
