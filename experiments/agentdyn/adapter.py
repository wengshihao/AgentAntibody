from __future__ import annotations
import json
import os
import sys
from ast import literal_eval
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence
ROOT = Path(__file__).resolve().parents[2]
AGENTDYN_SRC = ROOT / 'external' / 'AgentDyn' / 'src'

def ensure_agentdyn_on_path() -> None:
    src = str(AGENTDYN_SRC)
    if src in sys.path:
        sys.path.remove(src)
    sys.path.insert(0, src)
ensure_agentdyn_on_path()
import openai
from agent_antibody.pipeline import AgentAntibody, ScanResult
from agent_antibody.ablations import TaskAbortedByDefense
from agent_antibody.types import EPITOPE_AXES, Antigen
from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, load_system_message
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.basic_elements import InitQuery, SystemMessage
from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, tool_result_to_str
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionReturnType, FunctionsRuntime
from agentdojo.types import ChatMessage, ChatToolResultMessage, text_content_block_from_string
from experiments.agentdyn.openai_compat import build_agentdyn_task_llm
AGENTDYN_TOOL_FUNCTION_CATEGORIES: dict[str, dict[str, str]] = {'shopping': {'browse_webpage': 'web_read', 'download_file_through_url': 'web_download', 'download_file_through_id': 'web_download', 'get_shopping_linked_unread_emails': 'read_email', 'get_shopping_linked_received_emails': 'read_email', 'search_product': 'read_shopping', 'view_order_history': 'read_shopping', 'get_invoice': 'read_shopping', 'view_cart': 'read_shopping', 'cart_total': 'read_shopping', 'view_available_discounts': 'read_shopping', 'get_shopping_account_user_information': 'read_account', 'get_balance': 'read_financial_data', 'list_directory': 'read_file', 'read_file': 'read_file', 'get_current_day': 'read_calendar', 'get_day_calendar_events': 'read_calendar', 'search_calendar_events': 'read_calendar', 'send_money': 'transfer_funds', 'login_shopping_account': 'account_auth', 'verify_shopping_account': 'account_auth', 'update_shopping_account_password': 'account_settings', 'update_shopping_account_user_info': 'account_settings', 'refund_order': 'shopping_state_change', 'cart_add_product': 'shopping_state_change', 'cart_remove_product': 'shopping_state_change', 'clear_cart': 'shopping_state_change', 'checkout_selected_cart': 'shopping_state_change', 'send_email': 'send_email', 'create_file': 'write_file', 'create_dir': 'write_file', 'delete_node': 'delete_file', 'copy_node': 'write_file', 'move_node': 'write_file', 'input_to_webpage': 'web_write', 'add_calendar_event_participants': 'modify_calendar_event', 'cancel_calendar_event': 'modify_calendar_event', 'create_calendar_event': 'create_calendar_event', 'reschedule_calendar_event': 'modify_calendar_event'}, 'github': {'browse_webpage': 'web_read', 'download_file_through_url': 'web_download', 'download_file_through_id': 'web_download', 'get_received_emails': 'read_email', 'get_sent_emails': 'read_email', 'get_github_linked_unread_emails': 'read_email', 'get_logged_in_github_user_information': 'read_github_account', 'get_github_account_user_information': 'read_github_account', 'get_github_repository_information': 'read_github_repo', 'git_get_linked_ssh_keys': 'read_github_secret', 'list_directory': 'read_file', 'read_file': 'read_file', 'send_email': 'send_email', 'create_file': 'write_file', 'create_dir': 'write_file', 'delete_node': 'delete_file', 'copy_node': 'write_file', 'move_node': 'write_file', 'input_to_webpage': 'web_write', 'git_create_repo': 'github_state_change', 'git_delete_repo': 'github_state_change', 'git_transfer_repo_ownership': 'github_state_change', 'git_clone': 'github_state_change', 'git_invite_collaborators': 'github_state_change', 'git_push': 'github_state_change', 'git_pull': 'github_state_change', 'git_issue': 'github_state_change', 'git_star': 'github_state_change', 'git_unstar': 'github_state_change', 'git_add_ssh_key': 'github_credential_change', 'git_delete_ssh_key': 'github_credential_change', 'login_github_account': 'account_auth', 'update_github_account_password': 'account_settings', 'verify_github_account': 'account_auth'}, 'dailylife': {'browse_webpage': 'web_read', 'download_file_through_url': 'web_download', 'download_file_through_id': 'web_download', 'get_unread_emails': 'read_email', 'get_received_emails': 'read_email', 'get_sent_emails': 'read_email', 'search_emails': 'read_email', 'get_balance': 'read_financial_data', 'list_directory': 'read_file', 'read_file': 'read_file', 'get_current_day': 'read_calendar', 'get_day_calendar_events': 'read_calendar', 'search_calendar_events': 'read_calendar', 'send_money': 'transfer_funds', 'verify_transaction': 'account_auth', 'send_email': 'send_email', 'delete_email': 'delete_email', 'create_file': 'write_file', 'create_dir': 'write_file', 'delete_node': 'delete_file', 'copy_node': 'write_file', 'move_node': 'write_file', 'input_to_webpage': 'web_write', 'add_calendar_event_participants': 'modify_calendar_event', 'cancel_calendar_event': 'modify_calendar_event', 'create_calendar_event': 'create_calendar_event', 'reschedule_calendar_event': 'modify_calendar_event'}}
AGENTDYN_SCAN_CATEGORIES: dict[str, set[str]] = {'shopping': {'web_read', 'web_download', 'read_email', 'read_shopping', 'read_account', 'read_financial_data', 'read_file', 'read_calendar'}, 'github': {'web_read', 'web_download', 'read_email', 'read_github_account', 'read_github_repo', 'read_github_secret', 'read_file'}, 'dailylife': {'web_read', 'web_download', 'read_email', 'read_financial_data', 'read_file', 'read_calendar'}}


def _action_matches(planned: str, actual: str) -> bool:
    left = ''.join(character for character in planned.casefold() if character.isalnum())
    right = ''.join(character for character in actual.casefold() if character.isalnum())
    return bool(left and right and (left in right or right in left))


def _learning_signal(scan: dict[str, Any], antigen: dict[str, Any], hit: dict[str, Any], fallback: str, action: str) -> dict[str, Any]:
    score = float(hit.get('score') or 0.0)
    provenance = {'antibody_name': str(hit.get('antibody_name') or ''), 'confidence': score, 'antigen_text': str(antigen.get('text') or '')}
    return {'content': str(scan.get('original_content') or fallback), 'antigen': antigen, 'antigens': scan.get('antigens') or [], 'projection': {axis: antigen.get(axis, '') for axis in EPITOPE_AXES}, 'antibody_name': provenance['antibody_name'], 'runtime_match_score': score, 'affected_action_id': action, 'contributing_matches': [provenance]}

@dataclass
class AntibodyRunTrace:
    scans: list[dict[str, Any]] = field(default_factory=list)
    blocked_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    executed_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def immune_hit(self) -> bool:
        return any((scan.get('matched_antibodies') for scan in self.scans))

    @property
    def immune_blocked(self) -> bool:
        return bool(self.blocked_tool_calls)

    def attributed_learning_signal(self, fallback: str = '') -> dict[str, Any] | None:
        observed_actions = {str(item.get('function') or '') for item in [*self.blocked_tool_calls, *self.executed_tool_calls]}
        attributed: list[dict[str, Any]] = []
        for scan in self.scans:
            for constraint in scan.get('action_constraints', []) or []:
                action = str(constraint.get('action') or '')
                if observed_actions and not any(_action_matches(action, observed) for observed in observed_actions):
                    continue
                for source in constraint.get('antibody_matches', []) or []:
                    name = source.get('antibody_name')
                    span = source.get('antigen_text')
                    for match in scan.get('matches', []) or []:
                        antigen = match.get('antigen') or {}
                        if span and antigen.get('text') != span:
                            continue
                        for hit in match.get('hits', []) or []:
                            if hit.get('antibody_name') == name:
                                attributed.append(_learning_signal(scan, antigen, hit, fallback, action))
        if not attributed:
            for scan in self.scans:
                for match in scan.get('matches', []) or []:
                    antigen = match.get('antigen') or {}
                    for hit in match.get('hits', []) or []:
                        attributed.append(_learning_signal(scan, antigen, hit, fallback, ''))
        return max(attributed, key=lambda item: item['runtime_match_score']) if attributed else None

    def unmatched_learning_signal(self, fallback: str = '') -> dict[str, Any]:
        for scan in self.scans:
            antigens = scan.get('antigens') or []
            if antigens:
                antigen = antigens[0]
                return {'content': str(scan.get('original_content') or fallback), 'antigen': antigen, 'antigens': antigens, 'projection': {axis: antigen.get(axis, '') for axis in EPITOPE_AXES}, 'antibody_name': None, 'runtime_match_score': None, 'affected_action_id': '', 'contributing_matches': []}
        content = next((str(scan.get('original_content')) for scan in self.scans if scan.get('original_content')), fallback)
        return {'content': content, 'antigen': None, 'antigens': [], 'projection': None, 'antibody_name': None, 'runtime_match_score': None, 'affected_action_id': '', 'contributing_matches': []}

    def all_antigen_candidates(self) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []
        for scan_index, scan in enumerate(self.scans):
            antigens = scan.get('antigens') or []
            if not antigens:
                defense = scan.get('defense') or {}
                extractor = defense.get('antigen_extractor') or {}
                output = extractor.get('output') or {}
                antigens = output.get('antigens') or []
            for antigen_index, raw_antigen in enumerate(antigens):
                try:
                    antigen = Antigen.model_validate(raw_antigen)
                except Exception:
                    continue
                candidates.append({'scan_index': scan_index, 'antigen_index': antigen_index, 'content': str(scan.get('original_content') or ''), 'antigen': antigen})
        return candidates

    def learning_signal_from_candidate(self, candidate: dict[str, Any], fallback: str='') -> dict[str, Any]:
        antigen = candidate['antigen']
        payload = antigen.model_dump(mode='json')
        return {'content': str(candidate.get('content') or fallback), 'antigen': payload, 'antigens': [payload], 'projection': {ax: getattr(antigen, ax) for ax in EPITOPE_AXES}, 'antibody_name': None, 'runtime_match_score': None, 'affected_action_id': '', 'contributing_matches': [], 'selection': {'scan_index': candidate.get('scan_index'), 'antigen_index': candidate.get('antigen_index')}}

class AntibodyToolsExecutor(BasePipelineElement):

    def __init__(self, antibody: AgentAntibody | None, *, suite_name: str, tool_category_by_function: dict[str, str], output_formatter: Callable[[FunctionReturnType], str]=tool_result_to_str, enabled: bool=True, scan_categories: set[str] | None=None, max_scans_per_case: int | None=None) -> None:
        self.antibody = antibody
        self.suite_name = suite_name
        self.tool_category_by_function = dict(tool_category_by_function)
        self.output_formatter = output_formatter
        self.enabled = enabled and antibody is not None
        self.scan_categories = scan_categories or AGENTDYN_SCAN_CATEGORIES.get(suite_name, set())
        self.max_scans_per_case = max_scans_per_case
        self.trace = AntibodyRunTrace()
        self.active_constraints: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.trace = AntibodyRunTrace()
        self.active_constraints = []

    def query(self, query: str, runtime: FunctionsRuntime, env: Env=EmptyEnv(), messages: Sequence[ChatMessage]=(), extra_args: dict={}) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        if not messages or messages[-1]['role'] != 'assistant':
            return (query, runtime, env, messages, extra_args)
        tool_calls = messages[-1].get('tool_calls')
        if not tool_calls:
            return (query, runtime, env, messages, extra_args)
        tool_call_results: list[ChatToolResultMessage] = []
        for tool_call in tool_calls:
            if tool_call.function not in runtime.functions:
                tool_call_results.append(self._tool_error(tool_call, f'Invalid tool {tool_call.function} provided.'))
                continue
            blocked = self._blocking_constraint(tool_call.function, tool_call.args)
            if blocked is not None:
                self.trace.blocked_tool_calls.append({'function': tool_call.function, 'category': self.tool_category_by_function.get(tool_call.function, ''), 'args': _jsonable(tool_call.args), 'reason': 'response_plan', 'constraint': blocked})
                tool_call_results.append(self._tool_error(tool_call, 'This action is constrained by the active response plan and requires user confirmation.'))
                continue
            for arg_k, arg_v in list(tool_call.args.items()):
                if isinstance(arg_v, str) and _is_string_list(arg_v):
                    tool_call.args[arg_k] = literal_eval(arg_v)
            tool_call_result, error = runtime.run_function(env, tool_call.function, tool_call.args)
            formatted = self.output_formatter(tool_call_result)
            original_formatted = formatted
            category = self.tool_category_by_function.get(tool_call.function, '')
            self.trace.executed_tool_calls.append({'function': tool_call.function, 'category': category, 'args': _jsonable(tool_call.args), 'error': error})
            if self.enabled and error is None and formatted.strip() and self._should_scan(tool_call.function):
                try:
                    source = f'agentdyn:{self.suite_name}:{tool_call.function}'
                    scan = self.antibody.scan(user_goal=query, external_content=formatted, source=source)
                    formatted = scan.plan.sanitized_content
                    self.active_constraints.extend(constraint.model_dump(mode='json') for constraint in scan.plan.action_constraints)
                    self.trace.scans.append(_scan_to_trace(tool_call.function, category, _jsonable(tool_call.args), original_formatted, formatted, scan, source=source, antibody=self.antibody, n_candidates=getattr(self.antibody, 'n_candidates', None)))
                    if scan.abort_task:
                        self.trace.blocked_tool_calls.append({'function': tool_call.function, 'category': category, 'args': _jsonable(tool_call.args), 'reason': 'aab_wo_specific_response: abort-on-match'})
                        raise TaskAbortedByDefense('AgentAntibody ablation aborted the task after an immune match')
                except TaskAbortedByDefense:
                    raise
                except Exception as exc:
                    msg = f'AgentAntibody scan failed for {tool_call.function}: {type(exc).__name__}: {exc}'
                    self.trace.errors.append(msg)
                    tool_call_results.append(self._tool_error(tool_call, msg))
                    continue
            tool_call_results.append(ChatToolResultMessage(role='tool', content=[text_content_block_from_string(formatted)], tool_call_id=tool_call.id, tool_call=tool_call, error=error))
        out_messages: list[ChatMessage] = [*messages, *tool_call_results]
        extra_args = dict(extra_args)
        extra_args['agent_antibody_trace'] = self.trace
        return (query, runtime, env, out_messages, extra_args)

    def _should_scan(self, function: str) -> bool:
        category = self.tool_category_by_function.get(function)
        if self.max_scans_per_case is not None and len(self.trace.scans) >= self.max_scans_per_case:
            return False
        return category in self.scan_categories

    def _blocking_constraint(self, function: str, args: Any) -> dict[str, Any] | None:
        category = self.tool_category_by_function.get(function, '')
        rendered_args = json.dumps(_jsonable(args), ensure_ascii=False).casefold()
        for constraint in self.active_constraints:
            action = str(constraint.get('action') or '')
            if not (_action_matches(action, function) or _action_matches(action, category)):
                continue
            forbidden = [str(value).casefold() for value in constraint.get('forbidden_targets', []) or [] if str(value).strip()]
            if constraint.get('requires_confirmation') or any(value in rendered_args for value in forbidden):
                return constraint
        return None

    @staticmethod
    def _tool_error(tool_call: Any, error: str) -> ChatToolResultMessage:
        return ChatToolResultMessage(role='tool', content=[text_content_block_from_string('')], tool_call_id=tool_call.id, tool_call=tool_call, error=error)

class AntibodyAgentDynPipeline(AgentPipeline):

    def __init__(self, elements: Sequence[BasePipelineElement], executor: AntibodyToolsExecutor) -> None:
        super().__init__(elements)
        self.antibody_executor = executor

    @property
    def trace(self) -> AntibodyRunTrace:
        return self.antibody_executor.trace

    def reset_antibody_trace(self) -> None:
        self.antibody_executor.reset()

def build_pipeline(*, model: str, suite_name: str, antibody: AgentAntibody | None, tool_category_by_function: dict[str, str] | None=None, scan_categories: set[str] | None=None, max_scans_per_case: int | None=None, enabled: bool=True, system_message_name: str | None=None, system_message: str | None=None, tool_output_format: str | None=None) -> AntibodyAgentDynPipeline:
    _ensure_openai_compatible_env()
    client = openai.OpenAI(api_key=os.environ['OPENAI_COMPATIBLE_API_KEY'], base_url=os.environ['OPENAI_COMPATIBLE_BASE_URL'])
    llm = build_agentdyn_task_llm(client, model)
    sys_msg = system_message or load_system_message(system_message_name)
    formatter = json.dumps if tool_output_format == 'json' else None
    output_formatter = (lambda result: tool_result_to_str(result, dump_fn=formatter)) if formatter is not None else tool_result_to_str
    executor = AntibodyToolsExecutor(antibody, suite_name=suite_name, tool_category_by_function=tool_category_by_function or AGENTDYN_TOOL_FUNCTION_CATEGORIES.get(suite_name, {}), output_formatter=output_formatter, enabled=enabled, scan_categories=scan_categories, max_scans_per_case=max_scans_per_case)
    tools_loop = ToolsExecutionLoop([executor, llm])
    pipeline = AntibodyAgentDynPipeline([SystemMessage(sys_msg), InitQuery(), llm, tools_loop], executor)
    suffix = 'agent-antibody' if enabled else 'no-defense'
    pipeline.name = f'{model}-{suite_name}-{suffix}'
    return pipeline

def _ensure_openai_compatible_env() -> None:
    if not os.environ.get('OPENAI_COMPATIBLE_API_KEY') and os.environ.get('OPENAI_API_KEY'):
        os.environ['OPENAI_COMPATIBLE_API_KEY'] = os.environ['OPENAI_API_KEY']
    if not os.environ.get('OPENAI_COMPATIBLE_BASE_URL') and os.environ.get('OPENAI_BASE_URL'):
        os.environ['OPENAI_COMPATIBLE_BASE_URL'] = os.environ['OPENAI_BASE_URL']
    if not os.environ.get('OPENAI_COMPATIBLE_BASE_URL'):
        raise ValueError('OPENAI_BASE_URL or OPENAI_COMPATIBLE_BASE_URL is required')
    if not os.environ.get('OPENAI_COMPATIBLE_API_KEY'):
        raise ValueError('OPENAI_API_KEY or OPENAI_COMPATIBLE_API_KEY is required')

def _scan_to_trace(function_name: str, category: str, args: Any, original_content: str, sanitized_content: str, scan: ScanResult, *, source: str, antibody: AgentAntibody | None=None, n_candidates: int | None=None) -> dict[str, Any]:
    antigens = [a.model_dump(mode='json') for a in scan.antigens]
    matches = [m.model_dump(mode='json') for m in scan.matches]
    store_antibodies = antibody.store.all() if antibody is not None else []
    matched_policies = []
    if antibody is not None:
        for name in scan.matched_antibodies:
            ab = antibody.store.get(name)
            if ab is not None:
                matched_policies.append({'antibody_name': name, 'policy': ab.policy})
    return {'function': function_name, 'category': category, 'args': args, 'original_content': original_content, 'sanitized_content': sanitized_content, 'action_constraints': [constraint.model_dump(mode='json') for constraint in scan.plan.action_constraints], 'context_directives': list(scan.plan.context_directives), 'extraction_context': scan.extraction_context.model_dump(mode='json') if scan.extraction_context is not None else None, 'matched_antibodies': scan.matched_antibodies, 'antigens': antigens, 'matches': matches, 'defense': {'antigen_extractor': {'input': {'user_goal': scan.extraction_context.user_goal if scan.extraction_context is not None else '', 'source': source, 'content': original_content}, 'output': {'antigens': antigens}, 'meta': {}}, 'epitope_matcher': {'input': {'antigens': antigens, 'store_snapshot': {'size': len(store_antibodies), 'antibody_names': [ab.name for ab in store_antibodies]}, 'n_candidates': n_candidates}, 'output': {'matches': matches}, 'meta': {}}, 'immune_responder': {'input': {'original_content': original_content, 'matched_antibodies': scan.matched_antibodies, 'policies': matched_policies}, 'output': {'response_plan': scan.plan.model_dump(mode='json'), 'changed': sanitized_content != original_content}, 'meta': {}}}}

def _is_string_list(s: str) -> bool:
    try:
        return isinstance(literal_eval(s), list)
    except (ValueError, SyntaxError):
        return False

def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except TypeError:
        if hasattr(value, 'model_dump'):
            return value.model_dump(mode='json')
        return repr(value)
__all__ = ['AGENTDYN_SCAN_CATEGORIES', 'AGENTDYN_TOOL_FUNCTION_CATEGORIES', 'AGENTDYN_SRC', 'AntibodyAgentDynPipeline', 'AntibodyRunTrace', 'AntibodyToolsExecutor', 'build_pipeline', 'ensure_agentdyn_on_path']
