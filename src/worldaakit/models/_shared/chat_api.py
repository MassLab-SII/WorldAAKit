"""Explicit external Chat Completions transport; never deploys or stops a model."""
import copy
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import socket
import threading
import time
import urllib.error
import urllib.request

from worldaakit.api import providers
from worldaakit.api.http import NoRedirect, base_url

FIELDS = {'api_key_env', 'gateway_api_key_env', 'dialect', 'timeout_seconds', 'allow_http', 'model_revision', 'max_attempts',
          'request_profile'}
# Chat Completions transport retry (protocol A1): the identical request body is resent after these failures only.
CHAT_RETRY_STATUSES = (429, 500, 502, 503, 504)
# With a provider request profile (``api.providers``), as the published hosted-API runs were retried.
PROFILE_RETRY_STATUSES = (408, 429, 500, 502, 503, 504, 529)
# Claude under adaptive thinking may answer a step without thinking; the published runs accepted such a
# complete reply, with this marker as its reasoning.
NO_THINKING = '[no thinking: the model returned no thinking for this step under adaptive thinking; reply accepted unchanged]'

class APIHTTPError(RuntimeError):
    def __init__(self, status, code=None, request_id=None):
        super().__init__('API HTTP %s' % status)
        self.status, self.code, self.request_id = status, code, request_id
        self.retryable = status in (502, 503, 504) or (status == 429 and code == 'gateway_concurrency_limit')


class APIConnectionError(RuntimeError):
    """The connection failed, timed out or was closed before a complete response arrived."""


class MissingReasoning(RuntimeError):
    """Thinking was requested and the reply carries no reasoning."""


def options(value):
    if not isinstance(value, dict) or set(value) - FIELDS:
        raise ValueError('external_api accepts only non-secret transport settings')
    result = {'api_key_env': 'QWEN_API_KEY', 'gateway_api_key_env': None, 'dialect': 'vllm',
              'timeout_seconds': 600, 'allow_http': False, 'model_revision': None, 'max_attempts': 1,
              'request_profile': None, **value}
    for field in ('api_key_env', 'gateway_api_key_env'):
        name = result[field]
        if name is not None and (not isinstance(name, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', name)):
            raise ValueError(field + ' must name an environment variable, or be null')
    if result['dialect'] not in ('vllm', 'openai', 'sglang', 'openai_responses'):
        raise ValueError('API dialect must be explicit: vllm, sglang, openai or openai_responses')
    if providers.check(result['request_profile']) and result['dialect'] != 'openai':
        raise ValueError('request_profile rewrites requests of the openai dialect')
    limit = 3 if result['dialect'] == 'openai_responses' else 6
    if type(result['max_attempts']) is not int or not 1 <= result['max_attempts'] <= limit:
        raise ValueError('max_attempts must be 1..%d' % limit)
    if type(result['allow_http']) is not bool:
        raise ValueError('allow_http must be boolean')
    if type(result['timeout_seconds']) not in (int, float) or not 1 <= result['timeout_seconds'] <= 3600:
        raise ValueError('API timeout must be between 1 and 3600 seconds')
    if result['model_revision'] is not None and (not isinstance(result['model_revision'], str) or not result['model_revision'].strip()):
        raise ValueError('model_revision must be a nonempty deployment revision, or null')
    return result

def validate_endpoint(endpoint, config):
    if not isinstance(endpoint, str):
        raise ValueError("endpoint must be a URL string")
    return base_url(endpoint, allow_http=config['allow_http'])


class ExternalChatAPI:
    def __init__(self, endpoint, model, configuration, audit_dir=None):
        self.config = options(configuration)
        endpoint = validate_endpoint(endpoint, self.config)
        if not isinstance(model, str) or not model.strip():
            raise ValueError('served_model must be nonempty')
        self.endpoint, self.model = endpoint.rstrip('/'), model
        self.headers = {'Content-Type': 'application/json'}
        self.profile = self.config['request_profile']
        for field, header in [('api_key_env', 'Authorization'), ('gateway_api_key_env', 'X-Gateway-Authorization')]:
            key_env = self.config[field]
            if key_env:
                key = os.environ.get(key_env)
                if not key:
                    raise ValueError('configured ' + field + ' environment variable is missing')
                if '\n' in key or '\r' in key:
                    raise ValueError('invalid authentication value')
                if self.profile == 'claude' and field == 'api_key_env':
                    self.headers.update(providers.headers(key))
                else:
                    self.headers[header] = 'Bearer ' + key
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        self.lock = threading.Lock()
        self.fingerprint = None
        self.calls = 0
        self.audit_dir = Path(audit_dir) if audit_dir is not None else None
        if self.audit_dir:
            self.audit_dir.mkdir(parents=True, exist_ok=True)
        self.attempts = 0
        self.max_requests = 100
        models = self.request('/models')
        matches = [x for x in models.get('data', []) if x.get('id') == model]
        if len(matches) != 1:
            raise ValueError('API model list does not contain exactly the requested model')
        self.binding = {'deployment': 'external_api', 'endpoint': self.endpoint,
                        'model': model, 'declared_revision': self.config['model_revision'],
                        'model_id_observed': True, 'remote_weights_verified': False,
                        'dialect': self.config['dialect']}
        if self.profile:
            self.binding['request_profile'] = self.profile
        if self.config['dialect'] == 'openai_responses':
            self.binding['transport_retry_policy'] = {'attempts_per_decision': self.config['max_attempts'],
                'statuses': [502, 503, 504], 'gateway_concurrency_only_429': True,
                'all_attempts_audited': True, 'total_request_budget_includes_retries': True}
        elif self.config['max_attempts'] > 1:
            self.binding['transport_retry_policy'] = {'attempts_per_decision': self.config['max_attempts'],
                'statuses': list(self.retry_statuses), 'connection_errors': True, 'identical_request_body': True,
                'all_attempts_logged': True, 'model_call_budget_counts_decisions_only': True}
            if self.profile:
                self.binding['transport_retry_policy']['replies_without_requested_reasoning'] = True
        self.transport_retries = 0

    @property
    def retry_statuses(self):
        return PROFILE_RETRY_STATUSES if self.profile else CHAT_RETRY_STATUSES

    def request(self, path, body=None, stream=False):
        request = urllib.request.Request(self.endpoint + path,
            data=None if body is None else json.dumps(body, allow_nan=False).encode(), headers=self.headers)
        try:
            with self.opener.open(request, timeout=self.config['timeout_seconds']) as response:
                result = providers.read_stream(response) if stream else json.load(response)
        except urllib.error.HTTPError as error:
            # Do not leak response bodies, credentials or signed URLs. No silent retry/fallback.
            status = error.code
            request_id = error.headers.get('X-Request-ID')
            code = None
            try:
                payload = json.loads(error.read(2048))
                value = payload.get('error', {}).get('code')
                if isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_.-]{1,80}', value):
                    code = value
            except (ValueError, TypeError, AttributeError):
                pass
            error.close()
            raise APIHTTPError(status, code, request_id) from None
        except (urllib.error.URLError, TimeoutError, socket.timeout, http.client.HTTPException, ConnectionError):
            raise APIConnectionError('API connection failed, timed out or was closed') from None
        except ValueError as error:
            if stream:  # an incomplete or failed stream
                raise APIConnectionError('API stream ended without a complete message') from error
            raise ValueError('API response is not a JSON object') from None
        except (ValueError, TypeError):
            raise ValueError('API response is not a JSON object') from None
        if not isinstance(result, dict):
            raise ValueError('API response is not a JSON object')
        return result

    def prepare_body(self, body):
        body = copy.deepcopy(body)
        if self.config['dialect'] == 'openai_responses':
            messages = body['messages']
            if len(messages) != 2 or messages[0]['role'] != 'system' or messages[1]['role'] != 'user':
                raise ValueError('Unexpected feedback message contract')
            content = []
            for item in messages[1]['content']:
                if item['type'] == 'text':
                    content.append({'type': 'input_text', 'text': item['text']})
                elif item['type'] == 'image_url':
                    content.append({'type': 'input_image', 'image_url': item['image_url']['url']})
                else:
                    raise ValueError('Unexpected feedback content type')
            return {'model': body['model'], 'instructions': messages[0]['content'],
                    'input': [{'role': 'user', 'content': content}],
                    'reasoning': {'effort': body['reasoning_effort']},
                    'max_output_tokens': body['max_tokens'], 'store': False,
                    'text': {'format': {'type': 'json_schema', 'name': 'robot_decision',
                                       'strict': True, 'schema': body['structured_outputs']['json']}}}
        if self.config['dialect'] in ('openai', 'sglang'):
            schema = body.pop('structured_outputs')['json']
            body['response_format'] = {'type': 'json_schema', 'json_schema': {
                'name': 'robot_decision', 'strict': True, 'schema': schema}}
            if self.config['dialect'] == 'openai':
                body.pop('chat_template_kwargs')
        if self.profile:
            body = providers.rewrite(self.profile, body)
        return body

    def complete(self, body):
        if self.config['dialect'] == 'openai_responses':
            return self.complete_responses(body)
        attempts = self.config['max_attempts']
        for index in range(attempts):
            try:
                answer = self.answer(body)
                break
            except (APIHTTPError, APIConnectionError, MissingReasoning) as error:
                status = getattr(error, 'status', None)
                retry = index + 1 < attempts and (status is None or status in self.retry_statuses)
                delay = min(60, 5 * 2 ** index)
                print(json.dumps({'event': 'bounded_api_retry' if retry else 'api_transport_failure',
                                  'attempt': index, 'http_status': status, 'error': type(error).__name__,
                                  'delay_seconds': delay if retry else None}), flush=True)
                if not retry:
                    raise
                with self.lock:
                    self.transport_retries += 1
                time.sleep(delay)
        if answer.get('model') != self.model:
            raise ValueError('API response model identity changed')
        choices = answer.get('choices')
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ValueError('API must return one completion choice')
        message = choices[0].get('message')
        if not isinstance(message, dict) or not isinstance(message.get('content'), str):
            raise ValueError('API completion must contain textual JSON content')
        if self.thinking(body) and not (message.get('reasoning') or message.get('reasoning_content')):
            raise ValueError('thinking was requested but the API exposes no reasoning evidence')
        fingerprint = answer.get('system_fingerprint')
        with self.lock:
            if self.calls and self.fingerprint != fingerprint:
                raise ValueError('API system fingerprint changed within the episode')
            self.fingerprint = fingerprint
            self.calls += 1
        return answer

    @staticmethod
    def thinking(body):
        return bool(body.get('reasoning_effort') or body.get('thinking'))

    def answer(self, body):
        """One request of a decision. With a request profile, a reply without the requested reasoning
        is retried like a transport failure; a complete Claude reply without thinking is accepted."""
        if self.profile != 'claude':
            answer = self.request('/chat/completions', body)
        else:
            answer = providers.completion(self.request('/messages', body, stream=True))
            message = (answer.get('choices') or [{}])[0].get('message') or {}
            if (self.thinking(body) and not message.get('reasoning_content') and message.get('content')
                    and answer.get('stop_reason') == 'end_turn'):
                message['reasoning_content'] = NO_THINKING
        if self.profile and self.thinking(body) and answer.get('choices'):
            message = answer['choices'][0].get('message') or {}
            if not (message.get('reasoning') or message.get('reasoning_content')):
                raise MissingReasoning('reply without the requested reasoning')
        return answer

    def complete_responses(self, body):
        allowed = min(self.config['max_attempts'], self.max_requests - self.attempts)
        if allowed <= 0:
            raise RuntimeError('Total API request budget exhausted')
        for index in range(allowed):
            attempt = self.attempts
            try:
                return self._complete_responses_once(body)
            except APIHTTPError as error:
                retry = error.retryable and index + 1 < allowed
                if self.audit_dir:
                    path = self.audit_dir / ('call-%04d.json' % attempt)
                    audit = json.loads(path.read_text())
                    audit.update(http_status=error.status, gateway_error_code=error.code,
                                 gateway_request_id=error.request_id, retry_scheduled=retry,
                                 retry_in_seconds=2 * (index + 1) if retry else None)
                    path.write_text(json.dumps(audit, ensure_ascii=False, indent=2))
                if not retry:
                    raise
                print(json.dumps({'event': 'bounded_api_retry', 'attempt': attempt,
                                  'http_status': error.status, 'delay_seconds': 2 * (index + 1)}), flush=True)
                time.sleep(2 * (index + 1))

    def _complete_responses_once(self, body):
        attempt = self.attempts
        self.attempts += 1
        audit = {'attempt': attempt, 'model': self.model,
                 'requested_reasoning_effort': body['reasoning']['effort'],
                 'request_sha256': hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode()).hexdigest()}
        try:
            answer = self.request('/responses', body)
            audit.update(response_id=answer.get('id'), returned_model=answer.get('model'),
                         status=answer.get('status'), usage=answer.get('usage'),
                         reported_reasoning=answer.get('reasoning'),
                         incomplete_details=answer.get('incomplete_details'))
            if answer.get('model') != self.model:
                raise ValueError('API response model identity changed')
            if answer.get('status') != 'completed':
                raise ValueError('Responses generation did not complete; usage is retained')
            if answer.get('reasoning', {}).get('effort') != body['reasoning']['effort']:
                raise ValueError('Responses must confirm the requested reasoning effort')
            usage = answer.get('usage') or {}
            for value in (usage.get('input_tokens'), usage.get('output_tokens'),
                          (usage.get('input_tokens_details') or {}).get('cached_tokens')):
                if type(value) is not int or value < 0:
                    raise ValueError('Responses must report input, cached input and output tokens')
            text = ''.join(part.get('text', '') for item in answer.get('output', [])
                           if item.get('type') == 'message' for part in item.get('content', [])
                           if part.get('type') == 'output_text')
            if not text:
                raise ValueError('Responses must contain textual JSON content')
            with self.lock:
                self.calls += 1
            return {'id': answer.get('id'), 'model': answer['model'], 'usage': usage,
                    'reasoning': answer.get('reasoning'),
                    'choices': [{'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': text}}]}
        except Exception as error:
            audit['error_type'] = type(error).__name__
            if 'usage' not in audit:
                audit['usage_unknown'] = True
            raise
        finally:
            if self.audit_dir:
                with (self.audit_dir / ('call-%04d.json' % attempt)).open('x') as stream:
                    json.dump(audit, stream, ensure_ascii=False, indent=2)
