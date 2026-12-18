"""Small, auditable Responses API client; the simulator has no SDK dependency.

Only model output, numeric attempt/aggregate usage, and sanitized errors are retained. API keys
are read from the environment and are never added to transcripts or statistics.
``transport`` is an injection point for offline contract tests, not a mock mode.
"""

from __future__ import annotations

import atexit
import copy
import json
import math
import os
import re
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable


class LLMError(RuntimeError):
    """An explicit inference or output-contract failure."""


class BudgetExceeded(LLMError):
    """The shared system-wide request budget is exhausted."""


class _IncompleteResponse(LLMError):
    """Internal sanitized incomplete envelope; no partial output is exposed."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(f"Inference did not complete (status=incomplete, reason={reason})")


class _TransportFailure(LLMError):
    """Per-request sanitized transport identity, safe across concurrent roles."""

    def __init__(self, message: str, category: str, request_number: int):
        self.category = category
        self.request_number = request_number
        super().__init__(message)


class ResponsesClient:
    """Thread-safe call accounting for all logical agents in one experiment.

    ``max_calls`` is a hard aggregate limit, including failed requests. There are
    no fallback decisions. Transport and incomplete-envelope retries default to
    zero, are explicitly opt-in, bounded, and share the same request budget. The optional
    pricing tuple is (input, cached input, output) USD per million tokens; prices
    must be supplied explicitly by the caller to produce a cost estimate.
    """

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        api_key: str | None = None,
        max_calls: int = 120,
        max_output_tokens: int = 8192,
        reasoning_effort: str | None = "medium",
        timeout: float = 90.0,
        transport: Callable[..., dict[str, Any]] | None = None,
        pricing: tuple[float, float, float] | None = None,
        incomplete_retries: int = 0,
        max_retry_output_tokens: int | None = None,
        transport_retries: int = 0,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get(api_key_env)
        if not key:
            raise LLMError(f"Missing API key: set {api_key_env} in the local environment.")
        if max_calls < 1 or max_output_tokens < 1 or timeout <= 0:
            raise ValueError("max_calls, max_output_tokens, and timeout must be positive")
        if isinstance(incomplete_retries, bool) or not isinstance(incomplete_retries, int) or not 0 <= incomplete_retries <= 2:
            raise ValueError("incomplete_retries must be an integer between zero and two")
        if isinstance(transport_retries, bool) or not isinstance(transport_retries, int) or not 0 <= transport_retries <= 2:
            raise ValueError("transport_retries must be an integer between zero and two")
        retry_cap = max(int(max_output_tokens), 8192) if max_retry_output_tokens is None else max_retry_output_tokens
        if (isinstance(retry_cap, bool) or not isinstance(retry_cap, int)
                or retry_cap < max_output_tokens):
            raise ValueError("max_retry_output_tokens must be an integer at least max_output_tokens")
        if reasoning_effort is not None and (not isinstance(reasoning_effort, str) or not reasoning_effort.strip()):
            raise ValueError("reasoning_effort must be a nonempty provider-supported string or None")
        if pricing is not None and (len(pricing) != 3 or any(not math.isfinite(p) or p < 0 for p in pricing)):
            raise ValueError("pricing must contain three finite nonnegative USD-per-million values")
        base = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        parsed = urllib.parse.urlsplit(base)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("base_url must be an HTTP(S) Responses-compatible API endpoint")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("base_url must not contain credentials, query parameters, or fragments")
        self.model = model or os.environ.get("OPENAI_MODEL") or "gpt-6.1-terra"
        if (self.model == "gpt-6.1-sol" and reasoning_effort is not None
                and reasoning_effort not in ("low", "medium", "high", "xhigh", "max")):
            raise ValueError("gpt-6.1-sol reasoning effort must be low, medium, high, xhigh, max, or omitted")
        self.reasoning_effort = reasoning_effort
        self.endpoint = base if base.endswith("/responses") else base + "/responses"
        self._key = key
        self.max_calls = int(max_calls)
        self.max_output_tokens = int(max_output_tokens)
        self.incomplete_retries = incomplete_retries
        self.transport_retries = transport_retries
        self.max_retry_output_tokens = retry_cap
        self.timeout = float(timeout)
        self._owned_http_client = None
        transport_name = "custom" if transport is not None else (os.environ.get("DDT_LLM_HTTP_TRANSPORT") or "urllib").strip().lower()
        if transport is not None:
            self._transport = transport
        elif transport_name == "urllib":
            self._transport = self._http_transport
        elif transport_name == "httpx":
            try:
                import httpx
            except ImportError:
                raise LLMError("DDT_LLM_HTTP_TRANSPORT=httpx requires the optional installed httpx package") from None
            # Keep environment proxy routing and the same system SSL context.
            # Supplying a custom HTTPTransport here would disable HTTPX's env
            # proxy discovery; its standard transport already has retries=0.
            self._owned_http_client = httpx.Client(
                trust_env=True, verify=ssl.create_default_context(),
                http1=True, http2=False, follow_redirects=True,
                limits=httpx.Limits(max_connections=3, max_keepalive_connections=3, keepalive_expiry=120.))
            self._transport = self._httpx_transport
            atexit.register(self.close)
        else:
            raise ValueError("DDT_LLM_HTTP_TRANSPORT must be urllib or httpx")
        self._pricing = pricing
        self._lock = threading.Lock()
        self._unrecovered_request_errors = {}
        self.stats: dict[str, Any] = {
            "requests": 0,
            "input_tokens": 0,
            "cached_input_tokens": 0,
            "output_tokens": 0,
            "inference_seconds": 0.0,
            "errors": 0,
            "error": None,
            "model": self.model,
            "returned_model": None,
            "returned_models": [],
            "reasoning_effort": reasoning_effort,
            "max_output_tokens": self.max_output_tokens,
            "max_calls": self.max_calls,
            "cost_usd_estimate": None,
            "incomplete_retry_limit": incomplete_retries,
            "max_retry_output_tokens": retry_cap,
            "incomplete_responses": 0,
            "incomplete_retries": 0,
            "incomplete_recoveries": 0,
            "retry_events": [],
            "transport_failures": [],
            "transport_retry_limit": transport_retries,
            "transport_retries": 0,
            "transport_recoveries": 0,
            "transport_retry_events": [],
            "http_transport": transport_name,
            "request_metrics": [],
        }
        if self._owned_http_client is not None:
            self.stats["http_transport_pool"] = {"http_version": "HTTP/1.1", "max_connections": 3,
                "max_keepalive_connections": 3, "keepalive_expiry_seconds": 120.,
                "trust_env_proxy": True, "internal_transport_retries": 0}

    def close(self) -> None:
        """Close only this instance's optional owned connection pool."""
        if self._owned_http_client is not None:
            self._owned_http_client.close()

    @staticmethod
    def _transport_category(exception):
        reason = exception.reason if isinstance(exception, urllib.error.URLError) else exception
        if isinstance(reason, ssl.SSLEOFError):
            return "tls_eof"
        if isinstance(reason, ssl.SSLCertVerificationError):
            return "tls_certificate_verification"
        if isinstance(reason, (TimeoutError, socket.timeout)):
            return "timeout"
        if isinstance(reason, ConnectionRefusedError):
            return "connection_refused"
        if isinstance(reason, (ConnectionResetError, BrokenPipeError)):
            return "connection_reset"
        if isinstance(reason, socket.gaierror):
            return "dns_resolution"
        return "other_transport"

    @staticmethod
    def _http_transport(request: urllib.request.Request, timeout: float) -> dict[str, Any]:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read(8 * 1024 * 1024 + 1)
        if len(body) > 8 * 1024 * 1024:
            raise LLMError("API response exceeded the 8 MiB response limit")
        result = json.loads(body.decode("utf-8"))
        if not isinstance(result, dict):
            raise LLMError("API response was not a JSON object")
        return result

    @staticmethod
    def _httpx_network_reason(exception):
        """Preserve real nested network identities; never guess TLS from text."""
        pending, seen = [exception], set()
        recognized = (ssl.SSLEOFError, ssl.SSLCertVerificationError, ConnectionResetError,
                      BrokenPipeError, ConnectionRefusedError, socket.gaierror, TimeoutError, socket.timeout)
        while pending:
            current = pending.pop()
            if id(current) in seen:
                continue
            seen.add(id(current))
            if isinstance(current, recognized):
                return current
            for child in (getattr(current, "__cause__", None), getattr(current, "__context__", None),
                          current.reason if isinstance(current, urllib.error.URLError) else None):
                if isinstance(child, BaseException):
                    pending.append(child)
        return OSError("HTTPX network transport failed")

    def _httpx_transport(self, request: urllib.request.Request, timeout: float) -> dict[str, Any]:
        """One actual send, using the owned shared pool and existing accounting."""
        import httpx
        try:
            with self._owned_http_client.stream(
                    request.get_method(), request.full_url, content=request.data,
                    headers=dict(request.header_items()), timeout=timeout) as response:
                if response.status_code >= 400:
                    raise urllib.error.HTTPError(request.full_url, response.status_code,
                                                 "HTTP request failed", response.headers, None)
                body = bytearray()
                for chunk in response.iter_bytes():
                    if len(body)+len(chunk) > 8 * 1024 * 1024:
                        raise LLMError("API response exceeded the 8 MiB response limit")
                    body.extend(chunk)
        except httpx.TimeoutException:
            raise TimeoutError("HTTPX request timed out") from None
        except httpx.TransportError as exc:
            raise urllib.error.URLError(self._httpx_network_reason(exc)) from None
        result = json.loads(body.decode("utf-8"))
        if not isinstance(result, dict):
            raise LLMError("API response was not a JSON object")
        return result

    def complete(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        name: str = "mission_decision",
    ) -> dict[str, Any]:
        """Return a decoded object after the configured bounded recovery policy."""
        return self._request(messages, schema, name, decode_decision=True)

    def respond(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        name: str = "mission_decision",
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
    ) -> dict[str, Any]:
        """Return a complete Responses envelope, including function calls.

        The caller owns the bounded function loop and must pair each call with a
        result before making another request. The client remains stateless, so
        independent agent histories cannot accidentally mix through a response
        ID or shared server-side conversation. This method uses the same atomic
        request budget and usage accounting as ``complete``.
        """
        if tool_choice not in ("auto", "none", "required"):
            raise ValueError("tool_choice must be auto, none, or required")
        return self._request(messages, schema, name, tools=tools,
                             tool_choice=tool_choice, decode_decision=False)

    @staticmethod
    def decision_from_response(response: dict[str, Any]) -> dict[str, Any]:
        """Extract final JSON without confusing reasoning or tool calls with it."""
        messages = []
        for output in response.get("output", []):
            if output.get("type") not in (None, "message"):
                continue
            texts = []
            for item in output.get("content", []):
                if item.get("type") == "refusal":
                    raise LLMError("Model refused to produce a mission decision")
                if item.get("type") == "output_text":
                    texts.append(item.get("text", ""))
            if texts:
                messages.append("".join(texts))
        # A Responses tool turn can contain earlier assistant commentary. Only
        # the final visible assistant message is the final decision, while
        # content parts *within* that message are concatenated normally.
        raw = messages[-1] if messages else response.get("output_text", "")
        if not raw:
            raise LLMError("Response contained no output_text")
        if isinstance(raw, str):
            # Some compatible providers wrap the otherwise valid object in a
            # Markdown JSON fence despite structured-output configuration. This
            # deliberately accepts only one whole enclosing fence, never prose,
            # a searched-for substring, comments, Python literals or code eval.
            fenced = re.fullmatch(r"\s*```(?:json|JSON)?[ \t]*\r?\n([\s\S]*?)\r?\n```\s*", raw)
            if fenced is not None:
                raw = fenced.group(1)
        try:
            result = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            raise LLMError("Responses API returned invalid decision JSON") from None
        if not isinstance(result, dict):
            raise LLMError("Model decision must be a JSON object")
        return result

    @staticmethod
    def visible_output_diagnostics(response: dict[str, Any]) -> dict[str, Any]:
        """Bounded shape diagnostics: no prompt text, reasoning or image bytes."""
        output = response.get("output", [])
        result = {"status": response.get("status"), "output_item_count": len(output) if isinstance(output, list) else None,
                  "function_calls": 0, "visible_messages": []}
        if not isinstance(output, list):
            return result
        for item in output:
            if not isinstance(item, dict):
                continue
            result["function_calls"] += int(item.get("type") == "function_call")
            if item.get("type") not in (None, "message"):
                continue
            texts = [part.get("text", "") for part in item.get("content", [])
                     if isinstance(part, dict) and part.get("type") == "output_text" and isinstance(part.get("text", ""), str)]
            if not texts:
                continue
            raw = "".join(texts)
            stripped = raw.strip()
            diagnostic = {"length": len(raw), "parts": len(texts), "starts_fence": stripped.startswith("```"),
                          "ends_fence": stripped.endswith("```"), "starts_object": stripped.startswith("{"),
                          "lines": len(raw.splitlines())}
            try:
                value = json.loads(raw)
                diagnostic["json_type"] = type(value).__name__
            except json.JSONDecodeError as exc:
                diagnostic.update(json_error=exc.msg, json_line=exc.lineno, json_column=exc.colno)
            result["visible_messages"].append(diagnostic)
            if len(result["visible_messages"]) == 8:
                break
        if not result["visible_messages"] and isinstance(response.get("output_text"), str):
            raw = response["output_text"]
            result["convenience_output"] = {"length": len(raw), "starts_fence": raw.strip().startswith("```"),
                                             "ends_fence": raw.strip().endswith("```"), "starts_object": raw.strip().startswith("{")}
        return result

    def _request(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        name: str,
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        decode_decision: bool,
    ) -> dict[str, Any]:
        """Bounded same-model recovery before any output reaches a caller.

        A repeated request uses identical input/history and tool definitions.
        Incomplete function calls and partial JSON are never returned, so this
        layer cannot submit a robot command twice. A confirmed output-token
        limit permits a bounded larger output allocation; an absent reason
        permits a same-limit retry. Explicit other reasons are not guessed.
        Only recognized TLS EOF, reset and timeout transport failures can be
        retried. HTTP errors, certificate/authentication failures, malformed
        output and exhausted budgets never trigger transport recovery.
        """
        # A caller cannot alter an in-flight retry's history or tool contract.
        messages, schema, tools = copy.deepcopy((messages, schema, tools))
        output_limit = self.max_output_tokens
        attempts = 0
        recovery = []
        pending_retry = None
        incomplete_used = transport_used = 0
        own_failures = set()
        while True:
            current_retry, pending_retry = pending_retry, None
            try:
                if current_retry and current_retry["kind"] == "transport":
                    # No delay for an already exhausted budget. Reservation in
                    # _request_once remains atomic if another role races here.
                    with self._lock:
                        remaining = self.stats["requests"] < self.max_calls
                    if remaining:
                        time.sleep(current_retry["delay_seconds"])
                try:
                    response = self._request_once(messages, schema, name, tools=tools,
                                                  tool_choice=tool_choice,
                                                  max_output_tokens=output_limit,
                                                  retry_after=current_retry,
                                                  decode_decision=decode_decision)
                finally:
                    # A budget-rejected retry was never sent and must not be
                    # represented as an actual attempt in role transcripts.
                    if current_retry is not None and "request_number" in current_retry:
                        recovery.append(dict(current_retry))
                attempts += 1
                if decode_decision:
                    result = response
                else:
                    result = dict(response)
                    result["_client_request_count"] = attempts
                    result["_client_recovery"] = list(recovery)
                if recovery:
                    with self._lock:
                        self.stats["incomplete_recoveries"] += int(any(r["kind"] == "incomplete" for r in recovery))
                        self.stats["transport_recoveries"] += int(any(r["kind"] == "transport" for r in recovery))
                        # A successful role clears only its own recovered
                        # failures, preserving another role's terminal error
                        # regardless of the threads' completion order.
                        for request_number in own_failures:
                            self._unrecovered_request_errors.pop(request_number, None)
                        self.stats["error"] = (next(reversed(self._unrecovered_request_errors.values()))
                                               if self._unrecovered_request_errors else None)
                return result
            except _TransportFailure as exc:
                attempts += 1
                own_failures.add(exc.request_number)
                if (transport_used < self.transport_retries
                        and exc.category in ("tls_eof", "connection_reset", "timeout")):
                    transport_used += 1
                    pending_retry = {"kind": "transport", "reason": exc.category,
                        "attempt": attempts+1, "after_request_number": exc.request_number,
                        "delay_seconds": .5 * 2**(transport_used-1),
                        "max_output_tokens": output_limit}
                    continue
                exc.request_count = attempts
                exc.client_recovery = list(recovery)
                raise
            except _IncompleteResponse as exc:
                attempts += 1
                own_failures.add(exc.request_number)
                if (incomplete_used < self.incomplete_retries
                        and exc.reason in ("max_output_tokens", "unspecified")):
                    incomplete_used += 1
                    next_limit = (min(self.max_retry_output_tokens, output_limit * 2)
                                  if exc.reason == "max_output_tokens" else output_limit)
                    pending_retry = {"kind": "incomplete", "reason": exc.reason, "attempt": attempts + 1,
                                     "previous_max_output_tokens": output_limit, "max_output_tokens": next_limit,
                                     "after_request_number": exc.request_number}
                    output_limit = next_limit
                    continue
                exc.request_count = attempts
                exc.client_recovery = list(recovery)
                raise
            except LLMError as exc:
                # Budget errors occur before sending, every other error here
                # follows one attempted HTTP request (or final JSON decoding).
                if not isinstance(exc, BudgetExceeded):
                    attempts += 1
                exc.request_count = attempts
                exc.client_recovery = list(recovery)
                raise

    def _request_once(
        self, messages: list[dict[str, Any]], schema: dict[str, Any], name: str,
        *, tools: list[dict[str, Any]] | None, tool_choice: str,
        max_output_tokens: int, retry_after: dict | None, decode_decision: bool,
    ) -> dict[str, Any]:
        with self._lock:
            if self.stats["requests"] >= self.max_calls:
                self.stats["error"] = "Shared LLM call budget exhausted"
                self._unrecovered_request_errors[None] = self.stats["error"]
                raise BudgetExceeded(self.stats["error"])
            self.stats["requests"] += 1
            request_number = self.stats["requests"]
            if retry_after is not None:
                retry_after["request_number"] = request_number
                if retry_after["kind"] == "transport":
                    self.stats["transport_retries"] += 1
                    self.stats["transport_retry_events"].append(dict(retry_after))
                else:
                    self.stats["incomplete_retries"] += 1
                    self.stats["retry_events"].append(dict(retry_after))
        payload = {
            "model": self.model,
            "input": messages,
            "max_output_tokens": max_output_tokens,
            "store": False,
            "text": {"format": {"type": "json_schema", "name": name, "strict": True, "schema": schema}},
        }
        if self.reasoning_effort is not None:
            payload["reasoning"] = {"effort": self.reasoning_effort}
        if tools is not None:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice
        encoded_payload = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=encoded_payload,
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"},
            method="POST",
        )
        started = time.monotonic()
        # One small, credential-free record per actual HTTP attempt. Never
        # retain request input, headers, arbitrary errors, or response bodies.
        request_metric = {
            "request_number": request_number,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model": self.model,
            "returned_model": None,
            "max_output_tokens": max_output_tokens,
            "retry_kind": retry_after["kind"] if retry_after is not None else None,
            "payload_bytes": len(encoded_payload),
            "success": False,
            "status": "error",
            "input_tokens": 0,
            "cached_input_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": None,
        }
        try:
            response = self._transport(request, timeout=self.timeout)
            if isinstance(response.get("model"), str):
                request_metric["returned_model"] = response["model"]
                with self._lock:
                    self.stats["returned_model"] = response["model"]
                    if response["model"] not in self.stats["returned_models"]:
                        self.stats["returned_models"].append(response["model"])
            usage = response.get("usage") or {}
            self._record_usage(usage)
            request_metric.update(
                input_tokens=int(usage.get("input_tokens", 0)),
                cached_input_tokens=int((usage.get("input_tokens_details") or {}).get("cached_tokens", 0)),
                output_tokens=int(usage.get("output_tokens", 0)),
            )
            output_details = usage.get("output_tokens_details")
            reasoning_tokens = output_details.get("reasoning_tokens") if isinstance(output_details, dict) else None
            if isinstance(reasoning_tokens, int) and not isinstance(reasoning_tokens, bool) and reasoning_tokens >= 0:
                request_metric["reasoning_tokens"] = reasoning_tokens
            if response.get("status") == "incomplete":
                details = response.get("incomplete_details")
                raw_reason = details.get("reason") if isinstance(details, dict) else None
                reason = ("unspecified" if not raw_reason else "max_output_tokens"
                          if raw_reason in ("max_output_tokens", "length") else "content_filter"
                          if raw_reason in ("content_filter", "refusal") else "other")
                with self._lock:
                    self.stats["incomplete_responses"] += 1
                raise _IncompleteResponse(reason)
            if response.get("status") in ("failed", "cancelled"):
                raise LLMError(f"Inference did not complete (status={response['status']})")
            # Refusals are failures in both structured and function-loop mode.
            for output in response.get("output", []):
                for item in output.get("content", []):
                    if item.get("type") == "refusal":
                        raise LLMError("Model refused to produce a mission decision")
            result = self.decision_from_response(response) if decode_decision else response
            request_metric.update(success=True, status="success")
            return result
        except Exception as exc:
            # Do not copy arbitrary server bodies, URLs, or transport exception
            # strings into logs: they can contain secrets or request contents.
            if isinstance(exc, urllib.error.HTTPError):
                message = f"Responses API returned HTTP {exc.code}"
                request_metric.update(status="http_error", http_status=int(exc.code))
            elif isinstance(exc, urllib.error.URLError):
                message = "Responses API connection failed"
            elif isinstance(exc, (TimeoutError, OSError)):
                message = "Responses API transport failed or timed out"
            elif isinstance(exc, json.JSONDecodeError):
                message = "Responses API returned invalid JSON"
            elif isinstance(exc, LLMError):
                message = str(exc)
            else:
                message = f"Responses API failed ({type(exc).__name__})"
            with self._lock:
                self.stats["errors"] += 1
                self.stats["error"] = message
                self._unrecovered_request_errors[request_number] = message
                if isinstance(exc, (urllib.error.URLError, TimeoutError, OSError)) and not isinstance(exc, urllib.error.HTTPError):
                    category = self._transport_category(exc)
                    self.stats["transport_failures"].append({"request_number": request_number, "category": category})
                else:
                    category = None
            if isinstance(exc, _IncompleteResponse):
                request_metric.update(status="incomplete", error_category=exc.reason)
                exc.request_number = request_number
                raise exc from None
            if category is not None:
                request_metric.update(status="transport_error", error_category=category)
                raise _TransportFailure(message, category, request_number) from None
            if "error_category" not in request_metric:
                request_metric["error_category"] = ("http_error" if isinstance(exc, urllib.error.HTTPError)
                    else "invalid_json" if isinstance(exc, json.JSONDecodeError) else "output_contract_error"
                    if isinstance(exc, LLMError) else "client_error")
            raise LLMError(message) from None
        finally:
            elapsed = time.monotonic() - started
            with self._lock:
                self.stats["inference_seconds"] += elapsed
                request_metric["elapsed_seconds"] = elapsed
                self.stats["request_metrics"].append(request_metric)

    def _record_usage(self, usage: dict[str, Any]) -> None:
        with self._lock:
            incoming = int(usage.get("input_tokens", 0))
            outgoing = int(usage.get("output_tokens", 0))
            cached = int((usage.get("input_tokens_details") or {}).get("cached_tokens", 0))
            self.stats["input_tokens"] += incoming
            self.stats["cached_input_tokens"] += cached
            self.stats["output_tokens"] += outgoing
            if self._pricing is not None:
                normal_price, cached_price, output_price = self._pricing
                self.stats["cost_usd_estimate"] = (
                    (self.stats["input_tokens"] - self.stats["cached_input_tokens"]) * normal_price
                    + self.stats["cached_input_tokens"] * cached_price
                    + self.stats["output_tokens"] * output_price
                ) / 1_000_000
