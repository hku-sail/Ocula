"""Standard-library OpenAI-compatible multimodal client for offline gaze teacher labeling.

Uses only Python's standard library (`urllib.request`, `ssl`, `concurrent.futures`) so no extra
third-party HTTP or SDK dependency is required. Compatible with local vLLM / SGLang servers
(e.g. Qwen3-VL-32B/72B-Instruct), OpenAI Chat Completions API, and Gemini's OpenAI-compatible
endpoint.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from ocula.teacher.packet import TeacherPacket

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)
_RETRYABLE_STATUS_CODES = {408, 409, 429, 500, 502, 503, 504}


@dataclass(frozen=True)
class TeacherClientConfig:
    """Connection, formatting, concurrency, and retry parameters for a teacher endpoint."""

    base_url: str
    model: str
    api_key_env: str = "OPENAI_API_KEY"
    api_key: str | None = field(default=None, repr=False)
    response_format: str = "json_schema"
    concurrency: int = 8
    timeout: float = 120.0
    max_retries: int = 3
    retry_backoff: float = 1.0
    temperature: float = 0.0
    max_tokens: int = 512
    verify_ssl: bool = True

    def __post_init__(self) -> None:
        if not self.base_url or not self.base_url.strip():
            raise ValueError("base_url must be a non-empty URL")
        if not self.model or not self.model.strip():
            raise ValueError("model must be non-empty")
        if self.response_format not in ("json_schema", "json_object"):
            raise ValueError("response_format must be 'json_schema' or 'json_object'")
        if self.concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")
        if self.max_retries < 0:
            raise ValueError("max_retries must be nonnegative")

    def resolve_api_key(self) -> str | None:
        if self.api_key is not None:
            return self.api_key
        value = os.environ.get(self.api_key_env)
        return value if value else None


@dataclass(frozen=True)
class TeacherResult:
    """Outcome of a single teacher decision query."""

    packet: TeacherPacket
    response: dict[str, Any] | None = None
    error: str | None = None
    raw_text: str | None = None


def chat_completions_url(base_url: str) -> str:
    """Normalize `base_url` to its `/chat/completions` endpoint."""
    parsed = urllib.parse.urlsplit(base_url)
    path = parsed.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        prefix = "" if path.endswith(("/v1", "/openai")) else "/v1"
        path += f"{prefix}/chat/completions"
    return urllib.parse.urlunsplit(parsed._replace(path=path, fragment=""))


def endpoint_identity(endpoint: str) -> str:
    """Bind cached labels to the service host and route without persisting connection secrets."""
    parsed = urllib.parse.urlsplit(endpoint)
    route = (parsed.scheme, parsed.hostname, parsed.port, parsed.path)
    return hashlib.sha256(json.dumps(route).encode("utf-8")).hexdigest()


def build_chat_payload(
    packet: TeacherPacket,
    system_prompt: str,
    schema: dict[str, Any],
    config: TeacherClientConfig,
) -> dict[str, Any]:
    """Build an OpenAI-compatible multimodal `/v1/chat/completions` JSON request body."""
    user_content: list[dict[str, Any]] = [
        {"type": "text", "text": json.dumps(packet.metadata, sort_keys=True)}
    ]
    for image_bytes in packet.images:
        encoded = base64.b64encode(image_bytes).decode("ascii")
        user_content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{encoded}"},
            }
        )

    if config.response_format == "json_schema":
        # Keep the root an object for structured-output APIs. Only the inner result is a union.
        unusable_schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["status", "reason"],
            "properties": {
                "status": {"type": "string", "enum": ["unusable"]},
                "reason": {"type": "string"},
            },
        }
        wire_schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["result"],
            "properties": {"result": {"anyOf": [schema, unusable_schema]}},
        }
        system_prompt += (
            '\nWrap your answer in a JSON object with the single field "result". '
            'For an unusable frame, set "result" to {"status":"unusable","reason":"..."}.'
        )

        response_format: dict[str, Any] = {
            "type": "json_schema",
            "json_schema": {
                "name": "ocula_ranked_gaze",
                "strict": True,
                "schema": wire_schema,
            },
        }
    else:
        response_format = {"type": "json_object"}

    return {
        "model": config.model,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "response_format": response_format,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    }


def _extract_message_text(body: dict[str, Any]) -> str:
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("teacher endpoint response has no choices")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise ValueError("teacher endpoint choice is missing message")
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            item["text"]
            for item in content
            if isinstance(item, dict)
            and item.get("type") == "text"
            and isinstance(item.get("text"), str)
        ]
        if parts:
            return "".join(parts)
    raise ValueError("teacher endpoint message has no text content")


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    match = _CODE_FENCE_RE.match(text)
    if match:
        text = match.group(1).strip()
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError(f"expected JSON object from teacher, got {type(parsed).__name__}")
    return parsed


class TeacherClient:
    """Thread-safe OpenAI-compatible HTTP client using stdlib `urllib.request` + `ssl`."""

    def __init__(
        self,
        config: TeacherClientConfig,
        system_prompt: str,
        schema: dict[str, Any],
    ) -> None:
        self.config = config
        self.system_prompt = system_prompt
        self.schema = schema
        self.endpoint = chat_completions_url(config.base_url)
        self._ssl_context: ssl.SSLContext | None = None
        if self.endpoint.lower().startswith("https://"):
            if config.verify_ssl:
                self._ssl_context = ssl.create_default_context()
            else:
                ctx = ssl.create_default_context()
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE
                self._ssl_context = ctx

    def _post_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        api_key = self.config.resolve_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        last_error: Exception | None = None
        attempts = self.config.max_retries + 1
        for attempt in range(attempts):
            request = urllib.request.Request(
                self.endpoint, data=data, headers=headers, method="POST"
            )
            try:
                with urllib.request.urlopen(
                    request, timeout=self.config.timeout, context=self._ssl_context
                ) as response:
                    raw = response.read().decode("utf-8")
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise ValueError("chat completions HTTP response must be a JSON object")
                return parsed
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code not in _RETRYABLE_STATUS_CODES or attempt + 1 >= attempts:
                    detail = ""
                    try:
                        detail = exc.read().decode("utf-8", errors="replace").strip()[:200]
                    except Exception:
                        detail = ""
                    msg = f"HTTP {exc.code}" + (f": {' '.join(detail.split())}" if detail else "")
                    raise RuntimeError(msg) from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = exc
                if attempt + 1 >= attempts:
                    raise RuntimeError(f"request failed: {exc}") from exc
            delay = self.config.retry_backoff * (2**attempt)
            if delay > 0:
                time.sleep(delay)
        raise RuntimeError(f"request failed: {last_error}")

    def label_packet(self, packet: TeacherPacket) -> TeacherResult:
        """Query the configured teacher endpoint for one decision packet."""
        payload = build_chat_payload(packet, self.system_prompt, self.schema, self.config)
        try:
            body = self._post_json(payload)
            raw_text = _extract_message_text(body)
        except Exception as exc:
            return TeacherResult(packet=packet, error=f"client_error: {exc}")
        try:
            parsed = _parse_json_object(raw_text)
            if self.config.response_format == "json_schema":
                if set(parsed) != {"result"} or not isinstance(parsed["result"], dict):
                    raise ValueError("structured teacher response needs one result object")
                parsed = parsed["result"]
        except Exception as exc:
            return TeacherResult(packet=packet, error=f"invalid_json: {exc}", raw_text=raw_text)
        return TeacherResult(packet=packet, response=parsed, raw_text=raw_text)

    def label_packets(self, packets: Sequence[TeacherPacket]) -> list[TeacherResult]:
        """Label a batch of packets concurrently while preserving packet order."""
        if not packets:
            return []
        if self.config.concurrency <= 1 or len(packets) == 1:
            return [self.label_packet(packet) for packet in packets]
        workers = min(self.config.concurrency, len(packets))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(self.label_packet, packets))
