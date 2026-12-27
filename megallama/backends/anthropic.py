"""Бэкенд Anthropic Claude (Messages API) с переводом в OpenAI-формат."""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, Iterator, List, Tuple

from ..catalog import PROVIDERS
from ..util import (BackendError, content_to_text, http_json, http_stream,
                    iter_sse_json)


def _convert_image_url(url: str) -> Dict[str, Any]:
    if url.startswith("data:"):
        header, _, data = url.partition(",")
        media_type = header[5:].split(";")[0] or "image/png"
        return {"type": "image", "source": {"type": "base64", "media_type": media_type,
                                            "data": data}}
    return {"type": "image", "source": {"type": "url", "url": url}}


def convert_messages(messages: List[Dict[str, Any]]) -> Tuple[str, List[Dict[str, Any]]]:
    system_parts: List[str] = []
    converted: List[Dict[str, Any]] = []
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role", "user")
        content = msg.get("content")
        if role == "system":
            system_parts.append(content_to_text(content))
            continue
        if role not in ("user", "assistant"):
            role = "user"
        blocks: List[Dict[str, Any]] = []
        if isinstance(content, str):
            if content:
                blocks.append({"type": "text", "text": content})
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, str):
                    if item:
                        blocks.append({"type": "text", "text": item})
                elif isinstance(item, dict):
                    if item.get("type") == "text" and isinstance(item.get("text"), str):
                        blocks.append({"type": "text", "text": item["text"]})
                    elif item.get("type") == "image_url":
                        image = item.get("image_url")
                        url = image.get("url") if isinstance(image, dict) else image
                        if isinstance(url, str):
                            blocks.append(_convert_image_url(url))
        elif content is not None:
            text = content_to_text(content)
            if text:
                blocks.append({"type": "text", "text": text})
        if not blocks:
            blocks.append({"type": "text", "text": ""})
        # Anthropic требует чередования ролей — склеиваем подряд идущие одинаковые
        if converted and converted[-1]["role"] == role:
            converted[-1]["content"].extend(blocks)
        else:
            converted.append({"role": role, "content": blocks})
    if not converted:
        converted.append({"role": "user", "content": [{"type": "text", "text": ""}]})
    if converted[0]["role"] != "user":
        converted.insert(0, {"role": "user", "content": [{"type": "text", "text": "Продолжай."}]})
    return "\n\n".join(p for p in system_parts if p), converted


def map_finish(reason: Any) -> str:
    return {
        "end_turn": "stop",
        "stop_sequence": "stop",
        "max_tokens": "length",
        "tool_use": "tool_calls",
        "refusal": "content_filter",
    }.get(str(reason or ""), "stop")


class AnthropicBackend:
    kind = "anthropic"
    local = False

    def __init__(self, provider_id: str, config: Dict[str, Any], key: str = ""):
        self.id = provider_id
        self.config = config
        meta = PROVIDERS.get(provider_id, {})
        self.label = meta.get("label", provider_id)
        backend_cfg = (config.get("backends") or {}).get(provider_id) or {}
        self.backend_cfg = backend_cfg
        self.url = str(backend_cfg.get("url") or meta.get("url_default") or "").rstrip("/")
        self.key = key or ""
        self.version = str(backend_cfg.get("anthropic_version", "2023-06-01"))

    def available(self) -> Tuple[bool, str]:
        if not self.key:
            return False, "нет API-ключа (ANTHROPIC_API_KEY)"
        return True, "ключ настроен"

    def list_models(self) -> List[str]:
        return []

    def _headers(self) -> Dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-api-key": self.key,
            "anthropic-version": self.version,
        }

    def _body(self, req: Dict[str, Any], model: str, stream: bool) -> Dict[str, Any]:
        system, messages = convert_messages(req.get("messages") or [])
        max_tokens = req.get("max_tokens") or req.get("max_completion_tokens") or 4096
        body: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "stream": bool(stream),
        }
        if system:
            body["system"] = system
        if req.get("temperature") is not None:
            try:
                body["temperature"] = max(0.0, min(1.0, float(req["temperature"])))
            except (TypeError, ValueError):
                pass
        if req.get("top_p") is not None:
            body["top_p"] = req["top_p"]
        if req.get("stop"):
            stops = req["stop"]
            body["stop_sequences"] = [stops] if isinstance(stops, str) else list(stops)[:4]
        return body

    def chat(self, req: Dict[str, Any]) -> Dict[str, Any]:
        model = req.get("model") or ""
        data = http_json("POST", self.url + "/messages", headers=self._headers(),
                         body=self._body(req, model, False), timeout=180, provider=self.id)
        blocks = data.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict)
                       and b.get("type") == "text")
        usage_in = int((data.get("usage") or {}).get("input_tokens", 0))
        usage_out = int((data.get("usage") or {}).get("output_tokens", 0))
        return {
            "id": data.get("id") or ("chatcmpl-" + uuid.uuid4().hex[:20]),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": map_finish(data.get("stop_reason")),
            }],
            "usage": {
                "prompt_tokens": usage_in,
                "completion_tokens": usage_out,
                "total_tokens": usage_in + usage_out,
            },
        }

    def stream_chat(self, req: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        model = req.get("model") or ""
        stream = http_stream("POST", self.url + "/messages", headers=self._headers(),
                             body=self._body(req, model, True), timeout=600, provider=self.id)
        chunk_id = "chatcmpl-" + uuid.uuid4().hex[:20]
        created = int(time.time())
        usage_in = 0
        usage_out = 0
        finish = "stop"
        with stream:
            for event in iter_sse_json(stream.lines()):
                etype = event.get("type")
                if etype == "error":
                    err = event.get("error") or {}
                    raise BackendError("ошибка Anthropic: %s" % err.get("message", err),
                                       502, provider=self.id)
                if etype == "message_start":
                    msg = event.get("message") or {}
                    chunk_id = msg.get("id") or chunk_id
                    usage_in = int((msg.get("usage") or {}).get("input_tokens", usage_in))
                elif etype == "content_block_delta":
                    delta = event.get("delta") or {}
                    if delta.get("type") == "text_delta" and delta.get("text"):
                        yield _chunk(chunk_id, created, model, {"content": delta["text"]})
                elif etype == "message_delta":
                    delta = event.get("delta") or {}
                    if delta.get("stop_reason"):
                        finish = map_finish(delta.get("stop_reason"))
                    usage_out = int((event.get("usage") or {}).get("output_tokens", usage_out))
                elif etype == "message_stop":
                    break
        yield _chunk(chunk_id, created, model, {}, finish, usage={
            "prompt_tokens": usage_in,
            "completion_tokens": usage_out,
            "total_tokens": usage_in + usage_out,
        })


def _chunk(chunk_id: str, created: int, model: str, delta: Dict[str, Any],
           finish: Any = None, usage: Any = None) -> Dict[str, Any]:
    chunk: Dict[str, Any] = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    if usage:
        chunk["usage"] = usage
    return chunk
