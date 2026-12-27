"""Бэкенд Google Gemini (Generative Language API) с переводом в OpenAI-формат."""

from __future__ import annotations

import time
import urllib.parse
import uuid
from typing import Any, Dict, Iterator, List, Tuple

from ..catalog import PROVIDERS
from ..util import (BackendError, content_to_text, http_json, http_stream,
                    iter_sse_json)


def _convert_image(url: str) -> Dict[str, Any]:
    if url.startswith("data:"):
        header, _, data = url.partition(",")
        mime = header[5:].split(";")[0] or "image/png"
        return {"inlineData": {"mimeType": mime, "data": data}}
    return {"fileData": {"mimeType": "image/jpeg", "fileUri": url}}


def convert_contents(messages: List[Dict[str, Any]]) -> Tuple[str, List[Dict[str, Any]]]:
    system_parts: List[str] = []
    contents: List[Dict[str, Any]] = []
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role", "user")
        content = msg.get("content")
        if role == "system":
            system_parts.append(content_to_text(content))
            continue
        gem_role = "model" if role == "assistant" else "user"
        parts: List[Dict[str, Any]] = []
        if isinstance(content, str):
            if content:
                parts.append({"text": content})
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, str) and item:
                    parts.append({"text": item})
                elif isinstance(item, dict):
                    if item.get("type") == "text" and isinstance(item.get("text"), str):
                        parts.append({"text": item["text"]})
                    elif item.get("type") == "image_url":
                        image = item.get("image_url")
                        url = image.get("url") if isinstance(image, dict) else image
                        if isinstance(url, str):
                            parts.append(_convert_image(url))
        elif content is not None:
            parts.append({"text": content_to_text(content)})
        if not parts:
            parts.append({"text": ""})
        if contents and contents[-1]["role"] == gem_role:
            contents[-1]["parts"].extend(parts)
        else:
            contents.append({"role": gem_role, "parts": parts})
    if not contents:
        contents.append({"role": "user", "parts": [{"text": ""}]})
    return "\n\n".join(p for p in system_parts if p), contents


def map_finish(reason: Any) -> str:
    reason = str(reason or "")
    if reason == "MAX_TOKENS":
        return "length"
    if reason in ("SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"):
        return "content_filter"
    return "stop"


class GeminiBackend:
    kind = "gemini"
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

    def available(self) -> Tuple[bool, str]:
        if not self.key:
            return False, "нет API-ключа (GEMINI_API_KEY)"
        return True, "ключ настроен"

    def list_models(self) -> List[str]:
        return []

    def _body(self, req: Dict[str, Any]) -> Dict[str, Any]:
        system, contents = convert_contents(req.get("messages") or [])
        body: Dict[str, Any] = {"contents": contents}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        generation: Dict[str, Any] = {}
        if req.get("temperature") is not None:
            try:
                generation["temperature"] = max(0.0, min(2.0, float(req["temperature"])))
            except (TypeError, ValueError):
                pass
        if req.get("top_p") is not None:
            generation["topP"] = req["top_p"]
        max_tokens = req.get("max_tokens") or req.get("max_completion_tokens")
        if max_tokens:
            try:
                generation["maxOutputTokens"] = int(max_tokens)
            except (TypeError, ValueError):
                pass
        stops = req.get("stop")
        if stops:
            generation["stopSequences"] = [stops] if isinstance(stops, str) else list(stops)[:5]
        if generation:
            body["generationConfig"] = generation
        return body

    def _model_url(self, model: str, stream: bool) -> str:
        if model.startswith("models/"):
            model = model[len("models/"):]
        model = urllib.parse.quote(model, safe="")
        method = "streamGenerateContent" if stream else "generateContent"
        url = "%s/models/%s:%s?key=%s" % (self.url, model, method,
                                          urllib.parse.quote(self.key, safe=""))
        if stream:
            url += "&alt=sse"
        return url

    def chat(self, req: Dict[str, Any]) -> Dict[str, Any]:
        model = req.get("model") or ""
        data = http_json("POST", self._model_url(model, False), body=self._body(req),
                         timeout=180, provider=self.id)
        candidates = data.get("candidates") or []
        text = ""
        finish = "stop"
        if candidates:
            first = candidates[0] or {}
            parts = (first.get("content") or {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
            finish = map_finish(first.get("finishReason"))
        usage_meta = data.get("usageMetadata") or {}
        usage_in = int(usage_meta.get("promptTokenCount", 0))
        usage_out = int(usage_meta.get("candidatesTokenCount", 0))
        return {
            "id": "chatcmpl-" + uuid.uuid4().hex[:20],
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish,
            }],
            "usage": {
                "prompt_tokens": usage_in,
                "completion_tokens": usage_out,
                "total_tokens": int(usage_meta.get("totalTokenCount", usage_in + usage_out)),
            },
        }

    def stream_chat(self, req: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        model = req.get("model") or ""
        stream = http_stream("POST", self._model_url(model, True),
                             headers=self._headers(), body=self._body(req),
                             timeout=600, provider=self.id)
        chunk_id = "chatcmpl-" + uuid.uuid4().hex[:20]
        created = int(time.time())
        usage_in = 0
        usage_out = 0
        finish = "stop"
        with stream:
            for event in iter_sse_json(stream.lines()):
                if event.get("error"):
                    err = event["error"]
                    message = err.get("message") if isinstance(err, dict) else str(err)
                    raise BackendError("ошибка Gemini: %s" % message, 502, provider=self.id)
                usage_meta = event.get("usageMetadata") or {}
                if usage_meta:
                    usage_in = int(usage_meta.get("promptTokenCount", usage_in))
                    usage_out = int(usage_meta.get("candidatesTokenCount", usage_out))
                candidates = event.get("candidates") or []
                if not candidates:
                    continue
                first = candidates[0] or {}
                if first.get("finishReason"):
                    finish = map_finish(first.get("finishReason"))
                parts = (first.get("content") or {}).get("parts") or []
                for part in parts:
                    if isinstance(part, dict) and part.get("text"):
                        yield _chunk(chunk_id, created, model, {"content": part["text"]})
        yield _chunk(chunk_id, created, model, {}, finish, usage={
            "prompt_tokens": usage_in,
            "completion_tokens": usage_out,
            "total_tokens": usage_in + usage_out,
        })

    def _headers(self) -> Dict[str, str]:
        return {"Content-Type": "application/json"}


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
