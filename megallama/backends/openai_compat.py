"""Универсальный OpenAI-совместимый бэкенд.

Один класс закрывает: локальный llama.cpp сервер, Ollama (/v1), LM Studio,
OpenAI, Groq, OpenRouter, DeepSeek, Mistral и любой другой совместимый сервер.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Iterator, List, Tuple

from ..catalog import PROVIDERS
from ..util import (BackendError, http_json, http_stream, iter_sse_json, json_dumps)

# Какие поля запроса можно пробрасывать во внешний API
PASS_KEYS = {
    "messages", "temperature", "top_p", "max_tokens", "max_completion_tokens",
    "stop", "presence_penalty", "frequency_penalty", "n", "seed",
    "response_format", "tools", "tool_choice", "user", "logit_bias",
    "parallel_tool_calls", "reasoning_effort",
}


def sanitize_payload(req: Dict[str, Any], model: str) -> Dict[str, Any]:
    body: Dict[str, Any] = {"model": model}
    for key in PASS_KEYS:
        if key in req and req[key] is not None:
            body[key] = req[key]
    return body


def _content_from_chunk(obj: Dict[str, Any]) -> str:
    try:
        delta = obj["choices"][0].get("delta") or {}
        return delta.get("content") or ""
    except Exception:  # noqa: BLE001
        return ""


class OpenAICompatBackend:
    kind = "openai"

    def __init__(self, provider_id: str, config: Dict[str, Any], key: str = ""):
        self.id = provider_id
        self.config = config
        meta = PROVIDERS.get(provider_id, {})
        self.label = meta.get("label", provider_id)
        self.local = bool(meta.get("local", False))
        backend_cfg = (config.get("backends") or {}).get(provider_id) or {}
        self.backend_cfg = backend_cfg
        self.url = str(backend_cfg.get("url") or meta.get("url_default") or "").rstrip("/")
        self.key = key or ""
        self._models_cache: Tuple[float, List[str]] = (0.0, [])
        self._probe_cache: Tuple[float, Tuple[bool, str]] = (0.0, (False, "нет проверки"))

    # --- HTTP -------------------------------------------------------------

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        if self.id == "openrouter":
            headers.setdefault("X-Title", "MegaLlama")
            headers.setdefault("HTTP-Referer", "https://github.com/namiq5/megallama")
        return headers

    def available(self) -> Tuple[bool, str]:
        now = time.time()
        if self.local:
            ts, cached = self._probe_cache
            if now - ts < 10 and cached[0] is not None and ts > 0:
                return cached
            try:
                http_json("GET", self.url + "/models", headers=self._headers(), timeout=0.7,
                          provider=self.id)
                result = (True, "доступен")
            except BackendError:
                result = (False, "сервер не отвечает на %s" % self.url)
            self._probe_cache = (now, result)
            return result
        if not self.key:
            env = (self.backend_cfg.get("key_env") or "").lower() or (self.id.upper() + "_API_KEY")
            return False, "нет API-ключа (%s)" % env
        return True, "ключ настроен"

    def list_models(self) -> List[str]:
        now = time.time()
        ts, cached = self._models_cache
        if cached and now - ts < 15:
            return cached
        try:
            data = http_json("GET", self.url + "/models", headers=self._headers(), timeout=3.0,
                             provider=self.id)
        except BackendError:
            return cached if cached else []
        ids: List[str] = []
        items = data.get("data") if isinstance(data, dict) else None
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and isinstance(item.get("id"), str):
                    ids.append(item["id"])
        elif isinstance(data, dict) and isinstance(data.get("models"), list):
            for item in data["models"]:
                if isinstance(item, dict):
                    name = item.get("name") or item.get("model")
                    if isinstance(name, str):
                        ids.append(name)
        ids = [i for i in ids if i]
        self._models_cache = (now, ids)
        return ids

    # --- генерация --------------------------------------------------------

    def chat(self, req: Dict[str, Any]) -> Dict[str, Any]:
        model = req.get("model") or ""
        body = sanitize_payload(req, model)
        body["stream"] = False
        data = http_json("POST", self.url + "/chat/completions", headers=self._headers(),
                         body=body, timeout=float(self.backend_cfg.get("timeout", 180)),
                         provider=self.id)
        if not isinstance(data, dict):
            raise BackendError("неожиданный ответ бэкенда", 502, provider=self.id)
        if data.get("error"):
            err = data["error"]
            message = err.get("message") if isinstance(err, dict) else str(err)
            raise BackendError("ошибка провайдера: %s" % message, 502, provider=self.id)
        if not data.get("choices"):
            raise BackendError("пустой ответ без choices", 502, provider=self.id)
        data.setdefault("model", model)
        return data

    def stream_chat(self, req: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        model = req.get("model") or ""
        body = sanitize_payload(req, model)
        body["stream"] = True
        timeout = float(self.backend_cfg.get("timeout", 600))
        stream = http_stream("POST", self.url + "/chat/completions", headers=self._headers(),
                             body=body, timeout=timeout, provider=self.id)
        with stream:
            for obj in iter_sse_json(stream.lines()):
                if obj.get("error"):
                    err = obj["error"]
                    message = err.get("message") if isinstance(err, dict) else str(err)
                    raise BackendError("ошибка провайдера: %s" % message, 502, provider=self.id)
                if "choices" in obj:
                    obj.setdefault("model", model)
                    yield obj
                elif obj.get("type") == "usage" or "usage" in obj and "choices" not in obj:
                    # Некоторые серверы присылают usage отдельным событием
                    yield {
                        "id": "chatcmpl-usage",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": model,
                        "choices": [],
                        "usage": obj.get("usage", obj),
                    }
