"""Базовый класс бэкенда."""

from __future__ import annotations

from typing import Any, Dict, Iterator, List, Tuple

from ..util import BackendError


class Backend:
    id = "base"
    kind = "openai"
    local = False
    label = ""

    def __init__(self, provider_id: str, config: Dict[str, Any], key: str = ""):
        self.id = provider_id
        self.config = config
        backend_cfg = (config.get("backends") or {}).get(provider_id) or {}
        self.backend_cfg = backend_cfg
        self.key = key or ""

    # --- доступность ------------------------------------------------------

    def available(self) -> Tuple[bool, str]:
        return False, "не реализовано"

    def list_models(self) -> List[str]:
        return []

    # --- генерация --------------------------------------------------------

    def chat(self, req: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    def stream_chat(self, req: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        # По умолчанию: обычный ответ, нарезанный на куски
        resp = self.chat(req)
        text = ""
        try:
            text = resp["choices"][0]["message"]["content"] or ""
        except Exception:  # noqa: BLE001
            text = ""
        model = req.get("model", self.id)
        chunk_id = resp.get("id", "chatcmpl-demo")
        created = resp.get("created")
        for piece in _split_text(text):
            yield _chunk(chunk_id, created, model, {"content": piece}, None)
        yield _chunk(chunk_id, created, model, {}, "stop", usage=resp.get("usage"))


def _split_text(text: str):
    words = text.split(" ")
    buf: List[str] = []
    for i, word in enumerate(words):
        buf.append(word)
        if len(" ".join(buf)) >= 24 or i == len(words) - 1:
            yield " ".join(buf) + (" " if i != len(words) - 1 else "")
            buf = []


def _chunk(chunk_id: str, created: Any, model: str, delta: Dict[str, Any],
           finish_reason: Any = None, usage: Any = None) -> Dict[str, Any]:
    chunk: Dict[str, Any] = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }],
    }
    if usage:
        chunk["usage"] = usage
    return chunk


def chat_response(model: str, content: str, finish_reason: str = "stop",
                  usage: Any = None, response_id: str = "") -> Dict[str, Any]:
    import time
    import uuid
    return {
        "id": response_id or ("chatcmpl-" + uuid.uuid4().hex[:20]),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": finish_reason,
        }],
        "usage": usage or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


__all__ = ["Backend", "BackendError", "chat_response"]
