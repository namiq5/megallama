"""Сборка бэкендов по конфигурации."""

from __future__ import annotations

from typing import Any, Dict

from ..catalog import PROVIDERS
from ..config import get_key
from .anthropic import AnthropicBackend
from .base import Backend, BackendError, chat_response
from .demo import DemoBackend
from .gemini import GeminiBackend
from .openai_compat import OpenAICompatBackend

__all__ = [
    "Backend", "BackendError", "chat_response", "build_backends",
    "OpenAICompatBackend", "AnthropicBackend", "GeminiBackend", "DemoBackend",
]


def build_backends(config: Dict[str, Any]) -> Dict[str, Any]:
    backends: Dict[str, Any] = {}
    for provider_id, meta in PROVIDERS.items():
        kind = meta.get("kind", "openai")
        if kind == "demo":
            backends[provider_id] = DemoBackend(provider_id, config)
        elif kind == "anthropic":
            backends[provider_id] = AnthropicBackend(provider_id, config,
                                                     get_key(config, provider_id))
        elif kind == "gemini":
            backends[provider_id] = GeminiBackend(provider_id, config,
                                                  get_key(config, provider_id))
        else:
            backends[provider_id] = OpenAICompatBackend(provider_id, config,
                                                        get_key(config, provider_id))
    return backends
