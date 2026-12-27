"""Каталог провайдеров, моделей и алиасов MegaLlama.

Алиасы — главная фишка: клиент просит модель «code» или «auto», а MegaLlama
сам выбирает лучший ДОСТУПНЫЙ бэкенд (локальный сервер, бесплатное облако
или платный API с настроенным ключом) и при сбое переключается на следующий.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

# --------------------------------------------------------------------------
# Провайдеры
#   kind: openai (OpenAI-совместимый), anthropic, gemini, demo
#   local: True — сервер на этом же устройстве/в локальной сети (ключ не нужен)
# --------------------------------------------------------------------------

PROVIDERS: Dict[str, Dict[str, Any]] = {
    "llamacpp": {
        "label": "llama.cpp server (локально)",
        "kind": "openai",
        "local": True,
        "url_default": "http://127.0.0.1:8080/v1",
        "signup": "https://github.com/ggml-org/llama.cpp",
        "hint": "Запустите llama-server -m model.gguf --port 8080",
    },
    "ollama": {
        "label": "Ollama (локально)",
        "kind": "openai",
        "local": True,
        "url_default": "http://127.0.0.1:11434/v1",
        "signup": "https://ollama.com/download",
        "hint": "Запустите `ollama serve` — MegaLlama увидит его модели автоматически",
    },
    "lmstudio": {
        "label": "LM Studio (локально)",
        "kind": "openai",
        "local": True,
        "url_default": "http://127.0.0.1:1234/v1",
        "signup": "https://lmstudio.ai",
        "hint": "В LM Studio включите Local Server на порту 1234",
    },
    "openai": {
        "label": "OpenAI",
        "kind": "openai",
        "local": False,
        "url_default": "https://api.openai.com/v1",
        "key_env": "OPENAI_API_KEY",
        "signup": "https://platform.openai.com/api-keys",
    },
    "anthropic": {
        "label": "Anthropic Claude",
        "kind": "anthropic",
        "local": False,
        "url_default": "https://api.anthropic.com/v1",
        "key_env": "ANTHROPIC_API_KEY",
        "signup": "https://console.anthropic.com/settings/keys",
    },
    "gemini": {
        "label": "Google Gemini",
        "kind": "gemini",
        "local": False,
        "url_default": "https://generativelanguage.googleapis.com/v1beta",
        "key_env": "GEMINI_API_KEY",
        "signup": "https://aistudio.google.com/apikey",
    },
    "groq": {
        "label": "Groq (быстрое облако)",
        "kind": "openai",
        "local": False,
        "url_default": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "signup": "https://console.groq.com/keys",
    },
    "openrouter": {
        "label": "OpenRouter (много моделей, есть бесплатные)",
        "kind": "openai",
        "local": False,
        "url_default": "https://openrouter.ai/api/v1",
        "key_env": "OPENROUTER_API_KEY",
        "signup": "https://openrouter.ai/keys",
    },
    "deepseek": {
        "label": "DeepSeek",
        "kind": "openai",
        "local": False,
        "url_default": "https://api.deepseek.com/v1",
        "key_env": "DEEPSEEK_API_KEY",
        "signup": "https://platform.deepseek.com/api_keys",
    },
    "mistral": {
        "label": "Mistral AI",
        "kind": "openai",
        "local": False,
        "url_default": "https://api.mistral.ai/v1",
        "key_env": "MISTRAL_API_KEY",
        "signup": "https://console.mistral.ai/api-keys",
    },
    "demo": {
        "label": "MegaLlama Demo (офлайн, встроенный)",
        "kind": "demo",
        "local": True,
        "url_default": "",
        "hint": "Работает без интернета и ключей — для проверки и тестов",
    },
}

# Порядок локальных провайдеров для авто-выбора
LOCAL_PROVIDERS = ["llamacpp", "ollama", "lmstudio"]

# --------------------------------------------------------------------------
# Модели облака (для списка /v1/models и алиасов)
#   id, provider, tags, context, free
# --------------------------------------------------------------------------

CLOUD_MODELS: List[Dict[str, Any]] = [
    # OpenAI
    {"id": "gpt-4.1", "provider": "openai", "tags": ["smart", "code", "long", "vision"], "context": 1000000},
    {"id": "gpt-4.1-mini", "provider": "openai", "tags": ["fast", "smart", "code", "vision"], "context": 1000000},
    {"id": "gpt-4o", "provider": "openai", "tags": ["smart", "vision"], "context": 128000},
    {"id": "gpt-4o-mini", "provider": "openai", "tags": ["fast", "cheap", "vision"], "context": 128000},
    {"id": "o4-mini", "provider": "openai", "tags": ["reasoning", "code"], "context": 200000},
    {"id": "o3", "provider": "openai", "tags": ["reasoning"], "context": 200000},
    # Anthropic
    {"id": "claude-sonnet-4-20250514", "provider": "anthropic", "tags": ["smart", "code", "long", "vision"], "context": 200000},
    {"id": "claude-3-7-sonnet-latest", "provider": "anthropic", "tags": ["smart", "code", "vision"], "context": 200000},
    {"id": "claude-3-5-haiku-latest", "provider": "anthropic", "tags": ["fast", "cheap"], "context": 200000},
    # Gemini
    {"id": "gemini-2.5-pro", "provider": "gemini", "tags": ["smart", "reasoning", "long", "vision"], "context": 1000000},
    {"id": "gemini-2.5-flash", "provider": "gemini", "tags": ["fast", "smart", "long", "vision", "cheap"], "context": 1000000},
    {"id": "gemini-2.0-flash", "provider": "gemini", "tags": ["fast", "vision", "cheap"], "context": 1000000},
    {"id": "gemini-2.0-flash-lite", "provider": "gemini", "tags": ["fast", "cheap"], "context": 1000000},
    # Groq
    {"id": "llama-3.3-70b-versatile", "provider": "groq", "tags": ["smart", "code"], "context": 128000},
    {"id": "llama-3.1-8b-instant", "provider": "groq", "tags": ["fast", "cheap"], "context": 128000},
    {"id": "qwen/qwen3-32b", "provider": "groq", "tags": ["code", "reasoning"], "context": 128000},
    {"id": "deepseek-r1-distill-llama-70b", "provider": "groq", "tags": ["reasoning"], "context": 128000},
    # DeepSeek
    {"id": "deepseek-chat", "provider": "deepseek", "tags": ["smart", "code", "long", "cheap"], "context": 64000},
    {"id": "deepseek-reasoner", "provider": "deepseek", "tags": ["reasoning", "code"], "context": 64000},
    # Mistral
    {"id": "codestral-latest", "provider": "mistral", "tags": ["code", "fast"], "context": 256000},
    {"id": "mistral-small-latest", "provider": "mistral", "tags": ["fast", "smart", "code"], "context": 128000},
    {"id": "mistral-large-latest", "provider": "mistral", "tags": ["smart", "long"], "context": 128000},
    # OpenRouter (бесплатные :free модели)
    {"id": "deepseek/deepseek-chat-v3-0324:free", "provider": "openrouter", "tags": ["smart", "code", "long"], "context": 160000, "free": True},
    {"id": "deepseek/deepseek-r1:free", "provider": "openrouter", "tags": ["reasoning"], "context": 160000, "free": True},
    {"id": "meta-llama/llama-3.3-70b-instruct:free", "provider": "openrouter", "tags": ["smart", "code"], "context": 128000, "free": True},
    {"id": "qwen/qwen-2.5-coder-32b-instruct:free", "provider": "openrouter", "tags": ["code"], "context": 128000, "free": True},
    {"id": "google/gemma-3-27b-it:free", "provider": "openrouter", "tags": ["vision", "fast"], "context": 128000, "free": True},
]

CLOUD_MODEL_INDEX: Dict[str, Dict[str, Any]] = {m["id"]: m for m in CLOUD_MODELS}

# --------------------------------------------------------------------------
# Спец-модели MegaLlama (работают всегда)
# --------------------------------------------------------------------------

DEMO_MODEL_ID = "megallama-tiny"
VIRTUAL_MODELS = [
    {
        "id": DEMO_MODEL_ID,
        "provider": "demo",
        "tags": ["demo", "offline"],
        "context": 8192,
        "description": "Встроенный офлайн-демо-движок (не настоящая LLM): проверка сервера и UI без интернета.",
    },
    {
        "id": "megallama-embed",
        "provider": "megallama",
        "tags": ["embeddings"],
        "context": 8192,
        "description": "Локальные эмбеддинги для RAG (хэширование слов, без сети и зависимостей).",
    },
]

# --------------------------------------------------------------------------
# Алиасы: имя → упорядоченный список кандидатов "provider:model".
# "*" в модели = первая локально найденная модель этого провайдера.
# "auto" — умный выбор по типу запроса (см. router.py).
# --------------------------------------------------------------------------

LOCAL_STAR = ["llamacpp:*", "ollama:*", "lmstudio:*"]

ALIASES: Dict[str, Dict[str, Any]] = {
    "auto": {
        "description": "Умный автоподбор модели под задачу (локальные, затем бесплатные, затем платные)",
        "candidates": [],
    },
    "fast": {
        "description": "Быстрые ответы",
        "candidates": LOCAL_STAR + [
            "groq:llama-3.1-8b-instant",
            "gemini:gemini-2.0-flash-lite",
            "gemini:gemini-2.0-flash",
            "openrouter:meta-llama/llama-3.3-70b-instruct:free",
            "openai:gpt-4.1-mini",
            "openai:gpt-4o-mini",
            "anthropic:claude-3-5-haiku-latest",
            "mistral:mistral-small-latest",
            "deepseek:deepseek-chat",
            "groq:llama-3.3-70b-versatile",
        ],
    },
    "smart": {
        "description": "Максимальное качество",
        "candidates": LOCAL_STAR + [
            "anthropic:claude-sonnet-4-20250514",
            "openai:gpt-4.1",
            "gemini:gemini-2.5-pro",
            "deepseek:deepseek-chat",
            "groq:llama-3.3-70b-versatile",
            "openrouter:deepseek/deepseek-chat-v3-0324:free",
            "mistral:mistral-large-latest",
            "openai:gpt-4o",
        ],
    },
    "code": {
        "description": "Программирование и отладка",
        "candidates": LOCAL_STAR + [
            "mistral:codestral-latest",
            "deepseek:deepseek-chat",
            "openai:gpt-4.1",
            "anthropic:claude-sonnet-4-20250514",
            "gemini:gemini-2.5-pro",
            "groq:qwen/qwen3-32b",
            "openrouter:qwen/qwen-2.5-coder-32b-instruct:free",
            "groq:llama-3.3-70b-versatile",
            "openai:gpt-4.1-mini",
            "openrouter:meta-llama/llama-3.3-70b-instruct:free",
        ],
    },
    "reasoning": {
        "description": "Логика, математика, сложные задачи",
        "candidates": LOCAL_STAR + [
            "deepseek:deepseek-reasoner",
            "openai:o4-mini",
            "openai:o3",
            "anthropic:claude-sonnet-4-20250514",
            "gemini:gemini-2.5-pro",
            "groq:deepseek-r1-distill-llama-70b",
            "openrouter:deepseek/deepseek-r1:free",
        ],
    },
    "vision": {
        "description": "Работа с изображениями",
        "candidates": LOCAL_STAR + [
            "gemini:gemini-2.5-flash",
            "openai:gpt-4o",
            "openai:gpt-4.1",
            "anthropic:claude-sonnet-4-20250514",
            "openrouter:google/gemma-3-27b-it:free",
            "gemini:gemini-2.0-flash",
        ],
    },
    "long": {
        "description": "Большой контекст и документы",
        "candidates": LOCAL_STAR + [
            "gemini:gemini-2.5-pro",
            "openai:gpt-4.1",
            "anthropic:claude-sonnet-4-20250514",
            "openrouter:meta-llama/llama-3.3-70b-instruct:free",
            "deepseek:deepseek-chat",
            "groq:llama-3.3-70b-versatile",
        ],
    },
    "free": {
        "description": "Только бесплатные варианты (локальные и :free облачные)",
        "candidates": LOCAL_STAR + [
            "openrouter:deepseek/deepseek-chat-v3-0324:free",
            "openrouter:deepseek/deepseek-r1:free",
            "openrouter:meta-llama/llama-3.3-70b-instruct:free",
            "openrouter:qwen/qwen-2.5-coder-32b-instruct:free",
            "openrouter:google/gemma-3-27b-it:free",
            "groq:llama-3.1-8b-instant",
            "gemini:gemini-2.0-flash",
            "gemini:gemini-2.5-flash",
        ],
    },
    "local": {
        "description": "Только модели на этом устройстве (llama.cpp / Ollama / LM Studio)",
        "candidates": LOCAL_STAR,
    },
    "rag": {
        "description": "Ответ по вашим документам (RAG) — поиск + лучшая доступная модель",
        "candidates": [],  # обрабатывается router/сервером: авто-выбор + контекст из базы
    },
}


def all_models_for_listing() -> List[Dict[str, Any]]:
    """Модели для /v1/models: алиасы, виртуальные, облачный каталог."""
    result: List[Dict[str, Any]] = []
    for alias, meta in ALIASES.items():
        result.append({
            "id": alias,
            "object": "model",
            "owned_by": "megallama",
            "type": "alias",
            "description": meta["description"],
            "candidates": meta["candidates"],
        })
    for item in VIRTUAL_MODELS:
        result.append({
            "id": item["id"],
            "object": "model",
            "owned_by": item["provider"],
            "type": "virtual",
            "description": item["description"],
        })
    for item in CLOUD_MODELS:
        result.append({
            "id": item["id"],
            "object": "model",
            "owned_by": item["provider"],
            "type": "model",
            "provider": item["provider"],
            "tags": item["tags"],
            "context": item.get("context", 0),
            "free": bool(item.get("free")),
            "spec": "%s:%s" % (item["provider"], item["id"]),
        })
    return result


def describe_provider(provider: str) -> Tuple[str, Dict[str, Any]]:
    meta = PROVIDERS.get(provider)
    if not meta:
        return provider, {}
    return meta.get("label", provider), meta
