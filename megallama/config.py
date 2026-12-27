"""Конфигурация MegaLlama: ~/.megallama/config.json + переменные окружения."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

APP_DIR_NAME = ".megallama"


def home_dir() -> Path:
    custom = os.environ.get("MEGALLAMA_HOME")
    if custom:
        return Path(custom).expanduser()
    return Path.home() / APP_DIR_NAME


def config_path() -> Path:
    return home_dir() / "config.json"


def models_dir() -> Path:
    return home_dir() / "models"


def rag_db_path() -> Path:
    return home_dir() / "rag.db"


def history_path() -> Path:
    return home_dir() / "history.jsonl"


# Значения по умолчанию. Всё, что можно поменять, живёт здесь.
DEFAULT_CONFIG: Dict[str, Any] = {
    "version": 1,
    "host": "127.0.0.1",
    "port": 11435,
    "server": {
        "api_key": "",
        "cors": True,
        "log_requests": True,
        "max_body_mb": 32,
        "read_timeout": 30,
    },
    "cache": {
        "enabled": True,
        "ttl_seconds": 3600,
        "max_entries": 256,
    },
    "router": {
        "local_first": True,
        "allow_demo_fallback": True,
    },
    "rag": {
        "chunk_chars": 1200,
        "overlap_chars": 150,
        "top_k": 4,
        "max_context_chars": 6000,
    },
    "backends": {
        "llamacpp": {"url": "http://127.0.0.1:8080/v1"},
        "ollama": {"url": "http://127.0.0.1:11434/v1"},
        "lmstudio": {"url": "http://127.0.0.1:1234/v1"},
        "openai": {"url": "https://api.openai.com/v1", "key_env": "OPENAI_API_KEY"},
        "anthropic": {"url": "https://api.anthropic.com/v1", "key_env": "ANTHROPIC_API_KEY"},
        "gemini": {
            "url": "https://generativelanguage.googleapis.com/v1beta",
            "key_env": "GEMINI_API_KEY",
        },
        "groq": {"url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY"},
        "openrouter": {"url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY"},
        "deepseek": {"url": "https://api.deepseek.com/v1", "key_env": "DEEPSEEK_API_KEY"},
        "mistral": {"url": "https://api.mistral.ai/v1", "key_env": "MISTRAL_API_KEY"},
    },
    # Ключи, добавленные через `megallama key set`. Файл config.json создаётся с правами 600.
    "keys": {},
    "local_llama": {
        "binary": "llama-server",
        "model": "",
        "port": 8080,
        "ctx": 4096,
        "gpu_layers": 0,
        "threads": 0,
    },
}


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path: Optional[Path] = None) -> Dict[str, Any]:
    cfg_file = Path(path) if path else config_path()
    user_cfg: Dict[str, Any] = {}
    if cfg_file.exists():
        try:
            user_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            if not isinstance(user_cfg, dict):
                user_cfg = {}
        except Exception:  # noqa: BLE001
            user_cfg = {}
    cfg = deep_merge(DEFAULT_CONFIG, user_cfg)

    # Переменные окружения имеют приоритет над файлом.
    if os.environ.get("MEGALLAMA_HOST"):
        cfg["host"] = os.environ["MEGALLAMA_HOST"]
    if os.environ.get("MEGALLAMA_PORT"):
        try:
            cfg["port"] = int(os.environ["MEGALLAMA_PORT"])
        except ValueError:
            pass
    if os.environ.get("MEGALLAMA_API_KEY") and not cfg["server"].get("api_key"):
        cfg["server"]["api_key"] = os.environ["MEGALLAMA_API_KEY"]
    if os.environ.get("MEGALLAMA_NO_CACHE"):
        cfg["cache"]["enabled"] = False
    return cfg


def save_config(cfg: Dict[str, Any], path: Optional[Path] = None) -> Path:
    cfg_file = Path(path) if path else config_path()
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cfg_file.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, cfg_file)
    return cfg_file


def get_key(cfg: Dict[str, Any], provider: str) -> str:
    """Ключ провайдера: config['keys'] → переменная окружения провайдера → общие."""
    keys = cfg.get("keys") or {}
    if keys.get(provider):
        return str(keys[provider])
    backend_cfg = (cfg.get("backends") or {}).get(provider) or {}
    env_names = []
    if backend_cfg.get("key_env"):
        env_names.append(str(backend_cfg["key_env"]))
    env_names.append(provider.upper() + "_API_KEY")
    if provider == "gemini":
        env_names.append("GOOGLE_API_KEY")
    if provider == "openai":
        env_names.append("OPENAI_KEY")
    for name in env_names:
        value = os.environ.get(name)
        if value:
            return value.strip()
    return ""


def set_key(cfg: Dict[str, Any], provider: str, key: str) -> None:
    keys = cfg.setdefault("keys", {})
    if key:
        keys[provider] = key.strip()
    else:
        keys.pop(provider, None)
