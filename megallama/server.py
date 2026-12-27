"""HTTP-сервер MegaLlama: OpenAI API + Ollama API + RAG + метрики + веб-UI.

Чистый stdlib (http.server, ThreadingHTTPServer) — без FastAPI и других
зависимостей, чтобы ставиться на Android/Termux одной командой.
"""

from __future__ import annotations

import json
import os
import re
import socket
import threading
import time
import urllib.parse
import uuid
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from . import __app_name__, __version__
from .backends import build_backends
from .cache import TTLCache
from .catalog import ALIASES, CLOUD_MODELS, DEMO_MODEL_ID, PROVIDERS, VIRTUAL_MODELS, all_models_for_listing
from .config import load_config, rag_db_path
from .rag import RagStore, augment_messages, embed_text, tokenize
from .router import Router
from .util import (BackendError, clip, content_to_text, estimate_messages_tokens,
                   estimate_tokens, http_json, iso_now, json_dumps, log,
                   messages_has_image, messages_text, now, safe_int, sha256_hex)

STATIC_DIR = Path(__file__).resolve().parent / "static"
AUTH_EXEMPT_PATHS = {"/", "/favicon.ico", "/health", "/api/version"}


# --------------------------------------------------------------------------
# Метрики
# --------------------------------------------------------------------------

class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests: Dict[Tuple[str, int], int] = defaultdict(int)
        self.latency_sum: Dict[str, float] = defaultdict(float)
        self.latency_count: Dict[str, int] = defaultdict(int)
        self.provider_requests: Dict[str, int] = defaultdict(int)
        self.streams_started = 0
        self.client_disconnects = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.rag_hits = 0

    def inc_request(self, endpoint: str, status: int) -> None:
        with self._lock:
            self.requests[(endpoint, int(status))] += 1

    def observe(self, endpoint: str, seconds: float) -> None:
        with self._lock:
            self.latency_sum[endpoint] += max(0.0, float(seconds))
            self.latency_count[endpoint] += 1

    def provider(self, provider: str) -> None:
        with self._lock:
            self.provider_requests[provider] += 1

    def add_usage(self, usage: Any) -> None:
        if not isinstance(usage, dict):
            return
        with self._lock:
            try:
                self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                self.completion_tokens += int(usage.get("completion_tokens") or 0)
            except (TypeError, ValueError):
                pass

    def count(self, name: str) -> None:
        with self._lock:
            if name == "streams":
                self.streams_started += 1
            elif name == "disconnects":
                self.client_disconnects += 1
            elif name == "rag_hits":
                self.rag_hits += 1

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            by_endpoint = {}
            names = set(list(self.latency_count.keys()) + [k[0] for k in self.requests])
            for name in sorted(names):
                count = self.latency_count.get(name, 0)
                by_endpoint[name] = {
                    "requests": sum(v for (ep, _), v in self.requests.items() if ep == name),
                    "latency_avg_ms": round(1000.0 * self.latency_sum.get(name, 0.0) / count, 1)
                    if count else 0.0,
                    "latency_max_ms": None,
                }
            return {
                "requests_by_status": [
                    {"endpoint": ep, "status": st, "count": count}
                    for (ep, st), count in sorted(self.requests.items())
                ],
                "by_endpoint": by_endpoint,
                "provider_requests": dict(sorted(self.provider_requests.items())),
                "streams_started": self.streams_started,
                "client_disconnects": self.client_disconnects,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "rag_hits": self.rag_hits,
            }

    def prometheus(self, state: "AppState") -> str:
        lines: List[str] = []
        snap = self.snapshot()
        lines.append("# HELP megallama_info Информация о сборке")
        lines.append("# TYPE megallama_info gauge")
        lines.append('megallama_info{version="%s"} 1' % __version__)
        lines.append("# HELP megallama_uptime_seconds Время работы сервера")
        lines.append("# TYPE megallama_uptime_seconds gauge")
        lines.append("megallama_uptime_seconds %.1f" % (now() - state.started_at))
        lines.append("# HELP megallama_requests_total Запросы по эндпоинтам и статусам")
        lines.append("# TYPE megallama_requests_total counter")
        for item in snap["requests_by_status"]:
            lines.append('megallama_requests_total{endpoint="%s",status="%s"} %d' % (
                item["endpoint"], item["status"], item["count"]))
        lines.append("# HELP megallama_request_duration_seconds_sum Суммарная длительность")
        lines.append("# TYPE megallama_request_duration_seconds_sum counter")
        with self._lock:
            for endpoint, value in sorted(self.latency_sum.items()):
                lines.append('megallama_request_duration_seconds_sum{endpoint="%s"} %.6f' % (
                    endpoint, value))
            lines.append("# HELP megallama_request_duration_seconds_count Количество замеров")
            lines.append("# TYPE megallama_request_duration_seconds_count counter")
            for endpoint, value in sorted(self.latency_count.items()):
                lines.append('megallama_request_duration_seconds_count{endpoint="%s"} %d' % (
                    endpoint, value))
        lines.append("# HELP megallama_backend_requests_total Запросы к бэкендам")
        lines.append("# TYPE megallama_backend_requests_total counter")
        for provider, count in sorted(snap["provider_requests"].items()):
            lines.append('megallama_backend_requests_total{provider="%s"} %d' % (provider, count))
        lines.append("# HELP megallama_tokens_total Оценка использованных токенов")
        lines.append("# TYPE megallama_tokens_total counter")
        lines.append('megallama_tokens_total{kind="prompt"} %d' % snap["prompt_tokens"])
        lines.append('megallama_tokens_total{kind="completion"} %d' % snap["completion_tokens"])
        if state.cache is not None:
            stats = state.cache.stats()
            lines.append("# HELP megallama_cache_entries Записей в кэше")
            lines.append("# TYPE megallama_cache_entries gauge")
            lines.append("megallama_cache_entries %d" % stats["entries"])
            lines.append("# HELP megallama_cache_hits_total Попадания в кэш")
            lines.append("# TYPE megallama_cache_hits_total counter")
            lines.append('megallama_cache_hits_total{result="hit"} %d' % stats["hits"])
            lines.append('megallama_cache_hits_total{result="miss"} %d' % stats["misses"])
        rag_stats = state.rag.stats()
        lines.append("# HELP megallama_rag_documents Документов в RAG-базе")
        lines.append("# TYPE megallama_rag_documents gauge")
        lines.append("megallama_rag_documents %d" % rag_stats["documents"])
        lines.append("# HELP megallama_rag_chunks Фрагментов в RAG-базе")
        lines.append("# TYPE megallama_rag_chunks gauge")
        lines.append("megallama_rag_chunks %d" % rag_stats["chunks"])
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Состояние приложения
# --------------------------------------------------------------------------

class AppState:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.started_at = now()
        self.backends = build_backends(config)
        self.rag = RagStore(rag_db_path())
        self.router = Router(config, self.backends, self.rag)
        cache_cfg = config.get("cache") or {}
        if cache_cfg.get("enabled", True):
            self.cache: Optional[TTLCache] = TTLCache(
                max_entries=safe_int(cache_cfg.get("max_entries"), 256, 1, 100000),
                ttl_seconds=float(cache_cfg.get("ttl_seconds", 3600)),
            )
        else:
            self.cache = None
        self.metrics = Metrics()
        self._demo_notice_logged = False


# --------------------------------------------------------------------------
# HTTP-сервер
# --------------------------------------------------------------------------

class MegaLlamaHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64

    def __init__(self, address, handler, state: AppState):
        self.state = state
        super().__init__(address, handler)


def _sse_chunk(model: str, delta: Dict[str, Any], chunk_id: str, created: int,
               finish: Any = None) -> Dict[str, Any]:
    return {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def _assemble_chunks(chunks: Iterable[Dict[str, Any]], model: str) -> Dict[str, Any]:
    content_parts: List[str] = []
    finish = "stop"
    usage: Any = None
    chunk_id = "chatcmpl-" + uuid.uuid4().hex[:20]
    created = int(time.time())
    model_used = model
    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        chunk_id = chunk.get("id") or chunk_id
        created = chunk.get("created") or created
        model_used = chunk.get("model") or model_used
        if chunk.get("usage"):
            usage = chunk["usage"]
        choices = chunk.get("choices") or []
        if choices:
            choice = choices[0] or {}
            delta = choice.get("delta") or {}
            piece = delta.get("content")
            if isinstance(piece, str):
                content_parts.append(piece)
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    text = "".join(content_parts)
    if not usage:
        completion = estimate_tokens(text)
        usage = {"prompt_tokens": 0, "completion_tokens": completion,
                 "total_tokens": completion}
    return {
        "id": chunk_id,
        "object": "chat.completion",
        "created": created,
        "model": model_used,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": finish,
        }],
        "usage": usage,
    }


class MegaLlamaHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "MegaLlama/" + __version__
    server: MegaLlamaHTTPServer  # type: ignore[assignment]

    # --- низкоуровневые помощники ----------------------------------------

    @property
    def state(self) -> AppState:
        return self.server.state

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        if not (self.state.config.get("server") or {}).get("log_requests", True):
            return
        log("%s %s" % (self.address_string(), fmt % args), "debug")

    def _cors_headers(self) -> List[Tuple[str, str]]:
        if not (self.state.config.get("server") or {}).get("cors", True):
            return []
        return [
            ("Access-Control-Allow-Origin", "*"),
            ("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS"),
            ("Access-Control-Allow-Headers",
             "Authorization, Content-Type, X-API-Key, X-MegaLlama-No-Cache, X-Rag, "
             "Cache-Control, Accept"),
            ("Access-Control-Max-Age", "86400"),
        ]

    def _send(self, status: int, body: bytes, content_type: str,
              extra_headers: Optional[List[Tuple[str, str]]] = None) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            for key, value in self._cors_headers():
                self.send_header(key, value)
            for key, value in (extra_headers or []):
                self.send_header(key, value)
            self.end_headers()
            self.close_connection = True
            self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self.state.metrics.count("disconnects")

    def _json(self, status: int, obj: Any,
              extra_headers: Optional[List[Tuple[str, str]]] = None) -> None:
        self._send(status, (json_dumps(obj) + "\n").encode("utf-8"),
                   "application/json; charset=utf-8", extra_headers)

    def _text(self, status: int, text: str, content_type: str = "text/plain; charset=utf-8",
              extra_headers: Optional[List[Tuple[str, str]]] = None) -> None:
        self._send(status, text.encode("utf-8"), content_type, extra_headers)

    def _error(self, status: int, message: str, error_type: Optional[str] = None,
               code: Optional[str] = None) -> None:
        if error_type is None:
            error_type = {
                400: "invalid_request_error", 401: "authentication_error",
                403: "permission_error", 404: "not_found_error",
                413: "invalid_request_error", 429: "rate_limit_error",
            }.get(status, "server_error")
        self._json(status, {
            "error": {
                "message": message,
                "type": error_type,
                "param": None,
                "code": code or str(status),
            }
        })

    def _read_json(self) -> Optional[Dict[str, Any]]:
        max_bytes = int((self.state.config.get("server") or {}).get("max_body_mb", 32)) * 1024 * 1024
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise BackendError("некорректный Content-Length", 400, False)
        if length < 0 or length > max_bytes:
            raise BackendError("тело запроса слишком большое (лимит %d МБ)" % (max_bytes // 1024 // 1024),
                               413, False)
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8", "replace"))
        except Exception as exc:  # noqa: BLE001
            raise BackendError("некорректный JSON в теле запроса: %s" % exc, 400, False)
        if not isinstance(data, dict):
            raise BackendError("тело запроса должно быть JSON-объектом", 400, False)
        return data

    # --- авторизация ------------------------------------------------------

    def _check_auth(self, path: str) -> bool:
        required = str((self.state.config.get("server") or {}).get("api_key") or "").strip()
        if not required or path in AUTH_EXEMPT_PATHS:
            return True
        supplied = ""
        auth = self.headers.get("Authorization") or ""
        if auth.lower().startswith("bearer "):
            supplied = auth[7:].strip()
        if not supplied:
            supplied = (self.headers.get("X-API-Key") or "").strip()
        if supplied == required:
            return True
        self._error(401, "Требуется API-ключ MegaLlama: Authorization: Bearer <ключ> "
                         "(настраивается в config.json → server.api_key или --api-key)")
        return False

    # --- диспетчер --------------------------------------------------------

    def do_OPTIONS(self) -> None:  # noqa: N802
        try:
            self.send_response(204)
            for key, value in self._cors_headers():
                self.send_header(key, value)
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")

    def do_DELETE(self) -> None:  # noqa: N802
        self._dispatch("DELETE")

    def do_PUT(self) -> None:  # noqa: N802
        self._dispatch("PUT")

    def _dispatch(self, method: str) -> None:
        started = time.time()
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        query = urllib.parse.parse_qs(parsed.query)
        status = 200
        try:
            if not self._check_auth(path):
                status = 401
                return
            status = self._route(method, path, query)
        except BackendError as exc:
            status = self._http_status(exc)
            self._safe_error(status, exc.message)
        except (BrokenPipeError, ConnectionResetError):
            status = 499
            self.state.metrics.count("disconnects")
        except Exception as exc:  # noqa: BLE001
            status = 500
            log("внутренняя ошибка на %s %s: %r" % (method, path, exc), "err")
            self._safe_error(500, "внутренняя ошибка сервера: %s" % exc)
        finally:
            self.state.metrics.inc_request(path, status)
            self.state.metrics.observe(path, time.time() - started)

    def _safe_error(self, status: int, message: str) -> None:
        try:
            self._error(status, message)
        except Exception:  # noqa: BLE001
            try:
                self._json(status, {"error": {"message": message, "type": "server_error"}})
            except Exception:  # noqa: BLE001
                pass

    @staticmethod
    def _http_status(exc: BackendError) -> int:
        if exc.status in (400, 404, 413, 422, 429):
            return exc.status
        if exc.status == 503:
            return 503
        return 502

    def _route(self, method: str, path: str, query: Dict[str, List[str]]) -> int:
        # --- статика и служебное -----------------------------------------
        if method == "GET" and path == "/":
            return self._serve_index()
        if method == "GET" and path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
            return 204
        if method == "GET" and path == "/manifest.webmanifest":
            return self._serve_static("manifest.webmanifest", "application/manifest+json")
        if method == "GET" and path in ("/icon.svg", "/favicon.svg"):
            return self._serve_static("icon.svg", "image/svg+xml")
        if method == "GET" and path == "/health":
            return self._handle_health()
        if method == "GET" and path == "/metrics":
            self._text(200, self.state.metrics.prometheus(self.state),
                       "text/plain; version=0.0.4; charset=utf-8")
            return 200
        if method == "GET" and path == "/v1/stats":
            return self._handle_stats()
        if method == "GET" and path == "/api/version":
            self._json(200, {"version": __version__})
            return 200
        if method == "GET" and path == "/api/ps":
            self._json(200, {"models": []})
            return 200

        # --- OpenAI API ---------------------------------------------------
        if method == "GET" and path == "/v1/models":
            return self._handle_models_openai()
        if method == "POST" and path == "/v1/chat/completions":
            return self._handle_chat_completions()
        if method == "POST" and path == "/v1/completions":
            return self._handle_completions()
        if method == "POST" and path == "/v1/embeddings":
            return self._handle_embeddings()
        if method == "POST" and path == "/v1/search":
            return self._handle_search()

        # --- документы (RAG) ----------------------------------------------
        if path == "/v1/documents":
            if method == "GET":
                return self._handle_documents_list()
            if method == "POST":
                return self._handle_documents_add()
            if method == "DELETE":
                return self._handle_documents_delete(query, path)
        if method == "DELETE" and path.startswith("/v1/documents/"):
            name = urllib.parse.unquote(path[len("/v1/documents/"):])
            return self._handle_documents_delete({"name": [name]}, path)

        # --- кэш ------------------------------------------------------------
        if method == "POST" and path == "/v1/cache/clear":
            if self.state.cache is not None:
                self.state.cache.clear()
            self._json(200, {"cleared": True})
            return 200

        # --- Ollama API ---------------------------------------------------
        if method == "GET" and path == "/api/tags":
            return self._handle_ollama_tags()
        if method == "POST" and path == "/api/chat":
            return self._handle_ollama_chat()
        if method == "POST" and path == "/api/generate":
            return self._handle_ollama_generate()
        if method == "POST" and path == "/api/show":
            return self._handle_ollama_show()
        if method == "POST" and path == "/api/pull":
            self._error(501, "Скачивание моделей через /api/pull не поддерживается. "
                             "Используйте `megallama pull hf.co/<repo>` в командной строке "
                             "или Ollama для локальных моделей.")
            return 501

        self._error(404, "Неизвестный маршрут: %s %s" % (method, path))
        return 404

    # --- статика ----------------------------------------------------------

    def _serve_index(self) -> int:
        index = STATIC_DIR / "index.html"
        if index.exists():
            html = index.read_text(encoding="utf-8")
        else:
            html = ("<!doctype html><meta charset='utf-8'><title>MegaLlama</title>"
                    "<body style='font-family:sans-serif;padding:2rem'>"
                    "<h1>MegaLlama запущен</h1><p>Веб-интерфейс не найден, но API работает: "
                    "<code>/v1/models</code>, <code>/health</code>.</p></body>")
        self._send(200, html.encode("utf-8"), "text/html; charset=utf-8",
                   [("Cache-Control", "no-store")])
        return 200

    def _serve_static(self, filename: str, content_type: str) -> int:
        path = STATIC_DIR / filename
        if not path.exists():
            self._error(404, "Файл %s не найден" % filename)
            return 404
        self._send(200, path.read_bytes(), content_type,
                   [("Cache-Control", "public, max-age=3600")])
        return 200

    # --- служебные --------------------------------------------------------

    def _handle_health(self) -> int:
        state = self.state
        providers = state.router.provider_status()
        local_models = {p: info.get("models", []) for p, info in providers.items()
                        if info.get("local") and info.get("models")}
        self._json(200, {
            "status": "ok",
            "name": __app_name__,
            "version": __version__,
            "uptime_seconds": round(now() - state.started_at, 1),
            "providers": providers,
            "local_models": local_models,
            "aliases": sorted(ALIASES.keys()),
            "demo_model": DEMO_MODEL_ID,
            "cache": state.cache.stats() if state.cache is not None else {"enabled": False},
            "rag": state.rag.stats(),
            "config": {
                "host": state.config.get("host"),
                "port": state.config.get("port"),
                "auth_required": bool((state.config.get("server") or {}).get("api_key")),
            },
        })
        return 200

    def _handle_stats(self) -> int:
        state = self.state
        self._json(200, {
            "version": __version__,
            "uptime_seconds": round(now() - state.started_at, 1),
            "metrics": state.metrics.snapshot(),
            "cache": state.cache.stats() if state.cache is not None else {"enabled": False},
            "rag": state.rag.stats(),
            "providers": state.router.provider_status(),
        })
        return 200

    def _handle_models_openai(self) -> int:
        state = self.state
        created = int(state.started_at)
        data: List[Dict[str, Any]] = []
        for item in all_models_for_listing():
            entry = {
                "id": item["id"],
                "object": "model",
                "created": created,
                "owned_by": item.get("owned_by", "megallama"),
            }
            for key in ("type", "description", "provider", "tags", "context", "free", "spec"):
                if key in item:
                    entry[key] = item[key]
            data.append(entry)
        # Локально обнаруженные модели добавляем как provider:model
        try:
            discovered = state.router.local_discovered()
        except Exception:  # noqa: BLE001
            discovered = {}
        for provider, models in discovered.items():
            for model in models:
                data.append({
                    "id": "%s:%s" % (provider, model),
                    "object": "model",
                    "created": created,
                    "owned_by": provider,
                    "type": "local",
                    "provider": provider,
                    "spec": "%s:%s" % (provider, model),
                })
        self._json(200, {"object": "list", "data": data})
        return 200

    # --- чат: общая подготовка --------------------------------------------

    def _no_cache(self) -> bool:
        if self.state.cache is None:
            return True
        if (self.headers.get("X-MegaLlama-No-Cache") or "").lower() in ("1", "true", "yes"):
            return True
        cache_control = (self.headers.get("Cache-Control") or "").lower()
        return "no-cache" in cache_control or "no-store" in cache_control

    def _rag_flag(self, body: Dict[str, Any], model: str) -> bool:
        if model.lower() == "rag":
            return True
        flag = body.get("rag")
        if isinstance(flag, bool) and flag:
            return True
        meta = body.get("megallama")
        if isinstance(meta, dict) and meta.get("rag"):
            return True
        header = (self.headers.get("X-Rag") or "").lower()
        return header in ("1", "true", "yes")

    def _prepare_chat(self, messages: List[Dict[str, Any]], model: str,
                      body: Dict[str, Any], options: Optional[Dict[str, Any]] = None
                      ) -> Tuple[Dict[str, Any], str, Dict[str, Any], str]:
        """Собирает запрос для роутера, добавляет RAG-контекст, считает ключ кэша."""
        state = self.state
        clean: List[Dict[str, Any]] = []
        for message in messages:
            if not isinstance(message, dict):
                continue
            clean.append({"role": message.get("role") or "user",
                          "content": message.get("content")})
        if not clean:
            raise BackendError("поле messages обязательно и должно быть непустым списком",
                               400, False)
        model_requested = (model or "auto").strip() or "auto"
        rag_flag = self._rag_flag(body, model_requested)
        rag_meta: Dict[str, Any] = {"enabled": False, "documents": [], "hits": 0}
        if rag_flag:
            last_user = ""
            user_texts: List[str] = []
            for message in reversed(clean):
                if message.get("role") == "user":
                    user_texts.append(content_to_text(message.get("content")))
                    if len(user_texts) >= 2:
                        break
            last_user = "\n".join(reversed(user_texts))
            context, hits = state.rag.build_context(last_user, state.config.get("rag") or {})
            if context:
                clean = augment_messages(clean, context)
            rag_meta = {
                "enabled": True,
                "documents": sorted({h["doc"] for h in hits}),
                "hits": len(hits),
                "sources": [{"doc": h["doc"], "idx": h["idx"], "score": h["score"]}
                            for h in hits],
            }
            if hits:
                state.metrics.count("rag_hits")
            if model_requested.lower() == "rag":
                router_model = "auto"
            else:
                router_model = model_requested
        else:
            router_model = model_requested

        req: Dict[str, Any] = {
            "model": router_model,
            "messages": clean,
        }
        for key in ("temperature", "top_p", "max_tokens", "max_completion_tokens",
                    "stop", "presence_penalty", "frequency_penalty", "seed",
                    "response_format", "tools", "tool_choice", "user",
                    "reasoning_effort", "n"):
            if key in body and body[key] is not None:
                req[key] = body[key]
        if options:
            for key, value in options.items():
                if value is not None:
                    req[key] = value

        key_obj = {k: v for k, v in req.items() if k != "stream"}
        key_obj["_requested_model"] = model_requested
        key_obj["_rag"] = bool(rag_flag)
        cache_key = sha256_hex(key_obj)
        return req, model_requested, rag_meta, cache_key

    def _meta_extra(self, target: Any, model_requested: str, rag_meta: Dict[str, Any],
                    cached: bool, fallback_errors: List[str],
                    intent: Optional[str] = None) -> Dict[str, Any]:
        meta: Dict[str, Any] = {
            "requested_model": model_requested,
            "provider": target.provider,
            "model": target.model,
            "spec": target.spec,
            "cached": cached,
            "fallback_errors": list(fallback_errors),
            "rag": rag_meta,
        }
        if intent:
            meta["intent"] = intent
        return meta

    # --- OpenAI: chat completions -------------------------------------------

    def _handle_chat_completions(self) -> int:
        body = self._read_json() or {}
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            self._error(400, "поле messages обязательно и должно быть непустым списком")
            return 400
        model = str(body.get("model") or "auto")
        stream = bool(body.get("stream"))
        req, model_requested, rag_meta, cache_key = self._prepare_chat(messages, model, body)
        use_cache = not self._no_cache()
        cached = self.state.cache.get(cache_key) if use_cache else None

        if cached is not None:
            meta = dict(cached.get("x_megallama") or {})
            meta["cached"] = True
            if not stream:
                response = dict(cached)
                response["x_megallama"] = meta
                self.state.metrics.add_usage(response.get("usage"))
                self._json(200, response)
                return 200
            # Потоковый ответ из кэша: нарезаем сохранённый текст
            return self._replay_stream(cached, meta, model_requested)

        if not stream:
            started = time.time()
            try:
                result = self.state.router.chat(req)
            except BackendError as exc:
                self._error(self._http_status(exc), exc.message)
                return self._http_status(exc)
            self.state.metrics.provider(result.target.provider)
            self.state.metrics.add_usage(result.response.get("usage"))
            response = result.response
            response.setdefault("object", "chat.completion")
            response.setdefault("created", int(time.time()))
            response.setdefault("model", result.target.model)
            meta = self._meta_extra(result.target, model_requested, rag_meta, False,
                                    result.fallback_errors)
            response["x_megallama"] = meta
            if use_cache and self.state.cache is not None:
                self.state.cache.set(cache_key, dict(response))
            latency = time.time() - started
            log("chat → %s (%s) %.2fс" % (result.target.spec, model_requested, latency), "info")
            self._json(200, response, [("X-MegaLlama-Target", result.target.spec)])
            return 200

        # --- потоковый ответ -------------------------------------------------
        started = time.time()
        try:
            result = self.state.router.stream_chat(req)
        except BackendError as exc:
            self._error(self._http_status(exc), exc.message)
            return self._http_status(exc)
        self.state.metrics.provider(result.target.provider)
        self.state.metrics.count("streams")

        chunk_id = "chatcmpl-" + uuid.uuid4().hex[:20]
        created = int(time.time())
        model_used = result.target.model
        meta = self._meta_extra(result.target, model_requested, rag_meta, False,
                                result.fallback_errors)
        self._start_sse([
            ("X-MegaLlama-Target", result.target.spec),
            ("X-MegaLlama-Provider", result.target.provider),
            ("X-MegaLlama-Model", result.target.model),
        ])
        content_parts: List[str] = []
        usage: Any = None
        finish = "stop"
        role_sent = False
        try:
            for chunk in result.iterator:
                if not isinstance(chunk, dict):
                    continue
                chunk_id = chunk.get("id") or chunk_id
                created = chunk.get("created") or created
                model_used = chunk.get("model") or model_used
                if chunk.get("usage"):
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0] or {}
                delta = dict(choice.get("delta") or {})
                if not role_sent and delta:
                    delta.setdefault("role", "assistant")
                    role_sent = True
                if delta.get("content"):
                    content_parts.append(str(delta["content"]))
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
                out: Dict[str, Any] = {
                    "id": chunk_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_used,
                    "choices": [{"index": 0, "delta": delta,
                                 "finish_reason": choice.get("finish_reason")}],
                }
                if chunk.get("usage"):
                    out["usage"] = chunk["usage"]
                self._write_sse(out)
            translated = _assemble_chunks([{
                "id": chunk_id, "created": created, "model": model_used,
                "choices": [{"delta": {"content": "".join(content_parts)},
                             "finish_reason": finish}],
                "usage": usage,
            }], model_used)
            if use_cache and self.state.cache is not None:
                translated["x_megallama"] = meta
                self.state.cache.set(cache_key, translated)
            final = {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_used,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
            }
            if usage:
                final["usage"] = usage
            self._write_sse(final)
            self._end_sse()
        except (BrokenPipeError, ConnectionResetError):
            self.state.metrics.count("disconnects")
        except BackendError as exc:
            log("ошибка потока: %s" % exc.message, "err")
            try:
                self._write_sse({"error": {"message": exc.message, "type": "server_error"}})
                self._end_sse()
            except (BrokenPipeError, ConnectionResetError):
                self.state.metrics.count("disconnects")
        else:
            self.state.metrics.add_usage(usage)
            log("chat stream → %s (%s) %.2fс" % (result.target.spec, model_requested,
                                                 time.time() - started), "info")
        finally:
            close = getattr(result.iterator, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass
        return 200

    def _replay_stream(self, cached: Dict[str, Any], meta: Dict[str, Any],
                       model_requested: str) -> int:
        content = ""
        try:
            content = cached["choices"][0]["message"]["content"] or ""
        except Exception:  # noqa: BLE001
            content = ""
        chunk_id = cached.get("id") or ("chatcmpl-" + uuid.uuid4().hex[:20])
        created = cached.get("created") or int(time.time())
        model_used = cached.get("model") or model_requested
        self.state.metrics.add_usage(cached.get("usage"))
        self.state.metrics.count("streams")
        self._start_sse([("X-MegaLlama-Cache", "HIT"), ("X-MegaLlama-Target", meta.get("spec", ""))])
        try:
            words = content.split(" ")
            buf: List[str] = []
            for index, word in enumerate(words):
                buf.append(word)
                if len(" ".join(buf)) >= 24 or index == len(words) - 1:
                    piece = " ".join(buf) + (" " if index != len(words) - 1 else "")
                    buf = []
                    self._write_sse(_sse_chunk(model_used, {"content": piece}, chunk_id,
                                               created))
            self._write_sse(_sse_chunk(model_used, {}, chunk_id, created, "stop"))
            self._end_sse()
        except (BrokenPipeError, ConnectionResetError):
            self.state.metrics.count("disconnects")
        return 200

    def _start_sse(self, extra_headers: Optional[List[Tuple[str, str]]] = None) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        for key, value in self._cors_headers():
            self.send_header(key, value)
        for key, value in (extra_headers or []):
            self.send_header(key, value)
        self.end_headers()
        self.close_connection = True

    def _write_sse(self, obj: Any) -> None:
        self.wfile.write(("data: " + json_dumps(obj) + "\n\n").encode("utf-8"))
        self.wfile.flush()

    def _end_sse(self) -> None:
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    # --- OpenAI: legacy completions -----------------------------------------

    def _handle_completions(self) -> int:
        body = self._read_json() or {}
        prompt = body.get("prompt")
        if isinstance(prompt, list):
            prompt = "\n".join(str(p) for p in prompt)
        if prompt is None:
            self._error(400, "поле prompt обязательно")
            return 400
        model = str(body.get("model") or "auto")
        stream = bool(body.get("stream"))
        messages = [{"role": "user", "content": str(prompt)}]
        req, model_requested, rag_meta, cache_key = self._prepare_chat(messages, model, body)
        req.pop("messages")
        req["messages"] = messages
        use_cache = not self._no_cache()
        completion_id = "cmpl-" + uuid.uuid4().hex[:20]
        created = int(time.time())

        if not stream:
            cached = self.state.cache.get(cache_key) if use_cache else None
            if cached is not None and "choices" in cached and cached["choices"]:
                content = (cached["choices"][0].get("message") or {}).get("content", "")
                usage = cached.get("usage")
                model_used = cached.get("model", model_requested)
            else:
                result = self.state.router.chat(req)
                self.state.metrics.provider(result.target.provider)
                content = result.response["choices"][0]["message"].get("content", "")
                usage = result.response.get("usage")
                model_used = result.target.model
                self.state.metrics.add_usage(usage)
                cache_obj = {
                    "id": completion_id, "created": created, "model": model_used,
                    "choices": [{"index": 0, "message": {"role": "assistant",
                                                         "content": content},
                                 "finish_reason": "stop"}],
                    "usage": usage,
                    "x_megallama": self._meta_extra(result.target, model_requested,
                                                    rag_meta, False, result.fallback_errors),
                }
                if use_cache and self.state.cache is not None:
                    self.state.cache.set(cache_key, cache_obj)
            self._json(200, {
                "id": completion_id,
                "object": "text_completion",
                "created": created,
                "model": model_used,
                "choices": [{"text": content, "index": 0, "logprobs": None,
                             "finish_reason": "stop"}],
                "usage": usage or {"prompt_tokens": 0, "completion_tokens": 0,
                                   "total_tokens": 0},
            })
            return 200

        try:
            result = self.state.router.stream_chat(req)
        except BackendError as exc:
            self._error(self._http_status(exc), exc.message)
            return self._http_status(exc)
        self.state.metrics.provider(result.target.provider)
        self.state.metrics.count("streams")
        self._start_sse([("X-MegaLlama-Target", result.target.spec)])
        usage: Any = None
        finish = "stop"
        model_used = result.target.model
        parts: List[str] = []
        try:
            for chunk in result.iterator:
                if chunk.get("usage"):
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0] or {}
                piece = (choice.get("delta") or {}).get("content") or ""
                if piece:
                    parts.append(piece)
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
                model_used = chunk.get("model") or model_used
                self._write_sse({
                    "id": completion_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_used,
                    "choices": [{"text": piece, "index": 0, "logprobs": None,
                                 "finish_reason": None}],
                })
            self._write_sse({
                "id": completion_id,
                "object": "text_completion",
                "created": created,
                "model": model_used,
                "choices": [{"text": "", "index": 0, "logprobs": None,
                             "finish_reason": finish}],
                "usage": usage,
            })
            self._end_sse()
        except (BrokenPipeError, ConnectionResetError):
            self.state.metrics.count("disconnects")
        except BackendError as exc:
            try:
                self._write_sse({"error": {"message": exc.message, "type": "server_error"}})
                self._end_sse()
            except (BrokenPipeError, ConnectionResetError):
                self.state.metrics.count("disconnects")
        else:
            self.state.metrics.add_usage(usage)
            if use_cache and self.state.cache is not None:
                self.state.cache.set(cache_key, {
                    "id": completion_id, "created": created, "model": model_used,
                    "choices": [{"index": 0, "message": {"role": "assistant",
                                                         "content": "".join(parts)},
                                 "finish_reason": finish}],
                    "usage": usage or {"prompt_tokens": 0,
                                       "completion_tokens": estimate_tokens("".join(parts)),
                                       "total_tokens": estimate_tokens("".join(parts))},
                })
        finally:
            close = getattr(result.iterator, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass
        return 200

    # --- OpenAI: embeddings --------------------------------------------------

    def _handle_embeddings(self) -> int:
        body = self._read_json() or {}
        raw_input = body.get("input")
        if raw_input is None:
            self._error(400, "поле input обязательно (строка или список строк)")
            return 400
        if isinstance(raw_input, str):
            texts = [raw_input]
        elif isinstance(raw_input, list):
            texts = []
            for item in raw_input:
                if isinstance(item, str):
                    texts.append(item)
                elif isinstance(item, list):
                    texts.append(" ".join(str(t) for t in item))
                else:
                    texts.append(str(item))
        else:
            texts = [str(raw_input)]
        model = str(body.get("model") or "megallama-embed")
        data = []
        tokens_total = 0
        for index, text in enumerate(texts):
            tokens_total += estimate_tokens(text)
            data.append({
                "object": "embedding",
                "index": index,
                "embedding": embed_text(text),
            })
        self._json(200, {
            "object": "list",
            "data": data,
            "model": model,
            "usage": {"prompt_tokens": tokens_total, "total_tokens": tokens_total},
        })
        return 200

    # --- RAG: документы и поиск ---------------------------------------------

    def _handle_documents_list(self) -> int:
        docs = self.state.rag.list_documents()
        self._json(200, {"object": "list", "data": docs, "stats": self.state.rag.stats()})
        return 200

    def _handle_documents_add(self) -> int:
        body = self._read_json() or {}
        rag_cfg = self.state.config.get("rag") or {}
        chunk_chars = safe_int(rag_cfg.get("chunk_chars"), 1200, 200, 20000)
        overlap = safe_int(rag_cfg.get("overlap_chars"), 150, 0, 5000)
        items: List[Dict[str, Any]] = []
        if isinstance(body.get("documents"), list):
            for item in body["documents"]:
                if isinstance(item, dict):
                    items.append(item)
        else:
            items.append(body)
        if not items:
            self._error(400, "нужно передать {\"name\": \"...\", \"text\": \"...\"}")
            return 400
        created = []
        try:
            for item in items:
                name = item.get("name")
                text = item.get("text")
                if text is None:
                    text = item.get("content")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("поле text обязательно и должно быть непустым")
                created.append(self.state.rag.add_document(
                    str(name) if name else "", text, chunk_chars, overlap))
        except ValueError as exc:
            self._error(400, str(exc))
            return 400
        self._json(200, {"created": created, "stats": self.state.rag.stats()})
        return 200

    def _handle_documents_delete(self, query: Dict[str, List[str]],
                                 path: str) -> int:
        name = (query.get("name") or [""])[0]
        if not name and path.startswith("/v1/documents/"):
            name = urllib.parse.unquote(path[len("/v1/documents/"):])
        if not name:
            self._error(400, "укажите name документа: DELETE /v1/documents?name=...")
            return 400
        deleted = self.state.rag.delete_document(name)
        if not deleted:
            self._error(404, "документ «%s» не найден" % name)
            return 404
        self._json(200, {"deleted": True, "name": name, "stats": self.state.rag.stats()})
        return 200

    def _handle_search(self) -> int:
        body = self._read_json() or {}
        query = str(body.get("query") or "").strip()
        if not query:
            self._error(400, "поле query обязательно")
            return 400
        k = safe_int(body.get("k"), 4, 1, 50)
        results = self.state.rag.search(query, k=k)
        self._json(200, {"query": query, "results": results})
        return 200

    # --- Ollama API -----------------------------------------------------------

    def _handle_ollama_tags(self) -> int:
        state = self.state
        modified = iso_now()
        models: List[Dict[str, Any]] = []

        def add(name: str, family: str = "", size: int = 0) -> None:
            models.append({
                "name": name,
                "model": name,
                "modified_at": modified,
                "size": size,
                "digest": "",
                "details": {
                    "parent_model": "",
                    "format": "gguf" if ":" in name and name.split(":")[0] in
                              ("llamacpp", "ollama", "lmstudio") else "megallama",
                    "family": family or "megallama",
                    "families": [family or "megallama"],
                    "parameter_size": "",
                    "quantization_level": "",
                },
            })

        for alias in ALIASES:
            add(alias, "alias")
        add(DEMO_MODEL_ID, "demo")
        try:
            discovered = state.router.local_discovered()
        except Exception:  # noqa: BLE001
            discovered = {}
        for provider, names in discovered.items():
            for model in names:
                add("%s:%s" % (provider, model), provider)
        status = state.router.provider_status()
        for entry in CLOUD_MODELS:
            if status.get(entry["provider"], {}).get("available"):
                add("%s:%s" % (entry["provider"], entry["id"]), entry["provider"])
        self._json(200, {"models": models})
        return 200

    def _handle_ollama_show(self) -> int:
        body = self._read_json() or {}
        name = str(body.get("name") or body.get("model") or "auto")
        info = {
            "modelfile": "",
            "parameters": "",
            "template": "",
            "modelfile_source": "MegaLlama",
            "details": {
                "parent_model": "",
                "format": "megallama",
                "family": "megallama",
                "families": ["megallama"],
                "parameter_size": "",
                "quantization_level": "",
            },
            "model_info": {},
            "capabilities": ["completion"],
        }
        if name in ALIASES:
            info["capabilities"] = ["completion", "tools"]
            info["description"] = ALIASES[name]["description"]
        elif name == DEMO_MODEL_ID:
            info["description"] = "Встроенный офлайн-демо-движок (не настоящая LLM)"
        self._json(200, info)
        return 200

    def _ollama_options(self, body: Dict[str, Any]) -> Dict[str, Any]:
        options = body.get("options")
        mapped: Dict[str, Any] = {}
        if isinstance(options, dict):
            if options.get("temperature") is not None:
                mapped["temperature"] = options["temperature"]
            if options.get("top_p") is not None:
                mapped["top_p"] = options["top_p"]
            if options.get("seed") is not None:
                mapped["seed"] = options["seed"]
            if options.get("num_predict") is not None:
                try:
                    mapped["max_tokens"] = int(options["num_predict"])
                except (TypeError, ValueError):
                    pass
            if options.get("stop") is not None:
                mapped["stop"] = options["stop"]
        if body.get("tools"):
            mapped["tools"] = body["tools"]
        return mapped

    def _ollama_respond(self, messages: List[Dict[str, Any]], body: Dict[str, Any],
                        kind: str) -> int:
        state = self.state
        model_requested = str(body.get("model") or "auto")
        stream = body.get("stream", True)
        if isinstance(stream, str):
            stream = stream.lower() not in ("false", "0", "no")
        stream = bool(stream)
        options = self._ollama_options(body)
        req, model_requested, rag_meta, cache_key = self._prepare_chat(
            messages, model_requested, body, options)
        use_cache = not self._no_cache()
        started = time.time()
        created_at = iso_now()
        model_name = model_requested

        if not stream:
            cached = state.cache.get(cache_key) if use_cache else None
            if cached is not None:
                content = ""
                try:
                    content = cached["choices"][0]["message"]["content"] or ""
                except Exception:  # noqa: BLE001
                    content = ""
                usage = cached.get("usage") or {}
                target_spec = (cached.get("x_megallama") or {}).get("spec", "cache")
                model_used = cached.get("model") or model_requested
            else:
                result = state.router.chat(req)
                state.metrics.provider(result.target.provider)
                content = result.response["choices"][0]["message"].get("content") or ""
                usage = result.response.get("usage") or {}
                target_spec = result.target.spec
                model_used = result.target.model
                state.metrics.add_usage(usage)
                if use_cache and state.cache is not None:
                    state.cache.set(cache_key, {
                        "id": "chatcmpl-" + uuid.uuid4().hex[:20],
                        "object": "chat.completion", "created": int(time.time()),
                        "model": model_used,
                        "choices": [{"index": 0,
                                     "message": {"role": "assistant", "content": content},
                                     "finish_reason": "stop"}],
                        "usage": usage,
                        "x_megallama": self._meta_extra(
                            result.target, model_requested, rag_meta, False,
                            result.fallback_errors),
                    })
            payload: Dict[str, Any] = {
                "model": model_name,
                "created_at": created_at,
                "done": True,
                "done_reason": "stop",
                "total_duration": int((time.time() - started) * 1e9),
                "prompt_eval_count": int(usage.get("prompt_tokens") or 0),
                "eval_count": int(usage.get("completion_tokens") or 0),
            }
            if kind == "chat":
                payload["message"] = {"role": "assistant", "content": content}
            else:
                payload["response"] = content
                payload["context"] = []
            self.state.metrics.inc_request("/api/" + kind, 200)
            self._json(200, payload, [("X-MegaLlama-Target", target_spec)])
            return 200

        # потоковый NDJSON
        try:
            result = state.router.stream_chat(req)
        except BackendError as exc:
            status = self._http_status(exc)
            self._json(status, {"error": exc.message})
            return status
        state.metrics.provider(result.target.provider)
        state.metrics.count("streams")
        model_used = result.target.model
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        for key, value in self._cors_headers():
            self.send_header(key, value)
        self.send_header("X-MegaLlama-Target", result.target.spec)
        self.end_headers()
        self.close_connection = True
        usage: Any = None
        finish = "stop"
        try:
            for chunk in result.iterator:
                if chunk.get("usage"):
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0] or {}
                piece = (choice.get("delta") or {}).get("content") or ""
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
                if piece:
                    line: Dict[str, Any] = {
                        "model": model_name,
                        "created_at": iso_now(),
                        "done": False,
                    }
                    if kind == "chat":
                        line["message"] = {"role": "assistant", "content": piece}
                    else:
                        line["response"] = piece
                    self._write_ndjson(line)
            final: Dict[str, Any] = {
                "model": model_name,
                "created_at": iso_now(),
                "done": True,
                "done_reason": finish,
                "total_duration": int((time.time() - started) * 1e9),
                "prompt_eval_count": int((usage or {}).get("prompt_tokens") or 0),
                "eval_count": int((usage or {}).get("completion_tokens") or 0),
            }
            if kind == "chat":
                final["message"] = {"role": "assistant", "content": ""}
            else:
                final["response"] = ""
                final["context"] = []
            self._write_ndjson(final)
        except (BrokenPipeError, ConnectionResetError):
            state.metrics.count("disconnects")
        except BackendError as exc:
            try:
                self._write_ndjson({"error": exc.message, "done": True})
            except (BrokenPipeError, ConnectionResetError):
                state.metrics.count("disconnects")
        else:
            state.metrics.add_usage(usage)
        finally:
            close = getattr(result.iterator, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass
        return 200

    def _write_ndjson(self, obj: Any) -> None:
        self.wfile.write((json_dumps(obj) + "\n").encode("utf-8"))
        self.wfile.flush()

    def _handle_ollama_chat(self) -> int:
        body = self._read_json() or {}
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            self._json(400, {"error": "поле messages обязательно и должно быть непустым списком"})
            return 400
        return self._ollama_respond(messages, body, "chat")

    def _handle_ollama_generate(self) -> int:
        body = self._read_json() or {}
        messages: List[Dict[str, Any]] = []
        system = body.get("system")
        if isinstance(system, str) and system.strip():
            messages.append({"role": "system", "content": system})
        prompt = body.get("prompt")
        if prompt is None:
            prompt = ""
        if not isinstance(prompt, str):
            prompt = str(prompt)
        if prompt.strip() or not messages:
            messages.append({"role": "user", "content": prompt})
        return self._ollama_respond(messages, body, "generate")


# --------------------------------------------------------------------------
# Фабрика сервера
# --------------------------------------------------------------------------

def create_server(config: Optional[Dict[str, Any]] = None, host: Optional[str] = None,
                  port: Optional[int] = None) -> MegaLlamaHTTPServer:
    cfg = config if config is not None else load_config()
    state = AppState(cfg)
    bind_host = host or cfg.get("host") or "127.0.0.1"
    bind_port = int(port if port is not None else cfg.get("port", 11435))
    httpd = MegaLlamaHTTPServer((bind_host, bind_port), MegaLlamaHandler, state)
    return httpd


def server_addresses(host: str, port: int) -> List[str]:
    """Возвращает URL-ы, по которым сервер доступен (localhost + LAN IP)."""
    urls = ["http://127.0.0.1:%d" % port]
    if host in ("0.0.0.0", "::", ""):
        try:
            ip = socket.gethostbyname(socket.gethostname())
            if ip and not ip.startswith("127."):
                urls.append("http://%s:%d" % (ip, port))
        except Exception:  # noqa: BLE001
            pass
    elif host not in ("127.0.0.1", "localhost"):
        urls = ["http://%s:%d" % (host, port)]
    return urls
