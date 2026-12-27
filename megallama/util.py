"""Общие утилиты: JSON, HTTP, оценка токенов, цветной вывод."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple


# --------------------------------------------------------------------------
# Время / JSON / хэши
# --------------------------------------------------------------------------

def now() -> float:
    return time.time()


def iso_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def json_pretty(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


def sha256_hex(data: Any) -> str:
    if not isinstance(data, (str, bytes)):
        data = json_dumps(data)
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def clip(text: str, limit: int = 120) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


# --------------------------------------------------------------------------
# Работа с сообщениями (OpenAI-формат)
# --------------------------------------------------------------------------

def content_to_text(content: Any) -> str:
    """Достаёт простой текст из content (строка или список частей)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") in ("text", "input_text") and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("text"), dict) and isinstance(item["text"].get("value"), str):
                    parts.append(item["text"]["value"])
        return "\n".join(p for p in parts if p)
    if isinstance(content, dict) and isinstance(content.get("text"), str):
        return content["text"]
    return str(content)


def content_has_image(content: Any) -> bool:
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict):
                if item.get("type") in ("image_url", "input_image", "image"):
                    return True
                if "image_url" in item:
                    return True
    return False


def messages_has_image(messages: Any) -> bool:
    if not isinstance(messages, list):
        return False
    for m in messages:
        if isinstance(m, dict) and content_has_image(m.get("content")):
            return True
    return False


def messages_text(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    out: List[str] = []
    for m in messages:
        if isinstance(m, dict):
            out.append(content_to_text(m.get("content")))
    return "\n".join(out)


def estimate_tokens(text: Any) -> int:
    if not isinstance(text, str):
        text = content_to_text(text)
    if not text:
        return 0
    # Грубая, но устойчивая оценка: ~4 символа на токен (латиница) и ~2.5 (кириллица)
    return max(1, int(len(text) / 3.5))


def estimate_messages_tokens(messages: Any) -> int:
    total = 0
    if isinstance(messages, list):
        for m in messages:
            if isinstance(m, dict):
                total += estimate_tokens(content_to_text(m.get("content"))) + 4
    return total


# --------------------------------------------------------------------------
# HTTP-клиент (stdlib) с внятными ошибками
# --------------------------------------------------------------------------

class BackendError(Exception):
    """Ошибка обращения к бэкенду (сеть, HTTP, неверный ответ)."""

    def __init__(self, message: str, status: int = 502, retryable: bool = True,
                 provider: str = ""):
        super().__init__(message)
        self.message = str(message)
        self.status = int(status or 502)
        self.retryable = retryable
        self.provider = provider

    def __str__(self) -> str:
        return self.message


class HttpResult:
    __slots__ = ("status", "body", "headers")

    def __init__(self, status: int, body: bytes, headers: Any):
        self.status = status
        self.body = body
        self.headers = headers

    def text(self) -> str:
        return self.body.decode("utf-8", "replace")

    def json(self) -> Any:
        try:
            return json.loads(self.body.decode("utf-8", "replace"))
        except Exception as exc:  # noqa: BLE001
            raise BackendError("некорректный JSON от бэкенда: %s" % exc, 502)


def _error_from_http(exc: "urllib.error.HTTPError", provider: str = "") -> BackendError:
    raw = b""
    try:
        raw = exc.read()
    except Exception:  # noqa: BLE001
        pass
    message = ""
    try:
        parsed = json.loads(raw.decode("utf-8", "replace"))
        err = parsed.get("error") if isinstance(parsed, dict) else None
        if isinstance(err, dict):
            message = err.get("message") or json_dumps(err)
        elif isinstance(err, str):
            message = err
        elif isinstance(parsed, dict) and isinstance(parsed.get("message"), str):
            message = parsed["message"]
    except Exception:  # noqa: BLE001
        message = raw.decode("utf-8", "replace")[:300]
    if not message:
        message = str(exc)
    status = int(exc.code)
    retryable = status in (408, 409, 425, 429, 500, 502, 503, 504)
    msg = "HTTP %s: %s" % (status, clip(message, 300))
    return BackendError(msg, status=status, retryable=retryable, provider=provider)


def http_request(method: str, url: str, headers: Optional[Dict[str, str]] = None,
                 body: Any = None, timeout: float = 120.0,
                 provider: str = "") -> HttpResult:
    """Обычный запрос. body может быть dict (JSON), str/bytes или None."""
    hdrs: Dict[str, str] = {"User-Agent": "MegaLlama/1.0"}
    if headers:
        hdrs.update(headers)
    data: Optional[bytes] = None
    if body is not None:
        if isinstance(body, (bytes, bytearray)):
            data = bytes(body)
        elif isinstance(body, str):
            data = body.encode("utf-8")
        else:
            data = json_dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return HttpResult(resp.status, resp.read(), resp.headers)
    except urllib.error.HTTPError as exc:
        raise _error_from_http(exc, provider)
    except urllib.error.URLError as exc:
        raise BackendError("сеть недоступна: %s" % getattr(exc, "reason", exc),
                           status=503, retryable=True, provider=provider)
    except TimeoutError:
        raise BackendError("таймаут %ss" % timeout, status=504, retryable=True, provider=provider)
    except OSError as exc:
        raise BackendError("ошибка сети: %s" % exc, status=503, retryable=True, provider=provider)


def http_json(method: str, url: str, headers: Optional[Dict[str, str]] = None,
              body: Any = None, timeout: float = 120.0,
              provider: str = "") -> Any:
    result = http_request(method, url, headers=headers, body=body, timeout=timeout,
                          provider=provider)
    return result.json()


class StreamResponse:
    """Потоковый ответ urllib: строки читаются лениво, ошибки -> BackendError."""

    def __init__(self, raw, provider: str = ""):
        self._raw = raw
        self.provider = provider

    def lines(self) -> Iterator[str]:
        try:
            for raw_line in self._raw:
                yield raw_line.decode("utf-8", "replace").rstrip("\r\n")
        except Exception as exc:  # noqa: BLE001
            raise BackendError("обрыв потока: %s" % exc, status=502, retryable=True,
                               provider=self.provider)

    def close(self) -> None:
        try:
            self._raw.close()
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self) -> "StreamResponse":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def http_stream(method: str, url: str, headers: Optional[Dict[str, str]] = None,
                body: Any = None, timeout: float = 600.0,
                provider: str = "") -> StreamResponse:
    """Открывает потоковое соединение и возвращает StreamResponse."""
    hdrs: Dict[str, str] = {"User-Agent": "MegaLlama/1.0", "Accept": "text/event-stream"}
    if headers:
        hdrs.update(headers)
    data: Optional[bytes] = None
    if body is not None:
        if isinstance(body, (bytes, bytearray)):
            data = bytes(body)
        elif isinstance(body, str):
            data = body.encode("utf-8")
        else:
            data = json_dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method.upper())
    try:
        raw = urllib.request.urlopen(req, timeout=timeout)
        return StreamResponse(raw, provider=provider)
    except urllib.error.HTTPError as exc:
        raise _error_from_http(exc, provider)
    except urllib.error.URLError as exc:
        raise BackendError("сеть недоступна: %s" % getattr(exc, "reason", exc),
                           status=503, retryable=True, provider=provider)
    except TimeoutError:
        raise BackendError("таймаут %ss" % timeout, status=504, retryable=True, provider=provider)
    except OSError as exc:
        raise BackendError("ошибка сети: %s" % exc, status=503, retryable=True, provider=provider)


def iter_sse_json(lines: Iterable[str]) -> Iterator[Dict[str, Any]]:
    """Разбирает SSE-поток (строки 'data: {...}') в словари. Служебные строки пропускает."""
    for line in lines:
        if not line:
            continue
        if line.startswith(":") or line.startswith("event:") or line.startswith("id:") \
                or line.startswith("retry:"):
            continue
        if line.startswith("data:"):
            payload = line[5:].strip()
        elif line.startswith("{"):
            # Некоторые серверы (Ollama /v1) пишут чистый JSONL
            payload = line.strip()
        else:
            continue
        if not payload or payload == "[DONE]":
            if payload == "[DONE]":
                return
            continue
        try:
            obj = json.loads(payload)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(obj, dict):
            yield obj


# --------------------------------------------------------------------------
# Цветной вывод для CLI
# --------------------------------------------------------------------------

_COLORS = {
    "reset": "\033[0m", "bold": "\033[1m", "dim": "\033[2m",
    "red": "\033[31m", "green": "\033[32m", "yellow": "\033[33m",
    "blue": "\033[34m", "magenta": "\033[35m", "cyan": "\033[36m",
    "gray": "\033[90m",
}

_COLOR_ENABLED = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def color(text: Any, name: str) -> str:
    if not _COLOR_ENABLED:
        return str(text)
    return "%s%s%s" % (_COLORS.get(name, ""), text, _COLORS["reset"])


def log(message: str, level: str = "info") -> None:
    """Компактный лог в stderr."""
    prefix = {
        "info": color("•", "cyan"),
        "ok": color("✓", "green"),
        "warn": color("!", "yellow"),
        "err": color("✗", "red"),
        "debug": color("·", "gray"),
    }.get(level, "•")
    stamp = time.strftime("%H:%M:%S")
    sys.stderr.write("%s %s %s\n" % (color(stamp, "gray"), prefix, message))
    sys.stderr.flush()


def human_size(num: float) -> str:
    for unit in ("Б", "КБ", "МБ", "ГБ", "ТБ"):
        if abs(num) < 1024.0 or unit == "ТБ":
            return ("%d %s" % (num, unit)) if unit == "Б" else ("%.1f %s" % (num, unit))
        num /= 1024.0
    return "%d Б" % num


def human_duration(seconds: float) -> str:
    seconds = float(seconds)
    if seconds < 1:
        return "%d мс" % int(seconds * 1000)
    if seconds < 60:
        return "%.1f с" % seconds
    minutes, sec = divmod(int(seconds), 60)
    if minutes < 60:
        return "%d мин %d с" % (minutes, sec)
    hours, minutes = divmod(minutes, 60)
    return "%d ч %d мин" % (hours, minutes)


def parse_spec(spec: str) -> Tuple[str, str]:
    """'provider:model' -> ('provider', 'model'). Без двоеточия -> ('', spec)."""
    if ":" in spec:
        provider, model = spec.split(":", 1)
        return provider.strip(), model.strip()
    return "", spec.strip()


def safe_int(value: Any, default: int, minimum: int = 0, maximum: int = 10 ** 9) -> int:
    try:
        result = int(value)
    except Exception:  # noqa: BLE001
        return default
    return max(minimum, min(maximum, result))


def safe_float(value: Any, default: float, minimum: float = 0.0,
               maximum: float = 2.0) -> float:
    try:
        result = float(value)
    except Exception:  # noqa: BLE001
        return default
    return max(minimum, min(maximum, result))
