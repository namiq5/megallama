"""Встроенный офлайн-движок MegaLlama Demo.

ВНИМАНИЕ: это НЕ языковая модель. Это маленький детерминированный генератор,
который нужен, чтобы сервер, веб-интерфейс и тесты работали сразу после
установки — без интернета, ключей и скачивания моделей. Он умеет здороваться,
считать простую арифметику, подсказывать время и объяснять, как подключить
настоящие модели.
"""

from __future__ import annotations

import ast
import operator
import re
import time
import uuid
from typing import Any, Dict, Iterator, List, Tuple

from .base import _chunk, chat_response

MODEL_ID = "megallama-tiny"

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def detect_lang(text: str) -> str:
    return "ru" if re.search(r"[А-Яа-яЁё]", text or "") else "en"


def safe_calc(expr: str) -> Any:
    """Безопасно вычисляет арифметическое выражение (без eval)."""
    expr = expr.replace(",", ".").replace("^", "**").replace("×", "*").replace("÷", "/")
    expr = expr.replace("х", "*").replace("x", "*") if "*" not in expr else expr
    node = ast.parse(expr, mode="eval")

    def walk(n: ast.AST) -> Any:
        if isinstance(n, ast.Expression):
            return walk(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_OPS:
            return _SAFE_OPS[type(n.op)](walk(n.operand))
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_OPS:
            left, right = walk(n.left), walk(n.right)
            if isinstance(n.op, ast.Pow) and (abs(right) > 1000 or abs(left) > 1e12):
                raise ValueError("слишком большое число")
            return _SAFE_OPS[type(n.op)](left, right)
        raise ValueError("выражение не поддерживается")

    result = walk(node)
    if isinstance(result, float):
        if result.is_integer():
            return int(result)
        return round(result, 6)
    return result


def extract_expression(text: str) -> str:
    pattern = r"\d[\d\s.,]*?(?:[-+*/^%×÷хxX*]\s*\(?\s*\d[\d\s.,()]*)+\)?"
    for match in re.finditer(pattern, text):
        candidate = match.group(0).strip()
        candidate = re.sub(r"[.,]+$", "", candidate)
        if not re.search(r"[-+*/^%×÷хxX*]", candidate):
            continue
        # Не считаем даты и диапазоны без пробелов вокруг дефиса (2024-05-01)
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", candidate):
            continue
        return candidate
    return ""


def _last_user_text(messages: List[Dict[str, Any]]) -> str:
    from ..util import content_to_text
    for msg in reversed(messages or []):
        if isinstance(msg, dict) and msg.get("role") == "user":
            return content_to_text(msg.get("content")).strip()
    return ""


def _has_image(messages: List[Dict[str, Any]]) -> bool:
    from ..util import messages_has_image
    return messages_has_image(messages)


def generate_reply(messages: List[Dict[str, Any]]) -> str:
    text = _last_user_text(messages)
    lang = detect_lang(text)
    low = text.lower().strip()

    if _has_image(messages):
        if lang == "ru":
            return (
                "Я — встроенный демо-движок MegaLlama и не умею смотреть картинки. "
                "Изображения понимают модели с тегом vision: например, подключите ключ Gemini "
                "(`megallama key set gemini <ключ>`) или выберите модель vision в веб-интерфейсе. "
                "Запрос последует в `auto`, и MegaLlama сам найдёт подходящую модель."
            )
        return (
            "I am MegaLlama's built-in demo engine and I cannot look at images. "
            "Vision models handle them: add a Gemini key (`megallama key set gemini <key>`) "
            "or pick the vision alias. MegaLlama will route it automatically."
        )

    # Арифметика
    expr = extract_expression(text)
    if expr:
        try:
            value = safe_calc(expr)
            if lang == "ru":
                return "%s = %s\n\n(Посчитано встроенным демо-движком MegaLlama; для настоящих ответов подключите модель — `megallama models` подскажет доступные.)" % (
                    expr.strip(), value)
            return "%s = %s\n\n(Computed by MegaLlama's built-in demo engine; connect a real model with `megallama models`.)" % (
                expr.strip(), value)
        except Exception:  # noqa: BLE001
            pass

    # Время / дата
    if re.search(r"врем[яю]|час[аов]?\b|который час|date|time|сегодня|today", low):
        now = time.localtime()
        utc = time.gmtime()
        local_str = time.strftime("%d.%m.%Y %H:%M:%S", now)
        utc_str = time.strftime("%H:%M UTC", utc)
        if lang == "ru":
            return "Сейчас на этом устройстве: **%s** (%s).\n\nЭто офлайн-демо-движок MegaLlama." % (
                local_str, utc_str)
        return "Device local time: **%s** (%s).\n\nThis is MegaLlama's offline demo engine." % (
            local_str, utc_str)

    # Приветствие
    if re.search(r"^(привет|здравствуй|здарова|салам|hello|hi|hey|прив|ку)\b", low):
        if lang == "ru":
            return (
                "Привет! 👋 Я встроенный демо-движок **MegaLlama** (megallama-tiny). "
                "Я работаю без интернета, чтобы вы могли проверить сервер и веб-интерфейс.\n\n"
                "Чтобы получить настоящие ответы LLM, подключите любую модель:\n"
                "• локально — Ollama, llama.cpp, LM Studio;\n"
                "• облако — `megallama key set openrouter <ключ>` (есть бесплатные модели :free) или другой провайдер;\n"
                "• затем выберите в списке `auto`, `fast`, `smart`, `code`…\n\n"
                "Спросите меня «сколько будет 2+2» или «который час» — я и это умею."
            )
        return (
            "Hi! 👋 I'm **MegaLlama**'s built-in demo engine (megallama-tiny), running fully offline "
            "so the server and web UI work right after install.\n\n"
            "For real LLM answers connect a model:\n"
            "• locally — Ollama, llama.cpp, LM Studio;\n"
            "• cloud — `megallama key set openrouter <key>` (free `:free` models available);\n"
            "• then pick `auto`, `fast`, `smart`, `code`…\n\n"
            "Try asking me '2+2' or 'what time is it'."
        )

    # Кто ты / возможности
    if re.search(r"кто ты|что ты умеешь|who are you|what can you do|какая ты модель|what model", low):
        if lang == "ru":
            return (
                "**MegaLlama** — мультимодельный AI-сервер: как Ollama, но сильнее.\n"
                "Сейчас отвечает встроенный офлайн-движок `megallama-tiny` — это не настоящая LLM, "
                "а заглушка для тестов.\n\n"
                "Возможности сервера:\n"
                "• OpenAI-совместимый API (`/v1/chat/completions`, `/v1/models`, `/v1/embeddings`);\n"
                "• Ollama-совместимый API (`/api/chat`, `/api/generate`, `/api/tags`);\n"
                "• алиасы `auto`, `fast`, `smart`, `code`, `reasoning`, `vision`, `long`, `free`, `local`, `rag`;\n"
                "• автоматический фолбэк между провайдерами, кэш ответов, RAG по вашим документам;\n"
                "• работает на Android (Termux), Linux, macOS и Windows.\n\n"
                "Подключите ключ или локальный сервер — и `auto` начнёт отвечать по-настоящему."
            )
        return (
            "**MegaLlama** is a multi-model AI server: like Ollama, but stronger.\n"
            "Right now the built-in offline demo engine `megallama-tiny` is answering — it is not "
            "a real LLM, just a placeholder so everything works out of the box.\n\n"
            "Server features:\n"
            "• OpenAI-compatible API (`/v1/chat/completions`, `/v1/models`, `/v1/embeddings`);\n"
            "• Ollama-compatible API (`/api/chat`, `/api/generate`, `/api/tags`);\n"
            "• aliases `auto`, `fast`, `smart`, `code`, `reasoning`, `vision`, `long`, `free`, `local`, `rag`;\n"
            "• automatic fallback between providers, response cache, RAG over your documents;\n"
            "• runs on Android (Termux), Linux, macOS and Windows.\n\n"
            "Add an API key or a local server and `auto` will start answering for real."
        )

    # Просьба написать код
    if re.search(r"\b(код|code|python|javascript|function|функци|программ|скрипт|script)\b", low):
        if lang == "ru":
            return (
                "Демо-движок не умеет писать настоящий код, но вот как подключить модель для кода:\n\n"
                "1. Бесплатно: `megallama key set openrouter <ключ>` — затем модель `code` "
                "(среди кандидатов есть :free).\n"
                "2. Локально: `ollama pull qwen2.5-coder` и `megallama serve` — MegaLlama сам найдёт Ollama.\n"
                "3. Или `megallama key set deepseek <ключ>` — модель `code` возьмёт deepseek-chat.\n\n"
                "После этого просто повторите запрос — ответ придёт от настоящей модели."
            )
        return (
            "The demo engine cannot write real code, but here is how to get a coding model:\n\n"
            "1. Free: `megallama key set openrouter <key>` — the `code` alias includes free models.\n"
            "2. Local: `ollama pull qwen2.5-coder` then `megallama serve` — Ollama is auto-detected.\n"
            "3. Or `megallama key set deepseek <key>` — the `code` alias will use deepseek-chat.\n\n"
            "Then send the request again — a real model will answer."
        )

    # Общий ответ
    snippet = " ".join(text.split())
    if len(snippet) > 160:
        snippet = snippet[:158] + "…"
    if lang == "ru":
        return (
            "MegaLlama Demo принял запрос: «%s»\n\n"
            "Сейчас отвечает встроенный офлайн-движок **megallama-tiny** — он не является настоящей "
            "языковой моделью и не может содержательно ответить на произвольный вопрос. Он нужен, "
            "чтобы проверить API и интерфейс до подключения моделей.\n\n"
            "Как получить настоящий ответ:\n"
            "• `megallama key set openrouter <ключ>` — есть бесплатные модели;\n"
            "• `megallama key set gemini <ключ>` / `openai` / `anthropic` / `deepseek` / `groq` / `mistral`;\n"
            "• локально: запустите Ollama, llama.cpp или LM Studio — MegaLlama найдёт их сам;\n"
            "• затем используйте модель `auto`."
        ) % snippet
    return (
        "MegaLlama Demo received: \"%s\"\n\n"
        "The built-in offline engine **megallama-tiny** is answering right now — it is not a real "
        "language model and cannot answer arbitrary questions. It exists so the API and UI work "
        "before any model is connected.\n\n"
        "To get real answers:\n"
        "• `megallama key set openrouter <key>` — free models available;\n"
        "• `megallama key set gemini <key>` / `openai` / `anthropic` / `deepseek` / `groq` / `mistral`;\n"
        "• locally: run Ollama, llama.cpp or LM Studio — MegaLlama finds them automatically;\n"
        "• then use the `auto` model."
    ) % snippet


class DemoBackend:
    kind = "demo"
    local = True
    label = "MegaLlama Demo (офлайн, встроенный)"
    id = "demo"

    def __init__(self, provider_id: str = "demo", config: Dict[str, Any] = None):
        self.id = provider_id
        self.config = config or {}

    def available(self) -> Tuple[bool, str]:
        return True, "встроенный офлайн-движок"

    def list_models(self) -> List[str]:
        return [MODEL_ID]

    def chat(self, req: Dict[str, Any]) -> Dict[str, Any]:
        messages = req.get("messages") or []
        reply = generate_reply(messages)
        prompt_tokens = sum(len(str(m.get("content", ""))) for m in messages) // 4 + 1
        completion_tokens = max(1, len(reply) // 4)
        return chat_response(
            req.get("model") or MODEL_ID,
            reply,
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            response_id="chatcmpl-demo-" + uuid.uuid4().hex[:12],
        )

    def stream_chat(self, req: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        messages = req.get("messages") or []
        reply = generate_reply(messages)
        model = req.get("model") or MODEL_ID
        chunk_id = "chatcmpl-demo-" + uuid.uuid4().hex[:12]
        created = int(time.time())
        words = reply.split(" ")
        buf: List[str] = []
        for index, word in enumerate(words):
            buf.append(word)
            if len(" ".join(buf)) >= 18 or index == len(words) - 1:
                piece = " ".join(buf) + (" " if index != len(words) - 1 else "")
                yield _chunk(chunk_id, created, model, {"role": "assistant", "content": piece})
                buf = []
                time.sleep(0.006)
        completion_tokens = max(1, len(reply) // 4)
        prompt_tokens = sum(len(str(m.get("content", ""))) for m in messages) // 4 + 1
        yield _chunk(chunk_id, created, model, {}, "stop", usage={
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        })
