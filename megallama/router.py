"""Роутер MegaLlama: выбор модели, алиасы, авто-подбор и фолбэк.

Сердце «сильнее Ollama»: один и тот же запрос с model="auto" попадает
в лучшую доступную модель — сначала локальные серверы, затем бесплатные
облачные, затем платные — а при сбое автоматически переключается дальше.
"""

from __future__ import annotations

import itertools
import re
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .catalog import (ALIASES, CLOUD_MODEL_INDEX, DEMO_MODEL_ID, LOCAL_PROVIDERS,
                      PROVIDERS)
from .util import (BackendError, messages_has_image, messages_text, parse_spec)


class Target:
    __slots__ = ("provider", "model", "backend")

    def __init__(self, provider: str, model: str, backend: Any):
        self.provider = provider
        self.model = model
        self.backend = backend

    @property
    def spec(self) -> str:
        return "%s:%s" % (self.provider, self.model)

    def as_dict(self) -> Dict[str, Any]:
        return {"provider": self.provider, "model": self.model, "spec": self.spec}

    def __repr__(self) -> str:
        return "Target(%s)" % self.spec


class ChatResult:
    def __init__(self, target: Target, response: Dict[str, Any],
                 fallback_errors: List[str]):
        self.target = target
        self.response = response
        self.fallback_errors = fallback_errors


class StreamResult:
    def __init__(self, target: Target, iterator: Iterator[Dict[str, Any]],
                 fallback_errors: List[str]):
        self.target = target
        self.iterator = iterator
        self.fallback_errors = fallback_errors


_CODE_RE = re.compile(
    r"```|\bdef \b|\bclass \b|\bfunction \b|\bimport \b|\bconst \b|\blet \b|"
    r"\bкод\b|\bcode\b|\bdebug\b|\bdebug\b|\bошибк|\berror\b|\btraceback\b|"
    r"\bбаг\b|\bbug\b|\bregex\b|\bsql\b|\bpython\b|\bjavascript\b|\btypescript\b|"
    r"\bjava\b|\bkotlin\b|\bhtml\b|\bcss\b|\bbash\b|\bgit\b|\bapi\b|\bфункци|"
    r"\bскрипт|\bscript\b|\bcompile\b|\bкомпил",
    re.IGNORECASE,
)
_REASON_RE = re.compile(
    r"\bдокажи|\bдоказать|\bреши задачу|\bматематик|\bуравнен|\bлогическ|"
    r"\bрассужд|\bпошагово|\bшаг за шагом|\bstep by step\b|\bprove\b|\bderive\b|"
    r"\bsolve\b|\bcalculate\b|\bвычисли\b|\bпочему\b|\bwhy\b|\bобъясни\b|\bexplain\b",
    re.IGNORECASE,
)


def detect_intent(req: Dict[str, Any]) -> str:
    """Определяет тип задачи по сообщениям: fast/code/reasoning/vision/long."""
    messages = req.get("messages") or []
    if messages_has_image(messages):
        return "vision"
    text = messages_text(messages)
    length = len(text)
    if length > 24000:
        return "long" if length > 120000 else ("code" if _CODE_RE.search(text) else "long")
    if _CODE_RE.search(text):
        return "code"
    if _REASON_RE.search(text):
        return "reasoning"
    if length > 6000:
        return "long"
    return "fast"


def _is_embedding_model(name: str) -> bool:
    low = name.lower()
    return any(token in low for token in ("embed", "bge-", "nomic", "e5-"))


class Router:
    def __init__(self, config: Dict[str, Any], backends: Dict[str, Any],
                 rag_store: Any = None):
        self.config = config
        self.backends = backends
        self.rag_store = rag_store

    # --- доступность ------------------------------------------------------

    def check(self, provider: str) -> Tuple[bool, str]:
        backend = self.backends.get(provider)
        if backend is None:
            return False, "неизвестный провайдер"
        try:
            return backend.available()
        except Exception as exc:  # noqa: BLE001
            return False, "ошибка проверки: %s" % exc

    def local_discovered(self) -> Dict[str, List[str]]:
        found: Dict[str, List[str]] = {}
        for provider in LOCAL_PROVIDERS:
            backend = self.backends.get(provider)
            if backend is None:
                continue
            ok, _ = self.check(provider)
            if not ok:
                continue
            try:
                models = backend.list_models()
            except Exception:  # noqa: BLE001
                models = []
            if models:
                found[provider] = models
        return found

    def provider_status(self) -> Dict[str, Dict[str, Any]]:
        status: Dict[str, Dict[str, Any]] = {}
        discovered = self.local_discovered() if self.config.get("router", {}).get(
            "discover_local", True) else {}
        for provider, meta in PROVIDERS.items():
            ok, reason = self.check(provider)
            entry: Dict[str, Any] = {
                "label": meta.get("label", provider),
                "kind": meta.get("kind", "openai"),
                "local": bool(meta.get("local")),
                "available": bool(ok),
                "reason": reason,
            }
            if provider in discovered:
                entry["models"] = discovered[provider][:50]
            status[provider] = entry
        return status

    def _local_specs(self) -> List[str]:
        specs: List[str] = []
        for provider in LOCAL_PROVIDERS:
            backend = self.backends.get(provider)
            if backend is None:
                continue
            ok, _ = self.check(provider)
            if not ok:
                continue
            try:
                models = backend.list_models()
            except Exception:  # noqa: BLE001
                models = []
            usable = [m for m in models if not _is_embedding_model(m)]
            if usable:
                specs.append("%s:%s" % (provider, usable[0]))
        return specs

    # --- выбор кандидатов -------------------------------------------------

    def _pick_model(self, provider: str, model: str) -> Optional[str]:
        backend = self.backends.get(provider)
        if backend is None:
            return None
        if model == "*":
            try:
                models = backend.list_models()
            except Exception:  # noqa: BLE001
                models = []
            usable = [m for m in models if not _is_embedding_model(m)]
            if not usable:
                return None
            # Предпочтение моделям, которые обычно сильнее/популярнее
            def rank(name: str) -> Tuple[int, int, str]:
                low = name.lower()
                size = 0
                match = re.search(r"(\d+(?:\.\d+)?)b", low)
                if match:
                    try:
                        size = int(float(match.group(1)) * 10)
                    except ValueError:
                        size = 0
                preferred = any(k in low for k in ("qwen", "llama", "mistral", "gemma",
                                                   "deepseek", "phi", "granite"))
                return (0 if preferred else 1, -size, name)

            return sorted(usable, key=rank)[0]
        return model

    def _expand(self, specs: List[str], strict: bool = True,
                include_local: Optional[List[str]] = None) -> List[Target]:
        targets: List[Target] = []
        seen = set()
        expanded_specs: List[str] = []
        local_first = bool(self.config.get("router", {}).get("local_first", True))
        if include_local is None:
            include_local = self._local_specs()
        if not local_first:
            local_set = set(include_local)
            expanded_specs = [s for s in specs if s not in local_set]
            expanded_specs += [s for s in specs if s in local_set]
        else:
            expanded_specs = list(specs)
        for spec in expanded_specs:
            provider, model = parse_spec(spec)
            backend = self.backends.get(provider)
            if backend is None:
                continue
            if strict:
                ok, _ = self.check(provider)
                if not ok:
                    continue
            resolved = self._pick_model(provider, model)
            if not resolved:
                continue
            key = (provider, resolved)
            if key in seen:
                continue
            seen.add(key)
            targets.append(Target(provider, resolved, backend))
        return targets

    def _demo_target(self) -> Optional[Target]:
        backend = self.backends.get("demo")
        if backend is None:
            return None
        return Target("demo", DEMO_MODEL_ID, backend)

    def resolve(self, req: Dict[str, Any]) -> List[Target]:
        """Возвращает список кандидатов в порядке приоритета."""
        model = str(req.get("model") or "auto").strip()
        lower = model.lower()

        # Виртуальные модели
        if lower in ("demo", DEMO_MODEL_ID):
            demo = self._demo_target()
            return [demo] if demo else []
        if lower == "megallama-embed":
            raise BackendError(
                "megallama-embed — модель эмбеддингов, используйте /v1/embeddings",
                status=400, retryable=False)

        # Алиасы
        alias = lower if lower in ALIASES else ("auto" if lower in ("", "default") else None)
        if alias == "auto":
            intent = detect_intent(req)
            alias = intent if intent in ALIASES else "fast"
        if alias == "rag":
            alias = detect_intent(req)
            if alias not in ALIASES:
                alias = "fast"
        if alias is not None and alias in ALIASES:
            candidates = ALIASES[alias]["candidates"]
            targets = self._expand(candidates, strict=True)
            # Для vision нужны модели с поддержкой картинок: облачные кандидаты
            # алиаса уже подобраны, локальные пробуем первыми (llama.cpp может
            # обслуживать vision-модель, например LLaVA/Qwen-VL).
            if not targets and alias == "auto":
                targets = self._expand(ALIASES["fast"]["candidates"], strict=True)
            if not targets and self.config.get("router", {}).get("allow_demo_fallback", True):
                demo = self._demo_target()
                if demo:
                    targets = [demo]
            return targets

        # Точный ID из облачного каталога
        if model in CLOUD_MODEL_INDEX:
            entry = CLOUD_MODEL_INDEX[model]
            backend = self.backends.get(entry["provider"])
            if backend:
                return [Target(entry["provider"], model, backend)]

        # Явный вид provider:model
        if ":" in model:
            provider, explicit_model = parse_spec(model)
            backend = self.backends.get(provider)
            if backend and explicit_model:
                if provider == "demo":
                    return [Target("demo", DEMO_MODEL_ID, backend)]
                return [Target(provider, explicit_model, backend)]
            # Иначе это может быть имя локальной модели с тегом (llama3.2:latest)

        # Неизвестное имя: ищем среди локальных серверов (Ollama-стиль имён)
        targets: List[Target] = []
        for provider in LOCAL_PROVIDERS:
            backend = self.backends.get(provider)
            if backend is None:
                continue
            ok, _ = self.check(provider)
            if not ok:
                continue
            targets.append(Target(provider, model, backend))
        if targets:
            return targets

        # Cloud-провайдеры без известного каталога: пробуем как есть?
        # Нет — лучше явная ошибка, чтобы не слать запросы наугад.
        raise BackendError(
            "модель «%s» не найдена. Доступны алиасы: %s; точные модели: `megallama models`. "
            "Для произвольной модели укажите провайдера: provider:model (например, "
            "openrouter:meta-llama/llama-3.3-70b-instruct:free)." % (
                model, ", ".join(sorted(ALIASES))),
            status=404, retryable=False)

    # --- подготовка запроса -----------------------------------------------

    def prepare(self, req: Dict[str, Any], target: Target) -> Dict[str, Any]:
        payload = {k: v for k, v in req.items() if k not in (
            "rag", "x_megallama", "megallama", "stream_options")}
        payload["model"] = target.model
        return payload

    # --- генерация --------------------------------------------------------

    def chat(self, req: Dict[str, Any]) -> ChatResult:
        targets = self.resolve(req)
        if not targets:
            raise BackendError(
                "нет доступных моделей: добавьте API-ключ (`megallama key set <провайдер> <ключ>`) "
                "или запустите локальный сервер (Ollama, llama.cpp, LM Studio)",
                status=503, retryable=False)
        errors: List[str] = []
        for target in targets:
            payload = self.prepare(req, target)  # noqa: F841 (используется ниже)
            try:
                response = target.backend.chat(payload)
                return ChatResult(target, response, errors)
            except BackendError as exc:
                errors.append("%s: %s" % (target.spec, exc))
                if len(targets) == 1:
                    raise
                continue
            except Exception as exc:  # noqa: BLE001
                errors.append("%s: внутренняя ошибка: %s" % (target.spec, exc))
                if len(targets) == 1:
                    raise BackendError("внутренняя ошибка бэкенда: %s" % exc, 502)
                continue
        raise BackendError("все бэкенды недоступны: " + " | ".join(errors), status=502)

    def stream_chat(self, req: Dict[str, Any]) -> StreamResult:
        targets = self.resolve(req)
        if not targets:
            raise BackendError(
                "нет доступных моделей: добавьте API-ключ или запустите локальный сервер",
                status=503, retryable=False)
        errors: List[str] = []
        for target in targets:
            payload = self.prepare(req, target)
            try:
                generator = target.backend.stream_chat(payload)
                first = next(generator)
                iterator = itertools.chain([first], generator)
                return StreamResult(target, iterator, errors)
            except StopIteration:
                # пустой поток — пробуем следующего
                errors.append("%s: пустой ответ" % target.spec)
                if len(targets) == 1:
                    raise BackendError("бэкенд вернул пустой ответ", 502)
                continue
            except BackendError as exc:
                errors.append("%s: %s" % (target.spec, exc))
                if len(targets) == 1:
                    raise
                continue
            except Exception as exc:  # noqa: BLE001
                errors.append("%s: внутренняя ошибка: %s" % (target.spec, exc))
                if len(targets) == 1:
                    raise BackendError("внутренняя ошибка бэкенда: %s" % exc, 502)
                continue
        raise BackendError("все бэкенды недоступны: " + " | ".join(errors), status=502)
