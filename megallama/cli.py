"""Командная строка MegaLlama: serve, run, models, pull, docs, key, doctor, bench."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import __app_name__, __version__
from .backends import build_backends
from .catalog import (ALIASES, CLOUD_MODELS, DEMO_MODEL_ID, LOCAL_PROVIDERS,
                      PROVIDERS, all_models_for_listing)
from .config import (config_path, get_key, home_dir, load_config, models_dir,
                     rag_db_path, save_config, set_key)
from .rag import RagStore
from .router import Router
from .server import create_server, server_addresses
from .util import (BackendError, color, content_to_text, human_duration,
                   human_size, http_json, json_pretty, log, messages_text,
                   estimate_tokens)


# --------------------------------------------------------------------------
# Вспомогательные
# --------------------------------------------------------------------------

def _mask(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 8:
        return "•" * len(key)
    return key[:4] + "…" + key[-4:]


def _build_router(cfg: Dict[str, Any]) -> Router:
    backends = build_backends(cfg)
    return Router(cfg, backends, RagStore(rag_db_path()))


def _print_provider_table(router: Router) -> None:
    status = router.provider_status()
    print(color("Провайдеры:", "bold"))
    for provider in PROVIDERS:
        info = status.get(provider) or {}
        mark = color("●", "green") if info.get("available") else color("○", "gray")
        kind = "локальный" if info.get("local") else "облако"
        models = info.get("models") or []
        extra = ""
        if models:
            extra = " · модели: " + ", ".join(models[:4]) + ("…" if len(models) > 4 else "")
        reason = "" if info.get("available") else " — " + str(info.get("reason", ""))
        print("  %s %-11s %-9s %s%s%s" % (
            mark, provider, kind, info.get("label", ""), color(reason, "gray"),
            color(extra, "cyan")))
        if not info.get("available") and provider in PROVIDERS:
            hint = PROVIDERS[provider].get("hint")
            if hint:
                print("      " + color("↳ " + hint, "gray"))


def _state_of_alias(router: Router, alias: str) -> List[str]:
    req = {"model": alias, "messages": [{"role": "user", "content": "hi"}]}
    try:
        targets = router.resolve(req)
    except BackendError:
        return []
    return [t.spec for t in targets]


# --------------------------------------------------------------------------
# serve
# --------------------------------------------------------------------------

def _start_llama_server(cfg: Dict[str, Any]) -> Optional[subprocess.Popen]:
    ll = cfg.get("local_llama") or {}
    binary = shutil.which(str(ll.get("binary") or "llama-server")) or \
        shutil.which(str(ll.get("binary") or "llama-server") + ".exe")
    model = os.path.expanduser(str(ll.get("model") or ""))
    if not binary:
        log("llama-server не найден в PATH — пропускаю автозапуск локальной модели", "warn")
        return None
    if not model or not os.path.exists(model):
        log("local_llama.model не задан или файл не найден — пропускаю автозапуск", "warn")
        return None
    port = int(ll.get("port") or 8080)
    cmd = [binary, "-m", model, "--host", "127.0.0.1", "--port", str(port),
           "-c", str(int(ll.get("ctx") or 4096)),
           "-ngl", str(int(ll.get("gpu_layers") or 0))]
    if int(ll.get("threads") or 0) > 0:
        cmd += ["-t", str(int(ll["threads"]))]
    log("запускаю llama-server: %s" % " ".join(cmd), "info")
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as exc:
        log("не удалось запустить llama-server: %s" % exc, "warn")
        return None
    deadline = time.time() + 90
    url = "http://127.0.0.1:%d/v1/models" % port
    while time.time() < deadline:
        if proc.poll() is not None:
            log("llama-server завершился с кодом %s" % proc.returncode, "warn")
            return None
        try:
            http_json("GET", url, timeout=0.6)
            log("llama-server готов на порту %d" % port, "ok")
            return proc
        except BackendError:
            time.sleep(0.7)
    log("llama-server не ответил за 90 с", "warn")
    return proc


def cmd_serve(args: argparse.Namespace) -> int:
    cfg = load_config()
    if args.host:
        cfg["host"] = args.host
    if args.port:
        cfg["port"] = int(args.port)
    if args.api_key is not None:
        cfg["server"]["api_key"] = args.api_key
    if args.no_cache:
        cfg["cache"]["enabled"] = False

    proc = None
    if args.with_llama:
        proc = _start_llama_server(cfg)

    try:
        httpd = create_server(cfg)
    except OSError as exc:
        log("не удалось занять порт %s: %s" % (cfg.get("port"), exc), "err")
        if proc:
            proc.terminate()
        print("Подсказка: другой порт — `megallama serve --port 11436`")
        return 1

    host, port = httpd.server_address[0], httpd.server_address[1]
    state = httpd.state
    urls = server_addresses(cfg["host"], port)
    status = state.router.provider_status()
    ready = [p for p, i in status.items() if i.get("available") and p != "demo"]

    print()
    print(color("  MegaLlama ", "bold") + color("v" + __version__, "gray") +
          color(" — как Ollama, но сильнее", "cyan"))
    print(color("  ─────────────────────────────────────────────", "gray"))
    print("  Веб-интерфейс:  " + color(urls[0] + "/", "cyan"))
    for url in urls[1:]:
        print("                  " + color(url + "/", "cyan"))
    print("  OpenAI API:     %s/v1  (base_url)" % urls[0])
    print("  Ollama API:     %s/api" % urls[0])
    print("  Health:         %s/health" % urls[0])
    if (cfg.get("server") or {}).get("api_key"):
        print("  Авторизация:    " + color("включена (Bearer-ключ)", "yellow"))
    else:
        print("  Авторизация:    выключена (только локально; для LAN добавьте --api-key)")
    print()
    if ready:
        print("  Готовые бэкенды: " + color(", ".join(ready), "green"))
    else:
        print("  " + color("Готовых облачных/локальных бэкендов нет — отвечает встроенный demo-движок.", "yellow"))
        print("  " + color("Подключите модель:", "gray"))
        print("    • " + color("megallama key set openrouter <ключ>", "cyan") + "  — бесплатные модели :free")
        print("    • " + color("megallama key set gemini <ключ>", "cyan") + "     — быстрый и щедрый free tier")
        print("    • " + color("ollama serve", "cyan") + "                          — локальные модели")
        print("    • " + color("megallama pull hf.co/bartowski/Qwen2.5-Coder-7B-Instruct-GGUF", "cyan"))
    print("  Демо-модель:    %s (встроенный офлайн-движок)" % DEMO_MODEL_ID)
    print()
    print(color("  Ctrl+C — остановить сервер", "gray"))
    print(flush=True)

    def _stop(signum, frame):  # noqa: ANN001
        raise KeyboardInterrupt

    try:
        signal.signal(signal.SIGTERM, _stop)
    except Exception:  # noqa: BLE001
        pass
    try:
        httpd.serve_forever(poll_interval=0.3)
    except KeyboardInterrupt:
        print("\n  Остановка…")
    finally:
        try:
            httpd.shutdown()
            httpd.server_close()
        except Exception:  # noqa: BLE001
            pass
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                pass
    return 0


# --------------------------------------------------------------------------
# run (REPL / один запрос)
# --------------------------------------------------------------------------

def _stream_reply(router: Router, cfg: Dict[str, Any], model: str,
                  history: List[Dict[str, Any]], stream: bool = True) -> str:
    req = {"model": model, "messages": history, "stream": stream}
    if stream:
        result = router.stream_chat(req)
        print(color("[%s]" % result.target.spec, "gray"))
        parts: List[str] = []
        for chunk in result.iterator:
            choices = chunk.get("choices") or []
            if not choices:
                continue
            piece = (choices[0].get("delta") or {}).get("content") or ""
            if piece:
                parts.append(piece)
                sys.stdout.write(piece)
                sys.stdout.flush()
        print()
        return "".join(parts)
    result = router.chat(req)
    content = result.response["choices"][0]["message"].get("content") or ""
    print(color("[%s]" % result.target.spec, "gray"))
    print(content)
    return content


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config()
    router = _build_router(cfg)
    model = args.model or "auto"
    prompt = " ".join(args.prompt).strip() if args.prompt else ""
    system = args.system or ""

    if prompt:
        messages: List[Dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        try:
            _stream_reply(router, cfg, model, messages, stream=not args.no_stream)
        except BackendError as exc:
            print(color("Ошибка: " + exc.message, "red"), file=sys.stderr)
            return 1
        return 0

    # Интерактивный режим
    history: List[Dict[str, Any]] = []
    if system:
        history.append({"role": "system", "content": system})
    print(color("MegaLlama REPL", "bold") + "  модель: " + color(model, "cyan"))
    print(color("Команды: /model <имя>, /clear, /help, /exit", "gray"))
    while True:
        try:
            line = input(color("вы › ", "green"))
        except (EOFError, KeyboardInterrupt):
            print()
            break
        line = line.strip()
        if not line:
            continue
        if line in ("/exit", "/quit", "exit", "quit"):
            break
        if line in ("/help", "?"):
            print("  /model <имя> — сменить модель (auto, fast, smart, code, reasoning, vision, long, free, local, rag, demo)")
            print("  /clear       — очистить историю")
            print("  /exit        — выйти")
            continue
        if line == "/clear":
            history = [m for m in history if m.get("role") == "system"]
            print(color("История очищена", "gray"))
            continue
        if line.startswith("/model"):
            new_model = line[6:].strip() or "auto"
            model = new_model
            print(color("Модель: " + model, "cyan"))
            continue
        history.append({"role": "user", "content": line})
        try:
            reply = _stream_reply(router, cfg, model, history, stream=not args.no_stream)
        except BackendError as exc:
            print(color("Ошибка: " + exc.message, "red"), file=sys.stderr)
            history.pop()
            continue
        history.append({"role": "assistant", "content": reply})
    return 0


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------

def cmd_models(args: argparse.Namespace) -> int:
    cfg = load_config()
    router = _build_router(cfg)
    status = router.provider_status()

    if args.json:
        payload = {
            "aliases": ALIASES,
            "virtual": [m for m in all_models_for_listing() if m.get("type") == "virtual"],
            "cloud": CLOUD_MODELS,
            "providers": status,
            "local_discovered": router.local_discovered(),
        }
        print(json_pretty(payload))
        return 0

    query = (args.search or "").lower().strip()

    def match(text: str) -> bool:
        return not query or query in text.lower()

    if not query or any(match(a) for a in ALIASES):
        print(color("Алиасы MegaLlama (умный выбор и фолбэк):", "bold"))
        for alias, meta in ALIASES.items():
            if not match(alias) and not match(meta["description"]):
                continue
            available = _state_of_alias(router, alias)
            state = color("→ " + ", ".join(available[:3]) + ("…" if len(available) > 3 else ""),
                          "green") if available else color("нет доступных моделей", "gray")
            print("  %-10s %s" % (color(alias, "cyan"), meta["description"]))
            print("             %s" % state)
        print()

    discovered = router.local_discovered()
    if discovered:
        print(color("Локально обнаруженные модели:", "bold"))
        for provider, models in discovered.items():
            for name in models:
                if match(provider) or match(name):
                    print("  %s:%s" % (color(provider, "cyan"), name))
        print()

    if not query or query == "cloud" or len(query) >= 2:
        rows = []
        for entry in CLOUD_MODELS:
            text = entry["id"] + " " + " ".join(entry.get("tags", [])) + " " + entry["provider"]
            if match(text):
                rows.append(entry)
        if rows:
            print(color("Облачные модели (нужен ключ провайдера):", "bold"))
            for entry in rows:
                provider = entry["provider"]
                ok = status.get(provider, {}).get("available")
                mark = color("●", "green") if ok else color("○", "gray")
                tags = ",".join(entry.get("tags", []))
                free = color(" FREE", "yellow") if entry.get("free") else ""
                ctx = entry.get("context", 0)
                ctx_text = ("%dk" % (ctx // 1000)) if ctx else ""
                print("  %s %-52s %-11s %-10s %s%s%s" % (
                    mark, entry["id"], provider, ctx_text, color(tags, "gray"), free,
                    "" if ok else color("  (нет ключа)", "gray")))
            print()
        elif query:
            print("Ничего не найдено по запросу «%s»." % query)

    print()
    _print_provider_table(router)
    print()
    print(color("Подсказка: ", "gray") + "megallama key set <провайдер> <ключ> · "
          "megallama run auto \"привет\" · megallama serve")
    return 0


# --------------------------------------------------------------------------
# pull
# --------------------------------------------------------------------------

def _repo_and_quant(source: str) -> tuple:
    quant = ""
    source = source.strip()
    if source.startswith("hf.co/"):
        source = source[len("hf.co/"):]
    if source.startswith("https://huggingface.co/"):
        source = source[len("https://huggingface.co/"):]
        if "/resolve/" in source or source.endswith(".gguf"):
            return source, ""
    source = source.split("?", 1)[0].strip("/")
    parts = source.split(":")
    if len(parts) >= 2:
        source, quant = parts[0], parts[1]
    return source, quant


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "MegaLlama/1.0"})
    log("скачиваю %s" % url, "info")
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        last_report = 0.0
        while True:
            buf = resp.read(256 * 1024)
            if not buf:
                break
            out.write(buf)
            done += len(buf)
            if time.time() - last_report > 0.4:
                last_report = time.time()
                if total:
                    percent = done * 100.0 / total
                    sys.stdout.write("\r  %5.1f%%  %s / %s" % (
                        percent, human_size(done), human_size(total)))
                else:
                    sys.stdout.write("\r  %s" % human_size(done))
                sys.stdout.flush()
    sys.stdout.write("\n")
    os.replace(tmp, dest)


def cmd_pull(args: argparse.Namespace) -> int:
    source = args.source
    dest_dir = models_dir()
    if source.startswith("http://") or source.startswith("https://"):
        repo, quant = _repo_and_quant(source)
        if not repo.endswith(".gguf"):
            return _pull_repo(repo, quant, dest_dir, args.name)
        filename = args.name or urllib.parse.urlparse(source).path.rsplit("/", 1)[-1]
        dest = dest_dir / filename
        try:
            _download_file(source, dest)
        except Exception as exc:  # noqa: BLE001
            log("ошибка скачивания: %s" % exc, "err")
            return 1
        _print_after_pull(dest)
        return 0

    repo, quant = _repo_and_quant(source)
    if "/" not in repo:
        log("укажите репозиторий Hugging Face вида owner/repo[:КВАНТ], "
            "например hf.co/bartowski/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M", "err")
        return 1
    return _pull_repo(repo, quant, dest_dir, args.name)


def _pull_repo(repo: str, quant: str, dest_dir: Path, name: str = "") -> int:
    repo = repo.strip("/")
    api_url = "https://huggingface.co/api/models/%s?blobs=true" % urllib.parse.quote(repo, safe="/")
    try:
        data = http_json("GET", api_url, timeout=30)
    except BackendError as exc:
        log("не удалось получить список файлов %s: %s" % (repo, exc.message), "err")
        print("Подсказка: проверьте имя репозитория. Пример: "
              "hf.co/bartowski/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M")
        return 1
    siblings = data.get("siblings") if isinstance(data, dict) else None
    files = [s for s in (siblings or []) if isinstance(s, dict)
             and str(s.get("rfilename", "")).lower().endswith(".gguf")]
    if not files:
        log("в репозитории %s нет .gguf файлов" % repo, "err")
        return 1
    if quant:
        candidates = [f for f in files
                      if quant.lower() in str(f.get("rfilename", "")).lower()]
    else:
        candidates = files
    if not candidates:
        available = sorted({str(f.get("rfilename", "")).split("/")[-1]
                            for f in files})
        log("квант «%s» не найден. Доступно: %s" % (quant, ", ".join(available[:25])), "err")
        return 1
    # Предпочитаем одиночный файл и квант побольше размером (обычно качественнее)
    candidates.sort(key=lambda f: (
        "-" in str(f.get("rfilename", "")).rsplit("/", 1)[-1].replace("-00001", ""),
        -int(f.get("size") or 0),
    ))
    chosen = candidates[0]
    filename = str(chosen.get("rfilename", ""))
    url = "https://huggingface.co/%s/resolve/main/%s" % (repo, urllib.parse.quote(filename))
    dest = dest_dir / (name or filename.split("/")[-1])
    print("Файл: %s (%s)" % (filename, human_size(chosen.get("size") or 0)))
    if dest.exists() or dest.with_suffix(dest.suffix + ".part").exists():
        print("Файл уже существует: %s" % dest)
        if not sys.stdin.isatty() or not _confirm("Перезаписать?"):
            _print_after_pull(dest)
            return 0
    try:
        _download_file(url, dest)
    except Exception as exc:  # noqa: BLE001
        log("ошибка скачивания: %s" % exc, "err")
        return 1
    _print_after_pull(dest)
    return 0


def _confirm(question: str) -> bool:
    try:
        answer = input(question + " [y/N] ").strip().lower()
    except EOFError:
        return False
    return answer in ("y", "yes", "д", "да")


def _print_after_pull(path: Path) -> None:
    print(color("Готово: %s" % path, "green"))
    print("Размер: %s" % human_size(path.stat().st_size if path.exists() else 0))
    print()
    print("Как запустить локальную модель:")
    print("  1. Установите llama.cpp (на Termux: `pkg install llama.cpp`, на ПК: "
          "https://github.com/ggml-org/llama.cpp/releases)")
    print("  2. Пропишите в ~/.megallama/config.json:")
    print(json_pretty({"local_llama": {"model": str(path)}}))
    print("  3. Запустите: " + color("megallama serve --with-llama", "cyan"))
    print("     — MegaLlama сам поднимет llama-server и модель появится как llamacpp:*")


# --------------------------------------------------------------------------
# docs (RAG)
# --------------------------------------------------------------------------

def cmd_docs(args: argparse.Namespace) -> int:
    store = RagStore(rag_db_path())
    action = args.docs_action
    if action == "add":
        path = Path(args.file)
        if not path.exists():
            log("файл не найден: %s" % path, "err")
            return 1
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            log("ошибка чтения: %s" % exc, "err")
            return 1
        cfg = load_config().get("rag") or {}
        try:
            result = store.add_document(
                args.name or path.name, text,
                int(cfg.get("chunk_chars", 1200)), int(cfg.get("overlap_chars", 150)))
        except ValueError as exc:
            log(str(exc), "err")
            return 1
        print(color("Добавлен документ:", "green"), result["name"],
              "(%d фрагментов, %d символов)" % (result["chunks"], result["chars"]))
        return 0
    if action == "list":
        docs = store.list_documents()
        if not docs:
            print("Документов нет. Добавьте: megallama docs add <файл>")
            return 0
        for d in docs:
            when = time.strftime("%d.%m.%Y %H:%M", time.localtime(d["updated_at"]))
            print("  %-40s %4d фрагм.  %8d симв.  %s" % (
                d["name"], d["chunks"], d["chars"], when))
        print()
        print("Всего:", store.stats())
        return 0
    if action == "rm":
        if store.delete_document(args.name):
            print(color("Удалено:", "green"), args.name)
            return 0
        log("документ «%s» не найден" % args.name, "err")
        return 1
    if action == "search":
        hits = store.search(args.query, k=args.k)
        if not hits:
            print("Ничего не найдено.")
            return 0
        for hit in hits:
            print(color("[%s #%d]" % (hit["doc"], hit["idx"]), "cyan"),
                  "score=%.3f" % hit["score"])
            print("  " + hit["text"][:400].replace("\n", " "))
            print()
        return 0
    if action == "ask":
        cfg = load_config()
        router = _build_router(cfg)
        question = " ".join(args.question).strip()
        if not question:
            log("укажите вопрос", "err")
            return 1
        context, hits = store.build_context(question, cfg.get("rag") or {})
        if hits:
            print(color("Найдено фрагментов: %d (%s)" % (
                len(hits), ", ".join(sorted({h["doc"] for h in hits}))), "gray"))
        else:
            print(color("В базе ничего не найдено — отвечаю без контекста.", "gray"))
        from .rag import augment_messages
        messages = [{"role": "user", "content": question}]
        if context:
            messages = augment_messages(messages, context)
        try:
            _stream_reply(router, cfg, args.model or "auto", messages, stream=True)
        except BackendError as exc:
            print(color("Ошибка: " + exc.message, "red"), file=sys.stderr)
            return 1
        return 0
    log("неизвестное действие docs", "err")
    return 1


# --------------------------------------------------------------------------
# key
# --------------------------------------------------------------------------

def cmd_key(args: argparse.Namespace) -> int:
    cfg = load_config()
    action = args.key_action
    if action == "set":
        provider = args.provider.lower()
        if provider not in PROVIDERS or provider == "demo":
            log("неизвестный провайдер: %s. Доступны: %s" % (
                provider, ", ".join(p for p in PROVIDERS if p != "demo")), "err")
            return 1
        if not args.value.strip():
            log("ключ пустой", "err")
            return 1
        set_key(cfg, provider, args.value.strip())
        path = save_config(cfg)
        print(color("Ключ сохранён:", "green"), provider, "→", _mask(args.value.strip()))
        print(color("Файл %s, права 600." % path, "gray"))
        print("Проверка: megallama doctor · Запрос: megallama run auto \"привет\"")
        return 0
    if action == "rm":
        provider = args.provider.lower()
        set_key(cfg, provider, "")
        save_config(cfg)
        print("Ключ удалён:", provider)
        return 0
    if action == "list":
        rows = []
        for provider in PROVIDERS:
            if provider == "demo":
                continue
            key = get_key(cfg, provider)
            if key:
                rows.append((provider, "ключ настроен (%s)" % _mask(key)))
            else:
                env = ((cfg.get("backends") or {}).get(provider) or {}).get("key_env", "")
                rows.append((provider, color("нет ключа (%s)" % (env or provider.upper() + "_API_KEY"), "gray")))
        for provider, state in rows:
            print("  %-11s %s" % (provider, state))
        print()
        print("Добавить: megallama key set <провайдер> <ключ>")
        print("Ключи также читаются из переменных окружения: OPENAI_API_KEY, ANTHROPIC_API_KEY, "
              "GEMINI_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY, DEEPSEEK_API_KEY, MISTRAL_API_KEY")
        return 0
    log("неизвестное действие key", "err")
    return 1


# --------------------------------------------------------------------------
# doctor
# --------------------------------------------------------------------------

def cmd_doctor(args: argparse.Namespace) -> int:
    print(color("MegaLlama doctor", "bold"), "v" + __version__)
    print()
    problems = 0
    warnings = 0

    print(color("Система", "bold"))
    print("  Python:   %s (%s)" % (sys.version.split()[0], sys.executable))
    print("  Платформа: %s" % sys.platform)
    home = home_dir()
    writable = True
    try:
        home.mkdir(parents=True, exist_ok=True)
        probe = home / ".write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        writable = False
        problems += 1
        print("  Домашняя папка: %s — " % home + color("НЕДОСТУПНА: %s" % exc, "red"))
    if writable:
        print("  Домашняя папка: %s " % home + color("✓", "green"))
    cfg_file = config_path()
    print("  Конфиг:   %s %s" % (cfg_file, color("(файл есть)", "green") if cfg_file.exists()
                                 else color("(по умолчанию)", "gray")))
    print("  Модели:   %s" % models_dir())
    rag_file = rag_db_path()
    try:
        rag_stats = RagStore(rag_file).stats()
        print("  RAG-база: %s (документов: %d, фрагментов: %d)" % (
            rag_file, rag_stats["documents"], rag_stats["chunks"]))
    except Exception as exc:  # noqa: BLE001
        warnings += 1
        print("  RAG-база: " + color("ошибка: %s" % exc, "red"))

    print()
    print(color("Локальные инструменты", "bold"))
    llama_server = shutil.which("llama-server")
    llama_cli = shutil.which("llama-cli")
    if llama_server:
        print("  llama-server: " + color("✓ " + str(llama_server), "green"))
    else:
        warnings += 1
        print("  llama-server: " + color("не найден в PATH", "yellow"))

    print()
    print(color("Провайдеры", "bold"))
    cfg = load_config()
    router = _build_router(cfg)
    status = router.provider_status()
    real_ready = 0
    for provider in PROVIDERS:
        info = status.get(provider) or {}
        ok = bool(info.get("available"))
        if ok and provider != "demo":
            real_ready += 1
        symbol = color("✓", "green") if ok else color("✗", "red")
        print("  %s %-11s %s" % (symbol, provider, info.get("label", "")))
        if not ok:
            reason = info.get("reason", "")
            print("      " + color(reason, "gray"))
            signup = PROVIDERS[provider].get("signup")
            if signup and not info.get("local"):
                print("      " + color("ключ: %s" % signup, "gray"))

    if real_ready == 0:
        warnings += 1
        print()
        print(color("  Работает только встроенный demo-движок.", "yellow"))
        print("  Быстрый старт: " + color("megallama key set openrouter <ключ>", "cyan"))
        print("  или запустите Ollama / llama.cpp / LM Studio локально.")

    print()
    print(color("Итог: ", "bold") + (
        color("всё готово к настоящим моделям ✓", "green") if problems == 0 and real_ready > 0
        else (color("базовая работа возможна", "yellow") if problems == 0
              else color("найдены проблемы", "red"))))
    return 0 if problems == 0 else 1


# --------------------------------------------------------------------------
# bench
# --------------------------------------------------------------------------

def cmd_bench(args: argparse.Namespace) -> int:
    cfg = load_config()
    router = _build_router(cfg)
    model = args.model or "demo"
    prompt = "Напиши короткое приветствие про MegaLlama."
    print("Замер модели %s (потоковый ответ)…" % color(model, "cyan"))
    req = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    started = time.time()
    try:
        result = router.stream_chat(req)
    except BackendError as exc:
        print(color("Ошибка: " + exc.message, "red"))
        return 1
    first_token_at = None
    chars = 0
    chunks = 0
    usage = None
    for chunk in result.iterator:
        if chunk.get("usage"):
            usage = chunk["usage"]
        choices = chunk.get("choices") or []
        if not choices:
            continue
        piece = (choices[0].get("delta") or {}).get("content") or ""
        if piece:
            if first_token_at is None:
                first_token_at = time.time()
            chars += len(piece)
            chunks += 1
    total = time.time() - started
    tokens = int((usage or {}).get("completion_tokens") or estimate_tokens("x" * chars))
    ttft = (first_token_at - started) if first_token_at else total
    gen_time = max(0.001, total - ttft)
    print()
    print("  Бэкенд:        %s" % result.target.spec)
    print("  Первый токен:  %.3f с" % ttft)
    print("  Всего:         %.3f с" % total)
    print("  Чанков:        %d" % chunks)
    print("  Символов:      %d" % chars)
    print("  Оценка токенов: %d" % tokens)
    print("  Скорость:      %.1f ток/с" % (tokens / gen_time if gen_time > 0 else 0))
    return 0


# --------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------

def cmd_config(args: argparse.Namespace) -> int:
    cfg = load_config()
    if args.config_action == "path":
        print(config_path())
        return 0
    if args.config_action == "show":
        safe = json.loads(json_pretty(cfg))
        safe["keys"] = {k: _mask(v) for k, v in (safe.get("keys") or {}).items()}
        if safe.get("server", {}).get("api_key"):
            safe["server"]["api_key"] = _mask(safe["server"]["api_key"])
        print(json_pretty(safe))
        return 0
    if args.config_action == "init":
        if config_path().exists() and not args.force:
            print("Конфиг уже существует: %s (используйте --force для перезаписи)" % config_path())
            return 0
        save_config(cfg)
        print(color("Создан %s" % config_path(), "green"))
        return 0
    print("Используйте: megallama config show | path | init [--force]")
    return 0


# --------------------------------------------------------------------------
# Парсер
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="megallama",
        description="MegaLlama — мультимодельный локальный AI-сервер: как Ollama, но сильнее.",
    )
    parser.add_argument("--version", action="version", version="MegaLlama " + __version__)
    sub = parser.add_subparsers(dest="command")

    p_serve = sub.add_parser("serve", help="запустить сервер (API + веб-интерфейс)")
    p_serve.add_argument("--host", default=None, help="адрес (по умолчанию 127.0.0.1; 0.0.0.0 — для LAN)")
    p_serve.add_argument("--port", type=int, default=None, help="порт (по умолчанию 11435)")
    p_serve.add_argument("--api-key", default=None, help="требовать Bearer-ключ для API ('' отключить)")
    p_serve.add_argument("--no-cache", action="store_true", help="отключить кэш ответов")
    p_serve.add_argument("--with-llama", action="store_true",
                         help="запустить llama-server из config.local_llama перед стартом")
    p_serve.set_defaults(func=cmd_serve)

    p_run = sub.add_parser("run", help="задать вопрос модели (или открыть REPL)")
    p_run.add_argument("model", nargs="?", default="auto",
                       help="модель/алиас: auto, fast, smart, code, reasoning, vision, long, free, local, rag, demo или provider:model")
    p_run.add_argument("prompt", nargs="*", help="вопрос; без него откроется интерактивный чат")
    p_run.add_argument("--system", default="", help="системная инструкция")
    p_run.add_argument("--no-stream", action="store_true", help="без потокового вывода")
    p_run.set_defaults(func=cmd_run)

    p_models = sub.add_parser("models", help="показать алиасы, облачные и локальные модели")
    p_models.add_argument("--search", "-s", default="", help="фильтр по названию/тегам")
    p_models.add_argument("--json", action="store_true", help="вывести JSON")
    p_models.set_defaults(func=cmd_models)

    p_pull = sub.add_parser("pull", help="скачать GGUF-модель с Hugging Face")
    p_pull.add_argument("source", help="hf.co/owner/repo[:КВАНТ] или прямой URL на .gguf")
    p_pull.add_argument("--name", default="", help="переименовать файл при сохранении")
    p_pull.set_defaults(func=cmd_pull)

    p_docs = sub.add_parser("docs", help="RAG: документы (add/list/rm/search/ask)")
    docs_sub = p_docs.add_subparsers(dest="docs_action", required=True)
    d_add = docs_sub.add_parser("add", help="добавить текстовый файл в базу знаний")
    d_add.add_argument("file")
    d_add.add_argument("--name", default="")
    d_add.set_defaults(func=cmd_docs)
    d_list = docs_sub.add_parser("list", help="список документов")
    d_list.set_defaults(func=cmd_docs)
    d_rm = docs_sub.add_parser("rm", help="удалить документ")
    d_rm.add_argument("name")
    d_rm.set_defaults(func=cmd_docs)
    d_search = docs_sub.add_parser("search", help="поиск по базе")
    d_search.add_argument("query")
    d_search.add_argument("-k", type=int, default=4)
    d_search.set_defaults(func=cmd_docs)
    d_ask = docs_sub.add_parser("ask", help="спросить модель с опорой на документы")
    d_ask.add_argument("question", nargs="+")
    d_ask.add_argument("--model", default="auto")
    d_ask.set_defaults(func=cmd_docs)

    p_key = sub.add_parser("key", help="API-ключи провайдеров (set/list/rm)")
    key_sub = p_key.add_subparsers(dest="key_action", required=True)
    k_set = key_sub.add_parser("set", help="сохранить ключ")
    k_set.add_argument("provider")
    k_set.add_argument("value")
    k_set.set_defaults(func=cmd_key)
    k_rm = key_sub.add_parser("rm", help="удалить ключ")
    k_rm.add_argument("provider")
    k_rm.set_defaults(func=cmd_key)
    k_list = key_sub.add_parser("list", help="показать настроенные ключи")
    k_list.set_defaults(func=cmd_key)

    p_doctor = sub.add_parser("doctor", help="проверить окружение, ключи и локальные серверы")
    p_doctor.set_defaults(func=cmd_doctor)

    p_bench = sub.add_parser("bench", help="замерить скорость модели")
    p_bench.add_argument("--model", default="demo")
    p_bench.set_defaults(func=cmd_bench)

    p_config = sub.add_parser("config", help="конфигурация (show/path/init)")
    p_config.add_argument("config_action", nargs="?", default="show",
                          choices=["show", "path", "init"])
    p_config.add_argument("--force", action="store_true")
    p_config.set_defaults(func=cmd_config)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        print()
        return 130
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    sys.exit(main())
