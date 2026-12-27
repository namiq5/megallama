"""Тесты MegaLlama: юнит-тесты + живые HTTP-запросы к локальному серверу."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

# Изолируем домашнюю папку до импорта модулей MegaLlama
_TMP_HOME = tempfile.mkdtemp(prefix="megallama-test-")
os.environ["MEGALLAMA_HOME"] = _TMP_HOME
os.environ.pop("MEGALLAMA_API_KEY", None)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from megallama.backends.demo import DemoBackend, generate_reply, safe_calc  # noqa: E402
from megallama.backends.anthropic import convert_messages as anthropic_messages  # noqa: E402
from megallama.backends.gemini import convert_contents as gemini_contents  # noqa: E402
from megallama.backends.openai_compat import sanitize_payload  # noqa: E402
from megallama.cache import TTLCache  # noqa: E402
from megallama.config import load_config  # noqa: E402
from megallama.rag import (RagStore, augment_messages, chunk_text, cosine,  # noqa: E402
                           embed_text)
from megallama.router import Router, detect_intent  # noqa: E402
from megallama.server import create_server  # noqa: E402


class FakeBackend:
    """Бэкенд-заглушка для проверки фолбэка."""

    kind = "openai"
    local = False

    def __init__(self, fail: bool = True, reply: str = "ok"):
        self.fail = fail
        self.reply = reply
        self.calls = 0

    def available(self):
        return True, "fake"

    def list_models(self):
        return ["fake-model"]

    def chat(self, req):
        self.calls += 1
        if self.fail:
            from megallama.util import BackendError
            raise BackendError("fake failure", status=503)
        return {
            "id": "x", "object": "chat.completion", "created": 1, "model": "fake-model",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": self.reply},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

    def stream_chat(self, req):
        if self.fail:
            from megallama.util import BackendError
            raise BackendError("fake failure", status=503)
        for piece in self.reply.split(" "):
            yield {"id": "x", "object": "chat.completion.chunk", "created": 1,
                   "model": "fake-model",
                   "choices": [{"index": 0, "delta": {"content": piece + " "},
                                "finish_reason": None}]}
        yield {"id": "x", "object": "chat.completion.chunk", "created": 1,
               "model": "fake-model",
               "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}


def http_call(url: str, method: str = "GET", body=None, headers=None, timeout: float = 30):
    data = None
    hdrs = dict(headers or {})
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read().decode("utf-8", "replace")


class RagTests(unittest.TestCase):
    def test_chunking(self):
        text = "\n\n".join(["Абзац номер %d. " % i + "слово " * 120 for i in range(6)])
        chunks = chunk_text(text, size=800, overlap=100)
        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(len(c) <= 900 for c in chunks))
        self.assertEqual(chunk_text(""), [])

    def test_embedding_similarity(self):
        a = embed_text("кот сидит на окне и смотрит на птиц")
        b = embed_text("кот на окне смотрит на птиц")
        c = embed_text("совершенно другой текст про физику и математику")
        self.assertEqual(len(a), 384)
        self.assertGreater(cosine(a, b), cosine(a, c))
        self.assertAlmostEqual(cosine(a, a), 1.0, places=4)

    def test_store_crud_and_search(self):
        db = Path(_TMP_HOME) / "rag-test.db"
        store = RagStore(db)
        added = store.add_document("cats.txt", "Кошки любят спать на солнечном окне.\n\n"
                                              "Собаки любят гулять в парке.")
        self.assertEqual(added["name"], "cats.txt")
        self.assertEqual(store.stats()["documents"], 1)
        hits = store.search("на чём любят спать кошки", k=2)
        self.assertTrue(hits)
        self.assertEqual(hits[0]["doc"], "cats.txt")
        self.assertIn("Кошки", hits[0]["text"])
        context, used = store.build_context("кошки и окно", {"top_k": 2, "max_context_chars": 2000})
        self.assertIn("Источник", context)
        self.assertTrue(used)
        self.assertTrue(store.delete_document("cats.txt"))
        self.assertFalse(store.delete_document("cats.txt"))
        self.assertEqual(store.stats()["documents"], 0)

    def test_augment_messages(self):
        msgs = [{"role": "system", "content": "Будь краток."}, {"role": "user", "content": "вопрос"}]
        out = augment_messages(msgs, "КОНТЕКСТ")
        self.assertIn("КОНТЕКСТ", out[0]["content"])
        self.assertIn("Будь краток.", out[0]["content"])
        out2 = augment_messages([{"role": "user", "content": "вопрос"}], "КОНТЕКСТ")
        self.assertEqual(out2[0]["role"], "system")


class BackendUnitTests(unittest.TestCase):
    def test_demo_math(self):
        self.assertEqual(safe_calc("2+2"), 4)
        self.assertEqual(safe_calc("(10 - 4) * 3 / 2"), 9.0)
        reply = generate_reply([{"role": "user", "content": "Сколько будет 17*3?"}])
        self.assertIn("51", reply)

    def test_demo_stream_chat(self):
        backend = DemoBackend("demo", {})
        chunks = list(backend.stream_chat({"model": "megallama-tiny",
                                           "messages": [{"role": "user", "content": "привет"}]}))
        text = "".join((c["choices"][0]["delta"].get("content") or "") for c in chunks)
        self.assertIn("MegaLlama", text)
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")

    def test_anthropic_translation(self):
        system, messages = anthropic_messages([
            {"role": "system", "content": "правила"},
            {"role": "user", "content": "привет"},
            {"role": "assistant", "content": "здравствуйте"},
            {"role": "user", "content": [{"type": "text", "text": "как дела?"}]},
        ])
        self.assertEqual(system, "правила")
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user"])
        self.assertEqual(messages[0]["content"][0]["text"], "привет")

    def test_gemini_translation(self):
        system, contents = gemini_contents([
            {"role": "system", "content": "s"},
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a"},
        ])
        self.assertEqual(system, "s")
        self.assertEqual([c["role"] for c in contents], ["user", "model"])

    def test_sanitize_payload(self):
        payload = sanitize_payload({"model": "m", "messages": [], "rag": True,
                                    "temperature": 0.5, "secret": "x"}, "new-model")
        self.assertEqual(payload["model"], "new-model")
        self.assertIn("temperature", payload)
        self.assertNotIn("rag", payload)
        self.assertNotIn("secret", payload)

    def test_cache_ttl(self):
        cache = TTLCache(max_entries=2, ttl_seconds=0.05)
        cache.set("a", 1)
        self.assertEqual(cache.get("a"), 1)
        cache.set("b", 2)
        cache.set("c", 3)
        self.assertIsNone(cache.get("a"))  # вытеснено LRU
        time.sleep(0.08)
        self.assertIsNone(cache.get("b"))
        stats = cache.stats()
        self.assertGreaterEqual(stats["hits"], 1)


class RouterTests(unittest.TestCase):
    def _router(self, extra_backends=None, cfg=None):
        config = cfg or load_config()
        from megallama.backends import build_backends
        backends = build_backends(config)
        for name, backend in (extra_backends or {}).items():
            backends[name] = backend
        return Router(config, backends, None)

    def test_detect_intent(self):
        self.assertEqual(detect_intent({"messages": [
            {"role": "user", "content": "```python\ndef f(): pass\n```"}]}), "code")
        self.assertEqual(detect_intent({"messages": [
            {"role": "user", "content": "Докажи теорему и реши задачу по шагам"}]}), "reasoning")
        self.assertEqual(detect_intent({"messages": [
            {"role": "user", "content": "привет"}]}), "fast")
        self.assertEqual(detect_intent({"messages": [
            {"role": "user", "content": "x" * 200000}]}), "long")

    def test_auto_falls_back_to_demo_without_providers(self):
        router = self._router()
        targets = router.resolve({"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(targets[-1].provider, "demo")
        result = router.chat({"model": "auto", "messages": [{"role": "user", "content": "2+2"}]})
        self.assertIn("4", result.response["choices"][0]["message"]["content"])

    def test_demo_alias_and_unknown_model(self):
        from megallama.util import BackendError
        router = self._router()
        targets = router.resolve({"model": "demo", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(targets[0].provider, "demo")
        with self.assertRaises(BackendError) as ctx:
            router.resolve({"model": "no-such-model-xyz",
                            "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(ctx.exception.status, 404)

    def test_fallback_on_backend_failure(self):
        failing = FakeBackend(fail=True)
        good = FakeBackend(fail=False, reply="hello from good")
        router = self._router(extra_backends={"openai": failing})
        # Вручную подменяем кандидатов: сначала падающий, потом рабочий
        router.resolve = lambda req: [
            __import__("megallama.router", fromlist=["Target"]).Target("openai", "m", failing),
            __import__("megallama.router", fromlist=["Target"]).Target("demo", "m", good),
        ]
        result = router.chat({"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(result.response["choices"][0]["message"]["content"], "hello from good")
        self.assertEqual(failing.calls, 1)
        self.assertEqual(good.calls, 1)
        self.assertEqual(len(result.fallback_errors), 1)


class ServerTests(unittest.TestCase):
    httpd = None
    thread = None
    base = ""

    @classmethod
    def setUpClass(cls):
        cfg = load_config()
        cfg["host"] = "127.0.0.1"
        cfg["server"]["api_key"] = ""
        cls.httpd = create_server(cfg, host="127.0.0.1", port=0)
        port = cls.httpd.server_address[1]
        cls.base = "http://127.0.0.1:%d" % port
        cls.thread = threading.Thread(target=cls.httpd.serve_forever,
                                      kwargs={"poll_interval": 0.05}, daemon=True)
        cls.thread.start()
        # ждём готовности
        for _ in range(50):
            try:
                status, _, _ = http_call(cls.base + "/health")
                if status == 200:
                    break
            except Exception:  # noqa: BLE001
                time.sleep(0.05)

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_health_and_models(self):
        status, _, body = http_call(self.base + "/health")
        self.assertEqual(status, 200)
        health = json.loads(body)
        self.assertEqual(health["status"], "ok")
        self.assertIn("providers", health)
        self.assertIn("aliases", health)

        status, _, body = http_call(self.base + "/v1/models")
        self.assertEqual(status, 200)
        data = json.loads(body)
        ids = {m["id"] for m in data["data"]}
        self.assertIn("auto", ids)
        self.assertIn("megallama-tiny", ids)
        self.assertIn("gpt-4.1", ids)

    def test_chat_non_stream_and_cache(self):
        payload = {"model": "demo", "messages": [{"role": "user", "content": "Сколько будет 2+2?"}]}
        status, headers, body = http_call(self.base + "/v1/chat/completions", "POST", payload)
        self.assertEqual(status, 200, body)
        data = json.loads(body)
        self.assertIn("4", data["choices"][0]["message"]["content"])
        self.assertEqual(data["x_megallama"]["provider"], "demo")
        self.assertFalse(data["x_megallama"]["cached"])

        status2, headers2, body2 = http_call(self.base + "/v1/chat/completions", "POST", payload)
        self.assertEqual(status2, 200)
        cached = json.loads(body2)
        self.assertTrue(cached["x_megallama"]["cached"])
        self.assertEqual(cached["choices"][0]["message"]["content"],
                         data["choices"][0]["message"]["content"])

        # с заголовком no-cache кэш не используется
        status3, _, body3 = http_call(self.base + "/v1/chat/completions", "POST", payload,
                                      headers={"X-MegaLlama-No-Cache": "1"})
        self.assertEqual(status3, 200)
        self.assertFalse(json.loads(body3)["x_megallama"]["cached"])

    def test_chat_stream_sse(self):
        payload = {"model": "demo", "stream": True,
                   "messages": [{"role": "user", "content": "привет"}]}
        status, headers, body = http_call(self.base + "/v1/chat/completions", "POST", payload)
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", headers.get("Content-Type", ""))
        self.assertIn("data: [DONE]", body)
        text = ""
        for line in body.splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                obj = json.loads(line[6:])
                choice = obj.get("choices") or []
                if choice:
                    text += (choice[0].get("delta") or {}).get("content") or ""
        self.assertIn("MegaLlama", text)

        # повторный потоковый запрос — из кэша
        status2, headers2, body2 = http_call(self.base + "/v1/chat/completions", "POST", payload)
        self.assertEqual(status2, 200)
        self.assertEqual(headers2.get("X-MegaLlama-Cache"), "HIT")
        self.assertIn("data: [DONE]", body2)

    def test_auto_model_uses_demo(self):
        payload = {"model": "rag", "rag": False,
                   "messages": [{"role": "user", "content": "Сколько будет 6*7?"}]}
        status, _, body = http_call(self.base + "/v1/chat/completions", "POST", payload)
        self.assertEqual(status, 200, body)
        data = json.loads(body)
        self.assertIn("42", data["choices"][0]["message"]["content"])

    def test_unknown_model_404(self):
        payload = {"model": "totally-unknown-xyz",
                   "messages": [{"role": "user", "content": "hi"}]}
        status, _, body = http_call(self.base + "/v1/chat/completions", "POST", payload)
        self.assertEqual(status, 404)
        self.assertIn("error", json.loads(body))

    def test_bad_request(self):
        status, _, body = http_call(self.base + "/v1/chat/completions", "POST", {})
        self.assertEqual(status, 400)
        self.assertIn("messages", json.loads(body)["error"]["message"])

    def test_completions_legacy(self):
        payload = {"model": "demo", "prompt": "Сколько будет 3+3?", "stream": False}
        status, _, body = http_call(self.base + "/v1/completions", "POST", payload)
        self.assertEqual(status, 200, body)
        data = json.loads(body)
        self.assertEqual(data["object"], "text_completion")
        self.assertIn("6", data["choices"][0]["text"])

    def test_embeddings(self):
        status, _, body = http_call(self.base + "/v1/embeddings", "POST",
                                    {"model": "megallama-embed", "input": ["кот", "пёс"]})
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(len(data["data"]), 2)
        self.assertEqual(len(data["data"][0]["embedding"]), 384)

    def test_documents_rag_flow(self):
        doc = {"name": "test-doc.txt",
               "text": "Квантовая запутанность — это физическое явление, при котором состояния "
                       "двух частиц связаны. Эйнштейн называл это «жутким дальнодействием»."}
        status, _, body = http_call(self.base + "/v1/documents", "POST", doc)
        self.assertEqual(status, 200, body)
        status, _, body = http_call(self.base + "/v1/documents")
        names = [d["name"] for d in json.loads(body)["data"]]
        self.assertIn("test-doc.txt", names)

        status, _, body = http_call(self.base + "/v1/search", "POST",
                                    {"query": "что такое квантовая запутанность", "k": 3})
        self.assertEqual(status, 200)
        results = json.loads(body)["results"]
        self.assertTrue(results)
        self.assertEqual(results[0]["doc"], "test-doc.txt")

        # чат с rag=true должен добавить контекст и ответить демо-движком
        status, _, body = http_call(self.base + "/v1/chat/completions", "POST", {
            "model": "auto", "rag": True,
            "messages": [{"role": "user", "content": "Что такое квантовая запутанность?"}]})
        self.assertEqual(status, 200, body)
        data = json.loads(body)
        self.assertTrue(data["x_megallama"]["rag"]["enabled"])
        self.assertIn("test-doc.txt", data["x_megallama"]["rag"]["documents"])

        status, _, _ = http_call(self.base + "/v1/documents?name=test-doc.txt", "DELETE")
        self.assertEqual(status, 200)
        status, _, _ = http_call(self.base + "/v1/documents?name=test-doc.txt", "DELETE")
        self.assertEqual(status, 404)

    def test_ollama_endpoints(self):
        status, _, body = http_call(self.base + "/api/tags")
        self.assertEqual(status, 200)
        names = [m["name"] for m in json.loads(body)["models"]]
        self.assertIn("auto", names)
        self.assertIn("megallama-tiny", names)

        status, _, body = http_call(self.base + "/api/version")
        self.assertEqual(status, 200)
        self.assertIn("version", json.loads(body))

        status, headers, body = http_call(self.base + "/api/chat", "POST", {
            "model": "demo", "stream": False,
            "messages": [{"role": "user", "content": "Сколько будет 5*5?"}]})
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertTrue(data["done"])
        self.assertIn("25", data["message"]["content"])

        status, headers, body = http_call(self.base + "/api/chat", "POST", {
            "model": "demo", "stream": True,
            "messages": [{"role": "user", "content": "привет"}]})
        self.assertEqual(status, 200)
        lines = [json.loads(l) for l in body.splitlines() if l.strip()]
        self.assertTrue(lines[-1]["done"])
        self.assertIn("MegaLlama", "".join(l.get("message", {}).get("content", "") for l in lines))

        status, _, body = http_call(self.base + "/api/generate", "POST", {
            "model": "demo", "prompt": "Сколько будет 8*8?", "stream": False})
        self.assertEqual(status, 200)
        self.assertIn("64", json.loads(body)["response"])

    def test_metrics_and_stats(self):
        status, _, body = http_call(self.base + "/metrics")
        self.assertEqual(status, 200)
        self.assertIn("megallama_requests_total", body)
        self.assertIn("megallama_uptime_seconds", body)
        status, _, body = http_call(self.base + "/v1/stats")
        self.assertEqual(status, 200)
        stats = json.loads(body)
        self.assertIn("metrics", stats)
        self.assertIn("cache", stats)

    def test_index_html(self):
        status, headers, body = http_call(self.base + "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers.get("Content-Type", ""))
        self.assertIn("MegaLlama", body)

    def test_options_cors(self):
        status, headers, _ = http_call(self.base + "/v1/chat/completions", "OPTIONS")
        self.assertEqual(status, 204)
        self.assertEqual(headers.get("Access-Control-Allow-Origin"), "*")


class AuthTests(unittest.TestCase):
    def test_api_key_required(self):
        cfg = load_config()
        cfg["server"]["api_key"] = "super-secret"
        httpd = create_server(cfg, host="127.0.0.1", port=0)
        port = httpd.server_address[1]
        base = "http://127.0.0.1:%d" % port
        thread = threading.Thread(target=httpd.serve_forever,
                                  kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            time.sleep(0.15)
            status, _, _ = http_call(base + "/health")
            self.assertEqual(status, 200)  # health открыт
            status, _, body = http_call(base + "/v1/models")
            self.assertEqual(status, 401)
            self.assertIn("error", json.loads(body))
            status, _, _ = http_call(base + "/v1/models",
                                     headers={"Authorization": "Bearer super-secret"})
            self.assertEqual(status, 200)
            status, _, _ = http_call(base + "/v1/models",
                                     headers={"X-API-Key": "super-secret"})
            self.assertEqual(status, 200)
        finally:
            httpd.shutdown()
            httpd.server_close()


class CliSmokeTests(unittest.TestCase):
    def _run(self, *args):
        env = dict(os.environ)
        env["MEGALLAMA_HOME"] = _TMP_HOME
        return subprocess.run(
            [sys.executable, "-m", "megallama", *args],
            cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=60,
        )

    def test_version_and_help(self):
        result = self._run("--version")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("MegaLlama", result.stdout)
        result = self._run("--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("serve", result.stdout)

    def test_models_command(self):
        result = self._run("models", "--search", "code")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("code", result.stdout)

    def test_run_demo_prompt(self):
        result = self._run("run", "demo", "Сколько будет 12+30?")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("42", result.stdout)

    def test_key_lifecycle(self):
        result = self._run("key", "set", "openai", "sk-test-123456")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("openai", result.stdout)
        result = self._run("key", "list")
        self.assertIn("openai", result.stdout)
        self.assertIn("ключ настроен", result.stdout)
        result = self._run("key", "rm", "openai")
        self.assertEqual(result.returncode, 0)
        result = self._run("doctor")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("MegaLlama doctor", result.stdout)

    def test_config_show_masks_keys(self):
        self._run("key", "set", "groq", "gsk-abcdefgh12345678")
        result = self._run("config", "show")
        self.assertEqual(result.returncode, 0)
        self.assertNotIn("gsk-abcdefgh12345678", result.stdout)
        self.assertIn("gsk-", result.stdout)
        self._run("key", "rm", "groq")


if __name__ == "__main__":
    unittest.main(verbosity=2)
