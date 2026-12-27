# API MegaLlama

Базовый адрес по умолчанию: `http://127.0.0.1:11435`

MegaLlama совместим одновременно с **OpenAI API** и **Ollama API**, поэтому
подходит для существующих SDK и клиентов без изменений кода (меняется только
`base_url`). Дополнительно есть собственные расширения: RAG, документы,
статистика, метрики Prometheus.

## Авторизация

По умолчанию выключена (сервер слушает `127.0.0.1`). Если в `config.json`
задан `server.api_key` или запуск с `--api-key <ключ>`, то все эндпоинты кроме
`/`, `/health`, `/api/version`, `/favicon.ico` требуют один из заголовков:

```
Authorization: Bearer <ключ>
X-API-Key: <ключ>
```

Без ключа возвращается `401`:

```json
{"error":{"message":"Требуется API-ключ MegaLlama: ...","type":"authentication_error","param":null,"code":"401"}}
```

## Ошибки

Единый формат для всех ошибок:

```json
{
  "error": {
    "message": "человекочитаемое описание",
    "type": "invalid_request_error | not_found_error | authentication_error | rate_limit_error | server_error",
    "param": null,
    "code": "400"
  }
}
```

Коды: `400` неверный запрос, `401` нужен ключ, `404` модель/маршрут/документ
не найдены, `413` тело слишком большое, `429` лимит провайдера, `502/503`
ошибка бэкенда или нет доступных моделей.

---

## Служебные эндпоинты

### `GET /health`

Открыт без авторизации. Возвращает статус, версию, список провайдеров с
доступностью, обнаруженные локальные модели, статистику кэша и RAG.

```json
{
  "status": "ok",
  "name": "MegaLlama",
  "version": "1.0.0",
  "uptime_seconds": 12.4,
  "providers": {
    "llamacpp": {"label": "...", "local": true, "available": false, "reason": "..."},
    "ollama":   {"label": "...", "local": true, "available": false, "reason": "..."},
    "openai":   {"label": "...", "local": false, "available": false, "reason": "нет API-ключа (OPENAI_API_KEY)"},
    "demo":     {"label": "...", "local": true, "available": true, "reason": "встроенный офлайн-движок"}
  },
  "local_models": {},
  "aliases": ["auto", "fast", "smart", "code", "reasoning", "vision", "long", "free", "local", "rag"],
  "demo_model": "megallama-tiny",
  "cache": {"entries": 0, "hits": 0, "misses": 0, "hit_rate": 0.0, "ttl_seconds": 3600, "max_entries": 256},
  "rag": {"documents": 0, "chunks": 0, "chars": 0}
}
```

### `GET /v1/stats`

JSON-статистика: запросы по статусам, задержки по эндпоинтам, обращения к
бэкендам, токены, кэш, RAG, провайдеры.

### `GET /metrics`

Метрики в формате Prometheus: `megallama_requests_total`,
`megallama_request_duration_seconds_sum/count`, `megallama_backend_requests_total`,
`megallama_tokens_total{kind}`, `megallama_cache_entries`,
`megallama_cache_hits_total{result}`, `megallama_rag_documents`, `megallama_uptime_seconds`.

### `GET /api/version`

```json
{"version": "1.0.0"}
```

---

## OpenAI API

### `GET /v1/models`

Список: алиасы (тип `alias`), встроенные модели (`virtual`), облачный каталог
(`model`, с полем `spec` = `provider:model`), локально обнаруженные модели
(`local`, id = `provider:model`).

```json
{
  "object": "list",
  "data": [
    {"id": "auto", "object": "model", "owned_by": "megallama", "type": "alias", "description": "...", "candidates": []},
    {"id": "megallama-tiny", "object": "model", "owned_by": "demo", "type": "virtual"},
    {"id": "gpt-4.1", "object": "model", "owned_by": "openai", "type": "model",
     "provider": "openai", "tags": ["smart","code"], "context": 1000000, "free": false, "spec": "openai:gpt-4.1"}
  ]
}
```

### `POST /v1/chat/completions`

Тело — стандартное OpenAI. Поддерживаются `temperature`, `top_p`, `max_tokens`,
`max_completion_tokens`, `stop`, `presence_penalty`, `frequency_penalty`, `seed`,
`response_format`, `tools`, `tool_choice`, `user`, `reasoning_effort`, `stream`.

Модель `model` — это одно из:

* алиас: `auto`, `fast`, `smart`, `code`, `reasoning`, `vision`, `long`, `free`, `local`, `rag`;
* встроенная: `megallama-tiny` или `demo`;
* облачная из каталога: `gpt-4.1`, `gemini-2.5-flash`, `deepseek-chat`, …;
* явная: `provider:model`, например `openrouter:meta-llama/llama-3.3-70b-instruct:free`,
  `ollama:qwen2.5-coder:7b`, `llamacpp:local-model`, `anthropic:claude-3-5-haiku-latest`;
* любое имя локальной модели, найденной у Ollama/llama.cpp/LM Studio.

Расширения MegaLlama (необязательные):

| Поле / заголовок | Что делает |
|---|---|
| `"rag": true` | Найти фрагменты в базе документов, добавить в system-контекст, ответить с опорой на них |
| `model: "rag"` | То же + автовыбор модели (как `auto`) |
| заголовок `X-Rag: true` | Включить RAG для запроса |
| заголовок `X-MegaLlama-No-Cache: 1` или `Cache-Control: no-cache` | Обойти кэш и не читать из него |

Ответ (без потока) — стандартный `chat.completion` плюс поле `x_megallama`:

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "created": 1798350528,
  "model": "gemini-2.5-flash",
  "choices": [{"index": 0, "message": {"role": "assistant", "content": "..."}, "finish_reason": "stop"}],
  "usage": {"prompt_tokens": 12, "completion_tokens": 40, "total_tokens": 52},
  "x_megallama": {
    "requested_model": "auto",
    "provider": "gemini",
    "model": "gemini-2.5-flash",
    "spec": "gemini:gemini-2.5-flash",
    "cached": false,
    "fallback_errors": [],
    "rag": {"enabled": false, "documents": [], "hits": 0}
  }
}
```

Потоковый ответ (`"stream": true`) — SSE: строки `data: {...}` с
`chat.completion.chunk`, финальный чанк содержит `finish_reason` и `usage`
(если бэкенд его прислал), затем `data: [DONE]`. В заголовках ответа есть:

* `X-MegaLlama-Target: provider:model` — кто реально отвечал;
* `X-MegaLlama-Provider`, `X-MegaLlama-Model`;
* `X-MegaLlama-Cache: HIT` — если ответ взят из кэша.

Пример:

```bash
curl -N http://127.0.0.1:11435/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"auto","stream":true,"messages":[{"role":"user","content":"Привет!"}]}'
```

### `POST /v1/completions` (legacy)

`prompt` (строка или список) оборачивается в сообщение пользователя. Ответ —
`object: "text_completion"`, `choices[0].text`; поддерживается `stream`.

### `POST /v1/embeddings`

Локальные эмбеддинги (384 измерения, хэширование слов и биграмм, без сети):

```bash
curl http://127.0.0.1:11435/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"megallama-embed","input":["кот","пёс"]}'
```

Ответ — стандартный список `data[{object:"embedding",index,embedding}]`.

### `POST /v1/search`

Поиск по RAG-базе: `{"query":"...", "k":4}` → `{"query":"...","results":[{"doc":"...","idx":0,"score":0.42,"text":"..."}]}`.

### Документы (RAG)

| Метод | Путь | Описание |
|---|---|---|
| `GET` | `/v1/documents` | Список документов + `stats` |
| `POST` | `/v1/documents` | Добавить или заменить документ: `{"name":"notes.md","text":"..."}` или `{"documents":[{...}]}` |
| `DELETE` | `/v1/documents?name=<имя>` | Удалить документ (также работает `/v1/documents/<имя>`) |

Ограничения: до 8 МБ на документ в веб-интерфейсе, тело запроса до `server.max_body_mb`
(32 МБ по умолчанию). Разбивка на фрагменты: `rag.chunk_chars` (1200) и
`rag.overlap_chars` (150); для ответа берётся не более `rag.top_k` (4) фрагментов,
не более 2 из одного документа.

### `POST /v1/cache/clear`

Очистить кэш ответов.

---

## Ollama API

Позволяет подключить MegaLlama к клиентам, работающим с Ollama
(Open WebUI, Continue, Jan и др.). Поддерживаются:

### `GET /api/tags`

Возвращает алиасы, `megallama-tiny`, обнаруженные локальные модели
(`provider:model`), а также облачные каталоги, для которых настроен ключ.

```json
{"models":[{"name":"auto","model":"auto","modified_at":"...","size":0,"digest":"","details":{"format":"megallama","family":"alias", "...": "..."}}]}
```

### `POST /api/chat`

Тело: `{"model":"auto","messages":[...],"stream":true|false,"options":{"temperature":0.7,"num_predict":512}}`.
Ответ — NDJSON (по строке `{...}` на чанк) при `stream=true` (значение по умолчанию):

```json
{"model":"auto","created_at":"...","message":{"role":"assistant","content":"При"},"done":false}
{"model":"auto","created_at":"...","message":{"role":"assistant","content":""},"done":true,"done_reason":"stop","total_duration":123456789,"prompt_eval_count":10,"eval_count":42}
```

При `"stream": false` — один JSON-объект с полями `message.content`, `done: true`,
`total_duration`, `prompt_eval_count`, `eval_count`.

### `POST /api/generate`

Тело: `{"model":"auto","prompt":"...","system":"...","stream":true,"options":{...}}`.
Как `/api/chat`, но с полями `response` и `context: []`.

### `POST /api/show`

Минимальная информация о модели (`{"name":"auto"}`).

### `POST /api/pull`

Не поддерживается (`501`): скачивание моделей — через CLI `megallama pull` или
обычный Ollama.

### `GET /api/version`, `GET /api/ps`

`/api/version` → `{"version":"1.0.0"}`; `/api/ps` → `{"models":[]}`.

---

## Кэширование

Ключ кэша — SHA-256 от нормализованного запроса (сообщения, параметры
генерации, запрошенная модель, флаг RAG). По умолчанию включён, TTL 3600 с,
LRU на 256 записей; настраивается в `config.json` → `cache`. Кэшируются и
обычные, и потоковые ответы (поток воспроизводится из кэша). Отключается
флагами `serve --no-cache`, `MEGALLAMA_NO_CACHE=1` или заголовком запроса.

## CORS

По умолчанию включён (`Access-Control-Allow-Origin: *`), это позволяет
использовать веб-интерфейс с другого origin (например, из Android-клиента или
локальной HTML-страницы). Отключается через `server.cors: false`.
