# 🦙⚡ MegaLlama

**Как Ollama, но сильнее: один локальный AI-сервер для всех ваших моделей — на телефоне и на компьютере.**

[![CI](https://github.com/namiq5/megallama/actions/workflows/ci.yml/badge.svg)](https://github.com/namiq5/megallama/actions/workflows/ci.yml)
![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Зависимости: 0](https://img.shields.io/badge/%D0%B7%D0%B0%D0%B2%D0%B8%D1%81%D0%B8%D0%BC%D0%BE%D1%81%D1%82%D0%B8-0-2ea44f)
![Лицензия MIT](https://img.shields.io/badge/%D0%BB%D0%B8%D1%86%D0%B5%D0%BD%D0%B7%D0%B8%D1%8F-MIT-blue)
![Android / Linux / macOS / Windows](https://img.shields.io/badge/%D0%BF%D0%BB%D0%B0%D1%82%D1%84%D0%BE%D1%80%D0%BC%D1%8B-Android%20%7C%20Linux%20%7C%20macOS%20%7C%20Windows-8250df)

MegaLlama объединяет локальные движки (llama.cpp, Ollama, LM Studio) и десятки облачных моделей (OpenAI, Anthropic Claude, Gemini, Groq, OpenRouter, DeepSeek, Mistral) под одним **OpenAI- и Ollama-совместимым API**. Клиент просит модель `auto` или `code` — MegaLlama сам выбирает лучшую **доступную** модель, а при сбое провайдера автоматически переключается на следующую.

> ⚠️ **Честно о составе:** внутри нет собственной нейросети. MegaLlama — это движок-посредник с веб-интерфейсом и встроенным офлайн-демо-движком `megallama-tiny` (он умеет здороваться, считать арифметику и подсказывать время, чтобы всё работало сразу после установки). Настоящие ответы LLM появляются после подключения модели: локальной или через API-ключ. Подробнее — в разделе [«Ограничения»](#ограничения-и-честность).

---

## Чем сильнее Ollama

| | Ollama | **MegaLlama** |
|---|---|---|
| Запуск локальных моделей | ✅ | ✅ llama.cpp / Ollama / LM Studio — автоматически находит |
| Облачные модели | ❌ | ✅ 7 облачных провайдеров, 27 моделей в каталоге (5 бесплатных `:free`) |
| Умный выбор модели | ❌ (нужно указывать имя) | ✅ алиасы `auto`, `code`, `fast`, `smart`, `reasoning`, `vision`, `long`, `free` |
| Автоматический фолбэк между провайдерами | ❌ | ✅ при ошибке/лимите/таймауте пробует следующего |
| OpenAI API | ⚠️ частично | ✅ `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/embeddings`, SSE-стриминг |
| Ollama API | ✅ | ✅ `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, NDJSON-стриминг |
| Поиск по своим документам (RAG) | ❌ | ✅ локальные эмбеддинги + SQLite, загрузка файлов из веб-интерфейса |
| Кэш ответов | ❌ | ✅ LRU + TTL, учитывает параметры запроса |
| Веб-интерфейс | ❌ | ✅ встроенный, адаптивный, устанавливается как PWA |
| Метрики | ❌ | ✅ `/metrics` (Prometheus) и `/v1/stats` |
| Зависимости | Go-бинарник | **0** — только Python 3.9+ из стандартной библиотеки |
| Платформы | Win/macOS/Linux | **Android (Termux)**, Linux, macOS, Windows, Docker |

---

## Быстрый старт

### 📱 Android (Termux, без root)

```sh
# в Termux
curl -fsSL https://raw.githubusercontent.com/namiq5/megallama/main/scripts/install-termux.sh | sh
megallama run demo "Сколько будет 2+2?"   # проверка, работает офлайн
megallama serve                            # сервер + веб-интерфейс
```

Откройте в браузере телефона **http://127.0.0.1:11435** — готовый чат с выбором моделей.
Хотите, чтобы интерфейс вёл себя как приложение? Меню браузера → «Установить приложение» / «На главный экран» (PWA-манифест уже есть).

Подключить бесплатные облачные модели:

```sh
megallama key set openrouter <ваш-ключ>   # есть модели с суффиксом :free
# или
megallama key set gemini <ваш-ключ>
```

Ключи: [OpenRouter](https://openrouter.ai/keys) (есть бесплатные модели), [Google AI Studio](https://aistudio.google.com/apikey) (щедрый бесплатный лимит), [Groq](https://console.groq.com/keys).

#### Локальные модели на телефоне

```sh
pkg install llama.cpp                       # или установите Ollama в Termux
megallama pull hf.co/bartowski/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M
# прописать путь к файлу в ~/.megallama/config.json → local_llama.model
megallama serve --with-llama
```

На небольших телефонах берите кванты поменьше, например `Q4_K_M` и модели 1–3B (`Qwen2.5-1.5B-Instruct-GGUF`, `Llama-3.2-3B-Instruct-GGUF`).

### 💻 Linux и macOS

```sh
curl -fsSL https://raw.githubusercontent.com/namiq5/megallama/main/scripts/install.sh | bash
megallama serve
```

Или вручную из исходников (нужен только Python 3.9+):

```sh
git clone https://github.com/namiq5/megallama.git
cd megallama
python3 -m pip install --user .        # команда `megallama` в ~/.local/bin
# либо без установки:
python3 -m megallama serve
```

### 🪟 Windows (PowerShell / cmd)

```powershell
git clone https://github.com/namiq5/megallama.git
cd megallama
py -m megallama serve                          # из папки репозитория
# или установить:
py -m pip install .
megallama serve
```

Готовый ярлык для cmd — `scripts\megallama.cmd doctor`.

### 🐳 Docker

```sh
docker build -t megallama .
docker run -d --name megallama -p 11435:11435 -v megallama-data:/data megallama
curl http://127.0.0.1:11435/health
```

Чтобы из контейнера видеть Ollama/llama.cpp на хосте, добавьте
`--add-host=host.docker.internal:host-gateway` и укажите в конфиге
`backends.ollama.url = "http://host.docker.internal:11434/v1"`.

### Без установки

```sh
git clone https://github.com/namiq5/megallama.git
cd megallama
python3 -m megallama doctor
python3 -m megallama run auto "Привет!"
```

---

## Подключение моделей

MegaLlama сам находит доступные источники. Проверьте состояние:

```sh
megallama doctor      # что уже работает и чего не хватает
megallama models      # алиасы, локальные и облачные модели
```

### 1. Локально (бесплатно, офлайн)

| Движок | Как включить | Что важно |
|---|---|---|
| **Ollama** | `ollama serve` + `ollama pull qwen2.5-coder` | MegaLlama обнаружит модели на `127.0.0.1:11434` автоматически |
| **llama.cpp** | Скачать `llama-server`, затем `megallama pull …` → `local_llama.model` → `megallama serve --with-llama` | MegaLlama сам поднимет сервер на `127.0.0.1:8080` |
| **LM Studio** | Включить Local Server на порту 1234 | Обнаружится автоматически |

Правило подключения любая-другая-локальная-служба: если она даёт OpenAI-совместимый `/v1`, достаточно прописать адрес в `config.json` → `backends.<id>.url`.

### 2. Бесплатные облачные (нужен только ключ)

```sh
megallama key set openrouter sk-or-...   # ★ модели :free — 5+ штук в каталоге
megallama key set gemini AIza...         # gemini-2.0-flash, gemini-2.5-flash
megallama key set groq gsk_...           # очень быстрые llama-3.x
```

После этого `megallama run free "…"` или `auto` начнут отвечать настоящими моделями.
Ключи хранятся в `~/.megallama/config.json` (права `600`) и/или читаются из переменных окружения.

### 3. Платные (по желанию)

```sh
megallama key set openai sk-...
megallama key set anthropic sk-ant-...
megallama key set deepseek sk-...
megallama key set mistral ...
```

Переменные окружения тоже работают: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
`GEMINI_API_KEY` (или `GOOGLE_API_KEY`), `GROQ_API_KEY`, `OPENROUTER_API_KEY`,
`DEEPSEEK_API_KEY`, `MISTRAL_API_KEY`.

---

## Алиасы моделей

Один и тот же запрос с разными алиасами работает без изменения кода.

| Алиас | Для чего | Кого выбирает (по порядку доступности) |
|---|---|---|
| `auto` | Умный автоподбор под задачу | определяет тип задачи и берёт подходящий алиас |
| `fast` | Быстрые ответы | локальные → Groq 8B → Gemini Flash → free OpenRouter → GPT-4.1-mini → … |
| `smart` | Максимальное качество | локальные → Claude Sonnet 4 → GPT-4.1 → Gemini 2.5 Pro → DeepSeek → … |
| `code` | Код и отладка | локальные → Codestral → DeepSeek → GPT-4.1 → Claude → Qwen3 → free Qwen-Coder → … |
| `reasoning` | Математика, логика | локальные → DeepSeek Reasoner → o4-mini → o3 → Claude → Gemini Pro → free R1 |
| `vision` | Картинки | локальные → Gemini 2.5 Flash → GPT-4o/4.1 → Claude → free Gemma 3 |
| `long` | Большой контекст | локальные → Gemini 2.5 Pro → GPT-4.1 → Claude → free Llama 70B → … |
| `free` | Только бесплатное | локальные → все `:free` OpenRouter → Groq small → Gemini Flash |
| `local` | Только на устройстве | llama.cpp → Ollama → LM Studio |
| `rag` | Ответ по вашим документам | поиск по базе + `auto`-выбор модели |
| `demo` | Офлайн-проверка | встроенный `megallama-tiny` (не LLM) |

Определение задачи для `auto`: картинка → `vision`; признаки кода → `code`;
признаки рассуждений → `reasoning`; очень длинный текст → `long`; иначе `fast`.
Можно указать и явно: `provider:model` (например `ollama:llama3.2`,
`openrouter:deepseek/deepseek-r1:free`) или ID из каталога (`gpt-4.1`).

Если ни одна модель не доступна, срабатывает `auto → demo`, чтобы сервер всё равно отвечал (отключается `router.allow_demo_fallback: false`).

---

## Командная строка

| Команда | Что делает |
|---|---|
| `megallama serve` | Запустить сервер и веб-интерфейс (`--host 0.0.0.0` для LAN, `--port`, `--api-key`, `--no-cache`, `--with-llama`) |
| `megallama run [модель] [вопрос]` | Спросить модель; без вопроса — интерактивный чат (`/model`, `/clear`, `/exit`) |
| `megallama models [-s фильтр] [--json]` | Показать алиасы, модели, провайдеров и что доступно |
| `megallama pull hf.co/owner/repo[:КВАНТ]` | Скачать GGUF с Hugging Face в `~/.megallama/models` |
| `megallama docs add/list/rm/search/ask` | RAG: документы и вопросы по ним |
| `megallama key set/list/rm` | API-ключи провайдеров (маскируются в выводе) |
| `megallama doctor` | Проверка Python, папок, провайдеров, ключей, llama-server |
| `megallama bench [--model demo]` | Замерить скорость ответа (ток/с, время первого токена) |
| `megallama config show/path/init` | Конфигурация (ключи маскируются) |

Примеры:

```sh
megallama run auto "Объясни квантовую запутанность простыми словами"
megallama run code "Отрефактори этот Python-код: ..."
megallama run demo "Сколько будет 17*3?"
megallama bench --model demo
```

Флаги `serve`:

```
--host 0.0.0.0        слушать все интерфейсы (для доступа с других устройств)
--port 11435          порт
--api-key SECRET      требовать Authorization: Bearer SECRET
--no-cache            отключить кэш ответов
--with-llama          поднять llama-server из config.local_llama перед стартом
```

---

## API

Базовый URL: `http://127.0.0.1:11435`. Полная справка — [docs/API.md](docs/API.md).

### OpenAI SDK (Python)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11435/v1", api_key="megallama")  # любой ключ, если авторизация выключена
resp = client.chat.completions.create(
    model="auto",                        # или "code", "fast", "smart", "rag", …
    messages=[{"role": "user", "content": "Привет! Что ты умеешь?"}],
)
print(resp.choices[0].message.content)

for chunk in client.chat.completions.create(
    model="auto", stream=True,
    messages=[{"role": "user", "content": "Расскажи короткую сказку"}],
):
    print(chunk.choices[0].delta.content or "", end="")
```

### curl

```bash
curl http://127.0.0.1:11435/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "auto",
    "messages": [{"role": "user", "content": "Сколько будет 2+2?"}],
    "rag": false
  }'
```

### Ollama-клиенты

Замените адрес Ollama на `http://127.0.0.1:11435`:

```bash
curl http://127.0.0.1:11435/api/chat \
  -d '{"model":"auto","stream":false,"messages":[{"role":"user","content":"Привет"}]}'
curl http://127.0.0.1:11435/api/tags
```

Что ещё есть: `/v1/models`, `/v1/completions`, `/v1/embeddings`, `/api/generate`,
`/api/show`, `/health`, `/v1/stats`, `/metrics`, `/v1/documents`, `/v1/search`.
В ответах есть поле `x_megallama` с реально выбранным провайдером, моделью,
фолбэками и найденными источниками RAG; в потоковых — заголовки
`X-MegaLlama-Target`, `X-MegaLlama-Cache`.

---

## RAG: ответы по вашим документам

```sh
megallama docs add заметки.md          # .txt, .md, .csv, .json, код и любой текст
megallama docs list
megallama docs search "квантовая запутанность"
megallama docs ask "Что такое квантовая запутанность?"
```

В веб-интерфейсе: боковая панель → «Загрузить файл» или «Вставить текст вручную» → включить тумблер «Отвечать по документам (RAG)».

Через API: `POST /v1/documents` и затем запрос с `"rag": true` (или `model: "rag"`).
Ответ будет содержать ссылки на источники `[1]`, `[2]`, а в `x_megallama.rag` — список использованных документов.

Эмбеддинги считаются **локально** (хэширование слов и биграмм, 384 измерения, SQLite-хранилище): быстро, без сети и зависимостей. Для ключевых слов и терминов поиск работает хорошо; для чисто смысловых переформулировок качество ниже, чем у нейросетевых эмбеддингов — это осознанный компромисс ради нулевых зависимостей.

---

## Веб-интерфейс

![Веб-интерфейс MegaLlama](docs/screenshot.jpg)

* Чат с потоковым выводом, Markdown и кнопкой «копировать».
* Выбор модели: алиасы, встроенные, локальные и облачные (с пометкой «нет ключа»).
* Тумблер RAG и управление документами.
* Статус провайдеров, статистика сервера, настройки адреса сервера и API-ключа.
* Тёмная/светлая тема (следует системной), адаптивность, PWA-манифест.
* Всё в одном HTML-файле, без CDN и внешних ресурсов.

---

## Конфигурация

Файл: `~/.megallama/config.json` (или `$MEGALLAMA_HOME/config.json`).
Создать заготовку: `megallama config init`.

```json
{
  "host": "127.0.0.1",
  "port": 11435,
  "server": {
    "api_key": "",
    "cors": true,
    "log_requests": true,
    "max_body_mb": 32
  },
  "cache": {
    "enabled": true,
    "ttl_seconds": 3600,
    "max_entries": 256
  },
  "router": {
    "local_first": true,
    "allow_demo_fallback": true
  },
  "rag": {
    "chunk_chars": 1200,
    "overlap_chars": 150,
    "top_k": 4,
    "max_context_chars": 6000
  },
  "backends": {
    "llamacpp": {"url": "http://127.0.0.1:8080/v1"},
    "ollama": {"url": "http://127.0.0.1:11434/v1"},
    "lmstudio": {"url": "http://127.0.0.1:1234/v1"},
    "openai": {"url": "https://api.openai.com/v1", "key_env": "OPENAI_API_KEY"},
    "anthropic": {"url": "https://api.anthropic.com/v1", "key_env": "ANTHROPIC_API_KEY"},
    "gemini": {"url": "https://generativelanguage.googleapis.com/v1beta", "key_env": "GEMINI_API_KEY"},
    "groq": {"url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY"},
    "openrouter": {"url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY"},
    "deepseek": {"url": "https://api.deepseek.com/v1", "key_env": "DEEPSEEK_API_KEY"},
    "mistral": {"url": "https://api.mistral.ai/v1", "key_env": "MISTRAL_API_KEY"}
  },
  "keys": {},
  "local_llama": {
    "binary": "llama-server",
    "model": "",
    "port": 8080,
    "ctx": 4096,
    "gpu_layers": 0,
    "threads": 0
  }
}
```

Переменные окружения (имеют приоритет): `MEGALLAMA_HOME`, `MEGALLAMA_HOST`,
`MEGALLAMA_PORT`, `MEGALLAMA_API_KEY`, `MEGALLAMA_NO_CACHE`, а также ключи
провайдеров из таблицы выше.

Данные лежат в `~/.megallama/`: `config.json`, `rag.db` (документы RAG),
`models/` (скачанные GGUF).

---

## Архитектура

```
        OpenAI SDK / curl / Open WebUI / веб-интерфейс / Android WebView
                                  │
                    ┌─────────────▼──────────────┐
                    │  HTTP: server.py (stdlib)  │
                    │  /v1/*  /api/*  /  /health │
                    │  auth · CORS · SSE · NDJSON│
                    └───────┬────────────┬───────┘
                            │            │
                  ┌─────────▼─────┐  ┌───▼────────────┐
                  │  RAG rag.py   │  │  cache.py      │
                  │  SQLite +     │  │  LRU + TTL     │
                  │  эмбеддинги   │  └───┬────────────┘
                  └─────────┬─────┘      │
                            └────┬───────┘
                       ┌─────────▼──────────┐
                       │  router.py         │
                       │  алиасы · auto ·   │
                       │  фолбэк цепочкой   │
                       └─────────┬──────────┘
                                 │
     ┌────────────┬──────────────┼───────────────┬──────────────┐
     ▼            ▼              ▼               ▼              ▼
llama.cpp     Ollama         LM Studio       OpenAI-совмес.   Anthropic
(openai_compat)  …           …              Groq/OpenRouter  Gemini
                                              DeepSeek/Mistral   │
     └────────────┴──────────────┴───────────────┴──────────────┴──► demo.py
```

| Модуль | Ответственность |
|---|---|
| `megallama/server.py` | HTTP-сервер (ThreadingHTTPServer), маршруты OpenAI/Ollama, статика, метрики |
| `megallama/router.py` | Алиасы, авто-выбор по типу задачи, обнаружение локальных моделей, фолбэк |
| `megallama/catalog.py` | Провайдеры, облачный каталог моделей, алиасы |
| `megallama/backends/` | `openai_compat.py`, `anthropic.py`, `gemini.py`, `demo.py`, базовый класс |
| `megallama/rag.py` | Чанкинг, локальные эмбеддинги, SQLite, поиск, дополнение контекста |
| `megallama/cache.py` | LRU-кэш с TTL |
| `megallama/config.py` | Загрузка/сохранение конфига, ключи, окружение |
| `megallama/cli.py` | Команды `serve`, `run`, `models`, `pull`, `docs`, `key`, `doctor`, `bench` |
| `megallama/static/` | Веб-интерфейс (HTML/CSS/JS), PWA-манифест, иконка |
| `megallama/util.py` | HTTP-клиент с ошибками, SSE-парсер, токены, цветной вывод |

---

## Тестирование

```sh
python3 -m unittest discover -s tests -v
```

33 теста: RAG (чанкинг, эмбеддинги, хранилище, поиск), бэкенды (демо, перевод
Anthropic/Gemini, очистка payload), кэш, роутер (интенты, фолбэк, ошибки),
живой HTTP-сервер (OpenAI и Ollama эндпоинты, SSE и NDJSON-стриминг, кэш,
RAG-поток, метрики, CORS, HTML), авторизация по API-ключу и CLI-smoke-тесты.
Внешние сети не нужны — используется встроенный demo-движок.

CI (GitHub Actions) прогоняет тесты на Linux, macOS и Windows с Python 3.9, 3.11,
3.13 и отдельно собирает Docker-образ. Готовый workflow лежит в
[`scripts/ci.yml`](scripts/ci.yml): чтобы активировать его в этом репозитории,
скопируйте файл в `.github/workflows/ci.yml` и запушьте токеном со scope
`workflow`.

---

## Ограничения и честность

* **Встроенный `megallama-tiny` — не языковая модель.** Это офлайн-заглушка для
  проверки работы сервера и интерфейса. Не ждите от неё содержательных ответов.
* **Эмбеддинги RAG — лексические (хэширование).** Хорошо ищут по совпадению слов,
  хуже понимают перефразировки. Нейросетевые эмбеддинги — в планах.
* **`megallama pull` только скачивает файл.** Запуск GGUF требует установленного
  `llama-server` (llama.cpp) — на Termux это `pkg install llama.cpp`, на ПК — сборка/релиз с GitHub.
* **`/api/pull` не реализован** (отвечает `501`): модели качаются командой CLI.
* **Каталог облачных моделей — статический список.** Провайдеры меняют имена
  моделей; если модель недоступна, вы получите понятную ошибку, а `auto` переключится на другую.
* **Трансляция инструментов (tools) в Anthropic/Gemini** не реализована: параметры
  пробрасываются только в OpenAI-совместимые провайдеры.
* **На Android** большой локальный модели нужны подходящий RAM и запас места;
  без Termux/llama.cpp телефон может работать только как клиент к серверу на ПК.

---

## Планы

- [ ] Нейросетевые эмбеддинги (или опциональный провайдер) для RAG
- [ ] Трансляция вызова инструментов (tools) в Anthropic/Gemini
- [ ] PDF/DOCX и OCR для RAG
- [ ] Менеджер локальных моделей с авто-квантизацией и контролем RAM
- [ ] Готовое Android-приложение-обёртка (APK) для веб-интерфейса
- [ ] Несколько пользовательских API-ключей и лимиты запросов
- [ ] Бенчмарк-набор и сравнение моделей

Идеи и багрепорты — в [Issues](https://github.com/namiq5/megallama/issues).

---

## English (short summary)

**MegaLlama** is a zero-dependency Python AI server — "Ollama, but stronger". It exposes an
OpenAI-compatible and an Ollama-compatible API, routes `auto` / `fast` / `smart` / `code` /
`reasoning` / `vision` / `long` / `free` / `local` / `rag` aliases to the best available model
(local llama.cpp/Ollama/LM Studio first, then free cloud models, then paid ones), falls back
across providers on failure, caches responses, ships a built-in web chat UI with RAG over your
documents, and runs on Android (Termux), Linux, macOS, Windows and Docker.

```sh
# Linux/macOS
curl -fsSL https://raw.githubusercontent.com/namiq5/megallama/main/scripts/install.sh | bash
megallama key set openrouter <key>   # optional: free models
megallama serve                      # http://127.0.0.1:11435  (UI + API)
megallama run auto "hello"
```

Honest note: the built-in `megallama-tiny` engine is an offline demo for testing, **not** a real
LLM — connect Ollama/llama.cpp or add a cloud API key for real answers. Full API docs:
[docs/API.md](docs/API.md).

---

## Лицензия

MIT © [namiq5](https://github.com/namiq5). Подробнее — [LICENSE](LICENSE).
