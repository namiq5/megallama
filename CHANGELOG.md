# Changelog

Все значимые изменения проекта MegaLlama.

## [1.0.0] — 2025

Первый публичный релиз.

### Добавлено

- **OpenAI-совместимый API**: `/v1/chat/completions` (SSE-стриминг, кэш),
  `/v1/completions`, `/v1/models`, `/v1/embeddings`, `/v1/stats`, `/v1/documents`,
  `/v1/search`, `/v1/cache/clear`.
- **Ollama-совместимый API**: `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`,
  `/api/version`, `/api/ps` (NDJSON-стриминг).
- **Мультимодельный роутер**: алиасы `auto`, `fast`, `smart`, `code`, `reasoning`,
  `vision`, `long`, `free`, `local`, `rag`, `demo`; определение типа задачи для `auto`;
  цепочка фолбэков между бэкендами; автоматическое обнаружение Ollama, llama.cpp,
  LM Studio; явный выбор `provider:model`.
- **Бэкенды**: OpenAI-совместимые (llama.cpp, Ollama, LM Studio, OpenAI, Groq,
  OpenRouter, DeepSeek, Mistral), Anthropic (с переводом сообщений и потоковых
  событий), Google Gemini (generateContent и streamGenerateContent), встроенный
  офлайн-демо-движок `megallama-tiny`.
- **Каталог моделей**: 27 облачных моделей с тегами и контекстом, 5 бесплатных
  моделей OpenRouter.
- **RAG**: чанкинг текста, локальные хэшированные эмбеддинги (384 измерения),
  SQLite-хранилище, поиск с диверсификацией по документам, добавление контекста
  в system-сообщение, API документов, CLI (`docs add/list/rm/search/ask`).
- **Кэш ответов**: LRU + TTL, ключ по нормализованному запросу, воспроизведение
  потоковых ответов из кэша, заголовок `X-MegaLlama-Cache`.
- **Веб-интерфейс**: чат с потоковым выводом и Markdown, выбор моделей,
  тумблер RAG, загрузка документов, статус провайдеров, статистика, настройки
  сервера/ключа, тёмная и светлая темы, адаптивность, PWA-манифест и иконка.
- **CLI**: `serve`, `run` (REPL и одиночный запрос), `models`, `pull` (GGUF с
  Hugging Face), `docs`, `key`, `doctor`, `bench`, `config`.
- **Наблюдаемость**: `/health`, `/v1/stats`, `/metrics` в формате Prometheus.
- **Безопасность**: опциональная авторизация Bearer/X-API-Key, хранение ключей
  в файле с правами 600, маскирование в выводе, ограничение размера тела запроса.
- **Кроссплатформенность**: Android (Termux), Linux, macOS, Windows, Docker;
  скрипты установки, Dockerfile, CI для трёх ОС и трёх версий Python.
- **Тесты**: 33 юнит- и интеграционных теста без внешних зависимостей и сети.
