# MegaLlama в Docker: python -m megallama serve --host 0.0.0.0
# Сборка:  docker build -t megallama .
# Запуск:  docker run -d --name megallama -p 11435:11435 \
#            -v megallama-data:/data \
#            -e OPENROUTER_API_KEY=... \
#            megallama
# Для доступа к Ollama/llama.cpp на хосте: --add-host=host.docker.internal:host-gateway
# и прописать в config.json url "http://host.docker.internal:11434/v1".
FROM python:3.12-slim

LABEL org.opencontainers.image.title="MegaLlama" \
      org.opencontainers.image.description="Как Ollama, но сильнее: мультимодельный AI-сервер" \
      org.opencontainers.image.source="https://github.com/namiq5/megallama" \
      org.opencontainers.image.license="MIT"

WORKDIR /app
COPY megallama ./megallama
COPY pyproject.toml LICENSE README.md ./

RUN python -m compileall -q megallama

ENV MEGALLAMA_HOME=/data \
    PYTHONUNBUFFERED=1
VOLUME ["/data"]
EXPOSE 11435

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:11435/health',timeout=3)" || exit 1

CMD ["python", "-m", "megallama", "serve", "--host", "0.0.0.0", "--port", "11435"]
