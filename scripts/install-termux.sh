#!/data/data/com.termux/files/usr/bin/sh
# MegaLlama — установка на Android (Termux), без root и без pip-зависимостей.
# Запуск (из Termux):
#   curl -fsSL https://raw.githubusercontent.com/namiq5/megallama/main/scripts/install-termux.sh | sh
set -e

REPO="https://github.com/namiq5/megallama.git"
DIR="$HOME/megallama"

echo "==> MegaLlama: установка для Termux"

if ! command -v python3 >/dev/null 2>&1; then
  echo "==> Ставлю Python (pkg install python)…"
  pkg update -y >/dev/null 2>&1 || true
  pkg install -y python >/dev/null
fi

if command -v git >/dev/null 2>&1 && [ ! -d "$DIR/.git" ]; then
  echo "==> Клонирую репозиторий в $DIR…"
  git clone --depth 1 "$REPO" "$DIR" || true
elif [ ! -d "$DIR" ]; then
  echo "==> git не найден — ставлю git…"
  pkg update -y >/dev/null 2>&1 || true
  pkg install -y git >/dev/null
  git clone --depth 1 "$REPO" "$DIR"
fi

if [ ! -d "$DIR/megallama" ]; then
  echo "ОШИБКА: не удалось получить исходники MegaLlama в $DIR" >&2
  echo "Скачайте вручную: git clone $REPO $DIR" >&2
  exit 1
fi

BIN_DIR="${PREFIX:-/data/data/com.termux/files/usr}/bin"
mkdir -p "$BIN_DIR"

cat > "$BIN_DIR/megallama" <<EOF
#!/data/data/com.termux/files/usr/bin/sh
PYTHONPATH="$DIR\${PYTHONPATH:+:\$PYTHONPATH}" exec python3 -m megallama "\$@"
EOF
chmod +x "$BIN_DIR/megallama"

cat > "$BIN_DIR/megallama-start" <<EOF
#!/data/data/com.termux/files/usr/bin/sh
# Запустить MegaLlama и открыть веб-интерфейс в браузере
PYTHONPATH="$DIR\${PYTHONPATH:+:\$PYTHONPATH}" exec python3 -m megallama serve --host 127.0.0.1 --port 11435 "\$@"
EOF
chmod +x "$BIN_DIR/megallama-start"

echo
echo "✓ Готово! Установлено в $DIR"
echo
echo "Команды:"
echo "  megallama models          — список моделей и провайдеров"
echo "  megallama doctor          — проверка окружения и ключей"
echo "  megallama key set openrouter <ключ> — подключить бесплатные модели"
echo "  megallama serve           — сервер + веб-интерфейс на http://127.0.0.1:11435"
echo
echo "Сразу проверьте без ключей:"
echo "  megallama run demo \"Сколько будет 2+2?\""
echo "  megallama serve           # затем откройте http://127.0.0.1:11435 в браузере"
echo
echo "Локальные модели (опционально):"
echo "  pkg install llama.cpp     # или установите Ollama"
echo "  megallama pull hf.co/bartowski/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M"
