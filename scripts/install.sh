#!/usr/bin/env bash
# MegaLlama — установка на Linux / macOS (и в любом окружении с bash + python3).
#   curl -fsSL https://raw.githubusercontent.com/namiq5/megallama/main/scripts/install.sh | bash
set -euo pipefail

REPO="https://github.com/namiq5/megallama.git"
DEFAULT_DIR="${MEGALLAMA_INSTALL_DIR:-$HOME/.local/share/megallama}"

say() { printf '\033[1;36m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m!\033[0m %s\n' "$*" >&2; }

if ! command -v python3 >/dev/null 2>&1; then
  echo "ОШИБКА: нужен python3 (версия 3.9+). Установите его и повторите." >&2
  exit 1
fi

PY_OK=$(python3 - <<'PY'
import sys
print("1" if sys.version_info >= (3, 9) else "0")
PY
)
if [ "$PY_OK" != "1" ]; then
  echo "ОШИБКА: нужен Python 3.9 или новее (сейчас $(python3 --version 2>&1))." >&2
  exit 1
fi

# 1. Получаем исходники
if [ -f "./megallama/__init__.py" ] && [ -f "./pyproject.toml" ]; then
  SRC_DIR="$(pwd)"
  say "Использую текущую папку: $SRC_DIR"
elif [ -d "$DEFAULT_DIR/megallama/megallama" ]; then
  SRC_DIR="$DEFAULT_DIR"
  say "MegaLlama уже скачан: $SRC_DIR"
else
  say "Клонирую MegaLlama в $DEFAULT_DIR…"
  if ! command -v git >/dev/null 2>&1; then
    echo "ОШИБКА: git не найден. Установите git или скачайте архив репозитория вручную." >&2
    exit 1
  fi
  mkdir -p "$(dirname "$DEFAULT_DIR")"
  git clone --depth 1 "$REPO" "$DEFAULT_DIR"
  SRC_DIR="$DEFAULT_DIR"
fi

# 2. Устанавливаем. Предпочитаем pip install --user (даёт команду megallama),
#    но если окружение защищено (PEP 668) — просто создаём запускаемый скрипт.
INSTALLED=0
if command -v python3 >/dev/null 2>&1; then
  if python3 -m pip --version >/dev/null 2>&1; then
    say "Ставлю пакет через pip (--user)…"
    if python3 -m pip install --user --upgrade "$SRC_DIR" >/dev/null 2>&1; then
      INSTALLED=1
    else
      warn "pip install не удался — создаю простой скрипт запуска (пакету нужен только python3)."
    fi
  fi
fi

BIN_DIR="$HOME/.local/bin"
mkdir -p "$BIN_DIR"
if [ "$INSTALLED" = "0" ]; then
  cat > "$BIN_DIR/megallama" <<EOF
#!/usr/bin/env bash
PYTHONPATH="$SRC_DIR\${PYTHONPATH:+:\$PYTHONPATH}" exec python3 -m megallama "\$@"
EOF
  chmod +x "$BIN_DIR/megallama"
  say "Создан скрипт: $BIN_DIR/megallama"
fi

# 3. Проверка PATH
case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *)
    warn "Папка $BIN_DIR не в PATH. Добавьте в ~/.bashrc или ~/.zshrc:"
    echo "    export PATH=\"\$HOME/.local/bin:\$PATH\""
    ;;
esac

echo
say "Установка завершена."
echo
echo "Дальше:"
echo "  megallama doctor                      # проверить окружение"
echo "  megallama key set openrouter <ключ>   # бесплатные модели (необязательно)"
echo "  megallama serve                       # сервер + веб-интерфейс: http://127.0.0.1:11435"
echo "  megallama run auto \"привет\"           # спросить из терминала"
echo
echo "Без ключей и без интернета уже работает встроенный demo-движок:"
echo "  megallama run demo \"Сколько будет 2+2?\""
