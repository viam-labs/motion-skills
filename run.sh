#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PATH:$HOME/.local/bin"
if ! command -v uv >/dev/null; then
  echo "uv not found: installing it to ~/.local/bin" >&2
  # UV_NO_MODIFY_PATH: leave shell profiles alone; the PATH line above finds it
  if command -v curl >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | UV_NO_MODIFY_PATH=1 sh >&2
  else
    wget -qO- https://astral.sh/uv/install.sh | UV_NO_MODIFY_PATH=1 sh >&2
  fi
fi
exec uv run --quiet --no-dev src/main.py "$@"
