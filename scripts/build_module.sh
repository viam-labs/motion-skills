#!/usr/bin/env bash
# Assemble module.tar.gz: sources only, run.sh installs the locked dependencies on the machine.
set -euo pipefail
cd "$(dirname "$0")/.."
COPYFILE_DISABLE=1 tar -czf module.tar.gz --exclude __pycache__ \
  meta.json run.sh pyproject.toml uv.lock README.md LICENSE NOTICE docs skills src
