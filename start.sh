#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if [ ! -f .venv/installed.txt ]; then
  echo "First-time setup. This downloads about 3 GB and only happens once."
  python3 -m venv .venv
  .venv/bin/python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132
  .venv/bin/python -m pip install -r requirements.txt
  touch .venv/installed.txt
fi
exec .venv/bin/python app.py
