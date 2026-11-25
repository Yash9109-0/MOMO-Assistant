#!/usr/bin/env bash
set -euo pipefail

export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
ruff check .
pytest --cov=screenpilot --cov-report=term-missing
