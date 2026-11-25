# Contributing to ScreenPilot

Thank you for contributing to ScreenPilot!

## Development Setup

```bash
git clone <your-fork-url>
cd MOMO
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

## Running Tests & Linter

```bash
# Quick shortcut (Linux/macOS)
bash scripts/test.sh

# Or directly
QT_QPA_PLATFORM=offscreen pytest -v --cov=screenpilot --cov-report=term-missing
ruff check .
```

## Coding Standards

- Python **3.11+** with full type hints and concise docstrings on public functions/classes.
- Keep subsystems (`screen`, `control`, `llm`, `voice`, `core`, `ui`) decoupled behind clear interfaces so unit tests can mock hardware and network calls.
- Never commit secrets (`.env`, API keys) or runtime logs (`runs/`, `logs/`).
- Update `PROGRESS.md` when completing major features or fixes.
