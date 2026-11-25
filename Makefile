.PHONY: test lint coverage

test:
	QT_QPA_PLATFORM=offscreen pytest -v

lint:
	ruff check .

coverage:
	QT_QPA_PLATFORM=offscreen pytest --cov=screenpilot --cov-report=term-missing
