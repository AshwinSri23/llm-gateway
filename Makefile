# `make check` is exactly what CI runs: no GPU, no model server. `make gate` (needs the real server) is added with the
# eval suite. PYTHONPATH is cleared so a shell with another Python project's paths (e.g. ROS) can't leak in.
PY ?= .venv/bin/python
RUN = env -u PYTHONPATH $(PY) -m

.PHONY: setup check lint types test lock
setup:
	python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.lock

check: lint types test

lint:
	$(RUN) ruff check .

types:
	$(RUN) mypy

test:
	$(RUN) pytest -q --cov=gateway --cov-report=term-missing:skip-covered

# Re-resolve the locked versions (CI installs from the lock; do this deliberately, then run `make check`).
lock:
	uv pip compile requirements-dev.txt --python-version 3.12 -o requirements-dev.lock
