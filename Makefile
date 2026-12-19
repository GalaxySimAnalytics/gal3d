# ── Guards ──────────────────────────────────────────────────────────────────
UV := $(shell command -v uv 2>/dev/null)

TOOLS_RUN = uv run --no-sync python

.PHONY: setup test test-fast lint format typecheck check-stubs \
        clean clean-all stubs build check rebuild-pyx rebuild-ext

# ── Development setup / editable dev install (run once after clone) ───────
# Creates .venv, syncs dev/test/optimizer dependencies, and installs gal3d
# into the environment in editable mode. If you change .pyx/.pxi/.c/.cpp files,
# run `make rebuild-ext` to rebuild native extensions.
setup:
	@[ -n "$(UV)" ] || { \
		echo "Error: uv not found."; \
		echo "Install: curl -LsSf https://astral.sh/uv/install.sh | sh"; \
		exit 1; \
	}
	uv sync --locked --extra dev --extra tests --extra optimizer
	uv run --no-sync pre-commit install
	@echo "✓ Dev environment ready. Run 'make test' to verify."
	@echo "Note: If you change .pyx/.pxi/.c/.cpp files, run 'make rebuild-ext' to rebuild native extensions."

# ── Code quality ────────────────────────────────────────────────────────────
lint:
	uv run --no-sync ruff check --no-fix src/gal3d/
	uv run --no-sync ruff format --check src/gal3d/

format:
	uv run --no-sync ruff format src/gal3d/

typecheck:
	$(TOOLS_RUN) .tools/check_types.py

check-stubs:
	$(TOOLS_RUN) .tools/generate_plugin_stubs.py --check

check: lint typecheck check-stubs  ## Run all static checks

# ── Testing ─────────────────────────────────────────────────────────────────
test:
	uv run --no-sync pytest tests/ --cov=gal3d --cov-report=term-missing

test-fast:
	uv run --no-sync pytest tests/ -x -q   ## Stop on first failure

# ── Build ────────────────────────────────────────────────────────────────────
build:
	uv build

# ── Native extension rebuild ────────────────────────────────────────────────
rebuild-pyx: clean      ## Rebuild after changing .pyx files
	uv pip install -e . --no-deps --force-reinstall

rebuild-ext: clean-all  ## Rebuild after changing .pyx/.pxi/.c/.cpp files
	uv pip install -e . --no-deps --force-reinstall

# ── Dev tools (.tools/) ──────────────────────────────────────────────────────
stubs:          ## Regenerate plugin type stubs
	$(TOOLS_RUN) .tools/generate_plugin_stubs.py

clean:          ## Remove artifacts for modified .pyx files only (incremental)
	$(TOOLS_RUN) .tools/clean_build_artifacts.py

clean-all:      ## Remove ALL Cython build artifacts (full rebuild)
	$(TOOLS_RUN) .tools/clean_build_artifacts.py --all
	rm -rf build/ dist/ src/*.egg-info/