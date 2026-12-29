# `make check` runs every check CI runs, in the same order. It needs uv, but no GPU and no Pearl build.
RUN := results/2026-12-15-h100-nvl
BIN := .venv-check/bin

export PYTHONPATH := harness/src

.PHONY: check lint test results docs

check: lint test results

.venv-check: harness/requirements-check.txt
	uv venv --quiet --clear --python 3.12 $@
	uv pip install --quiet --python $@ --torch-backend cpu -r $<
	touch $@

lint: .venv-check
	$(BIN)/ruff check harness
	$(BIN)/ruff format --check harness

test: .venv-check
	$(BIN)/python -m pytest harness/tests -q -m "not gpu"

# The committed run is valid, and its summaries are exactly what its samples produce.
results: .venv-check
	$(BIN)/python -m pouw_bench validate --run $(RUN)
	$(BIN)/python -m pouw_bench report --run $(RUN)
	git diff --exit-code -- $(RUN)

# The site. It needs Node 24 and pnpm, and reads its numbers from $(RUN).
docs:
	cd website && pnpm install --frozen-lockfile && pnpm test && pnpm build
