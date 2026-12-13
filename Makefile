
.PHONY: sync test doc bmark bmark_save bmark_cmp

sync:
	uv sync --all-groups

test:
	TORCH_DISABLE_NATIVE_JIT=1 uv run pytest tests

doc:
	rm -rf doc/source/generated
	uv run sphinx-build -W -b html doc/source doc/build/html

CPUS ?= 1
BMARK = taskset -c 1-$(CPUS) uv run pytest benchmarks --benchmark-sort=fullname

bmark:
	$(BMARK)

bmark_save:
	$(BMARK) --benchmark-save=baseline

bmark_cmp:
	$(BMARK) --benchmark-compare

lint:
	uv run ruff check .
	uv run pyright src

pre-commit:
	uv run pre-commit install
