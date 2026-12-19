.PHONY: install run debug clean lint

ARGS ?= --help

install:
	uv sync

run:
	uv run python -m src $(ARGS)

debug:
	uv run python -m pdb -m src $(ARGS)

clean:
	uv run python -c "from pathlib import Path; import shutil; [shutil.rmtree(p) for p in Path('src').rglob('__pycache__')]; [shutil.rmtree(p, ignore_errors=True) for p in ['__pycache__', '.mypy_cache']]"

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

