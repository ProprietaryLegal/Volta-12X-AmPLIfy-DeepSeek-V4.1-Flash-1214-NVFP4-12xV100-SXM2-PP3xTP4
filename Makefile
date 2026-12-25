# CPU-only checks of the published tree.
.PHONY: test check
# pytest is in the Python environment that scripts/build.sh makes.
PY ?= $(firstword $(wildcard build/venv/bin/python) python3.12)
test:
	$(PY) -m pytest -q tests --ignore=tests/models -p no:cacheprovider
check:
	bash tools/check_data_boundary.sh --tree HEAD
