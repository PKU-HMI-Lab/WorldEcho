.PHONY: help clean check autoformat
.DEFAULT: help

help:
	@echo "make clean"
	@echo "    Remove all temporary pyc/pycache files"
	@echo "make check"
	@echo "    Run code style and linting (black, ruff) *without* changing files!"
	@echo "make autoformat"
	@echo "    Format project Python sources with Black."

clean:
	find starVLA examples scripts -type f -name '*.pyc' -delete
	find starVLA examples scripts -type d -name '__pycache__' -empty -delete

check:
	uv run --frozen --extra dev black --check starVLA examples scripts
	uv run --frozen --extra dev ruff check starVLA examples scripts

autoformat:
	uv run --frozen --extra dev black starVLA examples scripts
