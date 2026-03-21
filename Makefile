.PHONY: prepare-data train-tokenizer test test-verbose lint format help

prepare-data: ## Parse and clean training data into corpus.txt
	uv run python -m src.data.parse

train-tokenizer: ## Train BPE tokenizer on corpus (Plan 02)
	uv run python -m src.data.tokenizer

test: ## Run tests (stop on first failure)
	uv run pytest tests/ -x -q

test-verbose: ## Run tests with verbose output
	uv run pytest tests/ -v

lint: ## Lint source and test files
	uv run ruff check src/ tests/

format: ## Format source and test files
	uv run ruff format src/ tests/

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'
