.PHONY: prepare-data train-tokenizer train generate bot test test-verbose lint format stats deploy deploy-download help

prepare-data: ## Run full data pipeline: parse, clean, tokenize, encode, split
	@mkdir -p data/processed
	uv run python -m src.data.prepare

stats: ## Print corpus statistics from stats.json
	@uv run python -c "import json; d=json.load(open('data/processed/stats.json')); [print(f'{k}: {v}') for k,v in d.items() if k != 'speakers']"

train-tokenizer: ## Train BPE tokenizer on corpus (Plan 02)
	uv run python -m src.data.tokenizer

train: ## Train GPT model on preprocessed data
	uv run python scripts/train.py

generate: ## Generate text samples from trained model
	uv run python scripts/generate.py

bot: ## Run Discord bot
	uv run python scripts/run_bot.py

test: ## Run tests (stop on first failure)
	uv run pytest tests/ -x -q

test-verbose: ## Run tests with verbose output
	uv run pytest tests/ -v

lint: ## Lint source and test files
	uv run ruff check src/ tests/

format: ## Format source and test files
	uv run ruff format src/ tests/

deploy: ## Deploy/update bot on VPS (run on server)
	bash scripts/deploy.sh

deploy-download: ## Force re-download model from R2 and deploy
	bash scripts/deploy.sh --force-download

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'
