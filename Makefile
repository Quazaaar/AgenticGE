.PHONY: prepare-data train-tokenizer test test-verbose lint format stats help

prepare-data: ## Parse and clean training data into corpus.txt
	@mkdir -p data/processed
	uv run python -c "\
	from src.data.parse import parse_file; \
	from src.data.clean import clean_messages, write_corpus; \
	import glob; \
	files = sorted(glob.glob('training_data/*.txt')); \
	msgs = []; \
	[msgs.extend(parse_file(f)) for f in files]; \
	cleaned = clean_messages(msgs); \
	write_corpus(cleaned, 'data/processed/corpus.txt', 'data/processed/manifest.json'); \
	print(f'Parsed {len(msgs)} raw messages from {len(files)} files'); \
	print(f'Wrote {len(cleaned)} clean messages to data/processed/corpus.txt')"

stats: ## Print corpus statistics
	@uv run python -c "\
	from src.data.parse import parse_file; \
	from src.data.clean import clean_messages, get_unique_speakers; \
	import glob, os; \
	files = sorted(glob.glob('training_data/*.txt')); \
	msgs = []; \
	[msgs.extend(parse_file(f)) for f in files]; \
	cleaned = clean_messages(msgs); \
	speakers = get_unique_speakers(cleaned); \
	corpus_size = os.path.getsize('data/processed/corpus.txt') if os.path.exists('data/processed/corpus.txt') else 0; \
	print(f'Raw messages: {len(msgs)}'); \
	print(f'Clean messages: {len(cleaned)}'); \
	print(f'Unique speakers: {len(speakers)}'); \
	print(f'Speakers: {speakers}'); \
	print(f'Corpus size: {corpus_size:,} bytes')"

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
