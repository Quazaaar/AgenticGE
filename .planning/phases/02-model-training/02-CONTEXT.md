# Phase 2: Model Training - Context

**Gathered:** 2026-03-21
**Status:** Ready for planning

<domain>
## Phase Boundary

Define and train a small transformer model (~10-50M params) from scratch on the Phase 1 preprocessed data. Outputs: a trained checkpoint that generates text recognizably reflecting the friend group's language patterns. Discord bot integration is Phase 3.

</domain>

<decisions>
## Implementation Decisions

### Model architecture
- **D-01:** Follow nanoGPT's `model.py` pattern — ~300 lines of PyTorch, no HuggingFace transformers library. Custom GPT class with configurable layers, heads, embedding dim, and context length.
- **D-02:** Target ~25M parameters (CLAUDE.md sweet spot for ~100k messages). Config: 8 layers, 512 embedding dim, 8 attention heads, 256 context length. This yields ~25M params with the 6,050 vocab.
- **D-03:** Context length of 256 tokens. Discord messages are short (median ~10 tokens). 256 gives enough room for multi-message conversation windows without wasting attention budget.
- **D-04:** Dropout rate 0.2 (CLAUDE.md baseline). Increase to 0.3 if overfitting detected during training.

### Training configuration
- **D-05:** AdamW optimizer with learning rate 6e-4, weight decay 0.1, betas (0.9, 0.95). Standard nanoGPT defaults.
- **D-06:** Learning rate schedule: linear warmup for first 100 steps, then cosine decay to 6e-5 (10% of peak).
- **D-07:** Batch size 64 sequences (context_length=256 tokens each). Use gradient accumulation if GPU memory is insufficient for full batch.
- **D-08:** Mixed precision training: bfloat16 on Ampere+ GPUs, float16 otherwise. Falls back to float32 on CPU.
- **D-09:** Train for 5,000 iterations minimum. With ~970k train tokens and batch of 64*256=16,384 tokens per step, each epoch is ~59 steps. 5,000 iterations = ~85 epochs over the data. Overfitting is expected and acceptable — we want the model to memorize speech patterns, not generalize to new topics.
- **D-10:** Use `torch.compile()` for training speedup when available (PyTorch 2.10+).

### Data loading
- **D-11:** Load train.bin and val.bin as memory-mapped numpy arrays (nanoGPT pattern). Random sampling of context-length windows from the training data each step.
- **D-12:** No data augmentation or shuffling beyond random window sampling. The data is already conversation-structured with special tokens.

### Checkpointing and monitoring
- **D-13:** Evaluate validation loss every 250 steps. Log both train and val loss.
- **D-14:** Save checkpoint every 1,000 steps and at best validation loss. Keep last 2 checkpoints plus best.
- **D-15:** wandb integration optional (gated behind `--wandb` flag). Training runs fine without it — losses printed to stdout.
- **D-16:** Overfitting detection: if val loss increases for 3 consecutive evaluations while train loss decreases, log a warning but do NOT stop — some overfitting is desired for voice memorization. Only stop if val loss exceeds 2x its minimum.

### Text generation (inference/sampling)
- **D-17:** Temperature sampling with configurable temp (default 0.8) and top-k (default 40). These are the inference defaults, not training params.
- **D-18:** Generation stops at `<|end|>` token or max 512 tokens, whichever comes first. Generated output is the text between `<|start|>` and `<|end|>`.
- **D-19:** A `generate.py` script that loads a checkpoint, generates N samples, and prints them. Used for manual quality evaluation during and after training.
- **D-20:** Seed generation with `<|start|>` token (or `<|start|><|user:username|>` for user-specific prompting).

### Claude's Discretion
- Exact model parameter counts (will depend on final config)
- Weight initialization scheme
- Gradient clipping value
- Exact number of training iterations (will tune based on loss curves)
- ONNX export details (optional optimization for Phase 4)
- Specific generate.py CLI interface

</decisions>

<specifics>
## Specific Ideas

- nanoGPT's `model.py` and `train.py` are the reference implementation — follow their structure closely
- With only ~1M tokens total, the model will see the entire corpus many times. This is by design — we want deep memorization of speech patterns, not generalization.
- The 25M param model has ~25x as many parameters as training tokens — heavily overparameterized. This means it will memorize. The diversity check (success criterion 3) ensures it's not just regurgitating exact training sequences.
- Embedding params: 6,050 vocab * 512 dim = 3.1M params for embeddings alone (~12% of 25M budget, well under 30% cap)

</specifics>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Model training requirements
- `.planning/REQUIREMENTS.md` -- MODL-01 through MODL-04 define all model training requirements
- `.planning/ROADMAP.md` -- Phase 2 success criteria (4 items) define what "done" looks like

### Technology decisions
- `CLAUDE.md` -- Architecture Reference section: nanoGPT model configs (10M/25M/50M params)
- `CLAUDE.md` -- Technology Stack: PyTorch 2.10.x, torch.compile(), mixed precision
- `CLAUDE.md` -- Training Infrastructure: Colab T4 / Modal A10G / local GPU / CPU options
- `CLAUDE.md` -- Stack Patterns by Variant: dropout, batch size, gradient accumulation guidance

### Phase 1 outputs (consumed by this phase)
- `data/processed/train.bin` -- 969,763 uint16 token IDs for training
- `data/processed/val.bin` -- 101,684 uint16 token IDs for validation
- `data/processed/tokenizer.json` -- 6,050-vocab BPE tokenizer with special tokens
- `data/processed/stats.json` -- corpus metrics (vocab size, token counts, speaker list)
- `src/data/tokenizer.py` -- `load_tokenizer()` function for inference
- `src/data/prepare.py` -- `encode_conversations()` documents special token semantics

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `src/data/tokenizer.py:load_tokenizer()` — loads the trained tokenizer for decoding generated tokens back to text
- `src/data/prepare.py` — documents special token IDs and conversation structure semantics
- `data/processed/stats.json` — vocab_size (6050), token counts, speaker list for model config
- `Makefile` — established pattern for task targets (`make train`, `make generate`)
- `pyproject.toml` — project config with hatchling build, pytest, ruff

### Established Patterns
- `src/` layout with `__init__.py` files
- TDD approach (tests written first in Phase 1)
- `uv run` for all Python commands
- Integration tests marked with `@pytest.mark.integration`

### Integration Points
- Model must consume `train.bin`/`val.bin` via numpy memmap (nanoGPT pattern)
- Tokenizer loaded via `load_tokenizer("data/processed/tokenizer.json")` for decoding
- Special tokens: `<|start|>` = token 6000, `<|end|>` = 6001, `<|turn|>` = 6002, `<|pad|>` = 6003, `<|unk|>` = 6004, `<|user:*|>` = 6005+ (verify exact IDs from tokenizer.json)
- Trained checkpoint must be loadable by Phase 3 Discord bot for inference

</code_context>

<deferred>
## Deferred Ideas

- Per-user voice generation (conditioning on specific users) -- v2 feature (PUSR-01/02)
- Temperature/top-k as user-adjustable parameters -- v2 feature (GENR-01/02), but generation script defaults are set here
- ONNX export for faster CPU inference -- Phase 4 deployment optimization
- Hyperparameter sweeps with wandb -- not needed for v1, manual tuning sufficient
- Model hot-reload without bot restart -- v2 feature (ADVN-01)

</deferred>

---

*Phase: 02-model-training*
*Context gathered: 2026-03-21*
