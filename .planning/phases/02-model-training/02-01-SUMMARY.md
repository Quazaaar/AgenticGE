---
phase: 02-model-training
plan: 01
subsystem: model
tags: [pytorch, transformer, gpt, nanogpt, generation, attention]

# Dependency graph
requires:
  - phase: 01-data-pipeline
    provides: "tokenizer (vocab_size=6050), train.bin/val.bin, stats.json"
provides:
  - "GPTConfig dataclass with project defaults (8L/512E/8H/256C)"
  - "GPT model class (28.4M params) with CausalSelfAttention, MLP, Block"
  - "generate() function with temperature, top-k, stop-token support"
  - "configure_optimizers() with decay/no-decay param groups"
affects: [02-02-training-loop, 03-discord-bot, 04-deployment]

# Tech tracking
tech-stack:
  added: [torch==2.10.0]
  patterns: [nanoGPT model architecture, pre-LayerNorm transformer, weight tying, Flash Attention via scaled_dot_product_attention]

key-files:
  created:
    - src/model/__init__.py
    - src/model/config.py
    - src/model/gpt.py
    - src/model/generate.py
    - tests/test_model.py
    - tests/test_generate.py
  modified:
    - pyproject.toml

key-decisions:
  - "Weight-tied params excluded from optimizer decay/no-decay categorization to avoid double-counting (lm_head.weight == wte.weight)"
  - "PyTorch installed from default PyPI index (not cu121) for Windows wheel availability"

patterns-established:
  - "nanoGPT model.py pattern: GPTConfig dataclass -> CausalSelfAttention -> MLP -> Block -> GPT"
  - "Weight initialization: Normal(0, 0.02) with residual scaling 1/sqrt(2*n_layer)"
  - "Generation: @torch.no_grad, eval mode, context cropping, temperature/top-k sampling"

requirements-completed: [MODL-01, MODL-04]

# Metrics
duration: 6min
completed: 2026-03-21
---

# Phase 2 Plan 1: GPT Model Architecture Summary

**28.4M-param GPT model (8 layers, 512 embed, 8 heads) with Flash Attention, weight tying, and autoregressive generation with temperature/top-k/stop-token support**

## Performance

- **Duration:** 6 min
- **Started:** 2026-03-21T23:18:22Z
- **Completed:** 2026-03-21T23:24:39Z
- **Tasks:** 2
- **Files modified:** 7

## Accomplishments
- GPT model instantiates with exactly 28,448,768 parameters matching the D-02 target config
- Forward pass produces (batch, seq_len, 6050) logits and cross-entropy loss
- Autoregressive generation stops at end token (6001) or max 512 tokens with temperature/top-k sampling
- Full TDD cycle: 18 tests written first (RED), then implementation (GREEN), all 95 tests pass

## Task Commits

Each task was committed atomically:

1. **Task 1: GPTConfig dataclass and GPT model class** - `bd7cbf4` (test: RED), `6349508` (feat: GREEN)
2. **Task 2: Generation function with stop-token support** - `1268c58` (test: RED), `21bd5a0` (feat: GREEN)

_TDD tasks have two commits each (test -> feat)_

## Files Created/Modified
- `src/model/config.py` - GPTConfig dataclass with project defaults (block_size=256, vocab_size=6050, n_layer=8, n_embd=512, n_head=8, dropout=0.2)
- `src/model/gpt.py` - CausalSelfAttention, MLP, Block, GPT classes following nanoGPT pattern (~230 LOC)
- `src/model/generate.py` - Autoregressive generation with temperature, top-k, stop-token support
- `src/model/__init__.py` - Package exports: GPTConfig, GPT, generate
- `tests/test_model.py` - 11 tests: config defaults, param count, forward shapes, weight init, optimizer config
- `tests/test_generate.py` - 7 tests: extend input, stop token, max tokens, temperature, top-k, context crop, decode
- `pyproject.toml` - Added torch>=2.10.0 dependency

## Decisions Made
- **PyTorch from default PyPI (not cu121 index):** cu121 wheels unavailable for Windows. Default index has torch 2.10.0 with CUDA support via standard wheels.
- **Weight-tied param handling in configure_optimizers:** lm_head.weight shares storage with wte.weight. Named_parameters deduplicates them, so the optimizer param categorization skips params not in named_parameters to avoid assertion failures.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] Fixed configure_optimizers weight-tying assertion**
- **Found during:** Task 1 (GPT model class)
- **Issue:** The nanoGPT configure_optimizers pattern iterates named_modules which visits lm_head.weight separately from wte.weight, but named_parameters deduplicates them (same tensor). The assertion `union_params - param_dict.keys()` had the wrong direction and the categorization double-counted the tied weight.
- **Fix:** Added `if fpn not in param_dict: continue` guard to skip weight-tied aliases. Fixed assertion direction to `param_dict.keys() - union_params`.
- **Files modified:** src/model/gpt.py
- **Verification:** All 11 model tests pass
- **Committed in:** 6349508

---

**Total deviations:** 1 auto-fixed (1 bug)
**Impact on plan:** Essential correctness fix for weight tying. No scope creep.

## Issues Encountered
None beyond the deviation above.

## User Setup Required
None - no external service configuration required.

## Next Phase Readiness
- Model architecture complete; ready for Plan 02 (training loop)
- GPTConfig and GPT importable from `src.model`
- configure_optimizers ready for the training loop's AdamW setup
- generate() function ready for quality evaluation during and after training

## Self-Check: PASSED

All 6 created files verified on disk. All 4 task commits verified in git log.

---
*Phase: 02-model-training*
*Completed: 2026-03-21*
