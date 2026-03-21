---
phase: 01-data-pipeline
plan: 02
subsystem: data
tags: [bpe, tokenizer, huggingface-tokenizers, numpy, nanogpt, binary-encoding]

# Dependency graph
requires:
  - phase: 01-data-pipeline/01
    provides: "Cleaned corpus.txt (128k messages), manifest.json with timestamps/speakers"
provides:
  - "Trained BPE tokenizer (6050 vocab) at data/processed/tokenizer.json"
  - "Binary training splits: train.bin (970k tokens) and val.bin (102k tokens)"
  - "Corpus statistics at data/processed/stats.json"
  - "encode_conversations() for inserting structure tokens as integer IDs"
  - "prepare_binary() for chronological split and uint16 output"
affects: [02-model-training]

# Tech tracking
tech-stack:
  added: [tokenizers 0.22.x, numpy 2.x]
  patterns: [special-tokens-as-integer-ids, chronological-split, nanogpt-binary-format]

key-files:
  created:
    - src/data/tokenizer.py
    - src/data/prepare.py
    - tests/test_tokenizer.py
    - tests/test_prepare.py
    - data/processed/tokenizer.json
    - data/processed/train.bin
    - data/processed/val.bin
    - data/processed/stats.json
  modified:
    - Makefile

key-decisions:
  - "6000 base BPE vocab + 50 special tokens = 6050 total vocab size"
  - "Conversation structure tokens inserted as integer IDs during encoding, not as text in corpus"
  - "30-minute gap rule for conversation boundary detection yields 11,460 conversations"

patterns-established:
  - "Special tokens added after BPE training via add_special_tokens() to guarantee atomic single-ID encoding"
  - "Conversation encoding: <|start|> <|user:X|> content <|turn|> <|user:Y|> content <|end|>"
  - "Binary output as numpy uint16 arrays via .tofile() for nanoGPT memmap compatibility"

requirements-completed: [DATA-03, DATA-05]

# Metrics
duration: 3min
completed: 2026-03-21
---

# Phase 1 Plan 2: Tokenizer Training and Binary Encoding Summary

**Custom BPE tokenizer (6050 vocab) trained on 128k Discord messages with conversation structure tokens inserted as integer IDs, producing 1.07M total tokens in chronological 90/10 train/val uint16 binary splits**

## Performance

- **Duration:** 3 min
- **Started:** 2026-03-21T22:11:05Z
- **Completed:** 2026-03-21T22:14:27Z
- **Tasks:** 2
- **Files modified:** 9

## Accomplishments
- BPE tokenizer trained on cleaned chat corpus with 6000 base vocab + 50 special tokens (47 speakers + <|unk|>, <|pad|>, <|start|>, <|end|>, <|turn|>)
- Conversation encoding with 30-minute boundary detection (11,460 conversations), turn tokens at speaker changes, per-user tokens before each message
- Chronological 90/10 split: 969,763 train tokens / 101,684 val tokens written as numpy uint16 arrays
- 77 total tests passing across all data pipeline modules (parser, cleaner, tokenizer, prepare)

## Task Commits

Each task was committed atomically:

1. **Task 1: Train BPE tokenizer with special tokens** - `11f9325` (feat) -- committed during Plan 01 execution
2. **Task 2: Chronological split, conversation assembly, and binary output** - `e5a5e42` (feat)

**Plan metadata:** [pending final commit]

## Files Created/Modified
- `src/data/tokenizer.py` - BPE tokenizer training (train_tokenizer, load_tokenizer)
- `src/data/prepare.py` - Conversation encoding and binary output (encode_conversations, prepare_binary, write_stats)
- `tests/test_tokenizer.py` - 20 tests: vocab size, special token integrity, embedding budget, roundtrip, unk handling
- `tests/test_prepare.py` - 15 tests: chronological split, binary output, conversation boundaries, turn tokens, user tokens
- `data/processed/tokenizer.json` - Trained HuggingFace BPE tokenizer (6050 vocab)
- `data/processed/train.bin` - Training token IDs (1.9 MB, 969,763 uint16 values)
- `data/processed/val.bin` - Validation token IDs (199 KB, 101,684 uint16 values)
- `data/processed/stats.json` - Corpus statistics (vocab_size, token counts, speaker list)
- `Makefile` - Updated prepare-data (full pipeline) and stats (reads stats.json) targets

## Decisions Made
- 6000 base BPE vocabulary is appropriate for 128k messages -- produces 1.07M tokens total. Vocab size 6050 * 384 embed_dim = 2.3M params, well under 30% of 25M budget (7.5M).
- Special tokens added after BPE training to guarantee single-ID encoding (Pitfall 9 avoidance). Structure tokens get IDs 6000-6002, user tokens get IDs 6003-6049.
- 30-minute conversation gap yields 11,460 conversations from 128k messages -- average ~11 messages per conversation.

## Deviations from Plan

None -- plan executed exactly as written. Task 1 code and tests were committed during Plan 01 execution (commit 11f9325), so this plan only needed to verify they passed and commit Task 2 artifacts.

## Issues Encountered

None.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness
- `data/processed/train.bin` and `val.bin` are ready for nanoGPT memmap loading in Phase 2
- `data/processed/tokenizer.json` provides the vocabulary for model embedding layer sizing
- `data/processed/stats.json` provides vocab_size (6050) and token counts for model config
- `make prepare-data` reproduces the entire pipeline end-to-end
- All 77 tests pass

## Self-Check: PASSED

All 9 files verified present. Both commit hashes (11f9325, e5a5e42) confirmed in git log.

---
*Phase: 01-data-pipeline*
*Completed: 2026-03-21*
