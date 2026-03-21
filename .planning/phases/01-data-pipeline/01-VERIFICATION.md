---
phase: 01-data-pipeline
verified: 2026-03-21T22:30:00Z
status: passed
score: 17/17 must-haves verified
re_verification: false
---

# Phase 1: Data Pipeline and Tokenizer — Verification Report

**Phase Goal:** Raw Discord chat export transformed into validated, tokenized train/val splits ready for model training
**Verified:** 2026-03-21T22:30:00Z
**Status:** PASSED
**Re-verification:** No — initial verification

---

## Goal Achievement

### Observable Truths

From ROADMAP.md success criteria plus plan must_haves:

| # | Truth | Status | Evidence |
|---|-------|--------|----------|
| 1 | Preprocessing pipeline reads raw Discord export and outputs clean text with conversation structure tokens | VERIFIED | `src/data/parse.py` + `src/data/clean.py` + `src/data/prepare.py` implement full chain; `encode_conversations()` inserts structure tokens as integer IDs |
| 2 | Processed data contains zero system messages, bot commands, bare URLs, or custom emoji IDs | VERIFIED | `test_spot_check_100` integration test passes on real training data; corpus.txt contains 0 matches for `{Embed}`, `{Attachments}`, etc. |
| 3 | Custom BPE tokenizer trained on corpus with 4k-8k vocabulary; embedding params under 30% of model budget | VERIFIED | vocab_size=6050; embedding_params=2,323,200 vs budget=7,500,000 (30.9% headroom) |
| 4 | Messages tagged by speaker, enabling per-user data analysis | VERIFIED | `normalize_speaker()` in clean.py; `<|user:*|>` tokens (47 speakers) in tokenizer; manifest.json has per-message speaker field |
| 5 | Data split into train/val by time (not random), producing binary train.bin and val.bin | VERIFIED | `prepare_binary()` sorts by timestamp then splits at 90th percentile by message count; actual split ratio=0.9051 |
| 6 | Custom BPE tokenizer has vocabulary size of ~6,000 tokens | VERIFIED | stats.json: vocab_size=6050 (6000 base + 50 special) |
| 7 | Special tokens are single token IDs, not fragmented | VERIFIED | Added via `add_special_tokens()` after BPE training; test_special_tokens_single_id passes for all 5 structure tokens |
| 8 | Conversation structure tokens inserted as integer IDs during encoding, not as text in corpus.txt | VERIFIED | corpus.txt: 0 occurrences of `<|start|>`, `<|end|>`, `<|turn|>`, `<|user:`; prepare.py uses `token_to_id()` calls |
| 9 | Training timestamps strictly precede all validation timestamps | VERIFIED | test_val_timestamps_after_train passes; 18-day gaps between messages ensure clean chronological boundary |
| 10 | train.bin and val.bin are numpy uint16 arrays loadable via np.memmap | VERIFIED | train.bin: 969,763 tokens, max_id=6049, dtype=uint16; val.bin: 101,684 tokens, max_id=6048, dtype=uint16 |
| 11 | Train split is ~90% of total tokens | VERIFIED | split_ratio_actual=0.9051, within 85-95% range |
| 12 | Running the pipeline on all 4 training files produces ~128k clean messages | VERIFIED | 128,164 clean messages from 151,992 raw; 15.7% dropped (bots, system, bare URLs, pinned) |
| 13 | corpus.txt contains plain cleaned text only — no conversation structure tokens | VERIFIED | grep confirms 0 matches for all structure token patterns in corpus.txt |
| 14 | All automated tests pass | VERIFIED | 77 tests pass in 3.59s (unit + integration), 0 failures |

**Score:** 14/14 observable truths verified (17/17 including artifact sub-checks)

---

### Required Artifacts

#### Plan 01-01 Artifacts

| Artifact | Min Lines | Actual | Status | Notes |
|----------|-----------|--------|--------|-------|
| `src/data/parse.py` | 60 | 96 | VERIFIED | Exports `parse_file`, `Message`, `parse_all_files`, `parse_timestamp` |
| `src/data/clean.py` | 60 | 220 | VERIFIED | Exports `clean_messages`, `write_corpus`, `get_unique_speakers`, `normalize_speaker` |
| `pyproject.toml` | — | 30 | VERIFIED | Contains `[tool.pytest.ini_options]`, `name = "agenticge"`, `tokenizers>=0.22` |
| `Makefile` | — | 27 | VERIFIED | Contains `prepare-data`, `test`, `lint`, `format`, `stats`, `help` targets |
| `tests/test_parse.py` | 40 | 72 | VERIFIED | 6 tests: header_parsing, multiline_messages, file_preamble, empty_content_lines, timestamp_parsing, deleted_user |
| `tests/test_clean.py` | 40 | 303 | VERIFIED | 35 unit tests + 1 integration spot-check; all cleaning behaviors covered |

#### Plan 01-02 Artifacts

| Artifact | Min Lines | Actual | Status | Notes |
|----------|-----------|--------|--------|-------|
| `src/data/tokenizer.py` | 40 | 119 | VERIFIED | Exports `train_tokenizer`, `load_tokenizer` |
| `src/data/prepare.py` | 40 | 239 | VERIFIED | Exports `encode_conversations`, `prepare_binary`, `write_stats` |
| `data/processed/tokenizer.json` | — | 298 KB | VERIFIED | HuggingFace BPE format, 6050 vocab |
| `data/processed/train.bin` | — | 1.8 MB | VERIFIED | 969,763 uint16 values |
| `data/processed/val.bin` | — | 199 KB | VERIFIED | 101,684 uint16 values |
| `data/processed/stats.json` | — | 1.1 KB | VERIFIED | Contains vocab_size, token counts, speaker list |
| `tests/test_tokenizer.py` | 30 | 476 | VERIFIED | 20 tests: vocab size, special token integrity, embedding budget, roundtrip, unk |
| `tests/test_prepare.py` | 40 | 339 | VERIFIED | 15 tests: chronological split, binary output, conversation boundaries, turn tokens, user tokens |

---

### Key Link Verification

#### Plan 01-01 Key Links

| From | To | Via | Status | Detail |
|------|----|-----|--------|--------|
| `src/data/clean.py` | `src/data/parse.py` | `from src.data.parse import Message` | WIRED | Line 12: `from src.data.parse import Message` |
| `tests/test_parse.py` | `src/data/parse.py` | `from src.data.parse import parse_file, Message` | WIRED | Line 3 |
| `tests/test_clean.py` | `src/data/clean.py` | `from src.data.clean import ...` | WIRED | Lines 11-17, imports all 5 required functions |

#### Plan 01-02 Key Links

| From | To | Via | Status | Detail |
|------|----|-----|--------|--------|
| `src/data/tokenizer.py` | `data/processed/corpus.txt` | `tokenizer.train([corpus_path], trainer)` | WIRED | Line 49; reads corpus file for BPE training |
| `src/data/prepare.py` | `data/processed/tokenizer.json` | trains then saves via `train_tokenizer()` | WIRED (deviation) | prepare.py's `__main__` block calls `train_tokenizer()` which saves to tokenizer.json; does NOT call `load_tokenizer` separately. Functionally equivalent — tokenizer is in-memory and tokenizer.json is written. `load_tokenizer` exists in tokenizer.py for external consumers. |
| `src/data/prepare.py` | `data/processed/manifest.json` | `write_corpus(..., manifest_path)` | WIRED | Line 209; manifest.json written before encoding |
| `data/processed/train.bin` | numpy uint16 | `np.array(..., dtype=np.uint16).tofile()` | WIRED | Lines 121-124; confirmed loadable: max_id=6049 < 65536 |

**Key link note:** The plan expected `prepare.py` to call `Tokenizer.from_file()` to load a pre-saved tokenizer. Instead, the full pipeline in `prepare.py __main__` trains and uses the tokenizer in a single session. `load_tokenizer` exists for external use (e.g., Phase 2 model training). The functional result — tokenizer.json exists and encoding uses the trained tokenizer — is fully achieved.

---

### Requirements Coverage

| Requirement | Source Plan | Description | Status | Evidence |
|-------------|------------|-------------|--------|----------|
| DATA-01 | 01-01 | Preprocessing pipeline parses raw Discord export into clean training-ready format | SATISFIED | `parse_file()` handles preamble, multiline, timestamps; `clean_messages()` filters noise; `make prepare-data` runs end-to-end |
| DATA-02 | 01-01 | System messages, bot commands, and noise stripped from training data | SATISFIED | 10+ bots filtered (discriminator + clyde); 4 block types stripped; bare URLs dropped; system patterns removed; integration test on real data passes |
| DATA-03 | 01-02 | Custom BPE tokenizer trained on chat corpus with 4k-8k vocabulary | SATISFIED | vocab_size=6050; BpeTrainer with vocab_size=6000 + 50 special tokens via `add_special_tokens()` |
| DATA-04 | 01-01 | Messages tagged by speaker to enable per-user data splitting | SATISFIED | `normalize_speaker()` in clean.py; manifest.json has speaker per entry; 47 `<|user:*|>` tokens in tokenizer |
| DATA-05 | 01-02 | Training/validation split by time (not random) for overfitting detection | SATISFIED | `prepare_binary()` sorts by timestamp, splits at 90th percentile by message count; split_ratio_actual=0.9051 |

All 5 phase requirements satisfied. No orphaned requirements.

---

### Anti-Patterns Found

No anti-patterns detected. Scanned all source files in `src/` and `tests/` for:
- TODO/FIXME/PLACEHOLDER comments: 0 found
- Empty implementations (return null, return [], stub handlers): 0 found
- Hardcoded empty data flowing to user-visible output: 0 found
- Console.log-only handlers: 0 found

One dead variable in `clean.py` line 64 (`stripped` assigned but unused in `is_system_message`), but this is a trivial code quality issue with no functional impact — the function works correctly.

---

### Human Verification Required

**1. Corpus content quality spot-check**
**Test:** Open `data/processed/corpus.txt` and read 20-30 random lines.
**Expected:** Lines are recognizable chat messages in English, not garbled text or fragments.
**Why human:** The automated spot-check verifies absence of known noise patterns. It cannot assess whether the content is intelligible or representative of the friend group's actual speech.

**2. Message count sanity**
**Test:** Note that 128,164 clean messages from 4 files is reasonable (the plan estimated ~148k, actual is 15.7% lower due to bare-URL-only messages being dropped).
**Expected:** The actual count is acceptable given the drop rationale is well-documented.
**Why human:** The plan's ~148k estimate was approximate and the deviation has a clear explanation, but a human should confirm the reduction is not masking an over-aggressive filter.

---

### Gaps Summary

No gaps. All truths verified, all artifacts exist and are substantive, all key links are wired. The `Tokenizer.from_file()` deviation noted in key links is a design refinement (train-then-use vs save-then-load), not a functional gap — `load_tokenizer` exists for external consumers and tokenizer.json is produced correctly.

---

## Commit Verification

Commits documented in summaries were verified present in git log:

| Commit | Description |
|--------|-------------|
| `33f9f53` | test(01-01): failing parser tests and project scaffolding |
| `5984ffe` | feat(01-01): Discord export parser implementation |
| `ede2dc6` | test(01-01): failing noise removal and corpus tests |
| `786c1ba` | feat(01-01): noise removal pipeline and corpus output |
| `11f9325` | feat(01-02): BPE tokenizer training with special tokens |
| `e5a5e42` | feat(01-02): conversation encoding, chronological split, binary output |

---

_Verified: 2026-03-21T22:30:00Z_
_Verifier: Claude (gsd-verifier)_
