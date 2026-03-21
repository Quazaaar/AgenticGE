---
phase: 01-data-pipeline
plan: 01
subsystem: data
tags: [discord, parsing, regex, text-processing, data-pipeline]

# Dependency graph
requires: []
provides:
  - "Discord export parser (parse_file, Message dataclass)"
  - "Noise removal pipeline (clean_messages, write_corpus)"
  - "Plain-text corpus (data/processed/corpus.txt)"
  - "Message manifest with metadata (data/processed/manifest.json)"
  - "Project scaffolding (pyproject.toml, Makefile, .gitignore)"
affects: [01-02, 02-model-training]

# Tech tracking
tech-stack:
  added: [tokenizers-0.22.2, numpy-2.4.3, pytest-9.0.2, ruff-0.15.7, hatchling]
  patterns: [tdd-red-green, makefile-targets, src-layout-packaging]

key-files:
  created:
    - src/data/parse.py
    - src/data/clean.py
    - tests/test_parse.py
    - tests/test_clean.py
    - tests/conftest.py
    - pyproject.toml
    - Makefile
    - .gitignore
  modified: []

key-decisions:
  - "Hatchling build backend with src/ layout packaging (tool.hatch.build.targets.wheel.packages)"
  - "128,164 clean messages from 151,992 raw (15.7% dropped: 3,381 bots, 20 pinned, 199 system, 20,228 bare URLs)"
  - "corpus.txt is plain text only with no conversation tokens (per D-14)"

patterns-established:
  - "TDD: write failing tests first, then implement to pass"
  - "Makefile as task runner: make test, make prepare-data, make stats"
  - "src/ layout with hatchling for package resolution"
  - "Message dataclass as canonical data interchange format between pipeline stages"

requirements-completed: [DATA-01, DATA-02, DATA-04]

# Metrics
duration: 6min
completed: 2026-03-21
---

# Phase 01 Plan 01: Parse and Clean Pipeline Summary

**Discord export parser and noise removal pipeline producing 128k clean speaker-tagged messages from 152k raw across 4 DiscordChatExporter files**

## Performance

- **Duration:** 6 min
- **Started:** 2026-03-21T21:54:45Z
- **Completed:** 2026-03-21T22:01:08Z
- **Tasks:** 2 (both TDD)
- **Files modified:** 10

## Accomplishments
- Parser extracts messages from DiscordChatExporter plain-text format with preamble skipping, multiline message support, and timestamp parsing
- Noise removal pipeline filters 10+ bot accounts (including discriminator-less clyde), strips 4 block types, removes bare URLs, handles system messages and pinned annotations
- 128,164 clean messages written to corpus.txt (plain text, no conversation tokens per D-14)
- manifest.json preserves speaker, timestamp, source_file metadata for chronological splitting in Plan 02
- 42 tests pass (6 parser + 35 clean unit + 1 integration spot-check on real data)

## Task Commits

Each task was committed atomically:

1. **Task 1: Project scaffolding, parser, and parser tests (TDD)**
   - `33f9f53` (test) - Failing parser tests and project scaffolding
   - `5984ffe` (feat) - Discord export parser implementation

2. **Task 2: Noise removal pipeline and corpus output (TDD)**
   - `ede2dc6` (test) - Failing noise removal and corpus tests
   - `786c1ba` (feat) - Noise removal pipeline and corpus output

## Files Created/Modified
- `pyproject.toml` - Project config with hatchling, dependencies, pytest, ruff
- `Makefile` - Task runner with prepare-data, stats, test, lint, format targets
- `.gitignore` - Data, Python, environment file exclusions
- `src/data/parse.py` - Message dataclass, HEADER_RE regex, parse_file, parse_all_files
- `src/data/clean.py` - Bot/pinned/system filters, block/URL/emoji stripping, write_corpus, normalize_speaker
- `tests/conftest.py` - Sample export fixtures, training_data_dir fixture
- `tests/test_parse.py` - 6 parser tests (header, multiline, preamble, blanks, timestamp, deleted user)
- `tests/test_clean.py` - 35 clean tests + 1 integration spot-check on real data
- `data/raw/.gitkeep` - Placeholder for raw data directory

## Decisions Made
- Used hatchling build backend with `packages = ["src"]` -- hatchling requires explicit package config for non-standard project names
- Kept `data/raw/*` in .gitignore with `!data/raw/.gitkeep` exception to track the directory structure
- 128,164 clean messages (vs plan estimate of ~148k) -- difference is 20,228 bare-URL-only messages correctly dropped per D-07. The plan's estimate was approximate.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 3 - Blocking] Added hatchling wheel package config**
- **Found during:** Task 1 (project scaffolding)
- **Issue:** `uv add` failed because hatchling couldn't find packages -- project name "agenticge" doesn't match any directory
- **Fix:** Added `[tool.hatch.build.targets.wheel] packages = ["src"]` to pyproject.toml
- **Files modified:** pyproject.toml
- **Verification:** `uv add` succeeds, package installs correctly
- **Committed in:** 33f9f53 (Task 1 RED commit)

---

**Total deviations:** 1 auto-fixed (1 blocking)
**Impact on plan:** Necessary for uv/hatchling to work with src/ layout. No scope creep.

## Issues Encountered
None beyond the hatchling config fix above.

## User Setup Required
None - no external service configuration required.

## Next Phase Readiness
- corpus.txt and manifest.json ready for Plan 02 (tokenizer training and conversation assembly)
- Message dataclass and parse_file available for import by downstream pipeline stages
- All tests pass as regression baseline

## Self-Check: PASSED

All 9 created files verified present. All 4 task commits verified in git log.

---
*Phase: 01-data-pipeline*
*Completed: 2026-03-21*
