---
phase: 1
slug: data-pipeline
status: draft
nyquist_compliant: false
wave_0_complete: false
created: 2026-03-21
---

# Phase 1 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | pytest (latest) |
| **Config file** | None — Wave 0 creates `pyproject.toml` [tool.pytest.ini_options] |
| **Quick run command** | `uv run pytest tests/ -x -q` |
| **Full suite command** | `uv run pytest tests/ -v` |
| **Estimated runtime** | ~5 seconds |

---

## Sampling Rate

- **After every task commit:** Run `uv run pytest tests/ -x -q`
- **After every plan wave:** Run `uv run pytest tests/ -v`
- **Before `/gsd:verify-work`:** Full suite must be green
- **Max feedback latency:** 5 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|-----------|-------------------|-------------|--------|
| 01-01-01 | 01 | 1 | DATA-01 | unit | `uv run pytest tests/test_parse.py::test_header_parsing -x` | Wave 0 | pending |
| 01-01-02 | 01 | 1 | DATA-01 | unit | `uv run pytest tests/test_parse.py::test_multiline_messages -x` | Wave 0 | pending |
| 01-01-03 | 01 | 1 | DATA-01 | unit | `uv run pytest tests/test_parse.py::test_file_preamble -x` | Wave 0 | pending |
| 01-02-01 | 01 | 1 | DATA-02 | unit | `uv run pytest tests/test_clean.py::test_bot_filtering -x` | Wave 0 | pending |
| 01-02-02 | 01 | 1 | DATA-02 | unit | `uv run pytest tests/test_clean.py::test_block_stripping -x` | Wave 0 | pending |
| 01-02-03 | 01 | 1 | DATA-02 | unit | `uv run pytest tests/test_clean.py::test_url_handling -x` | Wave 0 | pending |
| 01-02-04 | 01 | 1 | DATA-02 | unit | `uv run pytest tests/test_clean.py::test_system_messages -x` | Wave 0 | pending |
| 01-02-05 | 01 | 1 | DATA-02 | integration | `uv run pytest tests/test_clean.py::test_spot_check_100 -x` | Wave 0 | pending |
| 01-03-01 | 02 | 2 | DATA-03 | unit | `uv run pytest tests/test_tokenizer.py::test_vocab_size -x` | Wave 0 | pending |
| 01-03-02 | 02 | 2 | DATA-03 | unit | `uv run pytest tests/test_tokenizer.py::test_special_tokens -x` | Wave 0 | pending |
| 01-03-03 | 02 | 2 | DATA-03 | unit | `uv run pytest tests/test_tokenizer.py::test_embedding_budget -x` | Wave 0 | pending |
| 01-04-01 | 01 | 1 | DATA-04 | unit | `uv run pytest tests/test_clean.py::test_user_tokens -x` | Wave 0 | pending |
| 01-05-01 | 02 | 2 | DATA-05 | unit | `uv run pytest tests/test_prepare.py::test_chronological_split -x` | Wave 0 | pending |
| 01-05-02 | 02 | 2 | DATA-05 | unit | `uv run pytest tests/test_prepare.py::test_binary_output -x` | Wave 0 | pending |

*Status: pending / green / red / flaky*

---

## Wave 0 Requirements

- [ ] `pyproject.toml` — project init with uv, pytest config
- [ ] `Makefile` — `make prepare-data`, `make train-tokenizer`, `make test`
- [ ] `tests/test_parse.py` — parser unit tests (stubs)
- [ ] `tests/test_clean.py` — cleaning pipeline tests (stubs)
- [ ] `tests/test_tokenizer.py` — tokenizer sanity checks (stubs)
- [ ] `tests/test_prepare.py` — binary output, split, and conversation assembly tests (stubs)
- [ ] `tests/conftest.py` — shared fixtures (sample messages, temp dirs)

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Spot-check output quality | DATA-02 | Visual inspection of cleaned text | Read 20 random cleaned messages, verify no URLs/embeds/bot content |

---

## Validation Sign-Off

- [ ] All tasks have automated verify or Wave 0 dependencies
- [ ] Sampling continuity: no 3 consecutive tasks without automated verify
- [ ] Wave 0 covers all MISSING references
- [ ] No watch-mode flags
- [ ] Feedback latency < 5s
- [ ] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
