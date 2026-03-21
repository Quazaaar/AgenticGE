---
phase: 2
slug: model-training
status: draft
nyquist_compliant: false
wave_0_complete: false
created: 2026-03-21
---

# Phase 2 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | pytest 9.0.2+ |
| **Config file** | pyproject.toml `[tool.pytest.ini_options]` |
| **Quick run command** | `uv run pytest tests/ -x -q` |
| **Full suite command** | `uv run pytest tests/ -v` |
| **Estimated runtime** | ~10 seconds (unit), ~30 seconds (with integration) |

---

## Sampling Rate

- **After every task commit:** Run `uv run pytest tests/ -x -q`
- **After every plan wave:** Run `uv run pytest tests/ -v`
- **Before `/gsd:verify-work`:** Full suite must be green
- **Max feedback latency:** 30 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|-----------|-------------------|-------------|--------|
| 02-01-01 | 01 | 1 | MODL-01 | unit | `uv run pytest tests/test_model.py -x -q` | Wave 0 | pending |
| 02-01-02 | 01 | 1 | MODL-01 | unit | `uv run pytest tests/test_model.py::TestGPTForward -x -q` | Wave 0 | pending |
| 02-02-01 | 02 | 2 | MODL-02 | integration | `uv run pytest tests/test_train.py -x -q -m integration` | Wave 0 | pending |
| 02-02-02 | 02 | 2 | MODL-02 | unit | `uv run pytest tests/test_train.py::TestCheckpoint -x -q` | Wave 0 | pending |
| 02-03-01 | 02 | 2 | MODL-03 | unit | `uv run pytest tests/test_train.py::TestOverfitMonitor -x -q` | Wave 0 | pending |
| 02-03-02 | 02 | 2 | MODL-03 | integration | `uv run pytest tests/test_train.py -x -q -m integration` | Wave 0 | pending |
| 02-04-01 | 01 | 1 | MODL-04 | unit | `uv run pytest tests/test_generate.py -x -q` | Wave 0 | pending |
| 02-04-02 | 01 | 1 | MODL-04 | unit | `uv run pytest tests/test_generate.py::TestDecode -x -q` | Wave 0 | pending |

*Status: pending / green / red / flaky*

---

## Wave 0 Requirements

- [ ] `src/model/__init__.py` — package init
- [ ] PyTorch dependency — `uv add torch` (not yet in pyproject.toml)
- [ ] `tests/test_model.py` — model instantiation, param count, forward pass shapes
- [ ] `tests/test_train.py` — training loop smoke, checkpoint round-trip, overfit monitor
- [ ] `tests/test_generate.py` — generation with stop token, output decoding

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Generated text reflects group speech patterns | MODL-04 | Subjective quality assessment | Generate 10 samples, check for recognizable slang/phrases/patterns |
| Generated text shows diversity (not memorized) | MODL-04 | Requires comparison against training data | Generate 20 samples, verify no exact matches in corpus.txt |

---

## Validation Sign-Off

- [ ] All tasks have automated verify or Wave 0 dependencies
- [ ] Sampling continuity: no 3 consecutive tasks without automated verify
- [ ] Wave 0 covers all MISSING references
- [ ] No watch-mode flags
- [ ] Feedback latency < 30s
- [ ] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
