---
phase: 03
slug: discord-bot-and-inference
status: draft
nyquist_compliant: false
wave_0_complete: false
created: 2026-03-22
---

# Phase 03 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | pytest 9.x |
| **Config file** | pyproject.toml |
| **Quick run command** | `uv run pytest tests/ -x -q` |
| **Full suite command** | `uv run pytest tests/ -v` |
| **Estimated runtime** | ~10 seconds |

---

## Sampling Rate

- **After every task commit:** Run `uv run pytest tests/ -x -q`
- **After every plan wave:** Run `uv run pytest tests/ -v`
- **Before `/gsd:verify-work`:** Full suite must be green
- **Max feedback latency:** 10 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|-----------|-------------------|-------------|--------|
| 03-01-01 | 01 | 1 | BOT-01, BOT-03, BOT-04, BOT-06 | unit+integration | `uv run pytest tests/test_bot.py -x -q` | ❌ W0 | ⬜ pending |
| 03-01-02 | 01 | 1 | BOT-02 | unit | `uv run pytest tests/test_bot.py -k slash -x -q` | ❌ W0 | ⬜ pending |
| 03-02-01 | 02 | 2 | BOT-05, BOT-07 | unit | `uv run pytest tests/test_bot.py -k "cooldown or filter" -x -q` | ❌ W0 | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] `tests/test_bot.py` — stubs for BOT-01 through BOT-07
- [ ] `tests/conftest.py` — shared fixtures (mock discord context, model server)

*Existing test infrastructure (pytest, pyproject.toml) covers framework needs.*

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Bot responds to @mention in Discord | BOT-01 | Requires live Discord connection | Run bot, @mention in test channel, verify response |
| Bot responds to /speak slash command | BOT-02 | Requires live Discord connection | Run bot, use /speak in test channel, verify response |
| Typing indicator visible | BOT-03 | Visual UI behavior | Trigger generation, observe typing indicator |
| Bot responds in DMs | D-03 | Requires live Discord connection | DM the bot, verify response |

---

## Validation Sign-Off

- [ ] All tasks have `<automated>` verify or Wave 0 dependencies
- [ ] Sampling continuity: no 3 consecutive tasks without automated verify
- [ ] Wave 0 covers all MISSING references
- [ ] No watch-mode flags
- [ ] Feedback latency < 10s
- [ ] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
