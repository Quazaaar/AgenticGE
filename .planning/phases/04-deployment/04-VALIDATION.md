---
phase: 04
slug: deployment
status: draft
nyquist_compliant: false
wave_0_complete: false
created: 2026-03-21
---

# Phase 04 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | pytest 9.x + pytest-asyncio 1.x |
| **Config file** | `pyproject.toml` [tool.pytest.ini_options] |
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
| 04-01-01 | 01 | 1 | DEPL-01 | integration | Manual timing on VPS (model load + generate) | No -- manual | ⬜ pending |
| 04-01-02 | 01 | 1 | DEPL-02 | manual-only | SSH connectivity check | No -- manual | ⬜ pending |
| 04-01-03 | 01 | 1 | DEPL-03 | smoke | `sudo systemctl status agenticge-bot` + `journalctl` | No -- manual | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

Existing infrastructure covers all phase requirements. No new automated test files needed -- this phase is infrastructure/deployment and validation is manual smoke testing on the VPS. Existing tests (`test_bot.py`, `test_inference.py`) cover bot logic and must remain green after pyproject.toml changes.

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| CPU inference under 5s | DEPL-01 | Requires target VPS hardware | SSH into VPS, run `time uv run python scripts/generate.py`, verify wall time < 5s |
| VPS provisioned and accessible | DEPL-02 | Infrastructure provisioning | SSH into VPS, verify connectivity, check `uname -a` |
| systemd auto-restart | DEPL-03 | Requires systemd on Linux VPS | `sudo systemctl status agenticge-bot`, kill process, verify restart via `journalctl -u agenticge-bot` |
| Discord webhook alert | DEPL-03 | Requires live Discord connection | Restart service, verify startup message appears in Discord channel |
| Bot responds in Discord | ALL | End-to-end smoke test | @mention bot in Discord, verify response within 5 seconds |

---

## Validation Sign-Off

- [ ] All tasks have `<automated>` verify or Wave 0 dependencies
- [ ] Sampling continuity: no 3 consecutive tasks without automated verify
- [ ] Wave 0 covers all MISSING references
- [ ] No watch-mode flags
- [ ] Feedback latency < 10s
- [ ] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
