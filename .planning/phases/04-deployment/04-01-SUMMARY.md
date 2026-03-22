---
phase: 04-deployment
plan: 01
subsystem: infra
tags: [systemd, rclone, pytorch-cpu, discord-webhook, deployment]

# Dependency graph
requires:
  - phase: 03-discord-bot
    provides: bot.py with create_bot factory, ModelServer, run_bot.py entrypoint
provides:
  - systemd unit file for process management
  - rclone R2 config template
  - idempotent deploy script
  - platform-specific PyTorch (CPU Linux, CUDA Windows)
  - Discord webhook startup alert
  - generation content and latency logging
affects: [04-02-vps-provisioning]

# Tech tracking
tech-stack:
  added: [aiohttp (transitive, used directly for webhooks)]
  patterns: [platform-specific uv index markers, systemd service management, rclone R2 storage, idempotent deploy script]

key-files:
  created:
    - deploy/agenticge-bot.service
    - deploy/rclone.conf.example
    - scripts/deploy.sh
  modified:
    - pyproject.toml
    - uv.lock
    - Makefile
    - src/bot/bot.py
    - .env.example

key-decisions:
  - "Platform markers in pyproject.toml for CPU/CUDA PyTorch switching (no separate config files)"
  - "Webhook startup alert is optional via WEBHOOK_URL env var (backward compatible)"
  - "_generate_and_log helper centralizes logging for all 3 generation call sites"

patterns-established:
  - "Platform-specific dependency resolution: uv markers in [tool.uv.sources] for CPU/CUDA"
  - "Operational logging: repr(content) + latency after every generation call"
  - "Deploy script idempotency: first-time setup and updates use the same script"

requirements-completed: [DEPL-01, DEPL-02, DEPL-03]

# Metrics
duration: 3min
completed: 2026-03-22
---

# Phase 4 Plan 1: VPS Deployment Artifacts Summary

**Platform-specific PyTorch config, systemd unit, rclone R2 template, idempotent deploy script, Discord webhook startup alert, and per-generation content+latency logging**

## Performance

- **Duration:** 3 min
- **Started:** 2026-03-22T03:15:19Z
- **Completed:** 2026-03-22T03:18:47Z
- **Tasks:** 2
- **Files modified:** 9

## Accomplishments
- pyproject.toml resolves PyTorch CPU wheel on Linux and CUDA wheel on Windows via uv platform markers
- systemd unit file runs bot as non-root `bot` user with auto-restart, security hardening, journal logging
- Idempotent deploy script handles deps, R2 download, .env creation, and systemd service install
- Bot posts Discord webhook alert on startup when WEBHOOK_URL is configured
- Every generation call logs content (repr) and latency in seconds to stdout/journal

## Task Commits

Each task was committed atomically:

1. **Task 1: Platform-specific PyTorch, systemd unit, rclone template, deploy script** - `b225487` (feat)
2. **Task 2: Webhook startup alert, operational logging, and environment template update** - `2b01ad3` (feat)

## Files Created/Modified
- `pyproject.toml` - Platform-specific PyTorch index markers (CPU for Linux, CUDA for Windows)
- `uv.lock` - Regenerated with cross-platform PyTorch resolution
- `deploy/agenticge-bot.service` - systemd unit with Restart=on-failure, ProtectSystem=strict, journal logging
- `deploy/rclone.conf.example` - Cloudflare R2 rclone config template
- `scripts/deploy.sh` - Idempotent deploy script (uv sync, R2 download, .env, systemd)
- `Makefile` - Added deploy and deploy-download targets
- `src/bot/bot.py` - Webhook startup alert in on_ready, _generate_and_log helper for all 3 call sites
- `.env.example` - Added WEBHOOK_URL field

## Decisions Made
- Platform markers in pyproject.toml for CPU/CUDA switching (no separate configs, no manual index override)
- Webhook startup alert is optional -- no WEBHOOK_URL means no webhook sent (backward compatible)
- _generate_and_log helper centralizes logging for all 3 generation call sites (DRY)
- aiohttp used directly for webhook (already a transitive dep of discord.py, no new install)

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered

None.

## User Setup Required

None - no external service configuration required. VPS provisioning and R2 bucket setup are covered by Plan 04-02.

## Next Phase Readiness
- All deployment artifacts committed and ready for VPS provisioning
- deploy script is the single entry point: clone repo, configure .env, run deploy.sh
- Existing tests remain green (163 passing)

## Self-Check: PASSED

All files verified present. All commit hashes found in git log.

---
*Phase: 04-deployment*
*Completed: 2026-03-22*
