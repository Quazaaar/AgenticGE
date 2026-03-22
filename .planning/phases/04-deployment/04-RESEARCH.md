# Phase 4: Deployment - Research

**Researched:** 2026-03-21
**Domain:** Linux VPS deployment, systemd process management, Cloudflare R2 object storage, PyTorch CPU inference
**Confidence:** HIGH

## Summary

Phase 4 deploys the Discord bot to a Hetzner CX22 VPS (2 vCPU shared, 4GB RAM, 40GB SSD) in Hillsboro, OR. The deployment uses git clone for code, Cloudflare R2 for model artifact storage (326MB checkpoint + 300KB tokenizer), systemd for process management, and uv for Python dependency management. The bot runs PyTorch inference on CPU only.

The most impactful technical decision is handling the PyTorch CPU-only installation on the VPS. The current `pyproject.toml` pins `torch` to the `pytorch-cu126` index (CUDA). On the Linux VPS, this must resolve to the CPU index instead. uv supports platform-specific index selection via environment markers in `[tool.uv.sources]`, which cleanly solves this without maintaining separate config files.

A critical constraint: the 326MB checkpoint exceeds Wrangler CLI's 315MB upload limit. Rclone is the correct tool for R2 uploads/downloads.

**Primary recommendation:** Use platform markers in pyproject.toml for CPU/CUDA PyTorch switching, rclone for R2 operations, and a single idempotent deploy script that handles both first-time setup and updates.

<user_constraints>
## User Constraints (from CONTEXT.md)

### Locked Decisions
- **D-01:** Hetzner CX22 -- 2 vCPU (shared), 4GB RAM, 40GB SSD. ~$4.50/mo, well under $10/mo ceiling.
- **D-02:** US West region (Hillsboro, OR datacenter) -- closest to the friend group.
- **D-03:** Dedicated to this bot only. No need to plan for multi-service hosting.
- **D-04:** Git clone on VPS, `git pull` to update code. Repo cloned once, subsequent updates via pull.
- **D-05:** Model checkpoint (326MB) and tokenizer (300KB) stored in Cloudflare R2 (free tier: 10GB storage, free egress). Downloaded to VPS on first deploy and after retraining.
- **D-06:** A deploy/setup script that installs dependencies (`uv sync`), downloads checkpoint from R2, creates `.env`, and enables the systemd service.
- **D-07:** Auto-restart on `git pull` via a post-pull deploy script that restarts the systemd service.
- **D-08:** systemd unit file for the bot service. Manages start, stop, auto-restart on crash, and boot-time startup.
- **D-09:** `Restart=on-failure` with `RestartSec=5` -- restarts after 5 seconds on crash. No restart loop protection needed for a single bot.
- **D-10:** Service runs as a dedicated non-root user (e.g., `bot`) for security.
- **D-11:** Systemd journal only (`journalctl -u agenticge-bot`). No separate log files or rotation setup.
- **D-12:** Bot logs include generated message content (for quality debugging). Friend group's private server, no privacy concern.
- **D-13:** Log operational events: startup, shutdown, errors, generation latency.
- **D-14:** Discord webhook alert on bot startup/restart -- bot posts to a designated channel when it comes online. Zero external dependencies, ~5 lines of code in `on_ready`.
- **D-15:** No external uptime monitoring service. Auto-restart via systemd is sufficient; webhook alerts cover visibility.

### Claude's Discretion
- R2 bucket naming and download script implementation
- systemd unit file details (environment, working directory, ExecStart)
- Deploy script structure and error handling
- Python/uv installation on VPS (system package or standalone installer)
- Webhook channel selection and message format
- SSH key setup guidance level

### Deferred Ideas (OUT OF SCOPE)
- ONNX export for faster CPU inference
- CI/CD auto-deploy on push to main
- Docker containerization
- Log file rotation / persistent log storage
- External uptime monitoring (UptimeRobot, Healthchecks.io)
</user_constraints>

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|------------------|
| DEPL-01 | Model runs inference on CPU with sub-5-second response time | PyTorch CPU-only install via `https://download.pytorch.org/whl/cpu` index; 28.4M param model on 2 shared vCPUs is well within budget; `torch.no_grad()` and `model.eval()` already in inference code |
| DEPL-02 | Bot deployed to cloud VPS at low monthly cost ($5-10/mo range) | Hetzner CX22 at ~$4.50/mo, location code `hil` (Hillsboro, OR); hcloud CLI or web console for provisioning |
| DEPL-03 | Process management ensures auto-restart and logging (systemd or equivalent) | systemd unit file with `Restart=on-failure`, `RestartSec=5`, `Type=exec`; journal logging via stdout/stderr capture |
</phase_requirements>

## Standard Stack

### Core (on VPS)
| Tool | Version | Purpose | Why Standard |
|------|---------|---------|--------------|
| Ubuntu | 24.04 LTS | Server OS | Hetzner's default, long-term support, widest systemd/uv compatibility |
| uv | latest (standalone) | Python + dependency management | Already used in project. Standalone installer needs no system Python. Handles venv creation and `uv sync`. |
| Python | 3.12 (managed by uv) | Runtime | Matches project's `requires-python = ">=3.12"`. uv installs it automatically. |
| PyTorch | 2.10.x (CPU) | Model inference | CPU-only wheel from `https://download.pytorch.org/whl/cpu`. ~200MB vs ~2GB for CUDA wheel. |
| systemd | (system) | Process management | Standard on Ubuntu 24.04. Handles restart, boot startup, logging. |
| rclone | latest | R2 upload/download | S3-compatible. Handles the 326MB checkpoint (exceeds Wrangler's 315MB limit). |

### Supporting
| Tool | Purpose | When to Use |
|------|---------|-------------|
| hcloud CLI | VPS provisioning | One-time server creation (alternative: web console) |
| aiohttp | Discord webhook calls | Already a transitive dependency of discord.py. No extra install. |
| journalctl | Log viewing | `journalctl -u agenticge-bot -f` for live logs |

### Alternatives Considered
| Instead of | Could Use | Tradeoff |
|------------|-----------|----------|
| rclone | AWS CLI (`aws s3`) | AWS CLI works with R2 but is heavier install. rclone is lighter and R2-documented. |
| rclone | Wrangler CLI | Wrangler has 315MB upload limit. Checkpoint is 326MB. **Cannot use Wrangler.** |
| rclone | boto3 (Python) | Would work for download script but adds a dependency. rclone is better for manual upload from dev machine. |
| Ubuntu 24.04 | Debian 12 | Both work. Ubuntu has better Hetzner default image support and more community guides. |

**Installation (on VPS):**
```bash
# uv (standalone -- no system Python needed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# rclone
curl https://rclone.org/install.sh | sudo bash
```

## Architecture Patterns

### Recommended Project Structure (new files for this phase)
```
scripts/
  deploy.sh          # Idempotent deploy/update script
deploy/
  agenticge-bot.service   # systemd unit file (copied to /etc/systemd/system/)
  rclone.conf.example     # rclone config template for R2
```

### Pattern 1: Platform-Specific PyTorch Index via uv Markers
**What:** Use environment markers in `pyproject.toml` to select CUDA index on Windows (dev) and CPU index on Linux (server).
**When to use:** Always. This is the correct way to handle dev-on-GPU / deploy-on-CPU with uv.
**Example:**
```toml
# pyproject.toml -- replace current [tool.uv.sources] and [[tool.uv.index]]

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true

[[tool.uv.index]]
name = "pytorch-cu126"
url = "https://download.pytorch.org/whl/cu126"
explicit = true

[tool.uv.sources]
torch = [
  { index = "pytorch-cpu", marker = "sys_platform == 'linux'" },
  { index = "pytorch-cu126", marker = "sys_platform == 'win32'" },
]
```
**Source:** [uv PyTorch integration docs](https://docs.astral.sh/uv/guides/integration/pytorch/)

### Pattern 2: systemd Unit File for uv-managed Python Bot
**What:** systemd service that runs the bot via `uv run` with proper working directory, user, and environment.
**When to use:** This is the primary process management pattern for the bot.
**Example:**
```ini
# deploy/agenticge-bot.service
[Unit]
Description=AgenticGE Discord Bot
After=network-online.target
Wants=network-online.target

[Service]
Type=exec
User=bot
Group=bot
WorkingDirectory=/home/bot/AgenticGE
ExecStart=/home/bot/.local/bin/uv run python scripts/run_bot.py
Restart=on-failure
RestartSec=5
EnvironmentFile=/home/bot/AgenticGE/.env

# Security hardening
NoNewPrivileges=true
ProtectSystem=strict
ReadWritePaths=/home/bot/AgenticGE

# Logging to journal
StandardOutput=journal
StandardError=journal
SyslogIdentifier=agenticge-bot

[Install]
WantedBy=multi-user.target
```
**Key decisions:**
- `Type=exec` (not `simple`) -- systemd waits for exec to succeed before considering the service started
- `EnvironmentFile` loads `.env` at the systemd level. `python-dotenv` in `run_bot.py` also loads it. This is harmless -- dotenv does not override existing env vars by default, so systemd's values win.
- `WorkingDirectory` ensures relative paths in code (`checkpoints/best.pt`) resolve correctly
- `ProtectSystem=strict` with `ReadWritePaths` for security hardening on a shared VPS
- Source: [systemd.exec documentation](https://www.freedesktop.org/software/systemd/man/latest/systemd.exec.html)

### Pattern 3: Idempotent Deploy Script
**What:** A single bash script that handles both first-time setup and subsequent updates.
**When to use:** Every deployment -- `git pull && bash scripts/deploy.sh`.
**Structure:**
```bash
#!/usr/bin/env bash
set -euo pipefail

# 1. Sync dependencies (--no-dev for production)
uv sync --no-dev

# 2. Download checkpoint from R2 if missing or --force-download flag
if [ ! -f checkpoints/best.pt ] || [ "${1:-}" = "--force-download" ]; then
    mkdir -p checkpoints data/processed
    rclone copy r2:agenticge/best.pt checkpoints/
    rclone copy r2:agenticge/tokenizer.json data/processed/
fi

# 3. Create .env from template if missing
if [ ! -f .env ]; then
    cp .env.example .env
    echo ">>> Edit .env with your DISCORD_TOKEN before starting the bot"
    exit 1
fi

# 4. Install/update systemd service
sudo cp deploy/agenticge-bot.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable agenticge-bot
sudo systemctl restart agenticge-bot

echo "Deploy complete. Check status: sudo systemctl status agenticge-bot"
```

### Pattern 4: Discord Webhook Startup Alert
**What:** Post a message to a Discord channel via webhook when the bot starts.
**When to use:** In the `on_ready` event handler.
**Example:**
```python
# In bot.py on_ready event
import os
import aiohttp
from discord import Webhook

@bot.event
async def on_ready():
    print(f"Logged in as {bot.user} (ID: {bot.user.id})")

    webhook_url = os.getenv("WEBHOOK_URL")
    if webhook_url:
        async with aiohttp.ClientSession() as session:
            webhook = Webhook.from_url(webhook_url, session=session)
            await webhook.send(
                f"Bot online: {bot.user.name} (started at <t:{int(__import__('time').time())}:F>)",
                username="AgenticGE Status",
            )
```
**Note:** `aiohttp` is already a transitive dependency of `discord.py` -- no additional install needed. Uses discord.py's built-in `Webhook.from_url()`.

### Anti-Patterns to Avoid
- **Running as root:** Never run the bot process as root. Create a dedicated `bot` user.
- **Activating venv in systemd:** Do NOT use `source .venv/bin/activate` in ExecStart. Use absolute paths or `uv run`.
- **Using `Restart=always`:** For a bot that should stop on intentional shutdown, `Restart=on-failure` is correct. `always` would restart even after `systemctl stop`.
- **Storing secrets in the unit file:** Use `EnvironmentFile=` pointing to `.env`, not `Environment=DISCORD_TOKEN=...` in the unit file.
- **Hardcoding paths in systemd:** Use `WorkingDirectory` so relative paths in the Python code work unchanged from development.

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| S3-compatible file transfer | Custom boto3 download script | rclone CLI | rclone handles retries, multipart, progress display. Config is 5 lines. |
| Process supervision | Custom watchdog/restart script | systemd | Handles crash restart, boot startup, logging, status reporting. Battle-tested. |
| Log rotation | Custom logrotate config | systemd journal | Journal handles rotation automatically. `journalctl --vacuum-time=7d` for cleanup. |
| Service user creation | Manual useradd flags | `adduser --system --group bot` | Gets the defaults right (no login shell, no home directory password). |
| Python version management | System Python + manual venv | uv (standalone installer) | Installs Python 3.12 automatically, manages venv, handles lockfile. |
| Webhook HTTP client | Raw `requests` or `urllib` | discord.py `Webhook.from_url()` + aiohttp | Already available as transitive dep. Async-native. Handles Discord's format. |

**Key insight:** Every "infrastructure" component in this phase has a standard tool. The only custom code is the deploy script (glue) and the webhook alert (5 lines in on_ready).

## Common Pitfalls

### Pitfall 1: Wrangler Cannot Upload 326MB Checkpoint
**What goes wrong:** Attempting `wrangler r2 object put` with the checkpoint fails silently or errors -- Wrangler's upload limit is 315MB.
**Why it happens:** Wrangler is designed for Workers scripts and small assets, not large model files.
**How to avoid:** Use rclone for all R2 operations. Configure rclone once, use it for both upload (from dev machine) and download (on VPS).
**Warning signs:** Upload hangs or returns size error.

### Pitfall 2: PyTorch CUDA Wheel Installed on CPU-Only VPS
**What goes wrong:** `uv sync` on the VPS pulls the 2GB+ CUDA wheel instead of the ~200MB CPU wheel, filling disk and wasting bandwidth.
**Why it happens:** The current `pyproject.toml` pins `torch` to `pytorch-cu126` index without platform markers.
**How to avoid:** Add platform markers to `[tool.uv.sources]` so Linux resolves to `pytorch-cpu` and Windows resolves to `pytorch-cu126`. After changing pyproject.toml, regenerate `uv.lock` on the dev machine.
**Warning signs:** `uv sync` takes 10+ minutes or disk usage spikes.

### Pitfall 3: uv.lock Mismatch After pyproject.toml Change
**What goes wrong:** After adding platform markers for PyTorch CPU/CUDA, the existing `uv.lock` is stale. `uv sync` on the VPS may fail or resolve incorrectly.
**Why it happens:** `uv.lock` must be regenerated when index sources change.
**How to avoid:** After modifying `[tool.uv.sources]`, run `uv lock` on the dev machine, commit the updated `uv.lock`, push, then `git pull` on VPS.
**Warning signs:** `uv sync` errors about resolution conflicts or missing wheels.

### Pitfall 4: systemd ExecStart Path Wrong
**What goes wrong:** Service fails to start with "exec format error" or "not found".
**Why it happens:** systemd requires absolute paths in ExecStart. `uv` installed via standalone installer lives at `~/.local/bin/uv`, which is `/home/bot/.local/bin/uv` for the `bot` user.
**How to avoid:** Use the full absolute path: `ExecStart=/home/bot/.local/bin/uv run python scripts/run_bot.py`. Verify with `which uv` as the bot user.
**Warning signs:** `systemctl status` shows exit code 203 (EXEC) or 217 (USER).

### Pitfall 5: WorkingDirectory Not Set in systemd
**What goes wrong:** Bot starts but can't find `checkpoints/best.pt` or `data/processed/tokenizer.json`.
**Why it happens:** `run_bot.py` uses relative paths (from .env defaults). Without `WorkingDirectory`, systemd defaults to `/`.
**How to avoid:** Always set `WorkingDirectory=/home/bot/AgenticGE` in the unit file.
**Warning signs:** FileNotFoundError in journal logs.

### Pitfall 6: .env File Permissions Too Open
**What goes wrong:** Discord token exposed to other users on the system.
**Why it happens:** Default file creation is 644 (world-readable).
**How to avoid:** `chmod 600 .env` and `chown bot:bot .env`. Also set EnvironmentFile permissions to 600.
**Warning signs:** Other system users can read `cat /home/bot/AgenticGE/.env`.

### Pitfall 7: Firewall Blocks Outbound Traffic
**What goes wrong:** Bot can't connect to Discord gateway or R2.
**Why it happens:** Overly restrictive Hetzner Cloud Firewall rules blocking outbound.
**How to avoid:** Hetzner Cloud Firewalls default to allowing all outbound if no outbound rules are set. Only add inbound rules (SSH on port 22). Do not add outbound rules unless specifically needed. Firewalls are stateful -- responses to outbound requests are automatically allowed.
**Warning signs:** Bot starts but immediately disconnects; rclone hangs on download.

### Pitfall 8: Forgetting daemon-reload After Unit File Changes
**What goes wrong:** systemd uses stale version of the service file.
**Why it happens:** systemd caches unit files. Editing the file doesn't take effect until reload.
**How to avoid:** Always run `sudo systemctl daemon-reload` after copying/editing the service file. Include this in the deploy script.
**Warning signs:** Changes to the unit file have no effect; `systemctl status` shows old config.

### Pitfall 9: rclone Config on VPS vs Dev Machine
**What goes wrong:** rclone works on dev machine but not on VPS, or vice versa.
**Why it happens:** rclone config is per-user (`~/.config/rclone/rclone.conf`). Must be set up separately on each machine.
**How to avoid:** Include an `rclone.conf.example` in the repo with placeholder values. Document the setup steps. The deploy script should check for rclone config and fail with a helpful message if missing.
**Warning signs:** `rclone lsd r2:` returns "Failed to create file system" error.

## Code Examples

### rclone Configuration for Cloudflare R2
```ini
# ~/.config/rclone/rclone.conf
[r2]
type = s3
provider = Cloudflare
access_key_id = YOUR_ACCESS_KEY_ID
secret_access_key = YOUR_SECRET_ACCESS_KEY
endpoint = https://YOUR_ACCOUNT_ID.r2.cloudflarestorage.com
acl = private
```
**Source:** [Cloudflare R2 rclone docs](https://developers.cloudflare.com/r2/examples/rclone/)

### R2 Upload Commands (from dev machine)
```bash
# Create bucket (one-time)
rclone mkdir r2:agenticge

# Upload checkpoint and tokenizer
rclone copy checkpoints/best.pt r2:agenticge/ --progress
rclone copy data/processed/tokenizer.json r2:agenticge/ --progress

# Verify
rclone ls r2:agenticge
```

### R2 Download Commands (on VPS)
```bash
# Download to project directories
rclone copy r2:agenticge/best.pt /home/bot/AgenticGE/checkpoints/ --progress
rclone copy r2:agenticge/tokenizer.json /home/bot/AgenticGE/data/processed/ --progress
```

### Hetzner CX22 Provisioning (hcloud CLI)
```bash
# Upload SSH key
hcloud ssh-key create --name deploy-key --public-key-from-file ~/.ssh/id_ed25519.pub

# Create firewall (SSH only inbound, all outbound allowed)
hcloud firewall create --name bot-firewall
hcloud firewall add-rule bot-firewall --direction in --protocol tcp --port 22 --source-ips 0.0.0.0/0 --source-ips ::/0

# Create server
hcloud server create \
  --name agenticge-bot \
  --type cx22 \
  --image ubuntu-24.04 \
  --location hil \
  --ssh-key deploy-key \
  --firewall bot-firewall
```
**Source:** [Hetzner Cloud API docs](https://docs.hetzner.cloud/), [Hetzner Locations](https://docs.hetzner.com/cloud/general/locations/)

### VPS First-Time Setup (as root)
```bash
# Create service user
adduser --system --group --home /home/bot --shell /bin/bash bot

# Install uv for the bot user
su - bot -c 'curl -LsSf https://astral.sh/uv/install.sh | sh'

# Install rclone (system-wide)
curl https://rclone.org/install.sh | sudo bash

# Clone repo
su - bot -c 'git clone https://github.com/YOUR_USER/AgenticGE.git'

# Configure rclone for bot user
su - bot -c 'rclone config'  # Interactive setup for R2
```

### pyproject.toml Platform Markers Update
```toml
# REPLACE the existing [[tool.uv.index]] and [tool.uv.sources] sections:

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true

[[tool.uv.index]]
name = "pytorch-cu126"
url = "https://download.pytorch.org/whl/cu126"
explicit = true

[tool.uv.sources]
torch = [
  { index = "pytorch-cpu", marker = "sys_platform == 'linux'" },
  { index = "pytorch-cu126", marker = "sys_platform == 'win32'" },
]
```

### systemd Service Management Commands
```bash
# Enable and start
sudo systemctl enable agenticge-bot
sudo systemctl start agenticge-bot

# Check status
sudo systemctl status agenticge-bot

# View live logs
journalctl -u agenticge-bot -f

# View recent logs (last 100 lines)
journalctl -u agenticge-bot -n 100

# Restart after deploy
sudo systemctl restart agenticge-bot
```

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|--------------|------------------|--------------|--------|
| pip + venv + requirements.txt | uv + pyproject.toml + uv.lock | 2024-2025 | Deterministic installs, automatic Python management, 10-100x faster |
| PyTorch `--index-url` at install time | uv platform markers in pyproject.toml | 2025 (uv 0.5+) | CPU/CUDA resolved automatically per platform from lockfile |
| Supervisor / screen / tmux | systemd | 2015+ (mainstream) | Built into every modern Linux. No extra install. |
| Custom S3 scripts (boto3) | rclone | 2020+ (R2 support 2022+) | Universal cloud storage CLI. Supports R2 natively. |
| `--torch-backend` flag | Platform markers in `[tool.uv.sources]` | 2025 | `--torch-backend` only works with `uv pip`, not `uv sync`. Markers work with both. |

**Deprecated/outdated:**
- `Restart=always` for application services: Use `Restart=on-failure` to avoid restart loops on intentional stops
- `Type=simple` for Python services: `Type=exec` is more accurate (waits for exec to succeed)
- `source activate` in systemd: Direct path to interpreter or `uv run` is correct

## Open Questions

1. **Exact PyTorch CPU wheel size for 2.10.x on Linux x86_64**
   - What we know: CPU wheels are significantly smaller than CUDA (~200MB vs ~2GB estimate)
   - What's unclear: Exact size of torch-2.10.x+cpu for Linux. Affects 40GB disk budget.
   - Recommendation: Not blocking. 40GB SSD has ample room even with full CUDA wheel. Verify during first deploy.

2. **Whether `uv lock` on Windows generates a lockfile that resolves correctly on Linux**
   - What we know: uv.lock is cross-platform by design and contains resolution markers for different platforms
   - What's unclear: Whether adding platform markers and re-locking on Windows correctly includes Linux CPU wheels
   - Recommendation: After modifying pyproject.toml, run `uv lock` on Windows, inspect the lockfile for CPU torch entries, and verify on VPS.

3. **sudo access for the bot user**
   - What we know: Deploy script needs `sudo` for systemctl commands and copying the service file
   - What's unclear: Whether the bot user should have passwordless sudo for specific commands only
   - Recommendation: Grant bot user passwordless sudo for `systemctl daemon-reload`, `systemctl restart agenticge-bot`, `systemctl enable agenticge-bot`, and `cp` to `/etc/systemd/system/`. Use `/etc/sudoers.d/agenticge-bot` drop-in.

## Validation Architecture

### Test Framework
| Property | Value |
|----------|-------|
| Framework | pytest 9.x + pytest-asyncio 1.x |
| Config file | `pyproject.toml` [tool.pytest.ini_options] |
| Quick run command | `uv run pytest tests/ -x -q` |
| Full suite command | `uv run pytest tests/ -v` |

### Phase Requirements -> Test Map
| Req ID | Behavior | Test Type | Automated Command | File Exists? |
|--------|----------|-----------|-------------------|-------------|
| DEPL-01 | CPU inference completes in under 5 seconds | integration | Manual timing on VPS (model load + generate) | No -- manual verification |
| DEPL-02 | VPS provisioned and accessible | manual-only | SSH connectivity check | No -- manual |
| DEPL-03 | systemd service starts, restarts on failure, logs to journal | smoke | `sudo systemctl status agenticge-bot` + `journalctl` check | No -- manual verification |

### Sampling Rate
- **Per task commit:** `uv run pytest tests/ -x -q` (existing tests still pass)
- **Per wave merge:** `uv run pytest tests/ -v` (full suite)
- **Phase gate:** Existing tests green + manual VPS smoke test (bot responds in Discord)

### Wave 0 Gaps
- No new automated test files needed. This phase is infrastructure/deployment -- validation is manual smoke testing on the VPS.
- Existing tests (`test_bot.py`, `test_inference.py`) cover the bot logic that runs on the VPS. They should remain green after pyproject.toml changes.

## Sources

### Primary (HIGH confidence)
- [uv PyTorch integration](https://docs.astral.sh/uv/guides/integration/pytorch/) -- Platform markers, CPU/CUDA index configuration
- [uv installation](https://docs.astral.sh/uv/getting-started/installation/) -- Standalone Linux installer
- [Cloudflare R2 rclone docs](https://developers.cloudflare.com/r2/examples/rclone/) -- rclone.conf format, commands
- [Cloudflare R2 upload docs](https://developers.cloudflare.com/r2/objects/upload-objects/) -- Wrangler 315MB limit
- [Cloudflare R2 authentication](https://developers.cloudflare.com/r2/api/tokens/) -- API token creation
- [Hetzner Cloud locations](https://docs.hetzner.com/cloud/general/locations/) -- Location code `hil` for Hillsboro
- [systemd.exec man page](https://www.freedesktop.org/software/systemd/man/latest/systemd.exec.html) -- EnvironmentFile, WorkingDirectory, Type

### Secondary (MEDIUM confidence)
- [Hetzner CX22 specs](https://www.vpsbenchmarks.com/hosters/hetzner/plans/cx22) -- 2 vCPU, 4GB RAM, 40GB SSD confirmed
- [systemd Python service gists](https://gist.github.com/ricferr/90583f608f0b0ae9c3cf6833be04ab85) -- ExecStart patterns with venvs
- [discord.py webhook guide](https://gist.github.com/izxxr/086a16bfd52b32b34a587b356bc32584) -- Webhook.from_url with aiohttp

### Tertiary (LOW confidence)
- PyTorch CPU wheel size estimate (~200MB) -- inferred from community reports, not measured directly

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH -- all tools verified against official docs
- Architecture: HIGH -- systemd + uv patterns well-documented, platform markers verified in uv docs
- Pitfalls: HIGH -- Wrangler limit verified (315MB < 326MB checkpoint), PyTorch index handling verified

**Research date:** 2026-03-21
**Valid until:** 2026-04-21 (stable infrastructure, unlikely to change)
