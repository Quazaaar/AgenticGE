#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

echo "=== AgenticGE Deploy ==="

# 1. Sync dependencies (production only, no dev deps)
echo "Syncing dependencies..."
uv sync --no-dev

# 2. Download checkpoint from R2 if missing or --force-download
if [ ! -f checkpoints/best.pt ] || [ "${1:-}" = "--force-download" ]; then
    echo "Downloading model artifacts from R2..."
    mkdir -p checkpoints data/processed
    rclone copy r2:agenticge/best.pt checkpoints/ --progress
    rclone copy r2:agenticge/tokenizer.json data/processed/ --progress
    echo "Download complete."
else
    echo "Checkpoint exists, skipping download. Use --force-download to re-download."
fi

# 3. Create .env from template if missing
if [ ! -f .env ]; then
    cp .env.example .env
    chmod 600 .env
    echo ">>> Created .env from template. Edit it with your DISCORD_TOKEN before starting."
    echo ">>> Run this script again after editing .env."
    exit 1
fi

# 4. Install/update systemd service
echo "Installing systemd service..."
sudo cp deploy/agenticge-bot.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable agenticge-bot
sudo systemctl restart agenticge-bot

echo ""
echo "Deploy complete."
echo "  Status:  sudo systemctl status agenticge-bot"
echo "  Logs:    journalctl -u agenticge-bot -f"
