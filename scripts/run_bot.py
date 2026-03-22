#!/usr/bin/env python
"""Entry point for the Discord bot.

Loads environment from .env, creates ModelServer from checkpoint,
creates the bot, and runs it.
"""

import os
import sys
from pathlib import Path

_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from dotenv import load_dotenv

load_dotenv()

from src.bot.bot import create_bot
from src.bot.inference import ModelServer


def main():
    token = os.environ.get("DISCORD_TOKEN")
    if not token:
        print("ERROR: DISCORD_TOKEN not set. Copy .env.example to .env and fill in your bot token.")
        sys.exit(1)

    checkpoint = os.getenv("CHECKPOINT_PATH", "checkpoints/best.pt")
    tokenizer = os.getenv("TOKENIZER_PATH", "data/processed/tokenizer.json")

    print(f"Loading model from {checkpoint}...")
    model_server = ModelServer(checkpoint, tokenizer)
    print("Model loaded. Starting bot...")

    bot = create_bot(model_server)
    bot.run(token)


if __name__ == "__main__":
    main()
