"""Discord bot with @mention, DM, and /speak slash command handlers.

Provides create_bot() factory that wires a ModelServer to Discord events.
Handles cooldown, typing indicators, error fallback, and output filtering.
No model loading here -- ModelServer is injected via create_bot().
"""

import os
import re
import time

import aiohttp
import discord
from discord import Webhook, app_commands
from discord.ext import commands

from src.bot.inference import ModelServer

# ---------------------------------------------------------------------------
# Per-user cooldown (D-13, D-14)
# ---------------------------------------------------------------------------

_cooldowns: dict[int, float] = {}
COOLDOWN_SECONDS = 5.0


def is_on_cooldown(user_id: int) -> bool:
    """Return True if user_id triggered within the last COOLDOWN_SECONDS."""
    last = _cooldowns.get(user_id, 0.0)
    return (time.monotonic() - last) < COOLDOWN_SECONDS


def update_cooldown(user_id: int) -> None:
    """Record that user_id just triggered a generation."""
    _cooldowns[user_id] = time.monotonic()


# ---------------------------------------------------------------------------
# Bot factory
# ---------------------------------------------------------------------------


def create_bot(model_server: ModelServer) -> commands.Bot:
    """Create and configure a Discord bot wired to the given ModelServer.

    Args:
        model_server: ModelServer instance for text generation.

    Returns:
        A fully configured commands.Bot ready to be run with bot.run(token).
    """
    intents = discord.Intents.default()
    intents.message_content = True

    bot = commands.Bot(command_prefix="!", intents=intents)

    # -- Generation helper with content + latency logging (D-12, D-13) --------

    async def _generate_and_log(prompt: str) -> str:
        """Generate a response, logging content and latency (D-12, D-13)."""
        t0 = time.monotonic()
        text = await model_server.generate_response(prompt)
        elapsed = time.monotonic() - t0
        print(f"Generated: {text!r} | latency={elapsed:.2f}s")
        return text

    # -- on_ready event -------------------------------------------------------

    @bot.event
    async def on_ready():
        print(f"Logged in as {bot.user} (ID: {bot.user.id})")

        webhook_url = os.getenv("WEBHOOK_URL")
        if webhook_url:
            try:
                async with aiohttp.ClientSession() as session:
                    webhook = Webhook.from_url(webhook_url, session=session)
                    await webhook.send(
                        f"Bot online: {bot.user.name} (started at <t:{int(time.time())}:F>)",
                        username="AgenticGE Status",
                    )
            except Exception:
                print("Warning: Failed to send startup webhook alert")

    # -- setup_hook: sync slash commands --------------------------------------

    async def setup_hook():
        guild_id = os.getenv("DEV_GUILD_ID")
        if guild_id:
            guild = discord.Object(id=int(guild_id))
            bot.tree.copy_global_to(guild=guild)
            await bot.tree.sync(guild=guild)
        else:
            await bot.tree.sync()

    bot.setup_hook = setup_hook

    # -- /speak slash command (D-02, D-07, BOT-02) ----------------------------

    @bot.tree.command(name="speak", description="Generate a message")
    @app_commands.describe(prompt="Text to continue from (optional)")
    async def speak(interaction: discord.Interaction, prompt: str = ""):
        if is_on_cooldown(interaction.user.id):
            await interaction.response.send_message(
                "...", ephemeral=True, delete_after=0
            )
            return
        await interaction.response.defer(thinking=True)
        update_cooldown(interaction.user.id)
        try:
            text = await _generate_and_log(prompt)
            await interaction.followup.send(text)
        except Exception:
            try:
                await interaction.followup.send("bruh")
            except Exception:
                pass

    # -- @mention and DM handler (D-01, D-03, D-06, D-08, BOT-01) -----------

    @bot.listen("on_message")
    async def on_mention(message: discord.Message):
        if message.author.bot:
            return

        # DM handling (D-03, D-08)
        if message.guild is None:
            if is_on_cooldown(message.author.id):
                return
            update_cooldown(message.author.id)
            try:
                async with message.channel.typing():
                    text = await _generate_and_log(message.content)
                await message.reply(text, mention_author=False)
            except Exception:
                pass
            return

        # Server mention handling (D-01, D-06)
        if not bot.user or not bot.user.mentioned_in(message):
            return
        if message.mention_everyone:
            return
        if is_on_cooldown(message.author.id):
            return

        prompt = re.sub(rf"<@!?{bot.user.id}>", "", message.content).strip()
        update_cooldown(message.author.id)
        try:
            async with message.channel.typing():
                text = await _generate_and_log(prompt)
            await message.reply(text, mention_author=False)
        except Exception:
            pass

    # -- Slash command error handler (BOT-06) ---------------------------------

    @bot.tree.error
    async def on_app_command_error(
        interaction: discord.Interaction, error: app_commands.AppCommandError
    ):
        try:
            if interaction.response.is_done():
                await interaction.followup.send("bruh")
            else:
                await interaction.response.send_message("bruh")
        except Exception:
            pass

    return bot
