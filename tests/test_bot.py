"""Tests for Discord bot handlers, cooldown, and slash command (BOT-01 through BOT-07).

Tests use mocked Discord objects (no real Discord connection). Validates
cooldown logic, @mention handler, DM handler, /speak slash command,
error handling, and the create_bot factory.
"""

import re
import time
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import discord.ext.commands as commands
import pytest


# ---------------------------------------------------------------------------
# Cooldown tests
# ---------------------------------------------------------------------------


class TestCooldown:
    """Per-user cooldown logic: 5-second window, per-user isolation."""

    def setup_method(self):
        """Clear cooldowns between tests."""
        from src.bot.bot import _cooldowns
        _cooldowns.clear()

    def test_new_user_not_on_cooldown(self):
        from src.bot.bot import is_on_cooldown
        assert is_on_cooldown(99999) is False

    def test_user_on_cooldown_after_update(self):
        from src.bot.bot import is_on_cooldown, update_cooldown
        update_cooldown(1)
        assert is_on_cooldown(1) is True

    def test_user_off_cooldown_after_expiry(self):
        from src.bot.bot import is_on_cooldown, update_cooldown
        update_cooldown(1)
        with patch("src.bot.bot.time") as mock_time:
            # Simulate 6 seconds later
            mock_time.monotonic.return_value = time.monotonic() + 6
            assert is_on_cooldown(1) is False

    def test_cooldown_per_user(self):
        from src.bot.bot import is_on_cooldown, update_cooldown
        update_cooldown(1)
        assert is_on_cooldown(2) is False


# ---------------------------------------------------------------------------
# Bot factory test
# ---------------------------------------------------------------------------


class TestCreateBot:
    """create_bot returns a properly configured commands.Bot."""

    def test_returns_bot_instance(self):
        from src.bot.bot import create_bot
        mock_server = AsyncMock()
        bot = create_bot(mock_server)
        assert isinstance(bot, commands.Bot)

    def test_message_content_intent_enabled(self):
        from src.bot.bot import create_bot
        mock_server = AsyncMock()
        bot = create_bot(mock_server)
        assert bot.intents.message_content is True


# ---------------------------------------------------------------------------
# Mention handler tests
# ---------------------------------------------------------------------------


class TestOnMention:
    """@mention handler in server channels."""

    @pytest.fixture
    def bot_and_server(self):
        from src.bot.bot import create_bot, _cooldowns
        _cooldowns.clear()
        mock_server = AsyncMock()
        mock_server.generate_response = AsyncMock(return_value="test response")
        bot = create_bot(mock_server)
        # Set bot.user so mention detection works
        bot._connection.user = MagicMock(spec=discord.User)
        bot._connection.user.id = 123
        bot._connection.user.bot = True
        bot._connection.user.mentioned_in = lambda msg: msg._mentions_bot
        return bot, mock_server

    def _make_message(self, content="hello", mentions_bot=True, is_bot=False,
                      mention_everyone=False, guild=MagicMock()):
        msg = MagicMock(spec=discord.Message)
        msg.author = MagicMock()
        msg.author.bot = is_bot
        msg.author.id = 42
        msg.content = content
        msg.guild = guild
        msg.mention_everyone = mention_everyone
        msg.channel = MagicMock()
        msg.channel.typing = MagicMock(return_value=AsyncMock())
        msg.reply = AsyncMock()
        msg._mentions_bot = mentions_bot
        return msg

    @pytest.mark.asyncio
    async def test_ignores_bot_messages(self, bot_and_server):
        bot, mock_server = bot_and_server
        msg = self._make_message(is_bot=True, mentions_bot=True)

        # Get the on_message listener
        listeners = bot.extra_events.get("on_message", [])
        assert len(listeners) > 0
        handler = listeners[0]

        await handler(msg)
        mock_server.generate_response.assert_not_called()

    @pytest.mark.asyncio
    async def test_ignores_non_mention(self, bot_and_server):
        bot, mock_server = bot_and_server
        msg = self._make_message(mentions_bot=False)

        listeners = bot.extra_events.get("on_message", [])
        handler = listeners[0]

        await handler(msg)
        mock_server.generate_response.assert_not_called()

    @pytest.mark.asyncio
    async def test_responds_to_mention(self, bot_and_server):
        bot, mock_server = bot_and_server
        msg = self._make_message(content="<@123> hello", mentions_bot=True)

        listeners = bot.extra_events.get("on_message", [])
        handler = listeners[0]

        await handler(msg)
        mock_server.generate_response.assert_called_once()
        msg.reply.assert_called_once()

    @pytest.mark.asyncio
    async def test_strips_mention_from_prompt(self, bot_and_server):
        bot, mock_server = bot_and_server
        msg = self._make_message(content="<@123>hello", mentions_bot=True)

        listeners = bot.extra_events.get("on_message", [])
        handler = listeners[0]

        await handler(msg)
        mock_server.generate_response.assert_called_once_with("hello")

    @pytest.mark.asyncio
    async def test_bare_mention_empty_prompt(self, bot_and_server):
        bot, mock_server = bot_and_server
        msg = self._make_message(content="<@123>", mentions_bot=True)

        listeners = bot.extra_events.get("on_message", [])
        handler = listeners[0]

        await handler(msg)
        mock_server.generate_response.assert_called_once_with("")

    @pytest.mark.asyncio
    async def test_ignores_everyone_mention(self, bot_and_server):
        bot, mock_server = bot_and_server
        msg = self._make_message(content="<@123>", mentions_bot=True, mention_everyone=True)

        listeners = bot.extra_events.get("on_message", [])
        handler = listeners[0]

        await handler(msg)
        mock_server.generate_response.assert_not_called()


# ---------------------------------------------------------------------------
# DM handler tests
# ---------------------------------------------------------------------------


class TestDMHandler:
    """DM handler: responds to direct messages."""

    @pytest.fixture
    def bot_and_server(self):
        from src.bot.bot import create_bot, _cooldowns
        _cooldowns.clear()
        mock_server = AsyncMock()
        mock_server.generate_response = AsyncMock(return_value="test response")
        bot = create_bot(mock_server)
        bot._connection.user = MagicMock(spec=discord.User)
        bot._connection.user.id = 123
        bot._connection.user.bot = True
        return bot, mock_server

    def _make_dm_message(self, content="hey there"):
        msg = MagicMock(spec=discord.Message)
        msg.author = MagicMock()
        msg.author.bot = False
        msg.author.id = 42
        msg.content = content
        msg.guild = None  # DMs have no guild
        msg.mention_everyone = False
        msg.channel = MagicMock()
        msg.channel.typing = MagicMock(return_value=AsyncMock())
        msg.reply = AsyncMock()
        return msg

    @pytest.mark.asyncio
    async def test_responds_to_dm(self, bot_and_server):
        bot, mock_server = bot_and_server
        msg = self._make_dm_message("hello bot")

        listeners = bot.extra_events.get("on_message", [])
        handler = listeners[0]

        await handler(msg)
        mock_server.generate_response.assert_called_once()
        msg.reply.assert_called_once()

    @pytest.mark.asyncio
    async def test_dm_uses_full_content(self, bot_and_server):
        bot, mock_server = bot_and_server
        msg = self._make_dm_message("hey there")

        listeners = bot.extra_events.get("on_message", [])
        handler = listeners[0]

        await handler(msg)
        mock_server.generate_response.assert_called_once_with("hey there")


# ---------------------------------------------------------------------------
# Slash command tests
# ---------------------------------------------------------------------------


class TestSlashCommand:
    """The /speak slash command."""

    @pytest.fixture
    def bot_and_server(self):
        from src.bot.bot import create_bot, _cooldowns
        _cooldowns.clear()
        mock_server = AsyncMock()
        mock_server.generate_response = AsyncMock(return_value="generated text")
        bot = create_bot(mock_server)
        return bot, mock_server

    def _make_interaction(self, user_id=42):
        interaction = MagicMock(spec=discord.Interaction)
        interaction.user = MagicMock()
        interaction.user.id = user_id
        interaction.response = MagicMock()
        interaction.response.defer = AsyncMock()
        interaction.response.send_message = AsyncMock()
        interaction.response.is_done.return_value = False
        interaction.followup = MagicMock()
        interaction.followup.send = AsyncMock()
        return interaction

    @pytest.mark.asyncio
    async def test_speak_command_exists(self, bot_and_server):
        bot, _ = bot_and_server
        cmd = bot.tree.get_command("speak")
        assert cmd is not None

    @pytest.mark.asyncio
    async def test_speak_defers_and_responds(self, bot_and_server):
        bot, mock_server = bot_and_server
        cmd = bot.tree.get_command("speak")
        interaction = self._make_interaction()

        await cmd.callback(interaction, prompt="hello")

        interaction.response.defer.assert_called_once_with(thinking=True)
        mock_server.generate_response.assert_called_once_with("hello")
        interaction.followup.send.assert_called_once_with("generated text")

    @pytest.mark.asyncio
    async def test_speak_empty_prompt(self, bot_and_server):
        bot, mock_server = bot_and_server
        cmd = bot.tree.get_command("speak")
        interaction = self._make_interaction()

        await cmd.callback(interaction, prompt="")

        mock_server.generate_response.assert_called_once_with("")


# ---------------------------------------------------------------------------
# Error handling tests
# ---------------------------------------------------------------------------


class TestErrorHandling:
    """Error handling: fallback on generation errors."""

    @pytest.fixture
    def bot_and_server(self):
        from src.bot.bot import create_bot, _cooldowns
        _cooldowns.clear()
        mock_server = AsyncMock()
        mock_server.generate_response = AsyncMock(side_effect=RuntimeError("boom"))
        bot = create_bot(mock_server)
        bot._connection.user = MagicMock(spec=discord.User)
        bot._connection.user.id = 123
        bot._connection.user.bot = True
        return bot, mock_server

    @pytest.mark.asyncio
    async def test_generate_error_sends_fallback_in_slash(self, bot_and_server):
        bot, mock_server = bot_and_server
        cmd = bot.tree.get_command("speak")
        interaction = MagicMock(spec=discord.Interaction)
        interaction.user = MagicMock()
        interaction.user.id = 42
        interaction.response = MagicMock()
        interaction.response.defer = AsyncMock()
        interaction.response.send_message = AsyncMock()
        interaction.response.is_done.return_value = True
        interaction.followup = MagicMock()
        interaction.followup.send = AsyncMock()

        await cmd.callback(interaction, prompt="test")

        # Should have tried to send "bruh" via followup
        interaction.followup.send.assert_called_with("bruh")

    @pytest.mark.asyncio
    async def test_mention_handler_catches_send_error(self, bot_and_server):
        """If message.reply raises, handler does not propagate the error."""
        bot, mock_server = bot_and_server
        # Make generate_response return normally but reply raises
        mock_server.generate_response = AsyncMock(return_value="ok")

        msg = MagicMock(spec=discord.Message)
        msg.author = MagicMock()
        msg.author.bot = False
        msg.author.id = 42
        msg.content = "<@123> test"
        msg.guild = MagicMock()
        msg.mention_everyone = False
        msg.channel = MagicMock()
        msg.channel.typing = MagicMock(return_value=AsyncMock())
        msg.reply = AsyncMock(side_effect=discord.HTTPException(MagicMock(), "error"))
        msg._mentions_bot = True
        # Patch mentioned_in
        bot._connection.user.mentioned_in = lambda m: getattr(m, "_mentions_bot", False)

        listeners = bot.extra_events.get("on_message", [])
        handler = listeners[0]

        # Should not raise
        await handler(msg)
