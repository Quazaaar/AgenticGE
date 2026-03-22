# Phase 3: Discord Bot and Inference - Research

**Researched:** 2026-03-22
**Domain:** discord.py bot + PyTorch CPU inference serving
**Confidence:** HIGH

## Summary

Phase 3 builds the Discord bot that serves model-generated text. The bot responds to @mentions, a `/speak` slash command with prompt input, and DMs. It wraps the existing `generate()` function from Phase 2 in an async-safe executor pattern, loads the model once at startup, and applies output filtering and per-user rate limiting.

The technology is well-understood: discord.py 2.7.x has mature support for slash commands via `app_commands`, async typing indicators, and event-driven message handling. The inference side reuses Phase 2 artifacts directly -- `generate()`, `load_checkpoint()`, `load_tokenizer()`. The main engineering work is gluing these together with proper async patterns, handling the three trigger types uniformly, and implementing the output filtering/sanitization pipeline.

**Primary recommendation:** Use `commands.Bot` (not raw `discord.Client`) for built-in command tree management. Define `/speak` via `@bot.tree.command()`, handle @mentions via `@bot.listen('on_message')`, and run all inference through `asyncio.run_in_executor()` wrapping a `ModelServer` singleton.

<user_constraints>
## User Constraints (from CONTEXT.md)

### Locked Decisions
- **D-01:** Bot responds when @mentioned in any server channel. Responds to any mention (even mid-sentence), not just bare mentions.
- **D-02:** Slash command `/speak` with a `prompt` text input parameter. User types text, bot generates a continuation from that prompt.
- **D-03:** Bot responds to DMs -- same generation behavior as in-channel.
- **D-04:** No prefix commands (!speak). Slash command + @mention covers all use cases.
- **D-05:** All generation is wrapped with `<|start|>` token prefix before any user prompt tokens. This matches training data distribution where every sequence begins with `<|start|>`.
- **D-06:** For @mentions: strip the mention text from the message, use remaining text (if any) as prompt. If bare mention with no text, generate from `<|start|>` alone.
- **D-07:** For slash command `/speak prompt:some text`: tokenize the prompt text with the BPE tokenizer, prepend `<|start|>`, feed as generation prefix.
- **D-08:** For DMs: use the full message text as prompt (same as D-07 behavior).
- **D-09:** Single message per trigger. One generation, one reply.
- **D-10:** Reply directly in-channel (not in threads).
- **D-11:** Response length clamped to 1-500 characters. If model generates more than 500 chars, truncate at the last complete word/sentence boundary under 500.
- **D-12:** If model generates empty or whitespace-only output, retry generation once. If still empty, send a fallback message (e.g., "...").
- **D-13:** Per-user cooldown of 5 seconds between requests (BOT-05). Applies across all trigger types (mention, slash, DM).
- **D-14:** Cooldown message: silently ignore (don't reply with "slow down" -- that's annoying in a friend group).
- **D-15:** On any error during generation, send a brief fallback message instead of crashing or showing tracebacks (BOT-06).
- **D-16:** Typing indicator shown while generating (BOT-03). Use `async with channel.typing():` context manager.
- **D-17:** Strip `@everyone` and `@here` from generated text -- replace with `everyone` and `here` (no ping). This is the only mechanical filter beyond special tokens.
- **D-18:** Strip any leftover special tokens from output: `<|start|>`, `<|end|>`, `<|turn|>`, `<|user:*|>` patterns.
- **D-19:** No URL stripping, no mention stripping, no content moderation. Private friend group trained on their own messages -- filtering kills personality.
- **D-20:** Model loaded once at bot startup as a singleton. Kept in memory for bot lifetime.
- **D-21:** Inference runs in `asyncio.run_in_executor()` thread pool. Event loop stays responsive.
- **D-22:** Use existing `src/model/generate.py:generate()` function and `scripts/train.py:load_checkpoint()` for inference. No new inference code -- reuse Phase 2 artifacts.
- **D-23:** Markov chain fallback (MODL-05) dropped per user request. Phase 3 is GPT-only.

### Claude's Discretion
- Bot token management (python-dotenv or environment variable)
- Exact slash command registration approach
- Fallback message text choices
- Truncation strategy details (word vs sentence boundary)
- Test approach for bot commands (mock discord.py or integration tests)

### Deferred Ideas (OUT OF SCOPE)
- Per-user voice generation via `--user` parameter on slash command -- v2 feature (PUSR-01/02)
- Temperature/top-k as user-adjustable slash command parameters -- v2 feature (GENR-01/02)
- Message history as prompt context for topically relevant responses -- v2 feature (ADVN-02)
- Model hot-reload without bot restart -- v2 feature (ADVN-01)
- Markov chain alternative mode -- dropped entirely, not deferred
</user_constraints>

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|------------------|
| BOT-01 | Bot responds when @mentioned in a Discord channel | `@bot.listen('on_message')` + `bot.user.mentioned_in(message)` check; requires `message_content` privileged intent |
| BOT-02 | Bot responds to a slash command | `@bot.tree.command()` with `/speak` name and `prompt: str` parameter; `interaction.response.defer(thinking=True)` + `interaction.followup.send()` pattern |
| BOT-03 | Bot shows typing indicator while generating response | `async with message.channel.typing():` for mentions/DMs; `interaction.response.defer(thinking=True)` for slash commands (shows "thinking" state) |
| BOT-04 | Generated output clamped to sensible min/max length | 1-500 char clamp per D-11; truncate at word boundary; empty output retry per D-12 |
| BOT-05 | Per-user cooldown prevents spam (5 seconds) | Simple `dict[int, float]` mapping user_id to last request time; silent ignore per D-14 |
| BOT-06 | Bot handles errors gracefully with fallback message | try/except around generate call; send fallback text on any exception; `@bot.tree.error` handler for slash command errors |
| BOT-07 | Basic output filtering strips @everyone/@here and special tokens | Regex strip `@everyone`/`@here`; regex strip `<\|start\|>`, `<\|end\|>`, `<\|turn\|>`, `<\|user:.*?\|>` patterns; no URL or content filtering per D-19 |
</phase_requirements>

## Standard Stack

### Core
| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| discord.py | 2.7.1 | Discord bot framework | De facto Python Discord library. `app_commands` module for slash commands, async-native, mature. Verified on PyPI 2026-03-03. |
| python-dotenv | 1.1.0 | Environment config (.env loading) | Standard for managing bot tokens and config paths. Zero-dependency. Verified on PyPI. |
| torch | 2.10.x | Model inference | Already installed from Phase 2. Used for `generate()` at inference time. |
| tokenizers | 0.22.x | BPE tokenizer | Already installed from Phase 1. Used to encode prompts and decode outputs. |

### Supporting
| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| pytest-asyncio | latest | Async test support | Testing async bot handlers with pytest. Needed for any `async def` test functions. |

### Alternatives Considered
| Instead of | Could Use | Tradeoff |
|------------|-----------|----------|
| python-dotenv | os.environ only | Requires setting env vars externally. python-dotenv reads `.env` file automatically -- simpler for dev. |
| `commands.Bot` | `discord.Client` + manual `CommandTree` | Client requires manual tree setup. Bot does it automatically and adds `process_commands()`. |
| dict-based cooldown | `@commands.cooldown` decorator | Built-in decorator only works with prefix commands, not our mixed trigger model (mentions + slash + DM). dict is simpler and works uniformly. |

**Installation:**
```bash
uv add discord.py python-dotenv
uv add --group dev pytest-asyncio
```

## Architecture Patterns

### Recommended Project Structure
```
src/
├── bot/
│   ├── __init__.py
│   ├── bot.py           # Bot class, event handlers, slash commands
│   ├── inference.py     # ModelServer: load model, async generate wrapper
│   └── filters.py       # Output filtering (special tokens, @everyone/@here, truncation)
├── model/               # (existing) GPT, generate, config
│   ├── __init__.py
│   ├── config.py
│   ├── generate.py
│   └── gpt.py
└── data/                # (existing) tokenizer, prepare, etc.
scripts/
├── run_bot.py           # Entry point: loads .env, creates bot, runs
├── train.py             # (existing)
└── generate.py          # (existing)
```

### Pattern 1: ModelServer Singleton with Async Generation

**What:** A class that loads the model and tokenizer once, exposes a sync `_generate_sync()` method, and wraps it with an async `generate()` that uses `run_in_executor`.
**When to use:** Always. This is the core integration pattern between discord.py's async event loop and PyTorch's blocking inference.

**Example:**
```python
# src/bot/inference.py
import asyncio
import re
import torch
from functools import partial

from src.data.tokenizer import load_tokenizer
from src.model.generate import generate as gpt_generate


class ModelServer:
    def __init__(self, checkpoint_path: str, tokenizer_path: str, device: str = "cpu"):
        # Import load_checkpoint from scripts/train.py
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))
        from train import load_checkpoint

        self.model, self.checkpoint = load_checkpoint(checkpoint_path, device)
        self.model.eval()
        self.tokenizer = load_tokenizer(tokenizer_path)
        self.device = device

        # Cache special token IDs
        self.start_id = self.tokenizer.token_to_id("<|start|>")
        self.end_id = self.tokenizer.token_to_id("<|end|>")

    def _generate_sync(self, prompt: str = "", max_new_tokens: int = 256,
                       temperature: float = 0.8, top_k: int = 40) -> str:
        """Blocking generation -- called in executor thread."""
        # Build seed: always start with <|start|>
        seed_ids = [self.start_id]
        if prompt.strip():
            encoded = self.tokenizer.encode(prompt)
            seed_ids.extend(encoded.ids)

        idx = torch.tensor([seed_ids], dtype=torch.long, device=self.device)
        output = gpt_generate(
            self.model, idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            end_token_id=self.end_id,
        )

        # Decode only generated tokens (skip seed)
        generated_ids = output[0, len(seed_ids):].tolist()
        if self.end_id is not None and self.end_id in generated_ids:
            generated_ids = generated_ids[:generated_ids.index(self.end_id)]

        return self.tokenizer.decode(generated_ids)

    async def generate(self, prompt: str = "", **kwargs) -> str:
        """Async wrapper -- safe to call from discord.py event handlers."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,  # default ThreadPoolExecutor
            partial(self._generate_sync, prompt, **kwargs),
        )
```

### Pattern 2: Unified Trigger Handling

**What:** All three trigger types (mention, slash, DM) extract a prompt string and then call the same generation/filter/reply pipeline.
**When to use:** Always. Avoids duplicating generation and filtering logic across handlers.

**Example:**
```python
# Core generation pipeline (called by all triggers)
async def handle_generation(model_server, prompt, reply_func):
    """
    reply_func: async callable that sends a message string to the user.
    """
    try:
        text = await model_server.generate(prompt)
        text = filter_output(text)
        text = clamp_length(text, max_chars=500)

        if not text.strip():
            # Retry once
            text = await model_server.generate(prompt)
            text = filter_output(text)
            text = clamp_length(text, max_chars=500)

        if not text.strip():
            text = "..."

        await reply_func(text)
    except Exception:
        await reply_func("bruh")
```

### Pattern 3: Slash Command with Deferred Response

**What:** For slash commands, Discord requires a response within 3 seconds. Since inference may take longer, defer the response first (shows "thinking" indicator), then send the actual response via `followup.send()`.
**When to use:** Always for the `/speak` slash command.

**Example:**
```python
@bot.tree.command(name="speak", description="Generate a message")
@app_commands.describe(prompt="Text to continue from (optional)")
async def speak(interaction: discord.Interaction, prompt: str = ""):
    # Check cooldown first
    if is_on_cooldown(interaction.user.id):
        return  # Silent ignore per D-14

    await interaction.response.defer(thinking=True)
    update_cooldown(interaction.user.id)

    text = await model_server.generate(prompt)
    text = filter_output(text)
    text = clamp_length(text, max_chars=500)

    if not text.strip():
        text = await model_server.generate(prompt)
        text = filter_output(text)
        text = clamp_length(text, max_chars=500)
    if not text.strip():
        text = "..."

    await interaction.followup.send(text)
```

### Pattern 4: Mention Handling with Content Stripping

**What:** When bot is @mentioned, strip the mention text (`<@bot_id>`) from message content and use the remainder as prompt.
**When to use:** For the `on_message` handler (BOT-01).

**Example:**
```python
@bot.listen('on_message')
async def on_mention(message: discord.Message):
    if message.author.bot:
        return
    if not bot.user or not bot.user.mentioned_in(message):
        return
    # Don't respond to @everyone/@here
    if message.mention_everyone:
        return

    if is_on_cooldown(message.author.id):
        return

    # Strip bot mention from content to get prompt
    prompt = re.sub(rf'<@!?{bot.user.id}>', '', message.content).strip()

    update_cooldown(message.author.id)

    async with message.channel.typing():
        text = await model_server.generate(prompt)
        text = filter_output(text)
        text = clamp_length(text, max_chars=500)
        # ... retry logic ...

    await message.reply(text, mention_author=False)
```

### Anti-Patterns to Avoid
- **Calling `generate()` directly in async handler:** Blocks the event loop. Always use `run_in_executor()` (ARCHITECTURE.md Anti-Pattern 3).
- **Loading model per request:** 325MB checkpoint takes seconds to load. Load once at startup (ARCHITECTURE.md Anti-Pattern 2).
- **Using `@bot.event` for `on_message`:** Overrides the default handler and breaks `process_commands()`. Use `@bot.listen('on_message')` instead, which stacks.
- **Responding to own messages:** Always check `message.author.bot` first. Without this guard, the bot can trigger itself.
- **Sending typing indicator for slash commands:** Slash commands have their own "thinking" state via `defer(thinking=True)`. Using `channel.typing()` for slash commands is wrong -- the interaction system handles this separately.

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| Slash command framework | Manual HTTP interaction handling | `discord.py app_commands` | Handles registration, parameter parsing, interaction lifecycle automatically |
| Bot token management | Hardcoded strings or custom config parser | `python-dotenv` + `.env` file | Standard, prevents accidental token commits via .gitignore |
| Autoregressive text generation | New generation loop | Existing `src/model/generate.py:generate()` | Already tested, handles temperature/top-k/stop-token (Phase 2 artifact) |
| Model checkpoint loading | Manual weight loading | Existing `scripts/train.py:load_checkpoint()` | Reconstructs GPTConfig from checkpoint, handles device mapping |
| Tokenizer | New tokenizer code | Existing `src/data/tokenizer.py:load_tokenizer()` | Returns the exact tokenizer used during training |

**Key insight:** Nearly all inference logic already exists from Phase 2. This phase is integration work -- connecting existing generation code to Discord event handlers with proper async wrapping, filtering, and error handling.

## Common Pitfalls

### Pitfall 1: Message Content Intent Not Enabled
**What goes wrong:** Bot receives `on_message` events but `message.content` is empty string. Mention detection may partially work (via `message.mentions` list) but prompt extraction fails.
**Why it happens:** Discord made `message_content` a privileged intent in 2022. Without it enabled in both code AND the Developer Portal, content is empty for guild messages.
**How to avoid:** Enable in code: `intents.message_content = True`. Enable in Discord Developer Portal > Bot > Privileged Gateway Intents > Message Content Intent toggle.
**Warning signs:** Bot responds to mentions but always generates from `<|start|>` alone (no user prompt extracted).

### Pitfall 2: Slash Command Not Appearing
**What goes wrong:** `/speak` command does not show up in Discord's command picker.
**Why it happens:** Commands must be synced to Discord's servers via `bot.tree.sync()`. Global commands take up to 1 hour to propagate. Guild-scoped commands appear instantly.
**How to avoid:** In `setup_hook()`, use `tree.copy_global_to(guild=...)` + `tree.sync(guild=...)` for development (instant). Switch to global sync for production.
**Warning signs:** Bot is online, on_message works, but slash command autocomplete shows nothing.

### Pitfall 3: Interaction Response Timeout (3-second limit)
**What goes wrong:** Slash command fails with "This interaction failed" in Discord.
**Why it happens:** Discord requires an initial response within 3 seconds. If inference takes longer (especially on CPU), the interaction expires.
**How to avoid:** Always call `interaction.response.defer(thinking=True)` before starting inference. This gives 15 minutes to send a followup. Then use `interaction.followup.send()` with the result.
**Warning signs:** Slash command works for short prompts but fails for longer generation.

### Pitfall 4: Bot Responding to Itself
**What goes wrong:** Infinite response loop -- bot generates text, sends it, detects its own message as a trigger, generates again.
**Why it happens:** The bot's own messages trigger `on_message`. Without an author check, it processes its own output.
**How to avoid:** First line of `on_message`: `if message.author.bot: return`. Check `message.author.bot`, not `message.author == bot.user` -- this also filters other bots.
**Warning signs:** Bot spams channel immediately after first trigger.

### Pitfall 5: `@everyone`/`@here` in Generated Text
**What goes wrong:** Model generates text containing `@everyone` or `@here`, pinging the entire server.
**Why it happens:** Training data likely contains these mentions. Model reproduces them.
**How to avoid:** Output filter replaces `@everyone` with `everyone` and `@here` with `here` before sending (D-17). Apply this filter AFTER all other processing.
**Warning signs:** First time model generates text with these strings, entire server gets pinged.

### Pitfall 6: Special Tokens in Output
**What goes wrong:** Generated text contains `<|start|>`, `<|end|>`, `<|turn|>`, or `<|user:name|>` literal strings.
**Why it happens:** The tokenizer decodes special token IDs back to their string representation. If generation doesn't stop at `<|end|>`, or if the model generates `<|turn|>` mid-sequence, these appear in text.
**How to avoid:** Regex filter strips all `<|...|>` patterns from decoded text (D-18). Pattern: `r'<\|[^|]*\|>'`.
**Warning signs:** Output contains `<|start|>hello<|turn|>` style artifacts.

### Pitfall 7: Empty Generation After Filtering
**What goes wrong:** Model generates text that is entirely special tokens or whitespace. After filtering, result is empty.
**Why it happens:** Small models with limited training data sometimes produce degenerate outputs, especially with short or empty prompts.
**How to avoid:** D-12 -- retry once. If still empty, send fallback message "...". Check `text.strip()` after filtering, not before.
**Warning signs:** Bot occasionally sends "..." (which is correct fallback behavior, but if frequent, indicates model quality issues).

### Pitfall 8: load_checkpoint Import Path
**What goes wrong:** `ImportError` when bot tries to import `load_checkpoint` from `scripts/train.py`.
**Why it happens:** `scripts/train.py` is not a package module -- it uses `sys.path.insert` for imports. Importing it from `src/bot/` requires the same path manipulation.
**How to avoid:** Either (a) add scripts/ to sys.path before importing, or (b) extract `load_checkpoint` into `src/model/checkpoint.py` so it's a proper package import. Option (b) is cleaner but requires moving code.
**Warning signs:** `ModuleNotFoundError: No module named 'train'` at bot startup.

## Code Examples

### Output Filter Pipeline
```python
# src/bot/filters.py
import re


# Pattern for all special tokens: <|anything|>
SPECIAL_TOKEN_RE = re.compile(r'<\|[^|]*\|>')

# Patterns for dangerous mentions
EVERYONE_RE = re.compile(r'@everyone', re.IGNORECASE)
HERE_RE = re.compile(r'@here', re.IGNORECASE)


def strip_special_tokens(text: str) -> str:
    """Remove <|start|>, <|end|>, <|turn|>, <|user:*|> from text (D-18)."""
    return SPECIAL_TOKEN_RE.sub('', text)


def strip_dangerous_mentions(text: str) -> str:
    """Replace @everyone/@here with safe versions (D-17)."""
    text = EVERYONE_RE.sub('everyone', text)
    text = HERE_RE.sub('here', text)
    return text


def clamp_length(text: str, max_chars: int = 500) -> str:
    """Truncate to max_chars at word boundary (D-11).

    If text exceeds max_chars, find the last space before the limit
    and truncate there. If no space found (single long word), hard cut.
    """
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    last_space = truncated.rfind(' ')
    if last_space > 0:
        return truncated[:last_space]
    return truncated


def filter_output(text: str) -> str:
    """Full output filtering pipeline. Call on all generated text before sending."""
    text = strip_special_tokens(text)
    text = strip_dangerous_mentions(text)
    # Collapse multiple spaces/newlines left by token stripping
    text = re.sub(r'\s+', ' ', text).strip()
    return text
```

### Per-User Cooldown
```python
# Simple dict-based cooldown (D-13, D-14)
import time

_cooldowns: dict[int, float] = {}
COOLDOWN_SECONDS = 5.0


def is_on_cooldown(user_id: int) -> bool:
    """Check if user is on cooldown. Returns True if they should be silently ignored."""
    last = _cooldowns.get(user_id, 0.0)
    return (time.monotonic() - last) < COOLDOWN_SECONDS


def update_cooldown(user_id: int) -> None:
    """Record that a user just made a request."""
    _cooldowns[user_id] = time.monotonic()
```

### Bot Entry Point
```python
# scripts/run_bot.py
import os
import sys
from pathlib import Path

# Add project root to path
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from dotenv import load_dotenv
load_dotenv()

import discord
from discord import app_commands
from discord.ext import commands

from src.bot.inference import ModelServer
from src.bot.filters import filter_output, clamp_length

DISCORD_TOKEN = os.environ["DISCORD_TOKEN"]
CHECKPOINT_PATH = os.getenv("CHECKPOINT_PATH", "checkpoints/best.pt")
TOKENIZER_PATH = os.getenv("TOKENIZER_PATH", "data/processed/tokenizer.json")

intents = discord.Intents.default()
intents.message_content = True  # Privileged -- must enable in Developer Portal

bot = commands.Bot(command_prefix="!", intents=intents)  # prefix unused but required by Bot
model_server: ModelServer  # initialized in setup_hook


@bot.event
async def on_ready():
    print(f"Logged in as {bot.user} (ID: {bot.user.id})")


async def setup_hook():
    global model_server
    model_server = ModelServer(CHECKPOINT_PATH, TOKENIZER_PATH)
    # Sync commands globally (or to guild for dev)
    await bot.tree.sync()

bot.setup_hook = setup_hook

# ... slash command and on_message handlers ...

bot.run(DISCORD_TOKEN)
```

### Intents Configuration
```python
# Required intents for this bot
intents = discord.Intents.default()
intents.message_content = True   # Privileged -- needed for mention prompt extraction

# What each intent provides:
# default() includes: guilds, guild_messages, dm_messages
# message_content: access to message.content (needed for D-06 prompt extraction)
# NOT needed: members, presences, guild_typing (all privileged, unnecessary)
```

### Slash Command Registration Approaches
```python
# DEVELOPMENT: Sync to specific guild (instant, for testing)
async def setup_hook(self):
    MY_GUILD = discord.Object(id=int(os.environ["DEV_GUILD_ID"]))
    self.tree.copy_global_to(guild=MY_GUILD)
    await self.tree.sync(guild=MY_GUILD)

# PRODUCTION: Global sync (takes up to 1 hour to propagate)
async def setup_hook(self):
    await self.tree.sync()
```

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|--------------|------------------|--------------|--------|
| Prefix commands (`!speak`) | Slash commands (`/speak`) via `app_commands` | discord.py 2.0 (2022) | Better UX -- autocomplete, parameter descriptions, discovery |
| `discord.Client` + manual tree | `commands.Bot` with built-in tree | discord.py 2.0 | Less boilerplate, automatic process_commands |
| `@bot.event` for on_message | `@bot.listen('on_message')` | discord.py 2.0 | Allows stacking listeners without breaking command processing |
| Sync inference in handler | `asyncio.run_in_executor()` | Always best practice | Event loop stays responsive during CPU-bound inference |

**Deprecated/outdated:**
- `discord.py` pre-2.0 API (no slash commands, different event model)
- `discord-py-slash-command` third-party library (functionality absorbed into discord.py 2.0+)
- Raw `discord.Client` for bots that need commands (use `commands.Bot` instead)

## Validation Architecture

### Test Framework
| Property | Value |
|----------|-------|
| Framework | pytest 9.x + pytest-asyncio |
| Config file | `pyproject.toml` (`[tool.pytest.ini_options]`) |
| Quick run command | `uv run pytest tests/ -x -q` |
| Full suite command | `uv run pytest tests/ -v` |

### Phase Requirements -> Test Map
| Req ID | Behavior | Test Type | Automated Command | File Exists? |
|--------|----------|-----------|-------------------|-------------|
| BOT-01 | Bot responds to @mention | unit (mock) | `uv run pytest tests/test_bot.py::TestMentionHandler -x` | Wave 0 |
| BOT-02 | Slash command `/speak` generates text | unit (mock) | `uv run pytest tests/test_bot.py::TestSlashCommand -x` | Wave 0 |
| BOT-03 | Typing indicator shown during generation | unit (mock) | `uv run pytest tests/test_bot.py::TestTypingIndicator -x` | Wave 0 |
| BOT-04 | Output clamped to 1-500 chars | unit | `uv run pytest tests/test_filters.py::TestClampLength -x` | Wave 0 |
| BOT-05 | Per-user 5s cooldown, silent ignore | unit | `uv run pytest tests/test_bot.py::TestCooldown -x` | Wave 0 |
| BOT-06 | Error -> fallback message, no traceback | unit (mock) | `uv run pytest tests/test_bot.py::TestErrorHandling -x` | Wave 0 |
| BOT-07 | Strip @everyone/@here and special tokens | unit | `uv run pytest tests/test_filters.py -x` | Wave 0 |

### Sampling Rate
- **Per task commit:** `uv run pytest tests/ -x -q`
- **Per wave merge:** `uv run pytest tests/ -v`
- **Phase gate:** Full suite green before `/gsd:verify-work`

### Wave 0 Gaps
- [ ] `tests/test_filters.py` -- covers BOT-04, BOT-07 (output filtering, length clamping, special token stripping)
- [ ] `tests/test_bot.py` -- covers BOT-01, BOT-02, BOT-03, BOT-05, BOT-06 (bot event handlers with mocked discord.py objects)
- [ ] `pytest-asyncio` dev dependency -- needed for async test functions
- [ ] Test fixtures for mock `discord.Message`, `discord.Interaction` objects

### Testing Strategy (Claude's Discretion)

**Recommendation: Pure unit tests with mocks, not integration tests.**

Rationale:
1. `filters.py` functions are pure Python -- test directly with no mocking needed.
2. `ModelServer._generate_sync()` can be tested with the small model fixture pattern established in `test_generate.py`.
3. Bot handlers should be tested by mocking `discord.Message` and `discord.Interaction` objects using `unittest.mock.AsyncMock`.
4. Actually connecting to Discord in tests is fragile, slow, and requires a real bot token.

Pattern from existing test suite: `tests/test_generate.py` creates a `SMALL_CONFIG` model for fast tests. The bot tests should reuse this pattern for `ModelServer` tests, and mock discord objects for handler tests.

## Open Questions

1. **`load_checkpoint` import location**
   - What we know: Currently in `scripts/train.py`, which uses `sys.path` hacks. `scripts/generate.py` imports it via `sys.path.insert(0, scripts_dir)`.
   - What's unclear: Whether to extract it to `src/model/checkpoint.py` for cleaner imports, or keep the `sys.path` pattern for consistency with Phase 2.
   - Recommendation: Extract to `src/model/checkpoint.py`. It is used by both training and inference and belongs in the shared model package. This is a small refactor (move function, update imports in `scripts/train.py` and `scripts/generate.py`).

2. **`commands.Bot` command_prefix requirement**
   - What we know: `commands.Bot` requires a `command_prefix` even when using only slash commands. Per D-04, no prefix commands.
   - What's unclear: Whether to set an unused prefix or use a different approach.
   - Recommendation: Set `command_prefix="!"` (or any string). It won't conflict since we register no prefix commands. This is standard practice when using Bot only for its tree and event handling.

3. **Guild-scoped vs global slash commands**
   - What we know: Guild-scoped sync is instant (good for dev). Global sync takes up to 1 hour.
   - What's unclear: How to handle the transition from dev to production.
   - Recommendation: Use environment variable `DEV_GUILD_ID`. If set, sync to that guild (dev mode). If unset, sync globally (production). Simple conditional in `setup_hook()`.

## Sources

### Primary (HIGH confidence)
- [discord.py Interactions API Reference](https://discordpy.readthedocs.io/en/stable/interactions/api.html) -- InteractionResponse.defer(), followup.send()
- [discord.py Intents Primer](https://discordpy.readthedocs.io/en/latest/intents.html) -- message_content privileged intent requirements
- [discord.py FAQ](https://discordpy.readthedocs.io/en/stable/faq.html) -- on_message + process_commands, DM handling
- [discord.py app_commands basic example](https://github.com/Rapptz/discord.py/blob/master/examples/app_commands/basic.py) -- official slash command patterns
- [discord.py on PyPI](https://pypi.org/project/discord.py/) -- confirmed 2.7.1 (Mar 2026)
- [python-dotenv on PyPI](https://pypi.org/project/python-dotenv/) -- confirmed 1.1.0+
- Existing codebase: `src/model/generate.py`, `src/data/tokenizer.py`, `scripts/train.py`, `scripts/generate.py` -- direct code review

### Secondary (MEDIUM confidence)
- [discord.py slash command gist (AbstractUmbra)](https://gist.github.com/AbstractUmbra/a9c188797ae194e592efe05fa129c57f) -- verified sync and parameter patterns
- [discord.py Discussion #9749 - Multithreading](https://github.com/Rapptz/discord.py/discussions/9749) -- run_in_executor pattern for blocking inference
- [discord.py Discussion #5969 - Typing indicator](https://github.com/Rapptz/discord.py/discussions/5969) -- typing context manager behavior
- [Discord Message Content Privileged Intent FAQ](https://support-dev.discord.com/hc/en-us/articles/4404772028055-Message-Content-Privileged-Intent-FAQ) -- intent requirements

### Tertiary (LOW confidence)
- None. All findings verified against official docs or codebase.

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH -- discord.py 2.7.1 confirmed, all APIs verified against official docs
- Architecture: HIGH -- patterns directly from ARCHITECTURE.md + discord.py official examples + existing Phase 2 code
- Pitfalls: HIGH -- each pitfall verified against official documentation or well-documented community issues

**Research date:** 2026-03-22
**Valid until:** 2026-04-22 (stable domain, discord.py 2.7.x is current)
