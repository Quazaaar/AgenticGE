---
phase: 03-discord-bot-and-inference
plan: 02
subsystem: discord-bot
tags: [discord.py, asyncio, slash-commands, cooldown, python-dotenv]

requires:
  - phase: 03-discord-bot-and-inference
    plan: 01
    provides: "ModelServer with async generate_response(), output filter pipeline"
provides:
  - "Discord bot with @mention, DM, and /speak slash command handlers"
  - "Per-user 5-second cooldown with silent ignore"
  - "Typing indicator for mentions/DMs, thinking state for slash commands"
  - "Error fallback (bruh) at handler level, never exposes tracebacks"
  - "Entry point script with .env loading and ModelServer initialization"
  - "make bot target for running the bot"
affects: [04-deployment]

tech-stack:
  added: [discord.py, python-dotenv]
  patterns: [bot factory injection, listener-based event handling, ephemeral cooldown response]

key-files:
  created:
    - src/bot/bot.py
    - scripts/run_bot.py
    - tests/test_bot.py
    - .env.example
  modified:
    - Makefile
    - pyproject.toml

key-decisions:
  - "ModelServer injected via create_bot factory rather than global import -- enables testing with mocks"
  - "Cooldown on slash command sends ephemeral auto-deleting message since Discord requires a response"
  - "Handler-level try/except wraps both generation and reply calls to prevent any traceback leaks"

patterns-established:
  - "Bot factory pattern: create_bot(model_server) returns configured commands.Bot"
  - "Listener-based message handling: @bot.listen('on_message') instead of @bot.event to allow stacking"
  - "Mock Discord objects: MagicMock(spec=discord.Message) with _mentions_bot flag for test isolation"

requirements-completed: [BOT-01, BOT-02, BOT-03, BOT-04, BOT-05, BOT-06, BOT-07]

duration: 3min
completed: 2026-03-22
---

# Phase 03 Plan 02: Discord Bot Summary

**Discord bot wired to ModelServer with @mention, DM, and /speak slash command handlers, per-user cooldown, typing indicators, and error fallback**

## Performance

- **Duration:** 3 min
- **Started:** 2026-03-22T02:17:49Z
- **Completed:** 2026-03-22T02:21:04Z
- **Tasks:** 2 of 2
- **Files modified:** 7

## Accomplishments
- Built complete Discord bot with create_bot factory pattern wiring ModelServer to all event handlers
- Implemented @mention handler (strips mention, extracts prompt), DM handler, and /speak slash command with defer/thinking
- Per-user 5-second cooldown with silent ignore on mentions/DMs and ephemeral dismiss on slash commands
- Handler-level error catching prevents tracebacks from leaking to Discord channels
- 19 unit tests covering cooldown, mention handling, DM handling, slash command, and error recovery
- Full test suite green: 163 tests (19 bot + 23 filter + 15 inference + 106 existing)

## Task Commits

Each task was committed atomically:

1. **Task 1: Build bot module with all handlers, cooldown, error handling, and entry point**
   - `df0f581` (test: RED -- failing tests for bot handlers)
   - `554571e` (feat: GREEN -- implementation passing all tests)

_Note: TDD task has RED + GREEN commits_

2. **Task 2: Verify bot works live in Discord** - Human-verified, approved

## Files Created/Modified
- `src/bot/bot.py` - Bot factory with cooldown, @mention handler, DM handler, /speak slash command, error handling
- `scripts/run_bot.py` - Entry point loading .env, ModelServer, bot.run()
- `tests/test_bot.py` - 19 unit tests with mocked Discord objects
- `.env.example` - Template for DISCORD_TOKEN, CHECKPOINT_PATH, TOKENIZER_PATH, DEV_GUILD_ID
- `Makefile` - Added `bot` target
- `pyproject.toml` - Added discord.py, python-dotenv dependencies; asyncio_mode=auto
- `uv.lock` - Updated lockfile

## Decisions Made
- ModelServer injected via create_bot factory rather than global import -- enables testing with mocks
- Cooldown on slash command sends ephemeral auto-deleting message since Discord requires a response
- Handler-level try/except wraps both generation and reply calls to prevent any traceback leaks

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered
None.

## User Setup Required
**External service configuration required before Task 2 checkpoint.** User must:
1. Create Discord Application at https://discord.com/developers/applications
2. Enable "Message Content Intent" under Bot -> Privileged Gateway Intents
3. Copy bot token to `.env` file (`cp .env.example .env`)
4. Generate invite URL (scopes: bot + applications.commands; permissions: Send Messages, Read Message History)
5. Invite bot to test server
6. Optionally set DEV_GUILD_ID in .env for instant slash command sync

## Known Stubs
None - all functions are fully implemented with real logic.

## Task 2: Human Verification — Approved

User created Discord application, configured bot token, invited bot to server, and verified all trigger types work correctly. All BOT-* requirements confirmed working live.

## Next Phase Readiness
- All BOT-* requirements verified working in live Discord
- Bot is ready for deployment work in Phase 04

## Self-Check: PASSED

All 4 created files verified on disk. Both commit hashes (df0f581, 554571e) verified in git log.

---
*Phase: 03-discord-bot-and-inference*
*Completed: 2026-03-22*
