# Phase 3: Discord Bot and Inference - Context

**Gathered:** 2026-03-22
**Status:** Ready for planning

<domain>
## Phase Boundary

Build the Discord bot that serves model-generated responses. Bot responds to @mentions, slash commands (with prompt input), and DMs. Includes rate limiting, error handling, output filtering, and typing indicator. Deployment is Phase 4.

**Scope change from ROADMAP.md:** Markov chain fallback (MODL-05) has been dropped by the user. This phase no longer includes an alternative response mode. MODL-05 should be removed from Phase 3 requirements.

</domain>

<decisions>
## Implementation Decisions

### Bot trigger behavior
- **D-01:** Bot responds when @mentioned in any server channel. Responds to any mention (even mid-sentence), not just bare mentions.
- **D-02:** Slash command `/speak` with a `prompt` text input parameter. User types text, bot generates a continuation from that prompt.
- **D-03:** Bot responds to DMs — same generation behavior as in-channel.
- **D-04:** No prefix commands (!speak). Slash command + @mention covers all use cases.

### Prompt handling
- **D-05:** All generation is wrapped with `<|start|>` token prefix before any user prompt tokens. This matches training data distribution where every sequence begins with `<|start|>`.
- **D-06:** For @mentions: strip the mention text from the message, use remaining text (if any) as prompt. If bare mention with no text, generate from `<|start|>` alone.
- **D-07:** For slash command `/speak prompt:some text`: tokenize the prompt text with the BPE tokenizer, prepend `<|start|>`, feed as generation prefix.
- **D-08:** For DMs: use the full message text as prompt (same as D-07 behavior).

### Response style and length
- **D-09:** Single message per trigger. One generation, one reply.
- **D-10:** Reply directly in-channel (not in threads).
- **D-11:** Response length clamped to 1-500 characters. If model generates more than 500 chars, truncate at the last complete word/sentence boundary under 500.
- **D-12:** If model generates empty or whitespace-only output, retry generation once. If still empty, send a fallback message (e.g., "...").

### Rate limiting
- **D-13:** Per-user cooldown of 5 seconds between requests (BOT-05). Applies across all trigger types (mention, slash, DM).
- **D-14:** Cooldown message: silently ignore (don't reply with "slow down" — that's annoying in a friend group).

### Error handling
- **D-15:** On any error during generation, send a brief fallback message instead of crashing or showing tracebacks (BOT-06).
- **D-16:** Typing indicator shown while generating (BOT-03). Use `async with channel.typing():` context manager.

### Output filtering
- **D-17:** Strip `@everyone` and `@here` from generated text — replace with `everyone` and `here` (no ping). This is the only mechanical filter beyond special tokens.
- **D-18:** Strip any leftover special tokens from output: `<|start|>`, `<|end|>`, `<|turn|>`, `<|user:*|>` patterns.
- **D-19:** No URL stripping, no mention stripping, no content moderation. Private friend group trained on their own messages — filtering kills personality.

### Inference architecture
- **D-20:** Model loaded once at bot startup as a singleton (ARCHITECTURE.md Anti-Pattern 2). Kept in memory for bot lifetime.
- **D-21:** Inference runs in `asyncio.run_in_executor()` thread pool (ARCHITECTURE.md Pattern 2). Event loop stays responsive.
- **D-22:** Use existing `src/model/generate.py:generate()` function and `scripts/train.py:load_checkpoint()` for inference. No new inference code — reuse Phase 2 artifacts.

### Markov chain — REMOVED
- **D-23:** Markov chain fallback (MODL-05) dropped per user request. Phase 3 is GPT-only. MODL-05 should be removed from this phase's requirements.

### Claude's Discretion
- Bot token management (python-dotenv or environment variable)
- Exact slash command registration approach
- Fallback message text choices
- Truncation strategy details (word vs sentence boundary)
- Test approach for bot commands (mock discord.py or integration tests)

</decisions>

<specifics>
## Specific Ideas

- The generate.py script already supports `--prompt` semantics via seed token construction — the bot's inference module should follow the same pattern
- `load_checkpoint()` in `scripts/train.py` already handles model reconstruction from `model_args` in checkpoint — reuse directly
- User wants prompt input on slash command, not just fire-and-forget generation
- Cooldown should be silent (ignore, no "slow down" message) — friend group context

</specifics>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Bot requirements
- `.planning/REQUIREMENTS.md` -- BOT-01 through BOT-07 define all bot requirements. MODL-05 is being dropped.
- `.planning/ROADMAP.md` -- Phase 3 success criteria (5 items, minus Markov chain)

### Architecture patterns
- `.planning/research/ARCHITECTURE.md` -- Pattern 2 (executor-based async inference), Anti-Pattern 2/3 (model loading, sync inference), Integration Points table
- `.planning/research/ARCHITECTURE.md` -- ModelServer class example code in Pattern 2

### Technology decisions
- `CLAUDE.md` -- Technology Stack: discord.py 2.7.x, python-dotenv
- `CLAUDE.md` -- Deployment Strategy: cheap VPS, CPU inference

### Phase 2 outputs (consumed by this phase)
- `checkpoints/best.pt` -- trained model checkpoint (325.7MB)
- `data/processed/tokenizer.json` -- 6,050-vocab BPE tokenizer
- `src/model/gpt.py` -- GPT class (shared between training and inference)
- `src/model/config.py` -- GPTConfig dataclass
- `src/model/generate.py` -- `generate()` function with temperature/top-k/stop-token
- `src/data/tokenizer.py` -- `load_tokenizer()` function
- `scripts/train.py` -- `load_checkpoint()` function for model reconstruction

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `src/model/generate.py:generate()` — autoregressive generation with temperature, top-k, stop-token support. Bot calls this directly.
- `scripts/train.py:load_checkpoint()` — reconstructs GPTConfig + GPT model from checkpoint dict. Bot uses this at startup.
- `src/data/tokenizer.py:load_tokenizer()` — loads trained BPE tokenizer for encoding prompts and decoding output.
- `src/model/config.py:GPTConfig` — model config dataclass, stored in checkpoint.
- `Makefile` — established pattern for targets. Add `bot` target.

### Established Patterns
- `src/` layout with `__init__.py` packages
- `scripts/` for entry-point scripts
- `uv run` for all Python commands
- TDD with pytest, integration tests marked `@pytest.mark.integration`
- `sys.path.insert(0, project_root)` pattern in scripts for imports

### Integration Points
- Bot imports `GPT`, `GPTConfig` from `src.model`
- Bot imports `generate` from `src.model.generate`
- Bot imports `load_tokenizer` from `src.data.tokenizer`
- Bot imports `load_checkpoint` from `scripts.train` (or refactor to `src/`)
- Special tokens: `<|start|>=6000`, `<|end|>=6001` (from tokenizer)
- Checkpoint path: `checkpoints/best.pt` (default from scripts/generate.py)

</code_context>

<deferred>
## Deferred Ideas

- Per-user voice generation via `--user` parameter on slash command — v2 feature (PUSR-01/02)
- Temperature/top-k as user-adjustable slash command parameters — v2 feature (GENR-01/02)
- Message history as prompt context for topically relevant responses — v2 feature (ADVN-02)
- Model hot-reload without bot restart — v2 feature (ADVN-01)
- Markov chain alternative mode — dropped entirely, not deferred

</deferred>

---

*Phase: 03-discord-bot-and-inference*
*Context gathered: 2026-03-22*
