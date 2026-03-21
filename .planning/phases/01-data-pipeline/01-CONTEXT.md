# Phase 1: Data Pipeline and Tokenizer - Context

**Gathered:** 2026-03-21
**Status:** Ready for planning

<domain>
## Phase Boundary

Raw Discord chat export (4 plain-text files, ~460k lines) transformed into validated, tokenized train/val splits ready for model training. Outputs: clean text corpus, trained BPE tokenizer, and binary `train.bin`/`val.bin` files. Model training is Phase 2.

</domain>

<decisions>
## Implementation Decisions

### Data source handling
- **D-01:** All 4 export files are included — 2 server channels (Gorilla Enterprise, Monkey Enterprise) and 2 DM exports. DMs contain the same friend group's speech patterns and add training volume.
- **D-02:** Each message retains its source metadata (channel, timestamp, speaker) through processing. Source channel is not embedded in training tokens but logged in a manifest for analysis.

### Parsing rules
- **D-03:** Export format is DiscordChatExporter plain text. Parse with regex: `\[(\d{1,2}/\d{1,2}/\d{4} \d{1,2}:\d{2} [AP]M)\] (.+)` captures timestamp and username on the header line; all subsequent non-empty lines until the next header or double-newline are message content.
- **D-04:** Multiline messages (multiple lines under one header) are joined with newline preserved — they're a single message from one speaker.

### Noise removal
- **D-05:** Strip entire message blocks from bot users: any username containing `#` followed by digits (catches MEE6#4876, UnbelievaBoat#1046, future bots).
- **D-06:** Strip `{Embed}` blocks — from `{Embed}` line through all subsequent lines until the next blank line. Same treatment for `{Attachments}` blocks.
- **D-07:** Strip messages that are bare URLs only (entire content matches `https?://...` with no other text). Keep messages that contain a URL mixed with text, but remove the URL portion.
- **D-08:** Keep "Deleted User" messages — they still contain group language. Tag speaker as `deleted_user`.
- **D-09:** Keep Unicode emoji as-is (core part of group voice). Strip Discord custom emoji syntax (`<:name:id>` and `<a:name:id>` patterns) down to just `:name:`.
- **D-10:** No minimum message length filter. Single-word/character messages ("no", "?", "wtf") are valid group speech patterns.

### Conversation structure tokens
- **D-11:** Conversation boundary defined by a 30-minute gap between consecutive messages. Messages within 30 minutes of each other belong to the same conversation.
- **D-12:** Token format: `<|start|>` at conversation start, `<|end|>` at conversation end, `<|turn|>` between consecutive messages from different speakers. No turn token between consecutive messages from the same speaker (treat as continuation).
- **D-13:** Speaker tagging via `<|user:username|>` token before each message. Enables per-user analysis (DATA-04) and future per-user voice features (v2).

### Tokenizer training
- **D-14:** Custom BPE via HuggingFace `tokenizers` library. Train on the fully cleaned corpus (after noise removal, before conversation token insertion).
- **D-15:** Target vocabulary size: 6,000 tokens (midpoint of 4k-8k range). Special tokens (`<|start|>`, `<|end|>`, `<|turn|>`, `<|user:*|>`, `<|pad|>`) added to vocabulary after BPE training.
- **D-16:** Pre-tokenizer: whitespace + punctuation splitting (standard BPE pre-tokenizer). No lowercasing — preserve original case as part of speech patterns.

### Train/val split
- **D-17:** 90/10 split by time. Sort all messages chronologically across all source files, last 10% becomes validation set. This tests the model on the most recent speech patterns.
- **D-18:** Output format: `train.bin` and `val.bin` as numpy `uint16` arrays of token IDs (following nanoGPT convention). Tokenizer saved as HuggingFace tokenizer JSON.

### Claude's Discretion
- Exact regex patterns and edge-case handling during parsing
- BPE training hyperparameters (min frequency, byte fallback)
- How to handle the locked DM file if it remains inaccessible
- Data statistics logging format
- Validation sanity checks (spot-check strategy for the 100-sample requirement)

</decisions>

<specifics>
## Specific Ideas

- Follow nanoGPT's `prepare.py` pattern for the final binary output step — keep it familiar
- The data is from DiscordChatExporter (confirmed by header format and `{Embed}`/`{Attachments}` markers)
- Usernames observed: quazaaar, ble_p, lilikois, _nav1_, beezlablob, swagkillerepicwarrior1337, yukuza, silvyahhh, corytsan, changeprofit, billosaur, therealkarp, and ~10 others
- Gorilla Enterprise is the primary data source (~407k lines, ~90% of corpus)

</specifics>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Data pipeline requirements
- `.planning/REQUIREMENTS.md` -- DATA-01 through DATA-05 define all data pipeline requirements
- `.planning/ROADMAP.md` -- Phase 1 success criteria (5 items) define what "done" looks like

### Technology decisions
- `CLAUDE.md` -- Tokenization Strategy section specifies custom BPE with HuggingFace tokenizers, 4k-8k vocab
- `CLAUDE.md` -- Architecture Reference section defines nanoGPT as the model pattern (relevant for output format compatibility)
- `CLAUDE.md` -- Technology Stack section specifies Python 3.12, HuggingFace tokenizers 0.22.x, uv for packaging

### Training data
- `training_data/` -- 4 raw export files in DiscordChatExporter plain-text format

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- None — greenfield project, no existing code

### Established Patterns
- None yet — this phase establishes the first patterns (project structure, Makefile targets, data processing conventions)

### Integration Points
- Output `train.bin` / `val.bin` must be compatible with nanoGPT's data loading (numpy uint16 memmap)
- Trained tokenizer must be loadable for inference in Phase 3 (Discord bot)
- Speaker metadata must be preserved for potential per-user features (v2, PUSR-01/02)

</code_context>

<deferred>
## Deferred Ideas

- Per-user voice generation (training separate user embeddings or user-conditioned generation) -- v2 feature (PUSR-01/02)
- Temperature and sampling parameter controls -- v2 feature (GENR-01/02)
- The locked DM file (`Direct Messages - those who nut...`) may need manual intervention to unlock before processing -- not a blocker, 3 files provide sufficient data

</deferred>

---

*Phase: 01-data-pipeline*
*Context gathered: 2026-03-21*
