# Phase 1: Data Pipeline and Tokenizer - Research

**Researched:** 2026-03-21
**Domain:** Text data preprocessing, BPE tokenization, nanoGPT-compatible binary output
**Confidence:** HIGH

## Summary

Phase 1 transforms ~152k Discord messages (744k lines across 4 DiscordChatExporter plain-text files) into tokenized binary training data. The pipeline has three distinct stages: (1) parse the export format and strip noise, (2) train a custom BPE tokenizer on the cleaned corpus, and (3) encode and split into nanoGPT-compatible `train.bin`/`val.bin` files.

The data is well-structured with a consistent export format. The parsing regex from CONTEXT.md (D-03) is correct for the observed format. Key complexity lies in noise removal -- there are **10 distinct bot accounts** (not just MEE6 and UnbelievaBoat), multiple block types to strip (`{Embed}`, `{Attachments}`, `{Reactions}`, `{Stickers}`), ~195 system messages, and edge cases like "(pinned)" username annotations. The "locked" DM file is actually accessible (284k lines, 64.8k messages).

**Primary recommendation:** Build as a single-pass Python script following nanoGPT's `prepare.py` pattern. Parse all 4 files, clean, merge chronologically, train BPE tokenizer, encode, split 90/10 by time, save as uint16 numpy arrays. No external dependencies beyond `tokenizers` and `numpy`.

<user_constraints>
## User Constraints (from CONTEXT.md)

### Locked Decisions
- **D-01:** All 4 export files are included -- 2 server channels (Gorilla Enterprise, Monkey Enterprise) and 2 DM exports. DMs contain the same friend group's speech patterns and add training volume.
- **D-02:** Each message retains its source metadata (channel, timestamp, speaker) through processing. Source channel is not embedded in training tokens but logged in a manifest for analysis.
- **D-03:** Export format is DiscordChatExporter plain text. Parse with regex: `\[(\d{1,2}/\d{1,2}/\d{4} \d{1,2}:\d{2} [AP]M)\] (.+)` captures timestamp and username on the header line; all subsequent non-empty lines until the next header or double-newline are message content.
- **D-04:** Multiline messages (multiple lines under one header) are joined with newline preserved -- they're a single message from one speaker.
- **D-05:** Strip entire message blocks from bot users: any username containing `#` followed by digits (catches MEE6#4876, UnbelievaBoat#1046, future bots).
- **D-06:** Strip `{Embed}` blocks -- from `{Embed}` line through all subsequent lines until the next blank line. Same treatment for `{Attachments}` blocks.
- **D-07:** Strip messages that are bare URLs only (entire content matches `https?://...` with no other text). Keep messages that contain a URL mixed with text, but remove the URL portion.
- **D-08:** Keep "Deleted User" messages -- they still contain group language. Tag speaker as `deleted_user`.
- **D-09:** Keep Unicode emoji as-is (core part of group voice). Strip Discord custom emoji syntax (`<:name:id>` and `<a:name:id>` patterns) down to just `:name:`.
- **D-10:** No minimum message length filter. Single-word/character messages ("no", "?", "wtf") are valid group speech patterns.
- **D-11:** Conversation boundary defined by a 30-minute gap between consecutive messages. Messages within 30 minutes of each other belong to the same conversation.
- **D-12:** Token format: `<|start|>` at conversation start, `<|end|>` at conversation end, `<|turn|>` between consecutive messages from different speakers. No turn token between consecutive messages from the same speaker (treat as continuation).
- **D-13:** Speaker tagging via `<|user:username|>` token before each message. Enables per-user analysis (DATA-04) and future per-user voice features (v2).
- **D-14:** Custom BPE via HuggingFace `tokenizers` library. Train on the fully cleaned corpus (after noise removal, before conversation token insertion).
- **D-15:** Target vocabulary size: 6,000 tokens (midpoint of 4k-8k range). Special tokens (`<|start|>`, `<|end|>`, `<|turn|>`, `<|user:*|>`, `<|pad|>`) added to vocabulary after BPE training.
- **D-16:** Pre-tokenizer: whitespace + punctuation splitting (standard BPE pre-tokenizer). No lowercasing -- preserve original case as part of speech patterns.
- **D-17:** 90/10 split by time. Sort all messages chronologically across all source files, last 10% becomes validation set. This tests the model on the most recent speech patterns.
- **D-18:** Output format: `train.bin` and `val.bin` as numpy `uint16` arrays of token IDs (following nanoGPT convention). Tokenizer saved as HuggingFace tokenizer JSON.

### Claude's Discretion
- Exact regex patterns and edge-case handling during parsing
- BPE training hyperparameters (min frequency, byte fallback)
- How to handle the locked DM file if it remains inaccessible
- Data statistics logging format
- Validation sanity checks (spot-check strategy for the 100-sample requirement)

### Deferred Ideas (OUT OF SCOPE)
- Per-user voice generation (training separate user embeddings or user-conditioned generation) -- v2 feature (PUSR-01/02)
- Temperature and sampling parameter controls -- v2 feature (GENR-01/02)
- The locked DM file (`Direct Messages - those who nut...`) may need manual intervention to unlock before processing -- not a blocker, 3 files provide sufficient data
</user_constraints>

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|------------------|
| DATA-01 | Preprocessing pipeline parses raw plain-text Discord export into clean, training-ready format | Parsing regex verified against actual data format. Four block types to strip ({Embed}, {Attachments}, {Reactions}, {Stickers}). 10 bot accounts identified. System messages (195 total) and "(pinned)" annotations documented. |
| DATA-02 | System messages, bot commands, and noise stripped from training data | Complete bot list identified (10 bots, ~2.9k messages). Noise categories enumerated: embeds (23.3k), reactions/stickers (946), system messages (195), bare URLs. |
| DATA-03 | Custom BPE tokenizer trained on chat corpus with 4k-8k vocabulary | HuggingFace tokenizers 0.22.2 API verified. BpeTrainer parameters documented. Special token addition workflow confirmed. Vocab size 6,000 per D-15. |
| DATA-04 | Messages tagged by speaker to enable per-user data splitting | 30+ unique speakers identified with message counts. Speaker tagging via `<\|user:username\|>` token (D-13). Username normalization rules needed for edge cases. |
| DATA-05 | Training/validation split by time (not random) for overfitting detection | Data spans June 2022 to March 2026. 90/10 chronological split (D-17). All 4 files must be merged and sorted by timestamp before splitting. |
</phase_requirements>

## Standard Stack

### Core
| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| tokenizers | 0.22.2 | Custom BPE tokenizer training | Rust-backed, fast. Train custom vocab on chat corpus. Standalone -- no `transformers` dependency. Verified on PyPI. |
| numpy | 2.x | Binary output arrays | uint16 memmap arrays for nanoGPT compatibility. PyTorch dependency anyway. |

### Supporting
| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| python-dotenv | latest | Environment config | Not needed this phase -- no secrets. |

### Not Needed This Phase
| Library | Why Not |
|---------|---------|
| PyTorch | No model work in Phase 1. |
| datasets (HuggingFace) | Overkill for 4 text files. Plain Python file I/O is simpler. |
| wandb | Training-phase tool. |

**Installation:**
```bash
uv add tokenizers numpy
uv add --dev pytest ruff
```

**Version verification:** tokenizers 0.22.2 confirmed via `pip index versions tokenizers` on 2026-03-21.

## Architecture Patterns

### Recommended Project Structure
```
src/
  data/
    parse.py           # Stage 1: Parse DiscordChatExporter format, strip noise
    tokenizer.py       # Stage 2: Train BPE tokenizer on cleaned corpus
    prepare.py         # Stage 3: Encode, split, write train.bin/val.bin
data/
  raw/                 # Symlink or copy of training_data/ (gitignored)
  processed/
    corpus.txt         # Cleaned text (intermediate, gitignored)
    tokenizer.json     # Trained BPE tokenizer (committed)
    train.bin           # Training split (gitignored)
    val.bin             # Validation split (gitignored)
    manifest.json       # Per-message metadata: speaker, timestamp, source channel
    stats.json          # Corpus statistics: message counts, user distributions, vocab coverage
tests/
  test_parse.py        # Parser unit tests
  test_tokenizer.py    # Tokenizer sanity checks
Makefile               # make prepare-data, make train-tokenizer, make stats
```

### Pattern 1: Message Parsing (Stage 1)
**What:** Parse DiscordChatExporter plain-text format into structured message objects.
**When to use:** First stage of the pipeline.
**Example:**
```python
import re
from dataclasses import dataclass
from datetime import datetime

@dataclass
class Message:
    timestamp: datetime
    speaker: str
    content: str
    source_file: str

HEADER_RE = re.compile(
    r"^\[(\d{1,2}/\d{1,2}/\d{4} \d{1,2}:\d{2} [AP]M)\] (.+)$"
)

def parse_file(filepath: str) -> list[Message]:
    """Parse a DiscordChatExporter plain-text file into Message objects."""
    messages = []
    current_header = None
    content_lines = []

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            header_match = HEADER_RE.match(line)

            if header_match:
                # Flush previous message
                if current_header:
                    messages.append(_build_message(
                        current_header, content_lines, filepath
                    ))
                current_header = header_match
                content_lines = []
            elif current_header is not None:
                content_lines.append(line)

    # Flush last message
    if current_header:
        messages.append(_build_message(current_header, content_lines, filepath))

    return messages
```

### Pattern 2: Noise Removal Pipeline
**What:** Chain of filter functions applied to each message.
**When to use:** After parsing, before tokenizer training.
**Example:**
```python
# Filters return None to drop a message, or modified Message to keep it
def is_bot(msg: Message) -> bool:
    return bool(re.search(r"#\d+", msg.speaker))

def is_system_message(msg: Message) -> bool:
    system_patterns = [
        "Added .+ to the group",
        "Left the group",
        "Changed the channel name",
        "Pinned a message",
        "Started a call",
    ]
    return any(re.match(p, msg.content) for p in system_patterns)

def strip_embed_blocks(content: str) -> str:
    """Remove {Embed}, {Attachments}, {Reactions}, {Stickers} blocks."""
    # These blocks start with the marker and continue until blank line
    ...

def strip_bare_urls(content: str) -> str | None:
    """Return None if content is only a URL, else strip URLs from mixed content."""
    ...

def strip_custom_emoji(content: str) -> str:
    """Convert <:name:id> and <a:name:id> to :name:"""
    return re.sub(r"<a?:(\w+):\d+>", r":\1:", content)
```

### Pattern 3: Conversation Structure Assembly
**What:** Group messages into conversations based on 30-minute gap rule, insert structure tokens.
**When to use:** After noise removal, during final corpus assembly for tokenization input.
**Example:**
```python
def assemble_conversations(messages: list[Message]) -> str:
    """Build corpus with conversation structure tokens."""
    lines = []
    prev_time = None
    prev_speaker = None

    for msg in messages:
        gap = (msg.timestamp - prev_time).total_seconds() if prev_time else float("inf")

        if gap > 1800:  # 30 minutes
            if prev_time is not None:
                lines.append("<|end|>")
            lines.append("<|start|>")
            prev_speaker = None

        if msg.speaker != prev_speaker:
            lines.append("<|turn|>" if prev_speaker is not None else "")
            lines.append(f"<|user:{msg.speaker}|>")

        lines.append(msg.content)
        prev_time = msg.timestamp
        prev_speaker = msg.speaker

    if prev_time is not None:
        lines.append("<|end|>")

    return "\n".join(lines)
```

### Pattern 4: BPE Tokenizer Training
**What:** Train custom BPE on cleaned corpus, add special tokens.
**When to use:** Stage 2, after clean corpus is written.
**Example:**
```python
# Source: HuggingFace tokenizers quicktour
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

def train_tokenizer(corpus_path: str, output_path: str, vocab_size: int = 6000):
    tokenizer = Tokenizer(BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = Whitespace()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|unk|>", "<|pad|>"],
        show_progress=True,
    )

    tokenizer.train([corpus_path], trainer)

    # Add conversation structure special tokens AFTER training
    special_tokens = ["<|start|>", "<|end|>", "<|turn|>"]
    # Add per-user tokens for all observed speakers
    for username in get_all_speakers():
        special_tokens.append(f"<|user:{username}|>")
    tokenizer.add_special_tokens(special_tokens)

    tokenizer.save(output_path)
    return tokenizer
```

### Pattern 5: Binary Output (nanoGPT-compatible)
**What:** Encode corpus to token IDs, split by time, save as uint16 numpy arrays.
**When to use:** Stage 3, final output.
**Example:**
```python
import numpy as np

def prepare_binary(tokenizer_path: str, corpus_with_tokens: str, split_ratio: float = 0.9):
    tokenizer = Tokenizer.from_file(tokenizer_path)
    encoded = tokenizer.encode(corpus_with_tokens)
    ids = np.array(encoded.ids, dtype=np.uint16)

    # Verify vocab fits in uint16 (max 65535)
    assert tokenizer.get_vocab_size() < 65536

    split_idx = int(len(ids) * split_ratio)
    train_ids = ids[:split_idx]
    val_ids = ids[split_idx:]

    train_ids.tofile("data/processed/train.bin")
    val_ids.tofile("data/processed/val.bin")
```

### Anti-Patterns to Avoid
- **Loading all files into memory as one string:** Parse file-by-file, merge message lists, then sort. The total data is small (~20MB text) but building good habits matters.
- **Training tokenizer on text WITH conversation tokens:** D-14 explicitly says train on cleaned corpus BEFORE conversation token insertion. Structure tokens should be added as special tokens after BPE training, not learned via BPE merges.
- **Random train/val split:** D-17 requires chronological split. Random split leaks future language patterns into training.
- **Using `Whitespace` pre-tokenizer for BPE with punctuation-heavy chat data:** The `Whitespace` pre-tokenizer in HuggingFace tokenizers splits on `\w+|[^\w\s]+` which separates punctuation. This is the correct choice per D-16 -- it ensures punctuation marks like "?" and "!" don't merge with adjacent words during BPE training.

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| BPE tokenizer training | Custom BPE merge algorithm | `tokenizers.BpeTrainer` | BPE implementation is subtle (tie-breaking, unicode handling). HuggingFace's Rust implementation is fast and battle-tested. |
| Tokenizer serialization | Custom save/load format | `tokenizer.save()` / `Tokenizer.from_file()` | JSON format is portable, loadable in Phase 3 inference. |
| Binary array I/O | Custom binary format | `numpy.ndarray.tofile()` / `np.memmap()` | nanoGPT uses numpy memmap. Compatibility requires this exact format. |
| Datetime parsing | Manual string splitting | `datetime.strptime` with `%m/%d/%Y %I:%M %p` | Handles AM/PM, single-digit months/days correctly. |

**Key insight:** The data pipeline itself is custom (must be, for this specific export format), but the tokenizer and output format must use standard tools for downstream compatibility.

## Common Pitfalls

### Pitfall 1: Missing Bot Accounts
**What goes wrong:** D-05 says filter usernames containing `#` followed by digits, but the actual data has 10 bot accounts, not just 2. Some bots have unexpected names.
**Why it happens:** The scouting report mentioned only MEE6 and UnbelievaBoat. Actual data has Wordle#2092 (1,068 messages), OcelotBOT#7126 (891), Vexera#8487 (435), YAGPDB.xyz#8760 (270), Activities#3305 (22), Thug Shaker#5697 (65), Viggle#6074 (7), DomoAI#7882 (1), BoxBot#7194 (1), Whiteboard#6557 (2), Putt Party#4538 (1), Hangout FM#2211 (1), Farm Merge Valley#1040 (1).
**How to avoid:** The `#\d+` pattern in D-05 correctly catches ALL of these. Validate by logging filtered-out usernames.
**Warning signs:** Bot-style content in cleaned corpus (e.g., "GG @Bruh Joe, you just advanced to level 1!").

### Pitfall 2: Discord's "clyde" Bot Has No Discriminator
**What goes wrong:** `clyde` (389 messages) is Discord's built-in AI bot. It has NO `#NNNN` discriminator, so D-05's filter won't catch it.
**Why it happens:** Discord removed discriminators from user accounts and some system bots. Clyde is one such bot.
**How to avoid:** Add `clyde` to an explicit bot username list alongside the `#\d+` regex pattern. Verify by checking clyde's message content -- it reads like AI responses ("just be yourself and be patient, it'll happen eventually").
**Warning signs:** Suspiciously helpful/generic messages from "clyde" in the cleaned corpus.

### Pitfall 3: "(pinned)" Username Annotations
**What goes wrong:** 23 messages have usernames like `lilikois (pinned)`, `quazaaar (pinned)`. These represent the user pinning a message, creating a system message, not a real chat message.
**Why it happens:** DiscordChatExporter appends "(pinned)" to the username in the header line when a pin action is recorded.
**How to avoid:** Treat `username (pinned)` lines as system messages and strip them. The content is the pinned message text which already appears elsewhere in the export.
**Warning signs:** Duplicate messages in corpus (the pinned message content appears twice -- once as the original, once in the pin record).

### Pitfall 4: System Messages in DM Files
**What goes wrong:** DM files contain system messages like "Added X to the group", "Left the group", "Changed the channel name" that look like regular messages (same header format, real usernames).
**Why it happens:** DiscordChatExporter records these actions with the acting user's name. There are 195 such messages.
**How to avoid:** Filter by content pattern matching: `Added .+ to the group`, `Left the group`, `Changed the channel name`, `Pinned a message`, `Started a call`.
**Warning signs:** Grammatically weird "messages" that describe actions rather than speech.

### Pitfall 5: Empty Messages Before Block Markers
**What goes wrong:** Many messages have empty content followed by `{Attachments}` or `{Stickers}` -- the user posted only an image/sticker with no text. After stripping the block, you're left with an empty message.
**Why it happens:** The export format records the header line even when the message body is just a media attachment.
**How to avoid:** After all noise removal, drop messages with empty or whitespace-only content.
**Warning signs:** Empty strings or whitespace-only entries in the message list.

### Pitfall 6: {Reactions} and {Stickers} Blocks Not Mentioned in D-06
**What goes wrong:** D-06 only mentions `{Embed}` and `{Attachments}` blocks. The data also contains `{Reactions}` (946 occurrences) and `{Stickers}` blocks that follow the same format.
**Why it happens:** These were not observed during initial scouting.
**How to avoid:** Extend D-06's strip logic to cover ALL block types: `{Embed}`, `{Attachments}`, `{Reactions}`, `{Stickers}`. They all follow the same pattern: marker line followed by content lines until blank line.
**Warning signs:** Emoji reactions (e.g., bare emoji characters) or sticker URLs appearing in cleaned corpus.

### Pitfall 7: Tokenizer Trained WITH Special Tokens
**What goes wrong:** If you include `<|start|>`, `<|end|>`, `<|turn|>`, and `<|user:X|>` tokens in the BPE training corpus, BPE may fragment them into subwords (e.g., `<|`, `start`, `|>`). They need to be atomic.
**Why it happens:** Misreading D-14 -- it says train on cleaned corpus BEFORE conversation token insertion.
**How to avoid:** Two-phase approach: (1) Train BPE on clean text only, (2) Add special tokens via `tokenizer.add_special_tokens()` after training. Then assemble the final tokenized corpus by encoding text segments and inserting special token IDs at boundaries.
**Warning signs:** Special token strings appearing fragmented in tokenizer vocabulary.

### Pitfall 8: Chronological Merge Across Files With Overlapping Time Ranges
**What goes wrong:** The 4 files cover overlapping time periods (Gorilla Enterprise: Jun 2022 - Mar 2026, DMs: Apr 2023 - Mar 2026, etc.). A simple "process file 1, then file 2" approach produces non-chronological ordering.
**Why it happens:** Messages from different channels were happening simultaneously.
**How to avoid:** Parse ALL files first, merge into a single list, sort by timestamp, THEN apply the 30-minute conversation boundary logic.
**Warning signs:** Conversation boundaries in the middle of active discussions because messages from different files weren't interleaved.

### Pitfall 9: Encoding Approach for Special Tokens
**What goes wrong:** If you encode the entire assembled corpus (with conversation tokens already inserted as text), HuggingFace tokenizer will try to encode `<|start|>` as regular text, not as a special token.
**Why it happens:** `tokenizer.encode()` by default does not recognize special tokens in the input text unless explicitly configured.
**How to avoid:** Either (a) encode text segments separately and insert special token IDs manually, or (b) use `tokenizer.encode(..., add_special_tokens=True)` with properly configured post-processor. Approach (a) is more explicit and less error-prone.
**Warning signs:** Special token strings being encoded as multiple subword tokens instead of single IDs.

### Pitfall 10: uint16 Overflow With Dynamic User Tokens
**What goes wrong:** Each unique speaker gets a `<|user:username|>` token. With 6,000 BPE vocab + ~35 speakers + 5 structure tokens, total vocab is ~6,040 -- well within uint16 (max 65,535). Not a real risk here, but must verify.
**Why it happens:** nanoGPT uses uint16 arrays.
**How to avoid:** Assert `tokenizer.get_vocab_size() < 65536` before writing binary files.
**Warning signs:** Token IDs exceeding 65535 (won't happen at this scale, but good to check).

## Code Examples

### Complete Parsing Regex (Verified Against Data)
```python
# Source: Verified against actual DiscordChatExporter output in training_data/
import re
from datetime import datetime

HEADER_RE = re.compile(
    r"^\[(\d{1,2}/\d{1,2}/\d{4} \d{1,2}:\d{2} [AP]M)\] (.+)$"
)

# Verified examples from data:
# "[6/3/2022 7:35 PM] Deleted User"    -> ("6/3/2022 7:35 PM", "Deleted User")
# "[3/14/2024 10:43 PM] MEE6#4876"     -> ("3/14/2024 10:43 PM", "MEE6#4876")
# "[2/7/2026 11:18 PM] quazaaar (pinned)" -> ("2/7/2026 11:18 PM", "quazaaar (pinned)")

def parse_timestamp(ts_str: str) -> datetime:
    return datetime.strptime(ts_str, "%m/%d/%Y %I:%M %p")
```

### Bot Detection
```python
BOT_RE = re.compile(r"#\d+")
KNOWN_BOTS_WITHOUT_DISCRIMINATOR = {"clyde"}

def is_bot(speaker: str) -> bool:
    base_name = speaker.replace(" (pinned)", "").strip().lower()
    return bool(BOT_RE.search(speaker)) or base_name in KNOWN_BOTS_WITHOUT_DISCRIMINATOR
```

### Block Stripping
```python
BLOCK_MARKERS = {"{Embed}", "{Attachments}", "{Reactions}", "{Stickers}"}

def strip_blocks(content_lines: list[str]) -> list[str]:
    """Remove {Embed}, {Attachments}, {Reactions}, {Stickers} blocks from content lines.

    A block starts with the marker line and continues until a blank line.
    """
    result = []
    in_block = False

    for line in content_lines:
        stripped = line.strip()
        if stripped in BLOCK_MARKERS:
            in_block = True
            continue
        if in_block:
            if stripped == "":
                in_block = False
            continue
        result.append(line)

    return result
```

### Bare URL Detection
```python
URL_RE = re.compile(r"https?://\S+")

def process_urls(content: str) -> str | None:
    """Return None if content is bare URL(s), else strip URLs from mixed text."""
    # Remove URLs
    cleaned = URL_RE.sub("", content).strip()
    if not cleaned:
        return None  # Message was only URL(s)
    return cleaned
```

### BPE Training Configuration
```python
# Source: HuggingFace tokenizers docs (https://huggingface.co/docs/tokenizers/en/quicktour)
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

tokenizer = Tokenizer(BPE(unk_token="<|unk|>"))
tokenizer.pre_tokenizer = Whitespace()  # Splits on \w+|[^\w\s]+ per D-16

trainer = BpeTrainer(
    vocab_size=6000,       # D-15: midpoint of 4k-8k range
    min_frequency=2,       # Skip tokens that appear only once
    special_tokens=["<|unk|>", "<|pad|>"],  # Reserve IDs 0 and 1
    show_progress=True,
    max_token_length=24,   # Prevent long repetitive token merges
)

# Train on cleaned corpus (before conversation token insertion per D-14)
tokenizer.train(["data/processed/corpus.txt"], trainer)

# Add structure tokens after training
structure_tokens = ["<|start|>", "<|end|>", "<|turn|>"]
user_tokens = [f"<|user:{u}|>" for u in sorted_unique_speakers]
tokenizer.add_special_tokens(structure_tokens + user_tokens)

tokenizer.save("data/processed/tokenizer.json")
```

### nanoGPT-Compatible Binary Output
```python
# Source: nanoGPT data/shakespeare_char/prepare.py pattern
import numpy as np

def write_binary_splits(token_ids: list[int], split_ratio: float = 0.9):
    ids = np.array(token_ids, dtype=np.uint16)
    n = int(len(ids) * split_ratio)
    train_ids = ids[:n]
    val_ids = ids[n:]

    train_ids.tofile("data/processed/train.bin")
    val_ids.tofile("data/processed/val.bin")

    print(f"Train: {len(train_ids):,} tokens")
    print(f"Val:   {len(val_ids):,} tokens")
```

## Data Inventory

### Actual Data Measurements (Verified 2026-03-21)

| File | Lines | Messages | Date Range | Primary Speakers |
|------|-------|----------|------------|------------------|
| Gorilla Enterprise | 406,824 | 75,966 | Jun 2022 - Mar 2026 | lilikois (36.5k), quazaaar (16.6k), bunanaz (12.9k) |
| those who nut (DM group) | 284,409 | 64,800 | Apr 2023 - Mar 2026 | (same friend group, group DM) |
| Monkey Enterprise | 44,260 | 9,298 | Jul 2023 - ? | Mixed group |
| Bruh Joe (DM) | 8,803 | 1,928 | Jul 2023 - Mar 2026 | quazaaar, swagkillerepicwarrior1337 |
| **Total** | **744,296** | **151,992** | **Jun 2022 - Mar 2026** | **~35 unique speakers** |

### Noise Volume
| Type | Count | Source |
|------|-------|--------|
| {Embed} + {Attachments} blocks | ~23,266 | All files |
| {Reactions} + {Stickers} blocks | ~946 | Mainly Monkey Enterprise, second DM |
| Bot messages (with #discriminator) | ~2,921 | All except Bruh Joe DM |
| Bot messages (clyde, no discriminator) | ~389 | Second DM file |
| System messages | ~195 | DM files mainly |
| (pinned) annotations | ~23 | All files |

### Speaker Distribution (Top 15)
| Speaker | Messages | % of Total |
|---------|----------|-----------|
| lilikois | 36,489 | 24.0% |
| quazaaar | 16,583 | 10.9% |
| bunanaz | 12,945 | 8.5% |
| yukuza | 12,884 | 8.5% |
| _nav1_ | 11,892 | 7.8% |
| changeprofit | 6,712 | 4.4% |
| beezlablob | 6,557 | 4.3% |
| _jn3 | 4,810 | 3.2% |
| taecoes | 4,674 | 3.1% |
| ble_p | 4,406 | 2.9% |
| xiaokenny | 4,301 | 2.8% |
| billosaur | 4,076 | 2.7% |
| bensonluo | 4,038 | 2.7% |
| swagkillerepicwarrior1337 | 3,671 | 2.4% |
| therealkarp | 3,618 | 2.4% |

After noise removal, estimated clean message count: ~148,000.

### Observations Relevant to Tokenization
- Messages are very short (most are 1-10 words). Typical Discord chat cadence.
- Heavy use of Unicode emoji (kept per D-09).
- Custom emoji like `:shocked:`, `:Flushoosive:`, `:HUH:`, `:LUL:` appear as `:name:` text (NOT `<:name:id>` format). These are already in the target format -- no stripping needed.
- No `<:name:id>` or `<a:name:id>` patterns found in the data (grep returned 0 matches). The export format already converts custom emoji to `:name:` text.
- Code blocks (triple backtick) appear occasionally as multiline messages.
- Copypasta and long text messages exist but are rare.
- Chat-specific vocabulary: "nyao", "dawg", "crazyy", "fr", "pmo", "ts" -- BPE should learn these as tokens.

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|--------------|------------------|--------------|--------|
| SentencePiece for BPE | HuggingFace tokenizers (Rust-backed) | 2020+ | 3x faster training, cleaner API |
| Character-level tokenization | Subword BPE | Standard since GPT-2 (2019) | Better quality per token, shorter sequences |
| Random train/val split | Chronological split for time-series text | Best practice | Prevents future-leaking, tests on newest patterns |
| Custom binary formats | numpy uint16 arrays (nanoGPT convention) | 2023 (nanoGPT) | Direct memmap loading, no deserialization overhead |

**Deprecated/outdated:**
- SentencePiece: Still works but HuggingFace tokenizers is faster with equivalent quality for English text.
- tiktoken: Cannot train custom vocabulary. Only useful for pre-existing GPT tokenizers.

## Validation Architecture

### Test Framework
| Property | Value |
|----------|-------|
| Framework | pytest (latest) |
| Config file | None -- Wave 0 will create `pyproject.toml` [tool.pytest.ini_options] |
| Quick run command | `uv run pytest tests/ -x -q` |
| Full suite command | `uv run pytest tests/ -v` |

### Phase Requirements to Test Map
| Req ID | Behavior | Test Type | Automated Command | File Exists? |
|--------|----------|-----------|-------------------|-------------|
| DATA-01 | Parser extracts timestamp, speaker, content from header lines | unit | `uv run pytest tests/test_parse.py::test_header_parsing -x` | Wave 0 |
| DATA-01 | Parser handles multiline messages (code blocks) | unit | `uv run pytest tests/test_parse.py::test_multiline_messages -x` | Wave 0 |
| DATA-01 | Parser handles all 4 file headers (Guild/Channel preamble) | unit | `uv run pytest tests/test_parse.py::test_file_preamble -x` | Wave 0 |
| DATA-02 | Bot messages filtered (all 10+ bots including clyde) | unit | `uv run pytest tests/test_parse.py::test_bot_filtering -x` | Wave 0 |
| DATA-02 | Embed/Attachment/Reaction/Sticker blocks stripped | unit | `uv run pytest tests/test_parse.py::test_block_stripping -x` | Wave 0 |
| DATA-02 | Bare URLs stripped, mixed URLs cleaned | unit | `uv run pytest tests/test_parse.py::test_url_handling -x` | Wave 0 |
| DATA-02 | System messages stripped | unit | `uv run pytest tests/test_parse.py::test_system_messages -x` | Wave 0 |
| DATA-02 | 100-sample spot check passes | integration | `uv run pytest tests/test_parse.py::test_spot_check_100 -x` | Wave 0 |
| DATA-03 | Tokenizer vocab in 4k-8k range | unit | `uv run pytest tests/test_tokenizer.py::test_vocab_size -x` | Wave 0 |
| DATA-03 | Special tokens are single IDs (not fragmented) | unit | `uv run pytest tests/test_tokenizer.py::test_special_tokens -x` | Wave 0 |
| DATA-03 | Embedding params < 30% of model budget | unit | `uv run pytest tests/test_tokenizer.py::test_embedding_budget -x` | Wave 0 |
| DATA-04 | Speaker tags present for all messages | unit | `uv run pytest tests/test_parse.py::test_speaker_tagging -x` | Wave 0 |
| DATA-05 | Train/val split is chronological (val timestamps > train timestamps) | unit | `uv run pytest tests/test_prepare.py::test_chronological_split -x` | Wave 0 |
| DATA-05 | Output files are valid numpy uint16 arrays | unit | `uv run pytest tests/test_prepare.py::test_binary_output -x` | Wave 0 |

### Sampling Rate
- **Per task commit:** `uv run pytest tests/ -x -q`
- **Per wave merge:** `uv run pytest tests/ -v`
- **Phase gate:** Full suite green before `/gsd:verify-work`

### Wave 0 Gaps
- [ ] `pyproject.toml` -- project init with uv, pytest config
- [ ] `Makefile` -- `make prepare-data`, `make train-tokenizer`, `make test`
- [ ] `tests/test_parse.py` -- parser unit tests
- [ ] `tests/test_tokenizer.py` -- tokenizer sanity checks
- [ ] `tests/test_prepare.py` -- binary output and split tests
- [ ] `tests/conftest.py` -- shared fixtures (sample messages, temp dirs)

## Open Questions

1. **Custom emoji already converted?**
   - What we know: Grep for `<:name:id>` and `<a:name:id>` returned 0 matches. Custom emoji appear as `:name:` text (e.g., `:shocked:`, `:Flushoosive:`, `:HUH:`).
   - What's unclear: Whether DiscordChatExporter always converts custom emoji to `:name:` format or if this is a configuration option.
   - Recommendation: D-09's strip rule for `<:name:id>` is harmless (regex just won't match). Keep it as defensive code, but don't expect it to fire. The `:name:` text form is already the desired output.

2. **How to handle the "clyde" bot edge case in the context of D-05?**
   - What we know: D-05 filters on `#\d+` pattern. `clyde` has 389 messages with no discriminator. Its content is clearly AI-generated, not group speech.
   - What's unclear: Whether the user considers `clyde` a bot that should be filtered.
   - Recommendation: Filter it. Add an explicit `KNOWN_BOTS` set alongside the regex. Flag this in stats output so the user can review.

3. **Conversation boundaries across different source channels?**
   - What we know: D-11 defines 30-minute gaps. D-17 says merge all files chronologically.
   - What's unclear: Should a message in Gorilla Enterprise and a message in the DM group 5 minutes apart be considered the same "conversation"? They're in different channels/contexts.
   - Recommendation: Apply conversation boundaries per-source-channel, not globally. Two simultaneous conversations in different channels should be separate. This means: sort all messages by timestamp, but track conversation boundaries per source file independently. When assembling the final corpus, interleave conversations from different sources.

4. **`changeprofito` vs `changeprofit` -- same person?**
   - What we know: `changeprofit` has 6,712 messages, `changeprofito` has 4. Likely the same person who changed their username.
   - What's unclear: Whether to normalize these to one speaker tag.
   - Recommendation: Keep separate. Username normalization is error-prone and 4 messages don't matter. The model will learn both tokens.

## Sources

### Primary (HIGH confidence)
- [HuggingFace tokenizers quicktour](https://huggingface.co/docs/tokenizers/en/quicktour) - BPE training API, special tokens, pre-tokenizers
- [HuggingFace tokenizers API: trainers](https://huggingface.co/docs/tokenizers/en/api/trainers) - BpeTrainer parameters
- [HuggingFace tokenizers API: pre-tokenizers](https://huggingface.co/docs/tokenizers/en/api/pre-tokenizers) - Whitespace pre-tokenizer behavior
- [tokenizers on PyPI](https://pypi.org/project/tokenizers/) - Version 0.22.2 confirmed
- [nanoGPT data/shakespeare_char/prepare.py](https://github.com/karpathy/nanoGPT) - Binary output format (numpy uint16)
- [nanoGPT data/openwebtext/prepare.py](https://github.com/karpathy/nanoGPT) - Large-scale tokenization pattern
- Direct inspection of all 4 training data files in `training_data/` - Format, bot accounts, edge cases

### Secondary (MEDIUM confidence)
- nanoGPT repository general patterns - Confirmed memmap loading approach

### Tertiary (LOW confidence)
- None. All findings verified against primary sources.

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH - tokenizers 0.22.2 version confirmed on PyPI, API verified against official docs
- Architecture: HIGH - Data format directly inspected, parsing regex verified against actual data
- Pitfalls: HIGH - Every pitfall discovered by direct data inspection (grep/read of actual training files)
- Data inventory: HIGH - All numbers from direct measurement of the actual files

**Research date:** 2026-03-21
**Valid until:** Indefinite -- training data is static, library versions stable
