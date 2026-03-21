"""Noise removal pipeline for parsed Discord messages.

Filters bot messages, strips embed/attachment/reaction/sticker blocks,
removes bare URLs, strips custom emoji syntax, normalizes speakers,
and writes a plain-text corpus file.
"""

import json
import re
from datetime import datetime

from src.data.parse import Message


# --- Constants ---

# Matches bot discriminators like #4876
BOT_RE = re.compile(r"#\d+")

# Bots without discriminators
KNOWN_BOTS = {"clyde"}

# Block markers to strip (and all lines until next blank line)
BLOCK_MARKERS = {"{Embed}", "{Attachments}", "{Reactions}", "{Stickers}"}

# URL pattern
URL_RE = re.compile(r"https?://\S+")

# Custom emoji: <:name:id> or <a:name:id>
CUSTOM_EMOJI_RE = re.compile(r"<a?:(\w+):\d+>")

# System message content patterns
SYSTEM_PATTERNS = [
    r"Added .+ to the group",
    r"Left the group",
    r"Changed the channel name",
    r"Changed the channel icon",
    r"Pinned a message",
    r"Started a call",
]
_SYSTEM_RES = [re.compile(p) for p in SYSTEM_PATTERNS]

# Pinned annotation on speaker name
PINNED_RE = re.compile(r"\s*\(pinned\)$")


# --- Filter functions ---


def is_bot(speaker: str) -> bool:
    """Check if speaker is a bot (has discriminator or is in known bots list)."""
    base = PINNED_RE.sub("", speaker).strip().lower()
    if base in KNOWN_BOTS:
        return True
    return bool(BOT_RE.search(speaker))


def is_pinned(speaker: str) -> bool:
    """Check if speaker has a (pinned) annotation."""
    return bool(PINNED_RE.search(speaker))


def is_system_message(content: str) -> bool:
    """Check if content matches a system message pattern."""
    stripped = content.strip().rstrip(".")
    for pat in _SYSTEM_RES:
        if pat.match(content.strip()):
            return True
    return False


def strip_blocks(content: str) -> str:
    """Remove {Embed}, {Attachments}, {Reactions}, {Stickers} blocks.

    A block starts with a marker line and continues until the next blank line.
    Everything before the marker and after the blank line is preserved.
    """
    lines = content.split("\n")
    result = []
    in_block = False

    for line in lines:
        if line.strip() in BLOCK_MARKERS:
            in_block = True
            continue
        if in_block:
            if line.strip() == "":
                in_block = False
                # Don't add the blank line that terminates the block
            continue
        result.append(line)

    return "\n".join(result)


def strip_urls(content: str) -> str | None:
    """Remove URLs from content. Return None if content becomes empty (bare URL message)."""
    cleaned = URL_RE.sub("", content).strip()
    if not cleaned:
        return None
    return cleaned


def strip_custom_emoji(content: str) -> str:
    """Convert <:name:id> and <a:name:id> to :name:."""
    return CUSTOM_EMOJI_RE.sub(r":\1:", content)


def normalize_speaker(speaker: str) -> str:
    """Normalize speaker name.

    - 'Deleted User' -> 'deleted_user'
    - Strip '(pinned)' suffix
    - Otherwise lowercase
    """
    name = PINNED_RE.sub("", speaker).strip()
    if name == "Deleted User":
        return "deleted_user"
    return name.lower()


def clean_message(msg: Message) -> Message | None:
    """Apply all cleaning filters to a message.

    Returns None if the message should be dropped, or a new Message with
    cleaned content and normalized speaker.

    Filter order:
    1. Bot filter (by speaker)
    2. Pinned annotation filter (by speaker)
    3. System message filter (by content)
    4. Strip blocks (Embed, Attachments, Reactions, Stickers)
    5. Strip URLs (drop if bare URL)
    6. Strip custom emoji syntax
    7. Drop if content is empty after cleaning
    """
    # 1. Bot filter
    if is_bot(msg.speaker):
        return None

    # 2. Pinned annotation
    if is_pinned(msg.speaker):
        return None

    # 3. System message
    if is_system_message(msg.content):
        return None

    # 4. Strip blocks
    content = strip_blocks(msg.content)

    # 5. Strip URLs
    content_or_none = strip_urls(content)
    if content_or_none is None:
        return None
    content = content_or_none

    # 6. Strip custom emoji
    content = strip_custom_emoji(content)

    # 7. Drop if empty
    if not content.strip():
        return None

    return Message(
        timestamp=msg.timestamp,
        speaker=normalize_speaker(msg.speaker),
        content=content.strip(),
        source_file=msg.source_file,
    )


def clean_messages(messages: list[Message]) -> list[Message]:
    """Apply clean_message to each message, filtering out None results."""
    result = []
    for msg in messages:
        cleaned = clean_message(msg)
        if cleaned is not None:
            result.append(cleaned)
    return result


def write_corpus(
    messages: list[Message], corpus_path: str, manifest_path: str
) -> None:
    """Write cleaned messages to a plain-text corpus and a JSON manifest.

    The corpus contains one clean message content per line, sorted by timestamp.
    NO conversation structure tokens (<|start|>, <|end|>, <|turn|>, <|user:*|>)
    are included -- per D-14, BPE trains on clean text before token insertion.

    The manifest is a JSON array of metadata dicts for each message:
    {speaker, timestamp (ISO string), source_file, content_length}
    """
    # Sort by timestamp
    sorted_msgs = sorted(messages, key=lambda m: m.timestamp)

    # Write corpus (plain text, one message per line)
    with open(corpus_path, "w", encoding="utf-8") as f:
        for msg in sorted_msgs:
            f.write(msg.content + "\n")

    # Write manifest
    manifest = []
    for msg in sorted_msgs:
        manifest.append(
            {
                "speaker": msg.speaker,
                "timestamp": msg.timestamp.isoformat(),
                "source_file": msg.source_file,
                "content_length": len(msg.content),
            }
        )
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)


def get_unique_speakers(messages: list[Message]) -> list[str]:
    """Return sorted list of unique speaker names from messages."""
    return sorted(set(msg.speaker for msg in messages))
