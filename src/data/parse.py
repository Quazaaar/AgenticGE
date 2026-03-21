"""Parse DiscordChatExporter plain-text files into structured Message objects."""

import re
from dataclasses import dataclass
from datetime import datetime


@dataclass
class Message:
    """A single Discord chat message."""

    timestamp: datetime
    speaker: str
    content: str
    source_file: str


HEADER_RE = re.compile(r"^\[(\d{1,2}/\d{1,2}/\d{4} \d{1,2}:\d{2} [AP]M)\] (.+)$")


def parse_timestamp(ts_str: str) -> datetime:
    """Parse a DiscordChatExporter timestamp string into a datetime object.

    Format: "M/D/YYYY H:MM AM/PM" (e.g., "6/3/2022 7:35 PM")
    """
    return datetime.strptime(ts_str, "%m/%d/%Y %I:%M %p")


def _build_message(
    header_match: re.Match, content_lines: list[str], filepath: str
) -> Message:
    """Build a Message from a header regex match and collected content lines."""
    ts_str = header_match.group(1)
    speaker = header_match.group(2)

    # Strip trailing empty lines, then join non-empty content lines with newline
    # Blank lines between messages are separators, not content
    while content_lines and content_lines[-1].strip() == "":
        content_lines.pop()

    content = "\n".join(line for line in content_lines if line.strip() != "" or content_lines)

    # Actually: join all non-blank content lines with newline
    # Blank lines within a single message's content block are stripped
    filtered = [line for line in content_lines if line.strip() != ""]
    content = "\n".join(filtered)

    return Message(
        timestamp=parse_timestamp(ts_str),
        speaker=speaker,
        content=content,
        source_file=filepath,
    )


def parse_file(filepath: str) -> list[Message]:
    """Parse a DiscordChatExporter plain-text file into Message objects.

    Handles:
    - Preamble lines (====, Guild:, Channel:) before first header
    - Multiline messages (content lines joined with newline)
    - Blank line separators between messages
    """
    messages = []
    current_header = None
    content_lines: list[str] = []

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            header_match = HEADER_RE.match(line)

            if header_match:
                # Flush previous message
                if current_header is not None:
                    messages.append(_build_message(current_header, content_lines, filepath))
                current_header = header_match
                content_lines = []
            elif current_header is not None:
                # Content line for current message
                content_lines.append(line)
            # else: preamble line (before first header) -- skip

    # Flush last message
    if current_header is not None:
        messages.append(_build_message(current_header, content_lines, filepath))

    return messages


def parse_all_files(filepaths: list[str]) -> list[Message]:
    """Parse multiple export files and concatenate results."""
    messages = []
    for filepath in filepaths:
        messages.extend(parse_file(filepath))
    return messages
