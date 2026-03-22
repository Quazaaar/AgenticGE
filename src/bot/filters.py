"""Output filtering pipeline for Discord bot responses.

Strips model-generated special tokens, neutralizes dangerous Discord
mentions, collapses whitespace, and clamps output length at word
boundaries. All functions are pure (no side effects, no I/O).
"""

import re

# Matches all <|...|> special tokens including <|start|>, <|end|>,
# <|turn|>, <|user:name|>, etc.
_SPECIAL_TOKEN_RE = re.compile(r'<\|[^|]*\|>')

# Matches @everyone and @here (case-insensitive)
_EVERYONE_RE = re.compile(r'@everyone', re.IGNORECASE)
_HERE_RE = re.compile(r'@here', re.IGNORECASE)

# Matches one or more whitespace characters
_WHITESPACE_RE = re.compile(r'\s+')


def strip_special_tokens(text: str) -> str:
    """Remove all <|...|> special tokens from text.

    Handles <|start|>, <|end|>, <|turn|>, <|user:name|>, and any
    other tokens matching the <|...|> pattern.

    Args:
        text: Raw model output potentially containing special tokens.

    Returns:
        Text with all special tokens removed.
    """
    return _SPECIAL_TOKEN_RE.sub('', text)


def strip_dangerous_mentions(text: str) -> str:
    """Neutralize @everyone and @here mentions.

    Removes the @ prefix so Discord does not trigger mass pings.

    Args:
        text: Text potentially containing dangerous mentions.

    Returns:
        Text with @everyone -> everyone and @here -> here.
    """
    text = _EVERYONE_RE.sub('everyone', text)
    text = _HERE_RE.sub('here', text)
    return text


def clamp_length(text: str, max_chars: int = 500) -> str:
    """Truncate text to max_chars at a word boundary.

    If the text exceeds max_chars, truncates at the last space before
    the limit. If no space is found, hard-cuts at max_chars.

    Args:
        text: Text to clamp.
        max_chars: Maximum character count (default 500).

    Returns:
        Text truncated to at most max_chars characters.
    """
    if len(text) <= max_chars:
        return text
    # Find last space within the limit
    last_space = text[:max_chars].rfind(' ')
    if last_space > 0:
        return text[:last_space]
    # No space found -- hard cut
    return text[:max_chars]


def filter_output(text: str) -> str:
    """Apply the full output filtering pipeline.

    Order: strip special tokens -> strip dangerous mentions ->
    collapse whitespace -> strip leading/trailing whitespace.

    Args:
        text: Raw model output.

    Returns:
        Cleaned text ready for Discord delivery.
    """
    text = strip_special_tokens(text)
    text = strip_dangerous_mentions(text)
    text = _WHITESPACE_RE.sub(' ', text).strip()
    return text
