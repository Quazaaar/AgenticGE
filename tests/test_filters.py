"""Tests for output filtering pipeline (BOT-03, BOT-04).

Validates special token stripping, dangerous mention removal,
length clamping, and the combined filter_output pipeline.
"""

import pytest

from src.bot.filters import (
    clamp_length,
    filter_output,
    strip_dangerous_mentions,
    strip_special_tokens,
)


class TestStripSpecialTokens:
    """strip_special_tokens removes all <|...|> patterns."""

    def test_removes_start_turn_end(self):
        assert strip_special_tokens("<|start|>hello<|turn|>world<|end|>") == "helloworld"

    def test_removes_user_token(self):
        assert strip_special_tokens("<|user:chuck|>hey there") == "hey there"

    def test_no_tokens_unchanged(self):
        assert strip_special_tokens("no tokens here") == "no tokens here"

    def test_empty_string(self):
        assert strip_special_tokens("") == ""

    def test_only_tokens(self):
        assert strip_special_tokens("<|start|><|end|>") == ""

    def test_multiple_user_tokens(self):
        result = strip_special_tokens("<|user:alice|>hi <|user:bob|>bye")
        assert result == "hi bye"


class TestStripDangerousMentions:
    """strip_dangerous_mentions neutralizes @everyone and @here."""

    def test_strips_everyone(self):
        assert strip_dangerous_mentions("hey @everyone check this") == "hey everyone check this"

    def test_strips_here_and_everyone(self):
        assert strip_dangerous_mentions("@here look @everyone") == "here look everyone"

    def test_no_mentions_unchanged(self):
        assert strip_dangerous_mentions("no mentions") == "no mentions"

    def test_case_insensitive_everyone(self):
        assert strip_dangerous_mentions("@Everyone") == "everyone"

    def test_case_insensitive_here(self):
        assert strip_dangerous_mentions("@HERE") == "here"


class TestClampLength:
    """clamp_length truncates to max_chars at word boundary."""

    def test_short_text_unchanged(self):
        assert clamp_length("short", max_chars=500) == "short"

    def test_long_text_truncated(self):
        result = clamp_length("a" * 600, max_chars=500)
        assert len(result) <= 500

    def test_truncates_at_word_boundary(self):
        text = "word1 word2 word3 word4 word5"
        result = clamp_length(text, max_chars=10)
        # "word1 word2" is 11 chars, so last space before 10 is at index 5
        assert result == "word1"
        assert len(result) <= 10

    def test_no_space_hard_cuts(self):
        result = clamp_length("x" * 600, max_chars=500)
        assert len(result) == 500

    def test_exact_length_unchanged(self):
        text = "a" * 500
        assert clamp_length(text, max_chars=500) == text

    def test_empty_string(self):
        assert clamp_length("", max_chars=500) == ""


class TestFilterOutput:
    """filter_output combines all filters in pipeline order."""

    def test_strips_tokens_and_mentions(self):
        assert filter_output("<|start|>hey @everyone<|end|>") == "hey everyone"

    def test_whitespace_collapses_to_empty(self):
        assert filter_output("   ") == ""

    def test_multiple_spaces_collapsed(self):
        assert filter_output("hello   world") == "hello world"

    def test_full_pipeline(self):
        text = "<|start|><|user:chuck|>  hey   @everyone  <|end|>"
        result = filter_output(text)
        assert result == "hey everyone"

    def test_empty_string(self):
        assert filter_output("") == ""

    def test_preserves_normal_text(self):
        assert filter_output("just a normal message") == "just a normal message"
