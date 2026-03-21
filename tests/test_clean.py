"""Tests for the noise removal and corpus writing pipeline."""

import json
import random
import re
from datetime import datetime
from pathlib import Path

import pytest

from src.data.clean import (
    clean_message,
    clean_messages,
    get_unique_speakers,
    normalize_speaker,
    write_corpus,
)
from src.data.parse import Message, parse_file


def _msg(speaker: str = "testuser", content: str = "hello", ts: str = "2022-06-03T19:35:00"):
    """Helper to build a Message for testing."""
    return Message(
        timestamp=datetime.fromisoformat(ts),
        speaker=speaker,
        content=content,
        source_file="test.txt",
    )


class TestBotFiltering:
    def test_bot_with_discriminator_mee6(self):
        assert clean_message(_msg(speaker="MEE6#4876")) is None

    def test_bot_with_discriminator_unbelievaboat(self):
        assert clean_message(_msg(speaker="UnbelievaBoat#1046")) is None

    def test_bot_with_discriminator_wordle(self):
        assert clean_message(_msg(speaker="Wordle#2092")) is None

    def test_bot_clyde_no_discriminator(self):
        assert clean_message(_msg(speaker="clyde")) is None

    def test_human_user_kept(self):
        result = clean_message(_msg(speaker="quazaaar"))
        assert result is not None
        assert result.speaker == "quazaaar"

    def test_deleted_user_kept(self):
        result = clean_message(_msg(speaker="Deleted User"))
        assert result is not None


class TestBlockStripping:
    def test_embed_block_stripped(self):
        content = "look at this\n{Embed}\nTitle\nDescription\n\nrest of message"
        result = clean_message(_msg(content=content))
        assert result is not None
        assert "{Embed}" not in result.content
        assert "rest of message" in result.content
        assert "look at this" in result.content

    def test_attachments_block_stripped(self):
        content = "{Attachments}\nhttps://cdn.discordapp.com/attachments/123/456/img.png"
        result = clean_message(_msg(content=content))
        # After stripping block and URL, content is empty -> dropped
        assert result is None

    def test_reactions_block_stripped(self):
        content = "nice message\n{Reactions}\n:thumbsup: (2)"
        result = clean_message(_msg(content=content))
        assert result is not None
        assert "{Reactions}" not in result.content
        assert "nice message" in result.content

    def test_stickers_block_stripped(self):
        content = "hey\n{Stickers}\nStickerName"
        result = clean_message(_msg(content=content))
        assert result is not None
        assert "{Stickers}" not in result.content
        assert "hey" in result.content


class TestUrlHandling:
    def test_bare_url_dropped(self):
        result = clean_message(_msg(content="https://example.com"))
        assert result is None

    def test_bare_url_with_embed_dropped(self):
        content = "https://example.com\n{Embed}\nhttps://example.com\nTitle"
        result = clean_message(_msg(content=content))
        assert result is None

    def test_mixed_url_stripped(self):
        result = clean_message(_msg(content="check this https://example.com out"))
        assert result is not None
        assert "https://example.com" not in result.content
        assert "check this" in result.content
        assert "out" in result.content


class TestSystemMessages:
    def test_added_to_group(self):
        assert clean_message(_msg(content="Added Joe to the group.")) is None

    def test_left_the_group(self):
        assert clean_message(_msg(content="Left the group.")) is None

    def test_pinned_a_message(self):
        assert clean_message(_msg(content="Pinned a message.")) is None

    def test_started_a_call(self):
        assert clean_message(_msg(content="Started a call that lasted 97 minutes.")) is None

    def test_changed_channel_name(self):
        assert clean_message(_msg(content="Changed the channel name: new name")) is None

    def test_changed_channel_icon(self):
        assert clean_message(_msg(content="Changed the channel icon.")) is None


class TestPinnedAnnotation:
    def test_pinned_speaker_dropped(self):
        result = clean_message(_msg(speaker="quazaaar (pinned)"))
        assert result is None

    def test_pinned_speaker_with_different_user(self):
        result = clean_message(_msg(speaker="lilikois (pinned)"))
        assert result is None


class TestCustomEmojiStrip:
    def test_custom_emoji_reduced(self):
        result = clean_message(_msg(content="<:shocked:123456>"))
        assert result is not None
        assert result.content == ":shocked:"

    def test_animated_emoji_reduced(self):
        result = clean_message(_msg(content="<a:dance:789>"))
        assert result is not None
        assert result.content == ":dance:"

    def test_standard_emoji_unchanged(self):
        result = clean_message(_msg(content=":HUH:"))
        assert result is not None
        assert result.content == ":HUH:"


class TestDeletedUserNormalization:
    def test_deleted_user_normalized(self):
        result = clean_message(_msg(speaker="Deleted User", content="hello"))
        assert result is not None
        assert result.speaker == "deleted_user"


class TestEmptyAfterCleaning:
    def test_empty_content_dropped(self):
        assert clean_message(_msg(content="")) is None

    def test_whitespace_only_dropped(self):
        assert clean_message(_msg(content="   \n  ")) is None

    def test_url_only_then_empty(self):
        assert clean_message(_msg(content="https://example.com")) is None


class TestUserTokens:
    def test_speaker_normalized_lowercase(self):
        # Usernames in the data are already lowercase except Deleted User
        result = clean_message(_msg(speaker="Deleted User", content="test"))
        assert result is not None
        assert result.speaker == "deleted_user"

    def test_regular_speaker_preserved(self):
        result = clean_message(_msg(speaker="quazaaar", content="test"))
        assert result is not None
        assert result.speaker == "quazaaar"


class TestCleanMessages:
    def test_filters_multiple(self):
        msgs = [
            _msg(speaker="MEE6#4876", content="level up!"),
            _msg(speaker="quazaaar", content="hello"),
            _msg(speaker="clyde", content="AI response"),
            _msg(speaker="ble_p", content="world"),
        ]
        cleaned = clean_messages(msgs)
        assert len(cleaned) == 2
        assert cleaned[0].speaker == "quazaaar"
        assert cleaned[1].speaker == "ble_p"


class TestWriteCorpus:
    def test_writes_plain_text(self, tmp_path):
        msgs = [
            _msg(speaker="quazaaar", content="hello", ts="2022-06-03T19:35:00"),
            _msg(speaker="ble_p", content="world", ts="2022-06-03T19:36:00"),
        ]
        corpus_path = str(tmp_path / "corpus.txt")
        manifest_path = str(tmp_path / "manifest.json")
        write_corpus(msgs, corpus_path, manifest_path)

        # Check corpus contents
        corpus = Path(corpus_path).read_text(encoding="utf-8")
        lines = corpus.strip().split("\n")
        assert len(lines) == 2
        assert lines[0] == "hello"
        assert lines[1] == "world"

        # No conversation tokens
        assert "<|start|>" not in corpus
        assert "<|end|>" not in corpus
        assert "<|turn|>" not in corpus
        assert "<|user:" not in corpus

    def test_writes_manifest(self, tmp_path):
        msgs = [
            _msg(speaker="quazaaar", content="hello", ts="2022-06-03T19:35:00"),
        ]
        corpus_path = str(tmp_path / "corpus.txt")
        manifest_path = str(tmp_path / "manifest.json")
        write_corpus(msgs, corpus_path, manifest_path)

        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        assert len(manifest) == 1
        assert manifest[0]["speaker"] == "quazaaar"
        assert "timestamp" in manifest[0]
        assert "source_file" in manifest[0]
        assert "content_length" in manifest[0]

    def test_sorted_by_timestamp(self, tmp_path):
        msgs = [
            _msg(speaker="ble_p", content="second", ts="2022-06-03T19:36:00"),
            _msg(speaker="quazaaar", content="first", ts="2022-06-03T19:35:00"),
        ]
        corpus_path = str(tmp_path / "corpus.txt")
        manifest_path = str(tmp_path / "manifest.json")
        write_corpus(msgs, corpus_path, manifest_path)

        lines = Path(corpus_path).read_text(encoding="utf-8").strip().split("\n")
        assert lines[0] == "first"
        assert lines[1] == "second"


class TestGetUniqueSpeakers:
    def test_returns_sorted_unique(self):
        msgs = [
            _msg(speaker="ble_p"),
            _msg(speaker="quazaaar"),
            _msg(speaker="ble_p"),
            _msg(speaker="lilikois"),
        ]
        speakers = get_unique_speakers(msgs)
        assert speakers == ["ble_p", "lilikois", "quazaaar"]


@pytest.mark.integration
def test_spot_check_100(training_data_dir):
    """Run full pipeline on actual training data, verify no noise in random sample."""
    import glob

    files = sorted(glob.glob(str(training_data_dir / "*.txt")))
    assert len(files) >= 3, f"Expected at least 3 training files, found {len(files)}"

    all_msgs = []
    for f in files:
        all_msgs.extend(parse_file(f))

    cleaned = clean_messages(all_msgs)
    assert len(cleaned) > 1000, f"Expected >1000 cleaned messages, got {len(cleaned)}"

    # Sample 100 random messages
    random.seed(42)
    sample = random.sample(cleaned, 100)

    bot_discriminator_re = re.compile(r"#\d{4}")
    bare_url_re = re.compile(r"^https?://\S+$")

    for msg in sample:
        # No bot discriminators in speaker
        assert not bot_discriminator_re.search(msg.speaker), (
            f"Bot discriminator in speaker: {msg.speaker}"
        )
        # No embed blocks
        assert "{Embed}" not in msg.content, f"{{Embed}} found in: {msg.content[:100]}"
        assert "{Attachments}" not in msg.content, f"{{Attachments}} found in: {msg.content[:100]}"
        assert "{Reactions}" not in msg.content, f"{{Reactions}} found in: {msg.content[:100]}"
        assert "{Stickers}" not in msg.content, f"{{Stickers}} found in: {msg.content[:100]}"
        # No bare URL messages
        assert not bare_url_re.match(msg.content), f"Bare URL message: {msg.content[:100]}"
        # No system message patterns
        assert not re.match(r"Added .+ to the group", msg.content), (
            f"System message: {msg.content[:100]}"
        )
        assert msg.content.strip() != "Left the group."
        assert msg.content.strip() != "Pinned a message."
        # Speaker is not clyde
        assert msg.speaker != "clyde", "clyde messages should be filtered"
        # Speaker does not have (pinned) suffix
        assert "(pinned)" not in msg.speaker, f"Pinned speaker not filtered: {msg.speaker}"
        # Content is not empty
        assert msg.content.strip(), "Empty message not filtered"
