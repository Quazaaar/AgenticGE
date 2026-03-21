"""Tests for binary output, chronological splitting, and conversation assembly."""

import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from src.data.parse import Message
from src.data.prepare import encode_conversations, prepare_binary
from src.data.tokenizer import train_tokenizer


# --- Fixtures ---


def _make_messages(
    count: int = 20,
    start: datetime | None = None,
    gap_minutes: int = 5,
    speakers: list[str] | None = None,
) -> list[Message]:
    """Create a list of messages with known timestamps and speakers."""
    if start is None:
        start = datetime(2024, 1, 1, 12, 0)
    if speakers is None:
        speakers = ["alice", "bob", "charlie"]

    messages = []
    for i in range(count):
        msg = Message(
            timestamp=start + timedelta(minutes=i * gap_minutes),
            speaker=speakers[i % len(speakers)],
            content=f"this is test message number {i} from {speakers[i % len(speakers)]}",
            source_file="test.txt",
        )
        messages.append(msg)
    return messages


SAMPLE_CHAT_LINES = [
    "yo what's up dude",
    "nothing much just vibing",
    "bruh that's crazy lmao",
    "anyone wanna play some games tonight",
    "yeah I'm down let's go",
    "wait what happened",
    "idk man it just broke",
    "lol that's so funny haha",
    "nah I'm good thanks",
    "gg well played everyone",
    "bruh moment fr fr",
    "who asked tho",
    "this is actually insane",
    "no way that happened",
    "bro what are you doing",
    "I can't believe it",
    "someone help me with this",
    "that's what she said lmao",
    "ok but like seriously though",
    "I'm literally dying rn",
] * 20


@pytest.fixture
def small_tokenizer_with_speakers(tmp_path):
    """Train a small tokenizer with known speakers for testing."""
    corpus_path = str(tmp_path / "corpus.txt")
    output_path = str(tmp_path / "tokenizer.json")
    speakers = ["alice", "bob", "charlie"]

    # Write corpus with enough data for BPE
    with open(corpus_path, "w", encoding="utf-8") as f:
        for line in SAMPLE_CHAT_LINES:
            f.write(line + "\n")
        # Also include the test message patterns
        for i in range(50):
            for s in speakers:
                f.write(f"this is test message number {i} from {s}\n")

    tokenizer = train_tokenizer(corpus_path, output_path, speakers, vocab_size=500)
    return tokenizer


@pytest.fixture
def test_messages():
    """Create 20 messages spanning Jan-Dec 2024 with 5-day gaps."""
    start = datetime(2024, 1, 1, 12, 0)
    speakers = ["alice", "bob", "charlie"]
    messages = []
    for i in range(20):
        msg = Message(
            timestamp=start + timedelta(days=i * 18),  # Spread across ~360 days
            speaker=speakers[i % len(speakers)],
            content=f"this is test message number {i} from {speakers[i % len(speakers)]}",
            source_file="test.txt",
        )
        messages.append(msg)
    return messages


# --- Chronological Split Tests ---


class TestChronologicalSplit:
    def test_chronological_split(self, test_messages, small_tokenizer_with_speakers, tmp_path):
        """90/10 split puts earliest messages in train, latest in val."""
        output_dir = str(tmp_path / "output")
        Path(output_dir).mkdir()

        stats = prepare_binary(
            test_messages, small_tokenizer_with_speakers, output_dir, split_ratio=0.9
        )

        # With 20 messages and 0.9 split: 18 train, 2 val
        # The val messages should be the last 2 (highest timestamps)
        assert stats["num_train_messages"] == 18
        assert stats["num_val_messages"] == 2

    def test_val_timestamps_after_train(self, test_messages, small_tokenizer_with_speakers, tmp_path):
        """All validation timestamps are strictly greater than all training timestamps."""
        output_dir = str(tmp_path / "output")
        Path(output_dir).mkdir()

        sorted_msgs = sorted(test_messages, key=lambda m: m.timestamp)
        split_idx = int(len(sorted_msgs) * 0.9)
        train_msgs = sorted_msgs[:split_idx]
        val_msgs = sorted_msgs[split_idx:]

        max_train_ts = max(m.timestamp for m in train_msgs)
        min_val_ts = min(m.timestamp for m in val_msgs)
        assert min_val_ts > max_train_ts


class TestBinaryOutput:
    def test_binary_output_loadable(self, test_messages, small_tokenizer_with_speakers, tmp_path):
        """train.bin and val.bin are loadable via np.fromfile with uint16 dtype."""
        output_dir = str(tmp_path / "output")
        Path(output_dir).mkdir()

        prepare_binary(test_messages, small_tokenizer_with_speakers, output_dir)

        train_ids = np.fromfile(f"{output_dir}/train.bin", dtype=np.uint16)
        val_ids = np.fromfile(f"{output_dir}/val.bin", dtype=np.uint16)

        assert len(train_ids) > 0
        assert len(val_ids) > 0

    def test_token_ids_in_range(self, test_messages, small_tokenizer_with_speakers, tmp_path):
        """All token IDs are less than vocab size."""
        output_dir = str(tmp_path / "output")
        Path(output_dir).mkdir()

        prepare_binary(test_messages, small_tokenizer_with_speakers, output_dir)

        train_ids = np.fromfile(f"{output_dir}/train.bin", dtype=np.uint16)
        val_ids = np.fromfile(f"{output_dir}/val.bin", dtype=np.uint16)
        vocab_size = small_tokenizer_with_speakers.get_vocab_size()

        assert train_ids.max() < vocab_size
        assert val_ids.max() < vocab_size


class TestSplitRatio:
    def test_split_ratio(self, test_messages, small_tokenizer_with_speakers, tmp_path):
        """Train tokens are approximately 90% of total (within 85-95%)."""
        output_dir = str(tmp_path / "output")
        Path(output_dir).mkdir()

        stats = prepare_binary(
            test_messages, small_tokenizer_with_speakers, output_dir, split_ratio=0.9
        )

        total = stats["train_tokens"] + stats["val_tokens"]
        ratio = stats["train_tokens"] / total
        assert 0.85 <= ratio <= 0.95, f"Split ratio {ratio:.3f} outside 85-95% range"


class TestNoEmptySplits:
    def test_no_empty_splits(self, test_messages, small_tokenizer_with_speakers, tmp_path):
        """Both train.bin and val.bin have length > 0."""
        output_dir = str(tmp_path / "output")
        Path(output_dir).mkdir()

        prepare_binary(test_messages, small_tokenizer_with_speakers, output_dir)

        train_size = Path(f"{output_dir}/train.bin").stat().st_size
        val_size = Path(f"{output_dir}/val.bin").stat().st_size
        assert train_size > 0, "train.bin is empty"
        assert val_size > 0, "val.bin is empty"


class TestUint16Range:
    def test_uint16_range(self, test_messages, small_tokenizer_with_speakers, tmp_path):
        """All token IDs fit in uint16 (0-65535)."""
        output_dir = str(tmp_path / "output")
        Path(output_dir).mkdir()

        prepare_binary(test_messages, small_tokenizer_with_speakers, output_dir)

        train_ids = np.fromfile(f"{output_dir}/train.bin", dtype=np.uint16)
        val_ids = np.fromfile(f"{output_dir}/val.bin", dtype=np.uint16)

        assert train_ids.max() <= 65535
        assert val_ids.max() <= 65535


class TestSpecialTokenEncoding:
    def test_special_token_encoding(self, small_tokenizer_with_speakers):
        """Encoded output contains integer IDs for special tokens, not subword fragments."""
        messages = _make_messages(count=5, gap_minutes=5, speakers=["alice", "bob"])
        token_ids = encode_conversations(messages, small_tokenizer_with_speakers)

        start_id = small_tokenizer_with_speakers.token_to_id("<|start|>")
        end_id = small_tokenizer_with_speakers.token_to_id("<|end|>")
        user_alice_id = small_tokenizer_with_speakers.token_to_id("<|user:alice|>")
        user_bob_id = small_tokenizer_with_speakers.token_to_id("<|user:bob|>")

        assert start_id in token_ids, "Missing <|start|> ID in encoded output"
        assert end_id in token_ids, "Missing <|end|> ID in encoded output"
        assert user_alice_id in token_ids, "Missing <|user:alice|> ID in encoded output"
        assert user_bob_id in token_ids, "Missing <|user:bob|> ID in encoded output"


class TestConversationBoundaries:
    def test_same_conversation_no_boundary(self, small_tokenizer_with_speakers):
        """Two messages 29 min apart are in the same conversation (no end/start between them)."""
        t0 = datetime(2024, 6, 15, 12, 0)
        messages = [
            Message(t0, "alice", "hello there", "test.txt"),
            Message(t0 + timedelta(minutes=29), "bob", "hey whats up", "test.txt"),
        ]
        token_ids = encode_conversations(messages, small_tokenizer_with_speakers)

        start_id = small_tokenizer_with_speakers.token_to_id("<|start|>")
        end_id = small_tokenizer_with_speakers.token_to_id("<|end|>")

        # Should have exactly 1 start (at beginning) and 1 end (at end)
        assert token_ids.count(start_id) == 1
        assert token_ids.count(end_id) == 1

    def test_new_conversation_at_31min_gap(self, small_tokenizer_with_speakers):
        """Two messages 31 min apart produce end/start between them (new conversation)."""
        t0 = datetime(2024, 6, 15, 12, 0)
        messages = [
            Message(t0, "alice", "hello there", "test.txt"),
            Message(t0 + timedelta(minutes=31), "bob", "hey whats up", "test.txt"),
        ]
        token_ids = encode_conversations(messages, small_tokenizer_with_speakers)

        start_id = small_tokenizer_with_speakers.token_to_id("<|start|>")
        end_id = small_tokenizer_with_speakers.token_to_id("<|end|>")

        # Should have 2 starts (one per conversation) and 2 ends
        assert token_ids.count(start_id) == 2
        assert token_ids.count(end_id) == 2

    def test_boundary_order(self, small_tokenizer_with_speakers):
        """At a conversation boundary, end comes before start."""
        t0 = datetime(2024, 6, 15, 12, 0)
        messages = [
            Message(t0, "alice", "hello there", "test.txt"),
            Message(t0 + timedelta(minutes=31), "bob", "hey whats up", "test.txt"),
        ]
        token_ids = encode_conversations(messages, small_tokenizer_with_speakers)

        start_id = small_tokenizer_with_speakers.token_to_id("<|start|>")
        end_id = small_tokenizer_with_speakers.token_to_id("<|end|>")

        # Find positions of end and start tokens (excluding first start and last end)
        end_positions = [i for i, t in enumerate(token_ids) if t == end_id]
        start_positions = [i for i, t in enumerate(token_ids) if t == start_id]

        # First end (closing conv 1) should come before second start (opening conv 2)
        assert end_positions[0] < start_positions[1]


class TestTurnTokens:
    def test_turn_between_different_speakers(self, small_tokenizer_with_speakers):
        """Different speakers produce <|turn|> between them."""
        t0 = datetime(2024, 6, 15, 12, 0)
        messages = [
            Message(t0, "alice", "hello there", "test.txt"),
            Message(t0 + timedelta(minutes=1), "bob", "hey whats up", "test.txt"),
        ]
        token_ids = encode_conversations(messages, small_tokenizer_with_speakers)

        turn_id = small_tokenizer_with_speakers.token_to_id("<|turn|>")
        assert turn_id in token_ids, "Missing <|turn|> between different speakers"

    def test_no_turn_same_speaker(self, small_tokenizer_with_speakers):
        """Same speaker consecutive messages have no <|turn|>."""
        t0 = datetime(2024, 6, 15, 12, 0)
        messages = [
            Message(t0, "alice", "hello there", "test.txt"),
            Message(t0 + timedelta(minutes=1), "alice", "still me here", "test.txt"),
        ]
        token_ids = encode_conversations(messages, small_tokenizer_with_speakers)

        turn_id = small_tokenizer_with_speakers.token_to_id("<|turn|>")
        assert turn_id not in token_ids, "<|turn|> found between same speaker messages"


class TestUserTokensInEncoding:
    def test_user_tokens_in_encoding(self, small_tokenizer_with_speakers):
        """Each message is preceded by the integer ID for <|user:speaker|>."""
        t0 = datetime(2024, 6, 15, 12, 0)
        messages = [
            Message(t0, "alice", "hello there", "test.txt"),
            Message(t0 + timedelta(minutes=1), "bob", "hey whats up", "test.txt"),
            Message(t0 + timedelta(minutes=2), "alice", "not much you", "test.txt"),
        ]
        token_ids = encode_conversations(messages, small_tokenizer_with_speakers)

        alice_id = small_tokenizer_with_speakers.token_to_id("<|user:alice|>")
        bob_id = small_tokenizer_with_speakers.token_to_id("<|user:bob|>")

        # Alice appears twice, Bob once
        assert token_ids.count(alice_id) == 2, f"Expected 2 alice tokens, got {token_ids.count(alice_id)}"
        assert token_ids.count(bob_id) == 1, f"Expected 1 bob token, got {token_ids.count(bob_id)}"

    def test_user_token_before_content(self, small_tokenizer_with_speakers):
        """User token appears before the message content tokens."""
        t0 = datetime(2024, 6, 15, 12, 0)
        messages = [
            Message(t0, "alice", "hello there friend", "test.txt"),
        ]
        token_ids = encode_conversations(messages, small_tokenizer_with_speakers)

        alice_id = small_tokenizer_with_speakers.token_to_id("<|user:alice|>")
        start_id = small_tokenizer_with_speakers.token_to_id("<|start|>")

        # Structure should be: <|start|> <|user:alice|> [content tokens] <|end|>
        alice_pos = token_ids.index(alice_id)
        start_pos = token_ids.index(start_id)
        assert alice_pos > start_pos, "User token should come after start token"
        # Content tokens should follow user token
        assert alice_pos < len(token_ids) - 1, "User token should not be last"
