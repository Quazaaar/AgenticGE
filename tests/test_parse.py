from datetime import datetime

from src.data.parse import Message, parse_file


def test_header_parsing(sample_export_file):
    """parse_file on a file with sample messages returns Message objects with correct fields."""
    messages = parse_file(sample_export_file)
    # The sample has 7 messages (not counting preamble lines)
    assert len(messages) == 7

    # Check first message fields
    msg = messages[0]
    assert isinstance(msg, Message)
    assert msg.timestamp == datetime(2022, 6, 3, 19, 35)
    assert msg.speaker == "Deleted User"
    assert msg.content == "HI"
    assert msg.source_file == sample_export_file


def test_multiline_messages(sample_export_file):
    """A message header followed by 3 content lines produces a single Message with content joined by newlines."""
    messages = parse_file(sample_export_file)
    # 4th message (index 3) is the multiline one from lilikois
    multiline_msg = messages[3]
    assert multiline_msg.speaker == "lilikois"
    assert multiline_msg.content == "this is a multiline message\nwith a second line\nand a third line"


def test_file_preamble(sample_export_file):
    """Preamble lines (======, Guild:, Channel:) before the first header are skipped."""
    messages = parse_file(sample_export_file)
    # No message should contain preamble content
    for msg in messages:
        assert "======" not in msg.content
        assert "Guild:" not in msg.content
        assert "Channel:" not in msg.content


def test_empty_content_lines(tmp_path):
    """Blank lines between headers are handled without producing phantom messages."""
    content = """\
[6/3/2022 7:35 PM] user1
hello


[6/3/2022 7:36 PM] user2
world
"""
    filepath = tmp_path / "test_blanks.txt"
    filepath.write_text(content, encoding="utf-8")
    messages = parse_file(str(filepath))
    assert len(messages) == 2
    assert messages[0].content == "hello"
    assert messages[1].content == "world"


def test_timestamp_parsing(tmp_path):
    """Timestamp '6/3/2022 7:35 PM' parses to datetime(2022, 6, 3, 19, 35)."""
    content = "[6/3/2022 7:35 PM] testuser\nhello\n"
    filepath = tmp_path / "test_ts.txt"
    filepath.write_text(content, encoding="utf-8")
    messages = parse_file(str(filepath))
    assert messages[0].timestamp == datetime(2022, 6, 3, 19, 35)


def test_deleted_user(sample_export_file):
    """Speaker 'Deleted User' is preserved as-is (normalization happens in clean step)."""
    messages = parse_file(sample_export_file)
    deleted_msgs = [m for m in messages if m.speaker == "Deleted User"]
    assert len(deleted_msgs) == 2
    assert deleted_msgs[0].speaker == "Deleted User"
