"""Encode conversations and produce nanoGPT-compatible binary training splits.

Conversation structure tokens (<|start|>, <|end|>, <|turn|>, <|user:*|>) are
inserted as integer token IDs during encoding -- NOT embedded as text strings
in the corpus. This prevents BPE from fragmenting special tokens (Pitfall 9).

Output: train.bin and val.bin as numpy uint16 arrays, stats.json with corpus metrics.
"""

import json

import numpy as np
from tokenizers import Tokenizer

from src.data.parse import Message


def encode_conversations(messages: list[Message], tokenizer: Tokenizer) -> list[int]:
    """Encode messages into token IDs with conversation structure tokens.

    Messages must already be sorted chronologically and cleaned.
    Conversation boundaries are detected by 30-minute gaps between messages.
    Structure tokens are inserted as integer IDs (not encoded as text).

    Args:
        messages: Sorted, cleaned messages.
        tokenizer: Trained tokenizer with special tokens.

    Returns:
        List of token IDs with conversation structure.
    """
    if not messages:
        return []

    token_ids: list[int] = []
    prev_time = None
    prev_speaker = None

    # Cache special token IDs
    start_id = tokenizer.token_to_id("<|start|>")
    end_id = tokenizer.token_to_id("<|end|>")
    turn_id = tokenizer.token_to_id("<|turn|>")

    for msg in messages:
        if prev_time is not None:
            gap = (msg.timestamp - prev_time).total_seconds()
        else:
            gap = float("inf")

        if gap > 1800:  # 30-minute boundary
            if prev_time is not None:
                # Close previous conversation
                token_ids.append(end_id)
            # Start new conversation
            token_ids.append(start_id)
            prev_speaker = None
        elif prev_time is None:
            # First message overall
            token_ids.append(start_id)

        # Turn token between different speakers (not at conversation start)
        if prev_speaker is not None and msg.speaker != prev_speaker:
            token_ids.append(turn_id)

        # User token before each message
        user_token = f"<|user:{msg.speaker}|>"
        user_id = tokenizer.token_to_id(user_token)
        if user_id is not None:
            token_ids.append(user_id)

        # Encode message content
        encoded = tokenizer.encode(msg.content)
        token_ids.extend(encoded.ids)

        prev_time = msg.timestamp
        prev_speaker = msg.speaker

    # Close final conversation
    if prev_time is not None:
        token_ids.append(end_id)

    return token_ids


def prepare_binary(
    messages: list[Message],
    tokenizer: Tokenizer,
    output_dir: str,
    split_ratio: float = 0.9,
) -> dict:
    """Encode messages, split chronologically, and write binary files.

    Args:
        messages: All cleaned messages (will be sorted by timestamp).
        tokenizer: Trained tokenizer with special tokens.
        output_dir: Directory to write train.bin and val.bin.
        split_ratio: Fraction of messages for training (default 0.9).

    Returns:
        Dict with statistics: train_tokens, val_tokens, total_tokens,
        vocab_size, split_ratio_actual, num_conversations, num_speakers,
        num_train_messages, num_val_messages.
    """
    # Sort by timestamp
    sorted_msgs = sorted(messages, key=lambda m: m.timestamp)

    # Split by message count (chronological)
    split_idx = int(len(sorted_msgs) * split_ratio)
    train_messages = sorted_msgs[:split_idx]
    val_messages = sorted_msgs[split_idx:]

    # Encode each split separately (conversations don't cross splits)
    train_ids = encode_conversations(train_messages, tokenizer)
    val_ids = encode_conversations(val_messages, tokenizer)

    # Verify vocab fits in uint16
    vocab_size = tokenizer.get_vocab_size()
    assert vocab_size < 65536, f"Vocab size {vocab_size} exceeds uint16 max (65535)"

    # Convert to numpy uint16 arrays and write
    train_arr = np.array(train_ids, dtype=np.uint16)
    val_arr = np.array(val_ids, dtype=np.uint16)

    train_arr.tofile(f"{output_dir}/train.bin")
    val_arr.tofile(f"{output_dir}/val.bin")

    # Count conversations (number of start tokens)
    start_id = tokenizer.token_to_id("<|start|>")
    num_conversations = train_ids.count(start_id) + val_ids.count(start_id)

    # Count unique speakers
    num_speakers = len(set(m.speaker for m in sorted_msgs))

    total_tokens = len(train_ids) + len(val_ids)

    return {
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "total_tokens": total_tokens,
        "vocab_size": vocab_size,
        "split_ratio_actual": len(train_ids) / total_tokens if total_tokens > 0 else 0,
        "num_conversations": num_conversations,
        "num_speakers": num_speakers,
        "num_train_messages": len(train_messages),
        "num_val_messages": len(val_messages),
        "num_messages": len(sorted_msgs),
    }


def write_stats(
    stats: dict, speakers: list[str], output_path: str
) -> None:
    """Write corpus statistics to a JSON file.

    Args:
        stats: Statistics dict from prepare_binary.
        speakers: List of all speaker names.
        output_path: Path to write stats.json.
    """
    output = {
        "vocab_size": stats["vocab_size"],
        "total_tokens": stats["total_tokens"],
        "train_tokens": stats["train_tokens"],
        "val_tokens": stats["val_tokens"],
        "split_ratio_actual": round(stats["split_ratio_actual"], 4),
        "num_messages": stats["num_messages"],
        "num_train_messages": stats["num_train_messages"],
        "num_val_messages": stats["num_val_messages"],
        "num_conversations": stats["num_conversations"],
        "num_speakers": stats["num_speakers"],
        "speakers": sorted(speakers),
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    import glob
    import sys
    from pathlib import Path

    from src.data.clean import clean_messages, get_unique_speakers, write_corpus
    from src.data.parse import parse_all_files
    from src.data.tokenizer import train_tokenizer

    training_data_dir = "training_data"
    processed_dir = "data/processed"

    # Ensure output directory exists
    Path(processed_dir).mkdir(parents=True, exist_ok=True)

    # Step 1: Parse all training files
    filepaths = sorted(glob.glob(f"{training_data_dir}/*.txt"))
    if not filepaths:
        print(f"ERROR: No .txt files found in {training_data_dir}/")
        sys.exit(1)

    print(f"Parsing {len(filepaths)} files from {training_data_dir}/")
    messages = parse_all_files(filepaths)
    print(f"  Raw messages: {len(messages):,}")

    # Step 2: Clean messages
    cleaned = clean_messages(messages)
    print(f"  Clean messages: {len(cleaned):,}")

    # Step 3: Write corpus (plain text, no conversation tokens)
    corpus_path = f"{processed_dir}/corpus.txt"
    manifest_path = f"{processed_dir}/manifest.json"
    write_corpus(cleaned, corpus_path, manifest_path)
    print(f"  Corpus written to {corpus_path}")

    # Step 4: Train tokenizer on plain text corpus
    speakers = get_unique_speakers(cleaned)
    tokenizer_path = f"{processed_dir}/tokenizer.json"
    print(f"\nTraining BPE tokenizer ({len(speakers)} speakers)...")
    tokenizer = train_tokenizer(corpus_path, tokenizer_path, speakers)

    # Step 5: Encode and split
    print("\nEncoding and splitting...")
    stats = prepare_binary(cleaned, tokenizer, processed_dir, split_ratio=0.9)

    # Step 6: Write stats
    stats_path = f"{processed_dir}/stats.json"
    write_stats(stats, speakers, stats_path)

    # Summary
    print(f"\nPipeline complete:")
    print(f"  Vocab size: {stats['vocab_size']:,}")
    print(f"  Total tokens: {stats['total_tokens']:,}")
    print(f"  Train tokens: {stats['train_tokens']:,}")
    print(f"  Val tokens: {stats['val_tokens']:,}")
    print(f"  Split ratio: {stats['split_ratio_actual']:.4f}")
    print(f"  Conversations: {stats['num_conversations']:,}")
    print(f"  Speakers: {stats['num_speakers']}")
    print(f"\n  Output files:")
    print(f"    {processed_dir}/tokenizer.json")
    print(f"    {processed_dir}/train.bin ({Path(f'{processed_dir}/train.bin').stat().st_size:,} bytes)")
    print(f"    {processed_dir}/val.bin ({Path(f'{processed_dir}/val.bin').stat().st_size:,} bytes)")
    print(f"    {processed_dir}/stats.json")
