"""Train a custom BPE tokenizer on the cleaned Discord chat corpus.

Trains on plain text (no conversation structure tokens). Special tokens
(<|start|>, <|end|>, <|turn|>, <|user:*|>, <|pad|>, <|unk|>) are added
as atomic single-ID tokens after BPE training, so they are never
fragmented into subwords during encoding.
"""

import json

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer


def train_tokenizer(
    corpus_path: str,
    output_path: str,
    speakers: list[str],
    vocab_size: int = 6000,
) -> Tokenizer:
    """Train a BPE tokenizer on a plain-text corpus and save it.

    Args:
        corpus_path: Path to corpus.txt (one message per line, plain text).
        output_path: Path to save the trained tokenizer JSON.
        speakers: List of normalized speaker names for <|user:*|> tokens.
        vocab_size: Target base vocabulary size (before special tokens).

    Returns:
        The trained Tokenizer object with all special tokens added.
    """
    # Create tokenizer with BPE model
    tokenizer = Tokenizer(BPE(unk_token="<|unk|>"))

    # Whitespace pre-tokenizer: splits on \w+|[^\w\s]+ (whitespace + punctuation)
    # Preserves case per D-16
    tokenizer.pre_tokenizer = Whitespace()

    # Train BPE with unk and pad as initial special tokens (IDs 0 and 1)
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|unk|>", "<|pad|>"],
        show_progress=True,
        max_token_length=24,
    )
    tokenizer.train([corpus_path], trainer)

    # Add conversation structure tokens AFTER training (appended at end of vocab)
    tokenizer.add_special_tokens(["<|start|>", "<|end|>", "<|turn|>"])

    # Add per-user tokens (sorted for deterministic ordering)
    user_tokens = [f"<|user:{s}|>" for s in sorted(speakers)]
    tokenizer.add_special_tokens(user_tokens)

    # Save
    tokenizer.save(output_path)

    # Print summary
    final_vocab_size = tokenizer.get_vocab_size()
    print(f"Tokenizer trained: {final_vocab_size} total tokens")
    print(f"  Base vocab: {vocab_size}")
    print(f"  Special tokens: {final_vocab_size - vocab_size + 2}")
    print(f"  <|unk|> ID: {tokenizer.token_to_id('<|unk|>')}")
    print(f"  <|pad|> ID: {tokenizer.token_to_id('<|pad|>')}")
    print(f"  <|start|> ID: {tokenizer.token_to_id('<|start|>')}")
    print(f"  <|end|> ID: {tokenizer.token_to_id('<|end|>')}")
    print(f"  <|turn|> ID: {tokenizer.token_to_id('<|turn|>')}")

    return tokenizer


def load_tokenizer(path: str) -> Tokenizer:
    """Load a trained tokenizer from a JSON file.

    Args:
        path: Path to the tokenizer JSON file.

    Returns:
        The loaded Tokenizer object.
    """
    return Tokenizer.from_file(path)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    corpus_path = "data/processed/corpus.txt"
    manifest_path = "data/processed/manifest.json"
    output_path = "data/processed/tokenizer.json"

    # Check inputs exist
    if not Path(corpus_path).exists():
        print(f"ERROR: {corpus_path} not found. Run `make prepare-data` first.")
        sys.exit(1)
    if not Path(manifest_path).exists():
        print(f"ERROR: {manifest_path} not found. Run `make prepare-data` first.")
        sys.exit(1)

    # Get unique speakers from manifest
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    speakers = sorted(set(entry["speaker"] for entry in manifest))

    print(f"Training BPE tokenizer on {corpus_path}")
    print(f"Found {len(speakers)} unique speakers")

    tokenizer = train_tokenizer(corpus_path, output_path, speakers)

    # Print sample encodings
    print("\nSample encodings:")
    with open(corpus_path, encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    for line in lines[:3]:
        encoded = tokenizer.encode(line)
        print(f"  '{line[:60]}...' -> {len(encoded.ids)} tokens")
