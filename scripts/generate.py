#!/usr/bin/env python
"""Generate text samples from a trained GPT checkpoint.

Loads a checkpoint, generates N samples with configurable temperature,
top-k, and optional user conditioning (D-17, D-18, D-19, D-20).
"""

import argparse
import sys
from pathlib import Path

import torch

# Add project root to path so we can import src.*
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.data.tokenizer import load_tokenizer
from src.model.generate import generate

# Import load_checkpoint from train.py (same scripts/ directory)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import load_checkpoint


def main():
    parser = argparse.ArgumentParser(
        description="Generate text samples from a trained GPT checkpoint"
    )
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/best.pt",
        help="Path to model checkpoint (default: checkpoints/best.pt)",
    )
    parser.add_argument(
        "--tokenizer",
        default="data/processed/tokenizer.json",
        help="Path to tokenizer JSON (default: data/processed/tokenizer.json)",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=5,
        help="Number of samples to generate (default: 5)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Maximum tokens per sample (D-18, default: 512)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature (D-17, default: 0.8)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=40,
        help="Top-k filtering (D-17, default: 40)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--user",
        type=str,
        default=None,
        help="Username for user-conditioned generation (D-20)",
    )
    args = parser.parse_args()

    # Validate paths
    if not Path(args.checkpoint).exists():
        print(f"ERROR: Checkpoint not found: {args.checkpoint}")
        print("Train a model first: make train")
        sys.exit(1)
    if not Path(args.tokenizer).exists():
        print(f"ERROR: Tokenizer not found: {args.tokenizer}")
        print("Run data pipeline first: make prepare-data")
        sys.exit(1)

    # Setup device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    model, ckpt = load_checkpoint(args.checkpoint, device)
    model.eval()
    print(f"Model loaded (iter {ckpt['iter_num']}, val loss {ckpt['best_val_loss']:.4f})")

    # Load tokenizer
    print(f"Loading tokenizer: {args.tokenizer}")
    tokenizer = load_tokenizer(args.tokenizer)

    # Get special token IDs
    start_id = tokenizer.token_to_id("<|start|>")
    end_id = tokenizer.token_to_id("<|end|>")

    if start_id is None:
        print("WARNING: <|start|> token not found in tokenizer")
        start_id = 0
    if end_id is None:
        print("WARNING: <|end|> token not found in tokenizer")
        end_id = None

    # Set random seed if provided
    if args.seed is not None:
        torch.manual_seed(args.seed)
        print(f"Random seed: {args.seed}")

    print(
        f"\nGenerating {args.num_samples} samples "
        f"(temp={args.temperature}, top_k={args.top_k}, "
        f"max_tokens={args.max_tokens})"
    )
    if args.user:
        print(f"User-conditioned: {args.user}")
    print()

    # Generate samples
    for i in range(args.num_samples):
        # Build seed sequence (D-20)
        seed_ids = [start_id]
        if args.user:
            user_token = f"<|user:{args.user}|>"
            user_id = tokenizer.token_to_id(user_token)
            if user_id is not None:
                seed_ids.append(user_id)
            else:
                print(f"WARNING: User token '{user_token}' not found in tokenizer")

        # Convert to tensor
        idx = torch.tensor([seed_ids], dtype=torch.long, device=device)

        # Generate
        output = generate(
            model,
            idx,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            end_token_id=end_id,
        )

        # Decode (skip seed tokens)
        token_ids = output[0, len(seed_ids) :].tolist()

        # Remove end token from output if present
        if end_id is not None and end_id in token_ids:
            token_ids = token_ids[: token_ids.index(end_id)]

        decoded = tokenizer.decode(token_ids)
        print(f"--- Sample {i + 1} ---")
        print(decoded)
        print()


if __name__ == "__main__":
    main()
