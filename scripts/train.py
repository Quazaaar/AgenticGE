#!/usr/bin/env python
"""Train GPT model on preprocessed Discord chat data.

Following nanoGPT train.py pattern. Implements:
- Memory-mapped data loading with random window sampling (D-11)
- Cosine LR schedule with linear warmup (D-05, D-06)
- Mixed precision training (D-08)
- Overfitting monitoring (D-16)
- Checkpoint management (D-14)
- Optional wandb logging (D-15)
- Optional torch.compile (D-10)
"""

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

# Add project root to path so we can import src.*
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.model.config import GPTConfig
from src.model.gpt import GPT


# ---------------------------------------------------------------------------
# Data loading (Pattern 2: nanoGPT memmap)
# ---------------------------------------------------------------------------

def get_batch(split, data_dir, block_size, batch_size, device):
    """Load a batch of random windows from the memory-mapped data file.

    Re-creates memmap each call to avoid memory leaks (nanoGPT pattern).
    Casts uint16 -> int64 as required by PyTorch embedding layers.

    Args:
        split: 'train' or 'val'.
        data_dir: Directory containing train.bin / val.bin.
        block_size: Context length (number of tokens per window).
        batch_size: Number of windows per batch.
        device: Target device ('cpu' or 'cuda').

    Returns:
        Tuple (x, y) where x is input and y is target (x shifted right by 1).
    """
    data = np.memmap(
        os.path.join(data_dir, f"{split}.bin"), dtype=np.uint16, mode="r"
    )
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack(
        [torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix]
    )
    y = torch.stack(
        [torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix]
    )
    x, y = x.to(device), y.to(device)
    return x, y


# ---------------------------------------------------------------------------
# Learning rate schedule (Pattern 3: cosine with linear warmup)
# ---------------------------------------------------------------------------

def get_lr(it, warmup_iters=100, lr_decay_iters=5000,
           learning_rate=6e-4, min_lr=6e-5):
    """Compute learning rate for iteration `it`.

    Linear warmup for first `warmup_iters` steps, then cosine decay
    down to `min_lr` over `lr_decay_iters` steps.

    Args:
        it: Current iteration number.
        warmup_iters: Number of warmup steps (D-06: 100).
        lr_decay_iters: End of cosine decay (D-06: 5000).
        learning_rate: Peak learning rate (D-05: 6e-4).
        min_lr: Minimum learning rate (D-06: 6e-5).

    Returns:
        Learning rate for this iteration.
    """
    # Linear warmup
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    # Past decay: floor
    if it > lr_decay_iters:
        return min_lr
    # Cosine decay
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


# ---------------------------------------------------------------------------
# Overfitting monitor (D-16)
# ---------------------------------------------------------------------------

class OverfitMonitor:
    """Monitor training for overfitting.

    Warns after `patience` consecutive val loss increases (with decreasing
    train loss). Signals stop when val loss exceeds `max_ratio` * best.
    """

    def __init__(self, patience=3, max_ratio=2.0):
        self.patience = patience
        self.max_ratio = max_ratio
        self.best_val_loss = float("inf")
        self.consecutive_increases = 0
        self.prev_val_loss = float("inf")
        self.prev_train_loss = float("inf")

    def check(self, train_loss, val_loss):
        """Check for overfitting.

        Args:
            train_loss: Current training loss.
            val_loss: Current validation loss.

        Returns:
            True if training should stop (val loss > max_ratio * best).
        """
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.consecutive_increases = 0
        elif val_loss > self.prev_val_loss and train_loss < self.prev_train_loss:
            self.consecutive_increases += 1
            if self.consecutive_increases >= self.patience:
                print(
                    f"WARNING: val loss increased {self.consecutive_increases} "
                    f"consecutive evals while train loss decreased"
                )
        else:
            self.consecutive_increases = 0

        self.prev_val_loss = val_loss
        self.prev_train_loss = train_loss

        if val_loss > self.max_ratio * self.best_val_loss:
            print(
                f"STOPPING: val loss {val_loss:.4f} > {self.max_ratio}x "
                f"best {self.best_val_loss:.4f}"
            )
            return True  # should stop
        return False  # continue


# ---------------------------------------------------------------------------
# Loss estimation
# ---------------------------------------------------------------------------

@torch.no_grad()
def estimate_loss(model, data_dir, block_size, batch_size, device, eval_iters=20):
    """Average loss over multiple batches for both train and val splits.

    Args:
        model: GPT model instance.
        data_dir: Directory containing train.bin / val.bin.
        block_size: Context length.
        batch_size: Batch size for evaluation.
        device: Target device.
        eval_iters: Number of batches to average over.

    Returns:
        Dict with 'train' and 'val' average loss values.
    """
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(split, data_dir, block_size, batch_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


# ---------------------------------------------------------------------------
# Checkpoint management (Pattern 5, D-14)
# ---------------------------------------------------------------------------

def save_checkpoint(model, optimizer, config, iter_num, best_val_loss, path):
    """Save model checkpoint.

    Saves model state_dict, optimizer state_dict, model config as dict,
    iteration number, and best validation loss.

    Args:
        model: GPT model instance.
        optimizer: Optimizer instance.
        config: GPTConfig instance.
        iter_num: Current iteration number.
        best_val_loss: Best validation loss seen so far.
        path: File path to save the checkpoint.
    """
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "model_args": dataclasses.asdict(config),
        "iter_num": iter_num,
        "best_val_loss": best_val_loss,
    }
    torch.save(checkpoint, path)


def load_checkpoint(path, device):
    """Load a checkpoint and reconstruct the model.

    Rebuilds GPTConfig from saved model_args, creates a new GPT model,
    and loads the saved state dict.

    Args:
        path: File path to the checkpoint.
        device: Target device ('cpu' or 'cuda').

    Returns:
        Tuple (model, checkpoint_dict).
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = GPTConfig(**checkpoint["model_args"])
    model = GPT(config)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    return model, checkpoint


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train GPT on preprocessed Discord chat data")
    parser.add_argument("--data-dir", default="data/processed", help="Data directory with train.bin/val.bin")
    parser.add_argument("--out-dir", default="checkpoints", help="Output directory for checkpoints")
    parser.add_argument("--max-iters", type=int, default=5000, help="Maximum training iterations (D-09)")
    parser.add_argument("--eval-interval", type=int, default=250, help="Evaluate every N steps (D-13)")
    parser.add_argument("--save-interval", type=int, default=1000, help="Save checkpoint every N steps (D-14)")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size (D-07)")
    parser.add_argument("--wandb", action="store_true", help="Enable wandb logging (D-15)")
    parser.add_argument("--compile", action="store_true", help="Use torch.compile (D-10)")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    # Setup device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_type = "cuda" if "cuda" in device else "cpu"
    print(f"Device: {device}")

    # Load stats for vocab_size
    stats_path = os.path.join(args.data_dir, "stats.json")
    with open(stats_path) as f:
        stats = json.load(f)

    # Create model config (D-02)
    config = GPTConfig(
        block_size=256,
        vocab_size=stats["vocab_size"],
        n_layer=8,
        n_embd=512,
        n_head=8,
        dropout=0.2,
        bias=True,
    )

    # Create or resume model
    start_iter = 0
    best_val_loss = float("inf")

    if args.resume:
        print(f"Resuming from {args.resume}")
        model, ckpt = load_checkpoint(args.resume, device)
        start_iter = ckpt["iter_num"]
        best_val_loss = ckpt["best_val_loss"]
        config = GPTConfig(**ckpt["model_args"])
    else:
        model = GPT(config)
        model.to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} parameters")

    # Optional torch.compile (D-10, Pitfall 1: fails on Windows CUDA)
    if args.compile:
        try:
            model = torch.compile(model)
            print("Model compiled successfully")
        except Exception as e:
            print(f"torch.compile() not available: {e}")
            print("Continuing without compilation")

    # Configure optimizer (D-05)
    optimizer = model.configure_optimizers(
        weight_decay=0.1,
        learning_rate=6e-4,
        betas=(0.9, 0.95),
        device_type=device_type,
    )

    # Mixed precision setup (D-08, Pitfall 5, Pitfall 6)
    if device_type == "cuda":
        # Check for Ampere+ (compute capability >= 8.0) for bfloat16
        if torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
            print("Mixed precision: bfloat16 (Ampere+ GPU)")
        else:
            dtype = torch.float16
            print("Mixed precision: float16")
        ctx = torch.amp.autocast(device_type=device_type, dtype=dtype)
        # GradScaler only needed for float16, not bfloat16 (Pitfall 6)
        scaler = torch.amp.GradScaler(enabled=(dtype == torch.float16))
    else:
        dtype = torch.float32
        ctx = nullcontext()
        scaler = torch.amp.GradScaler(enabled=False)
        print("CPU mode: no mixed precision")

    # Optional wandb (D-15)
    if args.wandb:
        try:
            import wandb

            wandb.init(project="agenticge", config=dataclasses.asdict(config))
            print("wandb logging enabled")
        except ImportError:
            print("wandb not installed, skipping")
            args.wandb = False

    # Create output directory
    os.makedirs(args.out_dir, exist_ok=True)

    # Overfitting monitor (D-16)
    monitor = OverfitMonitor(patience=3, max_ratio=2.0)

    # Track periodic checkpoint paths for cleanup (keep last 2)
    periodic_checkpoints = []

    # Gradient clipping value
    grad_clip = 1.0

    print(f"\nTraining for {args.max_iters} iterations")
    print(f"  Eval every {args.eval_interval} steps")
    print(f"  Save every {args.save_interval} steps")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Block size: {config.block_size}")
    print()

    t0 = time.time()

    for iter_num in range(start_iter, args.max_iters):
        # Set learning rate for this step
        lr = get_lr(iter_num)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # Evaluate periodically (D-13: every 250 steps)
        if iter_num % args.eval_interval == 0:
            losses = estimate_loss(
                model, args.data_dir, config.block_size, args.batch_size, device
            )
            print(
                f"step {iter_num:5d} | train loss {losses['train']:.4f} | "
                f"val loss {losses['val']:.4f} | lr {lr:.2e}"
            )

            # Check overfitting
            should_stop = monitor.check(losses["train"], losses["val"])

            # Save best checkpoint
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                best_path = os.path.join(args.out_dir, "best.pt")
                save_checkpoint(model, optimizer, config, iter_num, best_val_loss, best_path)
                print(f"  -> Saved best checkpoint (val loss: {best_val_loss:.4f})")

            if should_stop:
                print("Early stopping triggered by overfitting monitor")
                break

            # wandb logging
            if args.wandb:
                wandb.log(
                    {
                        "train/loss": losses["train"],
                        "val/loss": losses["val"],
                        "lr": lr,
                        "iter": iter_num,
                    }
                )

        # Forward + backward with mixed precision
        x, y = get_batch("train", args.data_dir, config.block_size, args.batch_size, device)
        with ctx:
            logits, loss = model(x, y)

        scaler.scale(loss).backward()

        # Gradient clipping
        if grad_clip != 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        # Periodic checkpoint save (D-14: every 1000 steps)
        if iter_num > 0 and iter_num % args.save_interval == 0:
            ckpt_path = os.path.join(args.out_dir, f"ckpt_{iter_num:05d}.pt")
            save_checkpoint(model, optimizer, config, iter_num, best_val_loss, ckpt_path)
            print(f"  -> Saved periodic checkpoint: {ckpt_path}")
            periodic_checkpoints.append(ckpt_path)

            # Keep only last 2 periodic checkpoints (D-14)
            while len(periodic_checkpoints) > 2:
                old_path = periodic_checkpoints.pop(0)
                if os.path.exists(old_path):
                    os.remove(old_path)
                    print(f"  -> Removed old checkpoint: {old_path}")

    # Training complete
    dt = time.time() - t0
    print(f"\nTraining complete in {dt:.1f}s")
    print(f"  Total iterations: {iter_num + 1}")
    print(f"  Best val loss: {best_val_loss:.4f}")
    print(f"  Checkpoints in: {args.out_dir}/")

    if args.wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
