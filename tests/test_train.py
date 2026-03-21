"""Tests for scripts/train.py training infrastructure.

Tests cover: get_batch, get_lr, OverfitMonitor, checkpoint round-trip,
and estimate_loss.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

# Allow importing from scripts/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))


@pytest.fixture
def tiny_data_dir(tmp_path):
    """Create tiny synthetic train.bin and val.bin in tmp_path."""
    rng = np.random.default_rng(42)
    # 1000 tokens, range [0, 100), stored as uint16
    train_data = rng.integers(0, 100, size=1000, dtype=np.uint16)
    val_data = rng.integers(0, 100, size=500, dtype=np.uint16)
    train_data.tofile(tmp_path / "train.bin")
    val_data.tofile(tmp_path / "val.bin")
    return tmp_path


@pytest.fixture
def small_config():
    """Small model config for fast tests."""
    from src.model.config import GPTConfig

    return GPTConfig(
        block_size=32,
        vocab_size=100,
        n_layer=2,
        n_embd=64,
        n_head=2,
        dropout=0.0,
        bias=True,
    )


# --- get_batch tests ---


class TestGetBatch:
    def test_get_batch_shape(self, tiny_data_dir, small_config):
        from train import get_batch

        batch_size = 4
        x, y = get_batch(
            "train", str(tiny_data_dir), small_config.block_size, batch_size, "cpu"
        )
        assert x.shape == (batch_size, small_config.block_size)
        assert y.shape == (batch_size, small_config.block_size)
        assert x.dtype == torch.int64
        assert y.dtype == torch.int64

    def test_get_batch_targets_offset(self, tiny_data_dir, small_config):
        """y should be x shifted by 1 position."""
        from train import get_batch

        # Use a deterministic seed
        torch.manual_seed(0)
        x, y = get_batch("train", str(tiny_data_dir), small_config.block_size, 2, "cpu")
        # Load raw data to verify
        data = np.memmap(
            str(tiny_data_dir / "train.bin"), dtype=np.uint16, mode="r"
        )
        # For each batch item, check that y[i] == data[start+1:start+1+block_size]
        # We can verify by checking that for each row, x[row, 1:] == y[row, :-1]
        # (since y = x shifted by 1, x[1:] should equal y[:-1])
        assert torch.equal(x[:, 1:], y[:, :-1])

    def test_get_batch_bounds(self, tiny_data_dir, small_config):
        """No index out of bounds with random sampling."""
        from train import get_batch

        # Run multiple times to check bounds
        for _ in range(50):
            x, y = get_batch(
                "train", str(tiny_data_dir), small_config.block_size, 8, "cpu"
            )
            assert x.shape == (8, small_config.block_size)
            assert y.shape == (8, small_config.block_size)


# --- get_lr tests ---


class TestGetLr:
    def test_get_lr_warmup(self):
        from train import get_lr

        lr_0 = get_lr(0)
        lr_50 = get_lr(50)
        lr_100 = get_lr(100)
        assert lr_0 < lr_50 < lr_100
        assert abs(lr_100 - 6e-4) < 1e-6

    def test_get_lr_decay(self):
        from train import get_lr

        lr_100 = get_lr(100)
        lr_2500 = get_lr(2500)
        lr_5000 = get_lr(5000)
        assert lr_100 > lr_2500 > lr_5000
        assert abs(lr_5000 - 6e-5) < 1e-6

    def test_get_lr_beyond_decay(self):
        from train import get_lr

        lr_10000 = get_lr(10000)
        assert abs(lr_10000 - 6e-5) < 1e-6


# --- OverfitMonitor tests ---


class TestOverfitMonitor:
    def test_overfit_monitor_no_warning(self):
        from train import OverfitMonitor

        monitor = OverfitMonitor(patience=3, max_ratio=2.0)
        # Improving val loss each time
        assert monitor.check(2.0, 2.0) is False
        assert monitor.check(1.8, 1.8) is False
        assert monitor.check(1.6, 1.6) is False
        assert monitor.consecutive_increases == 0

    def test_overfit_monitor_warning(self, capsys):
        from train import OverfitMonitor

        monitor = OverfitMonitor(patience=3, max_ratio=2.0)
        # Establish baseline
        monitor.check(2.0, 1.0)
        # 3 consecutive val increases with train decreases
        monitor.check(1.9, 1.1)
        monitor.check(1.8, 1.2)
        monitor.check(1.7, 1.3)
        captured = capsys.readouterr()
        assert "WARNING" in captured.out

    def test_overfit_monitor_stop(self):
        from train import OverfitMonitor

        monitor = OverfitMonitor(patience=3, max_ratio=2.0)
        # Set best val loss
        monitor.check(2.0, 1.0)
        # Val loss exceeds 2x best (1.0 * 2 = 2.0, so > 2.0 triggers stop)
        result = monitor.check(1.5, 2.1)
        assert result is True


# --- Checkpoint tests ---


class TestCheckpoint:
    def test_checkpoint_roundtrip(self, tmp_path, small_config):
        from src.model.gpt import GPT

        from train import load_checkpoint, save_checkpoint

        # Create model and optimizer
        model = GPT(small_config)
        model.eval()
        optimizer = model.configure_optimizers(0.1, 6e-4, (0.9, 0.95), "cpu")

        # Generate reference output
        torch.manual_seed(42)
        test_input = torch.randint(0, small_config.vocab_size, (1, 16))
        with torch.no_grad():
            logits_before, _ = model(test_input)

        # Save checkpoint
        ckpt_path = tmp_path / "test_ckpt.pt"
        save_checkpoint(model, optimizer, small_config, 100, 1.5, str(ckpt_path))

        # Load into fresh model
        loaded_model, ckpt_data = load_checkpoint(str(ckpt_path), "cpu")
        loaded_model.eval()

        # Check metadata
        assert ckpt_data["iter_num"] == 100
        assert ckpt_data["best_val_loss"] == 1.5

        # Check logits match
        with torch.no_grad():
            logits_after, _ = loaded_model(test_input)
        assert torch.allclose(logits_before, logits_after, atol=1e-6)


# --- estimate_loss tests ---


class TestEstimateLoss:
    def test_estimate_loss(self, tiny_data_dir, small_config):
        from src.model.gpt import GPT

        from train import estimate_loss

        model = GPT(small_config)
        model.eval()
        losses = estimate_loss(
            model,
            str(tiny_data_dir),
            small_config.block_size,
            batch_size=4,
            device="cpu",
            eval_iters=5,
        )
        assert "train" in losses
        assert "val" in losses
        assert isinstance(losses["train"], float)
        assert isinstance(losses["val"], float)
        assert losses["train"] > 0
        assert losses["val"] > 0
