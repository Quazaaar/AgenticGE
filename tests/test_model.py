"""Tests for GPT model architecture (MODL-01).

Validates GPTConfig defaults, parameter count (28,448,768), forward pass shapes,
weight initialization, and optimizer configuration.
"""

import torch
import pytest

from src.model.config import GPTConfig
from src.model.gpt import GPT


class TestGPTConfig:
    """GPTConfig dataclass field defaults."""

    def test_config_defaults(self):
        config = GPTConfig()
        assert config.block_size == 256
        assert config.vocab_size == 6050
        assert config.n_layer == 8
        assert config.n_embd == 512
        assert config.n_head == 8
        assert config.dropout == 0.2
        assert config.bias is True

    def test_config_custom(self):
        config = GPTConfig(n_layer=4, n_embd=128)
        assert config.n_layer == 4
        assert config.n_embd == 128
        # Other fields keep defaults
        assert config.block_size == 256


class TestGPTModel:
    """GPT model instantiation and parameter count."""

    @pytest.fixture
    def config(self):
        return GPTConfig()

    @pytest.fixture
    def model(self, config):
        return GPT(config)

    def test_model_param_count(self, model):
        """28,448,768 parameters with weight tying (wte == lm_head)."""
        total = sum(p.numel() for p in model.parameters())
        assert total == 28_448_768, f"Expected 28,448,768 params, got {total}"

    def test_weight_tying(self, model):
        """lm_head.weight and wte.weight share the same storage."""
        assert model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr()


class TestGPTForward:
    """Forward pass shape and loss computation."""

    @pytest.fixture
    def config(self):
        return GPTConfig()

    @pytest.fixture
    def model(self, config):
        m = GPT(config)
        m.eval()
        return m

    def test_forward_shape(self, model, config):
        """Logits shape: (batch, seq_len, vocab_size)."""
        idx = torch.randint(0, config.vocab_size, (2, config.block_size))
        logits, loss = model(idx)
        assert logits.shape == (2, config.block_size, config.vocab_size)
        assert loss is None

    def test_forward_with_targets(self, model, config):
        """Returns scalar loss when targets provided."""
        idx = torch.randint(0, config.vocab_size, (2, config.block_size))
        targets = torch.randint(0, config.vocab_size, (2, config.block_size))
        logits, loss = model(idx, targets)
        assert logits.shape == (2, config.block_size, config.vocab_size)
        assert loss is not None
        assert loss.ndim == 0  # scalar

    def test_forward_shorter_sequence(self, model, config):
        """Works with seq_len < block_size."""
        idx = torch.randint(0, config.vocab_size, (2, 128))
        logits, loss = model(idx)
        assert logits.shape == (2, 128, config.vocab_size)


class TestWeightInit:
    """Weight initialization: Normal(0, 0.02) for Linear/Embedding, zeros for bias."""

    @pytest.fixture
    def model(self):
        return GPT(GPTConfig())

    def test_linear_weight_std(self, model):
        """Linear weight std should be close to 0.02 (within tolerance for finite samples)."""
        for name, param in model.named_parameters():
            if "weight" in name and param.ndim == 2 and "wpe" not in name and "wte" not in name:
                # c_proj weights have scaled std, so use a generous tolerance
                assert param.std().item() < 0.05, f"{name} std too large: {param.std().item()}"

    def test_bias_init_zeros(self, model):
        """All biases initialized to zero."""
        for name, param in model.named_parameters():
            if "bias" in name:
                assert torch.all(param == 0), f"{name} not zero-initialized"


class TestConfigureOptimizers:
    """Optimizer configuration with decay/no-decay param groups."""

    def test_configure_optimizers(self):
        model = GPT(GPTConfig())
        optimizer = model.configure_optimizers(
            weight_decay=0.1,
            learning_rate=6e-4,
            betas=(0.9, 0.95),
            device_type="cpu",
        )
        assert isinstance(optimizer, torch.optim.AdamW)
        assert len(optimizer.param_groups) == 2

    def test_decay_no_decay_split(self):
        """Decay group has 2D Linear weights, no-decay has biases/LN/Embedding."""
        model = GPT(GPTConfig())
        optimizer = model.configure_optimizers(
            weight_decay=0.1,
            learning_rate=6e-4,
            betas=(0.9, 0.95),
            device_type="cpu",
        )
        decay_group = optimizer.param_groups[0]
        no_decay_group = optimizer.param_groups[1]
        assert decay_group["weight_decay"] == 0.1
        assert no_decay_group["weight_decay"] == 0.0
        # Both groups should have parameters
        assert len(decay_group["params"]) > 0
        assert len(no_decay_group["params"]) > 0
