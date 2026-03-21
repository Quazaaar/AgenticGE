"""Tests for autoregressive generation with stop-token support (MODL-04).

Validates generation output length, stop-token behavior, max_new_tokens limit,
temperature effects, top-k filtering, context cropping, and tokenizer decode.
"""

import torch
import pytest

from src.model.config import GPTConfig
from src.model.generate import generate
from src.model.gpt import GPT


# Small config for fast tests
SMALL_CONFIG = GPTConfig(
    n_layer=2, n_embd=64, n_head=2, block_size=32, vocab_size=6050
)


@pytest.fixture
def small_model():
    """Small GPT model for fast test execution."""
    model = GPT(SMALL_CONFIG)
    model.eval()
    return model


@pytest.fixture
def start_token():
    """<|start|> token ID = 6000."""
    return torch.tensor([[6000]], dtype=torch.long)


class TestGenerateBasic:
    """Basic generation: output extension, max tokens, stop token."""

    def test_generate_extends_input(self, small_model, start_token):
        """Output has more tokens than input."""
        output = generate(small_model, start_token, max_new_tokens=5)
        assert output.shape[1] > start_token.shape[1]

    def test_generate_respects_max_tokens(self, small_model, start_token):
        """With max_new_tokens=10, output has at most input_len + 10 tokens."""
        output = generate(small_model, start_token, max_new_tokens=10)
        assert output.shape[1] <= start_token.shape[1] + 10

    def test_generate_stops_at_end_token(self, small_model):
        """Generation stops when end_token_id (6001) is produced.

        Use a model that always predicts token 6001 by biasing logits.
        """
        # Create input
        idx = torch.tensor([[6000]], dtype=torch.long)

        # Monkey-patch the model forward to always produce high logit for token 6001
        original_forward = small_model.forward

        def biased_forward(x, targets=None):
            logits, loss = original_forward(x, targets)
            # Set token 6001 logit very high
            logits[:, -1, :] = -1e9
            logits[:, -1, 6001] = 100.0
            return logits, loss

        small_model.forward = biased_forward
        output = generate(
            small_model, idx, max_new_tokens=100, end_token_id=6001, temperature=1.0
        )
        small_model.forward = original_forward

        # Should stop after 1 new token (the end token)
        assert output.shape[1] == 2  # input (1) + end token (1)
        assert output[0, -1].item() == 6001


class TestGenerateSampling:
    """Temperature and top-k sampling behavior."""

    def test_generate_top_k_1_deterministic(self, small_model, start_token):
        """With top_k=1, output is deterministic (always picks highest logit)."""
        torch.manual_seed(42)
        out1 = generate(
            small_model, start_token.clone(), max_new_tokens=10,
            temperature=1.0, top_k=1,
        )
        torch.manual_seed(123)
        out2 = generate(
            small_model, start_token.clone(), max_new_tokens=10,
            temperature=1.0, top_k=1,
        )
        assert torch.equal(out1, out2)

    def test_generate_temperature_affects_output(self, small_model, start_token):
        """Low temperature produces less diverse outputs than high temperature.

        Run multiple samples at low temp vs high temp and compare unique token sets.
        """
        low_temp_tokens = set()
        high_temp_tokens = set()

        for seed in range(20):
            torch.manual_seed(seed)
            out_low = generate(
                small_model, start_token.clone(), max_new_tokens=10,
                temperature=0.001, top_k=None,
            )
            low_temp_tokens.update(out_low[0, 1:].tolist())

            torch.manual_seed(seed)
            out_high = generate(
                small_model, start_token.clone(), max_new_tokens=10,
                temperature=2.0, top_k=None,
            )
            high_temp_tokens.update(out_high[0, 1:].tolist())

        # High temperature should produce more unique tokens than near-zero
        assert len(high_temp_tokens) >= len(low_temp_tokens)


class TestGenerateContext:
    """Context cropping for inputs longer than block_size."""

    def test_generate_crops_context(self, small_model):
        """Input longer than block_size is handled without error."""
        # block_size=32 for small config, give 50 tokens
        long_input = torch.randint(0, 6050, (1, 50))
        output = generate(small_model, long_input, max_new_tokens=5)
        assert output.shape[1] == 55  # 50 + 5


class TestDecodeOutput:
    """Integration test: generated tokens decode to text via tokenizer."""

    @pytest.mark.integration
    def test_decode_output(self, small_model, start_token):
        """Generate tokens and decode with the Phase 1 tokenizer."""
        from src.data.tokenizer import load_tokenizer

        tokenizer = load_tokenizer("data/processed/tokenizer.json")
        output = generate(small_model, start_token, max_new_tokens=20)
        token_ids = output[0].tolist()
        text = tokenizer.decode(token_ids)
        assert isinstance(text, str)
        assert len(text) > 0
