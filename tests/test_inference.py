"""Tests for ModelServer inference layer (BOT-06, BOT-07).

Tests use mocked checkpoint/tokenizer loading to avoid depending
on real model files. Validates init caching, sync/async generation,
output filtering, retry logic, and error fallback.
"""

import asyncio
from functools import partial
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import torch

from src.model.config import GPTConfig
from src.model.gpt import GPT


# Small config for fast tests (matches test_generate.py pattern)
SMALL_CONFIG = GPTConfig(
    n_layer=2, n_embd=64, n_head=2, block_size=32, vocab_size=6050
)


def _make_small_model():
    """Create a small GPT model for testing."""
    model = GPT(SMALL_CONFIG)
    model.eval()
    return model


def _make_mock_tokenizer():
    """Create a mock tokenizer with required methods."""
    tok = MagicMock()
    tok.token_to_id.side_effect = lambda name: {
        "<|start|>": 6000,
        "<|end|>": 6001,
    }.get(name)

    # encode returns an object with .ids attribute
    encode_result = MagicMock()
    encode_result.ids = [10, 20, 30]
    tok.encode.return_value = encode_result

    # decode returns a string
    tok.decode.return_value = "hello world"

    return tok


@pytest.fixture
def mock_model():
    return _make_small_model()


@pytest.fixture
def mock_tokenizer():
    return _make_mock_tokenizer()


@pytest.fixture
def model_server(mock_model, mock_tokenizer):
    """Create a ModelServer with mocked loading."""
    with patch("src.bot.inference.load_checkpoint") as mock_load_ckpt, \
         patch("src.bot.inference.load_tokenizer") as mock_load_tok:
        mock_load_ckpt.return_value = (mock_model, {})
        mock_load_tok.return_value = mock_tokenizer

        from src.bot.inference import ModelServer
        server = ModelServer(
            checkpoint_path="fake/checkpoint.pt",
            tokenizer_path="fake/tokenizer.json",
            device="cpu",
        )
    return server


class TestModelServerInit:
    """ModelServer.__init__ loads model/tokenizer and caches IDs."""

    def test_model_set_to_eval(self, model_server):
        assert not model_server.model.training

    def test_start_id_cached(self, model_server):
        assert model_server.start_id == 6000

    def test_end_id_cached(self, model_server):
        assert model_server.end_id == 6001

    def test_device_stored(self, model_server):
        assert model_server.device == "cpu"


class TestGenerateSync:
    """ModelServer._generate_sync builds seed and returns string."""

    def test_empty_prompt_uses_start_token(self, model_server):
        result = model_server._generate_sync("")
        assert isinstance(result, str)

    def test_text_prompt_extends_seed(self, model_server):
        result = model_server._generate_sync("hello")
        assert isinstance(result, str)
        # Verify tokenizer.encode was called with the prompt
        model_server.tokenizer.encode.assert_called_with("hello")

    def test_returns_decoded_string(self, model_server):
        result = model_server._generate_sync("")
        assert isinstance(result, str)


class TestGenerateAsync:
    """ModelServer.generate() is async and returns same type."""

    @pytest.mark.asyncio
    async def test_generate_returns_string(self, model_server):
        result = await model_server.generate("")
        assert isinstance(result, str)

    @pytest.mark.asyncio
    async def test_generate_with_prompt(self, model_server):
        result = await model_server.generate("test prompt")
        assert isinstance(result, str)


class TestGenerateResponse:
    """ModelServer.generate_response applies filtering and handles errors."""

    @pytest.mark.asyncio
    async def test_applies_filter_and_clamp(self, model_server):
        # Mock _generate_sync to return text with special tokens
        model_server._generate_sync = MagicMock(
            return_value="<|start|>hey @everyone<|end|>"
        )
        result = await model_server.generate_response("")
        assert result == "hey everyone"

    @pytest.mark.asyncio
    async def test_retry_on_empty_output(self, model_server):
        # First call returns only tokens (empty after filter), second returns text
        model_server._generate_sync = MagicMock(
            side_effect=["<|start|><|end|>", "actual text"]
        )
        result = await model_server.generate_response("")
        assert result == "actual text"
        assert model_server._generate_sync.call_count == 2

    @pytest.mark.asyncio
    async def test_fallback_dots_on_double_empty(self, model_server):
        # Both calls return empty after filtering
        model_server._generate_sync = MagicMock(
            return_value="<|start|><|end|>"
        )
        result = await model_server.generate_response("")
        assert result == "..."

    @pytest.mark.asyncio
    async def test_fallback_bruh_on_exception(self, model_server):
        # Generation raises an exception
        model_server._generate_sync = MagicMock(
            side_effect=RuntimeError("GPU exploded")
        )
        result = await model_server.generate_response("")
        assert result == "bruh"

    @pytest.mark.asyncio
    async def test_no_exception_raised(self, model_server):
        """generate_response never raises, always returns a string."""
        model_server._generate_sync = MagicMock(
            side_effect=Exception("anything")
        )
        # Should not raise
        result = await model_server.generate_response("")
        assert isinstance(result, str)

    @pytest.mark.asyncio
    async def test_normal_text_passes_through(self, model_server):
        model_server._generate_sync = MagicMock(
            return_value="just a normal message"
        )
        result = await model_server.generate_response("")
        assert result == "just a normal message"
