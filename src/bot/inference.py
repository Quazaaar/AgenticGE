"""Model inference server for Discord bot.

Provides ModelServer -- a singleton-style wrapper around the trained GPT
model that handles checkpoint loading, tokenizer setup, sync/async
generation, output filtering, retry logic, and error fallback.

No discord.py dependency. Pure Python + PyTorch + asyncio.
"""

import asyncio
from functools import partial

import torch

from src.bot.filters import clamp_length, filter_output
from src.data.tokenizer import load_tokenizer
from src.model.checkpoint import load_checkpoint
from src.model.generate import generate as gpt_generate


class ModelServer:
    """Wraps a trained GPT model for inference with async support.

    Loads the model and tokenizer once at init. Provides sync and async
    generation methods, plus a high-level generate_response that applies
    output filtering, retry on empty, and error fallback.

    Args:
        checkpoint_path: Path to the trained model checkpoint (.pt file).
        tokenizer_path: Path to the tokenizer JSON file.
        device: Target device ('cpu' or 'cuda'). Default 'cpu'.
    """

    def __init__(
        self,
        checkpoint_path: str,
        tokenizer_path: str,
        device: str = "cpu",
    ):
        self.device = device

        # Load model from checkpoint
        self.model, self._checkpoint = load_checkpoint(checkpoint_path, device)
        self.model.eval()

        # Load tokenizer
        self.tokenizer = load_tokenizer(tokenizer_path)

        # Cache special token IDs
        self.start_id = self.tokenizer.token_to_id("<|start|>")
        self.end_id = self.tokenizer.token_to_id("<|end|>")

    def _generate_sync(
        self,
        prompt: str = "",
        max_new_tokens: int = 256,
        temperature: float = 0.8,
        top_k: int = 40,
    ) -> str:
        """Generate text synchronously from an optional prompt.

        Builds a seed sequence starting with <|start|>, optionally
        followed by encoded prompt tokens. Calls the generate function
        and decodes the result, stripping the end token if present.

        Args:
            prompt: Optional text prompt to condition generation.
            max_new_tokens: Maximum new tokens to generate.
            temperature: Sampling temperature.
            top_k: Top-k filtering parameter.

        Returns:
            Decoded string from generated token IDs.
        """
        # Build seed sequence
        seed_ids = [self.start_id]
        if prompt.strip():
            seed_ids.extend(self.tokenizer.encode(prompt).ids)

        # Create input tensor
        idx = torch.tensor([seed_ids], dtype=torch.long, device=self.device)

        # Generate
        output = gpt_generate(
            self.model,
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            end_token_id=self.end_id,
        )

        # Extract generated token IDs (skip seed tokens)
        generated_ids = output[0, len(seed_ids):].tolist()

        # Strip end token if present
        if self.end_id in generated_ids:
            generated_ids = generated_ids[:generated_ids.index(self.end_id)]

        return self.tokenizer.decode(generated_ids)

    async def generate(self, prompt: str = "", **kwargs) -> str:
        """Generate text asynchronously.

        Runs _generate_sync in a thread pool executor to avoid blocking
        the asyncio event loop (D-21).

        Args:
            prompt: Optional text prompt to condition generation.
            **kwargs: Passed through to _generate_sync.

        Returns:
            Decoded string from generated token IDs.
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, partial(self._generate_sync, prompt, **kwargs)
        )

    async def generate_response(self, prompt: str = "") -> str:
        """Generate a filtered, clamped response for Discord delivery.

        Applies the full output pipeline: generate -> filter -> clamp.
        Retries once on empty output, falls back to "..." if still empty,
        falls back to "bruh" on any exception (D-12, D-15, BOT-06).

        Args:
            prompt: Optional text prompt to condition generation.

        Returns:
            A non-empty string safe for Discord delivery.
        """
        try:
            text = await self.generate(prompt)
            text = filter_output(text)
            text = clamp_length(text, max_chars=500)

            if not text.strip():
                # Retry once
                text = await self.generate(prompt)
                text = filter_output(text)
                text = clamp_length(text, max_chars=500)

            if not text.strip():
                return "..."

            return text
        except Exception:
            return "bruh"
