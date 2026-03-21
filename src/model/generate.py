"""Autoregressive text generation with temperature, top-k, and stop-token support.

Follows Pattern 6 from RESEARCH.md (D-17, D-18, D-20).
"""

import torch
from torch.nn import functional as F


@torch.no_grad()
def generate(model, idx, max_new_tokens=512, temperature=0.8,
             top_k=40, end_token_id=None):
    """Generate tokens autoregressively from a prompt.

    Args:
        model: GPT model instance (must have .config.block_size attribute).
        idx: Input token IDs, shape (batch, seq_len). Typically starts with
             <|start|> token (ID 6000).
        max_new_tokens: Maximum number of new tokens to generate.
        temperature: Sampling temperature. Lower = more deterministic,
                     higher = more diverse. Default 0.8 per D-17.
        top_k: Keep only top-k logits before sampling. None to disable.
               Default 40 per D-17.
        end_token_id: If set, stop generation when this token is sampled.
                      Use 6001 (<|end|>) per D-18.

    Returns:
        Token IDs tensor, shape (batch, seq_len + num_generated).
        Includes the original prompt tokens.
    """
    model.eval()
    block_size = model.config.block_size

    for _ in range(max_new_tokens):
        # Crop context to block_size if needed
        idx_cond = idx if idx.size(1) <= block_size else idx[:, -block_size:]

        # Forward pass to get logits for the last position
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]  # (batch, vocab_size)

        # Temperature scaling
        if temperature > 0:
            logits = logits / temperature

        # Top-k filtering
        if top_k is not None:
            k = min(top_k, logits.size(-1))
            v, _ = torch.topk(logits, k)
            logits[logits < v[:, [-1]]] = -float("Inf")

        # Sample from the distribution
        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)

        # Append sampled token
        idx = torch.cat((idx, idx_next), dim=1)

        # Stop at end token
        if end_token_id is not None and idx_next.item() == end_token_id:
            break

    return idx
