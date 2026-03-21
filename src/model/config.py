"""GPT model configuration.

Defines the GPTConfig dataclass with project defaults derived from
data/processed/stats.json and decisions D-02 through D-04.
"""

from dataclasses import dataclass


@dataclass
class GPTConfig:
    """Configuration for the GPT model.

    Defaults match the AgenticGE target: 8 layers, 512 embedding dim,
    8 attention heads, 256 context length, 6050 vocab (from Phase 1
    tokenizer). Yields ~28.4M parameters with weight tying.
    """

    block_size: int = 256       # D-03: context length
    vocab_size: int = 6050      # from stats.json
    n_layer: int = 8            # D-02
    n_embd: int = 512           # D-02
    n_head: int = 8             # D-02
    dropout: float = 0.2        # D-04
    bias: bool = True
