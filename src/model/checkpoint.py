"""Checkpoint loading for trained GPT models.

Extracted from scripts/train.py to provide a clean import path
for both training scripts and the inference server.
"""

import torch

from src.model.config import GPTConfig
from src.model.gpt import GPT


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
