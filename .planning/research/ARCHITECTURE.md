# Architecture Research

**Domain:** Small LLM training pipeline + Discord bot serving
**Researched:** 2026-03-21
**Confidence:** HIGH

## Standard Architecture

This system has two distinct halves -- an offline training pipeline and an online serving system -- connected by a shared model artifact. They share code (the model definition) but run independently.

### System Overview

```
OFFLINE (Training Pipeline)                    ONLINE (Bot Serving)
============================                   ====================

  ┌──────────────┐
  │ Raw Chat Data │  (.txt export)
  └──────┬───────┘
         │
  ┌──────▼───────┐
  │  Preprocessor │  parse, clean, format
  └──────┬───────┘
         │
  ┌──────▼───────┐
  │   Tokenizer   │  train BPE, encode corpus
  │   Training    │
  └──────┬───────┘
         │
  ┌──────▼───────┐
  │   train.bin   │  tokenized binary
  │    val.bin    │
  └──────┬───────┘
         │                                      ┌──────────────┐
  ┌──────▼───────┐                              │ Discord API  │
  │  Train Loop   │  nanoGPT-style              └──────┬───────┘
  │  (model.py +  │                                    │
  │   train.py)   │                             ┌──────▼───────┐
  └──────┬───────┘                              │  Discord Bot  │
         │                                      │  (discord.py) │
  ┌──────▼───────┐                              └──────┬───────┘
  │  Checkpoint   │ ─────── model.pt ──────────────────│
  │  + Tokenizer  │ ─────── tokenizer files ───┐      │
  └──────────────┘                              │      │
                                          ┌─────▼──────▼──┐
                                          │  Inference     │
                                          │  Module        │
                                          │  (model.py +   │
                                          │   sample logic) │
                                          └───────┬────────┘
                                                  │
                                          ┌───────▼────────┐
                                          │  Generated Text │
                                          │  → Discord Msg  │
                                          └────────────────┘
```

### Component Responsibilities

| Component | Responsibility | Typical Implementation |
|-----------|----------------|------------------------|
| Preprocessor | Parse DiscordChatExporter format, clean messages, filter noise | Python script; regex parsing, filtering rules |
| Tokenizer Trainer | Train BPE tokenizer on cleaned corpus, encode to binary | `sentencepiece` or HuggingFace `tokenizers` library |
| Model Definition | Define transformer architecture (shared between train + serve) | Single `model.py` -- GPTConfig dataclass + GPT nn.Module |
| Training Loop | Optimizer, LR schedule, gradient accumulation, checkpointing | Single `train.py` -- ~300 lines, nanoGPT-style |
| Checkpoint | Serialized model weights + tokenizer vocabulary | `model.pt` + tokenizer model file |
| Discord Bot | Listen for mentions/commands, dispatch to inference, send reply | `discord.py` async bot with command handler |
| Inference Module | Load checkpoint, run autoregressive generation, return text | Loads `model.py` + checkpoint, top-k/top-p sampling |

## Recommended Project Structure

```
agenticge/
├── data/
│   ├── raw/                    # Raw Discord export files
│   │   └── general.txt
│   ├── processed/              # Cleaned text ready for tokenization
│   │   └── corpus.txt
│   └── tokenized/              # Binary training data
│       ├── train.bin
│       └── val.bin
├── tokenizer/
│   ├── train_tokenizer.py      # Train BPE tokenizer on corpus
│   └── models/                 # Saved tokenizer model files
├── model/
│   ├── model.py                # GPT model definition (shared)
│   ├── config.py               # Model hyperparameters (GPTConfig)
│   └── checkpoints/            # Saved model weights
├── training/
│   ├── train.py                # Training loop
│   └── evaluate.py             # Validation / sample generation
├── preprocessing/
│   ├── parse_export.py         # Parse DiscordChatExporter format
│   ├── clean.py                # Text cleaning and filtering
│   └── prepare.py              # Orchestrate full preprocessing pipeline
├── bot/
│   ├── bot.py                  # Discord bot entry point
│   ├── inference.py            # Model loading + text generation
│   └── config.py               # Bot configuration (token, channel IDs)
├── scripts/
│   ├── preprocess.sh           # Run full preprocessing pipeline
│   └── train.sh                # Launch training with config
├── Makefile                    # Top-level targets for all operations
└── requirements.txt
```

### Structure Rationale

- **data/**: Three-stage data directory (raw -> processed -> tokenized) makes each preprocessing step independently rerunnable without re-downloading or re-parsing.
- **model/**: Shared between training and serving. This is the critical boundary -- `model.py` must be importable by both `training/train.py` and `bot/inference.py`.
- **tokenizer/**: Separate from model because the tokenizer is trained independently before model training begins. The tokenizer artifact is also needed at inference time.
- **bot/**: Completely independent of training code. Depends only on `model/model.py`, a checkpoint file, and the tokenizer.
- **preprocessing/**: Separate scripts for each pipeline stage rather than one monolithic script. Easier to debug and iterate on cleaning rules.

## Architectural Patterns

### Pattern 1: Shared Model Definition

**What:** A single `model.py` file defines the GPT architecture. Both the training loop and the inference module import from it. The model config (layer count, embedding dim, etc.) is stored in a dataclass alongside the checkpoint.
**When to use:** Always. This is non-negotiable for correctness -- training and inference must use identical architectures.
**Trade-offs:** Requires discipline to not let training-only code leak into the model definition.

**Example:**
```python
# model/config.py
from dataclasses import dataclass

@dataclass
class GPTConfig:
    block_size: int = 256       # context length
    vocab_size: int = 4096      # BPE vocabulary size
    n_layer: int = 8            # transformer layers
    n_head: int = 8             # attention heads
    n_embd: int = 512           # embedding dimension
    dropout: float = 0.1
    bias: bool = False

# model/model.py
class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        # ... standard decoder-only transformer
```

### Pattern 2: Executor-Based Inference in Async Bot

**What:** Discord.py runs on asyncio. PyTorch inference is blocking (CPU-bound). Run inference in a thread pool executor so the bot's event loop stays responsive.
**When to use:** Always when combining discord.py with PyTorch inference.
**Trade-offs:** Adds slight latency from thread scheduling. For a small model on CPU, inference is fast enough (~100-500ms) that this is negligible.

**Example:**
```python
# bot/inference.py
import torch
import asyncio
from functools import partial

class ModelServer:
    def __init__(self, checkpoint_path, tokenizer_path):
        self.model = load_model(checkpoint_path)
        self.tokenizer = load_tokenizer(tokenizer_path)
        self.model.eval()

    def _generate_sync(self, prompt: str, max_tokens: int = 100) -> str:
        """Blocking generation -- runs in executor."""
        with torch.no_grad():
            tokens = self.tokenizer.encode(prompt)
            # ... autoregressive sampling loop
            return self.tokenizer.decode(output_tokens)

    async def generate(self, prompt: str, max_tokens: int = 100) -> str:
        """Async wrapper for discord.py."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,  # default ThreadPoolExecutor
            partial(self._generate_sync, prompt, max_tokens)
        )
```

### Pattern 3: Three-Stage Data Pipeline

**What:** Preprocessing is split into parse -> clean -> tokenize, each producing a distinct artifact. Each stage is independently rerunnable.
**When to use:** Always for training pipelines. You will iterate on cleaning rules many times.
**Trade-offs:** Slightly more files to manage, but dramatically easier to debug data quality issues.

```
raw .txt  →  parse_export.py  →  corpus.txt  →  clean.py  →  cleaned.txt  →  tokenize  →  train.bin/val.bin
```

## Data Flow

### Training Flow (Offline, Run Once or Rarely)

```
Discord Export (.txt)
    │
    ▼ parse_export.py
    │   - Strip metadata headers
    │   - Extract [timestamp] username\nmessage pairs
    │   - Handle multi-line messages
    │   - Filter system messages (pins, joins, etc.)
    │
    ▼ clean.py
    │   - Remove URLs, image attachments, embeds
    │   - Handle @mentions (replace with <mention> token or strip)
    │   - Filter very short messages (reactions-only, "lol", etc.) -- debatable
    │   - Remove bot messages if present
    │   - Decide on username preservation (include as special tokens or strip)
    │   - Normalize unicode/emoji
    │
    ▼ train_tokenizer.py
    │   - Train BPE tokenizer on cleaned corpus
    │   - Vocab size ~4096-8192 (small for small model)
    │   - Add special tokens (<|endoftext|>, optionally <username> tokens)
    │   - Save tokenizer model
    │
    ▼ prepare.py (encode + split)
    │   - Encode full corpus with trained tokenizer
    │   - Split 90/10 train/val
    │   - Save as numpy memmap binary files (train.bin, val.bin)
    │
    ▼ train.py
    │   - Load train.bin/val.bin
    │   - Initialize GPT from config
    │   - AdamW optimizer, cosine LR schedule with warmup
    │   - Train for N iterations, periodic eval on val set
    │   - Save checkpoint (model weights + config + optimizer state)
    │
    ▼ model.pt (checkpoint artifact)
```

### Inference Flow (Online, Per-Request)

```
Discord Message (@bot or /command)
    │
    ▼ bot.py (on_message or slash command handler)
    │   - Check if bot was mentioned or command invoked
    │   - Extract any prompt context (optional)
    │   - Show typing indicator
    │
    ▼ inference.py (via run_in_executor)
    │   - Encode prompt with same BPE tokenizer
    │   - Run autoregressive generation (top-k/top-p sampling)
    │   - Decode output tokens to text
    │   - Post-process (trim, handle special tokens)
    │
    ▼ bot.py
    │   - Send generated text as Discord message
```

### Key Data Flows

1. **Model artifact is the bridge:** The training pipeline produces `model.pt` + tokenizer files. The bot consumes them. These are the only shared artifacts between the two halves.
2. **Tokenizer must be identical:** The exact same tokenizer (same vocabulary, same merges) must be used for both training data encoding and inference-time encoding/decoding. Ship the tokenizer model file alongside the checkpoint.
3. **No runtime data dependency:** The bot does not read training data at runtime. Everything it needs is baked into the checkpoint and tokenizer.

## Scaling Considerations

This project is inherently small-scale -- single Discord server, single model, low request volume. The architecture should stay simple.

| Scale | Architecture Adjustments |
|-------|--------------------------|
| 1 server, ~10 active users | Monolithic bot process with embedded inference. No separation needed. A single Python process handles Discord events and model inference. This is the target. |
| Multiple servers, ~100 users | Still monolithic. A 10-50M param model generates text in <500ms on CPU. The bot can handle concurrent requests via the executor pattern. |
| High throughput (>100 req/min) | Split inference into a separate process behind an HTTP API. Bot sends requests to inference server. Unlikely to ever be needed for this project. |

### Scaling Priorities

1. **First bottleneck:** Inference latency. If the model is too slow on CPU, either shrink the model, reduce max generation length, or move to a GPU endpoint. For 10-50M params, CPU inference should be fine.
2. **Second bottleneck:** Discord API rate limits (5 messages/second per channel). Not a real concern for a friend group bot.

## Anti-Patterns

### Anti-Pattern 1: Monolithic Preprocessing Script

**What people do:** One giant script that parses, cleans, tokenizes, and splits in a single pass.
**Why it's wrong:** Every time you change a cleaning rule, you re-run everything including parsing and tokenization. Debugging is painful because you cannot inspect intermediate outputs.
**Do this instead:** Separate scripts with intermediate files. `parse_export.py` -> `corpus.txt` -> `clean.py` -> `cleaned.txt` -> `tokenize + split`.

### Anti-Pattern 2: Loading Model on Every Request

**What people do:** Call `torch.load()` and initialize the model fresh for each Discord message.
**Why it's wrong:** Model loading takes seconds. Inference takes milliseconds. This adds enormous latency and is completely unnecessary.
**Do this instead:** Load the model once at bot startup into a `ModelServer` singleton. Keep it in memory for the bot's lifetime.

### Anti-Pattern 3: Synchronous Inference in Async Bot

**What people do:** Call `model.generate()` directly inside an `async def on_message()` handler.
**Why it's wrong:** PyTorch inference is CPU-bound and blocks the asyncio event loop. The bot becomes unresponsive to all other Discord events during generation.
**Do this instead:** Use `asyncio.run_in_executor()` to run inference in a thread pool. The event loop stays free.

### Anti-Pattern 4: Using GPT-2's Pre-trained Tokenizer

**What people do:** Use the GPT-2 BPE tokenizer (50,257 vocab) for a small custom model.
**Why it's wrong:** The embedding table for a 50k vocab model dominates the parameter budget of a 10-50M param model. GPT-2's tokenizer is trained on web text, not Discord slang -- it will poorly tokenize your group's vocabulary.
**Do this instead:** Train a BPE tokenizer from scratch on the Discord corpus with a small vocabulary (4096-8192 tokens). This produces a tokenizer tuned to the actual data and keeps the embedding table small.

### Anti-Pattern 5: Overengineering the Deployment

**What people do:** Set up Kubernetes, Docker orchestration, model serving frameworks (TorchServe, Triton) for a 50M parameter model serving 10 users.
**Why it's wrong:** A 50M param model fits in ~200MB of RAM and runs inference in milliseconds on CPU. The bot process itself is the simplest possible deployment unit.
**Do this instead:** Run the bot as a single Python process on a cheap VPS ($5-10/month). `python bot.py` with a process manager (systemd, supervisor, or even tmux).

## Integration Points

### External Services

| Service | Integration Pattern | Notes |
|---------|---------------------|-------|
| Discord API | `discord.py` library, websocket gateway connection | Requires bot token. Use `on_message` for mentions, slash commands for explicit invocation. Rate limited at 5 msg/sec/channel. |
| Cloud VPS (deployment) | SSH + systemd service | DigitalOcean, Hetzner, or similar. $5-10/month for a 2GB RAM instance is sufficient. No GPU needed for inference. |

### Internal Boundaries

| Boundary | Communication | Notes |
|----------|---------------|-------|
| Preprocessing -> Training | File system (train.bin, val.bin) | No runtime coupling. Preprocessing produces files, training consumes them. |
| Training -> Bot | File system (model.pt, tokenizer files) | The only shared artifact. Copy checkpoint to bot's deployment path. |
| Bot -> Inference | Python import (same process) | `ModelServer` class instantiated at bot startup. No IPC, no HTTP, no queues. |
| Discord.py event loop -> Inference | `asyncio.run_in_executor` | Thread boundary. Inference runs in thread pool, result returned to async handler. |

## Build Order (Dependency Chain)

Components must be built in this order due to data dependencies:

```
Phase 1: Data Pipeline
  preprocessing/parse_export.py   (needs: raw data)
  preprocessing/clean.py          (needs: parsed data)
  → Produces: cleaned corpus

Phase 2: Tokenizer + Encoding
  tokenizer/train_tokenizer.py    (needs: cleaned corpus)
  data encoding + train/val split (needs: trained tokenizer + cleaned corpus)
  → Produces: train.bin, val.bin, tokenizer model

Phase 3: Model + Training
  model/model.py + config.py      (needs: vocab_size from tokenizer)
  training/train.py               (needs: model def + train.bin/val.bin)
  → Produces: model checkpoint

Phase 4: Bot + Inference
  bot/inference.py                (needs: model.py + checkpoint + tokenizer)
  bot/bot.py                      (needs: inference module + Discord token)
  → Produces: running bot

Phase 5: Deployment
  Deploy bot to VPS               (needs: working bot + checkpoint + tokenizer)
```

Each phase depends on the artifacts of the previous phase. You cannot skip ahead -- there is no model to serve until training completes, and there is no training data until preprocessing is done.

**Key implication for roadmap:** This is a strict sequential pipeline with no parallelizable phases. The first phase that produces a testable artifact is Phase 3 (you can evaluate generated text quality). The first user-facing artifact is Phase 4 (bot responds in Discord).

## Sources

- [nanoGPT repository (Karpathy)](https://github.com/karpathy/nanoGPT) -- reference architecture for small GPT training
- [nanochat announcement](https://x.com/karpathy/status/1977755427569111362) -- successor to nanoGPT with full-stack pipeline
- [Training a 10M parameter model](https://medium.com/@mohitdulani/i-trained-a-10m-parameter-model-for-under-10-heres-the-exact-blueprint-af3414744829) -- config reference for small models
- [discord.py multithreading discussion](https://github.com/Rapptz/discord.py/discussions/9749) -- run_in_executor pattern for blocking inference
- [clean-discord (JEF1056)](https://github.com/JEF1056/clean-discord) -- Discord-specific NLP data cleaning
- [nanoGPT for Beginners](https://typevar.dev/articles/karpathy/nanoGPT) -- project structure walkthrough
- [LLMs from Scratch (Raschka)](https://github.com/rasbt/LLMs-from-scratch) -- comprehensive training pipeline reference
- [Serverless GPU comparison (Koyeb)](https://www.koyeb.com/blog/best-serverless-gpu-platforms-for-ai-apps-and-inference-in-2026) -- deployment cost reference (though GPU is likely unnecessary here)

---
*Architecture research for: Small LLM training pipeline + Discord bot serving*
*Researched: 2026-03-21*
