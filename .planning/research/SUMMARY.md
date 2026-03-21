# Project Research Summary

**Project:** AgenticGE
**Domain:** Small transformer LLM training from scratch + Discord bot serving
**Researched:** 2026-03-21
**Confidence:** HIGH

## Executive Summary

AgenticGE is a from-scratch small transformer (10-50M parameters) trained on ~100k Discord chat messages, served through a Discord bot. This is a well-understood project type with clear precedent: Karpathy's nanoGPT provides the canonical architecture reference, and multiple practitioners have documented building nearly identical systems (lad-gpt for WhatsApp, yourAI for Discord, NanoChatGPT for conversational adaptation). The stack is settled -- Python 3.12, PyTorch, discord.py, and a custom BPE tokenizer trained via HuggingFace tokenizers. There are no novel technical challenges; the entire domain runs on established patterns.

The recommended approach is a strict sequential pipeline: preprocess data, train a custom tokenizer, train the model, then build and deploy the bot. The architecture has two cleanly separated halves -- an offline training pipeline and an online serving system -- connected only by a model checkpoint and tokenizer artifact. The model is small enough (~200MB in float32) to run inference on CPU with sub-second latency, making a $5/month VPS sufficient for deployment. No GPU is needed at serving time.

The dominant risks are all in data preprocessing, not in model architecture or bot integration. Four of the seven critical pitfalls identified (chat data noise, vocabulary size mismatch, missing conversation structure, PII leakage) must be addressed before training begins, and getting any of them wrong invalidates all downstream work. The recovery cost for preprocessing mistakes is HIGH -- full retrain required. By contrast, bot integration pitfalls (blocking event loop, degenerate output) are LOW recovery cost and fixable without retraining. This means the roadmap must front-load preprocessing with extensive validation before moving to training.

## Key Findings

### Recommended Stack

Python 3.12 with PyTorch 2.10.x for model definition and training, discord.py 2.7.x for the bot, and HuggingFace tokenizers 0.22.x for custom BPE vocabulary training. uv for package management, Make for task running, ruff for linting.

**Core technologies:**
- **PyTorch 2.10.x**: Model definition, training loop, inference -- the standard for from-scratch transformer work; `torch.compile()` available for speedups
- **discord.py 2.7.x**: Discord bot framework -- async-native, mature, no credible alternative in Python
- **HuggingFace tokenizers 0.22.x**: Train custom BPE vocabulary on chat corpus -- Rust-backed, fast; does NOT require full `transformers` package
- **ONNX Runtime** (optional): Export trained model for 2-3x faster CPU inference at serving time

**Critical stack decisions:**
- Write the GPT model from scratch following nanoGPT's model.py (~300 lines). Do NOT use HuggingFace `transformers` -- it hides the architecture.
- Custom BPE tokenizer with 4,000-8,000 vocab. Do NOT use GPT-2's tokenizer -- it wastes the embedding budget.
- Deploy on a $5-10/month CPU VPS. Do NOT use GPU inference hosting -- the model is too small to need it.

### Expected Features

**Must have (table stakes):**
- Mention-triggered and command-triggered responses
- Typing indicator while generating
- Sub-5-second response latency
- Output length clamping (no walls of text, no empty responses)
- Basic output filtering (strip URLs, minimal blocklist)
- Per-user cooldown / rate limiting
- Graceful error handling (no tracebacks in channel)

**Should have (differentiators):**
- Per-user voice generation (generate as a specific person, not just "the group")
- Webhook-based impersonation (send messages with target user's name/avatar)
- Generation parameter controls (temperature, top-k, top-p via command arguments)
- Markov chain fallback mode (fast, dumb, funny alternative)
- Model hot-reload (swap model without restarting bot)

**Defer (v2+):**
- Message history as prompt context (small models don't benefit much)
- Training pipeline as a Discord command (cool but unnecessary)
- Random interjection mode (annoying if not carefully tuned)
- Conversation memory / multi-turn context (the model is a voice generator, not a conversationalist)
- Multi-server support, image generation, voice chat / TTS (scope creep)

### Architecture Approach

The system splits into an offline training pipeline (preprocess -> tokenize -> train -> checkpoint) and an online serving system (Discord bot -> inference module -> generated text). They share a single `model.py` definition and are connected only by the checkpoint artifact and tokenizer files. The bot runs as a single Python process with model inference offloaded to a thread pool executor via `asyncio.run_in_executor()` to avoid blocking the Discord event loop. Data preprocessing follows a three-stage pipeline (parse -> clean -> encode) with inspectable intermediate artifacts at each stage.

**Major components:**
1. **Preprocessor** -- Parse Discord export, clean noise, scrub PII, add conversation structure tokens
2. **Tokenizer Trainer** -- Train BPE on cleaned corpus (4k-8k vocab), encode to binary train/val splits
3. **Model Definition** -- Shared `model.py` (decoder-only GPT, nanoGPT-style) used by both training and inference
4. **Training Loop** -- AdamW optimizer, cosine LR schedule, validation monitoring, checkpointing
5. **Inference Module** -- ModelServer singleton, loaded once at startup, async wrapper for discord.py
6. **Discord Bot** -- Mention/command handling, typing indicator, cooldown, error handling, output filtering

### Critical Pitfalls

1. **Chat data noise dominates signal** -- 20-40% of raw messages are non-linguistic (system messages, bot commands, URLs, custom emoji IDs). Build a multi-stage preprocessor with explicit filtering at each step. Validate by inspecting 100 random processed samples.
2. **Vocabulary size mismatch destroys model capacity** -- A 50k vocab embedding table consumes the entire parameter budget of a small model. Train custom BPE with 4k-8k vocab. Verify embedding params are <30% of total.
3. **Overfitting masquerades as success** -- Training loss drops beautifully because the model memorized the data. Hold out 10-15% validation split (by time, not random). Monitor val loss every N steps. Generate and spot-check samples against training data.
4. **No conversation structure in training format** -- Without `<|start|>`, `<|end|>`, `<|turn|>` tokens, the model cannot learn when messages begin/end. Design these tokens before building the tokenizer -- retrofitting requires full retrain.
5. **PII leakage through the model** -- Small models memorize personal information (names, numbers, addresses) preferentially. Scrub PII during preprocessing with regex patterns and pseudonymized speaker tokens. Non-negotiable.

## Implications for Roadmap

Based on research, the project has a strict sequential dependency chain. No phases can run in parallel because each depends on artifacts from the previous phase. The suggested structure follows the architecture's natural build order.

### Phase 1: Data Pipeline and Tokenizer

**Rationale:** Every other phase depends on clean, structured training data. Four of seven critical pitfalls (noise, vocab size, conversation structure, PII) are addressed here. Recovery cost for mistakes is HIGH (full retrain), so this phase needs the most validation.

**Delivers:** Cleaned corpus with conversation structure tokens, trained BPE tokenizer (4k-8k vocab), binary train/val splits (train.bin, val.bin)

**Features addressed:** Data preprocessing pipeline (P1)

**Pitfalls addressed:** Chat data noise (#1), vocabulary size mismatch (#2), no conversation structure (#4), PII leakage (#5)

**Key verification gates:**
- 100 random processed samples contain zero system messages, URLs, mention tokens, or custom emoji IDs
- Embedding params < 30% of total model params at target model size
- All vocab tokens appear 5+ times in corpus
- Processed data contains `<|start|>`, `<|end|>`, `<|turn|>` tokens
- Grep for known real names/numbers/emails in processed data returns zero

### Phase 2: Model Training

**Rationale:** Depends on Phase 1 artifacts (tokenized data + tokenizer). This is where the core value proposition -- "does it sound like us?" -- gets validated. Overfitting is the primary risk.

**Delivers:** Trained model checkpoint (model.pt) with validation metrics confirming generalization

**Features addressed:** Transformer model training (P1)

**Pitfalls addressed:** Overfitting/memorization (#3), degenerate output (#7, partially -- training-time evaluation)

**Key verification gates:**
- Validation loss tracked and does not diverge from training loss
- 20+ generated samples show diversity and recognizable group voice
- Spot-checked samples do not appear verbatim in training data
- Model generates discrete messages and stops at turn boundary tokens

### Phase 3: Discord Bot and Inference

**Rationale:** Depends on Phase 2 checkpoint. The bot is the delivery mechanism. Integration pitfalls (blocking event loop) must be architecturally correct from the start but are LOW recovery cost.

**Delivers:** Working Discord bot that responds to mentions/commands with model-generated text

**Features addressed:** Discord bot with mention/command triggers, typing indicator, output length clamping, basic output filtering, per-user cooldown, error handling (all P1)

**Pitfalls addressed:** Blocking event loop (#6), degenerate output (#7, sampling parameter tuning)

**Key verification gates:**
- Bot responds to 3 concurrent messages without heartbeat warnings
- Response latency < 5 seconds
- Output is non-empty, within Discord 2000-char limit
- Sampling parameters (temperature, min-p, repetition penalty) produce diverse, coherent output

### Phase 4: Deployment

**Rationale:** Depends on Phase 3 working bot. Simple deployment target -- single Python process on a cheap VPS.

**Delivers:** Production bot running on cloud infrastructure, accessible to the friend group

**Features addressed:** Deployable to cloud provider at low monthly cost

**Pitfalls addressed:** Overengineered deployment (anti-pattern #5 from architecture), token security

**Key verification gates:**
- Bot stays online with >99% uptime over a weekend
- Bot token is in `.env`, not in git history
- Model and data files are not publicly accessible

### Phase 5: Enhancements (v1.x)

**Rationale:** Only after core value is validated ("does it sound like us?"). These features amplify the core product.

**Delivers:** Per-user voice, webhook impersonation, generation controls, Markov fallback

**Features addressed:** Generation parameter controls (P2), Markov chain fallback (P2), per-user voice (P2), webhook impersonation (P2), model hot-reload (P2)

**Note:** Per-user voice requires per-user data splitting. If this feature is desired, the preprocessing pipeline (Phase 1) should include per-user data splitting from the start, even if the feature is deferred. Retrofitting is expensive.

### Phase Ordering Rationale

- **Strict sequential pipeline:** Each phase produces artifacts consumed by the next. No parallelization possible.
- **Front-load preprocessing:** 4 of 7 critical pitfalls live here. HIGH recovery cost for mistakes. This phase needs the most time and validation.
- **Training before bot:** Cannot build inference without a model. Training produces the first testable artifact (generated text quality).
- **Bot before deployment:** Validate locally before deploying. Deployment is the simplest phase.
- **Enhancements after validation:** Per-user voice, webhook impersonation, and parameter controls are only meaningful after the base model demonstrably produces recognizable group-voice text.

### Research Flags

Phases likely needing deeper research during planning:
- **Phase 1 (Data Pipeline):** Discord export format parsing is idiosyncratic -- needs format-specific research for the exact export tool used (DiscordChatExporter, others). PII scrubbing regex patterns need careful design.
- **Phase 5 (Enhancements):** Per-user voice conditioning (prepending user tokens vs. separate models) needs implementation research. Webhook impersonation API specifics.

Phases with standard patterns (skip deeper research):
- **Phase 2 (Model Training):** nanoGPT is the canonical reference. Training loop is ~300 lines of well-documented PyTorch.
- **Phase 3 (Discord Bot):** discord.py is mature with extensive documentation. `run_in_executor` pattern is well-documented.
- **Phase 4 (Deployment):** Single-process Python bot on a VPS. Standard systemd service.

## Confidence Assessment

| Area | Confidence | Notes |
|------|------------|-------|
| Stack | HIGH | PyTorch + discord.py + HuggingFace tokenizers is the consensus stack. Versions verified against PyPI and GitHub releases (2026-03-21). No ambiguity. |
| Features | HIGH | Multiple comparable projects analyzed (yourAI, Mimicbot, CocoBot, llmcord). Table stakes and anti-features are well-established by Discord bot conventions and practitioner accounts. |
| Architecture | HIGH | nanoGPT provides canonical reference. Architecture is a standard offline-pipeline + online-serving split. Multiple published implementations of this exact pattern. |
| Pitfalls | HIGH | Every pitfall is documented by multiple independent practitioners with recovery strategies. The pitfall-to-phase mapping is clear. |

**Overall confidence:** HIGH

All four research areas drew from multiple independent, practitioner-verified sources. The project type (small GPT from scratch on chat data) has been done enough times that failure modes are well-documented.

### Gaps to Address

- **Discord export format specifics:** Research assumes DiscordChatExporter plain text format. The exact format of the available export needs to be confirmed during Phase 1 implementation. Parse rules depend on the export tool.
- **Optimal model size for 100k messages:** Research suggests 10-50M params with the ~25M config as sweet spot. Actual optimal size depends on the corpus's vocabulary diversity and message length distribution. Start with 10M, scale up based on validation metrics.
- **Per-user data volume:** Per-user voice generation (Phase 5) requires sufficient per-user message volume. If some users have <1k messages, per-user models or conditioning may not work for them. Assess user message distribution during Phase 1 preprocessing.
- **ONNX export compatibility:** ONNX Runtime recommended for faster CPU inference, but export compatibility with custom model code needs testing during Phase 3 or 4. Fallback is native PyTorch inference, which is still fast enough.

## Sources

### Primary (HIGH confidence)
- [nanoGPT (Karpathy)](https://github.com/karpathy/nanoGPT) -- architecture reference, training patterns, model configs
- [PyTorch 2.10 releases](https://github.com/pytorch/pytorch/releases) -- version verification
- [discord.py on PyPI](https://pypi.org/project/discord.py/) -- version verification (2.7.1, Mar 2026)
- [HuggingFace tokenizers on PyPI](https://pypi.org/project/tokenizers/) -- version verification (0.22.2, Jan 2026)
- [The Curious Case of Neural Text Degeneration (Holtzman et al. 2019)](https://arxiv.org/pdf/1904.09751) -- sampling strategies for avoiding repetitive output

### Secondary (MEDIUM confidence)
- [lad-gpt](https://github.com/bernhard-pfann/lad-gpt) -- analogous chat-group-to-model project, validated architecture patterns
- [yourAI](https://github.com/M4cs/yourAI) -- GPT-2 Discord bot, feature comparison
- [NanoChatGPT](https://vatsadev.github.io/articles/nanochatgpt.html) -- conversation structure lessons, output degeneration
- [clean-discord](https://github.com/JEF1056/clean-discord) -- Discord-specific data cleaning patterns
- [Cloning Discord friends with LLMs](https://substack.com/home/post/p-140882623) -- practitioner account of URL/mention pitfalls
- [Training a 10M parameter model](https://medium.com/@mohitdulani/i-trained-a-10m-parameter-model-for-under-10-heres-the-exact-blueprint-af3414744829) -- small model training reference

### Tertiary (LOW confidence)
- [Vocabulary size selection tradeoffs](https://apxml.com/courses/how-to-build-a-large-language-model/chapter-5-tokenization-large-vocabularies/vocabulary-size-selection-tradeoffs) -- general vocab sizing guidance, not Discord-specific
- [Serverless GPU comparison (Koyeb)](https://www.koyeb.com/blog/best-serverless-gpu-platforms-for-ai-apps-and-inference-in-2026) -- deployment cost reference (GPU likely unnecessary)

---
*Research completed: 2026-03-21*
*Ready for roadmap: yes*
