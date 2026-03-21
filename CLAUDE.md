<!-- GSD:project-start source:PROJECT.md -->
## Project

**AgenticGE**

A small transformer LLM (~10-50M parameters) trained from scratch on ~100k Discord chat messages from a friend group, connected to a Discord bot. The bot responds when mentioned or via command, generating messages that reflect the group's speech patterns, phrases, and vocabulary.

**Core Value:** The model's output must show recognizable traces of the friend group's language — their words, phrases, and patterns — not gibberish.

### Constraints

- **Budget**: Hosting must be low monthly cost (cheap cloud VM or serverless GPU endpoint)
- **Model size**: Small enough to run on budget infrastructure (~10-50M parameters)
- **Data**: Training data is fixed at ~100k plain-text Discord messages
- **Platform**: Discord bot integration required
<!-- GSD:project-end -->

<!-- GSD:stack-start source:research/STACK.md -->
## Technology Stack

## Recommended Stack
### Core Technologies
| Technology | Version | Purpose | Why Recommended |
|------------|---------|---------|-----------------|
| Python | 3.12 | Runtime | Best compatibility across PyTorch, discord.py, and tokenizers. 3.13 works but 3.12 is the safer choice with broader library testing. |
| PyTorch | 2.10.x | Model definition, training, inference | The standard for from-scratch transformer work. `torch.compile()` gives 30-2x speedups. nanoGPT, nanochat, and every serious training tutorial uses it. No reason to consider alternatives at this scale. |
| discord.py | 2.7.x | Discord bot framework | De facto Python Discord library. Actively maintained, async-native, mature slash command support. No credible alternative in Python. |
| HuggingFace tokenizers | 0.22.x | BPE tokenizer training | Rust-backed, fast training and inference. Train a custom BPE vocabulary on your chat corpus. Standalone library -- does NOT require the full `transformers` package. |
### Supporting Libraries
| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| numpy | 1.x / 2.x | Tensor manipulation, data prep | Data preprocessing pipeline. PyTorch depends on it anyway. |
| datasets (HuggingFace) | latest | Data loading and processing | Optional convenience for train/val splitting and streaming. Can skip if you write your own `prepare.py` a la nanoGPT. |
| wandb | latest | Experiment tracking | Log loss curves, hyperparameter sweeps. Free tier covers this project. Use only during training phase. |
| tiktoken | latest | Alternative tokenizer | Only if you want GPT-2/GPT-4 compatible BPE instead of custom-trained. Fastest tokenizer (4x HuggingFace), but can't train custom vocab. |
| onnxruntime | latest | Optimized CPU inference | Export trained model to ONNX for 2-3x faster CPU inference at serving time. Worth the extra step for cheaper hosting. |
| python-dotenv | latest | Environment config | Discord bot token, model paths. Standard practice. |
### Development Tools
| Tool | Purpose | Notes |
|------|---------|-------|
| uv | Package management | Replaces pip+venv. Fast, deterministic. Use `uv init` and `uv add`. |
| Make | Task runner | `make train`, `make serve`, `make prepare-data`. Keeps commands discoverable. |
| ruff | Linting + formatting | Single tool replaces flake8, black, isort. Fast (Rust-based). |
| pytest | Testing | Data pipeline tests, tokenizer sanity checks, bot command tests. |
## Architecture Reference: nanoGPT
# ~10M params (good starting point)
# ~25M params (sweet spot for 100k messages)
# ~50M params (upper bound, needs more data)
## Tokenization Strategy
| Approach | Verdict | Rationale |
|----------|---------|-----------|
| Custom BPE (recommended) | USE | Learns the group's slang, emoji patterns, common phrases as tokens. Vocab size 4000-8000 is appropriate for 100k messages. |
| Character-level | AVOID | Sequences become 4-5x longer, wasting the model's context window. Attention is O(n^2) -- longer sequences = quadratically more compute for worse results. |
| GPT-2 tokenizer (tiktoken) | AVOID | Trained on web text, not Discord chat. Will fragment slang and group-specific words into awkward subwords. Defeats the purpose. |
| SentencePiece | ACCEPTABLE | Works but slower (3x) than HuggingFace tokenizers for both training and inference. No advantage for English chat data. |
## Deployment Strategy
| Option | Monthly Cost | Pros | Cons | Verdict |
|--------|-------------|------|------|---------|
| Cheap VPS (Hetzner, DigitalOcean) | $5-15/mo | Always-on, simple, full control | Must manage server | **RECOMMENDED** |
| Modal (serverless) | $0-5/mo | Free tier ($30 credit), no server management | 2-4s cold starts on first message | Good alternative |
| Home server / Raspberry Pi | $0 | Free, educational | Uptime depends on your internet | Fine for friends-only |
| RunPod / GPU serverless | $10+/mo | Fast inference | GPU is overkill for 50M params | AVOID |
## Training Infrastructure
| Option | Cost | Time Estimate | Notes |
|--------|------|---------------|-------|
| Google Colab (free T4) | $0 | 10-30 min | Good enough. Free tier works. |
| Modal (A10G) | ~$0.50 | 5-15 min | Use free credits. |
| Local GPU (if available) | $0 | 5-30 min | Any modern NVIDIA GPU works. |
| RunPod (A4000) | ~$0.50 | 5-15 min | Pay by the minute. |
| CPU only | $0 | 1-4 hours | Workable if no GPU access at all. |
## Installation
# Initialize project
# Core training
# Discord bot
# Experiment tracking (optional, training only)
# Inference optimization (optional, deployment)
# Environment management
# Dev tools
## Alternatives Considered
| Recommended | Alternative | When to Use Alternative |
|-------------|-------------|-------------------------|
| PyTorch | JAX/Flax | Never for this project. JAX's functional paradigm adds complexity with no benefit at this scale. |
| PyTorch | TensorFlow/Keras | Never. TF is in maintenance mode for new training work. Community has consolidated on PyTorch. |
| Custom model code | HuggingFace `transformers` | Only if you want to fine-tune an existing model instead of training from scratch. Not this project. |
| HuggingFace tokenizers | SentencePiece | If you need multilingual support or byte-fallback. Not needed for English Discord chat. |
| discord.py | Nextcord / Pycord | If discord.py goes unmaintained again (it didn't -- it's active). Otherwise no reason. |
| wandb | TensorBoard | If you want zero external dependencies. TensorBoard works but wandb's free tier is better UX. |
| wandb | MLflow | If you need self-hosted tracking. Overkill for a hobby project. |
| uv | pip + venv | If uv causes issues. But uv is strictly better in 2026. |
| VPS (Hetzner) | AWS/GCP | If you need multi-region or SLA. You don't. |
## What NOT to Use
| Avoid | Why | Use Instead |
|-------|-----|-------------|
| HuggingFace `transformers` (for model) | Hides architecture behind abstractions. You need to understand and tune layer count, head count, embedding dim, context length. Auto-classes are for using pretrained models, not training from scratch. | Write your own GPT model following nanoGPT's `model.py`. ~300 lines of PyTorch. |
| LangChain | For building LLM application pipelines with API-based models. Not for training or serving a custom model. | Direct PyTorch inference. |
| vLLM / TGI | Inference servers for large models (7B+). Absurd overhead for a 50M param model. | Direct PyTorch or ONNX Runtime inference in-process. |
| llama.cpp / GGUF | Designed for quantized inference of large models. Your model is already tiny. The GGUF format adds complexity with no benefit. | PyTorch `model.load_state_dict()` or ONNX. |
| Docker (for dev) | Adds a layer between you and your GPU/training loop. Use for deployment if you want, but don't develop inside containers. | Native Python environment via uv. |
| Jupyter notebooks (for training code) | Hard to version control, hard to reproduce, encourages spaghetti. | Python scripts. Use notebooks only for exploration/visualization. |
| Fine-tuning frameworks (LoRA, PEFT, Axolotl) | Designed for adapting large pretrained models. You're training from scratch -- there's no base model to adapt. | Vanilla PyTorch training loop. |
## Stack Patterns by Variant
- Use the 10M param config (6 layers, 384 embed)
- Use mixed precision (bfloat16 if Ampere+, float16 otherwise)
- Reduce batch size, increase gradient accumulation
- Train on Google Colab (free T4 GPU)
- Or accept 1-4 hour CPU training time with the 10M param config
- Still viable -- 100k messages is small data
- Increase dropout (0.2 -> 0.3)
- Reduce model size (you may be overfitting)
- Add more diverse training data preprocessing (message shuffling, varied context windows)
- Train longer (more epochs)
- Increase model size
- Reduce learning rate
- Check tokenizer vocab -- too large a vocab fragments tokens, too small loses meaning
## Version Compatibility
| Package | Compatible With | Notes |
|---------|-----------------|-------|
| PyTorch 2.10.x | Python 3.12, 3.13 | CUDA 11.8 or 12.x. Use 3.12 for widest compatibility. |
| discord.py 2.7.x | Python 3.8+ | No conflicts with PyTorch. |
| tokenizers 0.22.x | Python 3.9+ | Rust-backed, no CUDA dependency. |
| onnxruntime 1.x | Python 3.8+ | CPU version has no CUDA dependency. Use `onnxruntime` not `onnxruntime-gpu` for deployment. |
| wandb | Python 3.7+ | No version conflicts expected. |
| numpy 2.x | PyTorch 2.10+ | PyTorch 2.10 supports numpy 2.x. If issues, pin numpy<2. |
## Sources
- [PyTorch 2.9 Release Blog](https://pytorch.org/blog/pytorch-2-9/) -- confirmed 2.10.0 is latest stable (Jan 2026)
- [PyTorch Releases on GitHub](https://github.com/pytorch/pytorch/releases) -- version history
- [discord.py on PyPI](https://pypi.org/project/discord.py/) -- confirmed 2.7.1 (Mar 2026)
- [HuggingFace tokenizers on PyPI](https://pypi.org/project/tokenizers/) -- confirmed 0.22.2 (Jan 2026)
- [nanoGPT Repository](https://github.com/karpathy/nanoGPT) -- architecture reference, small model configs
- [nanochat Repository](https://github.com/karpathy/nanochat) -- evaluated and rejected (overkill)
- [Modal Documentation](https://modal.com/docs/guide) -- serverless deployment option, pricing
- [RunPod Serverless GPU Comparison](https://www.runpod.io/articles/guides/top-serverless-gpu-clouds) -- deployment pricing
- [HuggingFace Tokenizer Quicktour](https://huggingface.co/docs/tokenizers/en/quicktour) -- BPE training API
- [PyTorch ONNX Export Tutorial](https://docs.pytorch.org/tutorials/beginner/onnx/export_simple_model_to_onnx_tutorial.html) -- ONNX export workflow
- [Python 3.13 PyTorch Compatibility Issue](https://github.com/pytorch/pytorch/issues/130249) -- Python version support
<!-- GSD:stack-end -->

<!-- GSD:conventions-start source:CONVENTIONS.md -->
## Conventions

Conventions not yet established. Will populate as patterns emerge during development.
<!-- GSD:conventions-end -->

<!-- GSD:architecture-start source:ARCHITECTURE.md -->
## Architecture

Architecture not yet mapped. Follow existing patterns found in the codebase.
<!-- GSD:architecture-end -->

<!-- GSD:workflow-start source:GSD defaults -->
## GSD Workflow Enforcement

Before using Edit, Write, or other file-changing tools, start work through a GSD command so planning artifacts and execution context stay in sync.

Use these entry points:
- `/gsd:quick` for small fixes, doc updates, and ad-hoc tasks
- `/gsd:debug` for investigation and bug fixing
- `/gsd:execute-phase` for planned phase work

Do not make direct repo edits outside a GSD workflow unless the user explicitly asks to bypass it.
<!-- GSD:workflow-end -->



<!-- GSD:profile-start -->
## Developer Profile

> Profile not yet configured. Run `/gsd:profile-user` to generate your developer profile.
> This section is managed by `generate-claude-profile` -- do not edit manually.
<!-- GSD:profile-end -->
