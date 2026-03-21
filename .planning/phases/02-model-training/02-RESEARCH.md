# Phase 2: Model Training - Research

**Researched:** 2026-03-21
**Domain:** PyTorch transformer training from scratch (nanoGPT pattern)
**Confidence:** HIGH

## Summary

Phase 2 implements a ~28M parameter GPT model following the nanoGPT architecture, trains it on 970k tokens of preprocessed Discord chat data, and validates the output quality. The problem is well-defined: nanoGPT's `model.py` (~300 LOC) and `train.py` patterns are the established reference for this exact use case. The dataset is tiny by LLM standards (1.8MB), so training is fast (minutes on GPU, 1-4 hours on CPU) and memory requirements are trivial (<2GB).

The key technical risk is not whether the model trains (it will), but whether generated output is diverse enough to not just regurgitate memorized training sequences. With 28.4M parameters and only 970k training tokens, the model is ~30x overparameterized. Overfitting is guaranteed and intentional (we want the model to learn speech patterns), but the diversity check in success criterion 3 requires careful temperature/top-k tuning at generation time.

**Primary recommendation:** Port nanoGPT's `model.py` and `train.py` nearly verbatim, adapting only the config values (vocab size, context length, layer/head counts) and adding the overfitting monitoring logic from D-16. The generation script should include temperature and top-k controls to manage the memorization-diversity tradeoff.

<user_constraints>
## User Constraints (from CONTEXT.md)

### Locked Decisions
- **D-01:** Follow nanoGPT's `model.py` pattern -- ~300 lines of PyTorch, no HuggingFace transformers library. Custom GPT class with configurable layers, heads, embedding dim, and context length.
- **D-02:** Target ~25M parameters. Config: 8 layers, 512 embedding dim, 8 attention heads, 256 context length. This yields ~25M params with the 6,050 vocab.
- **D-03:** Context length of 256 tokens.
- **D-04:** Dropout rate 0.2 (baseline). Increase to 0.3 if overfitting detected.
- **D-05:** AdamW optimizer with learning rate 6e-4, weight decay 0.1, betas (0.9, 0.95).
- **D-06:** Learning rate schedule: linear warmup for first 100 steps, then cosine decay to 6e-5 (10% of peak).
- **D-07:** Batch size 64 sequences (context_length=256 tokens each). Use gradient accumulation if GPU memory is insufficient.
- **D-08:** Mixed precision training: bfloat16 on Ampere+ GPUs, float16 otherwise. Falls back to float32 on CPU.
- **D-09:** Train for 5,000 iterations minimum (~85 epochs).
- **D-10:** Use `torch.compile()` for training speedup when available (PyTorch 2.10+).
- **D-11:** Load train.bin and val.bin as memory-mapped numpy arrays. Random sampling of context-length windows each step.
- **D-12:** No data augmentation or shuffling beyond random window sampling.
- **D-13:** Evaluate validation loss every 250 steps.
- **D-14:** Save checkpoint every 1,000 steps and at best validation loss. Keep last 2 checkpoints plus best.
- **D-15:** wandb integration optional (gated behind `--wandb` flag).
- **D-16:** Overfitting detection: warn if val loss increases 3 consecutive evals while train loss decreases. Stop only if val loss exceeds 2x its minimum.
- **D-17:** Temperature sampling with configurable temp (default 0.8) and top-k (default 40).
- **D-18:** Generation stops at `<|end|>` token or max 512 tokens.
- **D-19:** A `generate.py` script that loads a checkpoint, generates N samples, and prints them.
- **D-20:** Seed generation with `<|start|>` token (or `<|start|><|user:username|>` for user-specific prompting).

### Claude's Discretion
- Exact model parameter counts (will depend on final config)
- Weight initialization scheme
- Gradient clipping value
- Exact number of training iterations (will tune based on loss curves)
- ONNX export details (optional optimization for Phase 4)
- Specific generate.py CLI interface

### Deferred Ideas (OUT OF SCOPE)
- Per-user voice generation (conditioning on specific users) -- v2 feature (PUSR-01/02)
- Temperature/top-k as user-adjustable parameters -- v2 feature (GENR-01/02), but generation script defaults are set here
- ONNX export for faster CPU inference -- Phase 4 deployment optimization
- Hyperparameter sweeps with wandb -- not needed for v1, manual tuning sufficient
- Model hot-reload without bot restart -- v2 feature (ADVN-01)
</user_constraints>

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|------------------|
| MODL-01 | Small transformer model (10-50M params) defined following nanoGPT architecture | nanoGPT model.py port with GPTConfig(n_layer=8, n_embd=512, n_head=8, block_size=256, vocab_size=6050) yields 28.4M params. Weight tying, GELU activation, pre-norm architecture. |
| MODL-02 | Model trained from scratch on preprocessed chat data | nanoGPT train.py pattern: memmap data loading, AdamW with cosine LR schedule, gradient clipping at 1.0, mixed precision via autocast. 5,000 iterations = ~85 epochs over 970k tokens. |
| MODL-03 | Training monitored with validation loss to detect overfitting | Eval every 250 steps per D-13. Overfitting detection per D-16 (3 consecutive val increases = warn, 2x min = stop). Checkpoint best model by val loss. |
| MODL-04 | Trained model generates text recognizably reflecting friend group language patterns | generate.py with temperature=0.8, top-k=40, stop at `<|end|>` token. Seed with `<|start|>` for unconditioned generation. Manual quality evaluation of sample outputs. |
</phase_requirements>

## Standard Stack

### Core
| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| PyTorch | 2.10.x | Model definition, training, inference | Already in CLAUDE.md stack. nanoGPT is pure PyTorch. `torch.compile()` available for speedup. |
| numpy | 2.x | Memory-mapped data loading | Already a dependency. Required for memmap pattern from nanoGPT's `get_batch()`. |

### Supporting
| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| wandb | latest | Experiment tracking | Only when `--wandb` flag is passed (D-15). Not a required dependency. |

### Alternatives Considered
| Instead of | Could Use | Tradeoff |
|------------|-----------|----------|
| Custom LR schedule function | `torch.optim.lr_scheduler` | nanoGPT implements LR schedule as a plain function (`get_lr(it)`) rather than using PyTorch schedulers. This is simpler, more readable, and standard for this codebase. Use the function approach. |
| Manual training loop | PyTorch Lightning | Lightning adds abstraction overhead. The training loop is ~100 lines. Not worth it. |

**Installation:**
```bash
uv add torch --extra-index-url https://download.pytorch.org/whl/cu121
# Or for CPU-only:
uv add torch --extra-index-url https://download.pytorch.org/whl/cpu
# Optional:
uv add wandb
```

**Version note:** PyTorch installation depends on CUDA availability. The model is small enough for CPU training (1-4 hours). GPU is faster but not required.

**Windows torch.compile limitation:** `torch.compile()` on Windows does NOT support CUDA/GPU as of PyTorch 2.10. It works on CPU only (requires MSVC compiler). The training code must gracefully disable `torch.compile()` on Windows with CUDA. This is a real constraint since the dev environment is Windows 11.

## Architecture Patterns

### Recommended Project Structure
```
src/
  model/
    __init__.py
    config.py         # GPTConfig dataclass
    gpt.py            # CausalSelfAttention, MLP, Block, GPT classes
    generate.py       # Generation/sampling logic (used by generate.py script)
  data/               # (existing from Phase 1)
    prepare.py
    tokenizer.py
    ...
scripts/
  train.py            # Training loop entry point
  generate.py         # CLI script for generating samples
checkpoints/          # .gitignored, training outputs
  best.pt
  ckpt_XXXX.pt
```

### Pattern 1: nanoGPT Model Architecture
**What:** Pre-norm transformer decoder with weight-tied embeddings
**When to use:** Always -- this is the locked decision (D-01)

Key architectural details from nanoGPT `model.py`:
- **Pre-LayerNorm:** LayerNorm applied before attention and MLP, not after (more stable training)
- **Weight tying:** `self.transformer.wte.weight = self.lm_head.weight` -- token embeddings shared with output projection
- **GELU activation:** Used in MLP, standard for GPT-2 family
- **Causal mask:** Flash Attention when available (PyTorch 2.0+ scaled_dot_product_attention), otherwise manual causal mask
- **No bias in LayerNorm:** nanoGPT default is `bias=True`, but GPT-2 compatible. Either works at this scale.

```python
@dataclass
class GPTConfig:
    block_size: int = 256       # context length (D-03)
    vocab_size: int = 6050      # from tokenizer (stats.json)
    n_layer: int = 8            # (D-02)
    n_embd: int = 512           # (D-02)
    n_head: int = 8             # (D-02)
    dropout: float = 0.2        # (D-04)
    bias: bool = True
```

**Actual parameter count:** 28,448,768 (28.4M) -- within the 10-50M range specified by MODL-01. The CONTEXT.md says "~25M" but also puts exact counts at Claude's discretion. 28.4M is the correct count for n_layer=8, n_embd=512, n_head=8, block_size=256, vocab_size=6050 with bias=True and weight tying. Breakdown:
- Token embedding (wte): 3,097,600 (10.9%)
- Position embedding (wpe): 131,072
- 8 transformer blocks: 25,219,072
- Final LayerNorm: 1,024

### Pattern 2: nanoGPT Data Loading (memmap)
**What:** Memory-mapped numpy arrays with random window sampling
**When to use:** Always for training data loading (D-11)

```python
def get_batch(split, data_dir, block_size, batch_size, device):
    data = np.memmap(
        os.path.join(data_dir, f'{split}.bin'),
        dtype=np.uint16, mode='r'
    )
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([
        torch.from_numpy(data[i:i+block_size].astype(np.int64))
        for i in ix
    ])
    y = torch.stack([
        torch.from_numpy(data[i+1:i+1+block_size].astype(np.int64))
        for i in ix
    ])
    x, y = x.to(device), y.to(device)
    return x, y
```

**Critical detail:** nanoGPT re-creates the memmap on every `get_batch()` call to avoid a memory leak. With our 1.8MB data files, this overhead is negligible.

### Pattern 3: Cosine LR with Linear Warmup
**What:** Custom LR function (not PyTorch scheduler)
**When to use:** Always (D-05, D-06)

```python
import math

def get_lr(it, warmup_iters=100, lr_decay_iters=5000,
           learning_rate=6e-4, min_lr=6e-5):
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)
```

### Pattern 4: Weight Initialization
**What:** Normal(0, 0.02) for linear/embedding, with residual scaling
**When to use:** Always -- standard GPT-2 initialization

```python
def _init_weights(self, module):
    if isinstance(module, nn.Linear):
        torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            torch.nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
```

Residual projections (c_proj in attention and MLP) get scaled by `1/sqrt(2*n_layer)`:
```python
# Applied after standard init
for pn, p in self.named_parameters():
    if pn.endswith('c_proj.weight'):
        torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))
```

### Pattern 5: Checkpoint Format
**What:** Save model state, optimizer state, config, and training metadata
**When to use:** Every 1,000 steps + best val loss (D-14)

```python
checkpoint = {
    'model': model.state_dict(),
    'optimizer': optimizer.state_dict(),
    'model_args': dataclasses.asdict(config),
    'iter_num': iter_num,
    'best_val_loss': best_val_loss,
    'config': config,
}
torch.save(checkpoint, path)
```

### Pattern 6: Generation with Stop Token
**What:** Autoregressive sampling that respects `<|end|>` boundary
**When to use:** generate.py script (D-17, D-18, D-19, D-20)

```python
@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=0.8,
             top_k=40, end_token_id=None):
    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('Inf')
        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, idx_next), dim=1)
        if end_token_id is not None and idx_next.item() == end_token_id:
            break
    return idx
```

### Anti-Patterns to Avoid
- **Using HuggingFace `transformers` for the model:** Hides architecture. Write the GPT class directly. (CLAUDE.md "What NOT to Use")
- **PyTorch LR schedulers for this LR curve:** nanoGPT's `get_lr()` function is simpler and more explicit. Don't fight with `SequentialLR` or `LambdaLR` to replicate the same thing.
- **Saving only model weights without config:** The checkpoint must include `model_args` so the model can be reconstructed at inference time without hardcoding dimensions.
- **Using DataLoader:** The dataset is 1.8MB. `get_batch()` with memmap is simpler and faster than building a PyTorch Dataset/DataLoader.
- **Gradient accumulation when not needed:** With 28.4M params and batch_size=64, total GPU memory needed is <2GB. Gradient accumulation is only needed on extremely limited hardware.

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| Attention mechanism | Custom attention kernel | `F.scaled_dot_product_attention` (PyTorch 2.0+) | Automatically uses Flash Attention when available. Handles causal mask, scaling, dropout. |
| Mixed precision | Manual dtype casting | `torch.amp.autocast` + `torch.amp.GradScaler` | Handles the fp16/bf16 forward pass with fp32 master weights. Edge cases are subtle. |
| Gradient clipping | Manual norm computation | `torch.nn.utils.clip_grad_norm_` | Standard utility, handles distributed training correctly. |
| BPE tokenization | Custom tokenizer | HuggingFace `tokenizers` library | Already done in Phase 1. Load via `load_tokenizer()`. |

**Key insight:** The model and training loop ARE hand-rolled (by design -- D-01). But the primitives they're built from (attention, autocast, gradient clipping) should use PyTorch builtins.

## Common Pitfalls

### Pitfall 1: torch.compile Fails on Windows CUDA
**What goes wrong:** `torch.compile()` raises an error when using CUDA on Windows because Triton (the backend) does not support Windows CUDA.
**Why it happens:** Triton dependency has no Windows CUDA build. Only CPU compilation works on Windows (requires MSVC).
**How to avoid:** Wrap `torch.compile()` in a try/except or platform check. Default to uncompiled on Windows. Log a message explaining why.
**Warning signs:** `RuntimeError` or `ModuleNotFoundError` mentioning Triton on Windows.

```python
compile_model = True  # user config
if compile_model:
    try:
        model = torch.compile(model)
        print("Model compiled successfully")
    except Exception as e:
        print(f"torch.compile() not available: {e}")
        print("Continuing without compilation")
```

### Pitfall 2: Random Window Sampling Across Special Token Boundaries
**What goes wrong:** Random window sampling from `train.bin` can start mid-conversation, producing training sequences that begin with content tokens (no `<|start|>`) or end mid-sentence (no `<|end|>`).
**Why it happens:** nanoGPT's `get_batch()` samples uniformly random windows. This is by design -- the model learns to handle any starting position. The language modeling loss is on next-token prediction regardless of position.
**How to avoid:** This is NOT a problem to fix. The model learns the statistical structure of special tokens from their frequency and positional distribution. Trying to align windows with conversation boundaries would be an unnecessary complication that reduces training efficiency.
**Warning signs:** N/A -- this is expected behavior.

### Pitfall 3: Forgetting to Cast uint16 to int64 in get_batch
**What goes wrong:** PyTorch embedding layers require `LongTensor` (int64). The binary data files are uint16.
**Why it happens:** numpy memmap returns uint16 as-is.
**How to avoid:** Always `.astype(np.int64)` before converting to tensor, as shown in the get_batch pattern.
**Warning signs:** `RuntimeError: Expected tensor for argument #1 'indices' to have scalar type Long`.

### Pitfall 4: Overparameterized Model Memorizes Training Data Verbatim
**What goes wrong:** With 28.4M params and 970k tokens (~30x overparameterized), the model can achieve near-zero training loss by memorizing exact sequences. Generated output is copy-pasted training data.
**Why it happens:** The model has enough capacity to memorize every training sequence.
**How to avoid:** Temperature (0.8) and top-k (40) at generation time introduce diversity. Dropout (0.2) during training adds regularization. The D-16 overfitting monitoring provides early warning. Test generation during training (not just at the end) to catch this early.
**Warning signs:** Train loss near 0, val loss much higher; generated text is exact copies of training messages.

### Pitfall 5: Mixed Precision on CPU
**What goes wrong:** `torch.amp.autocast('cuda')` fails on CPU. bfloat16 is not available on all CPUs.
**Why it happens:** autocast device type must match actual device.
**How to avoid:** Device-dependent context manager:
```python
device_type = 'cuda' if torch.cuda.is_available() else 'cpu'
ctx = torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16) \
    if device_type == 'cuda' else nullcontext()
```
For CPU training, use float32 (no autocast). Mixed precision saves negligible time on CPU.

### Pitfall 6: GradScaler Not Needed for bfloat16
**What goes wrong:** Using `GradScaler` with bfloat16 is unnecessary and can cause issues.
**Why it happens:** bfloat16 has the same exponent range as float32, so it doesn't need loss scaling.
**How to avoid:** Only use `GradScaler` with float16. With bfloat16 (Ampere+ GPUs), skip the scaler entirely.

### Pitfall 7: Not Loading Tokenizer for Decoding Generated Output
**What goes wrong:** Generated token IDs can't be converted back to readable text.
**Why it happens:** generate.py needs the tokenizer for decoding, but the tokenizer isn't part of the model checkpoint.
**How to avoid:** generate.py should load the tokenizer from `data/processed/tokenizer.json` using `load_tokenizer()` from `src.data.tokenizer`. The tokenizer path should be a CLI argument or config value.

## Code Examples

### Model Config Initialization from stats.json
```python
import json
from src.model.config import GPTConfig

with open('data/processed/stats.json') as f:
    stats = json.load(f)

config = GPTConfig(
    block_size=256,
    vocab_size=stats['vocab_size'],  # 6050
    n_layer=8,
    n_embd=512,
    n_head=8,
    dropout=0.2,
    bias=True,
)
```

### configure_optimizers (from nanoGPT)
```python
def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
    # Separate params into decay (2D weights) and no-decay (biases, LayerNorm)
    decay = set()
    no_decay = set()
    for mn, m in self.named_modules():
        for pn, p in m.named_parameters():
            fpn = f'{mn}.{pn}' if mn else pn
            if pn.endswith('bias'):
                no_decay.add(fpn)
            elif pn.endswith('weight') and isinstance(m, (nn.Linear,)):
                decay.add(fpn)
            elif pn.endswith('weight') and isinstance(m, (nn.LayerNorm, nn.Embedding)):
                no_decay.add(fpn)

    param_dict = {pn: p for pn, p in self.named_parameters()}
    optim_groups = [
        {"params": [param_dict[pn] for pn in sorted(decay)], "weight_decay": weight_decay},
        {"params": [param_dict[pn] for pn in sorted(no_decay)], "weight_decay": 0.0},
    ]
    use_fused = device_type == 'cuda' and 'fused' in torch.optim.AdamW.__init__.__code__.co_varnames
    optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, fused=use_fused)
    return optimizer
```

### Training Loop Skeleton
```python
# Source: nanoGPT train.py, adapted for this project
model = GPT(config)
optimizer = model.configure_optimizers(
    weight_decay=0.1, learning_rate=6e-4,
    betas=(0.9, 0.95), device_type=device_type
)
scaler = torch.amp.GradScaler(enabled=(dtype == torch.float16))

for iter_num in range(max_iters):
    # Set learning rate
    lr = get_lr(iter_num)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    # Evaluate periodically
    if iter_num % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # Forward + backward
    X, Y = get_batch('train')
    with ctx:
        logits, loss = model(X, Y)
    scaler.scale(loss).backward()

    # Gradient clipping
    if grad_clip != 0.0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
```

### Overfitting Detection Logic (D-16)
```python
class OverfitMonitor:
    def __init__(self, patience=3, max_ratio=2.0):
        self.patience = patience
        self.max_ratio = max_ratio
        self.best_val_loss = float('inf')
        self.consecutive_increases = 0
        self.prev_val_loss = float('inf')
        self.prev_train_loss = float('inf')

    def check(self, train_loss, val_loss):
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.consecutive_increases = 0
        elif val_loss > self.prev_val_loss and train_loss < self.prev_train_loss:
            self.consecutive_increases += 1
            if self.consecutive_increases >= self.patience:
                print(f"WARNING: val loss increased {self.consecutive_increases} "
                      f"consecutive evals while train loss decreased")
        else:
            self.consecutive_increases = 0

        self.prev_val_loss = val_loss
        self.prev_train_loss = train_loss

        if val_loss > self.max_ratio * self.best_val_loss:
            print(f"STOPPING: val loss {val_loss:.4f} > {self.max_ratio}x "
                  f"best {self.best_val_loss:.4f}")
            return True  # should stop
        return False  # continue
```

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|--------------|------------------|--------------|--------|
| Manual causal mask construction | `F.scaled_dot_product_attention` with `is_causal=True` | PyTorch 2.0 (2023) | Automatic Flash Attention, no manual mask buffer |
| `torch.cuda.amp.autocast` | `torch.amp.autocast(device_type=...)` | PyTorch 2.4 (2024) | Device-agnostic autocast, old API deprecated |
| `torch.cuda.amp.GradScaler` | `torch.amp.GradScaler(device=...)` | PyTorch 2.4 (2024) | Same -- old CUDA-specific API deprecated |
| No compilation | `torch.compile()` | PyTorch 2.0 (2023) | 30-200% speedup on supported platforms. NOT available on Windows CUDA. |
| `bias_attr` everywhere | `bias=False` for modern GPTs | GPT-3+ era | Slight efficiency gain. nanoGPT defaults to `bias=True` for GPT-2 compat. Either works. |

**Deprecated/outdated:**
- `torch.cuda.amp.autocast`: Use `torch.amp.autocast` with device_type parameter instead
- `torch.cuda.amp.GradScaler`: Use `torch.amp.GradScaler` with device parameter instead
- nanoGPT itself is "deprecated" in favor of nanochat, but for our use case (training from scratch on custom data), nanoGPT's patterns are still the correct reference

## Open Questions

1. **Optimal training iterations**
   - What we know: 5,000 iterations is the minimum per D-09. Each epoch is ~59 steps, so 5,000 = ~85 epochs. Loss curves will determine if more is needed.
   - What's unclear: Where the sweet spot is between memorization and diversity for this specific dataset.
   - Recommendation: Start with 5,000 iterations, evaluate generated samples, continue training if quality is poor. The generate.py script enables mid-training quality checks.

2. **Gradient clipping value**
   - What we know: nanoGPT uses 1.0. This is standard.
   - What's unclear: Whether the small dataset/model size needs a different value.
   - Recommendation: Use 1.0 (nanoGPT default). This is at Claude's discretion per CONTEXT.md.

3. **torch.compile on the development machine**
   - What we know: Dev environment is Windows 11. torch.compile does NOT work on Windows CUDA. It works on CPU only (with MSVC).
   - What's unclear: Whether the user will train on this Windows machine or on Colab/Modal.
   - Recommendation: Implement torch.compile as opt-in with graceful fallback. If the user trains locally on Windows with CUDA, it will be silently disabled. If they train on Colab/Linux, it will work.

## Validation Architecture

### Test Framework
| Property | Value |
|----------|-------|
| Framework | pytest 9.0.2+ |
| Config file | pyproject.toml `[tool.pytest.ini_options]` |
| Quick run command | `uv run pytest tests/ -x -q` |
| Full suite command | `uv run pytest tests/ -v` |

### Phase Requirements to Test Map
| Req ID | Behavior | Test Type | Automated Command | File Exists? |
|--------|----------|-----------|-------------------|-------------|
| MODL-01 | GPT model instantiates with correct param count and config | unit | `uv run pytest tests/test_model.py -x -q` | Wave 0 |
| MODL-01 | Forward pass produces correct output shape | unit | `uv run pytest tests/test_model.py::TestGPTForward -x -q` | Wave 0 |
| MODL-02 | Training loop runs for N steps and reduces loss | integration | `uv run pytest tests/test_train.py -x -q -m integration` | Wave 0 |
| MODL-02 | Checkpoint save/load round-trips correctly | unit | `uv run pytest tests/test_train.py::TestCheckpoint -x -q` | Wave 0 |
| MODL-03 | Overfitting monitor triggers warning at threshold | unit | `uv run pytest tests/test_train.py::TestOverfitMonitor -x -q` | Wave 0 |
| MODL-03 | Validation loss is computed and logged | integration | `uv run pytest tests/test_train.py -x -q -m integration` | Wave 0 |
| MODL-04 | Generate produces tokens that end at `<|end|>` or max length | unit | `uv run pytest tests/test_generate.py -x -q` | Wave 0 |
| MODL-04 | Generated output decodes to readable text via tokenizer | unit | `uv run pytest tests/test_generate.py::TestDecode -x -q` | Wave 0 |

### Sampling Rate
- **Per task commit:** `uv run pytest tests/ -x -q`
- **Per wave merge:** `uv run pytest tests/ -v`
- **Phase gate:** Full suite green before `/gsd:verify-work`

### Wave 0 Gaps
- [ ] `tests/test_model.py` -- covers MODL-01: model instantiation, param count, forward pass shapes
- [ ] `tests/test_train.py` -- covers MODL-02, MODL-03: training loop smoke test, checkpoint round-trip, overfit monitor
- [ ] `tests/test_generate.py` -- covers MODL-04: generation with stop token, output decoding
- [ ] `src/model/__init__.py` -- package init
- [ ] PyTorch dependency: `uv add torch` -- not yet in pyproject.toml

## Training Dynamics Reference

These numbers inform the planner on iteration counts and timing:

| Metric | Value |
|--------|-------|
| Train tokens | 969,763 |
| Val tokens | 101,684 |
| Vocab size | 6,050 |
| Context length | 256 |
| Batch size | 64 |
| Tokens per step | 16,384 |
| Steps per epoch | ~59 |
| Target iterations | 5,000 |
| Epochs at target | ~85 |
| Model params | 28,448,768 (28.4M) |
| Model memory (fp32) | ~0.11 GB |
| Training memory (est.) | ~1.4 GB total |
| train.bin size | 1.8 MB |
| val.bin size | 0.2 MB |

## Sources

### Primary (HIGH confidence)
- [nanoGPT model.py](https://github.com/karpathy/nanoGPT/blob/master/model.py) -- GPTConfig, model architecture, weight init, generate, configure_optimizers
- [nanoGPT train.py](https://github.com/karpathy/nanoGPT/blob/master/train.py) -- Training loop, get_batch, get_lr, estimate_loss, checkpoint format
- [PyTorch 2.10 torch.compile docs](https://docs.pytorch.org/docs/stable/generated/torch.compile.html) -- Current compile API
- [PyTorch 2.10 Windows FAQ](https://docs.pytorch.org/docs/stable/notes/windows.html) -- Windows-specific limitations
- [PyTorch torch.compile Windows tutorial](https://docs.pytorch.org/tutorials/unstable/inductor_windows.html) -- CPU/XPU only on Windows
- [PyTorch CosineAnnealingLR docs](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html) -- Built-in scheduler reference (not used, but for comparison)
- Phase 1 source code: `src/data/prepare.py`, `src/data/tokenizer.py` -- special token semantics, data format
- Phase 1 output: `data/processed/stats.json` -- corpus metrics used to derive model config

### Secondary (MEDIUM confidence)
- [Simon Willison's nanoGPT training notes](https://til.simonwillison.net/llms/training-nanogpt-on-my-blog) -- Practical tips for training on custom small datasets
- [PyTorch 2.10 Release Blog](https://pytorch.org/blog/pytorch-2-10-release-blog/) -- torch.compile improvements, Python 3.14 support
- [Windows torch.compile CUDA issue](https://github.com/pytorch/pytorch/issues/167062) -- Confirmed: no Windows CUDA support for torch.compile

### Tertiary (LOW confidence)
- Small dataset overfitting research (multiple blog posts) -- General guidance on regularization for overparameterized models. Applied findings: dropout 0.2-0.3, temperature sampling for diversity at inference time.

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH -- nanoGPT is the explicit reference, PyTorch is locked, all decisions are well-defined
- Architecture: HIGH -- nanoGPT model.py is the canonical implementation, line-for-line reference available
- Pitfalls: HIGH -- torch.compile Windows limitation verified with official docs and GitHub issues; training dynamics computed from actual data stats
- Training dynamics: HIGH -- computed from actual Phase 1 output sizes (stats.json)

**Research date:** 2026-03-21
**Valid until:** 2026-06-21 (stable domain, nanoGPT patterns are settled)
