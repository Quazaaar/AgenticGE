# Pitfalls Research

**Domain:** Small transformer LLM trained from scratch on Discord chat data, deployed as a Discord bot
**Researched:** 2026-03-21
**Confidence:** HIGH (multiple practitioner accounts of this exact project type, published post-mortems, well-documented failure modes)

## Critical Pitfalls

### Pitfall 1: Chat Data Noise Dominates the Signal

**What goes wrong:**
Raw Discord exports contain system messages (user joined, pinned a message, server boost), bot commands and bot responses, URLs, `@mention` tokens, custom emoji IDs (`<:emoji:123456>`), image-only messages with empty text, attachment placeholders, and Discord-specific markdown. Training on raw exports means the model learns to generate join notifications, broken URLs, and `<@123456789>` ping patterns instead of actual speech. Multiple practitioners report models faithfully producing "User pinned a message" or `https://cdn.discord.com/attachments/...` because that is what the training data contained.

**Why it happens:**
The export looks like text, so developers treat it as training-ready. Discord exports are structured for archival, not ML. The noise-to-signal ratio in raw chat logs is higher than people expect -- in a typical friend group server, 20-40% of "messages" are non-linguistic content (bot interactions, reactions, system events, link-only posts).

**How to avoid:**
Build a preprocessing pipeline with explicit stages:
1. Strip system messages (joins, leaves, pins, boosts, role changes)
2. Remove bot messages and command invocations (messages starting with `!`, `/`, or from bot accounts)
3. Strip URLs entirely -- the model will generate plausible-looking but fake URLs otherwise
4. Remove `@mention` tokens -- the model will generate random pings
5. Handle emoji: keep commonly-used text emoji as tokens, strip custom emoji IDs (`<:name:id>` format)
6. Remove or replace unicode artifacts and Discord-specific formatting (`||spoiler||`, `~~strikethrough~~`)
7. Collapse consecutive messages from the same user (sent within seconds) into one turn
8. Filter messages below a minimum length threshold (e.g., <3 words after cleaning)
9. Print statistics after each stage: message count, average length, top tokens, sample outputs
10. Write tests for the preprocessor: known input produces expected output

**Warning signs:**
- Model generates text with `<@123456789>` patterns
- Output contains fragments like `http://` or `.com` with garbage after them
- Model produces "Welcome to the server!" or "pinned a message" type outputs
- Generated text contains Discord markdown syntax or custom emoji IDs

**Phase to address:**
Data preprocessing. This is the first thing to build. Budget significant time here -- it is the highest-ROI work in the entire project.

---

### Pitfall 2: Vocabulary Size Mismatch Destroys Model Capacity

**What goes wrong:**
Using a standard BPE vocabulary (50k+ tokens, as in GPT-2) on a 100k-message corpus means the embedding layer alone consumes the majority of model parameters. Example: 50k vocab x 512 embedding dim = 25.6M parameters in the embedding table alone, leaving almost nothing for transformer layers in a 10-50M param budget. Additionally, most vocabulary entries appear rarely in the corpus, so the model cannot learn useful embeddings for them.

**Why it happens:**
Developers copy GPT-2's tokenizer config (50,257 vocab) because nanoGPT defaults assume it. GPT-2 was trained on billions of tokens -- a 50k vocabulary makes sense there. For 100k messages (~5-10M tokens), most of those 50k entries will appear fewer than 5 times.

**How to avoid:**
Train a custom BPE tokenizer on the actual corpus. Target 4,000-8,000 vocabulary size. This ensures:
- Every token appears frequently enough to learn a useful embedding
- The embedding layer consumes <30% of total model parameters
- The remaining parameter budget goes to transformer layers where it produces actual language modeling capability
- Validation: check that every token in the vocabulary appears at least 5 times in the training corpus

Formula check: `embedding_params = vocab_size * n_embd * 2` (input embeddings + output projection, if not weight-tied). Compare against total model params.

**Warning signs:**
- Embedding layer accounts for >50% of total parameters
- Many tokens in vocabulary appear <5 times in training data
- Model outputs nonsensical token combinations or subword fragments
- Large swaths of the embedding matrix are near-random (never updated meaningfully)

**Phase to address:**
Data preprocessing. The tokenizer must be built before any training begins. Changing it later invalidates all prior training runs.

---

### Pitfall 3: Overfitting Masquerades as Success

**What goes wrong:**
The model memorizes training data verbatim instead of learning patterns. Training loss drops beautifully, generated text looks great -- because it IS the training data, copied directly. Practitioners have documented training loss reaching 0.36 while validation loss diverges to 10+. The model has zero ability to generalize or recombine patterns into novel utterances.

**Why it happens:**
100k messages is a small dataset for training from scratch. A 10-50M parameter model has enough capacity to memorize a significant fraction of it. Without a proper validation split and monitoring, the decreasing training loss looks like progress. This is the single most common failure mode in small-model-from-scratch projects.

**How to avoid:**
1. Hold out 10-15% of data as a validation set. Split by time (last N% of messages), not randomly, to avoid data leakage from conversation threads
2. Monitor validation loss every N training steps. Training loss going down while validation loss goes up = overfitting. Stop.
3. Use early stopping with patience of 2-3 evaluation cycles
4. Apply regularization: dropout (0.1-0.3 in attention and feed-forward layers), weight decay (0.01-0.1)
5. Start with the smallest viable model (10-15M params). Scale up only if the model underfits (both train and val loss plateau high)
6. Generate samples at regular intervals during training. Human inspection catches memorization faster than loss curves
7. Spot-check: generate text and search for it in the training data. Exact matches longer than ~10 tokens = memorizing

**Warning signs:**
- Training loss keeps dropping but validation loss plateaus or rises
- Generated text contains verbatim multi-sentence quotes from training data
- Model outputs specific real usernames, dates, or one-time events from the data
- Perplexity is suspiciously low on training set (model "knows" the answers because it memorized them)

**Phase to address:**
Training. Must have validation infrastructure from the first training run, not bolted on retroactively.

---

### Pitfall 4: No Conversation Structure in Training Format

**What goes wrong:**
Training on a flat wall of text with no turn boundaries. The model cannot learn when a message starts, ends, or who is speaking. At inference time, it generates an endless stream with no natural stopping point, or generates text that mixes multiple speakers incoherently. NanoChatGPT developers documented the model producing "blank gaps for messages" and failing to end generations naturally.

**Why it happens:**
nanoGPT-style training treats input as a single text stream. Chat data is fundamentally turn-based and multi-speaker. Without explicit structural tokens, the model has no signal for turn boundaries. Developers concatenate messages and assume the model will "figure out" the structure.

**How to avoid:**
Design special tokens that encode conversation structure:
- `<|start|>` / `<|end|>` for conversation or generation boundaries
- `<|turn|>` or newline for speaker transitions
- Consider `<|user:N|>` tokens for distinct anonymized speaker identities (enables per-user generation later)
- At inference, generate until `<|end|>` or `<|turn|>` token, then stop

These special tokens must be added to the tokenizer explicitly (not discovered via BPE). The model's embedding layer must be sized to include them. Decide on format before building the tokenizer -- retrofitting requires full retrain.

**Warning signs:**
- Model generates text that never stops (no learned stop condition)
- Output blends multiple speakers' styles in a single "message"
- Model cannot produce discrete message-length outputs
- No way to control generation length except hard token cutoff

**Phase to address:**
Data preprocessing. The format design must happen before tokenizer training and directly shapes how inference works.

---

### Pitfall 5: PII Leakage Through the Model

**What goes wrong:**
The model memorizes and regurgitates real names, phone numbers, addresses, email addresses, and other personally identifiable information from chat logs. A small model trained from scratch is especially prone to memorization (Pitfall 3), making PII extraction through prompting trivially easy. The model might output "hey [real name] your number is [real number]" in a public Discord channel.

**Why it happens:**
Chat logs between friends contain casual sharing of personal information: full names, locations, plans, phone numbers, addresses, workplace details. The model memorizes high-salience information (names appear frequently, are contextually important) preferentially.

**How to avoid:**
1. Scan the dataset for PII using regex patterns (phone numbers, emails, addresses, SSNs) and replace with placeholders
2. Replace real first/last names with consistent pseudonyms or anonymized speaker tokens (`<user_1>`, `<user_2>`)
3. Remove messages containing sensitive information (financial details, medical information, passwords shared in chat)
4. After training, test by prompting the model with known names and checking if it reveals associated information
5. Keep training data outside the git repo. Add data directories to `.gitignore`

**Warning signs:**
- Model outputs real phone numbers, email addresses, or physical addresses
- Model associates real names with real personal details
- Model reproduces private conversations about sensitive topics verbatim

**Phase to address:**
Data preprocessing. PII scrubbing must happen before any training. This is a hard requirement regardless of whether the friend group "doesn't mind" -- the bot is accessible to anyone invited to the server.

---

### Pitfall 6: Blocking the Discord Event Loop During Inference

**What goes wrong:**
PyTorch model inference is a synchronous, CPU/GPU-bound operation. discord.py runs on an asyncio event loop. Running inference directly in a message handler blocks the entire bot -- it stops responding to heartbeats, misses messages, and eventually gets disconnected by Discord for failing to acknowledge heartbeats within the timeout window (default 180s, but smaller models can still cause issues with heartbeat blocking warnings).

**Why it happens:**
The naive implementation is `response = model.generate(input_tokens)` directly in the `on_message` handler. This works in testing with one user but fails under any concurrent use. PyTorch has no native async inference API.

**How to avoid:**
Run inference in a thread pool executor:
```python
import asyncio

async def generate_response(input_tokens):
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, model.generate, input_tokens)
```
Show a typing indicator while generating:
```python
async with message.channel.typing():
    response = await generate_response(input_tokens)
```

**Warning signs:**
- Bot becomes unresponsive during generation
- Discord shows bot as offline intermittently
- "Heartbeat blocked for more than X seconds" warnings in logs
- Users report the bot "ignoring" messages sent while it is generating

**Phase to address:**
Bot integration. Must be architecturally correct from the start.

---

### Pitfall 7: Degenerate and Repetitive Output

**What goes wrong:**
The model generates repetitive loops ("lol lol lol lol lol"), devolves into a single repeated phrase, or produces bland/generic text that does not reflect the friend group's voice. This is the most visible output quality failure and the one that makes the bot feel broken. Holtzman et al. (2019) documented this as "neural text degeneration" -- a fundamental property of how language models assign probability.

**Why it happens:**
Greedy or beam search decoding maximizes probability, which for small models converges on high-frequency tokens or phrases. The model finds a local probability maximum and gets stuck. Small models are more susceptible because their probability distributions are less well-calibrated than large models.

**How to avoid:**
Use sampling-based decoding at inference time:
- Temperature: 0.7-1.0 (too low = repetition, too high = incoherence)
- Min-p: 0.05-0.1 (preferred over top-p; produces more coherent output at equivalent diversity levels)
- Repetition penalty: 1.2-1.5 (penalizes already-generated tokens)
- Max output length cap: 50-150 tokens (chat messages are short)
- Do NOT use greedy decoding or beam search for chat generation

Make these parameters configurable (not hardcoded) so they can be tuned without code changes.

**Warning signs:**
- Output contains the same phrase repeated 3+ times
- All outputs look similar regardless of input
- Temperature 1.0 produces gibberish while 0.5 produces loops (model quality is too low)
- Outputs are always very short single-word responses (model learned the most frequent pattern)

**Phase to address:**
Training (quality evaluation) and bot integration (sampling parameter tuning). Parameters are tuned at inference time but need training-phase evaluation infrastructure to test systematically.

---

## Technical Debt Patterns

| Shortcut | Immediate Benefit | Long-term Cost | When Acceptable |
|----------|-------------------|----------------|-----------------|
| Skip validation split, train on 100% of data | Lower loss numbers, "more data" | No way to detect overfitting; cannot evaluate model quality | Never |
| Use pre-built GPT-2 tokenizer | Skip tokenizer training step | Wasted parameters on unused vocab, poor tokenization of slang/emoji | Never for from-scratch training on small corpus |
| Hardcode sampling parameters | Faster initial bot deployment | Cannot tune output quality without code changes and redeployment | MVP only; expose as config within first iteration |
| Skip PII scrubbing | Faster preprocessing | Model leaks personal information to anyone who uses the bot | Never |
| Single-file training script with no config | Quick to write, easy to understand | Cannot experiment with hyperparameters, no reproducibility | Early prototyping only; refactor before serious training runs |
| No model checkpointing | Saves disk space, simpler code | Lose all progress on crash or disconnect; cannot compare quality across training steps; cannot roll back | Never |
| Skip format/structure tokens | Simpler preprocessing | Model cannot learn turn boundaries; output never stops naturally; retrofitting requires full retrain | Never |

## Integration Gotchas

| Integration | Common Mistake | Correct Approach |
|-------------|----------------|------------------|
| Discord API (discord.py) | Hardcoding bot token in source code | Use `.env` file + python-dotenv; add `.env` to `.gitignore` before first commit |
| Discord API (discord.py) | Not handling Discord's rate limits | Use discord.py's built-in rate limit handling; add `@commands.cooldown` to bot commands |
| Discord API (message content) | Assuming bot can read message content by default | Enable "Message Content Intent" in Discord Developer Portal AND in bot code; this is a privileged intent since 2022 |
| PyTorch model loading | Loading model on GPU when deploying to CPU-only infra | Explicitly map model to available device: `torch.load(path, map_location=device)` |
| PyTorch + asyncio | Running `model.generate()` in the async event loop | Wrap in `loop.run_in_executor()` to avoid blocking (see Pitfall 6) |
| Cloud deployment | Paying for GPU hosting for a 10-20M param model | A 10-20M param model runs fine on CPU with <1s latency; GPU hosting is unnecessary at this scale |
| Context length | Hardcoding `block_size` separately in training and inference code | Store `block_size` in model config alongside checkpoint; load from checkpoint at inference time |

## Performance Traps

| Trap | Symptoms | Prevention | When It Breaks |
|------|----------|------------|----------------|
| Loading model on every request | Multi-second response time, high memory churn | Load model once at bot startup, keep in memory | Immediately -- even first request is slow |
| No generation length cap | Bot sends Discord's 2000-char max, generation takes 10+ seconds | Cap generation at 50-150 tokens; chat messages are short | Any usage; unlucky generation can run indefinitely |
| Tokenizer reloaded per request | Tokenizer re-reads merges file each call, adds latency | Load tokenizer once at startup alongside model | Noticeable at >10 requests/minute |
| FP32 inference on GPU when FP16 works | 2x memory usage, slower inference | Use `model.half()` for FP16 on GPU; FP32 is fine on CPU at this model size | When memory-constrained on deployment target |
| Not calling `model.eval()` and `torch.no_grad()` | Dropout active during inference (inconsistent output), gradient tracking wastes memory | Always set both before any generation | Immediately -- every inference call is affected |

## Security Mistakes

| Mistake | Risk | Prevention |
|---------|------|------------|
| Bot token in source code or git history | Anyone with repo access can hijack the bot, send spam, abuse the server | `.env` file + `.gitignore` from first commit; if leaked: regenerate in Discord Developer Portal immediately |
| Training data committed to repo | Private conversations of real people exposed publicly | Keep data outside repo; add data directory to `.gitignore`; document the data path in README without including the data |
| No output filtering on bot responses | Model generates offensive/toxic content from training data in public channel | Add basic output filtering with a blocklist for worst-case content the friend group may have said |
| Model weights hosted publicly | Model weights encode memorized training data, enabling PII extraction via targeted prompting | Keep model files private; do not upload to public model hubs (HuggingFace, etc.) |
| No rate limiting on bot commands | Users can spam the bot, causing resource exhaustion and Discord rate limit violations | Per-user cooldowns via `@commands.cooldown` decorator |

## UX Pitfalls

| Pitfall | User Impact | Better Approach |
|---------|-------------|-----------------|
| Bot responds to every message in channel | Spammy, annoying, dominates conversation | Only respond when explicitly @mentioned or via slash command |
| Response takes >3 seconds with no feedback | Users think bot is broken, send duplicate requests | Show typing indicator (`async with channel.typing():`) during generation; target <2s response time |
| Bot generates multi-paragraph essays | Unnatural for chat context; nobody reads it; breaks immersion | Cap output to 1-3 short messages; real chat messages are short |
| Bot responds with empty or whitespace-only text | Confusing, looks broken | Validate output before sending; retry generation or send humorous fallback if empty |
| Short-message bias from training data | Bot only ever says "lol" or "yeah" | Balance short-message filtering in preprocessing; set minimum generation length at inference |

## "Looks Done But Isn't" Checklist

- [ ] **Tokenizer:** Custom-trained on the actual corpus (not GPT-2's tokenizer) -- verify vocab size is 4k-8k and every token appears 5+ times
- [ ] **Validation split:** Exists and is used during training -- verify validation loss is logged and does not diverge from training loss
- [ ] **Special tokens:** `<|start|>`, `<|end|>`, `<|turn|>` are in the tokenizer AND the embedding layer -- verify model can generate and stop at these tokens
- [ ] **PII scrubbing:** Applied to training data -- verify by grepping processed data for known real names/phone numbers/emails
- [ ] **Inference decoding:** Uses sampling (not greedy) with tuned temperature/top-p/repetition penalty -- verify by generating 20+ samples and checking for diversity AND coherence
- [ ] **Async inference:** Model inference runs in executor, not blocking event loop -- verify by sending 3 rapid messages and confirming bot stays responsive to all
- [ ] **Error handling:** Bot gracefully handles generation failures -- verify with edge cases (empty input, very long input, special characters, rapid repeated invocations)
- [ ] **Model loading:** Model and tokenizer load once at startup, not per-request -- verify with startup logging
- [ ] **Token security:** Bot token in `.env`, `.env` in `.gitignore`, no tokens in git history -- verify with `git log --all -p | grep "DISCORD"` returns nothing
- [ ] **Output validation:** Bot checks generated text is non-empty and within Discord's 2000-char limit before sending

## Recovery Strategies

| Pitfall | Recovery Cost | Recovery Steps |
|---------|---------------|----------------|
| Wrong vocabulary size (Pitfall 2) | HIGH | Must retrain tokenizer and model from scratch. No shortcut. |
| Bad data preprocessing (Pitfall 1) | HIGH | Must reprocess data, retrain tokenizer, retrain model. Every downstream artifact is invalid. |
| No conversation structure (Pitfall 4) | HIGH | Must redesign format, rebuild tokenizer with new special tokens, retrain from scratch. |
| PII in training data discovered post-deploy (Pitfall 5) | HIGH | Take bot offline immediately. Scrub data. Retrain model. Audit bot's message history for leaked PII. |
| Overfitting discovered late (Pitfall 3) | MEDIUM | Roll back to earlier checkpoint (if checkpoints exist). Reduce model size or increase regularization. Retrain. |
| Degenerate output (Pitfall 7) | LOW | Tune sampling parameters (temperature, min-p, repetition penalty) at inference time. No retraining needed. |
| Blocking event loop (Pitfall 6) | LOW | Wrap inference in `run_in_executor()`. Deploy fix without retraining. |
| Bot token leaked | LOW | Regenerate token in Discord Developer Portal. Update `.env`. Audit for unauthorized bot activity. Takes 5 minutes. |

## Pitfall-to-Phase Mapping

| Pitfall | Prevention Phase | Verification |
|---------|------------------|--------------|
| Chat data noise (1) | Data preprocessing | Manual inspection of 100 random processed samples shows no system messages, URLs, mention tokens, or custom emoji IDs |
| Vocabulary size mismatch (2) | Data preprocessing | Embedding params < 30% of total model params; all vocab tokens appear 5+ times in corpus |
| Overfitting / memorization (3) | Training | Validation loss tracked and does not diverge; generated samples do not appear verbatim in training data |
| No conversation structure (4) | Data preprocessing | Processed data contains special tokens; model generates discrete messages and stops at turn boundaries |
| PII leakage (5) | Data preprocessing | Grep for known names/numbers/emails in processed data returns zero matches |
| Blocking event loop (6) | Bot integration | Bot responds to 3 concurrent messages without heartbeat warnings or dropped messages |
| Degenerate output (7) | Training + Bot integration | 20 generated samples show diversity; no repetition loops; output reflects training data style |
| Bot token leak | Bot integration (setup) | `.env` in `.gitignore`; `git log --all -p` contains no tokens |
| Toxic/offensive output | Data preprocessing + Bot integration | Content blocklist catches known-bad patterns; output spot-check passes |

## Sources

- [nanoGPT (Karpathy)](https://github.com/karpathy/nanoGPT) -- reference implementation for from-scratch training, common issues in README and issues
- [NanoChatGPT conversational adaptation](https://vatsadev.github.io/articles/nanochatgpt.html) -- lessons on turn structure, learning rate adjustment (2e-5 for small data), output quirks including blank message generation
- [lad-gpt: WhatsApp group chat model](https://github.com/bernhard-pfann/lad-gpt) -- analogous project training on chat group data from scratch
- [clean-discord: Discord data cleaning for NLP](https://github.com/JEF1056/clean-discord) -- Discord-specific preprocessing patterns and noise categories
- [Cloning Discord friends with LLMs](https://substack.com/home/post/p-140882623) -- practical account of Discord persona training, URL and mention pitfalls
- [The Curious Case of Neural Text Degeneration (Holtzman et al. 2019)](https://arxiv.org/pdf/1904.09751) -- foundational work on repetition and degeneration in text sampling
- [discord.py: Keeping Tokens Safe](https://www.pythondiscord.com/pages/guides/python-guides/keeping-tokens-safe/) -- bot token security best practices
- [Vocabulary size selection tradeoffs](https://apxml.com/courses/how-to-build-a-large-language-model/chapter-5-tokenization-large-vocabularies/vocabulary-size-selection-tradeoffs) -- vocabulary sizing considerations for different corpus scales
- [Reducing Toxicity in Language Models (Lil'Log)](https://lilianweng.github.io/posts/2021-03-21-lm-toxicity/) -- survey of toxicity mitigation strategies
- [Training a 10M parameter model for under $10](https://medium.com/@mohitdulani/i-trained-a-10m-parameter-model-for-under-10-heres-the-exact-blueprint-af3414744829) -- practical small model training account
- [Building a NanoGPT-Style LM from Scratch: Lessons Learned](https://medium.com/@codingguy/title-building-a-nanogpt-style-language-model-from-scratch-what-i-learned-shipping-a-tiny-6140bd3df7f3) -- overfitting dynamics in small models, validation divergence

---
*Pitfalls research for: Small transformer LLM trained from scratch on Discord chat data + Discord bot*
*Researched: 2026-03-21*
