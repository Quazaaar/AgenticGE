# Roadmap: AgenticGE

## Overview

AgenticGE follows a strict sequential pipeline: clean and tokenize the Discord chat data, train a small transformer on it, wrap the model in a Discord bot, then deploy. Each phase produces artifacts consumed by the next. The project is complete when a Discord bot running on a cheap VPS responds to mentions with text that recognizably sounds like the friend group.

## Phases

**Phase Numbering:**
- Integer phases (1, 2, 3): Planned milestone work
- Decimal phases (2.1, 2.2): Urgent insertions (marked with INSERTED)

Decimal phases appear between their surrounding integers in numeric order.

- [ ] **Phase 1: Data Pipeline and Tokenizer** - Parse raw Discord export into clean, tokenized training data with conversation structure
- [ ] **Phase 2: Model Training** - Train a small transformer from scratch and validate it produces recognizable group-voice text
- [ ] **Phase 3: Discord Bot and Inference** - Build the bot that serves model-generated responses on mention or command
- [ ] **Phase 4: Deployment** - Deploy the bot to a cloud VPS with process management and monitoring

## Phase Details

### Phase 1: Data Pipeline and Tokenizer
**Goal**: Raw Discord chat export transformed into validated, tokenized train/val splits ready for model training
**Depends on**: Nothing (first phase)
**Requirements**: DATA-01, DATA-02, DATA-03, DATA-04, DATA-05
**Success Criteria** (what must be TRUE):
  1. Preprocessing pipeline reads raw Discord export and outputs clean text with conversation structure tokens (`<|start|>`, `<|end|>`, `<|turn|>`)
  2. Processed data contains zero system messages, bot commands, bare URLs, or custom emoji IDs (verified by spot-checking 100 random samples)
  3. Custom BPE tokenizer trained on the corpus with 4k-8k vocabulary, where embedding parameters consume less than 30% of total model parameter budget
  4. Messages are tagged by speaker, enabling per-user data analysis
  5. Data split into train/val by time (not random), producing binary `train.bin` and `val.bin` files
**Plans:** 2 plans

Plans:
- [x] 01-01-PLAN.md — Parse Discord exports, clean noise, assemble speaker-tagged corpus (DATA-01, DATA-02, DATA-04)
- [x] 01-02-PLAN.md — Train BPE tokenizer, encode corpus, produce binary train/val splits (DATA-03, DATA-05)

### Phase 2: Model Training
**Goal**: A trained transformer checkpoint that generates text recognizably reflecting the friend group's language patterns
**Depends on**: Phase 1
**Requirements**: MODL-01, MODL-02, MODL-03, MODL-04
**Success Criteria** (what must be TRUE):
  1. Transformer model (10-50M params) defined following nanoGPT architecture, trained from scratch on the preprocessed chat data
  2. Validation loss tracked throughout training and does not diverge from training loss (overfitting monitored)
  3. Generated text samples show diversity (not memorized training data) and recognizably reflect group vocabulary, phrases, and speech patterns
  4. Model generates discrete messages that respect turn boundary tokens (starts and stops cleanly)
**Plans:** 2 plans

Plans:
- [x] 02-01-PLAN.md — GPT model architecture (28.4M params) and generation logic with tests (MODL-01, MODL-04)
- [ ] 02-02-PLAN.md — Training loop, checkpointing, overfitting monitoring, CLI scripts, and quality evaluation (MODL-02, MODL-03, MODL-04)

### Phase 3: Discord Bot and Inference
**Goal**: A working Discord bot that responds to mentions and commands with model-generated text, with rate limiting, error handling, and a Markov chain fallback mode
**Depends on**: Phase 2
**Requirements**: BOT-01, BOT-02, BOT-03, BOT-04, BOT-05, BOT-06, BOT-07, MODL-05
**Success Criteria** (what must be TRUE):
  1. Bot responds when @mentioned in a channel and when a slash/prefix command is used
  2. Bot shows typing indicator while generating, and responses arrive within 5 seconds
  3. Responses are clamped to sensible length (non-empty, within Discord's 2000-char limit), with URLs stripped and minimal sanity filtering applied
  4. Per-user cooldown prevents spam; errors produce a fallback message instead of tracebacks in the channel
  5. Markov chain generator available as an alternative response mode, built from the same preprocessed data
**Plans**: TBD

Plans:
- [ ] 03-01: TBD
- [ ] 03-02: TBD

### Phase 4: Deployment
**Goal**: Bot running on cloud infrastructure, accessible to the friend group, with auto-restart and logging
**Depends on**: Phase 3
**Requirements**: DEPL-01, DEPL-02, DEPL-03
**Success Criteria** (what must be TRUE):
  1. Model runs inference on CPU with sub-5-second response time on the target VPS
  2. Bot deployed to a cloud VPS in the $5-10/month range and stays online reliably
  3. Process management (systemd or equivalent) ensures auto-restart on crash and persistent logging
**Plans**: TBD

Plans:
- [ ] 04-01: TBD

## Progress

**Execution Order:**
Phases execute in numeric order: 1 → 2 → 3 → 4

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Data Pipeline and Tokenizer | 0/2 | Planning complete | - |
| 2. Model Training | 0/2 | Planning complete | - |
| 3. Discord Bot and Inference | 0/0 | Not started | - |
| 4. Deployment | 0/0 | Not started | - |
