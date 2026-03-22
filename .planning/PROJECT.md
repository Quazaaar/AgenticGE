# AgenticGE

## What This Is

A small transformer LLM (~10-50M parameters) trained from scratch on ~100k Discord chat messages from a friend group, connected to a Discord bot. The bot responds when mentioned or via command, generating messages that reflect the group's speech patterns, phrases, and vocabulary.

## Core Value

The model's output must show recognizable traces of the friend group's language — their words, phrases, and patterns — not gibberish.

## Requirements

### Validated

- [x] Preprocess plain-text Discord chat logs into training-ready format — Validated in Phase 1: Data Pipeline and Tokenizer
- [x] Train a small transformer model (~10-50M params) from scratch on the chat data — Validated in Phase 2: Model Training
- [x] Model generates text that recognizably reflects the friend group's language patterns — Validated in Phase 2: Model Training

- [x] Discord bot responds when mentioned or via command — Validated in Phase 3: Discord Bot and Inference
- [x] Bot sends model-generated messages as responses — Validated in Phase 3: Discord Bot and Inference

### Active
- [ ] Deployable to a cloud provider at low monthly cost

### Out of Scope

- Fine-tuning an existing large model — training from scratch for stronger voice saturation and lower cost
- Smart/coherent responses — model quality bar is recognizable patterns, not intelligence
- Exporting Discord chat logs — data already exported as plain text
- Multi-server support — single friend group server
- Conversation context/memory — bot responds with single messages, no conversation tracking

## Context

- ~152k Discord messages available as plain text export (4 files, confirmed in Phase 1)
- Friend group wants a bot that "sounds like them" — inside jokes, slang, speech patterns
- Cost sensitivity is a priority — small model keeps hosting cheap
- Training from scratch chosen over fine-tuning for maximum data saturation and minimum hosting cost
- A 10-50M parameter transformer on 100k messages is a viable combination — enough data to learn patterns without overfitting to noise

## Constraints

- **Budget**: Hosting must be low monthly cost (cheap cloud VM or serverless GPU endpoint)
- **Model size**: Small enough to run on budget infrastructure (~10-50M parameters)
- **Data**: Training data is fixed at ~152k plain-text Discord messages (128k after cleaning)
- **Platform**: Discord bot integration required

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| Train from scratch vs fine-tune | Maximizes friend-group voice, minimizes hosting cost, "dumb is fine" | Validated — 28.4M param model trained from scratch |
| ~10-50M parameter range | Balances recognizable output with cheap deployment | 28.4M params (8 layers, 512 embed, 8 heads) |

## Evolution

This document evolves at phase transitions and milestone boundaries.

**After each phase transition** (via `/gsd:transition`):
1. Requirements invalidated? → Move to Out of Scope with reason
2. Requirements validated? → Move to Validated with phase reference
3. New requirements emerged? → Add to Active
4. Decisions to log? → Add to Key Decisions
5. "What This Is" still accurate? → Update if drifted

**After each milestone** (via `/gsd:complete-milestone`):
1. Full review of all sections
2. Core Value check — still the right priority?
3. Audit Out of Scope — reasons still valid?
4. Update Context with current state

---
*Last updated: 2026-03-22 after Phase 3 completion*
