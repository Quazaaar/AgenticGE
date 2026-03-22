# Requirements: AgenticGE

**Defined:** 2026-03-21
**Core Value:** The model's output must show recognizable traces of the friend group's language — their words, phrases, and patterns — not gibberish.

## v1 Requirements

Requirements for initial release. Each maps to roadmap phases.

### Data Pipeline

- [x] **DATA-01**: Preprocessing pipeline parses raw plain-text Discord export into clean, training-ready format
- [x] **DATA-02**: System messages, bot commands, and noise stripped from training data
- [x] **DATA-03**: Custom BPE tokenizer trained on chat corpus with 4k-8k vocabulary
- [x] **DATA-04**: Messages tagged by speaker to enable per-user data splitting
- [x] **DATA-05**: Training/validation split by time (not random) for overfitting detection

### Model Training

- [x] **MODL-01**: Small transformer model (10-50M params) defined following nanoGPT architecture
- [x] **MODL-02**: Model trained from scratch on preprocessed chat data
- [x] **MODL-03**: Training monitored with validation loss to detect overfitting
- [x] **MODL-04**: Trained model generates text recognizably reflecting friend group language patterns
- [ ] **MODL-05**: Markov chain generator built from same preprocessed data as alternative mode

### Discord Bot

- [ ] **BOT-01**: Bot responds when @mentioned in a Discord channel
- [ ] **BOT-02**: Bot responds to a slash or prefix command
- [x] **BOT-03**: Bot shows typing indicator while generating response
- [x] **BOT-04**: Generated output clamped to sensible min/max length (no empty or wall-of-text responses)
- [ ] **BOT-05**: Per-user cooldown prevents spam (1 request per 5-10 seconds)
- [x] **BOT-06**: Bot handles errors gracefully with fallback message, no tracebacks in channel
- [x] **BOT-07**: Basic output filtering strips URLs and applies minimal sanity checks

### Deployment

- [x] **DEPL-01**: Model runs inference on CPU with sub-5-second response time
- [x] **DEPL-02**: Bot deployed to cloud VPS at low monthly cost ($5-10/mo range)
- [x] **DEPL-03**: Process management ensures auto-restart and logging (systemd or equivalent)

## v2 Requirements

Deferred to future release. Tracked but not in current roadmap.

### Generation Controls

- **GENR-01**: User can adjust temperature via command parameter
- **GENR-02**: User can adjust top-k/top-p via command parameters

### Per-User Voice

- **PUSR-01**: Model generates text in the style of a specific user when requested
- **PUSR-02**: Bot posts via webhook using target user's name and avatar (impersonation mode)

### Advanced

- **ADVN-01**: Model hot-reload without bot restart
- **ADVN-02**: Message history fed as context for topically relevant responses

## Out of Scope

Explicitly excluded. Documented to prevent scope creep.

| Feature | Reason |
|---------|--------|
| Fine-tuning a large model | Defeats cost constraint; base model personality bleeds through, weakening friend-group voice |
| Multi-turn conversation memory | 10-50M param model is not a conversationalist; adds complexity for zero quality gain |
| Multi-server support | Single friend group, single server. Clone deployment if needed later |
| Image/meme generation | Completely different architecture; adds nothing to core text voice value |
| Voice chat / TTS | Entirely separate feature domain; massive scope expansion |
| Heavy content moderation | Private friend group trained on their own messages; over-filtering kills the personality |
| Real-time random interjection | Unsolicited messages annoy users; runaway compute costs |
| Training pipeline as Discord command | Unnecessary for v1; high complexity for low-frequency operation |

## Traceability

Which phases cover which requirements. Updated during roadmap creation.

| Requirement | Phase | Status |
|-------------|-------|--------|
| DATA-01 | Phase 1 | Complete |
| DATA-02 | Phase 1 | Complete |
| DATA-03 | Phase 1 | Complete |
| DATA-04 | Phase 1 | Complete |
| DATA-05 | Phase 1 | Complete |
| MODL-01 | Phase 2 | Complete |
| MODL-02 | Phase 2 | Complete |
| MODL-03 | Phase 2 | Complete |
| MODL-04 | Phase 2 | Complete |
| MODL-05 | Phase 3 | Pending |
| BOT-01 | Phase 3 | Pending |
| BOT-02 | Phase 3 | Pending |
| BOT-03 | Phase 3 | Complete |
| BOT-04 | Phase 3 | Complete |
| BOT-05 | Phase 3 | Pending |
| BOT-06 | Phase 3 | Complete |
| BOT-07 | Phase 3 | Complete |
| DEPL-01 | Phase 4 | Complete |
| DEPL-02 | Phase 4 | Complete |
| DEPL-03 | Phase 4 | Complete |

**Coverage:**
- v1 requirements: 20 total
- Mapped to phases: 20
- Unmapped: 0

---
*Requirements defined: 2026-03-21*
*Last updated: 2026-03-21 after roadmap creation*
