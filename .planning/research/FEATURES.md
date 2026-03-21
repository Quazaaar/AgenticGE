# Feature Research

**Domain:** Small-LLM Discord bot trained on friend group chat data
**Researched:** 2026-03-21
**Confidence:** HIGH

## Feature Landscape

### Table Stakes (Users Expect These)

Features users assume exist. Missing these = product feels incomplete.

| Feature | Why Expected | Complexity | Notes |
|---------|--------------|------------|-------|
| Mention-triggered responses | Every Discord bot responds to @mention. Users won't read docs to learn a custom trigger. | LOW | Use `on_message` event with mention detection. Slash commands optional but not needed for this use case. |
| Command-triggered generation | Users need an explicit way to invoke the bot (e.g., `/generate` or `!speak`). | LOW | Slash commands preferred over prefix commands in 2025+ (no Message Content intent needed for slash). But since we need Message Content intent for mention detection anyway, prefix commands are fine too. |
| Typing indicator while generating | Discord bots that reply after a delay without showing "typing..." feel broken. Users assume the bot is dead. | LOW | `async with channel.typing()` in discord.py. Expires after 10 seconds; need to re-trigger for longer generation times. |
| Reasonable response latency (<5s) | Friend group context = casual chat. If the bot takes 30 seconds, the conversation moved on. | MEDIUM | Small model (10-50M params) should infer fast on CPU. If not, this becomes a deployment architecture problem. |
| Output length control | Generated text must not flood the channel with 2000-character walls or produce single-word non-responses. | LOW | Clamp generation to sensible min/max token counts. Discord message limit is 2000 chars. |
| Basic output filtering | The model will learn whatever is in the training data, including slurs, personal info, URLs. Need minimum guardrails. | MEDIUM | Post-generation filter: strip URLs, optionally blocklist specific strings. Don't over-engineer this for a friend group -- they know what they said. |
| Graceful error handling | Bot should not crash silently or dump Python tracebacks into the channel. | LOW | Catch generation failures, return a canned fallback message ("brain broke, try again"). Log errors server-side. |
| Per-user cooldown | Without rate limiting, someone will spam the bot and annoy everyone (or exhaust compute). | LOW | discord.py `@commands.cooldown()` decorator or manual tracking. 1 request per 5-10 seconds per user is reasonable. |

### Differentiators (Competitive Advantage)

Features that set the product apart. Not required, but valuable.

| Feature | Value Proposition | Complexity | Notes |
|---------|-------------------|------------|-------|
| Per-user voice generation | Instead of one generic "group voice," generate text in the style of a specific user (e.g., `/speak @Jake`). Train separate per-user models or use user-token conditioning. | HIGH | Requires per-user data splitting during preprocessing, plus either multiple models or a single conditioned model. The single conditioned model approach (user token prepended to training sequences) is more practical but still adds significant complexity. |
| Webhook-based impersonation | Bot sends messages using the target user's name and avatar via Discord webhooks, making generated text appear "from" that person. | MEDIUM | Discord webhooks allow custom username + avatar_url per message. Needs Manage Webhooks permission. Hilarious for friend groups but requires the per-user voice feature to be meaningful. |
| Generation parameter controls | Let users adjust temperature, top-k, top-p via commands (e.g., `/generate temp:1.2`). Higher temp = more chaotic, lower = more predictable. | LOW | Just expose sampling parameters as command arguments with sane defaults. Temperature 0.7-0.9 is a good default for chat-style output. |
| Markov chain fallback mode | A lightweight Markov chain generator as an alternative to the transformer, producing fast, dumb, often-hilarious output. | LOW | Trivial to implement alongside the transformer. Good for comparison ("dumb mode" vs "smart mode") and as a fallback if the model server is down. |
| Message history as prompt context | Feed the last N channel messages as context before generating, so the bot's response is topically relevant to the current conversation. | MEDIUM | Requires reading recent messages from the channel and formatting them as a prompt prefix. Adds latency. Small models may not benefit much from context -- they're pattern generators, not conversationalists. |
| Model hot-reload | Swap in a newly trained model without restarting the bot. Enables iterative training improvements. | MEDIUM | Load model weights into memory, expose a command to reload from disk. Need to handle the brief unavailability during reload. |
| Training pipeline as a command | Let an admin trigger retraining or data refresh from Discord (e.g., `/retrain`). | HIGH | Involves running the full training pipeline from a command, which means GPU access, long-running process management, and progress reporting. Cool but unnecessary for v1. |

### Anti-Features (Commonly Requested, Often Problematic)

Features that seem good but create problems.

| Feature | Why Requested | Why Problematic | Alternative |
|---------|---------------|-----------------|-------------|
| Conversation memory / multi-turn context | "The bot should remember what we talked about." | A 10-50M parameter model trained from scratch is not a conversationalist. It generates text that sounds like the group, not coherent multi-turn dialogue. Adding conversation state adds complexity for zero quality improvement at this model size. | Single-shot generation per invocation. The value is the *voice*, not the *intelligence*. |
| Fine-tuning a large model (GPT-2 355M+, LLaMA) | "Just fine-tune GPT-2 medium, it'll be better." | Defeats the project's constraints: large models cost more to host, require GPU inference, and the whole point is training from scratch for maximum voice saturation. Fine-tuned large models retain their base personality -- they sound like GPT-2-that-read-your-chats, not like your friends. | Train a small model from scratch. Accept lower coherence in exchange for stronger voice and cheaper hosting. |
| Multi-server support | "What if I want it in another server?" | Scope creep. One friend group, one server, one model. Multi-server means permission management, per-server config, and model routing. | Hardcode to single server. If demand exists later, clone the deployment. |
| Image generation | "Make it generate memes too." | Completely different model architecture, different training data, different infrastructure. Adds nothing to the core value proposition of text that sounds like your friends. | Stay text-only. The voice IS the product. |
| Real-time continuous generation | "Have the bot just chime in randomly." | Unsolicited bot messages annoy everyone fast. Discord channels are not the bot's stage. Also creates runaway compute costs and rate limit issues. | Respond only when invoked (mention or command). Could add a low-probability random trigger as an opt-in easter egg later, but not as a core feature. |
| Moderation / content filtering (heavy) | "We need to make sure the bot doesn't say anything bad." | This is a private friend group bot trained on their own messages. Heavy content moderation censors the very personality you're trying to capture. Over-filtering kills the product. | Minimal filtering only: strip URLs, maybe a short blocklist for genuinely dangerous content (doxxing-adjacent patterns). Trust the friend group to handle their own culture. |
| Voice chat / TTS | "Make it talk in voice channels." | Entirely separate feature domain (TTS models, audio streaming, voice channel permissions). Massive scope expansion for a novelty use case. | Text only for v1 and probably forever. |

## Feature Dependencies

```
[Data Preprocessing Pipeline]
    +-- requires --> [Raw Chat Data (already exported)]
    +-- produces --> [Training-Ready Dataset]

[Model Training]
    +-- requires --> [Training-Ready Dataset]
    +-- produces --> [Trained Model Weights]

[Text Generation Engine]
    +-- requires --> [Trained Model Weights]
    +-- requires --> [Sampling Parameters (temp, top-k, top-p)]

[Discord Bot Core]
    +-- requires --> [Text Generation Engine]
    +-- enables --> [Mention-Triggered Responses]
    +-- enables --> [Command-Triggered Generation]
    +-- enables --> [Typing Indicator]
    +-- enables --> [Cooldown / Rate Limiting]
    +-- enables --> [Error Handling]
    +-- enables --> [Output Filtering]

[Per-User Voice] -- enhances --> [Text Generation Engine]
    +-- requires --> [Per-User Data Splitting in Preprocessing]

[Webhook Impersonation] -- enhances --> [Discord Bot Core]
    +-- requires --> [Per-User Voice]
    +-- requires --> [Manage Webhooks Permission]

[Generation Parameter Controls] -- enhances --> [Command-Triggered Generation]

[Message History Context] -- enhances --> [Text Generation Engine]
    +-- requires --> [Discord Bot Core] (to read channel history)

[Markov Chain Fallback] -- independent of --> [Model Training]
    +-- requires --> [Training-Ready Dataset]

[Model Hot-Reload] -- enhances --> [Text Generation Engine]
```

### Dependency Notes

- **Model Training requires Training-Ready Dataset:** The preprocessing pipeline must be complete and validated before training begins. Bad preprocessing = bad model. This is the most important dependency in the project.
- **Per-User Voice requires Per-User Data Splitting:** If per-user generation is desired, the data must be split by speaker during preprocessing. Retrofitting this later means re-preprocessing and retraining.
- **Webhook Impersonation requires Per-User Voice:** Sending a message as "Jake" is only meaningful if the generated text actually sounds like Jake. Without per-user conditioning, webhook impersonation is just cosmetic.
- **Markov Chain Fallback is independent:** Can be built from the same preprocessed data without any model training. Good early prototype / proof-of-concept for the preprocessing pipeline.

## MVP Definition

### Launch With (v1)

Minimum viable product -- what's needed to validate the core value: "does the model sound like us?"

- [ ] Data preprocessing pipeline -- parse raw chat export into training format
- [ ] Trained transformer model -- 10-50M params, from scratch, on group chat data
- [ ] Discord bot with mention/command triggers -- invoke the model and get a response
- [ ] Typing indicator -- show the bot is working
- [ ] Output length clamping -- prevent empty or wall-of-text responses
- [ ] Basic output filtering -- strip URLs, basic sanity checks
- [ ] Per-user cooldown -- prevent spam
- [ ] Error handling -- don't crash, don't dump tracebacks

### Add After Validation (v1.x)

Features to add once the core model demonstrably produces recognizable group-voice text.

- [ ] Generation parameter controls (temp, top-k, top-p) -- when users want to tune chaos level
- [ ] Markov chain fallback mode -- for comparison and comedy
- [ ] Per-user voice generation -- when "sounds like the group" succeeds and users want "sounds like Jake"
- [ ] Webhook impersonation -- when per-user voice works and users want the full effect
- [ ] Model hot-reload -- when iterating on training and tired of restarting the bot

### Future Consideration (v2+)

Features to defer until the product is proven fun and worth maintaining.

- [ ] Message history as prompt context -- only if model quality supports contextual generation
- [ ] Training pipeline as a Discord command -- only if the group actively retrains
- [ ] Low-probability random interjection mode -- opt-in, carefully rate-limited

## Feature Prioritization Matrix

| Feature | User Value | Implementation Cost | Priority |
|---------|------------|---------------------|----------|
| Data preprocessing pipeline | HIGH | MEDIUM | P1 |
| Transformer model training | HIGH | HIGH | P1 |
| Discord bot (mention/command/typing) | HIGH | LOW | P1 |
| Output length clamping | HIGH | LOW | P1 |
| Basic output filtering | MEDIUM | LOW | P1 |
| Per-user cooldown | MEDIUM | LOW | P1 |
| Error handling | MEDIUM | LOW | P1 |
| Generation parameter controls | MEDIUM | LOW | P2 |
| Markov chain fallback | LOW | LOW | P2 |
| Per-user voice generation | HIGH | HIGH | P2 |
| Webhook impersonation | MEDIUM | MEDIUM | P2 |
| Model hot-reload | LOW | MEDIUM | P2 |
| Message history context | LOW | MEDIUM | P3 |
| Training pipeline command | LOW | HIGH | P3 |
| Random interjection mode | LOW | LOW | P3 |

**Priority key:**
- P1: Must have for launch
- P2: Should have, add when possible
- P3: Nice to have, future consideration

## Competitor Feature Analysis

| Feature | yourAI (GPT-2) | Mimicbot | llmcord | CocoBot | Our Approach |
|---------|-----------------|----------|---------|---------|--------------|
| Model type | Fine-tuned GPT-2 355M | Fine-tuned (HuggingFace) | External LLM API | Markov chain | Trained from scratch, 10-50M params |
| Per-user voice | No (group voice only) | Yes (per-person pipeline) | No (system prompt) | Yes (per-user Markov) | Group voice first, per-user as v1.x |
| Webhook impersonation | No | No | No | No | Planned for v1.x (with per-user voice) |
| Context window | Last 9 messages | Unknown | Full conversation threading | None | None for v1 (single-shot) |
| Hosting cost | GPU required (355M) | GPU required | External API costs | CPU (trivial) | CPU target (small model) |
| Slash commands | No (prefix only) | CLI-based | Yes | Unknown | Slash or prefix, either works |
| Generation controls | No | No | Model switching | No | Temperature/top-k/top-p exposed |
| Data source | Discord export | Discord-native or external | N/A (no training) | Live message collection | Pre-exported plain text |

## Sources

- [yourAI - GPT-2 Discord Bot](https://github.com/M4cs/yourAI) - Direct comparable: GPT-2 trained on Discord data
- [Mimicbot](https://github.com/CakeCrusher/mimicbot) - Person-mimicking chatbot with modular pipelines
- [llmcord](https://github.com/jakobdylanc/llmcord) - Feature-rich LLM Discord frontend (conversation threading, model switching)
- [discord-impersonator](https://github.com/techchrism/discord-impersonator) - GPT-2 trained to emulate Discord message styles
- [CocoBot](https://github.com/le-quentin/CocoBot) - Markov chain based Discord impersonation
- [Discord Bot Best Practices](https://camdan-me.github.io/DiscordBotBestPractices/) - UX guidelines
- [Discord Webhook API](https://discord.com/developers/docs/resources/webhook) - Webhook impersonation capability
- [Discord Rate Limits](https://docs.discord.com/developers/topics/rate-limits) - API rate limit documentation
- [HuggingFace GPT-2 fine-tuning discussion](https://github.com/huggingface/transformers/issues/12874) - Small dataset training issues

---
*Feature research for: Small-LLM Discord bot trained on friend group chat data*
*Researched: 2026-03-21*
