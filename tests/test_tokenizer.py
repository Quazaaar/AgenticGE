"""Tests for BPE tokenizer training and special token handling."""

import tempfile
from pathlib import Path

import pytest

from src.data.tokenizer import load_tokenizer, train_tokenizer

# --- Fixtures ---

SAMPLE_CHAT_LINES = [
    "yo what's up dude",
    "nothing much just vibing",
    "bruh that's crazy lmao",
    "anyone wanna play some games tonight",
    "yeah I'm down let's go",
    "wait what happened",
    "idk man it just broke",
    "lol that's so funny haha",
    "nah I'm good thanks",
    "gg well played everyone",
    "bruh moment fr fr",
    "who asked tho",
    "this is actually insane",
    "no way that happened",
    "bro what are you doing",
    "I can't believe it",
    "someone help me with this",
    "that's what she said lmao",
    "ok but like seriously though",
    "I'm literally dying rn",
    "the vibes are immaculate",
    "why does this always happen to me",
    "can someone explain this",
    "that was pretty fire ngl",
    "alright I'm heading out",
    "peace out homies",
    "wait hold on a sec",
    "this game is so broken",
    "how do you even do that",
    "just click the button bro",
    "it's not that deep fam",
    "I'm so confused right now",
    "yooo that was sick",
    "did you see what happened",
    "no I missed it what happened",
    "basically everything went wrong",
    "that tracks honestly",
    "we should do this more often",
    "facts no printer",
    "I hate this game so much",
    "but you keep playing it lol",
    "yeah because I'm addicted",
    "same honestly can't stop",
    "this is why we can't have nice things",
    "who even says that anymore",
    "I do apparently",
    "fair enough I guess",
    "anyone else having connection issues",
    "my internet is trash today",
    "skill issue tbh",
    "wow thanks for the support",
    "anytime my dude anytime",
    "what time is the thing tomorrow",
    "like 7 or 8 I think",
    "cool I'll be there maybe",
    "that's not very committal of you",
    "I'm a busy person ok",
    "doing what exactly",
    "stuff and things obviously",
    "very descriptive thank you",
    "you're welcome I try my best",
    "has anyone seen the new update",
    "yeah it's pretty mid honestly",
    "I thought it was ok not great",
    "the old version was better",
    "rose tinted glasses much",
    "maybe but still it was good",
    "whatever you say boomer",
    "I'm not a boomer I'm like 22",
    "ok zoomer then",
    "that's even worse somehow",
    "can't win with you people",
    "that's the spirit",
    "I give up on everything",
    "don't be dramatic",
    "I'm always dramatic it's my brand",
    "and what a brand it is",
    "thank you thank you I'll be here all week",
    "unfortunately",
    "wow rude much",
    "just keeping it real",
    "too real if you ask me",
    "nobody asked tho",
    "ouch ok I see how it is",
    "love you really",
    "love you too bro no homo",
    "why do you always say that",
    "it's important to clarify",
    "is it though",
    "yes absolutely without question",
    "alright then carry on",
    "so what are we doing today",
    "same thing we do every day",
    "try to take over the world?",
    "no play video games obviously",
    "oh right that makes more sense",
    "sometimes I worry about you",
    "only sometimes? I'm offended",
    "fine always then happy?",
    "ecstatic thank you for asking",
    "anyway who's online rn",
    "me obviously I'm talking to you",
    "besides you genius",
    "oh idk check the server",
    "I am checking that's why I asked",
    "this conversation is going nowhere",
    "it's going everywhere simultaneously",
    "that doesn't even make sense",
    "it makes perfect sense actually",
    "agree to disagree",
    "no I disagree with that",
    "you can't disagree with disagreeing",
    "watch me",
    "this is so dumb lol",
    "you love it though",
    "unfortunately yes I do",
    "yo anyone play the new character",
    "yeah they're broken af nerf pls",
    "I think they're balanced actually",
    "found the person who mains them",
    "guilty as charged",
    "of course you do",
    "what's that supposed to mean",
    "nothing nothing at all",
    "mhm sure ok buddy",
    "don't buddy me pal",
    "don't pal me friend",
    "don't friend me guy",
    "we really doing this bit again",
    "apparently so yes we are",
    "I swear this happens every time",
    "tradition is important",
    "is it though is it really",
    "absolutely positively without a doubt",
    "you sound like a motivational poster",
    "thank you that's the nicest thing anyone said",
    "your bar is incredibly low",
    "I know right it's kind of sad",
    "self awareness is the first step",
    "first step to what",
    "I haven't figured that out yet",
    "great plan very thorough",
    "I'm a strategist what can I say",
    "you can say nothing that would help",
    "brutal honestly just brutal",
    "someone had to say it",
    "did they though did they really",
    "yes I'm doing everyone a service",
    "a disservice more like",
    "tomato tomahto",
    "nobody says tomahto",
    "I literally just did",
    "touche I guess",
    "see I'm always right",
    "in your own mind maybe",
    "that's the only mind that matters",
    "narcissist energy right there",
    "confident is the word you're looking for",
    "nah I had the right word",
    "wow this is getting personal",
    "it's always been personal",
    "since when",
    "since approximately now",
    "that's not how time works",
    "time is a construct anyway",
    "deep thoughts with the boys",
    "we're so philosophical tonight",
    "it happens when you're bored",
    "we should actually do something then",
    "like what though",
    "idk play something maybe",
    "that's what I've been saying this whole time",
    "have you though have you really",
    "yes scroll up I literally said it",
    "too far away not scrolling",
    "lazy",
    "efficient thank you very much",
    "same energy different label",
    "labels matter actually",
    "ok label boy",
    "that's not even a good nickname",
    "I'll workshop it",
    "please don't",
    "too late it's happening",
    "nothing good ever comes from that phrase",
    "lots of good things come from that phrase",
    "name one",
    "this conversation for example",
    "debatable at best",
    "I'll take debatable over terrible",
    "the bar continues to be on the floor",
    "at least it's consistent",
    "true I'll give you that one",
    "finally some recognition",
    "don't get used to it",
    "too late I'm already making a trophy",
    "you would wouldn't you",
    "absolutely I deserve recognition",
    "for what exactly",
    "for being me obviously what else",
    "I walked right into that one",
    "you really did yeah",
    "ok I'm actually going now for real",
    "you said that 30 minutes ago",
    "this time I mean it probably",
    "convincing really top tier commitment",
    "I try my best as always",
    "your best is questionable at best",
    "that sentence doesn't make sense",
    "neither does this conversation and yet here we are",
    "fair point can't argue with that logic",
    "finally we agree on something",
    "mark the calendar this is historic",
    "already done screenshot and everything",
    "you're so extra I swear",
    "extra is my middle name",
    "I thought it was danger",
    "that's classified information",
    "of course it is",
    "national security and all that",
    "sure why not at this point",
    "exactly my thoughts precisely",
    "alright for real this time goodnight",
    "goodnight see you tomorrow probably",
    "probably unless the world ends",
    "always the optimist I see",
    "someone has to be realistic",
    "that's not what realistic means",
    "close enough good enough for me",
    "your standards truly inspire",
    "I aim to impress",
    "aim higher please",
    "can't aim higher from the top",
    "the delusion is strong with this one",
    "it's called confidence look it up",
    "I know what it means thank you",
    "do you though because it shows",
    "ok NOW I'm leaving for real goodbye",
    "bye for the third time lol",
    "fourth actually but who's counting",
    "apparently you are",
    "someone has to keep track",
    "goodnight for real this time please",
    "ok ok goodnight sleep well",
    "you too don't let the bugs bite",
    "what bugs there are no bugs",
    "it's an expression relax",
    "I know that I was being funny",
    "were you though",
    "yes I was it was hilarious trust me",
    "I'll take your word for it reluctantly",
    "that's all I ask",
    "goodnight actually final goodbye the end",
    "the end credits rolling now",
    "perfect dramatic as always",
    "wouldn't have it any other way",
    "gg everyone see you next time",
    "peace out ya'll :wave:",
    "later nerds have a good one",
    "don't call me a nerd you nerd",
    "takes one to know one",
    "ok that's actually fair lol",
    "told you I'm always right",
    "and we've come full circle",
    "as is tradition",
    "the circle of life if you will",
    "I won't but thanks for the offer",
    "your loss honestly",
    "I'll survive somehow",
    "will you though will you really",
    "probably maybe we'll see",
    "the uncertainty is killing me",
    "good keeps you on your toes",
    "my toes are tired",
    "then sit down problem solved",
    "wow you should be a life coach",
    "I've been saying that for years",
    "nobody asked for years either",
    "the silence was deafening honestly",
    "and dramatic apparently",
    "always always dramatic",
    "consistent at least",
    "the most consistent",
    "debatable but I'll allow it",
    "how generous of you",
    "I'm known for my generosity",
    "among other things",
    "all good things naturally",
    "naturally of course what else",
    "ok this is actually the last message for real",
    "famous last words",
    "literally in this case",
    "well played well played indeed",
    "thank you I'll be here tomorrow",
    "we know believe us we know",
]


@pytest.fixture
def small_corpus(tmp_path):
    """Write a small sample corpus for fast tokenizer training."""
    corpus_path = tmp_path / "corpus.txt"
    # Repeat lines to get enough data for BPE to learn merges
    lines = SAMPLE_CHAT_LINES * 3  # ~750 lines
    corpus_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(corpus_path)


@pytest.fixture
def small_tokenizer(small_corpus, tmp_path):
    """Train a small tokenizer on the sample corpus."""
    output_path = str(tmp_path / "tokenizer.json")
    speakers = ["quazaaar", "ble_p", "deleted_user", "lilikois", "nav1"]
    tokenizer = train_tokenizer(
        corpus_path=small_corpus,
        output_path=output_path,
        speakers=speakers,
        vocab_size=500,
    )
    return tokenizer


# --- Unit Tests ---


class TestVocabSize:
    def test_vocab_size_within_range(self, small_tokenizer):
        """After training, vocab size is within expected range (base + special tokens)."""
        vocab_size = small_tokenizer.get_vocab_size()
        # 500 base + 2 initial special (unk, pad) + 3 structure + 5 user = ~510
        # But BPE may produce fewer if corpus is small, so be flexible
        assert vocab_size > 100, f"Vocab too small: {vocab_size}"
        assert vocab_size < 1000, f"Vocab too large: {vocab_size}"


class TestSpecialTokensSingleId:
    @pytest.mark.parametrize(
        "token",
        ["<|start|>", "<|end|>", "<|turn|>", "<|pad|>", "<|unk|>"],
    )
    def test_special_tokens_single_id(self, small_tokenizer, token):
        """Each special token encodes to exactly 1 token ID (not fragmented)."""
        encoded = small_tokenizer.encode(token)
        assert len(encoded.ids) == 1, (
            f"Special token '{token}' fragmented into {len(encoded.ids)} tokens: "
            f"{encoded.tokens}"
        )

    @pytest.mark.parametrize(
        "token",
        ["<|start|>", "<|end|>", "<|turn|>", "<|pad|>", "<|unk|>"],
    )
    def test_special_token_has_id(self, small_tokenizer, token):
        """Each special token has a valid token ID (not None)."""
        token_id = small_tokenizer.token_to_id(token)
        assert token_id is not None, f"Special token '{token}' has no ID"


class TestUserTokensSingleId:
    @pytest.mark.parametrize("speaker", ["quazaaar", "deleted_user"])
    def test_user_tokens_single_id(self, small_tokenizer, speaker):
        """Per-user tokens encode to exactly 1 token ID."""
        token = f"<|user:{speaker}|>"
        encoded = small_tokenizer.encode(token)
        assert len(encoded.ids) == 1, (
            f"User token '{token}' fragmented into {len(encoded.ids)} tokens: "
            f"{encoded.tokens}"
        )


class TestEmbeddingBudget:
    def test_embedding_budget_small_tokenizer(self, small_tokenizer):
        """Vocab size * embed_dim fits within 30% of 25M parameter budget."""
        vocab_size = small_tokenizer.get_vocab_size()
        embed_dim = 384  # 10M model config
        param_budget = 25_000_000
        max_embedding_params = int(0.30 * param_budget)
        embedding_params = vocab_size * embed_dim
        assert embedding_params < max_embedding_params, (
            f"Embedding params {embedding_params:,} exceed 30% budget "
            f"({max_embedding_params:,}). Vocab size: {vocab_size}"
        )

    @pytest.mark.integration
    def test_embedding_budget_real_tokenizer(self):
        """Real trained tokenizer fits within embedding budget."""
        tokenizer_path = "data/processed/tokenizer.json"
        if not Path(tokenizer_path).exists():
            pytest.skip("Real tokenizer not yet trained")
        tokenizer = load_tokenizer(tokenizer_path)
        vocab_size = tokenizer.get_vocab_size()
        embed_dim = 384
        param_budget = 25_000_000
        max_embedding_params = int(0.30 * param_budget)
        embedding_params = vocab_size * embed_dim
        assert embedding_params < max_embedding_params, (
            f"Embedding params {embedding_params:,} exceed 30% budget "
            f"({max_embedding_params:,}). Vocab size: {vocab_size}"
        )


class TestRoundtrip:
    def test_roundtrip_encode_decode(self, small_tokenizer):
        """Encode then decode a chat message -- all word content is preserved.

        The Whitespace pre-tokenizer splits on word boundaries and punctuation,
        so decode may insert spaces between punctuation and words. We normalize
        by comparing sorted word characters (letters/digits only).
        """
        message = "bruh thats crazy lmao"
        encoded = small_tokenizer.encode(message)
        decoded = small_tokenizer.decode(encoded.ids)
        # All word content must be present -- normalize whitespace for comparison
        original_words = message.split()
        decoded_stripped = "".join(decoded.split())
        original_stripped = "".join(original_words)
        assert decoded_stripped == original_stripped, (
            f"Roundtrip lost content: '{message}' -> '{decoded}'"
        )

    def test_roundtrip_preserves_case(self, small_tokenizer):
        """Case is preserved through encode/decode roundtrip."""
        message = "yo whats up dude"
        encoded = small_tokenizer.encode(message)
        decoded = small_tokenizer.decode(encoded.ids)
        # Compare with whitespace normalized
        assert "".join(decoded.split()) == "".join(message.split())

    def test_roundtrip_no_content_loss(self, small_tokenizer):
        """Encoding does not drop any characters from the message."""
        message = "anyone wanna play some games tonight"
        encoded = small_tokenizer.encode(message)
        decoded = small_tokenizer.decode(encoded.ids)
        # Every character from the original should appear in the decoded output
        original_chars = set(message.replace(" ", ""))
        decoded_chars = set(decoded.replace(" ", ""))
        missing = original_chars - decoded_chars
        assert not missing, f"Characters lost in roundtrip: {missing}"


class TestUnkHandling:
    def test_unk_rare_unicode(self, small_tokenizer):
        """Rare Unicode characters produce unk token, not errors."""
        # Use characters extremely unlikely to be in training data
        message = "\u2603"  # snowman
        try:
            encoded = small_tokenizer.encode(message)
            # Should either produce unk token or handle gracefully
            assert len(encoded.ids) >= 1, "Encoding produced no tokens"
        except Exception as e:
            pytest.fail(f"Encoding rare Unicode raised error: {e}")


class TestLoadTokenizer:
    def test_load_saved_tokenizer(self, small_corpus, tmp_path):
        """Can save and reload a tokenizer."""
        output_path = str(tmp_path / "saved_tokenizer.json")
        speakers = ["test_user"]
        original = train_tokenizer(small_corpus, output_path, speakers, vocab_size=500)
        loaded = load_tokenizer(output_path)
        assert loaded.get_vocab_size() == original.get_vocab_size()
        # Verify encoding produces same results
        test_msg = "hello world"
        assert original.encode(test_msg).ids == loaded.encode(test_msg).ids
