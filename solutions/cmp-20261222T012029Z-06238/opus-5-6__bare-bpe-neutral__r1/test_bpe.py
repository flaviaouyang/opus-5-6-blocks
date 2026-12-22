import random
import re
from collections import Counter
from itertools import pairwise

import pytest

from bpe import DEFAULT_PATTERN, Tokenizer, _merge

CORPUS = (
    "The quick brown fox jumps over the lazy dog. The dog didn't mind; the fox's\n"
    "jumping was quick, and the dog was lazier than the laziest lazy_dog in 2024!\n\n"
    "naïve café — 日本語のテキスト, привет мир 👋🏽 aaaaaaa   \t end\r\n"
) * 3

SAMPLES = [
    "",
    " ",
    "hello world",
    "  leading and trailing  ",
    "tabs\t\tand\r\nnewlines\n\n\n",
    "snake_case __dunder__ x²+½ 12345",
    "日本語 🧑‍🚀 e\u0301 हिन्दी \u200b \x00 \x85 \u2028",
    "a" * 1001,
    CORPUS,
]


def naive_merges(text, num_merges, min_frequency=2):
    """Textbook BPE training: recount every pair from scratch at each step."""
    words = [list(c.encode()) for c in re.findall(DEFAULT_PATTERN, text)]
    merges = []
    while len(merges) < num_merges:
        counts = Counter(p for w in words for p in pairwise(w))
        if not counts:
            break
        pair = min(counts, key=lambda p: (-counts[p], p))
        if counts[pair] < min_frequency:
            break
        words = [_merge(w, pair, 256 + len(merges)) for w in words]
        merges.append(pair)
    return merges


@pytest.fixture(scope="module")
def tok():
    return Tokenizer.train(CORPUS, 400, special_tokens=["<|end|>", "<|end|>x"])


def test_known_example():
    # "aaabdaaabac": aa (4 overlapping), then the tie aa+a / a+b goes to a+b.
    tok = Tokenizer.train("aaabdaaabac", 256 + 3)
    assert [tok.token_bytes(i) for i in (256, 257, 258)] == [b"aa", b"ab", b"aaab"]
    assert tok.encode("aaabdaaabac") == [258, ord("d"), 258, ord("a"), ord("c")]


def test_training_matches_naive_on_corpus():
    assert Tokenizer.train(CORPUS, 1000).merges == naive_merges(CORPUS, 1000 - 256)


def test_training_matches_naive_on_random_text():
    rng = random.Random(0)
    for _ in range(200):
        text = "".join(rng.choices("aabc ", k=rng.randrange(120)))
        assert Tokenizer.train(text, 300).merges == naive_merges(text, 44), text


@pytest.mark.parametrize("text", SAMPLES)
def test_round_trip(tok, text):
    assert tok.decode(tok.encode(text), errors="strict") == text


def test_round_trip_random_unicode(tok):
    rng = random.Random(1)
    for _ in range(300):
        codes = (rng.choice([rng.randrange(0x250), rng.randrange(0x110000)]) for _ in range(40))
        text = "".join(chr(c) for c in codes if not 0xD800 <= c < 0xE000)
        assert tok.decode(tok.encode(text), errors="strict") == text


def test_compresses(tok):
    assert len(tok.encode(CORPUS)) < len(CORPUS.encode()) / 2


def test_untrained_is_raw_bytes():
    assert Tokenizer().encode("hé") == list("hé".encode())


def test_special_tokens(tok):
    end, end_x = tok.special_tokens["<|end|>"], tok.special_tokens["<|end|>x"]
    assert (end, end_x) == (tok.vocab_size - 2, tok.vocab_size - 1)
    text = "the<|end|>dog<|end|>x"
    ids = tok.encode(text, allow_special=True)
    assert ids == [*tok.encode("the"), end, *tok.encode("dog"), end_x]
    assert tok.decode(ids) == text
    # Off by default: same text, but no control tokens.
    plain = tok.encode(text)
    assert end not in plain and end_x not in plain
    assert tok.decode(plain) == text


def test_special_tokens_are_excluded_from_training():
    assert Tokenizer.train("<|end|>" * 50, 300, special_tokens=["<|end|>"]).merges == []


def test_multiple_documents_do_not_merge_across_boundaries():
    assert Tokenizer.train(["a", "b"] * 10, 300).merges == []


def test_save_and_load(tok, tmp_path):
    path = tmp_path / "tok.json"
    tok.save(path)
    loaded = Tokenizer.load(path)
    assert loaded.merges == tok.merges
    assert loaded.special_tokens == tok.special_tokens
    assert loaded.encode(CORPUS) == tok.encode(CORPUS)


def test_decode_partial_character():
    ids = Tokenizer().encode("é")
    assert Tokenizer().decode(ids[:1]) == "\ufffd"
    with pytest.raises(UnicodeDecodeError):
        Tokenizer().decode(ids[:1], errors="strict")


def test_invalid_arguments(tok):
    with pytest.raises(ValueError):
        Tokenizer.train("abc", 255)
    with pytest.raises(ValueError):
        Tokenizer([(256, 97)])
    with pytest.raises(ValueError):
        Tokenizer(special_tokens=["x", "x"])
    for bad in (-1, tok.vocab_size):
        with pytest.raises(ValueError):
            tok.decode([bad])
