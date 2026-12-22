import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from tokenizer import SPLIT, Tokenizer, _merge

CORPUS = (
    "The quick brown fox jumps over the lazy dog. The dog doesn't mind; "
    "the fox's jumping is quicker than the dog's barking.\n\n"
    "Numbers: 123 1234 12345. Café, naïve, 日本語, 🎉🎉 aaaaaaa aaaa banana\n"
) * 3


def naive_train(text, num_merges, min_frequency=2):
    """Textbook BPE that recounts everything each step; reference for train()."""
    words = Counter(SPLIT.findall(text))
    words = [(list(w.encode()), n) for w, n in words.items()]
    merges = []
    while len(merges) < num_merges:
        counts = Counter()
        for ids, n in words:
            for pair in zip(ids, ids[1:]):
                counts[pair] += n
        if not counts:
            break
        pair = min(counts, key=lambda p: (-counts[p], p))
        if counts[pair] < min_frequency:
            break
        words = [(_merge(ids, pair, 256 + len(merges)), n) for ids, n in words]
        merges.append(pair)
    return merges


class TokenizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = Tokenizer.train(CORPUS, 400, ["<|end|>", "<|end|>x"])

    def test_round_trip(self):
        cases = ["", " ", "a", "  two  spaces ", "tabs\t\r\n\n x", "snake_case __x__",
                 "x² ½ ٣", "e\u0301 🎉👩‍👩‍👧 日本語", "\x00\x1c\u2028", "<|end|>", CORPUS]
        for text in cases:
            with self.subTest(text=text[:20]):
                self.assertEqual(self.tok.decode(self.tok.encode(text)), text)

    def test_round_trip_random_unicode(self):
        rng = random.Random(0)
        for _ in range(500):
            points = (rng.choice([rng.randrange(128), rng.randrange(0xD800),
                                  rng.randrange(0xE000, 0x110000)]) for _ in range(30))
            text = "".join(map(chr, points))
            self.assertEqual(self.tok.decode(self.tok.encode(text)), text)

    def test_training_matches_naive_reference(self):
        rng = random.Random(1)
        corpora = [CORPUS] + [
            "".join(rng.choice("aab ") for _ in range(400)) for _ in range(30)
        ]
        for text in corpora:
            tok = Tokenizer.train(text, 256 + 80)
            self.assertEqual(list(tok.merges), naive_train(text, 80))

    def test_compresses(self):
        self.assertLess(len(self.tok.encode(CORPUS)), len(CORPUS.encode()) / 2)

    def test_special_tokens(self):
        end, end_x = self.tok.special_tokens["<|end|>"], self.tok.special_tokens["<|end|>x"]
        self.assertNotIn(end, self.tok.encode("a<|end|>"))
        self.assertEqual(self.tok.encode("a<|end|><|end|>x", allow_special=True),
                         [ord("a"), end, end_x])
        self.assertEqual(self.tok.decode([end]), "<|end|>")

    def test_special_tokens_excluded_from_training(self):
        tok = Tokenizer.train("<|end|>" * 50, 300, ["<|end|>"])
        self.assertEqual(tok.merges, {})

    def test_save_load(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "tok.json"
            self.tok.save(path)
            loaded = Tokenizer.load(path)
        self.assertEqual(loaded.merges, self.tok.merges)
        self.assertEqual(loaded.special_tokens, self.tok.special_tokens)
        self.assertEqual(loaded.encode(CORPUS), self.tok.encode(CORPUS))

    def test_decode_partial_character(self):
        self.assertEqual(Tokenizer().decode("é".encode()[:1]), "\ufffd")

    def test_errors(self):
        for bad in ([-1], [self.tok.vocab_size]):
            with self.assertRaises(ValueError):
                self.tok.decode(bad)
        with self.assertRaises(ValueError):
            Tokenizer.train("abc", 255)
        with self.assertRaises(ValueError):
            Tokenizer(special_tokens=["a", "a"])
        with self.assertRaises(ValueError):
            Tokenizer(merges=[(300, 1)])


if __name__ == "__main__":
    unittest.main()
