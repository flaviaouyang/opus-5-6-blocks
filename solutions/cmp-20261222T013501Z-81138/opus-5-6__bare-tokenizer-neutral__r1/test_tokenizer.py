import os
import random
import re
import tempfile
import unittest
from collections import Counter

from tokenizer import SPLIT_PATTERN, Tokenizer, _merge

CORPUS = (
    "The quick brown fox jumps over the lazy dog. The dog doesn't mind; "
    "the fox's jumping there and then, over and over.\n"
    "def f(x_1):\n    return x_1 + 12345\n\n"
    "Zażółć gęślą jaźń. 日本語のテキスト。 aaaaaaa banana bananas 🙂🙂\n"
) * 5


def naive_merges(text, num_merges):
    """Textbook BPE that recounts everything each step, as a reference."""
    words = [list(c.encode()) for c in re.findall(SPLIT_PATTERN, text)]
    merges = []
    while len(merges) < num_merges:
        counts = Counter(p for w in words for p in zip(w, w[1:]))
        if not counts:
            break
        pair = min(counts, key=lambda p: (-counts[p], p))
        if counts[pair] < 2:
            break
        words = [_merge(w, pair, 256 + len(merges)) for w in words]
        merges.append(pair)
    return merges


class TokenizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = Tokenizer.train(CORPUS, 400, ["<|end|>", "<|end|>x"])

    def test_known_example(self):
        tok = Tokenizer.train("aaabdaaabac", 259)
        self.assertEqual(tok.merges, [(97, 97), (97, 98), (256, 257)])
        self.assertEqual(tok.encode("aaabdaaabac"), [258, 100, 258, 97, 99])

    def test_training_matches_naive_reference(self):
        self.assertEqual(
            Tokenizer.train(CORPUS, 1000).merges, naive_merges(CORPUS, 744)
        )
        rng = random.Random(0)
        for _ in range(100):
            text = "".join(rng.choices("aab c", k=rng.randrange(200)))
            self.assertEqual(
                Tokenizer.train(text, 300).merges, naive_merges(text, 44)
            )

    def test_round_trip(self):
        samples = ["", " ", "\r\n\t  x  \n", "naïve café", "👩‍👩‍👧 हिन्दी", "\x00_½²", CORPUS]
        rng = random.Random(1)
        for _ in range(300):
            points = (rng.randrange(0x110000) for _ in range(30))
            samples.append(
                "".join(chr(p) for p in points if not 0xD800 <= p < 0xE000)
            )
        for text in samples:
            self.assertEqual(self.tok.decode(self.tok.encode(text)), text)

    def test_split_covers_every_character(self):
        text = "".join(map(chr, range(0x110000)))
        self.assertEqual("".join(re.findall(SPLIT_PATTERN, text)), text)

    def test_compresses(self):
        self.assertLess(len(self.tok.encode(CORPUS)), len(CORPUS.encode()) / 2)

    def test_special_tokens(self):
        end = self.tok.special_tokens["<|end|>"]
        longer = self.tok.special_tokens["<|end|>x"]
        text = "a<|end|>b<|end|>x"
        ids = self.tok.encode(text, allow_special=True)
        self.assertEqual(ids, [97, end, 98, longer])
        self.assertEqual(self.tok.decode(ids), text)
        plain = self.tok.encode(text)
        self.assertFalse({end, longer} & set(plain))
        self.assertEqual(self.tok.decode(plain), text)

    def test_special_tokens_are_not_trained_on(self):
        tok = Tokenizer.train("<|end|>" * 50, 300, ["<|end|>"])
        self.assertEqual(tok.merges, [])

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "tok.json")
            self.tok.save(path)
            loaded = Tokenizer.load(path)
        self.assertEqual(loaded.vocab, self.tok.vocab)
        self.assertEqual(loaded.special_tokens, self.tok.special_tokens)
        self.assertEqual(loaded.encode(CORPUS), self.tok.encode(CORPUS))

    def test_partial_character_and_errors(self):
        self.assertEqual(self.tok.decode([0xF0]), "\ufffd")
        with self.assertRaises(ValueError):
            self.tok.decode([10**6])
        with self.assertRaises(ValueError):
            Tokenizer.train("abc", 100)
        with self.assertRaises(ValueError):
            Tokenizer(special_tokens=["a", "a"])


if __name__ == "__main__":
    unittest.main()
