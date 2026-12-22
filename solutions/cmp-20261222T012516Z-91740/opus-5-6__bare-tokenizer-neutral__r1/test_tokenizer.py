import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from tokenizer import _CHUNK, Tokenizer, _merge

CORPUS = (
    "The quick brown fox jumps over the lazy dog. The dog sleeps; the fox runs.\n"
    "def tokenize(text):\n    return [t for t in text.split() if t]\n"
    "Numbers: 1234567 and 3.14159. Accents: café, naïve. 日本語のテキスト 🎉🎉\n"
) * 5


def naive_merges(text, num_merges):
    """Textbook BPE: recount every pair from scratch at each step."""
    words = [(list(c.encode()), n) for c, n in Counter(_CHUNK.findall(text)).items()]
    merges = []
    while len(merges) < num_merges:
        counts = Counter()
        for ids, n in words:
            for pair in zip(ids, ids[1:]):
                counts[pair] += n
        if not counts:
            break
        pair = min(counts, key=lambda p: (-counts[p], p))
        if counts[pair] < 2:
            break
        words = [(_merge(ids, pair, 256 + len(merges)), n) for ids, n in words]
        merges.append(pair)
    return merges


class TokenizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = Tokenizer.train(CORPUS, 350, ["<|end|>", "<|end|>x"])

    def test_round_trip(self):
        for text in ["", " ", "a", CORPUS, "  \n\t  x  ", "a_b __c", "x² Ⅷ ½",
                     "👩‍👩‍👧 हिन्दी e\u0301", "\x00\r\n\u2028", "unseen ZQXJ"]:
            with self.subTest(text=text):
                self.assertEqual(self.tok.decode(self.tok.encode(text)), text)

    def test_round_trip_random_unicode(self):
        rng = random.Random(0)
        for _ in range(500):
            points = (rng.choice([rng.randrange(128), rng.randrange(0x110000)])
                      for _ in range(rng.randrange(40)))
            text = "".join(chr(p) for p in points if not 0xD800 <= p < 0xE000)
            self.assertEqual(self.tok.decode(self.tok.encode(text)), text)

    def test_training_matches_naive_bpe(self):
        rng = random.Random(1)
        # A tiny alphabet forces overlapping pairs ("aaa") and many ties.
        texts = ["".join(rng.choices("aab ", k=300)) for _ in range(30)]
        for text in [CORPUS, *texts]:
            self.assertEqual(
                Tokenizer.train(text, 256 + 80).merges, naive_merges(text, 80)
            )

    def test_known_merges(self):
        tok = Tokenizer.train("aaabdaaabac", 256 + 2)
        # "aa" comes first; then "ab" ties with "aa"+"a" and the lower pair wins.
        self.assertEqual(tok.merges, [(97, 97), (97, 98)])
        self.assertEqual(tok.encode("aaab"), [256, 257])

    def test_compresses(self):
        self.assertLess(len(self.tok.encode(CORPUS)), len(CORPUS.encode()) / 2)

    def test_vocab_size(self):
        self.assertEqual(self.tok.vocab_size, 350)
        self.assertEqual(Tokenizer.train("abc", 1000).vocab_size, 256)
        with self.assertRaises(ValueError):
            Tokenizer.train("abc", 256, ["<s>"])

    def test_special_tokens(self):
        end, endx = self.tok.special_tokens.values()
        text = "hi<|end|>the<|end|>x"
        ids = self.tok.encode(text, allow_special=True)
        self.assertEqual((ids.count(end), ids[-1]), (1, endx))
        self.assertEqual(self.tok.decode(ids), text)

        plain = self.tok.encode(text)
        self.assertFalse({end, endx} & set(plain))
        self.assertEqual(self.tok.decode(plain), text)

    def test_special_tokens_not_trained_on(self):
        tok = Tokenizer.train("<s>" * 100, 300, ["<s>"])
        self.assertEqual(tok.merges, [])

    def test_iterable_corpus(self):
        lines = CORPUS.splitlines(keepends=True)
        self.assertGreater(len(Tokenizer.train(iter(lines), 300).merges), 0)

    def test_save_load(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "tok.json"
            self.tok.save(path)
            loaded = Tokenizer.load(path)
        self.assertEqual(loaded.merges, self.tok.merges)
        self.assertEqual(loaded.special_tokens, self.tok.special_tokens)
        self.assertEqual(loaded.encode(CORPUS), self.tok.encode(CORPUS))

    def test_bad_ids(self):
        for bad in (-1, self.tok.vocab_size):
            with self.assertRaises(ValueError):
                self.tok.decode([bad])

    def test_partial_character(self):
        ids = Tokenizer().encode("é")
        self.assertEqual(Tokenizer().decode(ids[:1]), "\ufffd")
        self.assertEqual(Tokenizer().decode_bytes(ids[:1]), b"\xc3")


if __name__ == "__main__":
    unittest.main()
