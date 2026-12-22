"""Byte-level BPE tokenizer (the GPT family's algorithm), standard library only.

    tok = Tokenizer.train(text, vocab_size=1000, special_tokens=["<|end|>"])
    ids = tok.encode("hello world")
    assert tok.decode(ids) == "hello world"
    tok.save("tok.json"); tok = Tokenizer.load("tok.json")

Token ids are laid out as: 0-255 raw bytes, then learned merges in the order
they were learned, then special tokens. Because every byte is a token, any text
can be encoded, whether or not it resembles the training data.
"""

import argparse
import heapq
import json
import re
import sys
from collections import Counter, defaultdict

# Text is cut into chunks first, and merges never cross a chunk boundary. A word
# keeps its leading space, so " the" can become one token. Every character
# matches some branch, so joining the chunks always gives back the input.
SPLIT_PATTERN = (
    r"'(?:[sdmt]|ll|ve|re)"  # English contractions
    r"| ?[^\W\d_]+"          # letters
    r"| ?\d{1,3}"            # digits, at most three at a time
    r"| ?(?:[^\s\w]|_)+"     # punctuation and symbols
    r"|\s+(?!\S)"            # whitespace, leaving one space for the next word
    r"|\s+"
)

FORMAT = "byte-bpe-v1"
CACHE_LIMIT = 100_000


def _merge(ids, pair, new_id):
    """Replace each non-overlapping occurrence of `pair`, left to right."""
    out = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def _special_regex(tokens):
    # Longest first, so a token that is a prefix of another doesn't shadow it.
    ordered = sorted(tokens, key=len, reverse=True)
    return re.compile("(" + "|".join(map(re.escape, ordered)) + ")")


class Tokenizer:
    def __init__(self, merges=(), special_tokens=(), pattern=SPLIT_PATTERN):
        """`merges` is a list of (left_id, right_id) pairs in learned order."""
        self.merges = [tuple(pair) for pair in merges]
        self.pattern = pattern
        self._split = re.compile(pattern)
        self._ranks = {pair: 256 + i for i, pair in enumerate(self.merges)}

        self.vocab = {i: bytes([i]) for i in range(256)}
        for i, (left, right) in enumerate(self.merges):
            self.vocab[256 + i] = self.vocab[left] + self.vocab[right]

        self.special_tokens = {}
        for token in special_tokens:
            if not token or token in self.special_tokens:
                raise ValueError(f"empty or duplicate special token: {token!r}")
            self.special_tokens[token] = len(self.vocab)
            self.vocab[len(self.vocab)] = token.encode("utf-8")
        self._special_split = (
            _special_regex(self.special_tokens) if self.special_tokens else None
        )
        self._cache = {}

    @property
    def vocab_size(self):
        return len(self.vocab)

    # --- training ---------------------------------------------------------

    @classmethod
    def train(cls, texts, vocab_size, special_tokens=(), min_frequency=2,
              pattern=SPLIT_PATTERN):
        """Learn merges from a string or an iterable of strings.

        `vocab_size` counts the 256 bytes and the special tokens. The result can
        be smaller if no remaining pair occurs `min_frequency` times.
        """
        special_tokens = list(special_tokens)
        num_merges = vocab_size - 256 - len(special_tokens)
        if num_merges < 0:
            raise ValueError(
                f"vocab_size must be at least {256 + len(special_tokens)}"
            )
        if isinstance(texts, str):
            texts = [texts]

        # Work on distinct chunks weighted by frequency, not on the raw text.
        split = re.compile(pattern)
        special_split = _special_regex(special_tokens) if special_tokens else None
        chunk_counts = Counter()
        for text in texts:
            parts = special_split.split(text)[::2] if special_split else [text]
            for part in parts:
                chunk_counts.update(m.group() for m in split.finditer(part))
        words = [list(chunk.encode("utf-8")) for chunk in chunk_counts]
        freqs = list(chunk_counts.values())

        pair_counts = Counter()
        pair_words = defaultdict(set)  # pair -> words that may contain it
        for w, ids in enumerate(words):
            for pair in zip(ids, ids[1:]):
                pair_counts[pair] += freqs[w]
                pair_words[pair].add(w)

        # Highest count first, ties to the lowest ids, so training is
        # deterministic. Outdated heap entries are corrected when popped.
        heap = [(-count, pair) for pair, count in pair_counts.items()]
        heapq.heapify(heap)

        merges = []
        while heap and len(merges) < num_merges:
            neg_count, pair = heapq.heappop(heap)
            count = pair_counts[pair]
            if count != -neg_count:
                if count > 0:
                    heapq.heappush(heap, (-count, pair))
                continue
            if count < max(min_frequency, 1):
                break

            new_id = 256 + len(merges)
            merges.append(pair)
            increased = set()
            for w in pair_words.pop(pair):
                old = words[w]
                new = _merge(old, pair, new_id)
                if len(new) == len(old):
                    continue
                for p in zip(old, old[1:]):
                    pair_counts[p] -= freqs[w]
                for p in zip(new, new[1:]):
                    pair_counts[p] += freqs[w]
                    if new_id in p:
                        pair_words[p].add(w)
                        increased.add(p)
                words[w] = new
            # Only pairs containing the new token can have gained occurrences.
            for p in increased:
                heapq.heappush(heap, (-pair_counts[p], p))

        return cls(merges, special_tokens, pattern)

    # --- encoding and decoding --------------------------------------------

    def encode(self, text, allow_special=False):
        """Convert text to a list of token ids.

        Special tokens written in `text` are encoded as ordinary characters
        unless `allow_special` is true. Leave it off for untrusted input, so
        users can't inject control tokens.
        """
        if not allow_special or self._special_split is None:
            return self._encode_ordinary(text)
        ids = []
        for i, part in enumerate(self._special_split.split(text)):
            if i % 2:  # odd positions are the captured separators
                ids.append(self.special_tokens[part])
            else:
                ids.extend(self._encode_ordinary(part))
        return ids

    def _encode_ordinary(self, text):
        ids = []
        for match in self._split.finditer(text):
            chunk = match.group()
            cached = self._cache.get(chunk)
            if cached is None:
                cached = self._encode_chunk(chunk.encode("utf-8"))
                if len(self._cache) < CACHE_LIMIT:
                    self._cache[chunk] = cached
            ids.extend(cached)
        return ids

    def _encode_chunk(self, data):
        # Apply merges in the order they were learned.
        ids = list(data)
        while len(ids) > 1:
            pair = min(
                zip(ids, ids[1:]),
                key=lambda p: self._ranks.get(p, float("inf")),
            )
            if pair not in self._ranks:
                break
            ids = _merge(ids, pair, self._ranks[pair])
        return ids

    def decode_bytes(self, ids):
        try:
            return b"".join([self.vocab[i] for i in ids])
        except KeyError as e:
            raise ValueError(f"unknown token id: {e.args[0]!r}") from None

    def decode(self, ids, errors="replace"):
        """Convert token ids to text.

        One character can span several tokens, so a slice of a token sequence
        may not be valid UTF-8. By default such bytes become U+FFFD; use
        `decode_bytes` for the exact bytes.
        """
        return self.decode_bytes(ids).decode("utf-8", errors=errors)

    # --- persistence ------------------------------------------------------

    def save(self, path):
        data = {
            "format": FORMAT,
            "pattern": self.pattern,
            "special_tokens": list(self.special_tokens),
            "merges": self.merges,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or data.get("format") != FORMAT:
            raise ValueError(f"{path} is not a {FORMAT} tokenizer file")
        return cls(data["merges"], data["special_tokens"], data["pattern"])


def _read_text(path):
    with open(path, encoding="utf-8", newline="") as f:  # keep \r\n as is
        return f.read()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Byte-level BPE tokenizer")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("train", help="learn a vocabulary from text files")
    p.add_argument("files", nargs="+")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--vocab-size", type=int, default=4096)
    p.add_argument("--special", action="append", default=[], metavar="TOKEN")

    p = commands.add_parser("encode", help="text on stdin to ids on stdout")
    p.add_argument("model")
    p.add_argument("--allow-special", action="store_true")

    p = commands.add_parser("decode", help="ids on stdin to text on stdout")
    p.add_argument("model")

    args = parser.parse_args(argv)
    if args.command == "train":
        tok = Tokenizer.train(
            map(_read_text, args.files), args.vocab_size, args.special
        )
        tok.save(args.output)
        print(f"saved {tok.vocab_size} tokens to {args.output}", file=sys.stderr)
    elif args.command == "encode":
        text = sys.stdin.buffer.read().decode("utf-8")
        print(*Tokenizer.load(args.model).encode(text, args.allow_special))
    else:
        ids = map(int, sys.stdin.read().split())
        sys.stdout.buffer.write(Tokenizer.load(args.model).decode_bytes(ids))


if __name__ == "__main__":
    main()
