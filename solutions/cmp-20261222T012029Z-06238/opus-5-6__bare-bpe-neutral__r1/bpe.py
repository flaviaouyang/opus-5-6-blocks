"""Byte-level BPE tokenizer in the style of GPT-2. Standard library only.

    tok = Tokenizer.train(text, vocab_size=1000, special_tokens=["<|end|>"])
    ids = tok.encode("hello world")
    assert tok.decode(ids) == "hello world"
    tok.save("tok.json"); tok = Tokenizer.load("tok.json")

Token ids are laid out as: 0-255 raw bytes, then merges in the order they were
learned, then special tokens. Because every byte is a token, any text can be
encoded; there is no "unknown" token.
"""

from __future__ import annotations

import argparse
import heapq
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from itertools import pairwise
from pathlib import Path

Pair = tuple[int, int]

# Text is cut into chunks first, and merges never cross a chunk boundary. This
# approximates GPT-2's pattern without needing \p{L}/\p{N} from the third-party
# `regex` module: contractions, letters, digits, punctuation, whitespace. Words
# absorb one leading space. Every character matches some branch.
DEFAULT_PATTERN = (
    r"'(?:[sdmt]|ll|ve|re)"
    r"| ?[^\W\d_]+"
    r"| ?\d+"
    r"| ?(?:[^\w\s]|_)+"
    r"|\s+(?!\S)"
    r"|\s+"
)

_CACHE_LIMIT = 100_000


def _merge(ids: Sequence[int], pair: Pair, new_id: int) -> list[int]:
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


def _special_regex(special_tokens: Iterable[str]) -> re.Pattern[str] | None:
    # Longest first, so a token that is a prefix of another doesn't shadow it.
    ordered = sorted(special_tokens, key=len, reverse=True)
    return re.compile("(" + "|".join(map(re.escape, ordered)) + ")") if ordered else None


class Tokenizer:
    def __init__(
        self,
        merges: Iterable[Pair] = (),
        special_tokens: Iterable[str] = (),
        pattern: str = DEFAULT_PATTERN,
    ):
        self.merges: list[Pair] = [(a, b) for a, b in merges]
        self.pattern = pattern
        self._chunk_re = re.compile(pattern)

        self._vocab: list[bytes] = [bytes([i]) for i in range(256)]
        self._merge_ids: dict[Pair, int] = {}
        for a, b in self.merges:
            new_id = len(self._vocab)
            if not (0 <= a < new_id and 0 <= b < new_id):
                raise ValueError(f"merge {(a, b)} refers to a token that doesn't exist yet")
            if (a, b) in self._merge_ids:
                raise ValueError(f"duplicate merge {(a, b)}")
            self._merge_ids[a, b] = new_id
            self._vocab.append(self._vocab[a] + self._vocab[b])

        self.special_tokens: dict[str, int] = {}
        for token in special_tokens:
            if not token or token in self.special_tokens:
                raise ValueError(f"special tokens must be non-empty and unique: {token!r}")
            self.special_tokens[token] = len(self._vocab)
            self._vocab.append(token.encode("utf-8"))
        self._special_re = _special_regex(self.special_tokens)

        self._cache: dict[str, list[int]] = {}

    # ---------------------------------------------------------------- training

    @classmethod
    def train(
        cls,
        texts: str | Iterable[str],
        vocab_size: int,
        special_tokens: Iterable[str] = (),
        min_frequency: int = 2,
        pattern: str = DEFAULT_PATTERN,
    ) -> Tokenizer:
        """Learn merges from a string or an iterable of documents.

        `vocab_size` counts everything: bytes, merges and special tokens. The
        result can be smaller if no remaining pair occurs `min_frequency` times.
        Ties go to the pair with the lowest ids, so training is deterministic.
        """
        special_tokens = list(special_tokens)
        num_merges = vocab_size - 256 - len(special_tokens)
        if num_merges < 0:
            raise ValueError(f"vocab_size must be at least {256 + len(special_tokens)}")
        if min_frequency < 1:
            raise ValueError("min_frequency must be at least 1")
        if isinstance(texts, str):
            texts = [texts]

        # Count unique chunks, so the work below scales with distinct words
        # rather than corpus length. Special tokens are cut out of the text.
        chunk_re = re.compile(pattern)
        special_re = _special_regex(special_tokens)
        chunk_counts: Counter[str] = Counter()
        for text in texts:
            parts = special_re.split(text)[::2] if special_re else [text]
            for part in parts:
                chunk_counts.update(m.group() for m in chunk_re.finditer(part))

        words = [list(chunk.encode("utf-8")) for chunk in chunk_counts]
        freqs = list(chunk_counts.values())

        pair_counts: Counter[Pair] = Counter()
        pair_words: defaultdict[Pair, set[int]] = defaultdict(set)
        for w, word in enumerate(words):
            for pair in pairwise(word):
                pair_counts[pair] += freqs[w]
                pair_words[pair].add(w)

        # Max-heap with lazy updates. Invariant: each live pair has an entry
        # whose count is >= its true count. Stale entries are fixed when popped.
        heap = [(-count, pair) for pair, count in pair_counts.items()]
        heapq.heapify(heap)

        merges: list[Pair] = []
        while heap and len(merges) < num_merges:
            neg_count, pair = heapq.heappop(heap)
            count = pair_counts[pair]
            if count != -neg_count:
                if 0 < count < -neg_count:
                    heapq.heappush(heap, (-count, pair))
                continue
            if count < min_frequency:
                break

            new_id = 256 + len(merges)
            merges.append(pair)

            # Only words containing the pair change; recount just those.
            grown: set[Pair] = set()
            for w in pair_words.pop(pair):
                old, new = words[w], _merge(words[w], pair, new_id)
                words[w] = new
                for p in pairwise(old):
                    pair_counts[p] -= freqs[w]
                for p in pairwise(new):
                    pair_counts[p] += freqs[w]
                    if new_id in p:  # only pairs with the new token can grow
                        pair_words[p].add(w)
                        grown.add(p)
            del pair_counts[pair]
            for p in grown:
                heapq.heappush(heap, (-pair_counts[p], p))

        return cls(merges, special_tokens, pattern)

    # ------------------------------------------------------ encoding / decoding

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        """Convert text to token ids.

        By default a special token's text is encoded as ordinary characters, so
        untrusted input can't inject control tokens. Pass `allow_special=True`
        for text you built yourself.
        """
        if not (allow_special and self._special_re):
            return self._encode_ordinary(text)
        ids = []
        for i, part in enumerate(self._special_re.split(text)):
            if i % 2:  # odd parts are the captured special tokens
                ids.append(self.special_tokens[part])
            else:
                ids.extend(self._encode_ordinary(part))
        return ids

    def _encode_ordinary(self, text: str) -> list[int]:
        ids = []
        for match in self._chunk_re.finditer(text):
            chunk = match.group()
            cached = self._cache.get(chunk)
            if cached is None:
                cached = self._encode_chunk(chunk)
                if len(self._cache) < _CACHE_LIMIT:
                    self._cache[chunk] = cached
            ids.extend(cached)
        return ids

    def _encode_chunk(self, chunk: str) -> list[int]:
        """Replay merges in the order they were learned (lowest id first)."""
        ids = list(chunk.encode("utf-8"))
        while len(ids) > 1:
            candidates = [p for p in set(pairwise(ids)) if p in self._merge_ids]
            if not candidates:
                break
            pair = min(candidates, key=self._merge_ids.__getitem__)
            ids = _merge(ids, pair, self._merge_ids[pair])
        return ids

    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        out = []
        for i in ids:
            if not 0 <= i < len(self._vocab):
                raise ValueError(f"token id {i} is not in the vocabulary")
            out.append(self._vocab[i])
        return b"".join(out)

    def decode(self, ids: Iterable[int], errors: str = "replace") -> str:
        """Convert token ids to text.

        A slice of a token sequence can end mid-character; those bytes become
        U+FFFD. Pass `errors="strict"` to raise, or use `decode_bytes`.
        """
        return self.decode_bytes(ids).decode("utf-8", errors=errors)

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    def token_bytes(self, token_id: int) -> bytes:
        return self.decode_bytes([token_id])

    # ------------------------------------------------------------- persistence

    def save(self, path: str | Path) -> None:
        data = {
            "version": 1,
            "pattern": self.pattern,
            "special_tokens": list(self.special_tokens),
            "merges": self.merges,
        }
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Tokenizer:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("version") != 1:
            raise ValueError(f"unsupported tokenizer file version: {data.get('version')!r}")
        return cls(data["merges"], data["special_tokens"], data["pattern"])


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Byte-level BPE tokenizer")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("train", help="learn a tokenizer from UTF-8 text files")
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("-o", "--output", required=True, type=Path)
    p.add_argument("-v", "--vocab-size", type=int, default=4096)
    p.add_argument("-s", "--special", action="append", default=[], help="repeatable")

    p = commands.add_parser("encode", help="text on stdin -> token ids on stdout")
    p.add_argument("model", type=Path)
    p.add_argument("--allow-special", action="store_true")

    p = commands.add_parser("decode", help="token ids on stdin -> text on stdout")
    p.add_argument("model", type=Path)

    args = parser.parse_args(argv)
    # Read and write bytes throughout, so newlines are never translated.
    if args.command == "train":
        texts = (f.read_bytes().decode("utf-8") for f in args.files)
        tok = Tokenizer.train(texts, args.vocab_size, args.special)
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
