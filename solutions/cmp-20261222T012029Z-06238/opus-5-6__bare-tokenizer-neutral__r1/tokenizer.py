"""Byte-level BPE tokenizer (GPT-2 style), standard library only.

    tok = Tokenizer.train(texts, vocab_size=1000, special_tokens=["<|end|>"])
    ids = tok.encode("hello world")
    tok.decode(ids)                     # "hello world"
    tok.save("tok.json"); Tokenizer.load("tok.json")

IDs 0-255 are the raw bytes, followed by learned merges, then special tokens.
Because every byte has an ID, any text can be encoded and round-trips exactly.
"""

from __future__ import annotations

import argparse
import heapq
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

Pair = tuple[int, int]

FORMAT_VERSION = 1
CACHE_LIMIT = 50_000

# Splits text into word-like chunks; merges never cross a chunk boundary.
# Approximates GPT-2's pattern without needing the third-party `regex` module.
# The alternatives cover every character, so no input is ever dropped.
SPLIT = re.compile(
    r"'(?:[sdmt]|ll|ve|re)"  # English contractions
    r"| ?[^\W\d_]+"  # letters, with an optional leading space
    r"| ?\d+"  # digits
    r"| ?(?:[^\s\w]|_)+"  # punctuation and symbols
    r"|\s+(?!\S)"  # whitespace, leaving one space for the next word
    r"|\s+"
)


def _merge(ids: Sequence[int], pair: Pair, new_id: int) -> list[int]:
    """Replace each non-overlapping occurrence of `pair`, left to right."""
    out: list[int] = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def _special_pattern(tokens: Iterable[str]) -> re.Pattern[str] | None:
    # Longest first, so a token that is a prefix of another doesn't shadow it.
    ordered = sorted(tokens, key=len, reverse=True)
    return re.compile("(" + "|".join(map(re.escape, ordered)) + ")") if ordered else None


class Tokenizer:
    def __init__(self, merges: Sequence[Pair] = (), special_tokens: Sequence[str] = ()):
        """`merges` are in learned order: merge i produces ID 256 + i."""
        if "" in special_tokens or len(set(special_tokens)) != len(special_tokens):
            raise ValueError("special tokens must be non-empty and unique")

        self.merges: dict[Pair, int] = {}
        self._bytes: list[bytes] = [bytes([b]) for b in range(256)]
        for a, b in merges:
            new_id = len(self._bytes)
            if not (0 <= a < new_id and 0 <= b < new_id):
                raise ValueError(f"merge {(a, b)} refers to an ID not defined yet")
            if (a, b) in self.merges:
                raise ValueError(f"duplicate merge {(a, b)}")
            self.merges[a, b] = new_id
            self._bytes.append(self._bytes[a] + self._bytes[b])

        self.special_tokens: dict[str, int] = {}
        for token in special_tokens:
            self.special_tokens[token] = len(self._bytes)
            self._bytes.append(token.encode("utf-8"))

        self._special_re = _special_pattern(self.special_tokens)
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self._bytes)

    @classmethod
    def train(
        cls,
        texts: str | Iterable[str],
        vocab_size: int,
        special_tokens: Sequence[str] = (),
        min_frequency: int = 2,
    ) -> Tokenizer:
        """Learn merges from `texts`.

        `vocab_size` counts bytes, merges and special tokens. The result may be
        smaller if no remaining pair occurs at least `min_frequency` times.
        """
        num_merges = vocab_size - 256 - len(special_tokens)
        if num_merges < 0:
            raise ValueError(f"vocab_size must be at least {256 + len(special_tokens)}")
        cls((), special_tokens)  # validate special tokens before the slow part

        special_re = _special_pattern(special_tokens)
        chunk_counts: Counter[str] = Counter()
        for text in [texts] if isinstance(texts, str) else texts:
            # split() puts captured special tokens at odd indexes; skip those.
            for part in special_re.split(text)[::2] if special_re else [text]:
                chunk_counts.update(SPLIT.findall(part))

        words = [list(chunk.encode("utf-8")) for chunk in chunk_counts]
        freqs = list(chunk_counts.values())

        pair_counts: Counter[Pair] = Counter()
        pair_words: defaultdict[Pair, set[int]] = defaultdict(set)
        for w, ids in enumerate(words):
            for pair in zip(ids, ids[1:]):
                pair_counts[pair] += freqs[w]
                pair_words[pair].add(w)

        # Lazy max-heap. Once pushed, a pair's count can only fall (new pairs
        # always contain the newest ID), so an outdated entry is re-queued with
        # its true count when popped. Ties go to the smaller pair, which keeps
        # training deterministic.
        heap = [(-count, pair) for pair, count in pair_counts.items()]
        heapq.heapify(heap)
        merges: list[Pair] = []

        while heap and len(merges) < num_merges:
            neg_count, pair = heapq.heappop(heap)
            count = pair_counts[pair]
            if count < min_frequency or count <= 0:
                continue
            if count != -neg_count:
                heapq.heappush(heap, (-count, pair))
                continue

            new_id = 256 + len(merges)
            merges.append(pair)
            created: set[Pair] = set()
            for w in pair_words.pop(pair):
                old = words[w]
                new = _merge(old, pair, new_id)
                if len(new) == len(old):
                    continue  # stale index entry: an earlier merge used the pair up
                for p in zip(old, old[1:]):
                    pair_counts[p] -= freqs[w]
                for p in zip(new, new[1:]):
                    pair_counts[p] += freqs[w]
                    if new_id in p:
                        pair_words[p].add(w)
                        created.add(p)
                words[w] = new
            del pair_counts[pair]
            for p in created:
                heapq.heappush(heap, (-pair_counts[p], p))

        return cls(merges, special_tokens)

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        """Convert text to token IDs.

        Special tokens appearing in `text` are treated as ordinary characters
        unless `allow_special` is set. Leave it off for untrusted input, so
        users can't inject control tokens.
        """
        if not allow_special or self._special_re is None:
            return self._encode_ordinary(text)
        ids: list[int] = []
        for i, part in enumerate(self._special_re.split(text)):
            if i % 2:
                ids.append(self.special_tokens[part])
            else:
                ids.extend(self._encode_ordinary(part))
        return ids

    def _encode_ordinary(self, text: str) -> list[int]:
        ids: list[int] = []
        for match in SPLIT.finditer(text):
            chunk = match.group()
            cached = self._cache.get(chunk)
            if cached is None:
                cached = self._encode_chunk(chunk)
                if len(self._cache) >= CACHE_LIMIT:
                    self._cache.clear()
                self._cache[chunk] = cached
            ids.extend(cached)
        return ids

    def _encode_chunk(self, chunk: str) -> list[int]:
        # Apply merges in the order they were learned (lowest ID first).
        ids = list(chunk.encode("utf-8"))
        while len(ids) > 1:
            known = [p for p in set(zip(ids, ids[1:])) if p in self.merges]
            if not known:
                break
            pair = min(known, key=self.merges.__getitem__)
            ids = _merge(ids, pair, self.merges[pair])
        return ids

    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        out = []
        for i in ids:
            if not 0 <= i < len(self._bytes):
                raise ValueError(f"unknown token ID {i}")
            out.append(self._bytes[i])
        return b"".join(out)

    def decode(self, ids: Iterable[int]) -> str:
        """Convert IDs to text. A slice of a longer sequence may cut a character
        in half; such invalid bytes become U+FFFD (see also `decode_bytes`)."""
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        data = {
            "version": FORMAT_VERSION,
            "special_tokens": list(self.special_tokens),
            "merges": list(self.merges),
        }
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Tokenizer:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("version") != FORMAT_VERSION:
            raise ValueError(f"unsupported tokenizer file version: {data.get('version')}")
        return cls([(a, b) for a, b in data["merges"]], data["special_tokens"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Byte-level BPE tokenizer")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("train", help="learn a vocabulary from UTF-8 text files")
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("-o", "--output", type=Path, required=True)
    p.add_argument("--vocab-size", type=int, default=1000)
    p.add_argument("--special", action="append", default=[], metavar="TOKEN")

    p = commands.add_parser("encode", help="text on stdin -> IDs on stdout")
    p.add_argument("model", type=Path)
    p.add_argument("--allow-special", action="store_true")

    p = commands.add_parser("decode", help="IDs on stdin -> text on stdout")
    p.add_argument("model", type=Path)

    args = parser.parse_args()
    # Work in bytes throughout, so newlines are never translated.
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
