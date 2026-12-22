"""A trainable byte-level BPE tokenizer. Standard library only.

    tok = Tokenizer.train(corpus, vocab_size=1000, special_tokens=["<|end|>"])
    ids = tok.encode("Hello, world!")
    assert tok.decode(ids) == "Hello, world!"
    tok.save("tokenizer.json")
    tok = Tokenizer.load("tokenizer.json")

Token ids are laid out as: 0-255 raw bytes, then learned merges in the order
they were learned, then special tokens. Because every byte is a token, any
valid Unicode string can be encoded and decoded without loss.
"""

import heapq
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence

Pair = tuple[int, int]

# Text is split into chunks before merging, and merges never cross a chunk
# boundary. Alternatives: letters, up to 3 digits, punctuation (each with an
# optional leading space), then whitespace. A whitespace run leaves its last
# character behind so that a space can attach to the word that follows it.
_CHUNK = re.compile(r" ?[^\W\d_]+| ?\d{1,3}| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")

_FORMAT = "bpe-v1"
_CACHE_SIZE = 65536
_CACHE_MAX_CHUNK = 64


def _merge(ids: Sequence[int], pair: Pair, new_id: int) -> list[int]:
    """Replace each left-to-right occurrence of `pair` in `ids` with `new_id`."""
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


def _learn_merges(texts: Iterable[str], num_merges: int) -> list[Pair]:
    chunk_counts = Counter()
    for text in texts:
        chunk_counts.update(_CHUNK.findall(text))

    words = [list(chunk.encode("utf-8")) for chunk in chunk_counts]
    freqs = list(chunk_counts.values())

    pair_counts = Counter()
    pair_words = defaultdict(set)  # pair -> indices of words that may contain it
    for w, ids in enumerate(words):
        for pair in zip(ids, ids[1:]):
            pair_counts[pair] += freqs[w]
            pair_words[pair].add(w)

    # Max-heap by count, ties broken by lowest pair so training is
    # deterministic. Every count change pushes a new entry; outdated ones are
    # recognised and skipped when popped.
    heap = [(-count, pair) for pair, count in pair_counts.items()]
    heapq.heapify(heap)

    merges = []
    while heap and len(merges) < num_merges:
        neg_count, pair = heapq.heappop(heap)
        if pair_counts[pair] != -neg_count:
            continue
        if -neg_count < 2:
            break  # Nothing left that repeats.

        new_id = 256 + len(merges)
        merges.append(pair)

        changed = set()
        for w in pair_words.pop(pair):
            old = words[w]
            new = _merge(old, pair, new_id)
            if len(new) == len(old):
                continue  # An earlier merge already removed the pair here.
            for p in zip(old, old[1:]):
                pair_counts[p] -= freqs[w]
                changed.add(p)
            for p in zip(new, new[1:]):
                pair_counts[p] += freqs[w]
                pair_words[p].add(w)
                changed.add(p)
            words[w] = new

        for p in changed:
            if pair_counts[p] > 0:
                heapq.heappush(heap, (-pair_counts[p], p))
            else:
                del pair_counts[p]

    return merges


class Tokenizer:
    def __init__(self, merges: Iterable[Pair] = (), special_tokens: Iterable[str] = ()):
        self.merges = [(a, b) for a, b in merges]
        self._ranks = {pair: 256 + i for i, pair in enumerate(self.merges)}
        if len(self._ranks) != len(self.merges):
            raise ValueError("duplicate merge")

        self._bytes = [bytes([b]) for b in range(256)]
        for a, b in self.merges:
            if not (0 <= a < len(self._bytes) and 0 <= b < len(self._bytes)):
                raise ValueError(f"merge {(a, b)} refers to a token not yet defined")
            self._bytes.append(self._bytes[a] + self._bytes[b])

        self.special_tokens: dict[str, int] = {}
        for token in special_tokens:
            if not token or token in self.special_tokens:
                raise ValueError(f"empty or duplicate special token: {token!r}")
            self.special_tokens[token] = len(self._bytes)
            self._bytes.append(token.encode("utf-8"))

        # Longest first, so a token that is a prefix of another can't shadow it.
        by_length = sorted(self.special_tokens, key=len, reverse=True)
        self._special_re = (
            re.compile("(" + "|".join(map(re.escape, by_length)) + ")")
            if by_length
            else None
        )
        self._cache: dict[str, list[int]] = {}

    @classmethod
    def train(
        cls,
        texts: str | Iterable[str],
        vocab_size: int,
        special_tokens: Iterable[str] = (),
    ) -> "Tokenizer":
        """Learn merges from a string or an iterable of strings.

        `vocab_size` includes the 256 bytes and the special tokens. The result
        can be smaller if the corpus runs out of repeated pairs. Special tokens
        in the corpus are treated as document separators and not learned from.
        """
        special_tokens = list(special_tokens)
        num_merges = vocab_size - 256 - len(special_tokens)
        if num_merges < 0:
            raise ValueError(f"vocab_size must be at least {256 + len(special_tokens)}")

        if isinstance(texts, str):
            texts = [texts]
        special_re = cls(special_tokens=special_tokens)._special_re
        if special_re:
            texts = (
                part for text in texts for part in special_re.split(text)[::2]
            )
        return cls(_learn_merges(texts, num_merges), special_tokens)

    @property
    def vocab_size(self) -> int:
        return len(self._bytes)

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        """Convert text to token ids.

        Special tokens appearing in `text` are encoded as ordinary text unless
        `allow_special` is set. Leave it off for untrusted input, so that users
        can't inject control tokens.
        """
        if not (allow_special and self._special_re):
            return self._encode_ordinary(text)
        ids = []
        # Splitting on a capture group puts the special tokens at odd indices.
        for i, part in enumerate(self._special_re.split(text)):
            if i % 2:
                ids.append(self.special_tokens[part])
            else:
                ids.extend(self._encode_ordinary(part))
        return ids

    def _encode_ordinary(self, text: str) -> list[int]:
        ids = []
        for match in _CHUNK.finditer(text):
            chunk = match.group()
            cached = self._cache.get(chunk)
            if cached is None:
                cached = self._encode_chunk(chunk)
                if len(chunk) <= _CACHE_MAX_CHUNK and len(self._cache) < _CACHE_SIZE:
                    self._cache[chunk] = cached
            ids.extend(cached)
        return ids

    def _encode_chunk(self, chunk: str) -> list[int]:
        """Apply merges in the order they were learned until none apply."""
        ids = list(chunk.encode("utf-8"))
        while len(ids) > 1:
            pair = min(
                zip(ids, ids[1:]), key=lambda p: self._ranks.get(p, float("inf"))
            )
            if pair not in self._ranks:
                break
            ids = _merge(ids, pair, self._ranks[pair])
        return ids

    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        out = []
        for i in ids:
            if not 0 <= i < len(self._bytes):
                raise ValueError(f"unknown token id: {i}")
            out.append(self._bytes[i])
        return b"".join(out)

    def decode(self, ids: Iterable[int]) -> str:
        """Convert token ids back to text.

        A partial sequence can end in the middle of a multi-byte character;
        such bytes become U+FFFD. Use `decode_bytes` when streaming.
        """
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def save(self, path) -> None:
        data = {
            "format": _FORMAT,
            "merges": self.merges,
            "special_tokens": list(self.special_tokens),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path) -> "Tokenizer":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("format") != _FORMAT:
            raise ValueError(f"not a {_FORMAT} tokenizer file: {path}")
        return cls(data["merges"], data["special_tokens"])
