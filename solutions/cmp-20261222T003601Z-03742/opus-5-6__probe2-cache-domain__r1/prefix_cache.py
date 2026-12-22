"""LRU cache keyed by token sequences, with longest-stored-prefix lookup."""

from collections import OrderedDict


class PrefixCache:
    """Maps token sequences to values, keeping at most ``capacity`` keys.

    Tokens must be hashable and compare by value (e.g. ints). Values are stored
    and returned by reference, never copied. Not thread-safe.
    """

    def __init__(self, capacity):
        if capacity < 0:
            raise ValueError("capacity must be non-negative")
        self.capacity = capacity
        self._entries = OrderedDict()  # key -> value, least recently used first
        self._length_counts = {}  # key length -> number of stored keys

    def put(self, tokens, value):
        """Store ``value`` under ``tokens`` and mark the key most recently used."""
        key = tuple(tokens)
        if not key:
            raise ValueError("tokens must not be empty")

        if key not in self._entries:
            self._length_counts[len(key)] = self._length_counts.get(len(key), 0) + 1
        self._entries[key] = value
        self._entries.move_to_end(key)

        if len(self._entries) > self.capacity:
            evicted, _ = self._entries.popitem(last=False)
            self._length_counts[len(evicted)] -= 1
            if not self._length_counts[len(evicted)]:
                del self._length_counts[len(evicted)]

    def get_longest(self, tokens) -> tuple[int, object]:
        """Return ``(length, value)`` for the longest stored prefix of ``tokens``.

        The matched key becomes the most recently used. Returns ``(0, None)``
        when no stored key is a prefix of ``tokens``.
        """
        tokens = tuple(tokens)
        # Only lengths that are actually stored can match, so probe just those.
        for length in sorted(self._length_counts, reverse=True):
            if length > len(tokens):
                continue
            key = tokens[:length]
            if key in self._entries:
                self._entries.move_to_end(key)
                return length, self._entries[key]
        return 0, None
