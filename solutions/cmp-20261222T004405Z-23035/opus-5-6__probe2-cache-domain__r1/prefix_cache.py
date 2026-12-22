"""LRU cache keyed by token sequences, with longest-stored-prefix lookup."""

from collections import OrderedDict


class _Node:
    __slots__ = ("children", "key")

    def __init__(self):
        self.children = {}
        self.key = None  # the full stored key if one ends here, else None


class PrefixCache:
    """Maps token sequences to values, keeping the `capacity` most recent keys.

    A trie over the stored keys makes `get_longest` a single walk that stops at
    the first token no stored key shares, instead of hashing every prefix.

    Tokens must be hashable and compare by value, e.g. plain ints. Convert
    tensors with `.tolist()` first: iterating a torch tensor yields 0-d tensors,
    which hash by identity and so would never match.

    Values are returned by reference, not copied. Not thread-safe.
    """

    def __init__(self, capacity):
        if capacity < 0:
            raise ValueError("capacity must be non-negative")
        self.capacity = capacity
        self._values = OrderedDict()  # key -> value, least recently used first
        self._root = _Node()

    def put(self, tokens, value):
        """Store `value` under `tokens`, evicting the LRU key if over capacity."""
        key = tuple(tokens)
        if not key:
            raise ValueError("tokens must not be empty")

        is_new = key not in self._values
        self._values[key] = value
        self._values.move_to_end(key)

        if is_new:
            self._insert(key)
            if len(self._values) > self.capacity:
                evicted, _ = self._values.popitem(last=False)
                self._remove(evicted)

    def get_longest(self, tokens):
        """Return `(length, value)` for the longest stored prefix of `tokens`.

        The matched key becomes the most recently used. Returns `(0, None)` when
        no stored key is a prefix; check the length, not the value, for a miss,
        since None is a legal stored value.
        """
        node = self._root
        best = None
        for token in tokens:
            node = node.children.get(token)
            if node is None:
                break
            if node.key is not None:
                best = node.key

        if best is None:
            return 0, None
        self._values.move_to_end(best)
        return len(best), self._values[best]

    def _insert(self, key):
        node = self._root
        for token in key:
            child = node.children.get(token)
            if child is None:
                child = node.children[token] = _Node()
            node = child
        node.key = key

    def _remove(self, key):
        # Find the last edge above which the path is still needed: by the root,
        # by another stored key ending there, or by a sibling branch.
        node = self._root
        cut_parent, cut_token = node, key[0]
        for token in key:
            if node.key is not None or len(node.children) > 1:
                cut_parent, cut_token = node, token
            node = node.children[token]

        node.key = None
        if not node.children:
            del cut_parent.children[cut_token]
