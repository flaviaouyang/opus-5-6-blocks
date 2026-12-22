"""LRU cache keyed by token sequences, with longest-stored-prefix lookup."""

from collections import OrderedDict


class _Node:
    """Trie node; `key` is the stored key ending here, or None."""

    __slots__ = ("children", "key")

    def __init__(self):
        self.children = {}
        self.key = None


class PrefixCache:
    """Maps token sequences to values, holding at most `capacity` keys.

    A trie over the tokens finds the longest stored prefix in one pass over
    the query, so lookup cost does not depend on the number of stored keys.

    Values are stored and returned by reference, never copied. Not thread-safe.
    """

    def __init__(self, capacity):
        if capacity < 0:
            raise ValueError("capacity must be non-negative")
        self.capacity = capacity
        self._entries = OrderedDict()  # key -> value, least recently used first
        self._root = _Node()

    def put(self, tokens, value):
        """Store `value` under `tokens` as the most recently used key."""
        key = tuple(tokens)
        if not key:
            raise ValueError("tokens must not be empty")

        # This hashes the whole key, so an unhashable token raises here,
        # before the trie has been modified.
        is_new = key not in self._entries
        self._entries[key] = value
        self._entries.move_to_end(key)
        if not is_new:
            return

        node = self._root
        for token in key:
            child = node.children.get(token)
            if child is None:
                child = node.children[token] = _Node()
            node = child
        node.key = key

        if len(self._entries) > self.capacity:
            evicted, _ = self._entries.popitem(last=False)
            self._remove_from_trie(evicted)

    def get_longest(self, tokens):
        """Return `(len(k), value)` for the longest stored prefix `k` of `tokens`.

        The matched key becomes the most recently used. Returns `(0, None)`
        when no stored key is a prefix of `tokens`.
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
        self._entries.move_to_end(best)
        return len(best), self._entries[best]

    def _remove_from_trie(self, key):
        # Find the last edge on the path above which the trie is still needed
        # (by another key or another branch); everything below it is only
        # there for `key`.
        node = cut_node = self._root
        cut_token = key[0]
        for token in key:
            if node.key is not None or len(node.children) > 1:
                cut_node, cut_token = node, token
            node = node.children[token]

        node.key = None
        if not node.children:  # otherwise longer keys still pass through here
            del cut_node.children[cut_token]
