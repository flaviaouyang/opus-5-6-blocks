"""LRU cache keyed by token sequences, with longest-stored-prefix lookup."""

from collections import OrderedDict

__all__ = ["PrefixCache"]


class _Node:
    """Trie node. ``key`` is the full stored key, or None if none ends here."""

    __slots__ = ("children", "key", "value")

    def __init__(self):
        self.children = {}
        self.key = None
        self.value = None


class PrefixCache:
    """Maps token sequences to values, keeping at most ``capacity`` keys.

    Keys live in a trie, so both operations take time linear in the number of
    tokens, regardless of how many keys are stored. Tokens must be hashable.
    Not thread-safe.
    """

    def __init__(self, capacity):
        self.capacity = capacity
        self._root = _Node()
        self._lru = OrderedDict()  # node -> None, least recently used first

    def put(self, tokens, value):
        """Store ``value`` under ``tuple(tokens)`` as the most recently used key."""
        key = tuple(tokens)
        if not key:
            raise ValueError("tokens must not be empty")
        hash(key)  # reject unhashable tokens before touching the trie

        node = self._root
        for token in key:
            child = node.children.get(token)
            if child is None:
                child = node.children[token] = _Node()
            node = child
        node.key = key
        node.value = value
        self._lru[node] = None
        self._lru.move_to_end(node)

        if len(self._lru) > self.capacity:
            self._evict()

    def get_longest(self, tokens):
        """Return ``(length, value)`` for the longest stored prefix of ``tokens``.

        The matched key becomes the most recently used. Returns ``(0, None)``
        when no stored key is a prefix.
        """
        best = None
        node = self._root
        for token in tokens:
            node = node.children.get(token)
            if node is None:
                break
            if node.key is not None:
                best = node
        if best is None:
            return 0, None
        self._lru.move_to_end(best)
        return len(best.key), best.value

    def _evict(self):
        """Drop the least recently used key and any trie branch only it used."""
        victim, _ = self._lru.popitem(last=False)
        key = victim.key
        victim.key = victim.value = None
        if victim.children:
            return  # still an interior node of longer keys

        # Cut just below the deepest ancestor that something else still needs.
        node = cut_parent = self._root
        cut_token = key[0]
        for token in key:
            if node.key is not None or len(node.children) > 1:
                cut_parent, cut_token = node, token
            node = node.children[token]
        del cut_parent.children[cut_token]
