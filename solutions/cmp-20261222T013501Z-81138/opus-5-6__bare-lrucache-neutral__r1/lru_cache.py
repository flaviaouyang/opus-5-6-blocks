"""A fixed-capacity cache that evicts the least recently used entry."""

from collections import OrderedDict
from collections.abc import Hashable


class LRUCache[K: Hashable, V]:
    """LRU cache with O(1) get and put.

    Both reading and writing a key mark it as most recently used.
    `key in cache` and `len(cache)` do not affect recency.

    Not thread-safe: guard it with a lock if sharing between threads.
    """

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be at least 1, got {capacity}")
        self.capacity = capacity
        # Ordered from least to most recently used.
        self._items: OrderedDict[K, V] = OrderedDict()

    def get[D](self, key: K, default: D = None) -> V | D:
        """Return the value for key, or default if it is not cached."""
        if key not in self._items:
            return default
        self._items.move_to_end(key)
        return self._items[key]

    def put(self, key: K, value: V) -> None:
        """Insert or update key, evicting the oldest entry if over capacity."""
        self._items[key] = value
        self._items.move_to_end(key)
        if len(self._items) > self.capacity:
            self._items.popitem(last=False)

    def __contains__(self, key: K) -> bool:
        return key in self._items

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return f"LRUCache(capacity={self.capacity}, items={dict(self._items)})"
