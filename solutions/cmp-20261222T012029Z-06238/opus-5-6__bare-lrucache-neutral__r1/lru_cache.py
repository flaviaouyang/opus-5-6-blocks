"""A fixed-capacity cache that evicts the least recently used entry."""

from collections import OrderedDict


class LRUCache[K, V]:
    """LRU cache with O(1) get and put.

    Reading a key with `get` or writing it with `put` makes it the most
    recently used. Checking membership with `in` does not affect the order.

    Not thread-safe: guard it with a lock if threads share an instance.
    """

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be at least 1, got {capacity}")
        self.capacity = capacity
        self._items: OrderedDict[K, V] = OrderedDict()  # oldest first

    def get[D](self, key: K, default: D = None) -> V | D:
        """Return the value for `key`, or `default` if it isn't cached."""
        if key not in self._items:
            return default
        self._items.move_to_end(key)
        return self._items[key]

    def put(self, key: K, value: V) -> None:
        """Insert or update `key`, evicting the oldest entry if over capacity."""
        self._items[key] = value
        self._items.move_to_end(key)
        if len(self._items) > self.capacity:
            self._items.popitem(last=False)

    def __contains__(self, key: object) -> bool:
        return key in self._items

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return f"LRUCache(capacity={self.capacity}, items={dict(self._items)!r})"
