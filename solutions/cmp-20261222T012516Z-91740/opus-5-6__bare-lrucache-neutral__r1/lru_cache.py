"""A fixed-capacity cache that evicts the least recently used entry."""

from collections import OrderedDict


class LRUCache[K, V]:
    """Mapping-like cache with O(1) get, put, and delete.

    Reading or writing a key marks it as most recently used. Membership tests
    (`key in cache`) and iteration do not affect recency. Not thread-safe.
    """

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be at least 1, got {capacity}")
        self.capacity = capacity
        # Ordered from least to most recently used.
        self._data: OrderedDict[K, V] = OrderedDict()

    def get[D](self, key: K, default: D | None = None) -> V | D | None:
        """Return the value for key, or default if it is absent."""
        try:
            return self[key]
        except KeyError:
            return default

    def put(self, key: K, value: V) -> None:
        """Insert or update key, evicting the oldest entry if over capacity."""
        self[key] = value

    def clear(self) -> None:
        self._data.clear()

    def __getitem__(self, key: K) -> V:
        value = self._data[key]
        self._data.move_to_end(key)
        return value

    def __setitem__(self, key: K, value: V) -> None:
        self._data[key] = value
        self._data.move_to_end(key)
        if len(self._data) > self.capacity:
            self._data.popitem(last=False)

    def __delitem__(self, key: K) -> None:
        del self._data[key]

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def __len__(self) -> int:
        return len(self._data)

    def __iter__(self):
        """Iterate over keys from least to most recently used."""
        return iter(self._data)

    def __repr__(self) -> str:
        return f"LRUCache(capacity={self.capacity}, items={dict(self._data)!r})"
