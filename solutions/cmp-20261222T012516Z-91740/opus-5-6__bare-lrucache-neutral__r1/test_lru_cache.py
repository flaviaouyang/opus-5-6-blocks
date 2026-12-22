import unittest

from lru_cache import LRUCache


class LRUCacheTest(unittest.TestCase):
    def setUp(self):
        self.cache = LRUCache(2)
        self.cache.put("a", 1)
        self.cache.put("b", 2)

    def test_evicts_oldest(self):
        self.cache.put("c", 3)
        self.assertEqual(list(self.cache), ["b", "c"])

    def test_get_refreshes_recency(self):
        self.assertEqual(self.cache.get("a"), 1)
        self.cache.put("c", 3)
        self.assertEqual(list(self.cache), ["a", "c"])

    def test_update_refreshes_recency_without_evicting(self):
        self.cache.put("a", 10)
        self.assertEqual(len(self.cache), 2)
        self.cache.put("c", 3)
        self.assertEqual(list(self.cache), ["a", "c"])
        self.assertEqual(self.cache["a"], 10)

    def test_contains_does_not_refresh_recency(self):
        self.assertIn("a", self.cache)
        self.cache.put("c", 3)
        self.assertNotIn("a", self.cache)

    def test_missing_key(self):
        self.assertIsNone(self.cache.get("x"))
        self.assertEqual(self.cache.get("x", 0), 0)
        with self.assertRaises(KeyError):
            self.cache["x"]

    def test_stored_none_is_not_a_miss(self):
        self.cache.put("a", None)
        self.assertIsNone(self.cache.get("a", "default"))

    def test_delete_and_clear(self):
        del self.cache["a"]
        self.assertEqual(list(self.cache), ["b"])
        with self.assertRaises(KeyError):
            del self.cache["a"]
        self.cache.clear()
        self.assertEqual(len(self.cache), 0)

    def test_capacity_one(self):
        cache = LRUCache(1)
        cache.put("a", 1)
        cache.put("b", 2)
        self.assertEqual(list(cache), ["b"])

    def test_rejects_invalid_capacity(self):
        for capacity in (0, -1):
            with self.assertRaises(ValueError):
                LRUCache(capacity)


if __name__ == "__main__":
    unittest.main()
