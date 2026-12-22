import unittest

from lru_cache import LRUCache


class LRUCacheTest(unittest.TestCase):
    def setUp(self):
        self.cache = LRUCache(2)
        self.cache.put("a", 1)
        self.cache.put("b", 2)

    def test_get(self):
        self.assertEqual(self.cache.get("a"), 1)
        self.assertIsNone(self.cache.get("missing"))
        self.assertEqual(self.cache.get("missing", 0), 0)

    def test_evicts_oldest(self):
        self.cache.put("c", 3)
        self.assertNotIn("a", self.cache)
        self.assertIn("b", self.cache)
        self.assertIn("c", self.cache)
        self.assertEqual(len(self.cache), 2)

    def test_get_refreshes(self):
        self.cache.get("a")
        self.cache.put("c", 3)
        self.assertIn("a", self.cache)
        self.assertNotIn("b", self.cache)

    def test_update_refreshes_without_evicting(self):
        self.cache.put("a", 10)
        self.assertEqual(len(self.cache), 2)
        self.cache.put("c", 3)
        self.assertEqual(self.cache.get("a"), 10)
        self.assertNotIn("b", self.cache)

    def test_contains_does_not_refresh(self):
        self.assertIn("a", self.cache)
        self.cache.put("c", 3)
        self.assertNotIn("a", self.cache)

    def test_stored_none_is_not_a_miss(self):
        self.cache.put("a", None)
        self.assertIsNone(self.cache.get("a", "default"))

    def test_capacity_one(self):
        cache = LRUCache(1)
        cache.put("a", 1)
        cache.put("b", 2)
        self.assertNotIn("a", cache)
        self.assertEqual(cache.get("b"), 2)

    def test_rejects_invalid_capacity(self):
        for capacity in (0, -1):
            with self.assertRaises(ValueError):
                LRUCache(capacity)


if __name__ == "__main__":
    unittest.main()
