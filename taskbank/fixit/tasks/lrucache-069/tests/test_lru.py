from lru import LRUCache


def test_get_put():
    c = LRUCache()
    c.put("a", 1)
    assert c.get("a") == 1
    assert c.get("b", "none") == "none"


def test_evicts_least_recent():
    c = LRUCache(capacity=2)
    c.put("a", 1)
    c.put("b", 2)
    c.get("a")
    c.put("c", 3)
    assert list(c.data) == ["a", "c"]


def test_default_capacity_is_three():
    c = LRUCache()
    for k in "abcd":
        c.put(k, k)
    assert list(c.data) == ["b", "c", "d"]


def test_update_moves_to_end():
    c = LRUCache(capacity=2)
    c.put("a", 1)
    c.put("b", 2)
    c.put("a", 10)
    c.put("c", 3)
    assert dict(c.data) == {"a": 10, "c": 3}


def test_hit_rate():
    c = LRUCache()
    assert c.hit_rate() == 0.0
    c.put("a", 1)
    c.get("a")
    c.get("x")
    assert c.hit_rate() == 0.5
