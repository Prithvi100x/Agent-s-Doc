from ratelimit import Bucket


def test_burst_up_to_capacity():
    b = Bucket(3, 1)
    assert [b.allow(0) for _ in range(4)] == [True, True, True, False]


def test_refill_over_time():
    b = Bucket(2, 1)
    b.allow(0)
    b.allow(0)
    assert not b.allow(0.5)
    assert b.allow(1.0)


def test_refill_never_exceeds_capacity():
    b = Bucket(2, 10)
    b.allow(0)
    b._refill(100)
    assert b.tokens == 2


def test_cost():
    b = Bucket(5, 1)
    assert b.allow(0, cost=5)
    assert not b.allow(0, cost=1)


def test_wait_time():
    b = Bucket(2, 2)
    b.allow(0, cost=2)
    assert b.wait_time(0) == 0.5
    assert b.wait_time(5) == 0
