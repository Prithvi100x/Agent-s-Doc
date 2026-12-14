import pytest

from bqueue import QueueEmpty, QueueFull, RingQueue


def test_fifo_order():
    q = RingQueue()
    for x in "abc":
        q.push(x)
    assert [q.pop(), q.pop()] == ["a", "b"]


def test_full():
    q = RingQueue(capacity=2)
    q.push(1)
    q.push(2)
    assert q.is_full()
    with pytest.raises(QueueFull):
        q.push(3)


def test_default_capacity():
    q = RingQueue()
    for i in range(4):
        q.push(i)
    assert q.is_full()


def test_empty():
    q = RingQueue()
    with pytest.raises(QueueEmpty):
        q.pop()
    with pytest.raises(QueueEmpty):
        q.peek()


def test_wraparound():
    q = RingQueue(capacity=3)
    for i in range(3):
        q.push(i)
    q.pop()
    q.push(3)
    assert q.to_list() == [1, 2, 3]
    assert q.peek() == 1
