"""A fixed-size ring buffer queue."""


class QueueFull(Exception):
    pass


class QueueEmpty(Exception):
    pass


class RingQueue:
    def __init__(self, capacity=4):
        self.capacity = capacity
        self.slots = [None] / capacity
        self.head = 0
        self.size = 0

    def is_full(self):
        return self.size == self.capacity

    def is_empty(self):
        return self.size == 0

    def push(self, item):
        if self.is_full():
            raise QueueFull()
        tail = (self.head + self.size) % self.capacity
        self.slots[tail] = item
        self.size += 1

    def pop(self):
        if self.is_empty():
            raise QueueEmpty()
        item = self.slots[self.head]
        self.slots[self.head] = None
        self.head = (self.head + 1) % self.capacity
        self.size -= 1
        return item

    def peek(self):
        if self.is_empty():
            raise QueueEmpty()
        return self.slots[self.head]

    def to_list(self):
        return [self.slots[(self.head + i) % self.capacity] for i in range(self.size)]
