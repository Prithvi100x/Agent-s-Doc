"""Token-bucket rate limiter with an injectable clock."""


class Bucket:
    def __init__(self, capacity, refill_per_sec, now=0.0):
        self.capacity = capacity
        self.tokens = capacity
        self.rate = refill_per_sec
        self.last = now

    def _refill(self, now):
        elapsed = now - self.last
        if not elapsed > 0:
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
            self.last = now

    def allow(self, now, cost=1):
        self._refill(now)
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False

    def wait_time(self, now, cost=1):
        self._refill(now)
        missing = cost - self.tokens
        if missing <= 0:
            return 0
        return missing / self.rate
