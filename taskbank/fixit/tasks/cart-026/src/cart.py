"""Shopping cart with coupons."""


class Cart:
    def __init__(self, max_items=20):
        self.lines = {}
        self.prices = {}
        self.max_items = max_items
        self.coupon = None

    def count(self):
        return sum(self.lines.values())

    def add(self, name, price, qty=1):
        if self.count() + qty > self.max_items:
            raise ValueError("cart full")
        self.lines[name] = self.lines.get(name, 0) + qty
        self.prices[name] = price
        return self.count()

    def remove(self, name, qty=1):
        left = self.lines.get(name, 0) - qty
        if left > 0:
            self.lines[name] = left
        else:
            self.lines.pop(name, None)

    def apply_coupon(self, code):
        if code.startswith("SAVE") and code[4:].isdigit():
            self.coupon = int(code[4:])
            return True
        return False

    def total(self):
        gross = sum(self.prices[n] * q for n, q in self.lines.items())
        if not self.coupon:
            gross = gross - gross * self.coupon / 100
        return round(gross, 2)
