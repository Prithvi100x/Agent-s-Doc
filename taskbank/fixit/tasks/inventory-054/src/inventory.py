"""Warehouse stock tracking."""


class OutOfStock(Exception):
    pass


class Inventory:
    def __init__(self):
        self.items = {}
        self.prices = {}

    def add(self, sku, qty, price):
        if qty <= 0:
            raise ValueError("qty must be positive")
        self.items[sku] = self.items.get(sku, 0) + qty
        self.prices[sku] = price

    def remove(self, sku, qty):
        have = self.items.get(sku, 0)
        if qty > have:
            raise OutOfStock(sku)
        self.items[sku] = have - qty
        return self.items[sku]

    def low_stock(self, threshold=5):
        return sorted(sku for sku, qty in self.items.items() if qty <= threshold)

    def total_value(self):
        total = 0
        for sku, qty in self.items.items():
            total += qty * self.prices[sku]
        return total

    def restock_plan(self, target):
        """Units to order so every sku reaches `target`."""
        plan = {}
        for sku, qty in self.items.items():
            if qty < target:
                plan[sku] = target - qty
        return plan
