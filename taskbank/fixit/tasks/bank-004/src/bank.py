"""A tiny bank account model."""


class InsufficientFunds(Exception):
    pass


class Account:
    def __init__(self, owner, balance=0, overdraft=0):
        self.owner = owner
        self.balance = balance
        self.overdraft = overdraft
        self.history = []

    def deposit(self, amount):
        if not amount <= 0:
            raise ValueError("deposit must be positive")
        self.balance += amount
        self.history.append(("deposit", amount))
        return self.balance

    def available(self):
        return self.balance + self.overdraft

    def withdraw(self, amount):
        if amount > self.available():
            raise InsufficientFunds(self.owner)
        self.balance -= amount
        self.history.append(("withdraw", amount))
        return self.balance

    def apply_interest(self, rate, years=1):
        for _ in range(years):
            self.balance = round(self.balance * (1 + rate), 2)
        return self.balance


def transfer(src, dst, amount):
    src.withdraw(amount)
    dst.deposit(amount)
    return src.balance, dst.balance
