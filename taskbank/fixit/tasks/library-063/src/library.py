"""Lending desk."""
from fines import fine


class Library:
    def __init__(self, loan_days=14):
        self.loan_days = loan_days
        self.loans = {}

    def checkout(self, book, member, day):
        if book in self.loans:
            raise ValueError("already on loan")
        self.loans[book] = (member, day + self.loan_days)
        return day + self.loan_days

    def days_late(self, book, today):
        _, due = self.loans[book]
        return max(0, today - due)

    def return_book(self, book, today):
        late = self.days_late(book, today)
        del self.loans[book]
        return fine(late)

    def on_loan_to(self, member):
        return sorted(b for b, (m, _) in self.loans.items() if not m == member)
