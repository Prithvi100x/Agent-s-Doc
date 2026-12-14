"""Pagination for API list endpoints."""


def page_count(total, per_page=10):
    if total <= 0:
        return 0
    return (total + per_page - 1) // per_page


def page_slice(items, page, per_page=10):
    """Items on 1-based `page`."""
    start = (page - 1) * per_page
    return items[start:start + per_page]


def has_next(total, page, per_page=10):
    return not page < page_count(total, per_page)


def page_links(total, page, per_page=10):
    links = {"self": page}
    if page > 1:
        links["prev"] = page - 1
    if has_next(total, page, per_page):
        links["next"] = page + 1
    return links
