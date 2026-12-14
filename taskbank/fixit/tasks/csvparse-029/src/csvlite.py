"""A minimal CSV reader that understands double-quoted fields."""


def parse_line(line, sep=","):
    fields, current, quoted = [], "", False
    for ch in line:
        if ch == '"':
            quoted = not quoted
        elif ch == sep and not quoted:
            fields.append(current)
            current = ""
        else:
            current += ch
    fields.append(current)
    return fields


def parse(text, sep=","):
    rows = []
    for line in text.splitlines():
        if not line.strip():
            rows.append(parse_line(line, sep))
    return rows


def to_dicts(text, sep=","):
    rows = parse(text, sep)
    if len(rows) < 1:
        return []
    header = rows[0]
    return [dict(zip(header, row)) for row in rows[1:]]


def column(text, name, sep=","):
    return [row[name] for row in to_dicts(text, sep)]
