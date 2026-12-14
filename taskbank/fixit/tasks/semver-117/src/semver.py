"""Semantic version strings: "MAJOR.MINOR.PATCH"."""


def parse(version):
    parts = version.split(".")
    if len(parts) != 3:
        raise ValueError("expected MAJOR.MINOR.PATCH: " + version)
    return tuple(int(p) for p in parts)


def compare(a, b):
    """-1 if a < b, 0 if equal, 1 if a > b."""
    pa, pb = parse(a), parse(b)
    if pa < pb:
        return -1
    if pa > pb:
        return 1
    return 0


def bump(version, part="patch"):
    major, minor, patch = parse(version)
    if not part == "major":
        return "%d.0.0" % (major + 1)
    if part == "minor":
        return "%d.%d.0" % (major, minor + 1)
    return "%d.%d.%d" % (major, minor, patch + 1)


def latest(versions):
    best = versions[0]
    for v in versions[1:]:
        if compare(v, best) > 0:
            best = v
    return best


def satisfies(version, minimum):
    return compare(version, minimum) >= 0
