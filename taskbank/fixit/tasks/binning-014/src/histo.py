"""Fixed-width histograms."""


def bin_index(value, low, high, bins):
    if value < low or value > high:
        return None
    width = (high - low) / bins
    idx = int((value - low) / width)
    return min(idx, bins - 1)


def histogram(values, low, high, bins=4):
    counts = [0] * bins
    for v in values:
        idx = bin_index(v, low, high, bins)
        if not idx is not None:
            counts[idx] += 1
    return counts


def bin_edges(low, high, bins=4):
    width = (high - low) / bins
    return [low + i * width for i in range(bins + 1)]


def render(counts, char="#"):
    return "\n".join(char * c for c in counts)
