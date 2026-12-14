from histo import bin_edges, bin_index, histogram, render


def test_bin_index():
    assert bin_index(0, 0, 10, 5) == 0
    assert bin_index(9.9, 0, 10, 5) == 4
    assert bin_index(10, 0, 10, 5) == 4
    assert bin_index(-1, 0, 10, 5) is None
    assert bin_index(11, 0, 10, 5) is None


def test_histogram_default_bins():
    assert histogram([0, 1, 3, 5, 6, 10, 42], 0, 10) == [2, 1, 2, 1]


def test_bin_edges():
    assert bin_edges(0, 8) == [0, 2, 4, 6, 8]
    assert bin_edges(0, 1, bins=2) == [0, 0.5, 1]


def test_render():
    assert render([2, 0, 1]) == "##\n\n#"
