from csvlite import column, parse, parse_line, to_dicts


def test_parse_line_simple():
    assert parse_line("a,b,c") == ["a", "b", "c"]


def test_parse_line_quoted_separator():
    assert parse_line('x,"hello, world",z') == ["x", "hello, world", "z"]


def test_parse_line_custom_sep():
    assert parse_line("a;b", sep=";") == ["a", "b"]


def test_parse_skips_blank_lines():
    assert parse("a,b\n\n1,2\n") == [["a", "b"], ["1", "2"]]


def test_to_dicts():
    assert to_dicts("name,age\nann,30\nbob,41") == [
        {"name": "ann", "age": "30"}, {"name": "bob", "age": "41"}]


def test_to_dicts_empty():
    assert to_dicts("") == []


def test_column():
    assert column("id,v\n1,x\n2,y", "v") == ["x", "y"]
