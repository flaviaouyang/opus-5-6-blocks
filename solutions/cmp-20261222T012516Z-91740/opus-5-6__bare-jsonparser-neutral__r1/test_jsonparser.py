import json
import random

import pytest

from jsonparser import JSONParseError, parse


@pytest.mark.parametrize("text, expected", [
    ("null", None), ("true", True), ("false", False),
    ("0", 0), ("-0", 0), ("-12", -12), ("1.5", 1.5), ("1e3", 1000.0), ("-2.5E-1", -0.25),
    ('""', ""), ('"héllo 😀"', "héllo 😀"),
    (r'"\"\\\/\b\f\n\r\t"', '"\\/\b\f\n\r\t'),
    (r'"\u00e9"', "é"), (r'"\ud83d\ude00"', "😀"),
    (r'"\ud83d"', "\ud83d"), (r'"\ud83d\ud83d\ude00"', "\ud83d😀"),
    ("[]", []), ("{}", {}), (" [ 1 , [ 2 ] ] \r\n\t", [1, [2]]),
    ('{"a": {"b": [1, null]}, "c": ""}', {"a": {"b": [1, None]}, "c": ""}),
    ('{"a": 1, "a": 2}', {"a": 2}),
    ('"é"'.encode(), "é"),
])
def test_valid(text, expected):
    result = parse(text)
    assert result == expected
    assert type(result) is type(expected)


@pytest.mark.parametrize("text", [
    "", "  ", "nul", "True", "NaN", "Infinity", "-", "+1", "01", "-01", "1.", ".5",
    "1e", "1e+", "0x10", "١", "1 2", "nullx", "[1,]", "[,1]", "[1 2]", "[", "[1", "]",
    "{", '{"a"}', '{"a":}', '{"a":1,}', "{a:1}", "{1:1}", '{"a":1', "'a'",
    '"abc', '"\\', '"\\x"', '"\\u12"', '"\\u12g4"', '"\\ud83d\\u12"', '"\n"', '"\x00"',
    "// c\n1", "\u00a01", "\ufeff1",
])
def test_invalid(text):
    with pytest.raises(JSONParseError):
        parse(text)


def test_error_location():
    with pytest.raises(JSONParseError) as info:
        parse('{\n  "a": 1,\n  "b": ?\n}')
    error = info.value
    assert (error.line, error.column, error.pos) == (3, 8, 19)
    assert str(error) == "Expected a value, found '?' at line 3, column 8"


def test_depth_limit():
    parse("[" * 200 + "]" * 200)
    with pytest.raises(JSONParseError, match="maximum depth"):
        parse("[" * 100_000)
    # The limit is on nesting, not on the total number of containers.
    assert parse("[[], [], []]", max_depth=2) == [[], [], []]


def test_huge_integer():
    with pytest.raises(JSONParseError, match="too many digits"):
        parse("9" * 5000)


def test_wrong_type():
    with pytest.raises(TypeError):
        parse(None)


def _stdlib_parse(text):
    def reject(name):  # the stdlib accepts NaN and Infinity; JSON doesn't
        raise ValueError(name)
    return json.loads(text, parse_constant=reject)


def _outcome(parser, text):
    try:
        return repr(parser(text))
    except ValueError:
        return "invalid"


def test_matches_stdlib_on_mutated_documents():
    rng = random.Random(0)
    seed = r'{"a": [1, -2.5e+3, true, null, "x\n\ud83d\ude00"], "b": {"c": [], "d": false}}'
    alphabet = '{}[]",:\\/ \n\t0123456789+-.eEuntrfalsd\x01é'
    for _ in range(20_000):
        chars = list(seed)
        for _ in range(rng.randint(1, 3)):
            i = rng.randrange(len(chars))
            chars[i : i + rng.randint(0, 1)] = rng.choice(["", rng.choice(alphabet)])
        text = "".join(chars)
        assert _outcome(parse, text) == _outcome(_stdlib_parse, text), text
