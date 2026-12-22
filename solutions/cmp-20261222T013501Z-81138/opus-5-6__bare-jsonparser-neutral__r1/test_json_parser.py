import json
import random
import unittest

from json_parser import JSONParseError, parse

VALID = [
    "null", "true", "false", "0", "-0", "42", "-17", "3.14", "-0.5", "1e3",
    "1E+3", "25e-2", "-0.0", "123456789012345678901234567890", "1e-400",
    '""', '"hello"', r'"\"\\\/\b\f\n\r\t"', r'"\u00e9\u4e2d"', '"é中😀"',
    r'"\ud83d\ude00"', r'"\ud83d"', r'"\ude00"', r'"\ud83dx"', r'"\ud83d\n"',
    r'"\ud83d\u0041"', r'"\ud83d\ud83d\ude00"', '"\x7f\u2028"',
    "[]", "[ ]", "[1, [2, [3]], {}]", "{}", "{ }", '{"": 0}',
    '{"a": {"b": [1, null]}, "c": "d"}', '{"a": 1, "a": 2}',
    ' \t\r\n{ "a" : [ 1 , 2 ] } \n',
]

INVALID = [
    "", "   ", "nul", "nulll", "True", "NaN", "Infinity", "-Infinity", "undefined",
    "01", "-01", "-", "+1", ".5", "1.", "1.e3", "1e", "1e+", "1.2.3", "0x10",
    "١", "1١", "1 2", "- 1",
    '"', '"abc', '"\\', '"\\"', r'"\x41"', r'"\u12"', r'"\u12g4"', r'"\u+123"',
    r'"\ud83d\u12"', '"a\nb"', '"a\tb"', '"\x00"', "'a'",
    "[", "]", "[1", "[1,", "[1,]", "[,1]", "[1 2]", "[1}", "[1]]",
    "{", "}", '{"a"', '{"a":', '{"a":1', '{"a":1,', '{"a":1,}', '{"a" 1}',
    "{a:1}", "{1:2}", '{"a":1 "b":2}', '{,}', '{"a"::1}',
    "\ufeff1", "\u00a01", "// c\n1", "\x0b1",
]


class ParserTests(unittest.TestCase):
    def test_valid_matches_stdlib(self):
        for text in VALID:
            with self.subTest(text=text):
                # repr distinguishes 1 / 1.0 / True and 0.0 / -0.0
                self.assertEqual(repr(parse(text)), repr(json.loads(text)))

    def test_invalid_is_rejected(self):
        for text in INVALID:
            with self.subTest(text=text), self.assertRaises(JSONParseError):
                parse(text)

    def test_error_position(self):
        cases = [
            ('{\n  "a": 1,\n  "b": ?\n}', 3, 8, "Expected a value, found '?'"),
            ("[1, 2", 1, 6, "Expected ',' or ']', found end of input"),
            ('["abc', 1, 2, "Unterminated string"),
            (r'"ab\q"', 1, 4, "Invalid escape sequence"),
        ]
        for text, line, column, message in cases:
            with self.subTest(text=text), self.assertRaises(JSONParseError) as ctx:
                parse(text)
            error = ctx.exception
            self.assertEqual((error.line, error.column, error.message),
                             (line, column, message))

    def test_depth_limit(self):
        parse("[" * 200 + "]" * 200)
        parse("[" + "[]," * 1000 + "[]]")  # siblings don't count as depth
        for text in ("[" * 201 + "]" * 201, "[" * 100_000, '{"a":' * 100_000):
            with self.assertRaisesRegex(JSONParseError, "Nesting"):
                parse(text)
        with self.assertRaises(JSONParseError):
            parse("[[]]", max_depth=1)

    def test_number_limits(self):
        for text in ("1e400", "-1e400", "1" * 5000):
            with self.subTest(text=text[:10]), self.assertRaises(JSONParseError):
                parse(text)

    def test_non_string_input(self):
        for value in (b"1", None, 1):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse(value)

    def test_mutated_documents_agree_with_stdlib(self):
        rng = random.Random(0)
        seed = r'{"a": [1, -2.5e3, true, null], "b\n": {"c": "\ud83d\ude00"}}'
        alphabet = '{}[]",:\\ \n0123456789.-+eEtrufalsn\x01é'

        def reject_constant(name):
            raise ValueError(name)  # stdlib accepts NaN/Infinity by default

        accepted = 0
        for _ in range(30_000):
            chars = list(seed)
            for _ in range(rng.randint(1, 3)):
                i = rng.randrange(len(chars))
                chars[i:i + rng.randint(0, 2)] = rng.choice(alphabet)
            text = "".join(chars)
            try:
                expected = repr(json.loads(text, parse_constant=reject_constant))
            except ValueError:
                expected = None
            if expected is not None and "inf" in expected:
                continue  # we deliberately reject overflowing floats
            try:
                actual = repr(parse(text))
            except JSONParseError:
                actual = None
            self.assertEqual(actual, expected, text)
            accepted += actual is not None
        self.assertGreater(accepted, 1000)  # both outcomes are exercised


if __name__ == "__main__":
    unittest.main()
