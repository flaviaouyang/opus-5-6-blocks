import json
import random
import unittest

from jsonparser import JSONParseError, parse

VALID = [
    "null", "true", "false", "0", "-0", "42", "-17", "3.14", "-0.5", "1e10",
    "1E+2", "25e-1", "1.5e3", "0e0", "1e999", "123456789012345678901234567890",
    '""', '"hello"', '"h\u00e9llo \u4e16\u754c \U0001f600"', '"\x7f"',
    r'"\"\\\/\b\f\n\r\t"', r'"\u0041\u00e9"', r'"\ud83d\ude00"',
    r'"\ud83d"', r'"\ude00"', r'"\ud83dx"', r'"\ud83d\n"', r'"\ud83d\u0041"',
    r'"\ud83d\ud83d\ude00"',
    "[]", "[ ]", "[1, 2, 3]", "[[], [[]], {}]", "{}", "{ }",
    '{"a": 1, "b": {"c": [true, null]}}', '{"": 0}', '{"a": 1, "a": 2}',
    ' \t\r\n{ "a" : [ 1 , 2 ] } \n',
]

INVALID = [
    "", "   ", "nul", "True", "truex", "NaN", "Infinity", "-Infinity", "-",
    "+1", "01", "-01", "1.", ".5", "1.e3", "1e", "1e+", "1.2.3", "0x10",
    "\u0661", "1\u0662", '"abc', '"', '"\\', '"\\"', r'"\x41"', r'"\u12"',
    r'"\u12g4"', r'"\u+123"', r'"\ud83d\u12"', '"a\nb"', '"\t"', '"\x00"',
    "'a'", "[", "[1", "[1,", "[1,]", "[,1]", "[1 2]", "]", "[1}", "{", '{"a"',
    '{"a":', '{"a":1', '{"a":1,}', '{"a" 1}', "{a: 1}", "{1: 1}", '{"a":1 "b":2}',
    "1 2", "[] []", "// hi\n1", "\u00a01", "\ufeff1",
]


class ParserTest(unittest.TestCase):
    def assert_same(self, actual, expected):
        # repr distinguishes 1 / 1.0 / True, and 0.0 / -0.0
        self.assertEqual(repr(actual), repr(expected))

    def test_valid_matches_stdlib(self):
        for text in VALID:
            with self.subTest(text=text):
                self.assert_same(parse(text), json.loads(text))

    def test_invalid_raises(self):
        for text in INVALID:
            with self.subTest(text=text):
                self.assertRaises(JSONParseError, parse, text)

    def test_error_position(self):
        for text, line, column in [
            ("", 1, 1),
            ("[1, x]", 1, 5),
            ('{\n  "a": 1,\n  "b": ?\n}', 3, 8),
            ('["abc', 1, 2),
            (r'["ab\q"]', 1, 5),
        ]:
            with self.subTest(text=text):
                with self.assertRaises(JSONParseError) as caught:
                    parse(text)
                self.assertEqual(
                    (caught.exception.line, caught.exception.column), (line, column)
                )

    def test_bytes(self):
        self.assertEqual(parse('"h\u00e9"'.encode()), "h\u00e9")
        with self.assertRaises(JSONParseError) as caught:
            parse(b'[1,\n"\xff"]')
        self.assertEqual((caught.exception.line, caught.exception.column), (2, 2))

    def test_wrong_type(self):
        self.assertRaises(TypeError, parse, None)

    def test_depth_limit(self):
        parse("[" * 200 + "]" * 200)
        self.assertRaises(JSONParseError, parse, "[" * 201 + "]" * 201)
        self.assertRaises(JSONParseError, parse, '{"a":' * 100_000)
        parse("[[]]", max_depth=2)
        self.assertRaises(JSONParseError, parse, "[[]]", max_depth=1)

    def test_too_many_digits(self):
        self.assertRaises(JSONParseError, parse, "9" * 5000)

    def test_random_mutations_match_stdlib(self):
        """Corrupt valid documents; we must agree with json.loads on each."""
        rng = random.Random(0)

        def reject(name):  # NaN and Infinity are stdlib extensions
            raise ValueError(name)

        for _ in range(50_000):
            chars = list(rng.choice(VALID))
            for _ in range(rng.randint(1, 3)):
                i = rng.randint(0, len(chars))
                chars[i:i + rng.randint(0, 1)] = rng.choice('{}[]",:\\u0159-+.eE \ntfn')
            text = "".join(chars)
            try:
                expected = json.loads(text, parse_constant=reject)
            except ValueError:
                with self.assertRaises(JSONParseError, msg=repr(text)):
                    parse(text)
            else:
                self.assert_same(parse(text), expected)


if __name__ == "__main__":
    unittest.main()
