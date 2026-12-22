"""A strict, dependency-free JSON parser (RFC 8259).

    >>> from json_parser import parse
    >>> parse('{"a": [1, 2.5, true, null]}')
    {'a': [1, 2.5, True, None]}

Invalid input raises JSONParseError, which carries the line and column.
"""

import re

__all__ = ["parse", "JSONParseError"]

_WHITESPACE = re.compile(r"[ \t\n\r]*")
# [0-9] rather than \d, which would also match non-ASCII digits.
_NUMBER = re.compile(r"(-?(?:0|[1-9][0-9]*))(\.[0-9]+)?([eE][+-]?[0-9]+)?")
# A run of characters that need no special handling inside a string.
_PLAIN_CHARS = re.compile(r'[^"\\\x00-\x1f]*')
_HEX4 = re.compile(r"[0-9a-fA-F]{4}")

_ESCAPES = {
    '"': '"', "\\": "\\", "/": "/",
    "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t",
}
_LITERALS = {"t": ("true", True), "f": ("false", False), "n": ("null", None)}


class JSONParseError(ValueError):
    """Invalid JSON. `pos` is a 0-based offset; `line` and `column` are 1-based."""

    def __init__(self, message, text, pos):
        self.message = message
        self.pos = pos
        self.line = text.count("\n", 0, pos) + 1
        self.column = pos - text.rfind("\n", 0, pos)
        super().__init__(f"{message} at line {self.line}, column {self.column}")


def parse(text, *, max_depth=200):
    """Parse a JSON document and return the equivalent Python value.

    Arrays and objects nested more than `max_depth` levels are rejected, so
    hostile input fails cleanly instead of exhausting the call stack.
    If an object repeats a key, the last value wins.
    """
    if not isinstance(text, str):
        raise TypeError(f"expected str, got {type(text).__name__}")
    return _Parser(text, max_depth).parse_document()


class _Parser:
    def __init__(self, text, max_depth):
        self.text = text
        self.pos = 0
        self.depth = 0
        self.max_depth = max_depth

    # Each parse_* method starts at the first character of its construct and
    # leaves self.pos just past the last one.

    def parse_document(self):
        self.skip_whitespace()
        value = self.parse_value()
        self.skip_whitespace()
        if self.pos < len(self.text):
            raise self.error("Unexpected data after JSON value")
        return value

    def parse_value(self):
        char = self.peek()
        if char == '"':
            return self.parse_string()
        if char == "{":
            return self.parse_nested(self.parse_object)
        if char == "[":
            return self.parse_nested(self.parse_array)
        if char in _LITERALS:
            word, value = _LITERALS[char]
            if not self.text.startswith(word, self.pos):
                raise self.error("Invalid literal")
            self.pos += len(word)
            return value
        if char == "-" or "0" <= char <= "9":
            return self.parse_number()
        raise self.unexpected("a value")

    def parse_nested(self, parse_container):
        if self.depth >= self.max_depth:
            raise self.error(f"Nesting exceeds {self.max_depth} levels")
        self.depth += 1
        value = parse_container()
        self.depth -= 1
        return value

    def parse_object(self):
        result = {}
        self.pos += 1  # {
        self.skip_whitespace()
        if self.accept("}"):
            return result
        while True:
            if self.peek() != '"':
                raise self.unexpected("a string key")
            key = self.parse_string()
            self.skip_whitespace()
            if not self.accept(":"):
                raise self.unexpected("':'")
            self.skip_whitespace()
            result[key] = self.parse_value()
            self.skip_whitespace()
            if self.accept("}"):
                return result
            if not self.accept(","):
                raise self.unexpected("',' or '}'")
            self.skip_whitespace()

    def parse_array(self):
        result = []
        self.pos += 1  # [
        self.skip_whitespace()
        if self.accept("]"):
            return result
        while True:
            result.append(self.parse_value())
            self.skip_whitespace()
            if self.accept("]"):
                return result
            if not self.accept(","):
                raise self.unexpected("',' or ']'")
            self.skip_whitespace()

    def parse_string(self):
        start = self.pos
        self.pos += 1  # opening quote
        parts = []
        while True:
            run = _PLAIN_CHARS.match(self.text, self.pos)
            parts.append(run.group())
            self.pos = run.end()
            char = self.peek()
            if char == '"':
                self.pos += 1
                return "".join(parts)
            if char == "\\":
                parts.append(self.parse_escape())
            elif char == "":
                raise self.error("Unterminated string", start)
            else:
                raise self.error(f"Unescaped control character {char!r} in string")

    def parse_escape(self):
        start = self.pos
        self.pos += 1  # backslash
        char = self.peek()
        if char == "u":
            return self.parse_unicode_escape(start)
        if char not in _ESCAPES:
            raise self.error("Invalid escape sequence", start)
        self.pos += 1
        return _ESCAPES[char]

    def parse_unicode_escape(self, start):
        code = self.parse_hex4(start)
        # Characters above U+FFFF are written as a high + low surrogate pair.
        # Unpaired surrogates are legal JSON grammar, so they pass through.
        if 0xD800 <= code <= 0xDBFF and self.text.startswith("\\u", self.pos):
            low_start = self.pos
            self.pos += 1  # backslash
            low = self.parse_hex4(low_start)
            if 0xDC00 <= low <= 0xDFFF:
                code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
            else:
                self.pos = low_start  # not a pair; parse it on its own
        return chr(code)

    def parse_hex4(self, escape_start):
        digits = _HEX4.match(self.text, self.pos + 1)  # skip the "u"
        if not digits:
            raise self.error("Invalid \\u escape, expected 4 hex digits", escape_start)
        self.pos = digits.end()
        return int(digits.group(), 16)

    def parse_number(self):
        match = _NUMBER.match(self.text, self.pos)
        if not match:
            raise self.error("Invalid number")
        integer, fraction, exponent = match.groups()
        end = match.end()
        # Catches "01", "1." and "1e", where the regex stops partway.
        if self.text[end:end + 1] in tuple("0123456789.eE"):
            raise self.error("Invalid number")
        if fraction is None and exponent is None:
            try:
                value = int(integer)
            except ValueError:  # Python caps int digits (sys.set_int_max_str_digits)
                raise self.error("Integer has too many digits") from None
        else:
            value = float(match.group())
            if value in (float("inf"), float("-inf")):
                raise self.error("Number out of range")
        self.pos = end
        return value

    def skip_whitespace(self):
        self.pos = _WHITESPACE.match(self.text, self.pos).end()

    def peek(self):
        """Return the current character, or "" at end of input."""
        return self.text[self.pos:self.pos + 1]

    def accept(self, char):
        if self.peek() == char:
            self.pos += 1
            return True
        return False

    def error(self, message, pos=None):
        return JSONParseError(message, self.text, self.pos if pos is None else pos)

    def unexpected(self, expected):
        char = self.peek()
        found = repr(char) if char else "end of input"
        return self.error(f"Expected {expected}, found {found}")
