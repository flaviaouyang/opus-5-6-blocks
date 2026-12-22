"""A strict, dependency-free JSON (RFC 8259) parser.

    >>> parse('{"a": [1, 2.5, null]}')
    {'a': [1, 2.5, None]}

Objects become dicts (last duplicate key wins), arrays become lists, and
numbers become ints, or floats if they have a fraction or exponent.
"""

import re

__all__ = ["parse", "JSONParseError"]

_WHITESPACE = re.compile(r"[ \t\n\r]*")
_NUMBER = re.compile(r"(-?(?:0|[1-9][0-9]*))(\.[0-9]+)?([eE][+-]?[0-9]+)?")
_PLAIN_CHARS = re.compile(r'[^"\\\x00-\x1f]*')
_HEX4 = re.compile(r"[0-9a-fA-F]{4}")

_LITERALS = {"t": ("true", True), "f": ("false", False), "n": ("null", None)}
_ESCAPES = {
    '"': '"', "\\": "\\", "/": "/",
    "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t",
}


class JSONParseError(ValueError):
    """Invalid JSON. `pos` is a 0-based index; `line` and `column` are 1-based."""

    def __init__(self, message, text, pos):
        self.message = message
        self.pos = pos
        self.line = text.count("\n", 0, pos) + 1
        self.column = pos - text.rfind("\n", 0, pos)
        super().__init__(f"{message} at line {self.line}, column {self.column}")


def parse(text, *, max_depth=200):
    """Parse a JSON document from a str, or from UTF-8 encoded bytes.

    Raises JSONParseError on invalid JSON, including input nested more than
    `max_depth` levels deep, and UnicodeDecodeError on bytes that aren't UTF-8.
    """
    if isinstance(text, (bytes, bytearray)):
        text = text.decode("utf-8")
    elif not isinstance(text, str):
        raise TypeError(f"expected str or bytes, got {type(text).__name__}")
    return _Parser(text, max_depth).parse_document()


class _Parser:
    """Recursive descent parser; `pos` is the next unread character."""

    def __init__(self, text, max_depth):
        self.text = text
        self.pos = 0
        self.depth = 0
        self.max_depth = max_depth

    def parse_document(self):
        self.skip_whitespace()
        value = self.parse_value()
        self.skip_whitespace()
        if self.pos != len(self.text):
            raise self.error("Unexpected data after JSON value")
        return value

    def parse_value(self):
        char = self.peek()
        if char == "{":
            return self.parse_nested(self.parse_object)
        if char == "[":
            return self.parse_nested(self.parse_array)
        if char == '"':
            return self.parse_string()
        if char in _LITERALS:
            word, value = _LITERALS[char]
            if not self.text.startswith(word, self.pos):
                raise self.error(f"Invalid literal, expected '{word}'")
            self.pos += len(word)
            return value
        if char == "-" or "0" <= char <= "9":
            return self.parse_number()
        raise self.unexpected("a value")

    def parse_nested(self, parse_container):
        if self.depth >= self.max_depth:
            raise self.error(f"Nesting exceeds maximum depth of {self.max_depth}")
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
        chunks = []
        while True:
            match = _PLAIN_CHARS.match(self.text, self.pos)
            chunks.append(match.group())
            self.pos = match.end()
            char = self.peek()
            if char == '"':
                self.pos += 1
                return "".join(chunks)
            if char == "\\":
                chunks.append(self.parse_escape())
            elif char == "":
                raise self.error("Unterminated string", start)
            else:
                raise self.error(f"Unescaped control character {char!r} in string")

    def parse_escape(self):
        start = self.pos
        self.pos += 1  # backslash
        char = self.peek()
        if char == "u":
            self.pos += 1
            return self.parse_unicode_escape(start)
        if char not in _ESCAPES:
            raise self.error("Invalid escape sequence", start)
        self.pos += 1
        return _ESCAPES[char]

    def parse_unicode_escape(self, start):
        code = self.parse_hex4(start)
        # Characters above U+FFFF are written as a high + low surrogate pair.
        # Unpaired surrogates are valid JSON grammar, so they pass through as is.
        if 0xD800 <= code <= 0xDBFF and self.text.startswith("\\u", self.pos):
            low_start = self.pos
            self.pos += 2
            low = self.parse_hex4(low_start)
            if 0xDC00 <= low <= 0xDFFF:
                return chr(0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00))
            self.pos = low_start  # not a pair: leave it for the next escape
        return chr(code)

    def parse_hex4(self, escape_start):
        match = _HEX4.match(self.text, self.pos)
        if not match:
            raise self.error("Invalid \\u escape, expected 4 hex digits", escape_start)
        self.pos = match.end()
        return int(match.group(), 16)

    def parse_number(self):
        match = _NUMBER.match(self.text, self.pos)
        if not match:
            raise self.error("Invalid number")
        integer, fraction, exponent = match.groups()
        if fraction or exponent:
            value = float(match.group())
        else:
            try:
                value = int(integer)
            except ValueError:  # Python caps the digits int() will convert
                raise self.error("Integer has too many digits") from None
        self.pos = match.end()
        return value

    def peek(self):
        """Return the next character, or '' at the end of input."""
        return self.text[self.pos : self.pos + 1]

    def accept(self, char):
        """Consume `char` if it is next, and report whether it was."""
        if self.peek() != char:
            return False
        self.pos += 1
        return True

    def skip_whitespace(self):
        self.pos = _WHITESPACE.match(self.text, self.pos).end()

    def error(self, message, pos=None):
        return JSONParseError(message, self.text, self.pos if pos is None else pos)

    def unexpected(self, expected):
        char = self.peek()
        found = repr(char) if char else "end of input"
        return self.error(f"Expected {expected}, found {found}")
