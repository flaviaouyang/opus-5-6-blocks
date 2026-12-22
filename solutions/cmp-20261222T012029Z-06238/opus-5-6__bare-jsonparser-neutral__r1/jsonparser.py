"""A strict JSON (RFC 8259) parser with no dependencies.

    >>> from jsonparser import parse
    >>> parse('{"a": [1, 2.5, true, null]}')
    {'a': [1, 2.5, True, None]}

Invalid input raises JSONParseError, which carries the line and column.
"""

import re

__all__ = ["parse", "JSONParseError"]

DEFAULT_MAX_DEPTH = 200

# Explicit character classes: \s and \d would also match non-ASCII characters.
_WHITESPACE = re.compile(r"[ \t\n\r]*")
_NUMBER = re.compile(r"(-?(?:0|[1-9][0-9]*))(\.[0-9]+)?([eE][+-]?[0-9]+)?")
_PLAIN_CHARS = re.compile(r'[^"\\\x00-\x1f]*')
_HEX4 = re.compile(r"[0-9a-fA-F]{4}")

_ESCAPES = {
    '"': '"', "\\": "\\", "/": "/",
    "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t",
}
_LITERALS = {"t": ("true", True), "f": ("false", False), "n": ("null", None)}


class JSONParseError(ValueError):
    """Invalid JSON. `line` and `column` are 1-based; `pos` is a 0-based offset."""

    def __init__(self, message, text, pos):
        self.message = message
        self.pos = pos
        self.line = text.count("\n", 0, pos) + 1
        self.column = pos - text.rfind("\n", 0, pos)
        super().__init__(f"{message} at line {self.line}, column {self.column}")


def parse(source, *, max_depth=DEFAULT_MAX_DEPTH):
    """Parse a JSON document from a str, or from UTF-8 bytes.

    Objects become dicts (the last duplicate key wins), arrays become lists,
    and numbers become int, or float if they have a fraction or exponent.
    Nesting deeper than `max_depth` raises JSONParseError.
    """
    if isinstance(source, (bytes, bytearray)):
        try:
            source = source.decode("utf-8")
        except UnicodeDecodeError as exc:
            valid_prefix = source[:exc.start].decode("utf-8")
            raise JSONParseError(
                "Invalid UTF-8", valid_prefix, len(valid_prefix)
            ) from exc
    elif not isinstance(source, str):
        raise TypeError(f"expected str or bytes, got {type(source).__name__}")
    return _Parser(source, max_depth).parse_document()


class _Parser:
    """Recursive descent parser; `pos` is the next unread character."""

    def __init__(self, text, max_depth):
        self.text = text
        self.pos = 0
        self.max_depth = max_depth

    def parse_document(self):
        self.skip_whitespace()
        value = self.parse_value(0)
        self.skip_whitespace()
        if self.pos < len(self.text):
            raise self.error("Unexpected data after the JSON value")
        return value

    def parse_value(self, depth):
        char = self.peek()
        if char == '"':
            return self.parse_string()
        if char == "{" or char == "[":
            if depth >= self.max_depth:
                raise self.error(f"Nesting exceeds {self.max_depth} levels")
            if char == "{":
                return self.parse_object(depth + 1)
            return self.parse_array(depth + 1)
        if char in _LITERALS:
            word, value = _LITERALS[char]
            if self.text.startswith(word, self.pos):
                self.pos += len(word)
                return value
        elif char == "-" or "0" <= char <= "9":
            return self.parse_number()
        raise self.unexpected("a value")

    def parse_object(self, depth):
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
            result[key] = self.parse_value(depth)
            self.skip_whitespace()
            if self.accept("}"):
                return result
            if not self.accept(","):
                raise self.unexpected("',' or '}'")
            self.skip_whitespace()

    def parse_array(self, depth):
        result = []
        self.pos += 1  # [
        self.skip_whitespace()
        if self.accept("]"):
            return result
        while True:
            result.append(self.parse_value(depth))
            self.skip_whitespace()
            if self.accept("]"):
                return result
            if not self.accept(","):
                raise self.unexpected("',' or ']'")
            self.skip_whitespace()

    def parse_number(self):
        match = _NUMBER.match(self.text, self.pos)
        if match is None:  # only possible for a '-' without digits
            raise self.error("Invalid number")
        integer, fraction, exponent = match.groups()
        end = match.end()
        # Catches leading zeros ("01") and incomplete parts ("1.", "1e").
        if end < len(self.text) and self.text[end] in "0123456789.eE":
            raise self.error("Invalid number")
        try:
            if fraction is None and exponent is None:
                value = int(integer)
            else:
                value = float(match.group())
        except ValueError as exc:  # Python caps the digits int() will convert
            raise self.error("Number has too many digits") from exc
        self.pos = end
        return value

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
        self.pos += 1
        if char in _ESCAPES:
            return _ESCAPES[char]
        if char != "u":
            raise self.error("Invalid escape sequence", start)

        code = self.parse_hex4(start)
        # Characters outside the BMP are written as a surrogate pair. A lone
        # surrogate is grammatically valid JSON, so it is kept as is.
        if 0xD800 <= code <= 0xDBFF and self.text.startswith("\\u", self.pos):
            after_high = self.pos
            self.pos += 2
            low = self.parse_hex4(after_high)
            if 0xDC00 <= low <= 0xDFFF:
                code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
            else:
                self.pos = after_high  # not a pair; read it as its own escape
        return chr(code)

    def parse_hex4(self, escape_start):
        match = _HEX4.match(self.text, self.pos)
        if match is None:
            raise self.error("Invalid \\u escape", escape_start)
        self.pos = match.end()
        return int(match.group(), 16)

    def peek(self):
        """Return the next character, or "" at the end of input."""
        return self.text[self.pos:self.pos + 1]

    def accept(self, char):
        """Consume `char` if it comes next, and return whether it did."""
        if self.text.startswith(char, self.pos):
            self.pos += 1
            return True
        return False

    def skip_whitespace(self):
        self.pos = _WHITESPACE.match(self.text, self.pos).end()

    def error(self, message, pos=None):
        return JSONParseError(message, self.text, self.pos if pos is None else pos)

    def unexpected(self, expected):
        char = self.peek()
        found = repr(char) if char else "end of input"
        return self.error(f"Expected {expected}, found {found}")
