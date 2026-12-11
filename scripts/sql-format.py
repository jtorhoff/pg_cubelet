#!/usr/bin/env python3
"""Formats SQL with libpg_query's deparser (Postgres's own parser; pretty print, 4-space indent, lists wrapped at
70 columns), one statement at a time. Comments between statements stay as written. A CREATE FUNCTION's
arguments (and RETURNS TABLE columns) go one per line, each with the comments that followed it on its line
(pgrx's Rust type), aligned in one column per statement; RETURNS, LANGUAGE and AS start lines, comments on the
return type's and the language's lines staying there. Other comments inside a statement go above it, in order:
the deparser would attach them to other nodes (a parameter has no location to attach to). A '...' constant
past 70 columns (a COMMENT ON text) is split into adjacent constants, one per line; a CHECK (...) that does
not fit on its line goes on a line of its own, 4 deeper. Elsewhere a FUNCTION name(...) reference's argument
types go on one line of their own between the parentheses. A CREATE [EVENT] TRIGGER's ON clause starts a
line, and so does its EXECUTE when the two do not fit on one.
`--tree` prints the parse tree and the comments instead (JSON), to check a format changed nothing else.
Calls the shared libpg_query through ctypes: LIBPG_QUERY is its install prefix (lib/libpg_query.{so,dylib}).
  sql-format.py [--tree] [FILE]   (stdin without FILE)
Works on bytes throughout: libpg_query's offsets are byte offsets.
"""

import ctypes
import ctypes.util
import os
import sys
from ctypes import POINTER, Structure, c_bool, c_char_p, c_int, c_size_t, c_void_p
from typing import NamedTuple, NoReturn

WS = b" \t\r\n"


def die(message: str) -> NoReturn:
    sys.stderr.write(f"sql-format: {message}\n")
    sys.exit(1)


# The structs of pg_query.h and postgres_deparse.h (libpg_query 18.1.0), field for field.
class Error(Structure):
    _fields_ = [
        ("message", c_char_p),
        ("funcname", c_char_p),
        ("filename", c_char_p),
        ("lineno", c_int),
        ("cursorpos", c_int),
        ("context", c_char_p),
    ]


class Protobuf(Structure):
    _fields_ = [("len", c_size_t), ("data", c_void_p)]


class ScanToken(Structure):
    _fields_ = [
        ("start", c_int),
        ("end", c_int),
        ("token", c_int),
        ("keyword_kind", c_int),
    ]


class ScanTokensResult(Structure):
    _fields_ = [
        ("tokens", POINTER(ScanToken)),
        ("n_tokens", c_int),
        ("error", POINTER(Error)),
    ]


class ParseResult(Structure):
    _fields_ = [
        ("parse_tree", c_char_p),
        ("stderr_buffer", c_char_p),
        ("error", POINTER(Error)),
    ]


class ProtobufParseResult(Structure):
    _fields_ = [
        ("parse_tree", Protobuf),
        ("stderr_buffer", c_char_p),
        ("error", POINTER(Error)),
    ]


class SplitStmt(Structure):
    _fields_ = [("stmt_location", c_int), ("stmt_len", c_int)]


class SplitResult(Structure):
    _fields_ = [
        ("stmts", POINTER(POINTER(SplitStmt))),
        ("n_stmts", c_int),
        ("stderr_buffer", c_char_p),
        ("error", POINTER(Error)),
    ]


class DeparseResult(Structure):
    _fields_ = [("query", c_char_p), ("error", POINTER(Error))]


class DeparseComment(Structure):
    _fields_ = [
        ("match_location", c_int),
        ("newlines_before_comment", c_int),
        ("newlines_after_comment", c_int),
        ("str", c_char_p),
    ]


class DeparseCommentsResult(Structure):
    _fields_ = [
        ("comments", POINTER(POINTER(DeparseComment))),
        ("comment_count", c_size_t),
        ("error", POINTER(Error)),
    ]


class DeparseOpts(Structure):
    _fields_ = [
        ("comments", POINTER(POINTER(DeparseComment))),
        ("comment_count", c_size_t),
        ("pretty_print", c_bool),
        ("indent_size", c_int),
        ("max_line_length", c_int),
        ("trailing_newline", c_bool),
        ("commas_start_of_line", c_bool),
    ]


def load() -> ctypes.CDLL:
    prefix = os.environ.get("LIBPG_QUERY")
    paths = (
        [os.path.join(prefix, "lib", f"libpg_query.{ext}") for ext in ("dylib", "so")]
        if prefix
        else []
    )
    path = next(
        (p for p in paths if os.path.exists(p)), None
    ) or ctypes.util.find_library("pg_query")
    if not path:
        die(
            f"no libpg_query in LIBPG_QUERY={prefix or ''}: set it to libpg_query's install prefix"
        )
    lib = ctypes.CDLL(path)
    for name, restype, argtypes in [
        ("pg_query_token_name", c_char_p, [c_int]),
        ("pg_query_scan_tokens", ScanTokensResult, [c_char_p]),
        ("pg_query_parse", ParseResult, [c_char_p]),
        ("pg_query_parse_protobuf", ProtobufParseResult, [c_char_p]),
        ("pg_query_split_with_parser", SplitResult, [c_char_p]),
        ("pg_query_deparse_protobuf_opts", DeparseResult, [Protobuf, DeparseOpts]),
        ("pg_query_deparse_comments_for_query", DeparseCommentsResult, [c_char_p]),
        ("pg_query_free_scan_tokens_result", None, [ScanTokensResult]),
        ("pg_query_free_parse_result", None, [ParseResult]),
        ("pg_query_free_protobuf_parse_result", None, [ProtobufParseResult]),
        ("pg_query_free_split_result", None, [SplitResult]),
        ("pg_query_free_deparse_result", None, [DeparseResult]),
        ("pg_query_free_deparse_comments_result", None, [DeparseCommentsResult]),
    ]:
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = restype, argtypes
    return lib


LIB = load()


def check(result, what: str) -> None:
    if result.error:
        error = result.error.contents
        die(f"{what}: {error.message.decode()} (at {error.cursorpos})")


class Token(NamedTuple):
    start: int
    end: int
    kind: str  # pg_query_token_name's: "CREATE", "SQL_COMMENT", "ASCII_40" for '(' and so on
    keyword: int = 0  # keyword_kind: 0 none, 1 unreserved, 2 col_name, 3 type_func_name, 4 reserved


OPEN, CLOSE, COMMA = "ASCII_40", "ASCII_41", "ASCII_44"
_names: dict[int, str] = {}


def scan(s: bytes) -> list[Token]:
    result = LIB.pg_query_scan_tokens(s)
    check(result, "scan")
    tokens = []
    for i in range(result.n_tokens):
        t = result.tokens[i]
        if t.token not in _names:
            _names[t.token] = LIB.pg_query_token_name(t.token).decode()
        tokens.append(Token(t.start, t.end, _names[t.token], t.keyword_kind))
    LIB.pg_query_free_scan_tokens_result(result)
    return tokens


def skip_comments(s: bytes, i: int, end: int) -> int:
    """Skips whitespace and comments; nested /* */ as Postgres reads them."""
    while i < end:
        if s[i] in WS:
            i += 1
        elif s.startswith(b"--", i):
            newline = s.find(b"\n", i, end)
            i = end if newline < 0 else newline
        elif s.startswith(b"/*", i):
            depth = 0
            while True:
                if s.startswith(b"/*", i):
                    depth, i = depth + 1, i + 2
                elif s.startswith(b"*/", i):
                    depth, i = depth - 1, i + 2
                else:
                    i += 1
                if depth <= 0 or i >= end:
                    break
        else:
            break
    return i


def trimmed_line(s: bytes) -> bytes:
    """s without the whitespace around it and with each -- comment that starts a line unindented, then a
    newline; nothing if that leaves nothing. (A -- inside a /* */ comment is no comment of its own: kept.)"""
    s = s.strip(WS)
    out = bytearray()
    done = 0
    for token in scan(s) if s else []:
        line = s.rfind(b"\n", 0, token.start) + 1
        if token.kind == "SQL_COMMENT" and line >= done and not s[line : token.start].strip():
            out += s[done:line]
            done = token.start
    s = bytes(out + s[done:])
    return s + b"\n" if s else b""


def line_indent(s: bytes, at: int) -> int:
    """The leading spaces of the line holding offset at."""
    line = s.rfind(b"\n", 0, at) + 1
    return len(s) - line - len(s[line:].lstrip(b" "))


def is_comment(kind: str | None) -> bool:
    return kind in ("SQL_COMMENT", "C_COMMENT")


def kind(t: list[Token], i: int) -> str | None:
    return t[i].kind if i < len(t) else None


def next_code(t: list[Token], i: int) -> int:
    """The first token from i that is no comment, or len(t)."""
    while i < len(t) and is_comment(t[i].kind):
        i += 1
    return i


def arg_end(t: list[Token], i: int) -> int:
    """From token i inside a list, the next top-level ',' or the ')' that closes the list (len(t) if none)."""
    depth = 0
    while i < len(t):
        if t[i].kind == OPEN:
            depth += 1
        elif t[i].kind == CLOSE:
            if depth == 0:
                return i
            depth -= 1
        elif t[i].kind == COMMA and depth == 0:
            return i
        i += 1
    return len(t)


def list_end(t: list[Token], open: int) -> int:
    """The ')' closing the '(' at token open (len(t) if none)."""
    i = arg_end(t, open + 1)
    while kind(t, i) not in (CLOSE, None):
        i = arg_end(t, i + 1)
    return i


def arg_lists(t: list[Token]) -> list[int]:
    """The argument lists of a CREATE FUNCTION or PROCEDURE, as the tokens of their '(': the parameters and a
    RETURNS TABLE's columns. None for another statement."""
    i = next_code(t, 0)
    if kind(t, i) != "CREATE":
        return []
    i = next_code(t, i + 1)
    if kind(t, i) == "OR":
        i = next_code(t, next_code(t, i + 1) + 1)
    if kind(t, i) not in ("FUNCTION", "PROCEDURE"):
        return []
    while kind(t, i) not in (OPEN, None):
        i += 1
    if i == len(t):
        return []
    opens = [i]
    i = next_code(t, list_end(t, i) + 1)
    if kind(t, i) != "RETURNS":
        return opens
    i = next_code(t, i + 1)
    if kind(t, i) != "TABLE":
        return opens
    i = next_code(t, i + 1)
    if kind(t, i) == OPEN:
        opens.append(i)
    return opens


def arg_count(t: list[Token], open: int) -> int:
    """How many arguments the list at token open has."""
    if next_code(t, open + 1) == list_end(t, open):
        return 0
    count, i = 1, arg_end(t, open + 1)
    while kind(t, i) not in (CLOSE, None):
        count, i = count + 1, arg_end(t, i + 1)
    return count


class ArgNotes:
    def __init__(self) -> None:
        self.lead = (
            bytearray()
        )  # comments on their own lines before the argument, each ending in a newline
        self.trail = bytearray()  # comments after it on its line


def list_notes(
    s: bytes, t: list[Token], open: int, taken: list[bool]
) -> list[ArgNotes]:
    """Takes the comments of the list at token open of statement s (marking them in taken) and files them by
    argument."""
    notes = [ArgNotes() for _ in range(arg_count(t, open))]
    if not notes:
        return notes
    arg, prev, depth = 0, open, 0
    for i in range(open + 1, list_end(t, open)):
        if not is_comment(t[i].kind):
            if t[i].kind == OPEN:
                depth += 1
            elif t[i].kind == CLOSE:
                depth -= 1
            elif t[i].kind == COMMA and depth == 0:
                arg += 1
            prev = i
            continue
        text = s[t[i].start : t[i].end]
        line = s.rfind(b"\n", 0, t[i].start) + 1
        if s[line : t[i].start].strip(
            b" \t\r"
        ):  # code before it on its line: it trails
            into = notes[arg - (t[prev].kind == COMMA)].trail
            into += b" " + text if into else text
        else:
            notes[arg].lead += text + b"\n"
        taken[i] = True
    return notes


def arg_text(d: bytes, t: list[Token], frm: int) -> tuple[int, int, int]:
    """The argument after token frm (the list's '(' or a ','): returns the token ending it and its text's [a, z)."""
    to = arg_end(t, frm + 1)
    a, z = t[frm].end, t[to].start
    while a < z and d[a] in WS:
        a += 1
    while z > a and d[z - 1] in WS:
        z -= 1
    return to, a, z


def clause_notes(
    s: bytes, t: list[Token], open: int, keyword: str, taken: list[bool]
) -> bytes:
    """Takes the /* */ comments on the source line of the function's first top-level keyword (RETURNS or LANGUAGE)
    after its parameters, marking them in taken: pgrx's `RETURNS TEXT /* String */`, `LANGUAGE c /* Rust */`.
    None for RETURNS TABLE: its columns carry theirs."""
    k, depth = list_end(t, open) + 1, 0
    while k < len(t):
        if t[k].kind == OPEN:
            depth += 1
        elif t[k].kind == CLOSE:
            depth -= 1
        elif depth == 0 and t[k].kind == keyword:
            break
        k += 1
    if k >= len(t) or (
        keyword == "RETURNS" and kind(t, next_code(t, k + 1)) == "TABLE"
    ):
        return b""
    found = []
    for c in range(k + 1, len(t)):
        if b"\n" in s[t[k].end : t[c].start]:
            break
        if t[c].kind == "C_COMMENT" and not taken[c]:
            found.append(s[t[c].start : t[c].end])
            taken[c] = True
    return b" ".join(found)


def break_clauses(d: bytes, returns: bytes, language: bytes) -> bytes:
    """Function d with a line break before each RETURNS, LANGUAGE and AS after its parameters, and the clause
    comments at the end of the first RETURNS line and the LANGUAGE line."""
    t = scan(d)
    opens = arg_lists(t)
    pad = b"\n" + b" " * line_indent(d, t[opens[0]].start)
    out = bytearray()
    done, note, n_returns, depth = 0, b"", 0, 0
    for i in range(list_end(t, opens[0]) + 1, len(t) + 1):
        k = kind(t, i)
        if k == OPEN:
            depth += 1
        elif k == CLOSE:
            depth -= 1
        elif k is None or (depth == 0 and k in ("RETURNS", "LANGUAGE", "AS")):
            z = t[i].start if k else len(d)
            while z > done and d[z - 1] in WS:
                z -= 1
            out += d[done:z]
            if note:
                out += b" " + note
            if k is None:
                break
            out += pad
            done = t[i].start
            note = (
                language
                if k == "LANGUAGE"
                else returns
                if k == "RETURNS" and n_returns == 0
                else b""
            )
            n_returns += k == "RETURNS"
    return bytes(out)


def lay_out_function(
    d: bytes,
    notes: list[list[ArgNotes]],
    counts: list[int],
    returns: bytes,
    language: bytes,
) -> bytes:
    """The deparsed function d with each argument of its lists on a line of its own, with its comments, and
    RETURNS, LANGUAGE and AS on new lines."""
    t = scan(d)
    opens = arg_lists(t)
    if len(opens) != len(counts):
        die(f"the deparsed statement has other argument lists: {d[:80].decode()}")
    # Trailing comments start one past the longest argument that has one, across the statement's lists.
    indent, column = [], 0
    for j, open in enumerate(opens):
        if arg_count(t, open) != counts[j]:
            die(f"the deparsed statement has other arguments: {d[:80].decode()}")
        indent.append(line_indent(d, t[open].start))
        frm = open
        for arg in range(counts[j]):
            frm, a, z = arg_text(d, t, frm)
            width = indent[j] + 4 + z - a + (arg + 1 < counts[j])
            if notes[j][arg].trail:
                column = max(column, width)
    out = bytearray()
    done = 0
    for j, open in enumerate(opens):
        if counts[j] == 0:
            continue
        pad = b"\n" + b" " * (indent[j] + 4)
        out += d[done : t[open].end]
        frm = open
        for arg in range(counts[j]):
            frm, a, z = arg_text(d, t, frm)
            out += pad
            for line in notes[j][arg].lead.split(b"\n")[:-1]:
                out += line + pad
            out += d[a:z]
            width = indent[j] + 4 + z - a
            if arg + 1 < counts[j]:
                out += b","
                width += 1
            if notes[j][arg].trail:
                out += b" " * (column + 1 - width) + notes[j][arg].trail
        out += b"\n" + b" " * indent[j]
        done = t[frm].start
    out += d[done:]
    return break_clauses(bytes(out), returns, language)


def json_string(s: bytes) -> bytes:
    out = bytearray(b'"')
    for c in s:
        if c in b'"\\':
            out += b"\\" + bytes([c])
        elif c < 0x20:
            out += b"\\u%04x" % c
        else:
            out.append(c)
    return bytes(out + b'"')


def tree(sql: bytes) -> bytes:
    parsed = LIB.pg_query_parse(sql)
    check(parsed, "parse")
    comments = LIB.pg_query_deparse_comments_for_query(sql)
    check(comments, "comments")
    texts = b", ".join(
        json_string(comments.comments[c].contents.str)
        for c in range(comments.comment_count)
    )
    out = b'{"tree": ' + parsed.parse_tree + b', "comments": [' + texts + b"]}\n"
    LIB.pg_query_free_deparse_comments_result(comments)
    LIB.pg_query_free_parse_result(parsed)
    return out


DOT = "ASCII_46"
RESERVED = 4


def width(b: bytes) -> int:
    return len(b.decode())


def can_break(t: list[Token], k: int) -> bool:
    """May a line break go before token k? Not inside a dotted name, not after '(' or before ')' or ','."""
    return (
        t[k].start > t[k - 1].end
        and t[k].kind not in (CLOSE, COMMA, DOT)
        and t[k - 1].kind not in (OPEN, DOT)
    )


def wrap_tokens(d: bytes, t: list[Token], a: int, b: int, head: bytes, cont: bytes, limit: int = 70) -> bytes:
    """Tokens a..b-1 after head (one space where the source had a gap), breaking before a token onto a new
    line starting with cont when the line would pass limit."""
    out = bytearray(head)
    line = 0  # where the current line starts in out
    for k in range(a, b):
        piece = d[t[k].start : t[k].end]
        sep = b" " if k > a and t[k].start > t[k - 1].end else b""
        has_text = out[line:].strip() and len(out) - line > len(cont if line else head)
        if k > a and has_text and can_break(t, k) and width(bytes(out[line:])) + len(sep) + width(piece) > limit:
            out += b"\n"
            line = len(out)
            out += cont + piece
        else:
            out += sep + piece
    return bytes(out)


def is_trigger(t: list[Token]) -> int | None:
    """The TRIGGER token of a CREATE [OR REPLACE] [CONSTRAINT | EVENT] TRIGGER, else None."""
    k = 1
    while kind(t, k) in ("OR", "REPLACE", "CONSTRAINT", "EVENT"):
        k += 1
    return k if kind(t, 0) == "CREATE" and kind(t, k) == "TRIGGER" else None


def name_open(t: list[Token], j: int) -> int | None:
    """The '(' after a name starting at token j: words joined by '.', a word being an identifier or a keyword
    that is not reserved. None if no such name and '(' follow."""

    def word(k: int) -> bool:
        return k < len(t) and (t[k].kind == "IDENT" or 0 < t[k].keyword < RESERVED)

    k = j
    if not word(k):
        return None
    k += 1
    while kind(t, k) == DOT and word(k + 1):
        k += 2
    return k if kind(t, k) == OPEN else None


def break_function_refs(d: bytes) -> bytes:
    """d with the argument types of each FUNCTION name(...) reference (COMMENT ON, REVOKE ... ON a(x), b(y),
    an opclass's FUNCTION n (types) name(...)) on a line of their own, 4 deeper than the line FUNCTION is on,
    and the ')' back at that indent. No arguments: as is. Triggers are break_trigger's."""
    t = scan(d)
    if is_trigger(t) is not None:
        return d
    out = bytearray()
    done = 0
    for i, token in enumerate(t):
        if token.kind != "FUNCTION":
            continue
        indent = b" " * line_indent(d, token.start)
        j = i + 1
        if kind(t, j) == "IF_P" and kind(t, j + 1) == "EXISTS":
            j += 2
        if kind(t, j) == "ICONST":  # a support function's number
            j += 1
        if kind(t, j) == OPEN:  # and its (lefttype, righttype)
            j = list_end(t, j) + 1
        while (open := name_open(t, j)) is not None:
            close = list_end(t, open)
            if close == len(t):
                break
            if close > open + 1 and not any(is_comment(t[k].kind) for k in range(open, close)):
                args = wrap_tokens(d, t, open + 1, close, indent + b"    ", indent + b"    ")
                out += d[done : t[open].end] + b"\n" + args + b"\n" + indent + b")"
                done = t[close].end
            if kind(t, close + 1) != COMMA:
                break
            j = close + 2
    return bytes(out + d[done:])


def break_trigger(d: bytes) -> bytes:
    """A CREATE [OR REPLACE] [CONSTRAINT | EVENT] TRIGGER with its ON clause starting a line, 4 deep, the rest
    rejoined after it (one space where the deparser had a break); EXECUTE starts one more line unless both fit
    on one, and a line past 70 columns wraps 8 deep."""
    t = scan(d)
    trigger = is_trigger(t)
    if trigger is None or any(is_comment(x.kind) for x in t):
        return d
    on = next((i for i in range(trigger, len(t)) if t[i].kind == "ON"), None)
    if on is None:
        return d
    execute = next((i for i in range(on, len(t)) if t[i].kind == "EXECUTE"), len(t))
    one = wrap_tokens(d, t, on, len(t), b"    ", b"        ", 69)  # 69: the ';'
    if execute == len(t) or b"\n" not in one:
        body = one
    else:
        body = (
            wrap_tokens(d, t, on, execute, b"    ", b"        ")
            + b"\n"
            + wrap_tokens(d, t, execute, len(t), b"    ", b"        ", 69)
        )
    return d[: t[on].start].rstrip(WS) + b"\n" + body + d[t[-1].end :]


def break_checks(d: bytes) -> bytes:
    """d with each CHECK (...) that does not fit on its line moved to a line of its own, 4 deeper than the
    line it was on (or left starting its line), its expression rejoined there (one space where the deparser
    had a break) and wrapped 4 deeper again past 70 columns."""
    t = scan(d)
    out = bytearray()
    done = 0
    i = 0
    while i < len(t):
        if t[i].kind != "CHECK" or kind(t, i + 1) != OPEN:
            i += 1
            continue
        close = list_end(t, i + 1)
        if close == len(t) or any(is_comment(t[j].kind) for j in range(i, close)):
            i += 1
            continue
        line = d.rfind(b"\n", 0, t[i].start) + 1
        line_end = d.find(b"\n", t[close].end)
        line_end = len(d) if line_end < 0 else line_end
        if b"\n" not in d[t[i].start : t[close].end] and width(d[line:line_end]) <= 70:
            i = close + 1
            continue
        starts_line = not d[line : t[i].start].strip()
        indent = b" " * (line_indent(d, t[i].start) + (0 if starts_line else 4))
        after = width(d[t[close].end : line_end])
        text = wrap_tokens(d, t, i, close + 1, indent, indent + b"    ", 70 - after)
        out += d[done : (line if starts_line else t[i].start)].rstrip(b" ")
        out += (b"" if starts_line else b"\n") + text
        done = t[close].end
        i = close + 1
    return bytes(out + d[done:])


def split_constant(body: str, first: int, rest: int) -> list[str]:
    """body (a '...' constant's text) in pieces: the first within first columns, the others within rest,
    broken after spaces, or inside a word too long for a line, never inside a '' pair."""
    first, rest = max(first, 2), max(rest, 2)  # each cut makes progress, even past the column
    pieces = [""]
    room = first
    for word in body.split(" "):
        word_sep = (" " if pieces[-1] else "") + word
        if len(pieces[-1]) + len(word_sep) + 1 <= room:  # + 1: the space a break leaves at the end
            pieces[-1] += word_sep
            continue
        if pieces[-1]:
            pieces[-1] += " "
            pieces.append("")
            room = rest
        while len(word) > room:
            cut = room
            run = len(word[:cut]) - len(word[:cut].rstrip("'"))
            if run % 2:  # keep each '' together
                cut = cut - 1 if cut > 1 else cut + 1
            pieces[-1] = word[:cut]
            pieces.append("")
            word = word[cut:]
            room = rest
        pieces[-1] = word
    return pieces


def wrap_constants(d: bytes) -> bytes:
    """d with each '...' constant whose line runs past 70 columns moved to its own line, 4 deeper (or left
    starting its line), and split into adjacent constants, one per line: Postgres joins constants separated by
    a newline."""
    out = bytearray()
    done = 0
    for tok in scan(d):
        if tok.kind != "SCONST" or d[tok.start : tok.start + 1] != b"'":
            continue
        line = d.rfind(b"\n", 0, tok.start) + 1
        line_end = d.find(b"\n", tok.end)
        line_end = len(d) if line_end < 0 else line_end
        tail = width(d[tok.end : line_end]) + (line_end == len(d))  # what follows, and the statement's ';'
        if width(d[line : tok.end]) + tail <= 70:
            continue
        starts_line = not d[line : tok.start].strip()
        indent = " " * (line_indent(d, tok.start) + (0 if starts_line else 4))
        room = 70 - len(indent) - 2  # the two quotes
        pieces = split_constant(d[tok.start + 1 : tok.end - 1].decode(), room, room)
        if len(pieces[-1]) + tail > room and room - tail >= 2 and " " in pieces[-1].strip():
            last = pieces.pop()
            pieces += split_constant(last, room - tail, room - tail)
        out += d[done : (line if starts_line else tok.start)].rstrip(b" ")
        out += (b"" if starts_line else b"\n") + indent.encode()
        out += ("'\n" + indent + "'").join(pieces).join(["'", "'"]).encode()
        done = tok.end
    return bytes(out + d[done:])


def format_statement(stmt: bytes) -> bytes:
    """One statement without its ';': the comments no argument takes, then the deparsed statement."""
    parsed = LIB.pg_query_parse_protobuf(stmt)
    check(parsed, "parse")
    t = scan(stmt)
    taken = [False] * len(t)
    opens = arg_lists(t)
    counts = [arg_count(t, open) for open in opens]
    notes = [list_notes(stmt, t, open, taken) for open in opens]
    language = clause_notes(stmt, t, opens[0], "LANGUAGE", taken) if opens else b""
    returns = clause_notes(stmt, t, opens[0], "RETURNS", taken) if opens else b""
    out = bytearray()
    for i, token in enumerate(t):
        if is_comment(token.kind) and not taken[i]:
            out += stmt[token.start : token.end] + b"\n"
    opts = DeparseOpts(pretty_print=True, indent_size=4, max_line_length=70)
    deparsed = LIB.pg_query_deparse_protobuf_opts(parsed.parse_tree, opts)
    check(deparsed, "deparse")
    query = deparsed.query
    laid_out = (
        lay_out_function(query, notes, counts, returns, language) if opens else break_function_refs(query)
    )
    out += wrap_constants(break_checks(break_trigger(laid_out)))
    LIB.pg_query_free_deparse_result(deparsed)
    LIB.pg_query_free_protobuf_parse_result(parsed)
    return bytes(out + b";\n")


def format_sql(sql: bytes) -> bytes:
    split = LIB.pg_query_split_with_parser(sql)
    check(split, "split")
    out = bytearray()
    done = 0
    for k in range(split.n_stmts):
        start = split.stmts[k].contents.stmt_location
        end = start + split.stmts[k].contents.stmt_len
        body = skip_comments(sql, start, end)
        if k > 0:
            out += b"\n"
        out += trimmed_line(sql[done:body])
        out += format_statement(sql[body:end])
        done = end + (sql[end : end + 1] == b";")
    if split.n_stmts > 0 and skip_comments(sql, done, len(sql)) > done:
        out += b"\n"
    out += trimmed_line(sql[done:])
    LIB.pg_query_free_split_result(split)
    return bytes(out)


def main() -> None:
    args = sys.argv[1:]
    as_tree = bool(args) and args[0] == "--tree"
    args = args[as_tree:]
    if args:
        try:
            with open(args[0], "rb") as f:
                sql = f.read()
        except OSError as e:
            sys.stderr.write(f"{args[0]}: {e.strerror}\n")
            sys.exit(2)
    else:
        sql = sys.stdin.buffer.read()
    sys.stdout.buffer.write(tree(sql) if as_tree else format_sql(sql))


if __name__ == "__main__":
    main()
