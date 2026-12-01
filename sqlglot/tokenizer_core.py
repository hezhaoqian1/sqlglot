from __future__ import annotations

import re
import sys
import typing as t
from enum import IntEnum, auto

from sqlglot.errors import TokenError
from sqlglot.helper import decode_unicode_escapes, seq_get

# dict lookup is faster than .upper() and .isdigit()
_CHAR_UPPER: dict[str, str] = {chr(i): chr(i).upper() for i in range(97, 123)}
_DIGIT_CHARS: frozenset[str] = frozenset("0123456789")
_DIGIT_VALUES: dict[str, int] = {c: int(c, 16) for c in "0123456789abcdefABCDEF"}
_OCTAL_CHARS: frozenset[str] = frozenset("01234567")
_SPACE_CHARS: frozenset[str] = frozenset(" \t\n\r\f\v\x1c\x1d\x1e\x1f")
_POSSESSIVE: str = "+" if sys.version_info >= (3, 11) else ""
# PostgreSQL continues a quoted string across a newline, including after a line comment.
_QUOTE_CONTINUATION = re.compile(
    r"[ \t\f\v]*(?:--[^\r\n]*)?[\r\n](?:[ \t\f\v\r\n]|--[^\r\n]*[\r\n])*'"
)


class TokenType(IntEnum):
    L_PAREN = auto()
    R_PAREN = auto()
    L_BRACKET = auto()
    R_BRACKET = auto()
    L_BRACE = auto()
    R_BRACE = auto()
    COMMA = auto()
    DOT = auto()
    DASH = auto()
    PLUS = auto()
    COLON = auto()
    DOTCOLON = auto()
    DOTCARET = auto()
    DCOLON = auto()
    DCOLONDOLLAR = auto()
    DCOLONPERCENT = auto()
    DCOLONQMARK = auto()
    DQMARK = auto()
    SEMICOLON = auto()
    STAR = auto()
    BACKSLASH = auto()
    SLASH = auto()
    LT = auto()
    LTE = auto()
    GT = auto()
    GTE = auto()
    NOT = auto()
    EQ = auto()
    NEQ = auto()
    NULLSAFE_EQ = auto()
    COLON_EQ = auto()
    COLON_GT = auto()
    NCOLON_GT = auto()
    AND = auto()
    OR = auto()
    AMP = auto()
    DPIPE = auto()
    PIPE_GT = auto()
    PIPE = auto()
    PIPE_SLASH = auto()
    DPIPE_SLASH = auto()
    CARET = auto()
    CARET_AT = auto()
    TILDE = auto()
    ARROW = auto()
    DARROW = auto()
    FARROW = auto()
    HASH = auto()
    HASH_ARROW = auto()
    DHASH_ARROW = auto()
    LR_ARROW = auto()
    LLRR_ARROW = auto()
    DAT = auto()
    AT_SIGN = auto()
    AT_QMARK = auto()
    LT_AT = auto()
    AT_GT = auto()
    DOLLAR = auto()
    PARAMETER = auto()
    SESSION = auto()
    SESSION_PARAMETER = auto()
    SESSION_USER = auto()
    DAMP = auto()
    AMP_LT = auto()
    AMP_GT = auto()
    ADJACENT = auto()
    XOR = auto()
    DSTAR = auto()
    QMARK_AMP = auto()
    QMARK_PIPE = auto()
    HASH_DASH = auto()
    EXCLAMATION = auto()

    URI_START = auto()
    STAGE_PATH = auto()

    BLOCK_START = auto()
    BLOCK_END = auto()

    SPACE = auto()
    BREAK = auto()

    STRING = auto()
    NUMBER = auto()
    IDENTIFIER = auto()
    DATABASE = auto()
    COLUMN = auto()
    COLUMN_DEF = auto()
    SCHEMA = auto()
    TABLE = auto()
    WAREHOUSE = auto()
    STAGE = auto()
    STREAM = auto()
    STREAMLIT = auto()
    VAR = auto()
    BIT_STRING = auto()
    HEX_STRING = auto()
    BYTE_STRING = auto()
    NATIONAL_RAW_STRING = auto()
    NATIONAL_STRING = auto()
    RAW_STRING = auto()
    HEREDOC_STRING = auto()
    UNICODE_STRING = auto()
    UNICODE_IDENTIFIER = auto()
    UESCAPE = auto()  # The keyword and literal fragments of a decoded identifier's escape clause

    # types
    BIT = auto()
    BOOLEAN = auto()
    TINYINT = auto()
    UTINYINT = auto()
    SMALLINT = auto()
    USMALLINT = auto()
    MEDIUMINT = auto()
    UMEDIUMINT = auto()
    INT = auto()
    UINT = auto()
    BIGINT = auto()
    UBIGINT = auto()
    BIGNUM = auto()
    INT128 = auto()
    UINT128 = auto()
    INT256 = auto()
    UINT256 = auto()
    FLOAT = auto()
    DOUBLE = auto()
    UDOUBLE = auto()
    DECIMAL = auto()
    DECIMAL32 = auto()
    DECIMAL64 = auto()
    DECIMAL128 = auto()
    DECIMAL256 = auto()
    DECFLOAT = auto()
    UDECIMAL = auto()
    BIGDECIMAL = auto()
    CHAR = auto()
    NCHAR = auto()
    VARCHAR = auto()
    NVARCHAR = auto()
    BPCHAR = auto()
    TEXT = auto()
    MEDIUMTEXT = auto()
    LONGTEXT = auto()
    BLOB = auto()
    MEDIUMBLOB = auto()
    LONGBLOB = auto()
    TINYBLOB = auto()
    TINYTEXT = auto()
    NAME = auto()
    BINARY = auto()
    VARBINARY = auto()
    JSON = auto()
    JSONB = auto()
    TIME = auto()
    TIMETZ = auto()
    TIME_NS = auto()
    TIMESTAMP = auto()
    TIMESTAMPTZ = auto()
    TIMESTAMPLTZ = auto()
    TIMESTAMPNTZ = auto()
    TIMESTAMP_S = auto()
    TIMESTAMP_MS = auto()
    TIMESTAMP_NS = auto()
    DATETIME = auto()
    DATETIME2 = auto()
    DATETIME64 = auto()
    SMALLDATETIME = auto()
    DATE = auto()
    DATE32 = auto()
    INT4RANGE = auto()
    INT4MULTIRANGE = auto()
    INT8RANGE = auto()
    INT8MULTIRANGE = auto()
    NUMRANGE = auto()
    NUMMULTIRANGE = auto()
    TSRANGE = auto()
    TSMULTIRANGE = auto()
    TSTZRANGE = auto()
    TSTZMULTIRANGE = auto()
    DATERANGE = auto()
    DATEMULTIRANGE = auto()
    UUID = auto()
    GEOGRAPHY = auto()
    GEOGRAPHYPOINT = auto()
    NULLABLE = auto()
    GEOMETRY = auto()
    HASHTYPE = auto()
    POINT = auto()
    RING = auto()
    LINESTRING = auto()
    LOCALTIME = auto()
    LOCALTIMESTAMP = auto()
    SYSTIMESTAMP = auto()
    MULTILINESTRING = auto()
    POLYGON = auto()
    MULTIPOLYGON = auto()
    HLLSKETCH = auto()
    HSTORE = auto()
    SUPER = auto()
    SERIAL = auto()
    SMALLSERIAL = auto()
    BIGSERIAL = auto()
    XML = auto()
    YEAR = auto()
    USERDEFINED = auto()
    MONEY = auto()
    SMALLMONEY = auto()
    ROWVERSION = auto()
    IMAGE = auto()
    VARIANT = auto()
    OBJECT = auto()
    REF = auto()
    INET = auto()
    IPADDRESS = auto()
    IPPREFIX = auto()
    IPV4 = auto()
    IPV6 = auto()
    ENUM = auto()
    ENUM8 = auto()
    ENUM16 = auto()
    FIXEDSTRING = auto()
    LOWCARDINALITY = auto()
    NESTED = auto()
    AGGREGATEFUNCTION = auto()
    SIMPLEAGGREGATEFUNCTION = auto()
    TDIGEST = auto()
    UNKNOWN = auto()
    VECTOR = auto()
    DYNAMIC = auto()
    VOID = auto()

    # keywords
    ALIAS = auto()
    ALTER = auto()
    ALL = auto()
    ANTI = auto()
    ANY = auto()
    APPLY = auto()
    ARRAY = auto()
    ASC = auto()
    ASOF = auto()
    ATTACH = auto()
    AUTO_INCREMENT = auto()
    BEGIN = auto()
    BETWEEN = auto()
    BULK_COLLECT_INTO = auto()
    CACHE = auto()
    CASE = auto()
    CHARACTER_SET = auto()
    CLUSTER_BY = auto()
    COLLATE = auto()
    COMMAND = auto()
    COMMENT = auto()
    COMMIT = auto()
    CONNECT = auto()
    CONNECT_BY = auto()
    CONSTRAINT = auto()
    COPY = auto()
    CREATE = auto()
    CROSS = auto()
    CUBE = auto()
    CURRENT_DATE = auto()
    CURRENT_DATETIME = auto()
    CURRENT_SCHEMA = auto()
    CURRENT_TIME = auto()
    CURRENT_TIMESTAMP = auto()
    CURRENT_USER = auto()
    CURRENT_USER_ID = auto()
    CURRENT_ROLE = auto()
    CURRENT_CATALOG = auto()
    DECLARE = auto()
    DEFAULT = auto()
    DELETE = auto()
    DESC = auto()
    DESCRIBE = auto()
    DETACH = auto()
    DISCONNECT = auto()
    DICTIONARY = auto()
    DISTINCT = auto()
    DISTRIBUTE_BY = auto()
    DIV = auto()
    DROP = auto()
    ELSE = auto()
    END = auto()
    ESCAPE = auto()
    EXCEPT = auto()
    EXECUTE = auto()
    EXISTS = auto()
    FALSE = auto()
    FETCH = auto()
    FILE = auto()
    FILE_FORMAT = auto()
    FILTER = auto()
    FINAL = auto()
    FIRST = auto()
    FOR = auto()
    FORCE = auto()
    FOREIGN_KEY = auto()
    FORMAT = auto()
    FROM = auto()
    FULL = auto()
    FUNCTION = auto()
    GET = auto()
    GLOB = auto()
    GLOBAL = auto()
    GRANT = auto()
    GROUP_BY = auto()
    GROUPING_SETS = auto()
    HAVING = auto()
    HINT = auto()
    IGNORE = auto()
    ILIKE = auto()
    IN = auto()
    INDEX = auto()
    INDEXED_BY = auto()
    INNER = auto()
    INSERT = auto()
    INSTALL = auto()
    INTEGRATION = auto()
    INTERSECT = auto()
    INTERVAL = auto()
    INTO = auto()
    INTRODUCER = auto()
    IRLIKE = auto()
    IS = auto()
    ISNULL = auto()
    JOIN = auto()
    JOIN_MARKER = auto()
    KEEP = auto()
    KEY = auto()
    KILL = auto()
    LANGUAGE = auto()
    LATERAL = auto()
    LEFT = auto()
    LIKE = auto()
    LIMIT = auto()
    LIST = auto()
    LOAD = auto()
    LOCK = auto()
    MAP = auto()
    MATCH = auto()
    MATCH_CONDITION = auto()
    MATCH_RECOGNIZE = auto()
    MEMBER_OF = auto()
    MERGE = auto()
    MOD = auto()
    MODEL = auto()
    NATURAL = auto()
    NEXT = auto()
    NOTHING = auto()
    NOTNULL = auto()
    NULL = auto()
    OBJECT_IDENTIFIER = auto()
    OFFSET = auto()
    ON = auto()
    ONLY = auto()
    OPERATOR = auto()
    ORDER_BY = auto()
    ORDER_SIBLINGS_BY = auto()
    ORDERED = auto()
    ORDINALITY = auto()
    OUT = auto()
    INOUT = auto()
    OUTER = auto()
    OVER = auto()
    OVERLAPS = auto()
    OVERWRITE = auto()
    PACKAGE = auto()
    PARTITION = auto()
    PARTITION_BY = auto()
    PASTE = auto()
    PERCENT = auto()
    PIVOT = auto()
    PLACEHOLDER = auto()
    POLICY = auto()
    POOL = auto()
    POSITIONAL = auto()
    PRAGMA = auto()
    PREWHERE = auto()
    PRIMARY_KEY = auto()
    PROCEDURE = auto()
    PROPERTIES = auto()
    PROJECTION = auto()
    PSEUDO_TYPE = auto()
    PUT = auto()
    QUALIFY = auto()
    QUOTE = auto()
    QDCOLON = auto()
    RANGE = auto()
    RECURSIVE = auto()
    REFRESH = auto()
    RENAME = auto()
    REPLACE = auto()
    RETURNING = auto()
    REVOKE = auto()
    REFERENCES = auto()
    RIGHT = auto()
    RLIKE = auto()
    ROLE = auto()
    ROLLBACK = auto()
    ROLLUP = auto()
    ROW = auto()
    ROWS = auto()
    RULE = auto()
    SELECT = auto()
    SEMI = auto()
    SEPARATOR = auto()
    SEQUENCE = auto()
    SERDE_PROPERTIES = auto()
    SET = auto()
    SETTINGS = auto()
    SHOW = auto()
    SIMILAR_TO = auto()
    SOME = auto()
    SORT_BY = auto()
    SOUNDS_LIKE = auto()
    SQL_SECURITY = auto()
    START_WITH = auto()
    STORAGE_INTEGRATION = auto()
    STRAIGHT_JOIN = auto()
    STRUCT = auto()
    SUMMARIZE = auto()
    TABLE_SAMPLE = auto()
    TAG = auto()
    TEMPORARY = auto()
    TOP = auto()
    THEN = auto()
    TRUE = auto()
    TRUNCATE = auto()
    TRIGGER = auto()
    TYPE = auto()
    UNCACHE = auto()
    UNDROP = auto()
    UNION = auto()
    UNNEST = auto()
    UNPIVOT = auto()
    UPDATE = auto()
    USE = auto()
    USING = auto()
    VALUES = auto()
    VARIADIC = auto()
    VIEW = auto()
    SEMANTIC_VIEW = auto()
    VOLATILE = auto()
    VOLUME = auto()
    WHEN = auto()
    WHERE = auto()
    WINDOW = auto()
    WITH = auto()
    UNIQUE = auto()
    UTC_DATE = auto()
    UTC_TIME = auto()
    UTC_TIMESTAMP = auto()
    OPTION = auto()
    SINK = auto()
    SOURCE = auto()
    ANALYZE = auto()
    OPTIMIZE = auto()
    NAMESPACE = auto()
    EXPORT = auto()

    # sentinels
    HIVE_TOKEN_STREAM = auto()
    SENTINEL = auto()

    def __str__(self) -> str:
        return f"TokenType.{self.name}"


class Token:
    # mypyc doesn't expose slots
    _attrs: t.ClassVar[tuple[str, ...]] = (
        "token_type",
        "text",
        "line",
        "col",
        "start",
        "end",
        "comments",
    )
    __slots__ = _attrs

    @classmethod
    def number(cls, number: int) -> Token:
        """Returns a NUMBER token with `number` as its text."""
        return cls(TokenType.NUMBER, str(number))

    @classmethod
    def string(cls, string: str) -> Token:
        """Returns a STRING token with `string` as its text."""
        return cls(TokenType.STRING, string)

    @classmethod
    def identifier(cls, identifier: str) -> Token:
        """Returns an IDENTIFIER token with `identifier` as its text."""
        return cls(TokenType.IDENTIFIER, identifier)

    @classmethod
    def var(cls, var: str) -> Token:
        """Returns an VAR token with `var` as its text."""
        return cls(TokenType.VAR, var)

    def __init__(
        self,
        token_type: TokenType,
        text: str,
        line: int = 1,
        col: int = 1,
        start: int = 0,
        end: int = 0,
        comments: list[str] | None = None,
    ) -> None:
        self.token_type = token_type
        self.text = text
        self.line = line
        self.col = col
        self.start = start
        self.end = end
        self.comments = [] if comments is None else comments

    def __bool__(self) -> bool:
        return self.token_type != TokenType.SENTINEL

    def __repr__(self) -> str:
        attributes = ", ".join(
            f"{k}: TokenType.{self.token_type.name}"
            if k == "token_type"
            else f"{k}: {getattr(self, k)}"
            for k in self._attrs
        )
        return f"<Token {attributes}>"


_NON_OPERATOR_COMMENT_TOKENS = (
    TokenType.STAGE_PATH,
    TokenType.URI_START,
    TokenType.BLOCK_START,
    TokenType.BLOCK_END,
    TokenType.HINT,
)


class _CoreTables:
    __slots__ = (
        "comment_starts_by_char",
        "nested_comment_starts",
        "var_re",
        "fast_re",
        "trie_word_heads",
        "has_var_single",
    )

    def __init__(
        self,
        comment_starts_by_char: dict[str, tuple[str, ...]],
        nested_comment_starts: dict[str, str],
        var_re: re.Pattern[str],
        fast_re: re.Pattern[str],
        trie_word_heads: frozenset[str],
        has_var_single: bool,
    ) -> None:
        self.comment_starts_by_char = comment_starts_by_char
        self.nested_comment_starts = nested_comment_starts
        self.var_re = var_re
        self.fast_re = fast_re
        self.trie_word_heads = trie_word_heads
        self.has_var_single = has_var_single


def _copy_trie(trie: dict[t.Any, t.Any]) -> dict[t.Any, t.Any]:
    return {k: _copy_trie(v) if isinstance(v, dict) else v for k, v in trie.items()}


class _CacheEntry:
    __slots__ = (
        "single_tokens",
        "quotes",
        "format_strings",
        "identifiers",
        "comments",
        "string_escapes",
        "commands",
        "var_single_tokens",
        "keyword_trie",
        "tables",
    )

    def __init__(
        self,
        single_tokens: dict[str, TokenType],
        quotes: dict[str, str],
        format_strings: dict[str, tuple[str, TokenType]],
        identifiers: dict[str, str],
        comments: dict[str, str | None],
        string_escapes: set[str],
        commands: set[TokenType],
        var_single_tokens: set[str],
        keyword_trie: dict[t.Any, t.Any],
        tables: _CoreTables,
    ) -> None:
        self.single_tokens = single_tokens
        self.quotes = quotes
        self.format_strings = format_strings
        self.identifiers = identifiers
        self.comments = comments
        self.string_escapes = string_escapes
        self.commands = commands
        self.var_single_tokens = var_single_tokens
        self.keyword_trie = keyword_trie
        self.tables = tables


_CORE_TABLES_CACHE: dict[
    tuple[int, int, int, int, int, int, int, int, int, bool, bool],
    _CacheEntry,
] = {}


def _get_core_tables(
    single_tokens: dict[str, TokenType],
    quotes: dict[str, str],
    format_strings: dict[str, tuple[str, TokenType]],
    identifiers: dict[str, str],
    comments: dict[str, str | None],
    string_escapes: set[str],
    commands: set[TokenType],
    var_single_tokens: set[str],
    keyword_trie: dict[t.Any, t.Any],
    numbers_can_have_decimals: bool,
    has_str_backslash: bool,
) -> _CoreTables:
    key = (
        id(single_tokens),
        id(quotes),
        id(format_strings),
        id(identifiers),
        id(comments),
        id(string_escapes),
        id(commands),
        id(var_single_tokens),
        id(keyword_trie),
        numbers_can_have_decimals,
        has_str_backslash,
    )
    cached = _CORE_TABLES_CACHE.get(key)
    if (
        cached is not None
        and single_tokens == cached.single_tokens
        and quotes == cached.quotes
        and format_strings == cached.format_strings
        and identifiers == cached.identifiers
        and comments == cached.comments
        and string_escapes == cached.string_escapes
        and commands == cached.commands
        and var_single_tokens == cached.var_single_tokens
        and keyword_trie == cached.keyword_trie
    ):
        return cached.tables

    comment_starts: dict[str, list[str]] = {}
    nested_comment_starts: dict[str, str] = {}
    for cs, ce in comments.items():
        if cs:
            comment_starts.setdefault(cs[0], []).append(cs)
            if ce:
                for other_cs, other_ce in comments.items():
                    if (
                        other_cs
                        and other_ce == ce
                        and len(other_cs) < len(cs)
                        and cs.startswith(other_cs)
                        and (
                            cs not in nested_comment_starts
                            or len(other_cs) < len(nested_comment_starts[cs])
                        )
                    ):
                        nested_comment_starts[cs] = other_cs
    comment_starts_by_char: dict[str, tuple[str, ...]] = {
        ch: tuple(sorted(starts, key=len, reverse=True)) for ch, starts in comment_starts.items()
    }

    pure_single_tokens: dict[str, TokenType] = {}
    safe_trie_single: list[str] = []
    all_single: set[str] = set()
    for ch, tt in single_tokens.items():
        if len(ch) == 1:
            all_single.add(ch)
            if (
                ch not in _DIGIT_CHARS
                and ch not in identifiers
                and ch not in quotes
                and ch not in format_strings
                and ch not in comments
                and tt not in commands
                and tt != TokenType.SEMICOLON
                and not ch.isspace()
            ):
                ch_upper = _CHAR_UPPER.get(ch, ch)
                if ch not in keyword_trie and ch_upper not in keyword_trie:
                    pure_single_tokens[ch] = tt
                elif ch == ch_upper:
                    sub = keyword_trie.get(ch)
                    if (
                        isinstance(sub, dict)
                        and 0 not in sub
                        and not any(
                            isinstance(k, str) and (k.isalnum() or k == "_" or k.isspace())
                            for k in sub
                        )
                    ):
                        safe_trie_single.append(ch)

    pure_quotes: list[tuple[str, bool]] = []
    if TokenType.STRING not in commands:
        for q, q_end in quotes.items():
            if (
                len(q) == 1
                and q == q_end
                and q not in _DIGIT_CHARS
                and q not in identifiers
                and q not in comments
                and not q.isspace()
                and q == _CHAR_UPPER.get(q, q)
            ):
                sub = keyword_trie.get(q)
                if isinstance(sub, dict) and 0 in sub:
                    if len(sub) == 1:
                        pure_quotes.append((q, q in string_escapes))
                    elif len(sub) == 2 and q in sub:
                        sub2 = sub[q]
                        if (
                            isinstance(sub2, dict)
                            and 0 not in sub2
                            and len(sub2) == 1
                            and q in sub2
                        ):
                            pure_quotes.append((q, True))

    var_stop = all_single - var_single_tokens
    var_re = re.compile(r"[^\s" + "".join(re.escape(c) for c in sorted(var_stop)) + "]+")
    has_var_single = bool(var_single_tokens & all_single)

    trie_word_heads_set: set[str] = set()
    fast_word_enabled = not any(c != c.lower() for c in all_single)
    stack: list[tuple[dict[t.Any, t.Any], str]] = [(keyword_trie, "")]
    while stack:
        node, prefix = stack.pop()
        for k, v in node.items():
            if k == 0:
                if not prefix:
                    fast_word_enabled = False
                    continue
                first = prefix[0]
                if (
                    first in all_single
                    or first in _DIGIT_CHARS
                    or first in identifiers
                    or first.isspace()
                ):
                    continue
                if not prefix.isascii():
                    fast_word_enabled = False
                    continue
                stop_idx = -1
                for idx, ch in enumerate(prefix):
                    if ch in all_single or ch.isspace():
                        stop_idx = idx
                        break
                if stop_idx == -1:
                    fast_word_enabled = False
                else:
                    trie_word_heads_set.add(prefix[:stop_idx].upper())
            elif isinstance(v, dict):
                stack.append((v, prefix + str(k)))

    p = _POSSESSIVE
    branches: list[str] = []

    # Group 1: plain identifiers and single-word keywords (hottest branch)
    if fast_word_enabled:
        ident_1 = {c for c in identifiers if len(c) == 1}
        quote_1 = {q for q in quotes if len(q) == 1}
        word_no_start = all_single | set(_DIGIT_CHARS) | ident_1 | quote_1
        ws_esc = "".join(re.escape(c) for c in sorted(word_no_start))
        wc_esc = "".join(re.escape(c) for c in sorted(all_single))
        branches.append(rf"([^\s{ws_esc}][^\s{wc_esc}]*{p})")
    else:
        branches.append("((?!))")

    # Group 2: pure single-character punctuation (single char-class lookup)
    if pure_single_tokens:
        ps_esc = "".join(re.escape(c) for c in sorted(pure_single_tokens))
        branches.append(f"([{ps_esc}])")
    else:
        branches.append("((?!))")

    # Group 3: pure numbers (integers and optionally simple decimals)
    if TokenType.NUMBER not in commands:
        if numbers_can_have_decimals:
            branches.append(
                rf"([0-9]+{p}(?:\.[0-9]*{p})?)(?=[ \t\n\r,);+\-*/=<>!|&%:~^\]}}\[(]|\Z)"
            )
        else:
            branches.append(rf"([0-9]+{p})(?=[ \t\n\r,);+\-*/=<>!|&%:~^\]}}\[(]|\Z)")
    else:
        branches.append("((?!))")

    # Group 4: LF / CRLF newline
    branches.append(r"(\r?\n)")

    # Group 5: trie-safe single-char operators (e.g. '=', '+', '>', '<', '-') followed by safe char
    if safe_trie_single:
        st_esc = "".join(re.escape(c) for c in sorted(safe_trie_single))
        branches.append(rf"([{st_esc}])(?=[ \t\n\r0-9A-Za-z_]|\Z)")
    else:
        branches.append("((?!))")

    # Groups 6 & 7: pure single-line single-character quoted strings (up to 2 quote chars, e.g. ' and ")
    bs_esc = r"\\" if has_str_backslash else ""
    for i in range(2):
        if i < len(pure_quotes):
            q, need_neg_look = pure_quotes[i]
            q_esc = re.escape(q)
            neg_look = f"(?!{q_esc})" if need_neg_look else ""
            branches.append(rf"{q_esc}([^{q_esc}{bs_esc}\n\r]*{p}){q_esc}{neg_look}")
        else:
            branches.append("((?!))")

    # Group 8: fallback sentinel (matches after skipping spaces/tabs with zero backtracking)
    branches.append("()")

    fast_re = re.compile(rf"[ \t]*{p}(?:" + "|".join(branches) + ")")

    tables = _CoreTables(
        comment_starts_by_char=comment_starts_by_char,
        nested_comment_starts=nested_comment_starts,
        var_re=var_re,
        fast_re=fast_re,
        trie_word_heads=frozenset(trie_word_heads_set),
        has_var_single=has_var_single,
    )
    if len(_CORE_TABLES_CACHE) >= 256:
        _CORE_TABLES_CACHE.clear()
    _CORE_TABLES_CACHE[key] = _CacheEntry(
        single_tokens=dict(single_tokens),
        quotes=dict(quotes),
        format_strings=dict(format_strings),
        identifiers=dict(identifiers),
        comments=dict(comments),
        string_escapes=set(string_escapes),
        commands=set(commands),
        var_single_tokens=set(var_single_tokens),
        keyword_trie=_copy_trie(keyword_trie),
        tables=tables,
    )
    return tables


class TokenizerCore:
    __slots__ = (
        "sql",
        "size",
        "tokens",
        "_start",
        "_current",
        "_line",
        "_col",
        "_comments",
        "_char",
        "_end",
        "_peek",
        "_prev_token_line",
        "_prev_has_comments",
        "_has_unicode_identifiers",
        "_comment_starts_by_char",
        "_nested_comment_starts",
        "_var_re",
        "_fast_re",
        "_trie_word_heads",
        "_has_var_single",
        "single_tokens",
        "keywords",
        "quotes",
        "format_strings",
        "identifiers",
        "comments",
        "string_escapes",
        "byte_string_escapes",
        "identifier_escapes",
        "commands",
        "command_prefix_tokens",
        "nested_comments",
        "dash_comment_requires_boundary",
        "comments_terminate_at_newline_only",
        "hint_start",
        "tokens_preceding_hint",
        "has_bit_strings",
        "has_hex_strings",
        "numeric_literals",
        "var_single_tokens",
        "string_escapes_allowed_in_raw_strings",
        "heredoc_tag_is_identifier",
        "heredoc_string_alternative",
        "keyword_trie",
        "numbers_can_be_underscore_separated",
        "numbers_can_have_decimals",
        "identifiers_can_start_with_digit",
        "unescaped_sequences",
        "numeric_escapes",
        "drop_unknown_escapes",
        "numeric_escapes_are_bytes",
        "byte_strings_are_bytes",
        "lone_surrogate_replacement",
        "unquoted_path_terminators",
    )

    def __init__(
        self,
        single_tokens: dict[str, TokenType],
        keywords: dict[str, TokenType],
        quotes: dict[str, str],
        format_strings: dict[str, tuple[str, TokenType]],
        identifiers: dict[str, str],
        comments: dict[str, str | None],
        string_escapes: set[str],
        byte_string_escapes: set[str],
        identifier_escapes: set[str],
        commands: set[TokenType],
        command_prefix_tokens: set[TokenType],
        nested_comments: bool,
        dash_comment_requires_boundary: bool,
        comments_terminate_at_newline_only: bool,
        hint_start: str,
        tokens_preceding_hint: set[TokenType],
        has_bit_strings: bool,
        has_hex_strings: bool,
        numeric_literals: dict[str, str],
        var_single_tokens: set[str],
        string_escapes_allowed_in_raw_strings: bool,
        heredoc_tag_is_identifier: bool,
        heredoc_string_alternative: TokenType,
        keyword_trie: dict,
        numbers_can_be_underscore_separated: bool,
        numbers_can_have_decimals: bool,
        identifiers_can_start_with_digit: bool,
        unescaped_sequences: dict[str, str],
        numeric_escapes: dict[str, tuple[int, int, int, int]],
        drop_unknown_escapes: bool,
        numeric_escapes_are_bytes: bool,
        byte_strings_are_bytes: bool,
        lone_surrogate_replacement: str,
        unquoted_path_terminators: set[str],
    ) -> None:
        self.single_tokens = single_tokens
        self.keywords = keywords
        self.quotes = quotes
        self.format_strings = format_strings
        self.identifiers = identifiers
        self.comments = comments
        self.string_escapes = string_escapes
        self.byte_string_escapes = byte_string_escapes
        self.identifier_escapes = identifier_escapes
        self.commands = commands
        self.command_prefix_tokens = command_prefix_tokens
        self.nested_comments = nested_comments
        self.dash_comment_requires_boundary = dash_comment_requires_boundary
        self.comments_terminate_at_newline_only = comments_terminate_at_newline_only
        self.hint_start = hint_start
        self.tokens_preceding_hint = tokens_preceding_hint
        self.has_bit_strings = has_bit_strings
        self.has_hex_strings = has_hex_strings
        self.numeric_literals = numeric_literals
        self.var_single_tokens = var_single_tokens
        self.string_escapes_allowed_in_raw_strings = string_escapes_allowed_in_raw_strings
        self.heredoc_tag_is_identifier = heredoc_tag_is_identifier
        self.heredoc_string_alternative = heredoc_string_alternative
        self.keyword_trie = keyword_trie
        self.numbers_can_be_underscore_separated = numbers_can_be_underscore_separated
        self.numbers_can_have_decimals = numbers_can_have_decimals
        self.identifiers_can_start_with_digit = identifiers_can_start_with_digit
        self.unescaped_sequences = unescaped_sequences
        self.numeric_escapes = numeric_escapes
        self.drop_unknown_escapes = drop_unknown_escapes
        self.numeric_escapes_are_bytes = numeric_escapes_are_bytes
        self.byte_strings_are_bytes = byte_strings_are_bytes
        self.lone_surrogate_replacement = lone_surrogate_replacement
        self.unquoted_path_terminators = unquoted_path_terminators
        self.sql = ""
        self.size = 0
        self.tokens: list[Token] = []
        self._start = 0
        self._current = 0
        self._line = 1
        self._col = 0
        self._comments: list[str] = []
        self._char = ""
        self._end = False
        self._peek = ""
        self._prev_token_line = -1
        self._prev_has_comments = False
        self._has_unicode_identifiers = False
        tables = _get_core_tables(
            single_tokens,
            quotes,
            format_strings,
            identifiers,
            comments,
            string_escapes,
            commands,
            var_single_tokens,
            keyword_trie,
            numbers_can_have_decimals,
            bool(unescaped_sequences or "\\" in string_escapes),
        )
        self._comment_starts_by_char = tables.comment_starts_by_char
        self._nested_comment_starts = tables.nested_comment_starts
        self._var_re = tables.var_re
        self._fast_re = tables.fast_re
        self._trie_word_heads = tables.trie_word_heads
        self._has_var_single = tables.has_var_single

    def reset(self) -> None:
        self.sql = ""
        self.size = 0
        self.tokens = []
        self._start = 0
        self._current = 0
        self._line = 1
        self._col = 0
        self._comments = []
        self._char = ""
        self._end = False
        self._peek = ""
        self._prev_token_line = -1
        self._prev_has_comments = False
        self._has_unicode_identifiers = False

    def tokenize(self, sql: str) -> list[Token]:
        """Returns a list of tokens corresponding to the SQL string `sql`."""
        self.reset()
        self.sql = sql
        self.size = len(sql)

        try:
            self._scan()
        except Exception as e:
            start = max(self._current - 50, 0)
            end = min(self._current + 50, self.size - 1)
            context = self.sql[start:end]
            raise TokenError(f"Error tokenizing '{context}'", start=start, end=end) from e
        finally:
            if self._has_unicode_identifiers:
                self._decode_unicode_identifiers()
        return self.tokens

    def _decode_unicode_identifiers(self) -> None:
        # UESCAPE follows the identifier and may be separated from it by comments.
        tokens = self.tokens
        self.tokens = []
        for i, token in enumerate(tokens):
            if token.token_type != TokenType.UNICODE_IDENTIFIER:
                self.tokens.append(token)
                continue

            escape = "\\"
            keyword = seq_get(tokens, i + 1)
            if (
                keyword
                and keyword.token_type == TokenType.VAR
                and keyword.text.upper() == "UESCAPE"
            ):
                literal = seq_get(tokens, i + 2)
                if not literal or literal.token_type not in (
                    TokenType.STRING,
                    TokenType.BYTE_STRING,
                    TokenType.HEREDOC_STRING,
                ):
                    raise TokenError(
                        "UESCAPE must be followed by a string literal",
                        start=keyword.start,
                        end=keyword.end + 1,
                    )
                escape = literal.text
                last = literal
                j = i + 3
                while j < len(tokens) and tokens[j].token_type == TokenType.UESCAPE:
                    last = tokens[j]
                    escape += last.text
                    j += 1
                if (
                    len(escape) != 1
                    or not escape.isascii()
                    or escape in _DIGIT_VALUES
                    or escape in "+'\" \t\n\r\v\f\0"
                ):
                    raise TokenError(
                        "Invalid Unicode escape character", start=literal.start, end=last.end + 1
                    )
                keyword.token_type = literal.token_type = TokenType.UESCAPE

            try:
                token.text = decode_unicode_escapes(token.text, escape, strict=True)
                if not token.text or "\0" in token.text:
                    raise ValueError("Empty or null-containing identifier")
            except ValueError as e:
                raise TokenError(
                    "Invalid Unicode identifier", start=token.start, end=token.end + 1
                ) from e
            token.token_type = TokenType.IDENTIFIER
            self.tokens.append(token)

    def _scan(self, check_semicolon: bool = False) -> None:
        sql = self.sql
        size = self.size
        identifiers = self.identifiers
        digit_chars = _DIGIT_CHARS

        if check_semicolon:
            while size and not self._end:
                current = self._current

                while current < size:
                    char = sql[current]

                    if char == " " or char == "\t":
                        current += 1
                    else:
                        break

                offset = current - self._current if current > self._current else 1

                self._start = current
                self._advance(offset)

                char = self._char
                if not (char in _SPACE_CHARS or (char > "\x7f" and char.isspace())):
                    if char in digit_chars:
                        self._scan_number()
                    elif char in identifiers:
                        self._scan_identifier(identifiers[char])
                    else:
                        self._scan_keywords()

                if self._peek == ";":
                    break

            if self.tokens and self._comments:
                self.tokens[-1].comments.extend(self._comments)
                self._comments = []
                self._prev_has_comments = True
            return

        if not size or self._end:
            if self.tokens and self._comments:
                self.tokens[-1].comments.extend(self._comments)
                self._comments = []
                self._prev_has_comments = True
            return

        space_chars = _SPACE_CHARS
        single_tokens = self.single_tokens
        var_single_tokens = self.var_single_tokens
        has_var_single = self._has_var_single
        keywords = self.keywords
        commands = self.commands
        trie_word_heads = self._trie_word_heads
        fast_match = self._fast_re.match
        tokens = self.tokens
        tokens_append = tokens.append
        token_cls = Token
        tok_number = TokenType.NUMBER
        tok_string = TokenType.STRING
        tok_var = TokenType.VAR
        tok_parameter = TokenType.PARAMETER

        current = self._current
        line = self._line
        col = self._col
        prev_char = self._char
        prev_token_line = self._prev_token_line
        has_comments = bool(self._comments) or self._prev_has_comments
        prev_is_param = bool(tokens) and tokens[-1].token_type == tok_parameter

        while current < size:
            if (
                not has_comments
                and not self._has_unicode_identifiers
                and prev_char != "\n"
                and prev_char != "\r"
            ):
                line_start = current - col
                while current < size:
                    m = fast_match(sql, current)
                    if m is None:
                        col = current - line_start
                        prev_char = ""
                        break
                    g = m.lastindex
                    end = m.end()
                    if g == 1:
                        text = m.group(1)
                        start = end - len(text)
                        if has_var_single and end < size and sql[end] in var_single_tokens:
                            current = start
                            col = start - line_start
                            prev_char = ""
                            break
                        text_upper = text.upper()
                        if not prev_is_param and text_upper in trie_word_heads:
                            current = start
                            col = start - line_start
                            prev_char = ""
                            break
                        tt = tok_var if prev_is_param else keywords.get(text_upper, tok_var)
                        if tt in commands:
                            current = start
                            col = start - line_start
                            prev_char = ""
                            break
                        tokens_append(
                            token_cls(tt, text, line, end - line_start, start, end - 1, [])
                        )
                        prev_token_line = line
                        prev_is_param = tt == tok_parameter
                        current = end
                    elif g == 2 or g == 5:
                        text = sql[end - 1]
                        tt = single_tokens[text]
                        tokens_append(
                            token_cls(tt, text, line, end - line_start, end - 1, end - 1, [])
                        )
                        prev_token_line = line
                        prev_is_param = tt == tok_parameter
                        current = end
                    elif g == 3:
                        text = m.group(3)
                        start = end - len(text)
                        if prev_is_param and "." in text:
                            current = start
                            col = start - line_start
                            prev_char = ""
                            break
                        tokens_append(
                            token_cls(tok_number, text, line, end - line_start, start, end - 1, [])
                        )
                        prev_token_line = line
                        prev_is_param = False
                        current = end
                    elif g == 4:
                        line += 1
                        line_start = end
                        current = end
                    elif g == 6 or g == 7:
                        text = m.group(6) if g == 6 else m.group(7)
                        start = end - len(text) - 2
                        tokens_append(
                            token_cls(tok_string, text, line, end - line_start, start, end - 1, [])
                        )
                        prev_token_line = line
                        prev_is_param = False
                        current = end
                    else:
                        current = end
                        col = end - line_start
                        prev_char = ""
                        break
                else:
                    col = current - line_start
                    prev_char = sql[current - 1] if current > 0 else ""
                    break

                if current >= size:
                    prev_char = sql[current - 1] if current > 0 else ""
                    break

            c = sql[current]
            if (
                c in space_chars
                or (c > "\x7f" and c.isspace())
                or prev_char == "\n"
                or prev_char == "\r"
            ):
                while True:
                    if c == " " or c == "\t":
                        ws_start = current
                        current += 1
                        while current < size:
                            nxt = sql[current]
                            if nxt == " " or nxt == "\t":
                                current += 1
                            else:
                                break
                        run_len = current - ws_start
                        if prev_char == "\n" or prev_char == "\r":
                            line += 1
                            col = run_len
                        else:
                            col += run_len
                        prev_char = sql[current - 1]
                        if current >= size:
                            break
                        c = sql[current]
                    elif c == "\n":
                        if prev_char == "\n":
                            line += 1
                            col = 1
                        elif prev_char != "\r":
                            col += 1
                        prev_char = "\n"
                        current += 1
                        if current >= size:
                            break
                        c = sql[current]
                    elif c == "\r":
                        if prev_char == "\n" or prev_char == "\r":
                            line += 1
                            col = 1
                        else:
                            col += 1
                        prev_char = "\r"
                        current += 1
                        if current >= size:
                            break
                        c = sql[current]
                    elif c in space_chars or (c > "\x7f" and c.isspace()):
                        if prev_char == "\n" or prev_char == "\r":
                            line += 1
                            col = 1
                        else:
                            col += 1
                        prev_char = c
                        current += 1
                        if current >= size:
                            break
                        c = sql[current]
                    else:
                        if prev_char == "\n" or prev_char == "\r":
                            line += 1
                            col = 0
                            prev_char = ""
                        break
                if current >= size:
                    break

            start = current
            current = start + 1
            col += 1
            self._start = start
            self._current = current
            self._line = line
            self._col = col
            self._end = current >= size
            self._char = c
            self._peek = "" if self._end else sql[current]
            self._prev_token_line = prev_token_line

            if c in digit_chars:
                self._scan_number()
            elif c in identifiers:
                self._scan_identifier(identifiers[c])
            else:
                self._scan_keywords()

            current = self._current
            line = self._line
            col = self._col
            prev_char = self._char
            prev_token_line = self._prev_token_line
            tokens = self.tokens
            tokens_append = tokens.append
            has_comments = bool(self._comments) or self._prev_has_comments
            prev_is_param = bool(tokens) and tokens[-1].token_type == tok_parameter

        self._current = current
        self._line = line
        self._col = col
        self._end = current >= size
        self._char = prev_char
        self._peek = "" if self._end else sql[current]
        self._prev_token_line = prev_token_line

        if tokens and self._comments:
            tokens[-1].comments.extend(self._comments)
            self._comments = []
            self._prev_has_comments = True

    def _chars(self, size: int) -> str:
        if size == 1:
            return self._char

        start = self._current - 1
        end = start + size

        return self.sql[start:end] if end <= self.size else ""

    def _advance(self, i: int = 1, alnum: bool = False) -> None:
        char = self._char

        if char == "\n" or char == "\r":
            # Ensures we don't count an extra line if we get a \r\n line break sequence
            if not (char == "\r" and self._peek == "\n"):
                self._col = i
                self._line += 1
        else:
            self._col += i

        self._current += i
        sql = self.sql
        size = self.size
        self._end = self._current >= size
        self._char = sql[self._current - 1]
        self._peek = "" if self._end else sql[self._current]

        if alnum and self._char.isalnum():
            # Cache to local variables instead of attributes for better performance
            _col = self._col
            _current = self._current
            _end = self._end
            _peek = self._peek

            while _peek.isalnum():
                _col += 1
                _current += 1
                _end = _current >= size
                _peek = "" if _end else sql[_current]

            self._col = _col
            self._current = _current
            self._end = _end
            self._peek = _peek
            self._char = sql[_current - 1]

    @property
    def _text(self) -> str:
        return self.sql[self._start : self._current]

    def _add(self, token_type: TokenType, text: str | None = None) -> None:
        self._prev_token_line = self._line

        comments = self._comments
        tokens = self.tokens
        if comments and token_type == TokenType.SEMICOLON and tokens:
            tokens[-1].comments.extend(comments)
            comments = []
            self._comments = []
            self._prev_has_comments = True

        if tokens and (comments or self._prev_has_comments):
            prev = tokens[-1]
            if prev.token_type not in self.commands and not (
                len(tokens) >= 2 and tokens[-2].token_type == TokenType.PARAMETER
            ):
                sql = self.sql
                keyword = (
                    f"{sql[prev.start : prev.end + 1]} {sql[self._start : self._current]}".upper()
                )
                if keyword in self.keywords:
                    tokens.pop()
                    prev.comments.extend(comments)
                    comments = prev.comments
                    self._start = prev.start
                    token_type, text = self.keywords[keyword], keyword

        if text is None:
            text = self.sql[self._start : self._current]

        if comments:
            tokens.append(
                Token(
                    token_type,
                    text,
                    self._line,
                    self._col,
                    self._start,
                    self._current - 1,
                    comments,
                )
            )
            self._comments = []
            self._prev_has_comments = True
        else:
            tokens.append(
                Token(
                    token_type,
                    text,
                    self._line,
                    self._col,
                    self._start,
                    self._current - 1,
                )
            )
            self._prev_has_comments = False

        # If we have either a semicolon or a begin token before the command's token, we'll parse
        # whatever follows the command's token as a string
        if (
            token_type in self.commands
            and self._peek != ";"
            and (len(tokens) == 1 or tokens[-2].token_type in self.command_prefix_tokens)
        ):
            start = self._current
            count = len(tokens)
            cmd_comment_count = len(self.tokens[-1].comments)
            self._scan(check_semicolon=True)
            self.tokens = self.tokens[:count]
            del self.tokens[-1].comments[cmd_comment_count:]
            self._comments = []
            self._prev_has_comments = bool(self.tokens[-1].comments)
            text = self.sql[start : self._current].strip()
            if text:
                self._add(TokenType.STRING, text)

    def _scan_keywords(self) -> None:
        sql = self.sql
        sql_size = self.size
        single_tokens = self.single_tokens
        char_upper = _CHAR_UPPER
        space_chars = _SPACE_CHARS
        char = self._char
        trie = self.keyword_trie.get(char_upper.get(char, char))
        if trie is None:
            if char in single_tokens:
                self._add(single_tokens[char], char)
                return
            self._scan_var()
            return

        single_token = char in single_tokens
        if 0 not in trie:
            peek = self._peek
            if not peek:
                if single_token:
                    self._add(single_tokens[char], char)
                    return
                self._scan_var()
                return
            peek_is_space = peek in space_chars or (peek > "\x7f" and peek.isspace())
            peek_key = " " if peek_is_space else char_upper.get(peek, peek)
            if peek_key not in trie:
                if single_token:
                    self._add(single_tokens[char], char)
                    return
                self._scan_var()
                return

        size = 0
        word: str | None = None
        chars = char
        prev_space = False
        skip = False
        start = self._start
        collapsed = False

        if 0 in trie:
            word = chars

        while True:
            end = self._current + size
            size += 1

            if end < sql_size:
                char = sql[end]
                single_token = single_token or char in single_tokens
                is_space = char in space_chars or (char > "\x7f" and char.isspace())

                if not is_space or not prev_space:
                    if is_space and char != " ":
                        if not collapsed:
                            chars = sql[start:end]
                            collapsed = True
                        char = " "
                    if collapsed:
                        chars += char
                    prev_space = is_space
                    skip = False
                else:
                    if not collapsed:
                        chars = sql[start:end]
                        collapsed = True
                    skip = True
            else:
                char = ""
                break

            if not skip:
                sub = trie.get(char_upper.get(char, char))
                if sub is None:
                    break
                trie = sub
                if 0 in trie:
                    word = chars if collapsed else sql[start : end + 1]

        if word:
            if self._scan_string(word):
                return
            if self._scan_comment(word):
                return
            if (prev_space or single_token or not char) and not (
                self.tokens
                and self.tokens[-1].token_type == TokenType.PARAMETER
                and self._char not in single_tokens
            ):
                word = word.upper()
                token_type = self.keywords.get(word)
                if (
                    token_type is not None
                    and self._comment_starts_by_char
                    and len(word) > 1
                    and " " not in word
                    and token_type not in _NON_OPERATOR_COMMENT_TOKENS
                ):
                    steal_pos, steal_cs = self._comment_stealing_match(len(word))
                    if steal_pos == 0:
                        if self._scan_comment(steal_cs):
                            return
                    elif steal_pos > 0:
                        for p in range(steal_pos, 1, -1):
                            prefix = word[:p]
                            prefix_type = self.keywords.get(prefix)
                            if prefix_type is not None and prefix not in self.comments:
                                self._advance(p - 1)
                                self._add(prefix_type, prefix)
                                return
                        token_type = None

                if token_type is not None:
                    if size > 1:
                        if collapsed:
                            end_pos = self._current + size - 1
                            lf_idx = sql.rfind("\n", start, end_pos - 1)
                            cr_idx = sql.rfind("\r", start, end_pos - 1)
                            last_break = lf_idx if lf_idx > cr_idx else cr_idx
                            if last_break != -1:
                                newlines = sql.count("\n", start, end_pos - 1)
                                if cr_idx != -1:
                                    newlines += sql.count("\r", start, end_pos - 1) - sql.count(
                                        "\r\n", start, end_pos - 1
                                    )
                                self._line += newlines
                                self._col = end_pos - 1 - last_break
                                self._current = end_pos
                                self._end = end_pos >= sql_size
                                self._char = sql[end_pos - 1]
                                self._peek = "" if self._end else sql[end_pos]
                            else:
                                self._advance(size - 1)
                        else:
                            self._advance(size - 1)
                    if token_type in (TokenType.STAGE_PATH, TokenType.URI_START):
                        self._scan_unquoted_path(token_type)
                    else:
                        self._add(token_type, word)
                    return

        if self._char in single_tokens:
            self._add(single_tokens[self._char], self._char)
            return

        self._scan_var()

    def _has_dash_comment_boundary(self, comment_pos: int) -> bool:
        boundary_index = comment_pos + 2
        if boundary_index < self.size:
            boundary_char = self.sql[boundary_index]
            if not (
                boundary_char.isspace() or ord(boundary_char) < 32 or ord(boundary_char) == 127
            ):
                return False
        return True

    def _comment_stealing_match(self, word_len: int) -> tuple[int, str]:
        comment_starts = self._comment_starts_by_char
        if not comment_starts:
            return -1, ""

        sql = self.sql
        start = self._start
        dash_requires_boundary = self.dash_comment_requires_boundary

        for pos in range(word_len):
            index = start + pos
            candidates = comment_starts.get(sql[index])
            if not candidates:
                continue
            for cs in candidates:
                if sql.startswith(cs, index) and (
                    cs != "--"
                    or not dash_requires_boundary
                    or self._has_dash_comment_boundary(index)
                ):
                    return pos, cs
        return -1, ""

    def _scan_comment(self, comment_start: str) -> bool:
        if comment_start not in self.comments:
            return False

        if comment_start == "--" and self.dash_comment_requires_boundary:
            if not self._has_dash_comment_boundary(self._start):
                return False

        comment_start_line = self._line
        comment_start_size = len(comment_start)
        comment_end = self.comments[comment_start]
        sql = self.sql
        size = self.size

        if comment_end:
            body_start = self._start + comment_start_size
            if body_start >= size:
                raise TokenError("Unterminated comment")

            comment_end_size = len(comment_end)
            nested_comments = self.nested_comments
            nested_start = (
                self._nested_comment_starts.get(comment_start, comment_start)
                if nested_comments and self._nested_comment_starts
                else comment_start
            )
            nested_start_size = len(nested_start)
            end_idx = sql.find(comment_end, body_start)
            if end_idx == -1:
                self._current = size
                self._end = True
                raise TokenError("Unterminated comment")

            end_pos = end_idx + comment_end_size
            nested_search_end = min(size, max(end_pos, end_idx + nested_start_size - 1))
            if (
                (not nested_comments or sql.find(nested_start, body_start, nested_search_end) == -1)
                and sql.find("\r", self._start, end_pos) == -1
                and "\n" not in comment_start
                and "\n" not in comment_end
            ):
                newlines = sql.count("\n", self._start, end_pos)
                if newlines:
                    self._line += newlines
                    self._col = end_pos - 1 - sql.rfind("\n", self._start, end_pos)
                else:
                    self._col += end_pos - self._current
                self._current = end_pos
                self._end = end_pos >= size
                self._char = sql[end_pos - 1]
                self._peek = "" if self._end else sql[end_pos]
                self._comments.append(sql[body_start:end_idx])
            else:
                # Skip the comment's start delimiter
                self._advance(comment_start_size)

                comment_count = 1
                while True:
                    if self._chars(comment_end_size) == comment_end:
                        comment_count -= 1
                        if not comment_count:
                            break
                        if self._current + comment_end_size > size:
                            break
                        self._advance(comment_end_size)
                    elif nested_comments and self._chars(nested_start_size) == nested_start:
                        comment_count += 1
                        if self._current + nested_start_size > size:
                            break
                        self._advance(nested_start_size)
                    elif self._end:
                        break
                    else:
                        self._advance(alnum=True)

                if comment_count:
                    raise TokenError("Unterminated comment")

                self._comments.append(self._text[comment_start_size:-1])
                if comment_end_size > 1:
                    self._advance(comment_end_size - 1)
        else:
            pos = self._current
            nl = sql.find("\n", pos)
            end = size if nl == -1 else nl
            terminates_at_carriage_return = not self.comments_terminate_at_newline_only
            cr = sql.find("\r", pos, end)
            if terminates_at_carriage_return:
                if cr != -1:
                    end = cr
                if end > pos:
                    self._col += end - pos
                    self._current = end
                    self._end = end >= size
                    self._char = sql[end - 1]
                    self._peek = "" if self._end else sql[end]
            elif cr == -1 or cr == end - 1:
                if end > pos:
                    self._col += end - pos
                    self._current = end
                    self._end = end >= size
                    self._char = sql[end - 1]
                    self._peek = "" if self._end else sql[end]
            else:
                _peek = self._peek
                while not self._end and _peek != "\n":
                    self._advance(alnum=True)
                    _peek = self._peek
            self._comments.append(sql[self._start + comment_start_size : self._current])

        if (
            comment_start == self.hint_start
            and self.tokens
            and self.tokens[-1].token_type in self.tokens_preceding_hint
        ):
            if len(self._comments) > 1:
                self.tokens[-1].comments.extend(self._comments[:-1])
                self._comments = [self._comments[-1]]
            self._add(TokenType.HINT)
            return True

        # Leading comment is attached to the succeeding token, whilst trailing comment to the preceding.
        # Multiple consecutive comments are preserved by appending them to the current comments list.
        if comment_start_line == self._prev_token_line:
            if self._comments:
                self.tokens[-1].comments.extend(self._comments)
                self._comments = []
                self._prev_has_comments = True
            self._prev_token_line = self._line

        return True

    def _scan_number(self) -> None:
        if self._char == "0":
            peek = _CHAR_UPPER.get(self._peek, self._peek)
            if peek == "B" and self.has_bit_strings:
                return self._scan_bits()
            elif peek == "X":
                return self._scan_hex() if self.has_hex_strings else self._add(TokenType.NUMBER)

        decimal = False
        scientific = 0
        has_sign = False
        numbers_can_be_underscore_separated = self.numbers_can_be_underscore_separated
        single_tokens = self.single_tokens
        keywords = self.keywords
        numeric_literals = self.numeric_literals
        identifiers_can_start_with_digit = self.identifiers_can_start_with_digit

        is_underscore_separated: bool = False
        number_text: str = ""
        numeric_literal: str = ""
        numeric_type: TokenType | None = None

        while True:
            if self._peek in _DIGIT_CHARS:
                # Batch consecutive digits: scan ahead to find how many
                sql = self.sql
                end = self._current + 1
                size = self.size
                while end < size and sql[end] in _DIGIT_CHARS:
                    end += 1
                self._advance(end - self._current)
                if scientific == 1:
                    scientific = 2
            elif self._peek == "." and not decimal and not scientific:
                if (
                    self.tokens and self.tokens[-1].token_type == TokenType.PARAMETER
                ) or not self.numbers_can_have_decimals:
                    break
                decimal = True
                self._advance()
            elif self._peek in ("-", "+") and scientific == 1:
                # Only consume +/- if followed by a digit
                if self._current + 1 < self.size and self.sql[self._current + 1] in _DIGIT_CHARS:
                    scientific += 1
                    has_sign = True
                    self._advance()
                else:
                    break
            elif (
                _CHAR_UPPER.get(self._peek, self._peek) == "E"
                and not scientific
                and not (
                    numbers_can_be_underscore_separated
                    and self._current + 1 < self.size
                    and self.sql[self._current + 1] == "_"
                )
            ):
                scientific += 1
                self._advance()
            elif (
                self._peek == "_"
                and numbers_can_be_underscore_separated
                and self._char in _DIGIT_CHARS
                and self._current + 1 < self.size
                and self.sql[self._current + 1] in _DIGIT_CHARS
            ):
                is_underscore_separated = True
                self._advance()
            elif self._peek.isidentifier():
                number_text = self._text

                while self._peek and not self._peek.isspace() and self._peek not in single_tokens:
                    numeric_literal += self._peek
                    self._advance()

                numeric_type = keywords.get(numeric_literals.get(numeric_literal.upper(), ""))

                if numeric_type:
                    break
                elif identifiers_can_start_with_digit and not decimal and not has_sign:
                    return self._add(TokenType.VAR)

                self._advance(-len(numeric_literal))
                break
            else:
                break

        number_text = number_text or self.sql[self._start : self._current]

        # Normalize inputs such as 100_000 to 100000
        if is_underscore_separated:
            number_text = number_text.replace("_", "")

        self._add(TokenType.NUMBER, number_text)

        # Normalize inputs such as 123L to 123::BIGINT so that they're parsed as casts
        if numeric_type:
            self._add(TokenType.DCOLON, "::")
            self._add(numeric_type, numeric_literal)

    def _scan_bits(self) -> None:
        self._advance()
        value = self._extract_value()
        try:
            # If `value` can't be converted to a binary, fallback to tokenizing it as an identifier
            int(value, 2)
            self._add(TokenType.BIT_STRING, value[2:])  # Drop the 0b
        except ValueError:
            self._add(TokenType.IDENTIFIER)

    def _scan_hex(self) -> None:
        self._advance()
        value = self._extract_value()
        try:
            # If `value` can't be converted to a hex, fallback to tokenizing it as an identifier
            int(value, 16)
            self._add(TokenType.HEX_STRING, value[2:])  # Drop the 0x
        except ValueError:
            self._add(TokenType.IDENTIFIER)

    def _extract_value(self) -> str:
        single_tokens = self.single_tokens

        while True:
            char = self._peek.strip()
            if char and char not in single_tokens:
                self._advance(alnum=True)
            else:
                break

        return self._text

    def _scan_string(self, start: str) -> bool:
        base = None
        token_type = TokenType.STRING
        escapes = self.string_escapes
        advance_len = len(start)

        if start in self.quotes:
            end = self.quotes[start]
        elif start in self.format_strings:
            end, token_type = self.format_strings[start]

            if token_type == TokenType.UNICODE_IDENTIFIER:
                self._has_unicode_identifiers = True
                escapes = {end}
            elif token_type == TokenType.BYTE_STRING:
                escapes = self.byte_string_escapes
            elif token_type == TokenType.HEX_STRING:
                base = 16
            elif token_type == TokenType.BIT_STRING:
                base = 2
            elif token_type == TokenType.HEREDOC_STRING:
                sql = self.sql
                size = self.size
                tag_start = self._start + len(start)
                end_size = len(end)
                pos = tag_start

                if sql.startswith(end, tag_start):
                    tag = ""
                else:
                    if self.heredoc_tag_is_identifier:
                        if pos < size and (
                            (c := sql[pos]) == "_"
                            or "a" <= c <= "z"
                            or "A" <= c <= "Z"
                            or (ord(c) >= 128 and not c.isspace())
                        ):
                            pos += 1
                            while pos < size and (
                                (c := sql[pos]) == "_"
                                or "a" <= c <= "z"
                                or "A" <= c <= "Z"
                                or "0" <= c <= "9"
                                or (ord(c) >= 128 and not c.isspace())
                            ):
                                pos += 1

                        if pos == tag_start or not sql.startswith(end, pos):
                            if len(start) > 1:
                                self._advance(len(start) - 1)
                            self._add(self.heredoc_string_alternative)
                            return True
                    else:
                        while pos < size and (
                            (c := sql[pos]) == "_"
                            or "a" <= c <= "z"
                            or "A" <= c <= "Z"
                            or "0" <= c <= "9"
                            or (ord(c) >= 128 and not c.isspace())
                        ):
                            pos += 1

                        if not sql.startswith(end, pos):
                            raise TokenError(f"Missing {end} from {self._line}:{self._start}")

                    tag = sql[tag_start:pos]

                end = f"{start}{tag}{end}"
                body_start = pos + end_size
                if body_start >= size:
                    raise TokenError(f"Missing {end} from {self._line}:{self._start}")
                advance_len = body_start - self._start
        else:
            return False

        if advance_len:
            self._advance(advance_len)
        text = self._extract_string(
            end,
            escapes=escapes,
            raw_string=token_type
            in (TokenType.RAW_STRING, TokenType.NATIONAL_RAW_STRING, TokenType.HEREDOC_STRING),
            bytes_literal=token_type == TokenType.BYTE_STRING and self.byte_strings_are_bytes,
        )

        if base and text:
            try:
                int(text, base)
            except Exception:
                raise TokenError(
                    f"Numeric string contains invalid characters from {self._line}:{self._start}"
                )

        self._add(token_type, text)
        if (
            self._has_unicode_identifiers
            and token_type in (TokenType.STRING, TokenType.BYTE_STRING)
            and len(self.tokens) >= 3
            and self.tokens[-3].token_type == TokenType.UNICODE_IDENTIFIER
            and self.tokens[-2].token_type == TokenType.VAR
            and self.tokens[-2].text.upper() == "UESCAPE"
        ):
            # Bare continuations inherit the first literal's rules, including E-string escapes.
            while match := _QUOTE_CONTINUATION.match(self.sql, self._current):
                while self._current < match.end():
                    self._advance()
                    if self._char == "-":
                        self._start = self._current - 1
                        self._scan_comment("--")

                self._start = self._current - 1
                self._advance()
                self._add(TokenType.UESCAPE, self._extract_string("'", escapes=escapes))
        return True

    def _scan_identifier(self, identifier_end: str) -> None:
        self._advance()
        text = self._extract_string(
            identifier_end, escapes=self.identifier_escapes | {identifier_end}
        )
        self._add(TokenType.IDENTIFIER, text)

    def _scan_unquoted_path(self, token_type: TokenType) -> None:
        terminators = self.unquoted_path_terminators
        while self._peek and not self._peek.isspace() and self._peek not in terminators:
            self._advance(alnum=True)

        text = self._text
        self._add(TokenType.PARAMETER if text == "@" else token_type, text=text)

    def _scan_var(self) -> None:
        sql = self.sql
        current = self._current
        m = self._var_re.match(sql, current)
        if m is not None:
            end = m.end()
            self._col += end - current
            self._current = end
            self._end = end >= self.size
            self._char = sql[end - 1]
            self._peek = "" if self._end else sql[end]

        text = sql[self._start : self._current]
        self._add(
            TokenType.VAR
            if self.tokens and self.tokens[-1].token_type == TokenType.PARAMETER
            else self.keywords.get(text.upper(), TokenType.VAR),
            text,
        )

    def _read_numeric_escape(
        self, start: int, base: int, min_digits: int, max_digits: int, max_value: int
    ) -> tuple[int, int]:
        """
        Reads up to `max_digits` digits from `start`, stopping before the value exceeds `max_value`.
        Returns the value and the end index, or -1 as the value if fewer than `min_digits` were read.
        """
        sql = self.sql
        value = 0
        end = start
        limit = min(start + max_digits, self.size)

        while end < limit:
            digit = _DIGIT_VALUES.get(sql[end], 16)
            if digit >= base or value * base + digit > max_value:
                break
            value = value * base + digit
            end += 1

        return (value, end) if end - start >= min_digits else (-1, end)

    def _read_byte_escape(self, pos: int) -> tuple[int, int]:
        """Reads the numeric escape at `pos` (a backslash) if it encodes a byte, else returns -1."""
        peek = self.sql[pos + 1 : pos + 2]
        is_octal = peek in _OCTAL_CHARS
        spec = self.numeric_escapes.get("0" if is_octal else peek)
        if not spec or (spec[0] != 8 and spec[3] > 0xFF):
            return -1, pos

        base, min_digits, max_digits, max_value = spec
        value, end = self._read_numeric_escape(
            pos + 1 if is_octal else pos + 2, base, min_digits, max_digits, max_value
        )
        return (value & 0xFF if value >= 0 else value), end

    def _scan_numeric_escape(self) -> str:
        """
        Decodes the numeric escape sequence starting at the current char, which is a backslash,
        according to `numeric_escapes`. Returns an empty string if nothing is decoded.
        """
        sql = self.sql
        start = self._current
        peek = self._peek

        # Octal escapes start with a digit (e.g. \101), the others with a letter (e.g. \x41)
        is_octal = peek in _OCTAL_CHARS
        spec = self.numeric_escapes.get("0" if is_octal else peek)

        if spec:
            base, min_digits, max_digits, max_value = spec
            value, end = self._read_numeric_escape(
                start if is_octal else start + 1, base, min_digits, max_digits, max_value
            )

            # With byte semantics, octal and hex escapes encode a byte, so octal values wrap around,
            # e.g. \541 is \x61
            is_byte = self.numeric_escapes_are_bytes and (base == 8 or max_value <= 0xFF)
            if is_byte and value >= 0:
                value &= 0xFF

            # A UTF-16 surrogate is only valid as a high half (D800-DBFF) followed by an escaped
            # low half (DC00-DFFF), e.g. \uD83D\uDE00 is U+1F600
            if 0xD800 <= value <= 0xDFFF:
                low, low_end = -1, end
                if value <= 0xDBFF and sql[end : end + 2] == "\\" + peek:
                    low, low_end = self._read_numeric_escape(
                        end + 2, base, min_digits, max_digits, max_value
                    )

                if 0xDC00 <= low <= 0xDFFF:
                    # Combine the two halves into a single code point (standard formula)
                    value = 0x10000 + ((value - 0xD800) << 10) + (low - 0xDC00)
                    end = low_end
                elif self.lone_surrogate_replacement and end < self.size:
                    # A lone surrogate isn't a character, so some engines replace it (e.g. with ?)
                    self._advance(end - start + 1)
                    return self.lone_surrogate_replacement
                else:
                    # A lone surrogate isn't a character, so the escape isn't decoded
                    value = -1

            # Decode one UTF-8 character at a time to avoid rescanning long invalid byte runs.
            # Invalid UTF-8 falls back to decoding each byte as a code point. This first check
            # detects whether the byte can start a multi-byte UTF-8 character.
            if is_byte and 0xC2 <= value <= 0xF4:
                run = bytearray([value])
                run_end = end
                byte_count = 2 if value < 0xE0 else 3 if value < 0xF0 else 4
                while len(run) < byte_count and sql[run_end : run_end + 1] == "\\":
                    byte, byte_end = self._read_byte_escape(run_end)
                    if not 0x80 <= byte <= 0xBF:
                        break
                    run.append(byte)
                    run_end = byte_end

                try:
                    decoded = run.decode("utf-8")
                except UnicodeDecodeError:
                    decoded = ""

                if decoded and run_end < self.size:
                    self._advance(run_end - start + 1)
                    return decoded

            # -1 means the escape isn't decoded, e.g. because it has too few digits. An escape at the
            # end of the input is left to the caller, which reports the unterminated string
            if value >= 0 and end < self.size:
                # Move past the whole escape, from the backslash through its last digit
                self._advance(end - start + 1)
                return chr(value)

        return ""

    def _extract_string(
        self,
        delimiter: str,
        escapes: set[str] | None = None,
        raw_string: bool = False,
        raise_unmatched: bool = True,
        bytes_literal: bool = False,
    ) -> str:
        """
        Extracts a string up to the delimiter, decoding its escape sequences. For byte literals,
        each char of the result is a byte, so non-ASCII chars are stored as their UTF-8 bytes.
        """
        text = ""
        delim_size = len(delimiter)
        escapes = self.string_escapes if escapes is None else escapes
        unescaped_sequences = self.unescaped_sequences
        numeric_escapes = self.numeric_escapes
        drop_unknown_escapes = self.drop_unknown_escapes
        string_escapes_allowed_in_raw_strings = self.string_escapes_allowed_in_raw_strings
        quotes = self.quotes
        sql = self.sql

        # use str.find() when the string is simple... no \ or other escapes
        if delim_size == 1:
            pos = self._current - 1
            end = sql.find(delimiter, pos)

            if (
                # the closing delimiter was found
                end != -1
                # there's no doubled delimiter (e.g. '' escape), or the delimiter isn't an escape char
                and (end + 1 >= self.size or sql[end + 1] != delimiter or delimiter not in escapes)
                # no backslash in the string that would need escape processing
                and (not (unescaped_sequences or "\\" in escapes) or sql.find("\\", pos, end) == -1)
                # bare \r advances line count in the slow path
                and sql.find("\r", pos, end) == -1
            ):
                newlines = sql.count("\n", pos, end)
                if newlines:
                    self._line += newlines
                    self._col = end - sql.rfind("\n", pos, end)
                else:
                    self._col += end - pos

                self._current = end + 1
                self._end = self._current >= self.size
                self._char = sql[end]
                self._peek = "" if self._end else sql[self._current]
                text = sql[pos:end]
                if bytes_literal and not text.isascii():
                    text = text.encode("utf-8").decode("latin-1")
                return text

        while True:
            backslash_escape = not raw_string and self._char == "\\" and "\\" in escapes

            # Numeric escapes come first, since they may overlap fixed sequences (e.g. \000 vs \0)
            if backslash_escape and numeric_escapes:
                decoded = self._scan_numeric_escape()
                if decoded:
                    text += decoded
                    continue

            # An escape at the end of the input is left to the checks below, which report the
            # unterminated string
            if (
                not raw_string
                and unescaped_sequences
                and self._char in escapes
                and self._current + 1 < self.size
            ):
                unescaped_sequence = unescaped_sequences.get(self._char + self._peek)
                if unescaped_sequence is not None:
                    # Advance one char at a time so that line numbers are updated for a newline
                    if self._peek in "\n\r":
                        self._advance()
                        self._advance()
                    else:
                        self._advance(2)
                    text += unescaped_sequence
                    continue

            # Not decoded: drop the backslash if configured, unless the string is unterminated
            if backslash_escape and drop_unknown_escapes and self._current + 1 < self.size:
                # Advance one char at a time so that line numbers are updated if `peek` is a newline
                peek = self._peek
                self._advance()
                self._advance()
                text += peek.encode("utf-8").decode("latin-1") if bytes_literal else peek
                continue

            # An escaped quote before the closing delimiter (e.g. \" in """a\"""") must be
            # consumed here, otherwise it'd be picked up by the delimiter check below and
            # terminate the string early. This is only relevant for multi-char delimiters
            # made up of quote chars, e.g. it shouldn't apply to Snowflake's $$ strings
            escaped_delimiter = self._peek == delimiter or (
                delim_size > 1 and self._peek == delimiter[0] and self._peek in quotes
            )

            if (
                (string_escapes_allowed_in_raw_strings or not raw_string)
                and self._char in escapes
                and (escaped_delimiter or self._peek in escapes)
                and (self._char not in quotes or self._char == self._peek)
            ):
                if escaped_delimiter:
                    text += self._peek if not raw_string else self._char + self._peek
                else:
                    text += self._char + self._peek

                if self._current + 1 < self.size:
                    self._advance(2)
                else:
                    raise TokenError(f"Missing {delimiter} from {self._line}:{self._current}")
            else:
                if self._chars(delim_size) == delimiter:
                    if delim_size > 1:
                        self._advance(delim_size - 1)
                    break

                if self._end:
                    if not raise_unmatched:
                        return text + self._char

                    raise TokenError(f"Missing {delimiter} from {self._line}:{self._start}")

                current = self._current - 1
                self._advance(alnum=True)
                chunk = sql[current : self._current - 1]
                if bytes_literal and not chunk.isascii():
                    chunk = chunk.encode("utf-8").decode("latin-1")
                text += chunk

        return text
