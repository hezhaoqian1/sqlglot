from __future__ import annotations

import importlib
import logging
import re
import string
import typing as t
import sys
from collections.abc import Iterable, MutableSequence
from decimal import Decimal
from enum import Enum, auto
from functools import reduce
from builtins import type as Type

from sqlglot import exp
from sqlglot.dialects import DIALECT_MODULE_NAMES
from sqlglot.errors import ParseError, TokenError
from sqlglot.generator import _DISPATCH_CACHE, Generator, unsupported_args
from sqlglot.helper import (
    AutoName,
    find_new_name,
    flatten,
    is_int,
    seq_get,
    suggest_closest_match_and_fail,
    to_bool,
    ensure_list,
)
from sqlglot.jsonpath import ALL_JSON_PATH_PARTS, JSONPathTokenizer, parse as parse_json_path
from sqlglot.optimizer.scope import find_all_in_scope
from sqlglot.parser import Parser
from sqlglot.parsers.base import BaseParser
from sqlglot.time import TIMEZONES, format_time, subsecond_precision
from sqlglot.tokens import Token, Tokenizer, TokenType
from sqlglot.trie import new_trie
from sqlglot.typing import EXPRESSION_METADATA

from importlib.metadata import entry_points

DATE_ADD_OR_DIFF = t.Union[
    exp.DateAdd,
    exp.DateDiff,
    exp.DateSub,
    exp.TsOrDsAdd,
    exp.TsOrDsDiff,
]
DATE_ADD_OR_SUB = t.Union[
    exp.DateAdd,
    exp.DateSub,
    exp.DatetimeAdd,
    exp.DatetimeSub,
    exp.TimestampAdd,
    exp.TimestampSub,
    exp.TsOrDsAdd,
]
JSON_EXTRACT_TYPE = t.Union[
    exp.JSONExtract, exp.JSONExtractScalar, exp.JSONBExtract, exp.JSONBExtractScalar
]
DATETIME_DELTA = t.Union[
    exp.DateAdd,
    exp.DateSub,
    exp.DatetimeAdd,
    exp.DatetimeSub,
    exp.TimeAdd,
    exp.TimeSub,
    exp.TimestampAdd,
    exp.TimestampSub,
    exp.TsOrDsAdd,
]
DATETIME_ADD = (exp.DateAdd, exp.TimeAdd, exp.DatetimeAdd, exp.TsOrDsAdd, exp.TimestampAdd)

# JSON paths that need parentheses when used as the right operand of -> / ->>.
# CONCAT may be generated as a chain of || operators, which would bind looser than the arrow
WRAPPED_JSON_PATH_EXPRESSIONS = (exp.Binary, exp.Predicate, exp.Not, exp.Concat)

if t.TYPE_CHECKING:
    from sqlglot._typing import B, E, F, GeneratorArgs, ParserArgs, BuilderArgs
    from typing_extensions import Unpack

logger = logging.getLogger("sqlglot")

UNESCAPED_SEQUENCES = {
    "\\a": "\a",
    "\\b": "\b",
    "\\f": "\f",
    "\\n": "\n",
    "\\r": "\r",
    "\\t": "\t",
    "\\v": "\v",
    "\\\\": "\\",
}

PLUGIN_GROUP_NAME = "sqlglot.dialects"

ASCII_LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)
ASCII_UPPER = str.maketrans(string.ascii_lowercase, string.ascii_uppercase)


class Dialects(str, Enum):
    """Dialects supported by SQLGLot."""

    DIALECT = ""

    ATHENA = "athena"
    BIGQUERY = "bigquery"
    CLICKHOUSE = "clickhouse"
    DATABRICKS = "databricks"
    DAX = "dax"
    DORIS = "doris"
    DREMIO = "dremio"
    DRILL = "drill"
    DRUID = "druid"
    DUCKDB = "duckdb"
    DUNE = "dune"
    FABRIC = "fabric"
    HIVE = "hive"
    MATERIALIZE = "materialize"
    MYSQL = "mysql"
    ORACLE = "oracle"
    POSTGRES = "postgres"
    PRESTO = "presto"
    PRQL = "prql"
    REDSHIFT = "redshift"
    RISINGWAVE = "risingwave"
    SNOWFLAKE = "snowflake"
    SOLR = "solr"
    SPARK = "spark"
    SPARK2 = "spark2"
    SQLITE = "sqlite"
    STARROCKS = "starrocks"
    TABLEAU = "tableau"
    TERADATA = "teradata"
    TRINO = "trino"
    TSQL = "tsql"
    EXASOL = "exasol"


class NormalizationStrategy(str, AutoName):
    """Specifies the strategy according to which identifiers should be normalized."""

    LOWERCASE = auto()
    """Unquoted identifiers are lowercased."""

    UPPERCASE = auto()
    """Unquoted identifiers are uppercased."""

    CASE_SENSITIVE = auto()
    """Always case-sensitive, regardless of quotes."""

    CASE_INSENSITIVE = auto()
    """Always case-insensitive (lowercase), regardless of quotes."""

    CASE_INSENSITIVE_UPPERCASE = auto()
    """Always case-insensitive (uppercase), regardless of quotes."""

    CASE_INSENSITIVE_EXCEPT_TABLES = auto()
    """Case-insensitive (lowercase) regardless of quotes, except table and UDF names, which are
    case-sensitive, e.g. BigQuery's."""


class UsingColumnOrder(str, AutoName):
    """Where star expansion places the columns of a `USING` or `NATURAL` join."""

    USING_LIST = auto()
    """First, in the order they're listed in USING (SQL standard, e.g. Postgres)."""

    LEFT_TABLE = auto()
    """First, in the order they appear in the left table (e.g. MySQL)."""

    IN_PLACE = auto()
    """Where the left table has them (e.g. DuckDB)."""


class AliasPrecedence(str, AutoName):
    """Lookup precedence for input columns and projection aliases."""

    ALIAS = auto()
    """Prefer aliases, e.g. SELECT a AS b FROM t ORDER BY b sorts by a."""

    SOURCE = auto()
    """Prefer inputs, e.g. SELECT a AS b FROM t ORDER BY b + 1 uses t.b."""

    GROUPED_SOURCE = auto()
    """Prefer grouped inputs or aggregate arguments to aliases, e.g. GROUP BY b HAVING b > 0."""

    MERGED_SOURCE = auto()
    """Merged keys win: t JOIN u USING (b) CROSS JOIN v ORDER BY b + 1 uses the USING key."""


# "Strict" dialects (e.g. modern Hive, Spark 3+) map their zero-padded MM/dd/HH/hh/mm/ss to these in
# TIME_MAPPING so they roundtrip, since a lax %m/%d renders non-padded there for parse expressions
# (see HiveGenerator.format_time).
STRICT_TIME_FORMATS = {
    "%mstrict": "%m",
    "%dstrict": "%d",
    "%Hstrict": "%H",
    "%Istrict": "%I",
    "%Mstrict": "%M",
    "%Sstrict": "%S",
}


def _with_strict_time_inverse(inverse_mapping: dict[str, str]) -> dict[str, str]:
    for strict_format, lax_format in STRICT_TIME_FORMATS.items():
        if strict_format in inverse_mapping:
            # In strict dialects, a foreign lax %m formats the same padded way as %mstrict (MM)
            inverse_mapping.setdefault(lax_format, inverse_mapping[strict_format])
        else:
            # Elsewhere, the strict format degrades to its lax counterpart so it never leaks
            inverse_mapping.setdefault(strict_format, inverse_mapping.get(lax_format, lax_format))

    return inverse_mapping


class _Dialect(type):
    _classes: dict[str, Type[Dialect]] = {}

    def __eq__(cls, other: object) -> bool:
        if cls is other:
            return True
        if isinstance(other, str):
            return cls is cls.get(other)
        if isinstance(other, Dialect):
            return cls is type(other)

        return False

    def __hash__(cls) -> int:
        return hash(cls.__name__.lower())

    @property
    def classes(cls):
        if len(DIALECT_MODULE_NAMES) != len(cls._classes):
            for key in DIALECT_MODULE_NAMES:
                cls._try_load(key)

        return cls._classes

    @classmethod
    def _try_load(cls, key: str | Dialects) -> None:
        if isinstance(key, Dialects):
            key = key.value

        # 1. Try standard sqlglot modules first
        if key in DIALECT_MODULE_NAMES:
            module = importlib.import_module(f"sqlglot.dialects.{key}")
            # If module was already imported, the class may not be in _classes
            # Find and register the dialect class from the module
            if key not in cls._classes:
                for attr_name in dir(module):
                    attr = getattr(module, attr_name, None)
                    if (
                        isinstance(attr, type)
                        and issubclass(attr, Dialect)
                        and attr.__name__.lower() == key
                    ):
                        cls._classes[key] = attr
                        break
            return

        # 2. Try entry points (for plugins)
        try:
            all_eps = entry_points()
            # Python 3.10+ has select() method, older versions use dict-like access
            if hasattr(all_eps, "select"):
                eps = all_eps.select(group=PLUGIN_GROUP_NAME, name=key)
            else:
                # For older Python versions, entry_points() returns a dict-like object
                group_eps = all_eps.get(PLUGIN_GROUP_NAME, [])  # type: ignore
                eps = [ep for ep in group_eps if ep.name == key]  # type: ignore

            for entry_point in eps:
                dialect_class = entry_point.load()
                # Verify it's a Dialect subclass
                # issubclass() returns False if not a subclass, TypeError only if not a class at all
                if isinstance(dialect_class, type) and issubclass(dialect_class, Dialect):
                    # Register the dialect using the entry point name (key)
                    # The metaclass may have registered it by class name, but we need it by entry point name
                    if key not in cls._classes:
                        cls._classes[key] = dialect_class
                    return
        except ImportError:
            # entry_point.load() failed (bad plugin - module/class doesn't exist)
            pass

        # 3. Try direct import (for backward compatibility)
        # This allows namespace packages or explicit imports to work
        try:
            importlib.import_module(f"sqlglot.dialects.{key}")
        except ImportError:
            pass

    @classmethod
    def __getitem__(cls, key: str) -> Type[Dialect]:
        if key not in cls._classes:
            cls._try_load(key)

        return cls._classes[key]

    @classmethod
    def get(cls, key: str, default: Type[Dialect] | None = None) -> Type[Dialect] | None:
        if key not in cls._classes:
            cls._try_load(key)

        return cls._classes.get(key, default)

    def __new__(cls, clsname, bases, attrs):
        klass = super().__new__(cls, clsname, bases, attrs)
        enum = Dialects.__members__.get(clsname.upper())
        cls._classes[enum.value if enum is not None else clsname.lower()] = klass

        klass.TIME_TRIE = new_trie(klass.TIME_MAPPING)
        klass.FORMAT_TRIE = (
            new_trie(klass.FORMAT_MAPPING) if klass.FORMAT_MAPPING else klass.TIME_TRIE
        )
        # Merge class-defined INVERSE_TIME_MAPPING with auto-generated mappings
        # This allows dialects to define custom inverse mappings for roundtrip correctness
        klass.INVERSE_TIME_MAPPING = _with_strict_time_inverse(
            {v: k for k, v in klass.TIME_MAPPING.items()}
            | (klass.__dict__.get("INVERSE_TIME_MAPPING") or {})
        )
        klass.INVERSE_TIME_TRIE = new_trie(klass.INVERSE_TIME_MAPPING)
        klass.INVERSE_FORMAT_MAPPING = _with_strict_time_inverse(
            {v: k for k, v in klass.FORMAT_MAPPING.items()}
        )
        klass.INVERSE_FORMAT_TRIE = new_trie(klass.INVERSE_FORMAT_MAPPING)

        klass.INVERSE_CREATABLE_KIND_MAPPING = {
            v: k for k, v in klass.CREATABLE_KIND_MAPPING.items()
        }

        base = seq_get(bases, 0)
        base_tokenizer = (getattr(base, "tokenizer_class", Tokenizer),)
        base_jsonpath_tokenizer = (getattr(base, "jsonpath_tokenizer_class", JSONPathTokenizer),)
        base_parser = (getattr(base, "parser_class", Parser),)
        base_generator = (getattr(base, "generator_class", Generator),)

        klass.tokenizer_class = klass.__dict__.get(
            "Tokenizer", type("Tokenizer", base_tokenizer, {})
        )
        klass.jsonpath_tokenizer_class = klass.__dict__.get(
            "JSONPathTokenizer", type("JSONPathTokenizer", base_jsonpath_tokenizer, {})
        )
        klass.parser_class = klass.__dict__.get(
            "Parser", klass.__dict__.get("parser_class", base_parser[0])
        )
        klass.generator_class = klass.__dict__.get(
            "Generator", klass.__dict__.get("generator_class", base_generator[0])
        )

        # Remove transforms that correspond to unsupported JSONPathPart expressions
        gen_cls = klass.generator_class
        supported = getattr(gen_cls, "SUPPORTED_JSON_PATH_PARTS", None)
        if isinstance(supported, set):
            unsupported = ALL_JSON_PATH_PARTS - supported
            if unsupported and any(part in gen_cls.TRANSFORMS for part in unsupported):
                if "TRANSFORMS" not in gen_cls.__dict__ or any(
                    gen_cls.TRANSFORMS is getattr(base, "TRANSFORMS", None)
                    for base in gen_cls.__mro__[1:]
                ):
                    gen_cls.TRANSFORMS = gen_cls.TRANSFORMS.copy()
                for part in unsupported:
                    gen_cls.TRANSFORMS.pop(part, None)
                for cached_cls in [c for c in _DISPATCH_CACHE if issubclass(c, gen_cls)]:
                    _DISPATCH_CACHE.pop(cached_cls, None)

        klass.QUOTE_START, klass.QUOTE_END = list(klass.tokenizer_class._QUOTES.items())[0]
        klass.IDENTIFIER_START, klass.IDENTIFIER_END = list(
            klass.tokenizer_class._IDENTIFIERS.items()
        )[0]

        def get_start_end(token_type: TokenType) -> tuple[str | None, str | None]:
            return next(
                (
                    (s, e)
                    for s, (e, t) in klass.tokenizer_class._FORMAT_STRINGS.items()
                    if t == token_type
                ),
                (None, None),
            )

        klass.BIT_START, klass.BIT_END = get_start_end(TokenType.BIT_STRING)
        klass.HEX_START, klass.HEX_END = get_start_end(TokenType.HEX_STRING)
        klass.BYTE_START, klass.BYTE_END = get_start_end(TokenType.BYTE_STRING)
        klass.UNICODE_START, klass.UNICODE_END = get_start_end(TokenType.UNICODE_STRING)

        klass.STRINGS_SUPPORT_ESCAPED_SEQUENCES = "\\" in klass.tokenizer_class.STRING_ESCAPES
        klass.BYTE_STRINGS_SUPPORT_ESCAPED_SEQUENCES = (
            "\\" in klass.tokenizer_class.BYTE_STRING_ESCAPES
        )

        if klass.STRINGS_SUPPORT_ESCAPED_SEQUENCES or klass.BYTE_STRINGS_SUPPORT_ESCAPED_SEQUENCES:
            klass.UNESCAPED_SEQUENCES = {
                **UNESCAPED_SEQUENCES,
                **klass.UNESCAPED_SEQUENCES,
            }

        klass.ESCAPED_SEQUENCES = {
            # The filter is necessary because of `\\a -> a` in Snowflake; we can't replace `a` with `\a`.
            v: k
            for k, v in klass.UNESCAPED_SEQUENCES.items()
            # Sequences that only drop the backslash (e.g. "\\\n" -> "\n") aren't needed for generation
            if v == "\\" or (not v.isprintable() and k[1:] != v)
        }

        identifier_escapes = klass.tokenizer_class.IDENTIFIER_ESCAPES
        klass.IDENTIFIER_ESCAPED_SEQUENCES = {
            v: k
            for k, v in klass.UNESCAPED_SEQUENCES.items()
            if k[0] in identifier_escapes and v in identifier_escapes
        }

        # Prefer hex, then octal, then Unicode for numeric control-character escapes.
        numeric_escapes = klass.tokenizer_class.NUMERIC_ESCAPES
        if "x" in numeric_escapes:
            fmt = "\\x{:02x}"
        elif "0" in numeric_escapes:
            fmt = "\\{:03o}"
        elif "u" in numeric_escapes:
            fmt = "\\u{:04x}"
        else:
            fmt = ""

        if fmt:
            # ASCII controls are 0-31 and DEL (127). Preserve existing escape mappings and
            # leave tab (9), newline (10), and carriage return (13) to their existing handling.
            for code in (*range(32), 127):
                if code not in (9, 10, 13):
                    klass.ESCAPED_SEQUENCES.setdefault(chr(code), fmt.format(code))

        klass.SUPPORTS_COLUMN_JOIN_MARKS = "(+)" in klass.tokenizer_class.KEYWORDS

        if enum not in ("", "bigquery", "snowflake"):
            klass.INITCAP_SUPPORTS_CUSTOM_DELIMITERS = False

        klass.VALID_INTERVAL_UNITS = {
            *klass.VALID_INTERVAL_UNITS,
            *klass.DATE_PART_MAPPING.keys(),
            *klass.DATE_PART_MAPPING.values(),
        }

        return klass


class Dialect(metaclass=_Dialect):
    INDEX_OFFSET = 0
    """The base index offset for arrays."""

    WEEK_OFFSET = 0
    """First day of the week in DATE_TRUNC(week). Defaults to 0 (Monday). -1 would be Sunday."""

    UNNEST_COLUMN_ONLY = False
    """Whether `UNNEST` table aliases are treated as column aliases."""

    ALIAS_POST_TABLESAMPLE = False
    """Whether the table alias comes after tablesample."""

    TABLESAMPLE_SIZE_IS_PERCENT = False
    """Whether a size in the table sample clause represents percentage."""

    NORMALIZATION_STRATEGY = NormalizationStrategy.LOWERCASE
    """Specifies the strategy according to which identifiers should be normalized."""

    ASCII_ONLY_NORMALIZATION = False
    """Whether identifiers are only normalized with respect to ASCII characters, e.g. `Ä` and
    `ä` are different identifiers in DuckDB, but the same identifier in Spark."""

    IDENTIFIERS_CAN_START_WITH_DIGIT = False
    """Whether an unquoted identifier can start with a digit."""

    DPIPE_IS_STRING_CONCAT = True
    """Whether the DPIPE token (`||`) is a string concatenation operator."""

    STRICT_STRING_CONCAT = False
    """Whether `CONCAT`'s arguments must be strings."""

    SUPPORTS_USER_DEFINED_TYPES = True
    """Whether user-defined data types are supported."""

    SUPPORTS_COLUMN_JOIN_MARKS = False
    """Whether the old-style outer join (+) syntax is supported."""

    COPY_PARAMS_ARE_CSV = True
    """Separator of COPY statement parameters."""

    NORMALIZE_FUNCTIONS: bool | str = "upper"
    """
    Determines how function names are going to be normalized.
    Possible values:
        "upper" or True: Convert names to uppercase.
        "lower": Convert names to lowercase.
        False: Disables function name normalization.
    """

    ORIGINAL_NAME_META_KEY: str | None = None
    """
    Dialect-specific metadata key for preserving original function names, or None to disable.
    Only generators using the same key reuse these names, allowing round trips of aliases
    that share an AST node, e.g. JSON_VALUE vs JSON_EXTRACT_SCALAR in BigQuery.
    """

    LOG_BASE_FIRST: bool | None = True
    """
    Whether the base comes first in the `LOG` function.
    Possible values: `True`, `False`, `None` (two arguments are not supported by `LOG`)
    """

    LOG_REQUIRES_BASE: bool = False
    """
    Whether 1-argument `LOG(x)` is unsupported and must be emitted with an explicit base `10`.
    """

    NULL_ORDERING = "nulls_are_small"
    """
    Default `NULL` ordering method to use if not explicitly set.
    Possible values: `"nulls_are_small"`, `"nulls_are_large"`, `"nulls_are_last"`
    """

    TYPED_DIVISION = False
    """
    Whether the behavior of `a / b` depends on the types of `a` and `b`.
    False means `a / b` is always float division.
    True means `a / b` is integer division if both `a` and `b` are integers.
    """

    SAFE_DIVISION = False
    """Whether division or modulo by zero throws an error (`False`) or returns NULL (`True`)."""

    CONCAT_COALESCE = False
    """A `NULL` arg in `CONCAT` yields `NULL` by default, but in some dialects it yields an empty string."""

    CONCAT_WS_COALESCE = False
    """A `NULL` arg in `CONCAT_WS` yields `NULL` by default, but in some dialects it is skipped."""

    PLUS_IS_STRING_CONCAT = False
    """Whether `+` concatenates string operands (e.g. T-SQL, Fabric, Redshift, Tableau)."""

    HEX_LOWERCASE = False
    """Whether the `HEX` function returns a lowercase hexadecimal string."""

    DATE_FORMAT = "'%Y-%m-%d'"
    DATEINT_FORMAT = "'%Y%m%d'"
    TIME_FORMAT = "'%Y-%m-%d %H:%M:%S'"

    TIME_MAPPING: dict[str, str] = {}
    """Associates this dialect's time formats with their equivalent Python `strftime` formats."""

    # https://cloud.google.com/bigquery/docs/reference/standard-sql/format-elements#format_model_rules_date_time
    # https://docs.teradata.com/r/Teradata-Database-SQL-Functions-Operators-Exprs-and-Predicates/March-2017/Data-Type-Conversions/Character-to-DATE-Conversion/Forcing-a-FORMAT-on-CAST-for-Converting-Character-to-DATE
    FORMAT_MAPPING: dict[str, str] = {}
    """
    Helper which is used for parsing the special syntax `CAST(x AS DATE FORMAT 'yyyy')`.
    If empty, the corresponding trie will be constructed off of `TIME_MAPPING`.
    """

    UNESCAPED_SEQUENCES: dict[str, str] = {}
    """Mapping of an escaped sequence (`\\n`) to its unescaped version (`\n`)."""

    STRINGS_SUPPORT_ESCAPED_SEQUENCES: bool = False
    """Whether string literals support escape sequences (e.g. `\\n`). Set by the metaclass based on the tokenizer's STRING_ESCAPES."""

    BYTE_STRINGS_SUPPORT_ESCAPED_SEQUENCES: bool = False
    """Whether byte string literals support escape sequences. Set by the metaclass based on the tokenizer's BYTE_STRING_ESCAPES."""

    IDENTIFIER_ESCAPED_SEQUENCES: dict[str, str] = {}
    """Mapping of an identifier escape char (`\\`) to its escaped version (`\\\\`). Set by the metaclass based on the tokenizer's IDENTIFIER_ESCAPES."""

    INVERSE_VECTOR_TYPE_ALIASES: dict[str, str] = {}
    """Mapping of vector type aliases back to their canonical names. Overridden by dialects like SingleStore."""

    PSEUDOCOLUMNS: set[str] = set()
    """
    Columns that are auto-generated by the engine corresponding to this dialect.
    For example, such columns may be excluded from `SELECT *` queries.
    """

    SUPPORTS_POSITIONAL_COLUMN_REFS = False
    """Whether qualified `$N` references the Nth column of their source."""

    PREFER_CTE_ALIAS_COLUMN = False
    """
    Some dialects, such as Snowflake, allow you to reference a CTE column alias in the
    HAVING clause of the CTE. This flag will cause the CTE alias columns to override
    any projection aliases in the subquery.

    For example,
        WITH y(c) AS (
            SELECT SUM(a) FROM (SELECT 1 a) AS x HAVING c > 0
        ) SELECT c FROM y;

        will be rewritten as

        WITH y(c) AS (
            SELECT SUM(a) AS c FROM (SELECT 1 AS a) AS x HAVING c > 0
        ) SELECT c FROM y;
    """

    COPY_PARAMS_ARE_CSV = True
    """
    Whether COPY statement parameters are separated by comma or whitespace
    """

    FORCE_EARLY_ALIAS_REF_EXPANSION = False
    """
    Whether alias reference expansion (_expand_alias_refs()) should run before column qualification (_qualify_columns()).

    For example:
        WITH data AS (
        SELECT
            1 AS id,
            2 AS my_id
        )
        SELECT
            id AS my_id
        FROM
            data
        WHERE
            my_id = 1
        GROUP BY
            my_id,
        HAVING
            my_id = 1

    In most dialects, "my_id" would refer to "data.my_id" across the query, except:
        - BigQuery, which will forward the alias to GROUP BY + HAVING clauses i.e
          it resolves to "WHERE my_id = 1 GROUP BY id HAVING id = 1"
        - Clickhouse, which will forward the alias across the query i.e it resolves
        to "WHERE id = 1 GROUP BY id HAVING id = 1"
    """

    SUPPORTS_FORWARD_ALIAS_REFS = False
    """Whether SELECT list expressions can reference aliases defined later in the same list."""

    PREFER_PROJECTION_ALIASES_IN_DOT_PATHS = False
    """Whether `obj.field` prefers a projection alias named `obj` over a source column of the same name."""

    EXPAND_ONLY_GROUP_ALIAS_REF = False
    """Whether alias reference expansion before qualification should only happen for the GROUP BY clause."""

    COLUMN_ALIAS_PRECEDENCE: dict[Type[exp.Expr], AliasPrecedence] = {}
    """Alias lookup policies for HAVING, QUALIFY, ORDER BY and DISTINCT ON.

    Unspecified clauses prefer aliases. GROUPED_SOURCE prefers grouped input columns and
    input columns inside aggregates, then aliases. MERGED_SOURCE prefers merged USING keys
    over other input columns. Standalone ORDER BY / DISTINCT ON names prefer aliases
    regardless of their clause's expression precedence.
    """

    GROUP_BY_ALL_HAVING_MIN_VERSION: t.ClassVar[tuple[int, ...] | None] = None
    """First version where implicit GROUP BY ALL columns take precedence over HAVING aliases."""

    ANNOTATE_ALL_SCOPES = False
    """Whether to annotate all scopes during optimization. Used by BigQuery for UNNEST support."""

    DISABLES_ALIAS_REF_EXPANSION = False
    """
    Whether alias reference expansion is disabled for this dialect.

    Some dialects like Oracle do NOT support referencing aliases in projections or WHERE clauses.
    The original expression must be repeated instead.

    For example, in Oracle:
        SELECT y.foo AS bar, bar * 2 AS baz FROM y  -- INVALID
        SELECT y.foo AS bar, y.foo * 2 AS baz FROM y  -- VALID
    """

    SUPPORTS_ALIAS_REFS_IN_JOIN_CONDITIONS = False
    """
    Whether alias references are allowed in JOIN ... ON clauses.

    Most dialects do not support this, but Snowflake allows alias expansion in the JOIN ... ON
    clause (and almost everywhere else)

    For example, in Snowflake:
        SELECT a.id AS user_id FROM a JOIN b ON user_id = b.id  -- VALID

    Reference: https://docs.snowflake.com/en/sql-reference/sql/select#usage-notes
    """

    SUPPORTS_ORDER_BY_ALL = False
    """
    Whether ORDER BY ALL is supported (expands to all the selected columns) as in DuckDB, Spark3/Databricks
    """

    SUPPORTS_LIMIT_ALL = False
    """
    Whether LIMIT ALL is supported (equivalent to no limit) as in Postgres.
    """

    SUPPORTS_UPDATE_OR = False
    """Whether UPDATE accepts an OR conflict resolution algorithm before the table name."""

    PROJECTION_ALIASES_SHADOW_SOURCE_NAMES = False
    """
    Whether projection alias names can shadow table/source names in GROUP BY and HAVING clauses.

    In BigQuery, when a projection alias has the same name as a source table, the alias takes
    precedence in GROUP BY and HAVING clauses, and the table becomes inaccessible by that name.

    For example, in BigQuery:
        SELECT id, ARRAY_AGG(col) AS custom_fields
        FROM custom_fields
        GROUP BY id
        HAVING id >= 1

    The "custom_fields" source is shadowed by the projection alias, so we cannot qualify "id"
    with "custom_fields" in GROUP BY/HAVING.
    """

    TABLE_ALIASES_SHADOW_COLUMN_NAMES = False
    """
    Whether a whole-row reference to a table alias takes precedence over a same-named column.
    """

    TABLES_REFERENCEABLE_AS_COLUMNS = False
    """
    Whether table names can be referenced as columns (treated as structs).

    BigQuery allows tables to be referenced as columns in queries, automatically treating
    them as struct values containing all the table's columns.

    For example, in BigQuery:
        SELECT t FROM my_table AS t  -- Returns entire row as a struct
    """

    OUTER_COLUMNS_SHADOW_TABLE_ALIASES = False
    """
    Whether a column of an outer query takes precedence over a same-named table alias of the
    current query, when a table is referenced as a column.

    For example, in Postgres the subquery's `x` is the outer column `t.x`, not the row of `x`:
        SELECT (SELECT x FROM (SELECT 1 AS y) AS x) FROM (SELECT 2 AS x) AS t
    """

    CYCLIC_SELF_ALIAS_SHADOWS_OUTER = False
    """
    Whether aliasing an unqualified outer column projection to its own name (e.g. `SELECT v AS v`)
    triggers a cyclic lateral alias error because the dialect resolves bare names against same-level
    SELECT aliases before outer scopes (e.g. DuckDB).
    """

    SUPPORTS_STRUCT_STAR_EXPANSION = False
    """
    Whether the dialect supports expanding struct fields using star notation (e.g., struct_col.*).

    BigQuery allows struct fields to be expanded with the star operator:
        SELECT t.struct_col.* FROM table t
    RisingWave also allows struct field expansion with the star operator using parentheses:
        SELECT (t.struct_col).* FROM table t

    This expands to all fields within the struct.
    """

    STAR_ILIKE_BACKSLASH_ESCAPE = False
    """
    Whether a backslash in a `SELECT * ILIKE '<pattern>'` filter escapes the following character,
    so that e.g. `\\_` matches a literal underscore (Snowflake). When False, backslashes in the
    pattern are matched literally (DuckDB).
    """

    EXCLUDES_PSEUDOCOLUMNS_FROM_STAR = False
    """
    Whether pseudocolumns should be excluded from star expansion (SELECT *).

    Pseudocolumns are special dialect-specific columns (e.g., Oracle's ROWNUM, ROWID, LEVEL,
    or BigQuery's _PARTITIONTIME, _PARTITIONDATE) that are implicitly available but not part
    of the table schema. When this is True, SELECT * will not include these pseudocolumns;
    they must be explicitly selected.
    """

    USING_COLUMN_ORDER = UsingColumnOrder.USING_LIST
    """
    Where star expansion places the columns of a `USING` or `NATURAL` join.

    Given `a(a_id, k1, k2)` and `b(k2, b_id, k1)`, `SELECT * FROM a JOIN b USING (k2, k1)` returns:
    - `USING_LIST`: `k2, k1, a_id, b_id`
    - `LEFT_TABLE`: `k1, k2, a_id, b_id`
    - `IN_PLACE`: `a_id, k1, k2, b_id`

    When join columns come first, this applies at every join: each USING join moves its columns
    ahead of all the columns to its left.
    """

    QUERY_RESULTS_ARE_STRUCTS = False
    """
    Whether query results are typed as structs in metadata for type inference.

    In BigQuery, subqueries store their column types as a STRUCT in metadata,
    enabling special type inference for ARRAY(SELECT ...) expressions:
        ARRAY(SELECT x, y FROM t) → ARRAY<STRUCT<...>>

    For single column subqueries, BigQuery unwraps the struct:
        ARRAY(SELECT x FROM t) → ARRAY<type_of_x>

    This is metadata-only for type inference.
    """

    REQUIRES_PARENTHESIZED_STRUCT_ACCESS = False
    """
    Whether struct field access requires parentheses around the expression.

    RisingWave requires parentheses for struct field access in certain contexts:
        SELECT (col.field).subfield FROM table  -- Parentheses required

    Without parentheses, the parser may not correctly interpret nested struct access.

    Reference: https://docs.risingwave.com/sql/data-types/struct#retrieve-data-in-a-struct
    """

    SUPPORTS_NULL_TYPE = False
    """
    Whether NULL/VOID is supported as a valid data type (not just a value).

    Databricks and Spark v3+ support NULL as an actual type, allowing expressions like:
        SELECT NULL AS col  -- Has type NULL, not just value NULL
        CAST(x AS VOID)     -- Valid type cast
    """

    COALESCE_COMPARISON_NON_STANDARD = False
    """
    Whether COALESCE in comparisons has non-standard NULL semantics.

    We can't convert `COALESCE(x, 1) = 2` into `NOT x IS NULL AND x = 2` for redshift,
    because they are not always equivalent. For example,  if `x` is `NULL` and it comes
    from a table, then the result is `NULL`, despite `FALSE AND NULL` evaluating to `FALSE`.

    In standard SQL and most dialects, these expressions are equivalent, but Redshift treats
    table NULLs differently in this context.
    """

    FOLD_MIXED_TEMPORAL_COMPARISONS = True
    """Whether to compare literals of different temporal types as datetimes during simplification."""

    TIMESTAMPTZ_IS_UTC = False
    """Whether TIMESTAMPTZ values are fixed-UTC without session timezone or DST (e.g. BigQuery TIMESTAMP)."""

    HAS_DISTINCT_ARRAY_CONSTRUCTORS = False
    """
    Whether the ARRAY constructor is context-sensitive, i.e in Redshift ARRAY[1, 2, 3] != ARRAY(1, 2, 3)
    as the former is of type INT[] vs the latter which is SUPER
    """

    SUPPORTS_FIXED_SIZE_ARRAYS = False
    """
    Whether expressions such as x::INT[5] should be parsed as fixed-size array defs/casts e.g.
    in DuckDB. In dialects which don't support fixed size arrays such as Snowflake, this should
    be interpreted as a subscript/index operator.
    """

    STRICT_JSON_PATH_SYNTAX = True
    """Whether failing to parse a JSON path expression using the JSONPath dialect will log a warning."""

    JSON_PATH_SINGLE_DOT_IS_WILDCARD = False
    """Whether a single DOT in a JSON path (e.g. $.) is treated as a valid wildcard key."""

    ON_CONDITION_EMPTY_BEFORE_ERROR = True
    """Whether "X ON EMPTY" should come before "X ON ERROR" (for dialects like T-SQL, MySQL, Oracle)."""

    ARRAY_AGG_INCLUDES_NULLS: bool | None = True
    """Whether ArrayAgg needs to filter NULL values."""

    ARRAY_FUNCS_PROPAGATES_NULLS = False
    """Whether Array update functions return NULL when the input array is NULL."""

    ARRAY_REMOVE_PROPAGATES_NULLS = False
    """Whether ARRAY_REMOVE returns NULL when the removal value is NULL."""

    PROMOTE_TO_INFERRED_DATETIME_TYPE = False
    """
    This flag is used in the optimizer's canonicalize rule and determines whether x will be promoted
    to the literal's type in x::DATE < '2020-01-01 12:05:03' (i.e., DATETIME). When false, the literal
    is cast to x's type to match it instead.
    """

    SUPPORTS_VALUES_DEFAULT = True
    """Whether the DEFAULT keyword is supported in the VALUES clause."""

    NUMBERS_CAN_BE_UNDERSCORE_SEPARATED = False
    """Whether number literals can include underscores for better readability"""

    HEX_STRING_IS_INTEGER_TYPE: bool = False
    """Whether hex strings such as x'CC' evaluate to integer or binary/blob type"""

    REGEXP_EXTRACT_DEFAULT_GROUP = 0
    """The default value for the capturing group."""

    REGEXP_EXTRACT_POSITION_OVERFLOW_RETURNS_NULL = True
    """Whether REGEXP_EXTRACT returns NULL when the position arg exceeds the string length."""

    REGEXP_EXTRACT_NO_MATCH_RETURNS_NULL = True
    """Whether REGEXP_EXTRACT returns NULL rather than an empty string when the pattern does not match."""

    REGEXP_EXTRACT_MISSING_GROUP_RETURNS_EMPTY = False
    """Whether REGEXP_EXTRACT returns an empty string for a non-participating capture group."""

    SET_OP_DISTINCT_BY_DEFAULT: dict[Type[exp.Expr], bool | None] = {
        exp.Except: True,
        exp.Intersect: True,
        exp.Union: True,
    }
    """
    Whether a set operation uses DISTINCT by default. This is `None` when either `DISTINCT` or `ALL`
    must be explicitly specified.
    """

    INTERSECT_BINDS_TIGHTER_THAN_UNION_AND_EXCEPT = True
    """
    Whether INTERSECT binds more tightly than UNION and EXCEPT when a set operation chain isn't
    parenthesized. If False, all set operations have equal precedence and associate left to right.
    """

    CREATABLE_KIND_MAPPING: dict[str, str] = {}
    """
    Helper for dialects that use a different name for the same creatable kind. For example, the Clickhouse
    equivalent of CREATE SCHEMA is CREATE DATABASE.
    """

    ALTER_TABLE_SUPPORTS_CASCADE = False
    """
    Hive by default does not update the schema of existing partitions when a column is changed.
    the CASCADE clause is used to indicate that the change should be propagated to all existing partitions.
    the Spark dialect, while derived from Hive, does not support the CASCADE clause.
    """

    # Whether ADD is present for each column added by ALTER TABLE
    ALTER_TABLE_ADD_REQUIRED_FOR_EACH_COLUMN = True

    # Whether DROP is present for each column dropped by ALTER TABLE
    ALTER_TABLE_DROP_REQUIRED_FOR_EACH_COLUMN = True

    # Whether the value/LHS of the TRY_CAST(<value> AS <type>) should strictly be a
    # STRING type (Snowflake's case) or can be of any type
    TRY_CAST_REQUIRES_STRING: bool | None = None

    # Whether the double negation can be applied
    # Not safe with MySQL and SQLite due to type coercion (may not return boolean)
    SAFE_TO_ELIMINATE_DOUBLE_NEGATION = True

    # Whether numeric arithmetic comparisons like `x + 1 = 3` can be simplified to `x = 2`.
    # Not safe in SQLite due to flexible typing and column affinity coercion.
    SAFE_TO_SIMPLIFY_NUMERIC_EQUALITY = True

    # Whether `x IS NOT NULL` can be normalized to `NOT x IS NULL`
    NORMALIZE_NOT_NULL = True

    # Whether the INITCAP function supports custom delimiter characters as the second argument
    # Default delimiter characters for INITCAP function: whitespace and non-alphanumeric characters
    INITCAP_SUPPORTS_CUSTOM_DELIMITERS = True
    INITCAP_DEFAULT_DELIMITER_CHARS = " \t\n\r\f\v!\"#$%&'()*+,\\-./:;<=>?@\\[\\]^_`{|}~"

    BYTE_STRING_IS_BYTES_TYPE: bool = False
    """
    Whether byte string literals (ex: BigQuery's b'...') are typed as BYTES/BINARY
    """

    UUID_IS_STRING_TYPE: bool = False
    """
    Whether a UUID is considered a string or a UUID type.
    """

    JSON_EXTRACT_SCALAR_SCALAR_ONLY = False
    """
    Whether JSON_EXTRACT_SCALAR returns null if a non-scalar value is selected.
    """

    DEFAULT_FUNCTIONS_COLUMN_NAMES: dict[Type[exp.Func], str | tuple[str, ...]] = {}
    """
    Maps function expressions to their default output column name(s).

    For example, in Postgres, generate_series function outputs a column named "generate_series" by default,
    so we map the ExplodingGenerateSeries expression to "generate_series" string.
    """

    DEFAULT_NULL_TYPE = exp.DType.UNKNOWN
    """
    The default type of NULL for producing the correct projection type.

    For example, in BigQuery the default type of the NULL value is INT64.
    """

    LEAST_GREATEST_IGNORES_NULLS = True
    """
    Whether LEAST/GREATEST functions ignore NULL values, e.g:
    - BigQuery, Snowflake, MySQL, Presto/Trino: LEAST(1, NULL, 2) -> NULL
    - Spark, Postgres, DuckDB, TSQL: LEAST(1, NULL, 2) -> 1
    """

    PRIORITIZE_NON_LITERAL_TYPES = False
    """
    Whether to prioritize non-literal types over literals during type annotation.
    """

    # (inclusive max, type) pairs for integer literals, tried in order; a None max is unbounded
    INT_LITERAL_TYPES: tuple[tuple[int | None, exp.DType], ...] = ((None, exp.DType.INT),)

    ALIAS_POST_VERSION = True
    """Whether the table alias comes after version (timestamp or iceberg snapshot)."""

    # --- Autofilled ---

    tokenizer_class = Tokenizer
    jsonpath_tokenizer_class = JSONPathTokenizer
    parser_class = BaseParser
    generator_class = Generator

    # A trie of the time_mapping keys
    TIME_TRIE: dict = {}
    FORMAT_TRIE: dict = {}

    INVERSE_TIME_MAPPING: dict[str, str] = {}
    INVERSE_TIME_TRIE: dict = {}
    INVERSE_FORMAT_MAPPING: dict[str, str] = {}
    INVERSE_FORMAT_TRIE: dict = {}

    INVERSE_CREATABLE_KIND_MAPPING: dict[str, str] = {}

    ESCAPED_SEQUENCES: dict[str, str] = {}

    # Delimiters for string literals and identifiers
    QUOTE_START = "'"
    QUOTE_END = "'"
    IDENTIFIER_START = '"'
    IDENTIFIER_END = '"'

    VALID_INTERVAL_UNITS: set[str] = set()

    # Delimiters for bit, hex, byte and unicode literals
    BIT_START: str | None = None
    BIT_END: str | None = None
    HEX_START: str | None = None
    HEX_END: str | None = None
    BYTE_START: str | None = None
    BYTE_END: str | None = None
    UNICODE_START: str | None = None
    UNICODE_END: str | None = None

    DATE_PART_MAPPING = {
        "Y": "YEAR",
        "YY": "YEAR",
        "YYY": "YEAR",
        "YYYY": "YEAR",
        "YR": "YEAR",
        "YEARS": "YEAR",
        "YRS": "YEAR",
        "MM": "MONTH",
        "MON": "MONTH",
        "MONS": "MONTH",
        "MONTHS": "MONTH",
        "D": "DAY",
        "DD": "DAY",
        "DAYS": "DAY",
        "DAYOFMONTH": "DAY",
        "DAY OF WEEK": "DAYOFWEEK",
        "WEEKDAY": "DAYOFWEEK",
        "DOW": "DAYOFWEEK",
        "DW": "DAYOFWEEK",
        "WEEKDAY_ISO": "DAYOFWEEKISO",
        "DOW_ISO": "DAYOFWEEKISO",
        "DW_ISO": "DAYOFWEEKISO",
        "DAYOFWEEK_ISO": "DAYOFWEEKISO",
        "DAY OF YEAR": "DAYOFYEAR",
        "DOY": "DAYOFYEAR",
        "DY": "DAYOFYEAR",
        "W": "WEEK",
        "WK": "WEEK",
        "WEEKOFYEAR": "WEEK",
        "WOY": "WEEK",
        "WY": "WEEK",
        "WEEK_ISO": "WEEKISO",
        "WEEKOFYEARISO": "WEEKISO",
        "WEEKOFYEAR_ISO": "WEEKISO",
        "Q": "QUARTER",
        "QTR": "QUARTER",
        "QTRS": "QUARTER",
        "QUARTERS": "QUARTER",
        "H": "HOUR",
        "HH": "HOUR",
        "HR": "HOUR",
        "HOURS": "HOUR",
        "HRS": "HOUR",
        "M": "MINUTE",
        "MI": "MINUTE",
        "MIN": "MINUTE",
        "MINUTES": "MINUTE",
        "MINS": "MINUTE",
        "S": "SECOND",
        "SEC": "SECOND",
        "SECONDS": "SECOND",
        "SECS": "SECOND",
        "MS": "MILLISECOND",
        "MSEC": "MILLISECOND",
        "MSECS": "MILLISECOND",
        "MSECOND": "MILLISECOND",
        "MSECONDS": "MILLISECOND",
        "MILLISEC": "MILLISECOND",
        "MILLISECS": "MILLISECOND",
        "MILLISECON": "MILLISECOND",
        "MILLISECONDS": "MILLISECOND",
        "US": "MICROSECOND",
        "USEC": "MICROSECOND",
        "USECS": "MICROSECOND",
        "MICROSEC": "MICROSECOND",
        "MICROSECS": "MICROSECOND",
        "USECOND": "MICROSECOND",
        "USECONDS": "MICROSECOND",
        "MICROSECONDS": "MICROSECOND",
        "NS": "NANOSECOND",
        "NSEC": "NANOSECOND",
        "NANOSEC": "NANOSECOND",
        "NSECOND": "NANOSECOND",
        "NSECONDS": "NANOSECOND",
        "NANOSECS": "NANOSECOND",
        "EPOCH_SECOND": "EPOCH",
        "EPOCH_SECONDS": "EPOCH",
        "EPOCH_MILLISECONDS": "EPOCH_MILLISECOND",
        "EPOCH_MICROSECONDS": "EPOCH_MICROSECOND",
        "EPOCH_NANOSECONDS": "EPOCH_NANOSECOND",
        "TZH": "TIMEZONE_HOUR",
        "TZM": "TIMEZONE_MINUTE",
        "DEC": "DECADE",
        "DECS": "DECADE",
        "DECADES": "DECADE",
        "MIL": "MILLENNIUM",
        "MILS": "MILLENNIUM",
        "MILLENIA": "MILLENNIUM",
        "C": "CENTURY",
        "CENT": "CENTURY",
        "CENTS": "CENTURY",
        "CENTURIES": "CENTURY",
    }

    # Aliases used only when generating EXTRACT.
    EXTRACT_DATE_PART_MAPPING: t.ClassVar[dict[str, str]] = {}

    # Specifies what types a given type can be coerced into
    COERCES_TO: dict[exp.DType, set[exp.DType]] = {}

    # Specifies type inference & validation rules for expressions
    EXPRESSION_METADATA = EXPRESSION_METADATA.copy()

    # Determines the supported Dialect instance settings
    SUPPORTED_SETTINGS = {
        "normalization_strategy",
        "version",
    }

    @classmethod
    def get_or_raise(cls, dialect: DialectType) -> Dialect:
        """
        Look up a dialect in the global dialect registry and return it if it exists.

        Args:
            dialect: The target dialect. If this is a string, it can be optionally followed by
                additional key-value pairs that are separated by commas and are used to specify
                dialect settings, such as whether the dialect's identifiers are case-sensitive.

        Example:
            >>> from sqlglot.dialects.dialect import Dialect
            >>> dialect = Dialect.get_or_raise("duckdb")
            >>> dialect = Dialect.get_or_raise("mysql, normalization_strategy = case_sensitive")

        Returns:
            The corresponding Dialect instance.
        """

        if not dialect:
            return cls()
        if isinstance(dialect, _Dialect):
            return dialect()
        if isinstance(dialect, Dialect):
            return dialect
        if isinstance(dialect, str):
            try:
                dialect_name, *kv_strings = dialect.split(",")
                kv_pairs = (kv.split("=") for kv in kv_strings)
                kwargs = {}
                for pair in kv_pairs:
                    key = pair[0].strip()
                    value: bool | str | None = None

                    if len(pair) == 1:
                        # Default initialize standalone settings to True
                        value = True
                    elif len(pair) == 2:
                        value = pair[1].strip()

                    kwargs[key] = to_bool(value)

            except ValueError:
                raise ValueError(
                    f"Invalid dialect format: '{dialect}'. "
                    "Please use the correct format: 'dialect [, k1 = v2 [, ...]]'."
                )

            result = cls.get(dialect_name.strip())
            if not result:
                # Include both built-in dialects and any loaded dialects for better error messages
                all_dialects = set(DIALECT_MODULE_NAMES) | set(cls._classes.keys())
                suggest_closest_match_and_fail("dialect", dialect_name, all_dialects)

            assert result is not None
            return result(**kwargs)

        raise ValueError(f"Invalid dialect type for '{dialect}': '{type(dialect)}'.")

    @classmethod
    def format_time(cls, expression: str | exp.Expr | None) -> exp.Expr | None:
        """Converts a time format in this dialect to its equivalent Python `strftime` format."""
        if isinstance(expression, str):
            return exp.Literal.string(
                # the time formats are quoted
                format_time(expression[1:-1], cls.TIME_MAPPING, cls.TIME_TRIE) or ""
            )

        if expression and expression.is_string:
            return exp.Literal.string(
                format_time(expression.this, cls.TIME_MAPPING, cls.TIME_TRIE) or ""
            )

        return expression

    def __init__(self, **kwargs) -> None:
        parts = str(kwargs.pop("version", sys.maxsize)).split(".")
        parts.extend(["0"] * (3 - len(parts)))
        self.version = tuple(int(p) for p in parts[:3])

        normalization_strategy = kwargs.pop("normalization_strategy", None)
        if normalization_strategy is None:
            self.normalization_strategy = self.NORMALIZATION_STRATEGY
        else:
            self.normalization_strategy = NormalizationStrategy(normalization_strategy.upper())

        self.settings = kwargs

        for unsupported_setting in kwargs.keys() - self.SUPPORTED_SETTINGS:
            suggest_closest_match_and_fail("setting", unsupported_setting, self.SUPPORTED_SETTINGS)

    def __eq__(self, other: object) -> bool:
        # Does not currently take dialect state into account
        return type(self) == other

    def __hash__(self) -> int:
        # Does not currently take dialect state into account
        return hash(type(self))

    def column_alias_precedence(
        self, clause: exp.Expr, expression: exp.Expr | None = None
    ) -> AliasPrecedence:
        """Resolve clause precedence, accounting for standalone output references."""
        if (
            isinstance(clause, (exp.Order, exp.Distinct))
            and expression is not None
            and isinstance(expression.unnest(), exp.Column)
        ):
            return AliasPrecedence.ALIAS
        return self.COLUMN_ALIAS_PRECEDENCE.get(type(clause), AliasPrecedence.ALIAS)

    def normalize_identifier(self, expression: E) -> E:
        """
        Transforms an identifier in a way that resembles how it'd be resolved by this dialect.

        For example, an identifier like `FoO` would be resolved as `foo` in Postgres, because it
        lowercases all unquoted identifiers. On the other hand, Snowflake uppercases them, so
        it would resolve it as `FOO`. If it was quoted, it'd need to be treated as case-sensitive,
        and so any normalization would be prohibited in order to avoid "breaking" the identifier.

        There are also dialects like Spark, which are case-insensitive even when quotes are
        present, and dialects like MySQL, whose resolution rules match those employed by the
        underlying operating system, for example they may always be case-sensitive in Linux.

        Finally, the normalization behavior of some engines can even be controlled through flags,
        like in Redshift's case, where users can explicitly set enable_case_sensitive_identifier.

        SQLGlot aims to understand and handle all of these different behaviors gracefully, so
        that it can analyze queries in the optimizer and successfully capture their semantics.
        """
        if not isinstance(expression, exp.Identifier):
            return expression

        strategy = self.normalization_strategy
        if strategy is NormalizationStrategy.CASE_SENSITIVE:
            return expression

        if strategy is NormalizationStrategy.CASE_INSENSITIVE_EXCEPT_TABLES:
            parent = expression.parent
            while isinstance(parent, exp.Dot):
                parent = parent.parent

            # Table and UDF names are case-sensitive. Tables are detected by whether they're
            # qualified, which is generally correct for BigQuery, whose tables must be qualified
            # with at least a dataset, unless @@dataset_id is set.
            if (
                isinstance(parent, exp.UserDefinedFunction)
                or (
                    isinstance(parent, exp.Table)
                    and parent.db
                    and (parent.meta_get("quoted_table") or not parent.meta_get("maybe_column"))
                )
                or expression.meta_get("is_table")
            ):
                return expression
        elif expression.quoted and strategy not in (
            NormalizationStrategy.CASE_INSENSITIVE,
            NormalizationStrategy.CASE_INSENSITIVE_UPPERCASE,
        ):
            return expression

        if strategy in (
            NormalizationStrategy.UPPERCASE,
            NormalizationStrategy.CASE_INSENSITIVE_UPPERCASE,
        ):
            normalized = (
                expression.this.translate(ASCII_UPPER)
                if self.ASCII_ONLY_NORMALIZATION
                else expression.this.upper()
            )
        else:
            normalized = (
                expression.this.translate(ASCII_LOWER)
                if self.ASCII_ONLY_NORMALIZATION
                else expression.this.lower()
            )

        expression.set("this", normalized)

        return expression

    def case_sensitive(self, text: str) -> bool:
        """Checks if text contains any case sensitive characters, based on the dialect's rules."""
        if self.normalization_strategy in (
            NormalizationStrategy.CASE_INSENSITIVE,
            NormalizationStrategy.CASE_INSENSITIVE_EXCEPT_TABLES,
        ):
            return False

        unsafe = (
            str.islower
            if self.normalization_strategy is NormalizationStrategy.UPPERCASE
            else str.isupper
        )
        return any(unsafe(char) for char in text)

    def can_quote(self, identifier: exp.Identifier, identify: str | bool = "safe") -> bool:
        """Checks if an identifier can be quoted

        Args:
            identifier: The identifier to check.
            identify:
                `True`: Always returns `True` except for certain cases.
                `"safe"`: Only returns `True` if the identifier is case-insensitive.
                `"unsafe"`: Only returns `True` if the identifier is case-sensitive.

        Returns:
            Whether the given text can be identified.
        """
        if identifier.quoted:
            return True
        if not identify:
            return False
        if isinstance(identifier.parent, exp.Func):
            return False
        if identify is True:
            return True

        is_safe = not self.case_sensitive(identifier.this) and bool(
            exp.SAFE_IDENTIFIER_RE.match(identifier.this)
        )

        if identify == "safe":
            return is_safe
        if identify == "unsafe":
            return not is_safe

        raise ValueError(f"Unexpected argument for identify: '{identify}'")

    def quote_identifier(self, expression: E, identify: bool = True) -> E:
        """
        Adds quotes to a given expression if it is an identifier.

        Args:
            expression: The expression of interest. If it's not an `Identifier`, this method is a no-op.
            identify: If set to `False`, the quotes will only be added if the identifier is deemed
                "unsafe", with respect to its characters and this dialect's normalization strategy.
        """
        if isinstance(expression, exp.Identifier):
            expression.set("quoted", self.can_quote(expression, identify or "unsafe"))
        return expression

    def to_json_path(self, path: exp.Expr | None) -> exp.Expr | None:
        if isinstance(path, exp.Literal):
            path_text = path.name
            if path.is_number:
                path_text = f"[{path_text}]"
            try:
                return parse_json_path(path_text, self)
            except (ParseError, TokenError) as e:
                if self.STRICT_JSON_PATH_SYNTAX and not path_text.lstrip().startswith(
                    ("lax", "strict")
                ):
                    logger.warning(f"Invalid JSON path syntax. {str(e)}")

        return path

    def parse(self, sql: str, **opts: Unpack[ParserArgs]) -> list[exp.Expr | None]:
        return self.parser(**opts).parse(self.tokenize(sql), sql)

    def parse_into(
        self, expression_type: exp.IntoType, sql: str, **opts: Unpack[ParserArgs]
    ) -> list[exp.Expr | None]:
        return self.parser(**opts).parse_into(expression_type, self.tokenize(sql), sql)

    def generate(
        self, expression: exp.Expr, copy: bool = True, **opts: Unpack[GeneratorArgs]
    ) -> str:
        return self.generator(**opts).generate(expression, copy=copy)

    def transpile(self, sql: str, **opts: Unpack[GeneratorArgs]) -> list[str]:
        return [
            self.generate(expression, copy=False, **opts) if expression else ""
            for expression in self.parse(sql)
        ]

    def tokenize(self, sql: str, dialect: DialectType = None) -> list[Token]:
        return self.tokenizer(dialect=dialect).tokenize(sql)

    def tokenizer(self, dialect: DialectType = None) -> Tokenizer:
        return self.tokenizer_class(dialect=dialect or self)

    def jsonpath_tokenizer(self, dialect: DialectType = None) -> JSONPathTokenizer:
        return self.jsonpath_tokenizer_class(dialect=dialect or self)

    def parser(self, **opts: Unpack[ParserArgs]) -> Parser:
        args: ParserArgs = {"dialect": self, **opts}
        return self.parser_class(**args)

    def generator(self, **opts: Unpack[GeneratorArgs]) -> Generator:
        args: GeneratorArgs = {"dialect": self, **opts}
        return self.generator_class(**args)

    def generate_values_aliases(self, expression: exp.Values) -> list[exp.Identifier]:
        return [
            exp.to_identifier(f"_col_{i}")
            for i, _ in enumerate(expression.expressions[0].expressions)
        ]

    def int_literal_type(self, expression: exp.Literal) -> exp.DataType | exp.DType:
        return self.integer_type_for_value(int(expression.to_py()))

    def integer_type_for_value(self, value: int | Decimal) -> exp.DType:
        """Return the type of an integer literal with the given value."""
        for bound, int_type in self.INT_LITERAL_TYPES:
            if bound is None or value <= bound:
                return int_type
        return exp.DType.INT

    def decimal_literal_type(self, text: str) -> exp.DataType | exp.DType:
        return exp.DType.DOUBLE


DialectType = t.Union[str, Dialect, Type[Dialect], None]


def rename_func(name: str) -> t.Callable[[Generator, exp.Expr], str]:
    return lambda self, expression: self.func(name, *flatten(expression.args.values()))


def mod_func_sql(self: Generator, expression: exp.Mod) -> str:
    expr = expression.expression
    if expr is not None and not self.dialect.SAFE_DIVISION and expression.args.get("safe"):
        expr = exp.Nullif(this=expr.copy(), expression=exp.Literal.number(0))
    return self.func("MOD", expression.this, expr)


def guard_safe_zero_based_bracket(
    self: Generator, expression: exp.Bracket, key: exp.Expr | None, access_sql: str
) -> str:
    # BigQuery SAFE_OFFSET(i) returns NULL for negative indices, whereas 1-based targets
    # like DuckDB, Presto, Spark, and ClickHouse index from the end on negative indices (or error on 0).
    if (
        expression.args.get("offset") == 0
        and expression.args.get("safe") is True
        and key is not None
    ):
        typed_this = expression.this
        if typed_this and not typed_this.type and not expression.args.get("json_access"):
            from sqlglot.optimizer.annotate_types import annotate_types

            typed_this = annotate_types(typed_this.copy(), dialect=self.dialect)

        min_index = (
            0
            if expression.args.get("json_access")
            or len(expression.expressions) != 1
            or (
                typed_this
                and typed_this.type
                and not typed_this.is_type(exp.DType.UNKNOWN, exp.DType.ARRAY)
            )
            else 1
        )
        if not (isinstance(key, exp.Literal) and key.is_int and int(key.to_py()) >= min_index):
            case: exp.Expr = exp.Case(ifs=[exp.If(this=key.copy() >= min_index, true=access_sql)])
            if (
                isinstance(expression.parent, (exp.Dot, exp.Bracket))
                and expression.parent.this is expression
            ):
                case = exp.paren(case, copy=False)
            return self.sql(case)
    return access_sql


def bracket_to_element_at_sql(self: Generator, expression: exp.Bracket) -> str:
    index = seq_get(self.bracket_offset_expressions(expression, index_offset=1), 0)
    return guard_safe_zero_based_bracket(
        self, expression, index, self.func("ELEMENT_AT", expression.this, index)
    )


def add_unnest_join_on_true(expression: exp.Join) -> exp.Join:
    if (
        not expression.args.get("using")
        and not expression.args.get("on")
        and not expression.args.get("nearest")
        and not expression.method
        and expression.kind in ("", "INNER", "OUTER")
        and (expression.side == "LEFT" or expression.kind == "INNER")
        and (
            isinstance(expression.this, exp.Unnest)
            or (
                isinstance(expression.this, exp.Lateral)
                and isinstance(expression.this.this, exp.Unnest)
            )
        )
    ):
        return expression.on(exp.true())
    return expression


def array_position_sql(
    zero_on_miss: bool = False,
) -> t.Callable[[Generator, exp.ArrayPosition], str]:
    def _array_position_sql(self: Generator, expression: exp.ArrayPosition) -> str:
        # Check `is not True` (not truthiness): 3-arg Postgres/Presto ARRAY_POSITION(arr, val, n)
        # stores the 3rd SQL argument (an Expr) in args["zero_based"] via from_arg_list.
        if expression.args.get("zero_based") is not True:
            return self.function_fallback_sql(expression)

        pos: exp.Expr = exp.ArrayPosition(
            this=expression.this.copy() if expression.this else None,
            expression=expression.expression.copy() if expression.expression else None,
        )
        if zero_on_miss:
            pos = exp.Nullif(this=pos, expression=exp.Literal.number(0))

        result: exp.Expr = exp.Sub(this=pos, expression=exp.Literal.number(1))
        parent = expression.parent
        if isinstance(parent, (exp.Binary, exp.Unary)) and not isinstance(
            parent, (exp.Paren, exp.Predicate)
        ):
            result = exp.paren(result, copy=False)
        return self.sql(result)

    return _array_position_sql


def array_slice_to_slice_sql(
    self: Generator, expression: exp.ArraySlice, name: str = "SLICE"
) -> str:
    start = expression.args.get("start")
    end = expression.args.get("end")

    # Preserve unmarked slices and bounds that require runtime normalization or narrowing.
    if (
        expression.args.get("is_length") is False
        and expression.args.get("step") is None
        and start is not None
        and start.is_int
        and end is not None
        and end.is_int
    ):
        start_py = int(start.to_py())
        end_py = int(end.to_py())
        if expression.args.get("zero_based"):
            if 0 <= start_py <= 2**31 - 2 and 0 <= end_py <= 2**31 - 2:
                length = max(
                    end_py - start_py + (1 if expression.args.get("inclusive_end") else 0),
                    0,
                )
                return self.func(
                    name,
                    expression.this,
                    exp.Literal.number(start_py + 1),
                    exp.Literal.number(length),
                )
        elif 0 <= start_py <= 2**31 - 1 and 0 <= end_py <= 2**31 - 1:
            start_value = max(start_py, 1)
            return self.func(
                name,
                expression.this,
                exp.Literal.number(start_value),
                exp.Literal.number(max(end_py - start_value + 1, 0)),
            )

    return rename_func(name)(self, expression)


@unsupported_args("accuracy")
def approx_count_distinct_sql(self: Generator, expression: exp.ApproxDistinct) -> str:
    return self.func("APPROX_COUNT_DISTINCT", expression.this)


def if_sql(
    name: str = "IF", false_value: exp.Expr | str | None = None
) -> t.Callable[[Generator, exp.If], str]:
    def _if_sql(self: Generator, expression: exp.If) -> str:
        return self.func(
            name,
            expression.this,
            expression.args.get("true"),
            expression.args.get("false") or false_value,
        )

    return _if_sql


def arrow_json_extract_sql(
    self: Generator,
    expression: JSON_EXTRACT_TYPE,
    op: str | None = None,
) -> str:
    this = expression.this
    needs_json_cast = (
        self.JSON_TYPE_REQUIRED_FOR_EXTRACTION and isinstance(this, exp.Literal) and this.is_string
    )
    needs_path_paren = isinstance(expression.expression, WRAPPED_JSON_PATH_EXPRESSIONS)
    if needs_json_cast or needs_path_paren:
        copied = expression.copy()
        if needs_json_cast and copied.this is not None:
            copied.set("this", exp.cast(copied.this, exp.DType.JSON, copy=False))
        if needs_path_paren and copied.expression is not None:
            copied.set("expression", exp.paren(copied.expression, copy=False))
        copied.parent = expression.parent
        copied.arg_key = expression.arg_key
        copied.index = expression.index
        expression = copied

    op = op or ("->" if isinstance(expression, exp.JSONExtract) else "->>")
    return self.binary(expression, op)


def inline_array_sql(self: Generator, expression: exp.Expr) -> str:
    return f"[{self.expressions(expression, dynamic=True, new_line=True, skip_first=True, skip_last=True)}]"


def inline_array_unless_query(self: Generator, expression: exp.Expr) -> str:
    elem = seq_get(expression.expressions, 0)
    if (
        len(expression.expressions) == 1
        and isinstance(elem, (exp.Query, exp.Values))
        # value_constructor=True keeps scalar subqueries as array elements. In [(SELECT …)], the
        # subquery supplies one scalar value; in ARRAY(SELECT …) (BigQuery), the query supplies rows.
        and not expression.args.get("value_constructor")
    ):
        return self.func("ARRAY", elem)
    return inline_array_sql(self, expression)


def no_ilike_sql(self: Generator, expression: exp.ILike) -> str:
    return self.like_sql(
        exp.Like(
            this=exp.Lower(this=expression.this.copy() if expression.this is not None else None),
            expression=exp.Lower(
                this=expression.expression.copy() if expression.expression is not None else None
            ),
            negate=expression.args.get("negate"),
        )
    )


def no_paren_current_date_sql(self: Generator, expression: exp.CurrentDate) -> str:
    zone = self.sql(expression, "this")
    return f"CURRENT_DATE AT TIME ZONE {zone}" if zone else "CURRENT_DATE"


def no_recursive_cte_sql(self: Generator, expression: exp.With) -> str:
    if expression.args.get("recursive"):
        self.unsupported("Recursive CTEs are unsupported")
        expression = expression.copy()
        expression.set("recursive", False)
    return self.with_sql(expression)


def no_tablesample_sql(self: Generator, expression: exp.TableSample) -> str:
    self.unsupported("TABLESAMPLE unsupported")
    return self.sql(expression.this)


def no_pivot_sql(self: Generator, expression: exp.Pivot) -> str:
    self.unsupported("PIVOT unsupported")
    return ""


def no_trycast_sql(self: Generator, expression: exp.TryCast) -> str:
    self.unsupported("TRY_CAST is unsupported. CAST may not return NULL on conversion failure.")
    return self.cast_sql(expression)


def no_comment_column_constraint_sql(
    self: Generator, expression: exp.CommentColumnConstraint
) -> str:
    self.unsupported("CommentColumnConstraint unsupported")
    return ""


def no_map_from_entries_sql(self: Generator, expression: exp.MapFromEntries) -> str:
    self.unsupported("MAP_FROM_ENTRIES unsupported")
    return ""


def no_filter_sql(self: Generator, expression: exp.Filter) -> str:
    # Rewrite `AGG(x) FILTER (WHERE cond)` into an equivalent conditional aggregation, i.e. wrap
    # the input values in an IF, which works because aggregate functions skip NULLs
    agg = expression.this
    # IGNORE/RESPECT NULLS can wrap the aggregate, but the condition still belongs to its arguments
    if isinstance(agg, (exp.IgnoreNulls, exp.RespectNulls)):
        agg = agg.this

    agg_arg = seq_get(agg.expressions, 0) if isinstance(agg, exp.Anonymous) else agg.this
    cond = expression.expression.this

    # Folding the condition into COUNT_IF's predicate avoids an IF that returns a predicate, which
    # dialects without a boolean type (e.g. T-SQL) reject
    if isinstance(agg, exp.CountIf):
        rewritten: exp.Expr | None = None
        if isinstance(agg_arg, exp.Distinct):
            inner_cond = seq_get(agg_arg.expressions, 0)
            if inner_cond is not None:
                rewritten = exp.CountIf(this=exp.Distinct(expressions=[exp.and_(cond, inner_cond)]))
        elif agg_arg is not None:
            rewritten = exp.CountIf(this=exp.and_(cond, agg_arg))
        if rewritten is not None:
            rewritten.parent = expression.parent
            rewritten.arg_key = expression.arg_key
            rewritten.index = expression.index
            return self.sql(rewritten)

    # `COUNT(*/t.*) FILTER (WHERE cond)` counts qualifying rows, but a star can't be an IF
    # argument: `IF(cond, *, NULL)` expands to multiple columns once the table has 2+ of
    # them. Each dialect generates CountIf in its own way instead, e.g. COUNT_IF or COUNTIF.
    if isinstance(agg, exp.Count) and (agg_arg is None or agg_arg.is_star):
        rewritten_count = exp.CountIf(this=cond.copy())
        rewritten_count.parent = expression.parent
        rewritten_count.arg_key = expression.arg_key
        rewritten_count.index = expression.index
        return self.sql(rewritten_count)

    copied = expression.copy()
    copied.parent = expression.parent
    copied.arg_key = expression.arg_key
    copied.index = expression.index
    agg = copied.this
    if isinstance(agg, (exp.IgnoreNulls, exp.RespectNulls)):
        agg = agg.this

    agg_arg = seq_get(agg.expressions, 0) if isinstance(agg, exp.Anonymous) else agg.this
    cond = copied.expression.this

    if isinstance(agg, exp.WithinGroup):
        # Ordered-set aggregates take their input from the ORDER BY key, so the
        # condition has to wrap that instead of the aggregate's own argument
        if isinstance(agg_arg, (exp.Mode, *exp.PERCENTILES)):
            for ordered in agg.expression.expressions:
                key = ordered.this
                key.replace(exp.If(this=cond.copy(), true=key.copy(), false=exp.null()))

            return self.sql(copied.this)

        # Besides the ordered-set aggregates, these are the only functions that take WITHIN GROUP
        # and the input values as arguments, so anything else can't be rewritten correctly
        wg_agg = (
            agg_arg.this if isinstance(agg_arg, (exp.IgnoreNulls, exp.RespectNulls)) else agg_arg
        )
        if isinstance(wg_agg, (exp.ArrayAgg, exp.GroupConcat)):
            agg_arg = wg_agg.this
        else:
            self.unsupported("Unable to rewrite FILTER into the aggregate's arguments")
            return self.sql(copied.this)

    # Aggregate-level modifiers (`DISTINCT`, `ORDER BY`, `LIMIT`, `HAVING MAX/MIN`, inner
    # `IGNORE/RESPECT NULLS`) belong around the filtered input expression, not inside `IF(...)`.
    inner_ignore_nulls = False
    inner_respect_nulls = False
    extra_targets: list[exp.Expr] = []
    while isinstance(
        agg_arg, (exp.Limit, exp.Order, exp.HavingMax, exp.IgnoreNulls, exp.RespectNulls)
    ):
        if isinstance(agg_arg, exp.IgnoreNulls):
            inner_ignore_nulls = True
        elif isinstance(agg_arg, exp.RespectNulls):
            inner_respect_nulls = True
        elif isinstance(agg_arg, exp.HavingMax) and isinstance(agg_arg.expression, exp.Expr):
            extra_targets.append(agg_arg.expression)
        agg_arg = agg_arg.this

    if isinstance(agg_arg, exp.Distinct):
        targets = list(agg_arg.expressions)
    else:
        targets = [agg_arg]

    targets.extend(extra_targets)
    if isinstance(agg, (exp.ArgMax, exp.ArgMin)) and isinstance(agg.expression, exp.Expr):
        targets.append(agg.expression)

    for target in targets:
        if isinstance(target, exp.Expr):
            target.replace(exp.If(this=cond.copy(), true=target.copy(), false=exp.null()))

    # In dialects where ARRAY_AGG keeps NULLs (e.g. BigQuery, which even fails on them), the
    # rows that don't satisfy the condition have to be dropped explicitly
    array_agg: exp.ArrayAgg | None = None
    has_ignore_nulls = isinstance(copied.this, exp.IgnoreNulls) or inner_ignore_nulls
    has_respect_nulls = isinstance(copied.this, exp.RespectNulls) or inner_respect_nulls
    if isinstance(agg, exp.ArrayAgg):
        array_agg = agg
    elif isinstance(agg, exp.WithinGroup):
        if isinstance(agg.this, exp.ArrayAgg):
            array_agg = agg.this
        elif isinstance(agg.this, exp.IgnoreNulls) and isinstance(agg.this.this, exp.ArrayAgg):
            array_agg = agg.this.this
            has_ignore_nulls = True
        elif isinstance(agg.this, exp.RespectNulls) and isinstance(agg.this.this, exp.ArrayAgg):
            array_agg = agg.this.this
            has_respect_nulls = True

    if array_agg is not None and self.dialect.ARRAY_AGG_INCLUDES_NULLS:
        if has_respect_nulls:
            self.unsupported("Unable to preserve RESPECT NULLS when rewriting FILTER on ARRAY_AGG")
        else:
            # IGNORE NULLS already drops them, so no extra FILTER (WHERE x IS NOT NULL) is needed
            array_agg.set("nulls_excluded", None)
            if not has_ignore_nulls and copied.this is not None:
                ignored = exp.IgnoreNulls(this=copied.this)
                ignored.parent = expression.parent
                ignored.arg_key = expression.arg_key
                ignored.index = expression.index
                return self.sql(ignored)

    return self.sql(copied.this)


def property_sql(self: Generator, expression: exp.Property) -> str:
    return f"{self.property_name(expression, string_key=True)}={self.sql(expression, 'value')}"


def strposition_sql(
    self: Generator,
    expression: exp.StrPosition,
    func_name: str = "STRPOS",
    supports_position: bool = False,
    supports_occurrence: bool = False,
    use_ansi_position: bool = True,
    supports_clamp_position: bool = False,
) -> str:
    string = expression.this
    substr = expression.args.get("substr")
    if string is None or substr is None:
        return self.function_fallback_sql(expression)

    position = expression.args.get("position")
    occurrence = expression.args.get("occurrence")
    clamp_position = bool(expression.args.get("clamp_position"))
    zero = exp.Literal.number(0)
    one = exp.Literal.number(1)

    if occurrence and not supports_occurrence:
        self.unsupported(f"{func_name} does not support the occurrence parameter.")

    pos_val: int | None = None
    if position:
        sign = 1
        cur: exp.Expr | None = position
        while True:
            if isinstance(cur, exp.Paren):
                cur = cur.this
            elif isinstance(cur, exp.Neg):
                sign = -sign
                cur = cur.this
            else:
                break
        if cur is not None and cur.is_int:
            pos_val = sign * int(cur.to_py())

    pos_expr: exp.Expr | None = position.copy() if position else None
    if pos_expr is not None and clamp_position and not supports_clamp_position:
        if pos_val is None or pos_val <= 0:
            pos_expr = exp.If(
                this=exp.LTE(this=pos_expr.copy(), expression=zero.copy()),
                true=one.copy(),
                false=pos_expr.copy(),
            )

    if supports_occurrence and occurrence and supports_position and not pos_expr:
        pos_expr = one.copy()

    transpile_position = pos_expr is not None and not supports_position
    if transpile_position and not clamp_position and pos_val is not None and pos_val <= 0:
        self.unsupported(f"{func_name} does not support non-positive position.")

    string_expr: exp.Expr = string.copy()
    if transpile_position:
        assert pos_expr is not None
        string_expr = exp.Substring(this=string_expr, start=pos_expr.copy())

    substr_expr = substr.copy()
    if func_name == "POSITION" and use_ansi_position:
        func = exp.Anonymous(
            this=func_name, expressions=[exp.In(this=substr_expr, field=string_expr)]
        )
    else:
        args: list[exp.Expr | None] = (
            [substr_expr, string_expr]
            if func_name in ("LOCATE", "CHARINDEX")
            else [string_expr, substr_expr]
        )
        if supports_position:
            args.append(pos_expr)
        if occurrence and supports_occurrence:
            args.append(occurrence.copy())
        func = exp.Anonymous(this=func_name, expressions=args)

    if transpile_position:
        assert pos_expr is not None
        func_with_offset = exp.Sub(this=func.copy() + pos_expr.copy(), expression=one.copy())
        func_wrapped = exp.If(this=func.eq(zero), true=zero.copy(), false=func_with_offset)
        return self.sql(func_wrapped)

    return self.sql(func)


def struct_extract_sql(self: Generator, expression: exp.StructExtract) -> str:
    return (
        f"{self.sql(expression, 'this')}.{self.sql(exp.to_identifier(expression.expression.name))}"
    )


def array_append_sql(
    name: str, swap_params: bool = False
) -> t.Callable[[Generator, exp.ArrayAppend | exp.ArrayPrepend], str]:
    """
    Transpile ARRAY_APPEND/ARRAY_PREPEND between dialects with different NULL propagation semantics.

    Some dialects (Databricks, Spark, Snowflake) return NULL when the input array is NULL.
    Others (DuckDB, Postgres) create a new single-element array instead.

    Args:
        name: Target dialect's function name (e.g., "ARRAY_APPEND", "ARRAY_PREPEND")
        swap_params: If True, generate (element, array) order instead of (array, element).
                     DuckDB LIST_PREPEND and Postgres ARRAY_PREPEND use (element, array).

    Returns:
        A callable that generates SQL with appropriate NULL handling for the target dialect.
        Dialects that propagate NULLs need to set `ARRAY_FUNCS_PROPAGATES_NULLS` to True.
    """

    def _array_append_sql(self: Generator, expression: exp.ArrayAppend | exp.ArrayPrepend) -> str:
        this = expression.this
        element = expression.expression
        args = [element, this] if swap_params else [this, element]
        func_sql = self.func(name, *args)

        source_null_propagation = bool(expression.args.get("null_propagation"))
        target_null_propagation = self.dialect.ARRAY_FUNCS_PROPAGATES_NULLS

        # No transpilation needed when source and target have matching NULL semantics
        if source_null_propagation == target_null_propagation:
            return func_sql

        # Source propagates NULLs, target doesn't: wrap in conditional to return NULL explicitly
        if source_null_propagation:
            return self.sql(
                exp.If(
                    this=exp.Is(this=this, expression=exp.Null()),
                    true=exp.Null(),
                    false=func_sql,
                )
            )

        # Source doesn't propagate NULLs, target does: use COALESCE to convert NULL to empty array
        this = exp.Coalesce(expressions=[this, exp.Array(expressions=[])])
        args = [element, this] if swap_params else [this, element]
        return self.func(name, *args)

    return _array_append_sql


def adjust_generate_series_end(
    end: exp.Expr, step: exp.Expr | None, to_exclusive: bool
) -> exp.Expr:
    """Shift an inclusive/exclusive GenerateSeries end bound by +/- 1 in the step direction."""
    pos_end = end.copy() + 1 if to_exclusive else end.copy() - 1
    neg_end = end.copy() - 1 if to_exclusive else end.copy() + 1

    if not step:
        return pos_end

    step_val = step.unnest()
    if step_val.is_number:
        val = step_val.to_py()
        return neg_end if isinstance(val, (int, float, Decimal)) and val < 0 else pos_end

    neg = False
    inner: exp.Expr | None = step_val
    while isinstance(inner, exp.Neg):
        neg = not neg
        inner = inner.this.unnest() if inner.this is not None else None
    if isinstance(inner, exp.Interval):
        arg = inner.this.unnest() if inner.this is not None else None
        if arg is not None:
            if arg.is_number:
                arg_val = arg.to_py()
                if isinstance(arg_val, (int, float, Decimal)) and arg_val < 0:
                    neg = not neg
            elif arg.is_string and arg.name.lstrip().startswith("-"):
                neg = not neg
        return neg_end if neg else pos_end

    return exp.case().when(step.copy() < 0, neg_end).else_(pos_end)


def generate_series_sql(
    func_name: str, exclusive_func_name: str | None = None
) -> t.Callable[[Generator, exp.GenerateSeries], str]:
    def _generate_series_sql(self: Generator, expression: exp.GenerateSeries) -> str:
        start = expression.args.get("start")
        end = expression.args.get("end")
        step = expression.args.get("step")

        if expression.args.get("is_end_exclusive") is True:
            if exclusive_func_name:
                return self.func(exclusive_func_name, start, end, step)
            if end is not None:
                end = adjust_generate_series_end(end, step, to_exclusive=False)
            return self.func(func_name, start, end, step)

        return self.func(func_name, start, end, step)

    return _generate_series_sql


def array_concat_sql(
    name: str,
) -> t.Callable[[Generator, exp.ArrayConcat], str]:
    """
    Transpile ARRAY_CONCAT/ARRAY_CAT between dialects with different NULL propagation semantics.

    Some dialects (Redshift, Snowflake, Spark) return NULL when ANY input array is NULL.
    Others (DuckDB, PostgreSQL) skip NULL arrays and continue concatenation.

    Args:
        name: Target dialect's function name (e.g., "ARRAY_CAT", "ARRAY_CONCAT", "LIST_CONCAT")

    Returns:
        A callable that generates SQL with appropriate NULL handling for the target dialect.
        Dialects that propagate NULLs need to set `ARRAY_FUNCS_PROPAGATES_NULLS` to True.
    """

    def _build_func_call(self: Generator, func_name: str, args: BuilderArgs) -> str:
        """Build ARRAY_CONCAT call from a list of arguments, handling variadic vs binary nesting."""
        if self.ARRAY_CONCAT_IS_VAR_LEN:
            return self.func(func_name, *args)
        elif len(args) == 1:
            # Single arg gets empty array to preserve semantics
            return self.func(func_name, args[0], exp.Array(expressions=[]))
        else:
            # Snowflake/PostgreSQL/Redshift require binary nesting: ARRAY_CAT(a, ARRAY_CAT(b, c))
            # Build right-deep tree recursively to avoid creating new ArrayConcat expressions
            result = self.func(func_name, args[-2], args[-1])
            for arg in reversed(args[:-2]):
                result = f"{func_name}({self.sql(arg)}, {result})"
            return result

    def _array_concat_sql(self: Generator, expression: exp.ArrayConcat) -> str:
        this = expression.this
        exprs = expression.expressions
        all_args = [this] + exprs

        source_null_propagation = bool(expression.args.get("null_propagation"))
        target_null_propagation = self.dialect.ARRAY_FUNCS_PROPAGATES_NULLS

        # Skip wrapper when source and target have matching NULL semantics,
        # or when the first argument is an array literal (which can never be NULL),
        # or when it's a single-argument call (empty array is added, preserving NULL semantics)
        if (
            source_null_propagation == target_null_propagation
            or isinstance(this, exp.Array)
            or len(exprs) == 0
        ):
            return _build_func_call(self, name, all_args)

        # Case 1: Source propagates NULLs, target doesn't (Snowflake → DuckDB)
        # Check if ANY argument is NULL and return NULL explicitly
        if source_null_propagation:
            # Build OR-chain: a IS NULL OR b IS NULL OR c IS NULL
            null_checks: list[exp.Expr] = [
                exp.Is(this=arg.copy(), expression=exp.Null()) for arg in all_args
            ]
            combined_check: exp.Expr = reduce(
                lambda a, b: exp.Or(this=a, expression=b), null_checks
            )

            func_sql = _build_func_call(self, name, all_args)

            return self.sql(
                exp.If(
                    this=combined_check,
                    true=exp.Null(),
                    false=func_sql,
                )
            )

        # Case 2: Source doesn't propagate NULLs, target does (DuckDB → Snowflake)
        # Wrap ALL arguments in COALESCE to convert NULL → empty array
        wrapped_args = [
            exp.Coalesce(expressions=[arg.copy(), exp.Array(expressions=[])]) for arg in all_args
        ]

        return _build_func_call(self, name, wrapped_args)

    return _array_concat_sql


def var_map_sql(
    self: Generator, expression: exp.Map | exp.VarMap, map_func_name: str = "MAP"
) -> str:
    keys = expression.args.get("keys")
    values = expression.args.get("values")

    if not isinstance(keys, exp.Array) or not isinstance(values, exp.Array):
        self.unsupported("Cannot convert array columns into map.")
        return self.func(map_func_name, keys, values)

    args = []
    for key, value in zip(keys.expressions, values.expressions):
        args.append(self.sql(key))
        args.append(self.sql(value))

    return self.func(map_func_name, *args)


def months_between_sql(self: Generator, expression: exp.MonthsBetween) -> str:
    """
    Transpile MONTHS_BETWEEN to dialects that don't have native support.

    Snowflake's MONTHS_BETWEEN returns whole months + fractional part where:
    - Fractional part = (DAY(date1) - DAY(date2)) / 31
    - Special case: If both dates are last day of month, fractional part = 0

    Formula: DATEDIFF('month', date2, date1) + (DAY(date1) - DAY(date2)) / 31.0
    """
    date1 = expression.this
    date2 = expression.expression

    # Cast to DATE to ensure consistent behavior
    date1_cast = exp.cast(date1, exp.DType.DATE, copy=False)
    date2_cast = exp.cast(date2, exp.DType.DATE, copy=False)

    # Whole months: DATEDIFF('month', date2, date1)
    whole_months = exp.DateDiff(this=date1_cast, expression=date2_cast, unit=exp.var("month"))

    # Day components
    day1 = exp.Day(this=date1_cast.copy())
    day2 = exp.Day(this=date2_cast.copy())

    # Last day of month components
    last_day_of_month1 = exp.LastDay(this=date1_cast.copy())
    last_day_of_month2 = exp.LastDay(this=date2_cast.copy())

    day_of_last_day1 = exp.Day(this=last_day_of_month1)
    day_of_last_day2 = exp.Day(this=last_day_of_month2)

    # Check if both are last day of month
    last_day1 = exp.EQ(this=day1.copy(), expression=day_of_last_day1)
    last_day2 = exp.EQ(this=day2.copy(), expression=day_of_last_day2)
    both_last_day = exp.And(this=last_day1, expression=last_day2)

    # Fractional part: (DAY(date1) - DAY(date2)) / 31.0
    fractional = exp.Div(
        this=exp.Paren(this=exp.Sub(this=day1.copy(), expression=day2.copy())),
        expression=exp.Literal.number("31.0"),
    )

    # If both are last day of month, fractional = 0, else calculate fractional
    fractional_with_check = exp.If(
        this=both_last_day, true=exp.Literal.number("0"), false=fractional
    )

    # Final result: whole_months + fractional
    result = exp.Add(this=whole_months, expression=fractional_with_check)

    return self.sql(result)


def build_array_lambda_func(
    exp_class: Type[E], name: str, *, supports_mask: bool = False
) -> t.Callable[[list[exp.Expr]], E | exp.Anonymous]:
    def _builder(args: list[exp.Expr]) -> E | exp.Anonymous:
        predicate = seq_get(args, 0)
        is_mask = supports_mask and not isinstance(predicate, exp.Lambda)
        if is_mask or len(args) > 2:
            # The shared expression represents a lambda over a single array.
            return exp.Anonymous(this=name, expressions=args)

        return exp_class(this=seq_get(args, 1), expression=predicate)

    return _builder


def build_formatted_time(
    exp_class: Type[E], dialect_override: str | None = None, default: bool | str | None = None
) -> t.Callable[[BuilderArgs, Dialect], E]:
    """Helper used for time expressions.

    Args:
        exp_class: the expression class to instantiate.
        dialect_override: optional sql dialect to override the parser's one.
        default: the default format, True being time.

    Returns:
        A callable that can be used to return the appropriately formatted time expression.
    """

    def _builder(args: BuilderArgs, dialect: Dialect) -> E:
        target_dialect = Dialect[dialect_override] if isinstance(dialect_override, str) else dialect

        fmt = seq_get(args, 1)
        if not fmt:
            fmt = target_dialect.TIME_FORMAT if default is True else default or None

        return exp_class(this=seq_get(args, 0), format=target_dialect.format_time(fmt))

    return _builder


def time_format(
    dialect: DialectType = None,
) -> t.Callable[[Generator, exp.UnixToStr | exp.StrToUnix], str | None]:
    def _time_format(self: Generator, expression: exp.UnixToStr | exp.StrToUnix) -> str | None:
        """
        Returns the time format for a given expression, unless it's equivalent
        to the default time format of the dialect of interest.
        """
        time_format = self.format_time(expression)
        return time_format if time_format != Dialect.get_or_raise(dialect).TIME_FORMAT else None

    return _time_format


def build_date_delta(
    exp_class: Type[E],
    unit_mapping: dict[str, str] | None = None,
    default_unit: str | None = "DAY",
    supports_timezone: bool = False,
) -> t.Callable[[BuilderArgs], E]:
    def _builder(args: BuilderArgs) -> E:
        unit_based = len(args) >= 3
        has_timezone = len(args) == 4
        this = args[2] if unit_based else seq_get(args, 0)
        unit = None
        if unit_based or default_unit:
            unit = args[0] if unit_based else exp.Literal.string(default_unit)
            if unit_mapping and (unit_name := unit_mapping.get(unit.name.lower(), unit.name)):
                unit = exp.var(unit_name)
        expression = exp_class(this=this, expression=seq_get(args, 1), unit=unit)
        if supports_timezone and has_timezone:
            expression.set("zone", args[-1])
        return expression

    return _builder


def build_date_delta_with_interval(
    expression_class: Type[E],
    default_unit: str | None = None,
) -> t.Callable[[BuilderArgs], E]:
    def _builder(args: BuilderArgs) -> E:
        if len(args) < 2:
            return expression_class(this=seq_get(args, 0))

        interval = args[1]

        if not isinstance(interval, exp.Interval):
            if default_unit is None:
                raise ParseError(f"INTERVAL expression expected but got '{interval}'")
            return expression_class(
                this=args[0],
                expression=interval,
                unit=exp.Literal.string(default_unit),
            )

        return expression_class(this=args[0], expression=interval.this, unit=unit_to_str(interval))

    return _builder


def date_trunc_to_time(args: BuilderArgs) -> exp.DateTrunc | exp.TimestampTrunc:
    unit = seq_get(args, 0)
    this = seq_get(args, 1)

    if isinstance(this, exp.Cast) and this.is_type("date"):
        return exp.DateTrunc(unit=unit, this=this)
    return exp.TimestampTrunc(this=this, unit=unit)


def date_add_interval_sql(data_type: str, kind: str) -> t.Callable[[Generator, exp.Func], str]:
    def func(self: Generator, expression: exp.Func) -> str:
        amount = expression.expression
        if amount is None:
            return self.function_fallback_sql(expression)
        this = self.sql(expression, "this")
        if isinstance(amount, exp.Interval) and amount.unit:
            interval: exp.Expr = amount
        else:
            amount_this = (
                amount.this
                if isinstance(amount, exp.Interval) and amount.this is not None
                else amount
            )
            unit = unit_to_var(expression)
            interval = exp.Interval(this=amount_this.copy(), unit=unit.copy() if unit else None)
        return f"{data_type}_{kind}({this}, {self.sql(interval)})"

    return func


def timestamptrunc_sql(
    func: str = "DATE_TRUNC", zone: bool = False
) -> t.Callable[[Generator, exp.TimestampTrunc], str]:
    def _timestamptrunc_sql(self: Generator, expression: exp.TimestampTrunc) -> str:
        args = [weekstart_unit_to_str(self, expression), expression.this]
        if zone:
            args.append(expression.args.get("zone"))
        else:
            self._warn_unsupported_arg(expression, "zone")
        return self.func(func, *args)

    return _timestamptrunc_sql


def is_timestamp_timezone_expr(expression: exp.Timestamp) -> bool:
    zone = expression.args.get("zone")
    if zone is None:
        return False
    return (zone.is_string and zone.name.lower() in TIMEZONES) or bool(
        expression.args.get("with_tz")
    )


def is_datetime_timezone_expr(expression: exp.Datetime) -> bool:
    expr = expression.expression
    if expr is None or expr.is_type(exp.DType.TIME, exp.DType.TIMETZ):
        return False
    if expr.is_string and expr.name.lower() in TIMEZONES:
        return True
    this: exp.Expr | None = expression.this
    while isinstance(this, exp.Paren):
        this = this.this
    return this is not None and (
        this.is_type(exp.DType.TIMESTAMPTZ, exp.DType.TIMESTAMPLTZ)
        or isinstance(this, (exp.CurrentTimestamp, exp.CurrentTimestampLTZ))
    )


def no_timestamp_sql(self: Generator, expression: exp.Timestamp) -> str:
    if expression.this is None:
        return self.function_fallback_sql(expression)
    zone = expression.args.get("zone")
    if not zone:
        from sqlglot.optimizer.annotate_types import annotate_types

        target_type = (
            annotate_types(expression.copy(), dialect=self.dialect).type or exp.DType.TIMESTAMP
        )
        return self.sql(exp.cast(expression.this.copy(), target_type))
    if is_timestamp_timezone_expr(expression):
        return self.sql(
            exp.AtTimeZone(
                this=exp.cast(expression.this.copy(), exp.DType.TIMESTAMP),
                zone=zone.copy(),
            )
        )
    return self.func("TIMESTAMP", expression.this, zone)


def no_time_sql(self: Generator, expression: exp.Time) -> str:
    # Transpile BQ's TIME(timestamp, zone) to CAST(TIMESTAMPTZ <timestamp> AT TIME ZONE <zone> AS TIME)
    this = exp.cast(expression.this, exp.DType.TIMESTAMPTZ)
    expr = exp.cast(exp.AtTimeZone(this=this, zone=expression.args.get("zone")), exp.DType.TIME)
    return self.sql(expr)


def no_datetime_sql(self: Generator, expression: exp.Datetime) -> str:
    this = expression.this
    expr = expression.expression
    if this is None:
        return self.function_fallback_sql(expression)
    if expr is None:
        return self.sql(exp.cast(this.copy(), exp.DType.TIMESTAMP))

    if is_datetime_timezone_expr(expression):
        # Transpile BQ's DATETIME(timestamp, zone) to CAST(TIMESTAMPTZ <timestamp> AT TIME ZONE <zone> AS TIMESTAMP)
        ts_expr = exp.cast(this.copy(), exp.DType.TIMESTAMPTZ)
        return self.sql(
            exp.cast(exp.AtTimeZone(this=ts_expr, zone=expr.copy()), exp.DType.TIMESTAMP)
        )

    date_expr = exp.cast(this.copy(), exp.DType.DATE)
    time_expr = exp.cast(expr.copy(), exp.DType.TIME)
    return self.sql(exp.cast(exp.Add(this=date_expr, expression=time_expr), exp.DType.TIMESTAMP))


def left_to_substring_sql(self: Generator, expression: exp.Left) -> str:
    return self.sql(
        exp.Substring(
            this=expression.this, start=exp.Literal.number(1), length=expression.expression
        )
    )


def right_to_substring_sql(self: Generator, expression: exp.Left) -> str:
    return self.sql(
        exp.Substring(
            this=expression.this,
            start=exp.Length(this=expression.this) - exp.paren(expression.expression - 1),
        )
    )


def timestrtotime_sql(
    self: Generator,
    expression: exp.TimeStrToTime,
    include_precision: bool = False,
) -> str:
    builder = exp.DType.TIMESTAMPTZ if expression.args.get("zone") else exp.DType.TIMESTAMP
    datatype = builder.into_expr()

    if isinstance(expression.this, exp.Literal) and include_precision:
        precision = subsecond_precision(expression.this.name)
        if precision > 0:
            datatype = exp.DataType.build(
                datatype.this, expressions=[exp.DataTypeParam(this=exp.Literal.number(precision))]
            )

    return self.sql(exp.cast(expression.this, datatype, dialect=self.dialect))


def build_dayofweek_zero_based(args: BuilderArgs) -> exp.DayOfWeek:
    return exp.DayOfWeek(this=seq_get(args, 0), zero_based=True)


def build_dayofweek_iso_zero_based(args: BuilderArgs) -> exp.DayOfWeekIso:
    return exp.DayOfWeekIso(this=seq_get(args, 0), zero_based=True)


def datestrtodate_sql(self: Generator, expression: exp.DateStrToDate) -> str:
    return self.sql(exp.cast(expression.this, exp.DType.DATE))


# Used for Presto and Duckdb which use functions that don't support charset, and assume utf-8
def encode_decode_sql(
    self: Generator, expression: exp.Expr, name: str, replace: bool = True
) -> str:
    charset = expression.args.get("charset")
    if charset and charset.name.lower() not in ("utf-8", "utf8"):
        self.unsupported(f"Expected utf-8 character set, got {charset}.")

    return self.func(name, expression.this, expression.args.get("replace") if replace else None)


@unsupported_args("count")
def min_or_least(self: Generator, expression: exp.Min) -> str:
    name = "LEAST" if expression.expressions else "MIN"
    return rename_func(name)(self, expression)


@unsupported_args("count")
def max_or_greatest(self: Generator, expression: exp.Max) -> str:
    name = "GREATEST" if expression.expressions else "MAX"
    return rename_func(name)(self, expression)


def count_if_to_count(self: Generator, expression: exp.CountIf) -> str:
    cond = expression.this
    is_distinct = isinstance(cond, exp.Distinct)
    if is_distinct:
        cond = seq_get(cond.expressions, 0)

    if cond is None:
        return self.func("COUNT")

    if_expr: exp.Expr = exp.If(this=cond.copy(), true=exp.Literal.number(1), false=exp.null())
    if is_distinct:
        if_expr = exp.Distinct(expressions=[if_expr])

    return self.func("COUNT", if_expr)


_LOGICAL_AGG_PREDICATE_TYPES = (
    exp.Predicate,
    exp.Connector,
    exp.Not,
    exp.IsNan,
    exp.IsInf,
    exp.JSONExists,
    exp.JSONBExists,
    exp.StartsWith,
    exp.EndsWith,
    exp.Contains,
    exp.Booland,
    exp.Boolor,
    exp.Boolnot,
)


def _logical_agg_case_expr(
    arg: exp.Expr,
    *,
    filter_cond: exp.Expr | None = None,
    bool_col_is_predicate: bool = True,
) -> exp.Expr:
    inner = arg.unnest()
    while True:
        if isinstance(inner, (exp.IgnoreNulls, exp.Order)) and isinstance(inner.this, exp.Expr):
            arg = inner.this
            inner = arg.unnest()
            continue
        if (
            isinstance(inner, exp.If)
            and isinstance(inner.this, exp.Expr)
            and isinstance(true_expr := inner.args.get("true"), exp.Expr)
            and (
                (false_expr := inner.args.get("false")) is None
                or isinstance(false_expr.unnest(), exp.Null)
            )
        ):
            filter_cond = inner.this if filter_cond is None else exp.and_(filter_cond, inner.this)
            arg = true_expr
            inner = arg.unnest()
            continue
        break

    one = exp.Literal.number(1)
    zero = exp.Literal.number(0)

    if isinstance(inner, exp.Boolean):
        lit = one if inner.this else zero
        if filter_cond is None:
            return lit
        return exp.case().when(filter_cond.copy(), lit)

    if isinstance(inner, _LOGICAL_AGG_PREDICATE_TYPES) or (
        bool_col_is_predicate and inner.is_type(exp.DType.BOOLEAN)
    ):
        true_cond: exp.Expr = arg.copy()
        not_arg = arg.copy() if isinstance(arg, exp.Paren) else exp.paren(arg.copy(), copy=False)
        false_cond: exp.Expr = exp.not_(not_arg, copy=False)
    else:
        true_cond = exp.NEQ(this=arg.copy(), expression=zero.copy())
        false_cond = exp.EQ(this=arg.copy(), expression=zero.copy())

    if filter_cond is not None:
        true_cond = exp.and_(filter_cond, true_cond)
        false_cond = exp.and_(filter_cond, false_cond)

    return exp.case().when(true_cond, one).when(false_cond, zero)


def build_logical_agg_max_min(
    expression: exp.LogicalOr | exp.LogicalAnd,
    *,
    case_when: bool = False,
    cast_bool: bool = False,
    filter_cond: exp.Expr | None = None,
    bool_col_is_predicate: bool = True,
) -> exp.Expr:
    agg_cls: type[exp.Max] | type[exp.Min] = (
        exp.Max if isinstance(expression, exp.LogicalOr) else exp.Min
    )
    arg = expression.this
    while isinstance(arg, (exp.IgnoreNulls, exp.Order)):
        arg = arg.this

    is_distinct = isinstance(arg, exp.Distinct)
    if is_distinct:
        arg = seq_get(arg.expressions, 0)

    while isinstance(arg, (exp.IgnoreNulls, exp.Order)):
        arg = arg.this

    if arg is None:
        return agg_cls()

    if case_when:
        val: exp.Expr = _logical_agg_case_expr(
            arg, filter_cond=filter_cond, bool_col_is_predicate=bool_col_is_predicate
        )
    else:
        inner = arg.unnest()
        while isinstance(inner, (exp.IgnoreNulls, exp.Order)) and isinstance(inner.this, exp.Expr):
            arg = inner.this
            inner = arg.unnest()
        if isinstance(inner, (exp.Boolean, *_LOGICAL_AGG_PREDICATE_TYPES)) or (
            cast_bool and inner.is_type(exp.DType.BOOLEAN)
        ):
            val = arg.copy()
        elif cast_bool:
            val = exp.cast(arg.copy(), exp.DType.BOOLEAN)
        else:
            val = exp.NEQ(this=arg.copy(), expression=exp.Literal.number(0))
        if filter_cond is not None:
            val = exp.If(this=filter_cond.copy(), true=val, false=exp.null())

    if is_distinct:
        val = exp.Distinct(expressions=[val])

    return agg_cls(this=val)


def logical_agg_to_max_min(
    self: Generator,
    expression: exp.LogicalOr | exp.LogicalAnd,
    *,
    case_when: bool = False,
    cast_bool: bool = False,
    bool_col_is_predicate: bool = True,
    predicate_eq_one: bool = False,
) -> str:
    built = build_logical_agg_max_min(
        expression,
        case_when=case_when,
        cast_bool=cast_bool,
        bool_col_is_predicate=bool_col_is_predicate,
    )
    if predicate_eq_one:
        context_node: exp.Expr = expression
        while isinstance(context_node.parent, exp.IgnoreNulls) and context_node.arg_key == "this":
            context_node = context_node.parent
        if self._is_boolean_predicate_context(context_node):
            built = self._wrap_predicate(
                context_node, exp.EQ(this=built, expression=exp.Literal.number(1))
            )
    return self.sql(built)


def trim_sql(self: Generator, expression: exp.Trim, default_trim_type: str = "") -> str:
    remove_chars = self.sql(expression, "expression")

    # Use TRIM/LTRIM/RTRIM syntax if the expression isn't database-specific
    if not remove_chars:
        return self.trim_sql(expression)

    target = self.sql(expression, "this")
    trim_type = self.sql(expression, "position") or default_trim_type
    collation = self.sql(expression, "collation")

    trim_type = f"{trim_type} " if trim_type else ""
    remove_chars = f"{remove_chars} " if remove_chars else ""
    from_part = "FROM " if trim_type or remove_chars else ""
    collation = f" COLLATE {collation}" if collation else ""
    return f"TRIM({trim_type}{remove_chars}{from_part}{target}{collation})"


def concat_to_dpipe_sql(self: Generator, expression: exp.Concat) -> str:
    return self.sql(
        reduce(lambda x, y: exp.DPipe(this=x, expression=y), self.convert_concat_args(expression))
    )


def concat_ws_to_dpipe_sql(self: Generator, expression: exp.ConcatWs) -> str:
    delim, *rest_args = expression.expressions
    return self.sql(
        reduce(
            lambda x, y: exp.DPipe(this=x, expression=exp.DPipe(this=delim, expression=y)),
            rest_args,
        )
    )


@unsupported_args("position", "occurrence", "parameters")
def regexp_extract_sql(
    self: Generator, expression: exp.RegexpExtract | exp.RegexpExtractAll
) -> str:
    group = expression.args.get("group")

    # Do not render group if it's the default value for this dialect
    if group and group.name == str(self.dialect.REGEXP_EXTRACT_DEFAULT_GROUP):
        group = None

    return self.func(expression.sql_name(), expression.this, expression.expression, group)


def regexp_replace_sql(self: Generator, expression: exp.RegexpReplace) -> str:
    if expression.this is None or expression.expression is None:
        return self.function_fallback_sql(expression)

    position = expression.args.get("position")
    occurrence = expression.args.get("occurrence")
    modifiers = expression.args.get("modifiers")

    unwrapped_mod: exp.Expr | None = modifiers
    while isinstance(unwrapped_mod, exp.Paren):
        unwrapped_mod = unwrapped_mod.this

    has_g = False
    if unwrapped_mod is not None and unwrapped_mod.is_string:
        has_g = "g" in unwrapped_mod.name
        extra_flags = sorted({ch for ch in unwrapped_mod.name if ch != "g"})
        if extra_flags:
            self.unsupported(
                f"Argument 'modifiers' with flags {extra_flags} is not supported for expression 'RegexpReplace'."
            )
    elif modifiers is not None:
        self.unsupported("Argument 'modifiers' is not supported for expression 'RegexpReplace'.")

    if position is not None:
        sign = 1
        cur: exp.Expr | None = position
        while True:
            if isinstance(cur, exp.Paren):
                cur = cur.this
            elif isinstance(cur, exp.Neg):
                sign = -sign
                cur = cur.this
            else:
                break
        pos_val = sign * int(cur.to_py()) if cur is not None and cur.is_int else None
        if pos_val != 1:
            self.unsupported("Argument 'position' is not supported for expression 'RegexpReplace'.")

    if occurrence is not None:
        sign = 1
        cur = occurrence
        while True:
            if isinstance(cur, exp.Paren):
                cur = cur.this
            elif isinstance(cur, exp.Neg):
                sign = -sign
                cur = cur.this
            else:
                break
        occ_val = sign * int(cur.to_py()) if cur is not None and cur.is_int else None
        if occ_val != 0:
            self.unsupported(
                "Argument 'occurrence' is not supported for expression 'RegexpReplace'."
            )
    elif expression.args.get("single_replace") and not has_g:
        self.unsupported("REGEXP_REPLACE always replaces all occurrences in this dialect.")

    replacement = expression.args.get("replacement")
    return self.func(
        "REGEXP_REPLACE",
        expression.this,
        expression.expression,
        replacement if replacement is not None else exp.Literal.string(""),
    )


def pivot_column_names(aggregations: Iterable[exp.Expr], dialect: DialectType) -> list[str]:
    names: list[str] = []
    for agg in aggregations:
        if isinstance(agg, exp.Alias):
            names.append(agg.alias)
        else:
            """
            This case corresponds to aggregations without aliases being used as suffixes
            (e.g. col_avg(foo)). We need to unquote identifiers because they're going to
            be quoted in the base parser's `_parse_pivot` method, due to `to_identifier`.
            Otherwise, we'd end up with `col_avg(`foo`)` (notice the double quotes).
            """
            agg_all_unquoted: exp.Expr = agg.transform(
                lambda node: (
                    exp.Identifier(this=node.name, quoted=False)
                    if isinstance(node, exp.Identifier)
                    else node
                )
            )
            names.append(agg_all_unquoted.sql(dialect=dialect, normalize_functions="lower"))

    return names


def binary_from_function(expr_type: Type[B]) -> t.Callable[[BuilderArgs], B]:
    return lambda args: expr_type(this=seq_get(args, 0), expression=seq_get(args, 1))


# Used to represent DATE_TRUNC in Doris, Postgres and Starrocks dialects
def build_timestamp_trunc(args: BuilderArgs) -> exp.TimestampTrunc:
    return exp.TimestampTrunc(this=seq_get(args, 1), unit=seq_get(args, 0), zone=seq_get(args, 2))


def build_trunc(
    args: BuilderArgs,
    dialect: DialectType,
    date_trunc_unabbreviate: bool = True,
    default_date_trunc_unit: str | None = None,
    date_trunc_requires_part: bool = True,
    fractions_supported: bool = False,
) -> exp.DateTrunc | exp.Trunc | exp.Anonymous:
    """
    Builder for dialects with overloaded TRUNC (Oracle, Snowflake, etc).
    Uses type annotation to distinguish date vs numeric truncation.
    Returns Anonymous if type cannot be determined.
    """
    from sqlglot.optimizer.annotate_types import annotate_types

    this = seq_get(args, 0)
    second = seq_get(args, 1)

    if this and not this.type:
        this = annotate_types(this, dialect=dialect)
    if second and not second.type:
        second = annotate_types(second, dialect=dialect)

    # Date truncation
    if (
        this and this.is_type(*exp.DataType.TEMPORAL_TYPES) and (second or default_date_trunc_unit)
    ) or (second and second.is_type(*exp.DataType.TEXT_TYPES)):
        unit = second or exp.Literal.string(default_date_trunc_unit)
        return exp.DateTrunc(this=this, unit=unit, unabbreviate=date_trunc_unabbreviate)

    # Numeric truncation
    if (
        (this and this.is_type(*exp.DataType.NUMERIC_TYPES))
        or (second and second.is_type(*exp.DataType.NUMERIC_TYPES))
        or (not date_trunc_requires_part and not second)
    ):
        return exp.Trunc(this=this, decimals=second, fractions_supported=fractions_supported)

    return exp.Anonymous(this="TRUNC", expressions=args)


# https://docs.teradata.com/r/Lake-Working-with-SQL/SQL-Functions/SQL-Date-and-Time-Functions-and-Expressions/DateTime-and-Interval-Functions-and-Expressions/TRUNC-Date/TRUNC-Date-Syntax/ROUND-Date-and-TRUNC-Date-Argument-Types-and-Rules/TRUNC-and-ROUND-Date-Formats
TRUNC_FORMAT_TO_UNIT = {
    "CC": "CENTURY",
    "SCC": "CENTURY",
    "SYYYY": "YEAR",
    "SYYY": "YEAR",
    "YYYY": "YEAR",
    "YEAR": "YEAR",
    "SYEAR": "YEAR",
    "YYY": "YEAR",
    "YY": "YEAR",
    "Y": "YEAR",
    "IYYY": "ISOYEAR",
    "IYY": "ISOYEAR",
    "IY": "ISOYEAR",
    "I": "ISOYEAR",
    "Q": "QUARTER",
    "MONTH": "MONTH",
    "MON": "MONTH",
    "MM": "MONTH",
    "RM": "MONTH",
    "DAY": "WEEK",
    "DY": "WEEK",
    "D": "WEEK",
    "IW": "ISOWEEK",
    # These weeks are anchored to the first day of the month/year, not a fixed weekday.
    "W": "WEEK_OF_MONTH",
    "WW": "WEEK_OF_YEAR",
    "DDD": "DAY",
    "DD": "DAY",
    "J": "DAY",
    "HH": "HOUR",
    "HH12": "HOUR",
    "HH24": "HOUR",
    "MI": "MINUTE",
    "SS": "SECOND",
}


def build_formatted_trunc(
    args: BuilderArgs, dialect: Dialect
) -> exp.DateTrunc | exp.Trunc | exp.Anonymous:
    trunc = build_trunc(args, dialect, date_trunc_unabbreviate=False, default_date_trunc_unit="DD")
    if isinstance(trunc, exp.DateTrunc) and trunc.unit.is_string:
        unit = TRUNC_FORMAT_TO_UNIT.get(trunc.unit.name.upper())
        if unit == "ISOWEEK" or (unit == "WEEK" and dialect.WEEK_OFFSET):
            start = 1 if unit == "ISOWEEK" else week_offset_to_dow(dialect.WEEK_OFFSET)
            day = next(day for day, dow in WEEK_START_DAY_TO_DOW.items() if dow == start)
            trunc.set("unit", exp.WeekStart(this=exp.var(day)))
        elif unit:
            trunc.set("unit", exp.Literal.string(unit))
    return trunc


UNIT_TO_TRUNC_FORMAT = {
    "CENTURY": "CC",
    "YEAR": "YEAR",
    "YY": "YEAR",
    "YYYY": "YEAR",
    "ISOYEAR": "IYYY",
    "QUARTER": "Q",
    "MONTH": "MONTH",
    "MM": "MONTH",
    "MON": "MONTH",
    "WEEK": "IW",
    "WEEK_OF_MONTH": "W",
    "WEEK_OF_YEAR": "WW",
    "ISOWEEK": "IW",
    "DAY": "DD",
    "HOUR": "HH",
    "MINUTE": "MI",
}


@unsupported_args("zone", "century_from_zero")
def date_trunc_to_trunc_sql(self: Generator, expression: exp.DateTrunc) -> str:
    unit = expression.unit
    if isinstance(unit, exp.WeekStart):
        if unit.name.upper() == "MONDAY":
            unit = exp.Literal.string("IW")
        else:
            self.weekstart_name(unit)
            unit = exp.Literal.string("DAY")
    elif isinstance(unit, (exp.Literal, exp.Var)):
        unit_name = unit.name.upper()
        mapped = UNIT_TO_TRUNC_FORMAT.get(unit_name)
        if mapped:
            unit = exp.Literal.string(mapped)
        else:
            self.unsupported(f"Unexpected interval unit: {unit_name}")

    return self.func("TRUNC", expression.this, unit)


def any_value_to_max_sql(self: Generator, expression: exp.AnyValue) -> str:
    return self.func("MAX", expression.this)


def _xor_operand(expr: exp.Expr) -> exp.Expr:
    copied = expr.copy()
    if isinstance(copied, (exp.Connector, exp.Not)):
        return exp.paren(copied, copy=False)
    return copied


def bool_xor_sql(self: Generator, expression: exp.Xor) -> str:
    left = expression.left
    right = expression.right
    if left is None or right is None:
        return self.function_fallback_sql(expression)
    a = _xor_operand(left)
    b = _xor_operand(right)
    result: exp.Expr = exp.or_(
        exp.paren(
            exp.and_(
                a,
                exp.paren(exp.not_(b.copy(), copy=False), copy=False),
                wrap=False,
                copy=False,
            ),
            copy=False,
        ),
        exp.paren(
            exp.and_(
                exp.paren(exp.not_(a.copy(), copy=False), copy=False),
                b,
                wrap=False,
                copy=False,
            ),
            copy=False,
        ),
        wrap=False,
        copy=False,
    )
    parent = expression.parent
    if isinstance(parent, (exp.And, exp.Xor, exp.Unary, exp.Binary, exp.Predicate)) and not (
        isinstance(parent, (exp.Paren, exp.Or))
        or (isinstance(parent, exp.In) and expression.arg_key == "expressions")
    ):
        result = exp.paren(result, copy=False)
    return self.sql(result)


def is_parse_json(expression: exp.Expr) -> bool:
    return isinstance(expression, exp.ParseJSON) or (
        isinstance(expression, exp.Cast) and expression.is_type("json")
    )


def is_json_expr(expression: exp.Expr | None, include_variant: bool = False) -> bool:
    if not expression:
        return False
    expr = expression.unnest()
    types = (
        (exp.DType.JSON, exp.DType.JSONB, exp.DType.VARIANT)
        if include_variant
        else (exp.DType.JSON, exp.DType.JSONB)
    )
    while (
        isinstance(expr, (exp.Bracket, exp.Filter))
        or (isinstance(expr, exp.Dot) and not isinstance(expr.expression, exp.Func))
    ) and expr.this is not None:
        if expr.is_type(*types):
            return True
        expr = expr.this.unnest()
    return (
        isinstance(expr, (exp.ParseJSON, exp.JSONExtract, exp.JSONBExtract, exp.ObjectAgg))
        or (isinstance(expr, exp.JSONFormat) and expr.args.get("to_json") is True)
        or expr.is_type(*types)
    )


_DATE_ARITH_OTHER = 0
_DATE_ARITH_DATE = 1
_DATE_ARITH_INT = 2

_DATE_ONLY_EXPRS: tuple[type[exp.Expr], ...] = (
    exp.CurrentDate,
    exp.Date,
    exp.DateFromParts,
    exp.DateStrToDate,
    exp.LastDay,
    exp.TsOrDsToDate,
)


def _classify_date_arith(
    expression: exp.Expr | None,
    *,
    allow_date_diff: bool = True,
    cache: dict[int, int] | None = None,
) -> int:
    if expression is None:
        return _DATE_ARITH_OTHER
    if cache is None:
        cache = {}

    root_id = id(expression)
    if root_id in cache:
        return cache[root_id]

    stack: list[tuple[exp.Expr, bool]] = [(expression, False)]
    while stack:
        node, expanded = stack.pop()
        node_id = id(node)
        if node_id in cache:
            continue

        expr: exp.Expr | None = node
        while isinstance(expr, exp.Paren):
            expr = expr.this
        if expr is None:
            cache[node_id] = _DATE_ARITH_OTHER
            continue

        expr_id = id(expr)
        if expr_id in cache:
            cache[node_id] = cache[expr_id]
            continue

        if isinstance(expr, (exp.Add, exp.Sub)):
            lhs = expr.this
            rhs = expr.expression
            if lhs is None or rhs is None or expr.args.get("operator") is not None:
                result = _DATE_ARITH_OTHER
            elif not expanded:
                stack.append((node, True))
                if id(rhs) not in cache:
                    stack.append((rhs, False))
                if id(lhs) not in cache:
                    stack.append((lhs, False))
                continue
            else:
                left = cache.get(id(lhs), _DATE_ARITH_OTHER)
                right = cache.get(id(rhs), _DATE_ARITH_OTHER)
                if isinstance(expr, exp.Add):
                    if (left == _DATE_ARITH_DATE and right == _DATE_ARITH_INT) or (
                        left == _DATE_ARITH_INT and right == _DATE_ARITH_DATE
                    ):
                        result = _DATE_ARITH_DATE
                    elif left == _DATE_ARITH_INT and right == _DATE_ARITH_INT:
                        result = _DATE_ARITH_INT
                    else:
                        result = _DATE_ARITH_OTHER
                else:
                    if left == _DATE_ARITH_DATE and right == _DATE_ARITH_INT:
                        result = _DATE_ARITH_DATE
                    elif (
                        allow_date_diff and left == _DATE_ARITH_DATE and right == _DATE_ARITH_DATE
                    ) or (left == _DATE_ARITH_INT and right == _DATE_ARITH_INT):
                        result = _DATE_ARITH_INT
                    else:
                        result = _DATE_ARITH_OTHER
            cache[expr_id] = result
            cache[node_id] = result
            continue

        if expr.type and not expr.is_type(exp.DType.UNKNOWN):
            if expr.is_type(exp.DType.DATE, exp.DType.DATE32):
                result = _DATE_ARITH_DATE
            elif expr.is_type(*exp.DataType.INTEGER_TYPES):
                result = _DATE_ARITH_INT
            else:
                result = _DATE_ARITH_OTHER
        elif isinstance(expr, _DATE_ONLY_EXPRS):
            result = _DATE_ARITH_DATE
        elif isinstance(expr, exp.Literal):
            result = _DATE_ARITH_INT if expr.is_int else _DATE_ARITH_OTHER
        elif isinstance(expr, exp.DateDiff):
            result = _DATE_ARITH_INT
        elif isinstance(expr, exp.Neg):
            inner = expr.this
            if inner is None:
                result = _DATE_ARITH_OTHER
            elif not expanded:
                stack.append((node, True))
                if id(inner) not in cache:
                    stack.append((inner, False))
                continue
            else:
                result = (
                    _DATE_ARITH_INT
                    if cache.get(id(inner), _DATE_ARITH_OTHER) == _DATE_ARITH_INT
                    else _DATE_ARITH_OTHER
                )
        elif isinstance(expr, (exp.Mul, exp.IntDiv, exp.Mod)):
            lhs = expr.this
            rhs = expr.expression
            if lhs is None or rhs is None:
                result = _DATE_ARITH_OTHER
            elif not expanded:
                stack.append((node, True))
                if id(rhs) not in cache:
                    stack.append((rhs, False))
                if id(lhs) not in cache:
                    stack.append((lhs, False))
                continue
            else:
                result = (
                    _DATE_ARITH_INT
                    if cache.get(id(lhs), _DATE_ARITH_OTHER) == _DATE_ARITH_INT
                    and cache.get(id(rhs), _DATE_ARITH_OTHER) == _DATE_ARITH_INT
                    else _DATE_ARITH_OTHER
                )
        else:
            result = _DATE_ARITH_OTHER

        cache[expr_id] = result
        cache[node_id] = result

    return cache.get(root_id, _DATE_ARITH_OTHER)


def is_date_only_expr(expression: exp.Expr | None) -> bool:
    return _classify_date_arith(expression) == _DATE_ARITH_DATE


def date_add_sub_to_delta(
    expression: exp.Add | exp.Sub,
    *,
    allow_date_diff: bool = True,
    include_date_diff_unit: bool = True,
    cache: dict[int, int] | None = None,
) -> exp.DateAdd | exp.DateSub | exp.DateDiff | None:
    this, other = expression.this, expression.expression
    if this is None or other is None or expression.args.get("operator") is not None:
        return None

    left = _classify_date_arith(this, allow_date_diff=allow_date_diff, cache=cache)
    if left == _DATE_ARITH_OTHER:
        return None
    right = _classify_date_arith(other, allow_date_diff=allow_date_diff, cache=cache)

    if isinstance(expression, exp.Add):
        if left == _DATE_ARITH_DATE and right == _DATE_ARITH_INT:
            return exp.DateAdd(this=this.copy(), expression=other.copy(), unit=exp.var("DAY"))
        if left == _DATE_ARITH_INT and right == _DATE_ARITH_DATE:
            return exp.DateAdd(this=other.copy(), expression=this.copy(), unit=exp.var("DAY"))
        return None

    if left != _DATE_ARITH_DATE:
        return None
    if right == _DATE_ARITH_INT:
        return exp.DateSub(this=this.copy(), expression=other.copy(), unit=exp.var("DAY"))
    if allow_date_diff and right == _DATE_ARITH_DATE:
        return exp.DateDiff(
            this=this.copy(),
            expression=other.copy(),
            unit=exp.var("DAY") if include_date_diff_unit else None,
        )
    return None


def date_arith_binary_sql(
    self: Generator,
    expression: exp.Add | exp.Sub,
    op: str,
    *,
    allow_date_diff: bool = True,
    include_date_diff_unit: bool = True,
    interval_handler: t.Callable[[exp.Add | exp.Sub], str | None] | None = None,
) -> str:
    binary_type = type(expression)
    lhs = expression.this
    rhs = expression.expression

    if type(lhs) is not binary_type and type(rhs) is not binary_type:
        if interval_handler is not None:
            handled = interval_handler(expression)
            if handled is not None:
                return handled
        delta = date_add_sub_to_delta(
            expression,
            allow_date_diff=allow_date_diff,
            include_date_diff_unit=include_date_diff_unit,
        )
        if delta is not None:
            return self.sql(delta)
        return self.binary(expression, op)

    cache: dict[int, int] = {}
    _classify_date_arith(expression, allow_date_diff=allow_date_diff, cache=cache)

    sqls: list[str] = []
    stack: list[None | str | exp.Expr] = [expression]

    while stack:
        node = stack.pop()
        if isinstance(node, str):
            sqls.append(node)
        elif isinstance(node, (exp.Add, exp.Sub)) and type(node) is binary_type:
            if interval_handler is not None:
                handled = interval_handler(node)
                if handled is not None:
                    sqls.append(handled)
                    continue
            delta = date_add_sub_to_delta(
                node,
                allow_date_diff=allow_date_diff,
                include_date_diff_unit=include_date_diff_unit,
                cache=cache,
            )
            if delta is not None:
                sqls.append(self.sql(delta))
                continue
            op_func = node.args.get("operator")
            node_op = f"OPERATOR({self.sql(op_func)})" if op_func else op
            stack.append(node.args.get("expression"))
            stack.append(f" {self.maybe_comment(node_op, comments=node.comments)} ")
            stack.append(node.args.get("this"))
        else:
            sqls.append(self.sql(node))

    return "".join(sqls)


def object_agg_not_null_filter(
    key: exp.Expr, value: exp.Expr, extra: exp.Expr | None = None
) -> exp.Expr:
    def _not_null(arg: exp.Expr) -> exp.Expr:
        expr = (arg.this if isinstance(arg, exp.Order) and arg.this is not None else arg).copy()
        if isinstance(expr, (exp.Connector, exp.Predicate, exp.Not)):
            expr = exp.paren(expr, copy=False)
        return expr.is_(exp.null()).not_()

    conditions: list[exp.Expr] = [_not_null(key), _not_null(value)]
    if extra is not None:
        conditions.insert(0, extra.copy())
    return exp.and_(*conditions)


def isnull_to_is_null(args: BuilderArgs) -> exp.Expr:
    this = seq_get(args, 0)
    if isinstance(this, (exp.Predicate, exp.Connector, exp.Not)):
        this = exp.Paren(this=this)
    return exp.Paren(this=exp.Is(this=this, expression=exp.null()))


def generatedasidentitycolumnconstraint_sql(
    self: Generator, expression: exp.GeneratedAsIdentityColumnConstraint
) -> str:
    start = self.sql(expression, "start") or "1"
    increment = self.sql(expression, "increment") or "1"
    return f"IDENTITY({start}, {increment})"


def arg_max_or_min_no_count(name: str) -> t.Callable[[Generator, exp.ArgMax | exp.ArgMin], str]:
    @unsupported_args("count")
    def _arg_max_or_min_sql(self: Generator, expression: exp.ArgMax | exp.ArgMin) -> str:
        return self.func(name, expression.this, expression.expression)

    return _arg_max_or_min_sql


def ts_or_ds_add_cast(expression: exp.TsOrDsAdd) -> exp.TsOrDsAdd:
    expression = expression.copy()
    this = expression.this
    if this is None:
        return expression

    return_type = expression.return_type
    if return_type.is_type(exp.DType.DATE):
        # If we need to cast to a DATE, we cast to TIMESTAMP first to make sure we
        # can truncate timestamp strings, because some dialects can't cast them to DATE
        this = exp.cast(this, exp.DType.TIMESTAMP, copy=False)

    expression.set("this", exp.cast(this, return_type, copy=False))
    return expression


def remove_ts_or_ds_to_date(
    to_sql: t.Callable[[Generator, F], str] | None = None,
    args: tuple[str, ...] = ("this",),
) -> t.Callable[[Generator, F], str]:
    def func(self: Generator, expression: F) -> str:
        copied: F | None = None
        for arg_key in args:
            arg = expression.args.get(arg_key)
            if isinstance(arg, (exp.TsOrDsToDate, exp.TsOrDsToTimestamp)) and not arg.args.get(
                "format"
            ):
                if copied is None:
                    copied = expression.copy()
                copied.set(arg_key, copied.args[arg_key].this)

        if copied is not None:
            copied.parent = expression.parent
            copied.arg_key = expression.arg_key
            copied.index = expression.index
            target = copied
        else:
            target = expression
        return to_sql(self, target) if to_sql else self.function_fallback_sql(target)

    return func


def date_delta_sql(name: str, cast: bool = False) -> t.Callable[[Generator, DATE_ADD_OR_DIFF], str]:
    def _delta_sql(self: Generator, expression: DATE_ADD_OR_DIFF) -> str:
        if not expression.this or expression.expression is None:
            return self.function_fallback_sql(expression)

        if cast and isinstance(expression, exp.TsOrDsAdd):
            expression = ts_or_ds_add_cast(expression)

        amount = expression.expression
        unit = unit_to_var(expression)
        if isinstance(amount, exp.Interval) and amount.this is not None:
            if not expression.args.get("unit") and amount.unit:
                unit = unit_to_var(amount)
            amount = amount.this

        return self.func(
            name,
            unit,
            amount,
            expression.this,
        )

    return _delta_sql


def date_delta_to_binary_sql(self: Generator, expression: exp.Expr, binary: exp.Binary) -> str:
    parent = expression.parent
    if isinstance(parent, (exp.Binary, exp.Unary, exp.AtTimeZone)) and not (
        isinstance(parent, exp.Paren)
        or isinstance(parent, (exp.Add, exp.Sub))
        and parent.this is expression
    ):
        return self.sql(exp.paren(binary, copy=False))
    return self.sql(binary)


DATETIME_LITERAL_RE = re.compile(r"\S(?:\s+|[Tt])\d{1,2}:\d{2}")


def date_delta_to_binary_interval_op(
    cast: bool = True,
) -> t.Callable[[Generator, DATETIME_DELTA], str]:
    def date_delta_to_binary_interval_op_sql(self: Generator, expression: DATETIME_DELTA) -> str:
        this = expression.this
        unit = unit_to_var(expression)

        to_type: exp.DATA_TYPE | None = None
        if cast:
            if isinstance(expression, exp.TsOrDsAdd):
                to_type = expression.return_type
            elif this.is_string:
                # Cast string literals (i.e function parameters) to the appropriate type for +/- interval to work
                if isinstance(expression, (exp.TimeAdd, exp.TimeSub)):
                    to_type = exp.DType.TIME
                elif isinstance(
                    expression,
                    (
                        exp.DatetimeAdd,
                        exp.DatetimeSub,
                        exp.TimestampAdd,
                        exp.TimestampSub,
                    ),
                ) or DATETIME_LITERAL_RE.search(this.name):
                    to_type = exp.DType.DATETIME
                else:
                    to_type = exp.DType.DATE

        this = exp.cast(this, to_type) if to_type else this

        expr = expression.expression
        interval = expr if isinstance(expr, exp.Interval) else exp.Interval(this=expr, unit=unit)

        return date_delta_to_binary_sql(
            self,
            expression,
            this + interval if isinstance(expression, DATETIME_ADD) else this - interval,
        )

    return date_delta_to_binary_interval_op_sql


def unit_to_str(expression: exp.Expr, default: str = "DAY") -> exp.Expr | None:
    unit = expression.args.get("unit")
    if not unit:
        return exp.Literal.string(default) if default else None

    if isinstance(unit, exp.WeekStart):
        # WEEK(<day>) is BigQuery-only syntax, so it degrades to the plain WEEK unit. Unlike
        # Generator.weekstart_name, this can't warn about a changed week start (no generator
        # access here) - callers that need the warning should use weekstart_unit_to_str
        return exp.Literal.string("WEEK")

    if isinstance(unit, exp.Placeholder) or type(unit) not in (exp.Var, exp.Literal):
        return unit

    return exp.Literal.string(unit.name)


def weekstart_unit_to_str(
    self: Generator,
    expression: exp.Expr,
    default: str = "DAY",
    *,
    century_from_zero: bool = False,
) -> exp.Expr | None:
    unit = expression.args.get("unit")
    if isinstance(unit, exp.WeekStart):
        return exp.Literal.string(self.weekstart_name(unit))
    if isinstance(unit, exp.Literal) and unit.name.upper() in ("WEEK_OF_MONTH", "WEEK_OF_YEAR"):
        self.unsupported(f"Unexpected interval unit: {unit.name}")
    if (
        isinstance(unit, (exp.Literal, exp.Var))
        and map_date_part(unit).name.upper() == "CENTURY"
        and bool(expression.args.get("century_from_zero")) != century_from_zero
    ):
        self.unsupported("Cannot preserve century boundaries starting at different years")

    if (
        isinstance(unit, (exp.Literal, exp.Var))
        and unit.name.upper() == "ISOWEEK"
        and type(self.dialect) is not Dialect
        and self.dialect.WEEK_OFFSET == 0
    ):
        return exp.Literal.string("WEEK")

    return unit_to_str(expression, default)


def unit_to_var(expression: exp.Expr, default: str = "DAY") -> exp.Expr | None:
    unit = expression.args.get("unit")

    if unit and not isinstance(unit, exp.Literal):
        return unit

    value = unit.name if unit else default
    return exp.Var(this=value) if value else None


# Days of week to ISO 8601 day-of-week numbers
# ISO 8601 standard: Monday=1, Tuesday=2, Wednesday=3, Thursday=4, Friday=5, Saturday=6, Sunday=7
WEEK_START_DAY_TO_DOW = {
    "MONDAY": 1,
    "TUESDAY": 2,
    "WEDNESDAY": 3,
    "THURSDAY": 4,
    "FRIDAY": 5,
    "SATURDAY": 6,
    "SUNDAY": 7,
}


def week_offset_to_dow(offset: int) -> int:
    """Convert a dialect's WEEK_OFFSET (days relative to Monday) to the ISO day number of its week start."""
    return offset % 7 + 1


def week_unit_to_dow(unit: exp.Expr | None, allow_literal: bool = False) -> int | None:
    """
    Compute the week start day for a week-ish diff unit, e.g BigQuery's WEEK(<day>) or ISOWEEK unit parts.

    Args:
        unit: The unit expression (Var for WEEK/ISOWEEK or WeekStart, or string Literal if allow_literal)
        allow_literal: Whether to also recognize quoted string literals like 'week' or 'isoweek'

    Returns:
        The ISO 8601 day number (Monday=1, Sunday=7 etc) or None if not a week unit or if day is dynamic (not a constant).

        Examples:
            "WEEK(SUNDAY)" -> 7
            "WEEK(MONDAY)" -> 1
            "ISOWEEK" -> 1
    """
    if (
        isinstance(unit, exp.Var) or (allow_literal and unit is not None and unit.is_string)
    ) and unit.name.upper() in ("WEEK", "ISOWEEK"):
        return 1

    # Handle WeekStart expressions with explicit day
    if isinstance(unit, exp.WeekStart):
        return WEEK_START_DAY_TO_DOW.get(unit.name.upper())

    return None


@t.overload
def map_date_part(
    part: exp.Expr, dialect: DialectType = Dialect, *, mapping: dict[str, str] | None = None
) -> exp.Expr:
    pass


@t.overload
def map_date_part(
    part: exp.Expr | None, dialect: DialectType = Dialect, *, mapping: dict[str, str] | None = None
) -> exp.Expr | None:
    pass


def map_date_part(part, dialect: DialectType = Dialect, *, mapping: dict[str, str] | None = None):
    """Map a date part using explicit aliases or the dialect's general aliases."""
    if part and not (isinstance(part, exp.Column) and len(part.parts) != 1):
        if mapping is None:
            mapping = Dialect.get_or_raise(dialect).DATE_PART_MAPPING
        mapped = mapping.get(part.name.upper())
        if mapped:
            return exp.Literal.string(mapped) if part.is_string else exp.var(mapped)

    return part


def no_last_day_sql(self: Generator, expression: exp.LastDay) -> str:
    if not expression.this:
        return self.function_fallback_sql(expression)

    date_expr = expression.this.copy()
    unit_expr = expression.args.get("unit")
    dow = week_unit_to_dow(unit_expr, allow_literal=True)
    if dow is not None:
        shift = (8 - dow) % 7
        add_back = 6 - shift
        shifted = exp.func("date_add", date_expr, shift, "day") if shift else date_expr
        trunc = exp.func("date_trunc", "week", shifted)
        res = exp.func("date_add", trunc, add_back, "day") if add_back else trunc
        return self.sql(exp.cast(res, exp.DType.DATE))

    if not unit_expr or (
        isinstance(unit_expr, (exp.Var, exp.Literal)) and unit_expr.name.upper() == "MONTH"
    ):
        trunc_curr_date = exp.func("date_trunc", "month", date_expr)
        plus_one_month = exp.func("date_add", trunc_curr_date, 1, "month")
        minus_one_day = exp.func("date_sub", plus_one_month, 1, "day")
        return self.sql(exp.cast(minus_one_day, exp.DType.DATE))

    if isinstance(unit_expr, (exp.Var, exp.Literal)):
        unit = unit_expr.name.upper()
        if unit == "YEAR":
            trunc = exp.func("date_trunc", "year", date_expr)
            plus_one_year = exp.func("date_add", trunc, 1, "year")
            minus_one_day = exp.func("date_sub", plus_one_year, 1, "day")
            return self.sql(exp.cast(minus_one_day, exp.DType.DATE))

        if unit == "QUARTER":
            trunc = exp.func("date_trunc", "quarter", date_expr)
            plus_three_months = exp.func("date_add", trunc, 3, "month")
            minus_one_day = exp.func("date_sub", plus_three_months, 1, "day")
            return self.sql(exp.cast(minus_one_day, exp.DType.DATE))

    self.unsupported(f"Unsupported date part '{unit_expr}' in LAST_DAY function")
    return self.function_fallback_sql(expression)


def merge_without_target_sql(self: Generator, expression: exp.Merge) -> str:
    """Remove table refs from columns in when statements."""
    expression = expression.copy()
    alias = expression.this.args.get("alias")

    def normalize(identifier: exp.Identifier | None) -> str | None:
        return self.dialect.normalize_identifier(identifier.copy()).name if identifier else None

    targets = {normalize(expression.this.this)}

    if alias:
        targets.add(normalize(alias.this))

    for when in expression.args["whens"].expressions:
        # only remove the target table names from certain parts of WHEN MATCHED / WHEN NOT MATCHED
        # they are still valid in the <condition>, the right hand side of each UPDATE and the VALUES part
        # (not the column list) of the INSERT
        then: exp.Insert | exp.Update | None = when.args.get("then")
        if then:
            if isinstance(then, exp.Update):
                for equals in find_all_in_scope(then, exp.EQ):
                    equal_lhs = equals.this
                    if (
                        isinstance(equal_lhs, exp.Column)
                        and normalize(equal_lhs.args.get("table")) in targets
                    ):
                        equal_lhs.replace(exp.column(equal_lhs.this))
            if isinstance(then, exp.Insert):
                column_list = then.this
                if isinstance(column_list, exp.Tuple):
                    for column in column_list.expressions:
                        if normalize(column.args.get("table")) in targets:
                            column.replace(exp.column(column.this))

    return self.merge_sql(expression)


def build_json_extract_path(
    expr_type: Type[F],
    zero_based_indexing: bool = True,
    arrow_req_json_type: bool = False,
    json_type: str | None = None,
) -> t.Callable[[MutableSequence[t.Any]], F]:
    def _builder(args: MutableSequence[t.Any]) -> F:
        segments: list[exp.JSONPathPart] = [exp.JSONPathRoot()]
        for arg in args[1:]:
            if not isinstance(arg, exp.Literal):
                # We use the fallback parser because we can't really transpile non-literals safely
                return expr_type(
                    this=seq_get(args, 0),
                    expression=seq_get(args, 1),
                    expressions=list(args[2:]) or None,
                )

            text = arg.name
            if is_int(text) and (not arrow_req_json_type or not arg.is_string):
                index = int(text)
                segments.append(
                    exp.JSONPathSubscript(this=index if zero_based_indexing else index - 1)
                )
            else:
                segments.append(exp.JSONPathKey(this=text))

        # This is done to avoid failing in the expression validator due to the arg count
        del args[2:]
        kwargs = {
            "this": seq_get(args, 0),
            "expression": exp.JSONPath(expressions=segments),
        }

        is_jsonb = issubclass(expr_type, (exp.JSONBExtract, exp.JSONBExtractScalar))
        if not is_jsonb:
            kwargs["only_json_types"] = arrow_req_json_type

        if json_type is not None:
            kwargs["json_type"] = json_type

        return expr_type(**kwargs)

    return _builder


def json_extract_segments(
    name: str, quoted_index: bool = True, op: str | None = None
) -> t.Callable[[Generator, JSON_EXTRACT_TYPE], str]:
    def _json_extract_segments(self: Generator, expression: JSON_EXTRACT_TYPE) -> str:
        path = expression.expression
        if not isinstance(path, exp.JSONPath):
            return rename_func(name)(self, expression)

        segments = []
        for segment in path.expressions:
            path = self.sql(segment)
            if path:
                if isinstance(segment, exp.JSONPathPart) and (
                    quoted_index or not isinstance(segment, exp.JSONPathSubscript)
                ):
                    path = self.escape_str(path)
                    path = f"{self.dialect.QUOTE_START}{path}{self.dialect.QUOTE_END}"

                segments.append(path)

        if op:
            if segments and expression.comments:
                op_sql = self.maybe_comment(op, comments=expression.comments)
                head = f"{self.sql(expression.this)} {op_sql} {segments[0]}"
                return f" {op} ".join([head, *segments[1:]])
            return f" {op} ".join([self.sql(expression.this), *segments])
        return self.maybe_comment(
            self.func(name, expression.this, *segments), comments=expression.comments
        )

    return _json_extract_segments


def json_path_key_only_name(self: Generator, expression: exp.JSONPathKey) -> str:
    if isinstance(expression.this, exp.JSONPathWildcard):
        self.unsupported("Unsupported wildcard in JSONPathKey expression")

    return expression.name


def filter_array_using_unnest(
    self: Generator, expression: exp.ArrayFilter | exp.ArrayRemove
) -> str:
    cond = expression.expression
    if isinstance(cond, exp.Lambda) and len(cond.expressions) == 1:
        alias = cond.expressions[0]
        cond = cond.this
    elif isinstance(cond, exp.Predicate):
        alias = "_u"
    elif isinstance(expression, exp.ArrayRemove):
        alias = "_u"
        cond = exp.NEQ(this=alias, expression=expression.expression)
    else:
        self.unsupported("Unsupported filter condition")
        return ""

    unnest = exp.Unnest(expressions=[expression.this])
    filtered = exp.select(alias).from_(exp.alias_(unnest, None, table=[alias])).where(cond)
    return self.sql(exp.Array(expressions=[filtered]))


def array_compact_sql(self: Generator, expression: exp.ArrayCompact) -> str:
    lambda_id = exp.to_identifier("_u")
    cond = exp.Is(this=lambda_id, expression=exp.null()).not_()
    return self.sql(
        exp.ArrayFilter(
            this=expression.this,
            expression=exp.Lambda(this=cond, expressions=[lambda_id]),
        )
    )


def remove_from_array_using_filter(
    self: Generator,
    expression: exp.ArrayRemove,
    *,
    keep: t.Callable[[exp.Identifier, exp.Expr], exp.Expr] | None = None,
    supports_nullable_arrays: bool = True,
) -> str:
    removal_value = expression.expression
    lambda_id = exp.to_identifier(
        find_new_name({i.name.lower() for i in removal_value.find_all(exp.Identifier)}, "_u")
    )
    if isinstance(removal_value, (exp.Predicate, exp.Connector, exp.Not)):
        removal_value = exp.paren(removal_value)
    cond = (
        keep(lambda_id, removal_value)
        if keep
        else exp.NullSafeNEQ(this=lambda_id, expression=removal_value)
    )

    filter_sql = self.sql(
        exp.ArrayFilter(
            this=expression.this,
            expression=exp.Lambda(this=cond, expressions=[lambda_id]),
        )
    )

    if expression.args.get("null_propagation"):
        operand = removal_value.unnest()
        if isinstance(operand, (exp.Literal, exp.Boolean, exp.Array)):
            return filter_sql

        while isinstance(operand, exp.Neg):
            operand = operand.this.unnest()
        if operand.is_number:
            return filter_sql

        if supports_nullable_arrays:
            return self.sql(
                exp.If(this=removal_value.is_(exp.null()), true=exp.null(), false=filter_sql)
            )
        self.unsupported(
            "ClickHouse cannot return a NULL array when the ARRAY_REMOVE target is NULL"
        )

    return filter_sql


def to_number_with_nls_param(self: Generator, expression: exp.ToNumber) -> str:
    return self.func(
        "TO_NUMBER",
        expression.this,
        expression.args.get("format"),
        expression.args.get("nlsparam"),
    )


def build_default_decimal_type(
    precision: int | None = None, scale: int | None = None
) -> t.Callable[[exp.DataType], exp.DataType]:
    def _builder(dtype: exp.DataType) -> exp.DataType:
        if dtype.expressions or precision is None:
            return dtype

        params = f"{precision}{f', {scale}' if scale is not None else ''}"
        return exp.DataType.from_str(f"DECIMAL({params})")

    return _builder


def build_timestamp_from_parts(args: BuilderArgs) -> exp.Func:
    if len(args) == 2:
        # Other dialects don't have the TIMESTAMP_FROM_PARTS(date, time) concept,
        # so we parse this into Anonymous for now instead of introducing complexity
        return exp.Anonymous(this="TIMESTAMP_FROM_PARTS", expressions=args)

    return exp.TimestampFromParts.from_arg_list(args)


def sha256_sql(self: Generator, expression: exp.SHA2) -> str:
    return self.func(f"SHA{expression.text('length') or '256'}", expression.this)


def sha2_digest_sql(self: Generator, expression: exp.SHA2Digest) -> str:
    return self.func(f"SHA{expression.text('length') or '256'}", expression.this)


def sequence_sql(self: Generator, expression: exp.GenerateSeries | exp.GenerateDateArray) -> str:
    start = expression.args.get("start")
    end = expression.args.get("end")
    step = expression.args.get("step")

    if isinstance(start, exp.Cast):
        target_type = start.to
    elif isinstance(end, exp.Cast):
        target_type = end.to
    else:
        target_type = None

    if start and end:
        if target_type and target_type.is_type("date", "timestamp"):
            if isinstance(start, exp.Cast) and target_type is start.to:
                end = exp.cast(end, target_type)
            else:
                start = exp.cast(start, target_type)

        if expression.args.get("is_end_exclusive"):
            step_value = step or exp.Literal.number(1)
            end = exp.paren(exp.Sub(this=end, expression=step_value), copy=False)

            sequence_call = exp.Anonymous(
                this="SEQUENCE", expressions=[e for e in (start, end, step) if e]
            )
            zero = exp.Literal.number(0)
            should_return_empty = exp.or_(
                exp.EQ(this=step_value.copy(), expression=zero.copy()),
                exp.and_(
                    exp.GT(this=step_value.copy(), expression=zero.copy()),
                    exp.GT(this=start.copy(), expression=end.copy()),
                ),
                exp.and_(
                    exp.LT(this=step_value.copy(), expression=zero.copy()),
                    exp.LT(this=start.copy(), expression=end.copy()),
                ),
            )
            empty_array_or_sequence = exp.If(
                this=should_return_empty,
                true=exp.Array(expressions=[]),
                false=sequence_call,
            )
            return self.sql(self._simplify_unless_literal(empty_array_or_sequence))

    return self.func("SEQUENCE", start, end, step)


def build_like(expr_type: Type[E], not_like: bool = False) -> t.Callable[[BuilderArgs], exp.Expr]:
    def _builder(args: BuilderArgs) -> exp.Expr:
        like_expr: exp.Expr = expr_type(this=seq_get(args, 0), expression=seq_get(args, 1))

        if escape := seq_get(args, 2):
            like_expr = exp.Escape(this=like_expr, expression=escape)

        if not_like:
            like_expr = exp.Not(this=like_expr)

        return like_expr

    return _builder


def regexp_capture_group_count(pattern: exp.Expression | None) -> int | None:
    if pattern and (pattern.is_string or isinstance(pattern, exp.RawString)):
        try:
            return re.compile(pattern.name).groups
        except re.error:
            pass
    return None


def build_regexp_extract(expr_type: Type[E]) -> t.Callable[[BuilderArgs, Dialect], E]:
    def _builder(args: BuilderArgs, dialect: Dialect) -> E:
        # The "position" argument specifies the index of the string character to start matching from.
        # `null_if_pos_overflow` reflects the dialect's behavior when position is greater than the string
        # length. If true, returns NULL. If false, returns an empty string. `null_if_pos_overflow` is
        # only needed for exp.RegexpExtract - exp.RegexpExtractAll always returns an empty array if
        # position overflows.
        return expr_type(
            this=seq_get(args, 0),
            expression=seq_get(args, 1),
            group=seq_get(args, 2) or exp.Literal.number(dialect.REGEXP_EXTRACT_DEFAULT_GROUP),
            parameters=seq_get(args, 3),
            **(
                {"null_if_pos_overflow": dialect.REGEXP_EXTRACT_POSITION_OVERFLOW_RETURNS_NULL}
                if expr_type is exp.RegexpExtract
                else {}
            ),
        )

    return _builder


def explode_to_unnest_sql(
    self: Generator, expression: exp.Lateral, supports_left_join_unnest: bool = True
) -> str:
    this = expression.this
    alias = expression.args.get("alias")

    cross_join_expr: exp.Expr | None = None
    if isinstance(this, exp.Posexplode) and alias:
        # Spark's `FROM x LATERAL VIEW POSEXPLODE(y) t AS pos, col` has the following semantics:
        # - The first column is the position and the rest (1 for array, 2 for maps) are the exploded values
        # - The position is 0-based whereas WITH ORDINALITY is 1-based
        # For that matter, we must (1) subtract 1 from the ORDINALITY position and (2) rearrange the columns accordingly, returning:
        # `FROM x CROSS JOIN LATERAL (SELECT pos - 1 AS pos, col FROM UNNEST(y) WITH ORDINALITY AS t(col, pos))
        pos, cols = alias.columns[0], alias.columns[1:]

        cols = ensure_list(cols)
        lateral_subquery = exp.select(
            exp.alias_(pos - 1, pos),
            *cols,
        ).from_(
            exp.Unnest(
                expressions=[this.this],
                offset=True,
                alias=exp.TableAlias(this=alias.this, columns=[*cols, pos]),
            ),
        )

        cross_join_expr = exp.Lateral(this=lateral_subquery.subquery())
    elif isinstance(this, exp.Explode):
        cross_join_expr = exp.Unnest(
            expressions=[this.this],
            alias=alias,
        )

    if cross_join_expr:
        if expression.args.get("outer") or isinstance(this, exp.ExplodeOuter):
            if supports_left_join_unnest:
                return self.sql(exp.Join(this=cross_join_expr, side="LEFT", on=exp.true()))
            self.unsupported("LEFT JOIN UNNEST is not supported, NULL or empty arrays are dropped")
        return self.sql(exp.Join(this=cross_join_expr, kind="cross"))

    return self.lateral_sql(expression)


def timestampdiff_sql(self: Generator, expression: exp.DatetimeDiff | exp.TimestampDiff) -> str:
    return self.func("TIMESTAMPDIFF", expression.unit, expression.expression, expression.this)


def no_make_interval_sql(self: Generator, expression: exp.MakeInterval, sep: str = ", ") -> str:
    args = []
    for unit, value in expression.args.items():
        if isinstance(value, exp.Kwarg):
            value = value.expression

        if value is None:
            continue

        value_sql = value.name if value.is_string else self.sql(value)
        args.append(f"{value_sql} {unit}")

    return f"INTERVAL {self.sql(exp.Literal.string(self.format_args(*args, sep=sep)))}"


def length_or_char_length_sql(self: Generator, expression: exp.Length) -> str:
    length_func = "LENGTH" if expression.args.get("binary") else "CHAR_LENGTH"
    return self.func(length_func, expression.this)


def groupconcat_sql(
    self: Generator,
    expression: exp.GroupConcat,
    func_name: str = "LISTAGG",
    sep: str | None = ",",
    within_group: bool = True,
    on_overflow: bool = False,
    supports_limit: bool = False,
) -> str:
    this = expression.this
    separator = self.sql(
        expression.args.get("separator") or (exp.Literal.string(sep) if sep else None)
    )

    on_overflow_sql = self.sql(expression, "on_overflow")
    on_overflow_sql = f" ON OVERFLOW {on_overflow_sql}" if (on_overflow and on_overflow_sql) else ""

    limit: exp.Limit | None = None
    if isinstance(this, exp.Limit):
        limit = this
        this = limit.this
        if not supports_limit:
            self.unsupported(f"{func_name} does not support LIMIT.")
            limit = None

    order: exp.Order | None = None
    if isinstance(this, exp.Order):
        order = this
        this = order.this

    args = self.format_args(
        this, f"{separator}{on_overflow_sql}" if separator or on_overflow_sql else None
    )

    listagg: exp.Expr = exp.Anonymous(this=func_name, expressions=[args])

    if limit:
        limit = limit.copy()
        limit.set("this", None)
    modifiers = self.sql(limit)

    if order:
        order = order.copy()
        order.set("this", None)
        if within_group:
            listagg = exp.WithinGroup(this=listagg, expression=order)
        else:
            modifiers = f"{self.sql(order)}{modifiers}"

    if modifiers:
        target = listagg.this if isinstance(listagg, exp.WithinGroup) else listagg
        target.set("expressions", [f"{args}{modifiers}"])

    return self.sql(listagg)


def build_timetostr_or_tochar(
    args: BuilderArgs, dialect: DialectType
) -> exp.TimeToStr | exp.ToChar:
    if len(args) == 2:
        this = args[0]
        if not this.type:
            from sqlglot.optimizer.annotate_types import annotate_types

            annotate_types(this, dialect=dialect)

        if this.is_type(*exp.DataType.TEMPORAL_TYPES):
            return build_formatted_time(exp.TimeToStr, default=True)(args, t.cast(Dialect, dialect))

    return exp.ToChar.from_arg_list(args)


def array_sort_order(expression: exp.ArraySort) -> tuple[bool, bool | None] | None:
    """Whether an ArraySort is ascending and puts NULLs first, or None if either isn't a literal."""
    asc = expression.args.get("asc") or exp.true()
    nulls_first = expression.args.get("nulls_first")
    if not isinstance(asc, exp.Boolean):
        return None
    if nulls_first is None:
        return asc.this, None
    return (asc.this, nulls_first.this) if isinstance(nulls_first, exp.Boolean) else None


def build_replace_with_optional_replacement(args: BuilderArgs) -> exp.Replace:
    return exp.Replace(
        this=seq_get(args, 0),
        expression=seq_get(args, 1),
        replacement=seq_get(args, 2) or exp.Literal.string(""),
    )


def regexp_replace_global_modifier(expression: exp.RegexpReplace) -> exp.Expr | None:
    modifiers = expression.args.get("modifiers")
    single_replace = expression.args.get("single_replace")
    occurrence = expression.args.get("occurrence")

    if not single_replace and (not occurrence or (occurrence.is_int and occurrence.to_py() == 0)):
        if not modifiers or modifiers.is_string:
            # Append 'g' to the modifiers if they are not provided since
            # the semantics of REGEXP_REPLACE from the input dialect
            # is to replace all occurrences of the pattern.
            value = "" if not modifiers else modifiers.name
            modifiers = exp.Literal.string(value + "g")

    return modifiers


def nth_value_from_sql(self: Generator, expression: exp.NthValue) -> str:
    this = self.func("NTH_VALUE", expression.this, expression.args.get("offset"))
    from_first = expression.args.get("from_first")

    if from_first is None:
        return this

    return f"{this} FROM {'FIRST' if from_first else 'LAST'}"


def getbit_bitwise_sql(self: Generator, expression: exp.Getbit) -> str:
    value = expression.this
    position = expression.expression
    if value is None or position is None:
        return self.function_fallback_sql(expression)

    shifted = exp.BitwiseRightShift(this=value.copy(), expression=position.copy())
    masked: exp.Expr = exp.BitwiseAnd(this=shifted, expression=exp.Literal.number(1))
    parent = expression.parent
    if isinstance(parent, (exp.Unary, exp.Binary, exp.Bracket)) and not isinstance(
        parent, (exp.Paren, exp.Predicate, exp.Connector)
    ):
        masked = exp.paren(masked, copy=False)
    return self.sql(masked)


def getbit_sql(self: Generator, expression: exp.Getbit) -> str:
    """
    Generates SQL for Getbit according to DuckDB and Postgres, transpiling it if either:

    1. The zero index corresponds to the least-significant bit
    2. The input type is an integer value
    """
    value = expression.this
    position = expression.expression

    if (
        value is not None
        and position is not None
        and not expression.args.get("zero_is_msb")
        and expression.is_type(
            *exp.DataType.SIGNED_INTEGER_TYPES, *exp.DataType.UNSIGNED_INTEGER_TYPES
        )
    ):
        return getbit_bitwise_sql(self, expression)

    return self.func("GET_BIT", value, position)


def jarowinkler_similarity(func: str) -> t.Callable[[Generator, exp.JarowinklerSimilarity], str]:
    def jarowinklersimilarity_sql(self: Generator, expression: exp.JarowinklerSimilarity) -> str:
        this = expression.this
        expr = expression.expression
        if expression.args.get("case_insensitive"):
            this = exp.Upper(this=this)
            expr = exp.Upper(this=expr)

        return self.func(func, this, expr)

    return jarowinklersimilarity_sql
