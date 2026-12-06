from __future__ import annotations

import logging
import re
import typing as t
from decimal import Decimal
from fractions import Fraction

from sqlglot import exp, generator, transforms
from sqlglot.dialects.dialect import (
    arg_max_or_min_no_count,
    array_sort_order,
    date_add_interval_sql,
    datestrtodate_sql,
    filter_array_using_unnest,
    generate_series_sql,
    if_sql,
    inline_array_unless_query,
    is_json_expr,
    max_or_greatest,
    min_or_least,
    no_filter_sql,
    no_ilike_sql,
    regexp_capture_group_count,
    regexp_replace_sql,
    rename_func,
    sha256_sql,
    timestrtotime_sql,
    ts_or_ds_add_cast,
    unit_to_var,
    strposition_sql,
    groupconcat_sql,
    sha2_digest_sql,
)
from sqlglot.errors import ErrorLevel
from sqlglot.generator import unsupported_args
from sqlglot.helper import flatten, seq_get
from sqlglot.typing import TIMESTAMP_EXPRESSIONS

if t.TYPE_CHECKING:
    from sqlglot.dialects.dialect import DialectType

logger = logging.getLogger("sqlglot")

JSON_EXTRACT_TYPE = t.Union[
    exp.JSONExtract, exp.JSONExtractScalar, exp.JSONExtractArray, exp.JSONValueArray
]

DQUOTES_ESCAPING_JSON_FUNCTIONS = (
    "JSON_QUERY",
    "JSON_VALUE",
    "JSON_QUERY_ARRAY",
    "JSON_VALUE_ARRAY",
)

# BigQuery's DATE_ADD, DATE_SUB, TIMESTAMP_TRUNC, TIMESTAMP_ADD and TIMESTAMP_SUB return their first
# argument's type, as parentheses do
FIRST_ARG_TYPED = (
    exp.Paren,
    exp.DateAdd,
    exp.DateSub,
    exp.TimestampTrunc,
    exp.TimestampAdd,
    exp.TimestampSub,
)

# Expressions BigQuery writes as a TIMESTAMP, e.g. AT TIME ZONE as TIMESTAMP(DATETIME(x, zone))
TIMESTAMP_TYPED = (exp.AtTimeZone, *TIMESTAMP_EXPRESSIONS)


def _derived_table_values_to_unnest(self: BigQueryGenerator, expression: exp.Values) -> str:
    if not expression.find_ancestor(exp.From, exp.Join):
        return self.values_sql(expression)

    structs = []
    alias = expression.args.get("alias")
    for tup in expression.find_all(exp.Tuple):
        field_aliases = (
            alias.columns
            if alias and alias.columns
            else (f"_c{i}" for i in range(len(tup.expressions)))
        )
        expressions = [
            exp.PropertyEQ(this=exp.to_identifier(name), expression=fld)
            for name, fld in zip(field_aliases, tup.expressions)
        ]
        structs.append(exp.Struct(expressions=expressions))

    # Due to `UNNEST_COLUMN_ONLY`, it is expected that the table alias be contained in the columns expression
    alias_name_only = exp.TableAlias(columns=[alias.this]) if alias else None
    return self.unnest_sql(
        exp.Unnest(expressions=[exp.array(*structs, copy=False)], alias=alias_name_only)
    )


def _returnsproperty_sql(self: BigQueryGenerator, expression: exp.ReturnsProperty) -> str:
    this = expression.this
    if isinstance(this, exp.Schema):
        this = f"{self.sql(this, 'this')} <{self.expressions(this)}>"
    else:
        this = self.sql(this)
    return f"RETURNS {this}"


def _create_sql(self: BigQueryGenerator, expression: exp.Create) -> str:
    returns = expression.find(exp.ReturnsProperty)
    if expression.kind == "FUNCTION" and returns and returns.args.get("is_table"):
        expression.set("kind", "TABLE FUNCTION")

        if isinstance(expression.expression, (exp.Subquery, exp.Literal)):
            expression.set("expression", expression.expression.this)

    return self.create_sql(expression)


# https://issuetracker.google.com/issues/162294746
# workaround for bigquery bug when grouping by an expression and then ordering
# WITH x AS (SELECT 1 y)
# SELECT y + 1 z
# FROM x
# GROUP BY x + 1
# ORDER by z
def _alias_ordered_group(expression: exp.Expr) -> exp.Expr:
    if isinstance(expression, exp.Select):
        group = expression.args.get("group")
        order = expression.args.get("order")

        if group and order:
            aliases = {
                select.this: select.args["alias"]
                for select in expression.selects
                if isinstance(select, exp.Alias)
            }

            for grouped in group.expressions:
                if grouped.is_int:
                    continue
                alias = aliases.get(grouped)
                if alias:
                    grouped.replace(exp.column(alias))

    return expression


def _is_value_window(window: exp.Window) -> bool:
    func = window.this
    if isinstance(func, (exp.IgnoreNulls, exp.RespectNulls)):
        func = func.this
    return isinstance(func, (exp.FirstValue, exp.LastValue, exp.NthValue))


def _nondefault_null_order(ordered: exp.Expr) -> bool:
    # BigQuery sorts NULLs first in ascending order and last in descending order.
    return isinstance(ordered, exp.Ordered) and bool(ordered.args.get("nulls_first")) == bool(
        ordered.args.get("desc")
    )


def _inline_value_window_order(window: exp.Window, inherited: exp.Window) -> bool:
    order = inherited.args.get("order") or window.args.get("order")
    spec = window.args.get("spec") or inherited.args.get("spec")
    return bool(
        order
        and _is_value_window(window)
        and (not spec or spec.text("kind").upper() == "RANGE")
        and any(_nondefault_null_order(key) for key in order.expressions)
    )


def _pushdown_cte_column_names(expression: exp.Expr) -> exp.Expr:
    """BigQuery doesn't allow column names when defining a CTE, so we try to push them down."""
    if isinstance(expression, exp.CTE) and expression.alias_column_names:
        cte_query = expression.this

        if cte_query.is_star:
            logger.warning(
                "Can't push down CTE column names for star queries. Run the query through"
                " the optimizer or use 'qualify' to expand the star projections first."
            )
            return expression

        column_names = expression.alias_column_names
        expression.args["alias"].set("columns", None)

        for name, select in zip(column_names, cte_query.selects):
            to_replace = select

            if isinstance(select, exp.Alias):
                select = select.this

            # Inner aliases are shadowed by the CTE column names
            to_replace.replace(exp.alias_(select, name))

    return expression


def _unnest_explode_generate_series(expression: exp.Expr) -> exp.Expr:
    """
    Rewrites exploding GENERATE_SERIES projections into table references, e.g.

        SELECT GENERATE_SERIES(1, 2) AS x           -> SELECT x FROM GENERATE_SERIES(1, 2) AS x
        SELECT y, GENERATE_SERIES(1, 2) AS x FROM t -> SELECT y, x FROM t CROSS JOIN GENERATE_SERIES(1, 2) AS x

    since BigQuery can't explode in the projection and must unnest it in the FROM clause instead.
    The resulting table reference is unnested downstream by `transforms.unnest_generate_series`.
    """
    if isinstance(expression, exp.Select):
        for projection in expression.selects:
            if isinstance(series := projection.unalias(), exp.ExplodingGenerateSeries):
                column_name = projection.output_name or "_gen_series_value"

                projection.replace(exp.column(column_name))
                table = exp.Table(
                    this=series, alias=exp.TableAlias(this=exp.to_identifier(column_name))
                )

                if expression.args.get("from_"):
                    expression.join(table, copy=False, join_type="CROSS")
                else:
                    expression.set("from_", exp.From(this=table))

    return expression


def _array_contains_sql(self: BigQueryGenerator, expression: exp.ArrayContains) -> str:
    return self.sql(
        exp.Exists(
            this=exp.select("1")
            .from_(exp.Unnest(expressions=[expression.left]).as_("_unnest", table=["_col"]))
            .where(exp.column("_col").eq(expression.right))
        )
    )


def _widen_decimal(expression: exp.Expr) -> exp.Expr:
    # NUMERIC holds at most 29 integer and 9 fractional digits, e.g. DECIMAL(38, 0) needs BIGNUMERIC
    for node in expression.find_all(exp.DataType):
        if node.is_type(exp.DType.DECIMAL) and node.expressions:
            precision, *rest = (
                param.this if isinstance(param, exp.DataTypeParam) else param
                for param in node.expressions
            )
            scale = rest[0] if rest else exp.Literal.number(0)
            if (
                precision
                and precision.is_int
                and scale
                and scale.is_int
                and isinstance(precision_digits := precision.to_py(), int)
                and isinstance(scale_digits := scale.to_py(), int)
                and (precision_digits - scale_digits > 29 or scale_digits > 9)
            ):
                node.set("this", exp.DType.BIGDECIMAL)
    return expression


def _extract_part(part: str) -> t.Callable[[BigQueryGenerator, exp.Func], str]:
    return lambda self, e: self.sql(exp.func("EXTRACT", exp.var(part), e.this, copy=False))


def _array_agg_fold_sql(
    self: BigQueryGenerator, expression: exp.ArrayDistinct | exp.ArraySort
) -> str:
    distinct = False
    ignore_nulls = False
    sort: exp.ArraySort | None = None
    agg: exp.Expr = expression
    while isinstance(agg, (exp.ArrayDistinct, exp.ArraySort)) and not agg.expression:
        if isinstance(agg, exp.ArrayDistinct):
            distinct = True
            ignore_nulls |= agg.args.get("check_null") is False
        elif sort is None:
            sort = agg
        agg = agg.this

    order = array_sort_order(sort) if sort else None

    condition = None
    if isinstance(agg, exp.Filter):
        condition, agg = agg.expression.this, agg.this

    # An ARRAY_AGG with its own ORDER BY or LIMIT can't take another
    if (
        not isinstance(agg, exp.ArrayAgg)
        or isinstance(agg.this, (exp.Order, exp.Limit))
        or (sort is not None and order is None)
    ):
        self.unsupported(
            f"{expression.sql_name()} is only supported on an ARRAY_AGG without ORDER BY or LIMIT and with a literal order"
        )
        return self.func(expression.sql_name(), expression.this, expression.expression)

    value = agg.this
    if isinstance(value, exp.Distinct):
        distinct, value = True, value.expressions[0]
    kept_nulls: exp.Expr | None = None
    if condition is not None:
        if not ignore_nulls and not agg.args.get("nulls_excluded"):
            # A kept NULL contributes [NULL], a kept value contributes [], and a rejected row
            # contributes no array. ARRAY_CONCAT_AGG returns NULL when no rows qualify.
            nulls = exp.If(
                this=value.is_(exp.null()),
                true=exp.Array(expressions=[value.copy()], value_constructor=True),
                false=exp.array(),
            )
            kept_nulls = exp.ArrayConcatAgg(
                this=exp.If(this=condition.copy(), true=nulls, false=exp.null())
            )
            if distinct:
                kept_nulls = exp.func("ARRAY_SLICE", kept_nulls, 0, 0)

        # With DISTINCT, BigQuery only orders by the aggregated value, so the keys take the IF too
        value = exp.If(this=condition, true=value, false=exp.null())
        agg.set("nulls_excluded", None)

    folded: exp.Expr = exp.Distinct(expressions=[value]) if distinct else value
    nulls_first = False
    if order is not None:
        asc, placement = order
        nulls_first = asc if placement is None else placement
        keys = [exp.Ordered(this=value.copy(), desc=not asc or None, nulls_first=asc)]

        # Aggregate ORDER BY only puts NULLs first when ascending, so other placements need a key
        if not ignore_nulls and condition is None and nulls_first != asc:
            if distinct:
                self.unsupported("ARRAY_AGG(DISTINCT) only puts NULLs first when ascending")
            else:
                is_null = value.copy().is_(exp.null())
                keys.insert(
                    0,
                    exp.Ordered(
                        this=is_null, desc=nulls_first or None, nulls_first=not nulls_first
                    ),
                )
        folded = exp.Order(this=folded, expressions=keys)
    agg.set("this", folded)
    if ignore_nulls or condition is not None:
        agg = exp.func("COALESCE", exp.IgnoreNulls(this=agg), exp.array())
    if ignore_nulls:
        # All-NULL input yields [], but an empty input still yields NULL.
        rows = exp.CountIf(this=condition.copy()) if condition else exp.Count(this=exp.Star())
        agg = exp.If(
            this=rows.eq(0),
            true=exp.null(),
            false=agg,
        )
    elif kept_nulls is not None:
        arrays = (kept_nulls, agg) if nulls_first else (agg, kept_nulls)
        return self.func("ARRAY_CONCAT", *arrays)
    return self.sql(agg)


def _ts_or_ds_add_sql(self: BigQueryGenerator, expression: exp.TsOrDsAdd) -> str:
    return date_add_interval_sql("DATE", "ADD")(self, ts_or_ds_add_cast(expression))


def _ts_or_ds_diff_sql(self: BigQueryGenerator, expression: exp.TsOrDsDiff) -> str:
    this = exp.cast(expression.this, exp.DType.TIMESTAMP)
    expr = exp.cast(expression.expression, exp.DType.TIMESTAMP)
    unit = unit_to_var(expression)
    return self.func("DATE_DIFF", this, expr, unit)


def _unix_to_time_sql(self: BigQueryGenerator, expression: exp.UnixToTime) -> str:
    scale = expression.args.get("scale")
    timestamp = expression.this

    if scale in (None, exp.UnixToTime.SECONDS):
        return self.func("TIMESTAMP_SECONDS", timestamp)
    if scale == exp.UnixToTime.MILLIS:
        return self.func("TIMESTAMP_MILLIS", timestamp)
    if scale == exp.UnixToTime.MICROS:
        return self.func("TIMESTAMP_MICROS", timestamp)

    unix_seconds = exp.cast(
        exp.Div(this=timestamp, expression=exp.func("POW", 10, scale)), exp.DType.BIGINT
    )
    return self.func("TIMESTAMP_SECONDS", unix_seconds)


def _str_to_datetime_sql(self: BigQueryGenerator, expression: exp.StrToDate | exp.StrToTime) -> str:
    this = self.sql(expression, "this")
    dtype = "DATE" if isinstance(expression, exp.StrToDate) else "TIMESTAMP"

    if expression.args.get("safe"):
        fmt = self.format_time(
            expression,
            self.dialect.INVERSE_FORMAT_MAPPING,
            self.dialect.INVERSE_FORMAT_TRIE,
        )
        return f"SAFE_CAST({this} AS {dtype} FORMAT {fmt})"

    fmt = self.format_time(expression)
    return self.func(f"PARSE_{dtype}", fmt, this, expression.args.get("zone"))


@unsupported_args("ins_cost", "del_cost", "sub_cost")
def _levenshtein_sql(self: BigQueryGenerator, expression: exp.Levenshtein) -> str:
    max_dist = expression.args.get("max_dist")
    if max_dist:
        max_dist = exp.Kwarg(this=exp.var("max_distance"), expression=max_dist)

    return self.func("EDIT_DISTANCE", expression.this, expression.expression, max_dist)


def _json_extract_sql(self: BigQueryGenerator, expression: JSON_EXTRACT_TYPE) -> str:
    upper = (
        "JSON_VALUE_ARRAY"
        if isinstance(expression, exp.JSONValueArray)
        else self.function_name(expression).upper()
    )
    prev = self._quote_json_path_key_using_brackets
    dquote_escaping = upper in DQUOTES_ESCAPING_JSON_FUNCTIONS
    try:
        self._quote_json_path_key_using_brackets = True
        this_sql = self.sql(expression, "this") if expression.this is not None else None
        rest = [v for k, v in expression.args.items() if k != "this"]
        self._quote_json_path_key_using_brackets = not dquote_escaping
        return self.func(upper, this_sql, *flatten(rest))
    finally:
        self._quote_json_path_key_using_brackets = prev


class BigQueryGenerator(generator.Generator):
    EXTRACT_DOW_IS_ZERO_BASED = False
    EXTRACT_ISODOW_SUPPORTED = False
    TRY_SUPPORTED = False
    SUPPORTS_UESCAPE = False
    SUPPORTS_DECODE_CASE = False
    SUPPORTS_MULTI_ARG_CHR = False
    SUPPORTS_ROUND_TRUNCATE_ARG = True
    INTERVAL_ALLOWS_PLURAL_FORM = False
    JOIN_HINTS = False
    QUERY_HINTS = False
    TABLE_HINTS = False
    LIMIT_FETCH = "LIMIT"
    RENAME_TABLE_WITH_DB = False
    NVL2_SUPPORTED = False
    UNNEST_WITH_ORDINALITY = False
    CAST_TO_INT_ROUNDS = True
    COLLATE_IS_FUNC = True
    LIMIT_ONLY_LITERALS = True
    SUPPORTS_TABLE_ALIAS_COLUMNS = False
    SUPPORTS_NAMED_CTE_COLUMNS = False
    UNPIVOT_ALIASES_ARE_IDENTIFIERS = False
    JSON_KEY_VALUE_PAIR_SEP = ","
    LEFT_RIGHT_NEGATIVE_MODE = "error"
    NULL_ORDERING_SUPPORTED: bool | None = False
    IGNORE_NULLS_IN_FUNC = True
    JSON_PATH_SINGLE_QUOTE_ESCAPE = True
    CAN_IMPLEMENT_ARRAY_ANY = True
    SUPPORTS_TO_NUMBER = False
    NAMED_PLACEHOLDER_TOKEN = "@"
    HEX_FUNC = "TO_HEX"
    WITH_PROPERTIES_PREFIX = "OPTIONS"
    SUPPORTS_EXPLODING_PROJECTIONS = False
    EXCEPT_INTERSECT_SUPPORT_ALL_CLAUSE = False
    SUPPORTS_UNIX_SECONDS = True
    SUPPORTS_NANVL = False
    SUPPORTS_PI = False
    SUPPORTS_DEGREES_RADIANS = False
    SUPPORTS_SEC_CSC = True
    SUPPORTS_SECH_CSCH = True
    SUPPORTS_COTH = True
    DECLARE_DEFAULT_ASSIGNMENT = "DEFAULT"

    SAFE_JSON_PATH_KEY_RE = re.compile(r"^[\-\w]*$")

    WINDOW_FUNCS_REQUIRING_ORDER = (
        exp.CumeDist,
        exp.DenseRank,
        exp.FirstValue,
        exp.LastValue,
        exp.NthValue,
        exp.Ntile,
        exp.PercentRank,
        exp.Rank,
    )

    WINDOW_FUNCS_WITH_NULL_ORDERING = (
        exp.CumeDist,
        exp.DenseRank,
        exp.FirstValue,
        exp.Lag,
        exp.LastValue,
        exp.Lead,
        exp.NthValue,
        exp.Ntile,
        exp.PercentRank,
        exp.Rank,
        exp.RowNumber,
    )

    TS_OR_DS_TYPES: t.ClassVar = (
        exp.TsOrDsToDatetime,
        exp.TsOrDsToTimestamp,
        exp.TsOrDsToTime,
        exp.TsOrDsToDate,
    )

    TRANSFORMS = {
        **generator.Generator.TRANSFORMS,
        exp.AIEmbed: rename_func("EMBED"),
        exp.AIGenerate: rename_func("GENERATE"),
        exp.AISimilarity: rename_func("SIMILARITY"),
        exp.ApproxTopK: rename_func("APPROX_TOP_COUNT"),
        exp.ApproxDistinct: rename_func("APPROX_COUNT_DISTINCT"),
        exp.ArgMax: arg_max_or_min_no_count("MAX_BY"),
        exp.ArgMin: arg_max_or_min_no_count("MIN_BY"),
        exp.Array: inline_array_unless_query,
        exp.ArrayContains: _array_contains_sql,
        exp.ArrayDistinct: _array_agg_fold_sql,
        exp.ArraySort: _array_agg_fold_sql,
        exp.ArrayFilter: filter_array_using_unnest,
        exp.ArrayRemove: filter_array_using_unnest,
        exp.BitwiseAndAgg: rename_func("BIT_AND"),
        exp.BitwiseOrAgg: rename_func("BIT_OR"),
        exp.BitwiseXorAgg: rename_func("BIT_XOR"),
        exp.BitwiseCount: rename_func("BIT_COUNT"),
        exp.ByteLength: rename_func("BYTE_LENGTH"),
        exp.Cast: transforms.preprocess(
            [_widen_decimal, transforms.remove_precision_parameterized_types]
        ),
        exp.TryCast: transforms.preprocess(
            [_widen_decimal, transforms.remove_precision_parameterized_types]
        ),
        exp.CollateProperty: lambda self, e: (
            f"DEFAULT COLLATE {self.sql(e, 'this')}"
            if e.args.get("default")
            else f"COLLATE {self.sql(e, 'this')}"
        ),
        exp.Commit: lambda *_: "COMMIT TRANSACTION",
        exp.CountIf: rename_func("COUNTIF"),
        exp.Create: _create_sql,
        exp.CTE: transforms.preprocess([_pushdown_cte_column_names]),
        exp.DateDiff: lambda self, e: self.func("DATE_DIFF", e.this, e.expression, unit_to_var(e)),
        exp.DateFromParts: rename_func("DATE"),
        exp.DateStrToDate: datestrtodate_sql,
        exp.DatetimeAdd: date_add_interval_sql("DATETIME", "ADD"),
        exp.DatetimeSub: date_add_interval_sql("DATETIME", "SUB"),
        exp.DateFromUnixDate: rename_func("DATE_FROM_UNIX_DATE"),
        exp.Day: _extract_part("DAY"),
        exp.DayOfMonth: _extract_part("DAY"),
        exp.DayOfYear: _extract_part("DAYOFYEAR"),
        exp.Filter: no_filter_sql,
        exp.GenerateSeries: generate_series_sql("GENERATE_ARRAY"),
        exp.GroupConcat: lambda self, e: groupconcat_sql(
            self, e, func_name="STRING_AGG", within_group=False, sep=None, supports_limit=True
        ),
        exp.Hex: lambda self, e: self.func("UPPER", self.func("TO_HEX", self.sql(e, "this"))),
        exp.HexString: lambda self, e: self.hexstring_sql(e, binary_function_repr="FROM_HEX"),
        exp.Hour: _extract_part("HOUR"),
        exp.If: if_sql(false_value="NULL"),
        exp.ILike: no_ilike_sql,
        exp.IntDiv: rename_func("DIV"),
        exp.Int64: rename_func("INT64"),
        exp.JSONBool: rename_func("BOOL"),
        exp.JSONExtract: _json_extract_sql,
        exp.JSONExtractArray: _json_extract_sql,
        exp.JSONExtractScalar: _json_extract_sql,
        exp.JSONFormat: lambda self, e: self.func(
            "TO_JSON" if e.args.get("to_json") else "TO_JSON_STRING",
            e.this,
            e.args.get("options"),
        ),
        exp.JSONKeysAtDepth: rename_func("JSON_KEYS"),
        exp.JSONValueArray: _json_extract_sql,
        exp.Levenshtein: _levenshtein_sql,
        exp.Max: max_or_greatest,
        exp.MD5: lambda self, e: self.func("TO_HEX", self.func("MD5", e.this)),
        exp.MD5Digest: rename_func("MD5"),
        exp.Min: min_or_least,
        exp.Month: _extract_part("MONTH"),
        exp.Normalize: lambda self, e: self.func(
            "NORMALIZE_AND_CASEFOLD" if e.args.get("is_casefold") else "NORMALIZE",
            e.this,
            e.args.get("form"),
        ),
        exp.PartitionedByProperty: lambda self, e: f"PARTITION BY {self.sql(e, 'this')}",
        exp.Quarter: _extract_part("QUARTER"),
        exp.RegexpExtractAll: lambda self, e: self.func("REGEXP_EXTRACT_ALL", e.this, e.expression),
        exp.RegexpReplace: regexp_replace_sql,
        exp.RegexpLike: rename_func("REGEXP_CONTAINS"),
        exp.ReturnsProperty: _returnsproperty_sql,
        exp.Rollback: lambda *_: "ROLLBACK TRANSACTION",
        exp.ParseTime: lambda self, e: self.func("PARSE_TIME", self.format_time(e), e.this),
        exp.ParseDatetime: lambda self, e: self.func("PARSE_DATETIME", self.format_time(e), e.this),
        exp.Select: transforms.preprocess(
            [
                _unnest_explode_generate_series,
                transforms.explode_projection_to_unnest(),
                transforms.unqualify_unnest,
                transforms.eliminate_distinct_on,
                _alias_ordered_group,
                lambda e: transforms.eliminate_window_clause(e, _inline_value_window_order),
                transforms.eliminate_semi_and_anti_joins,
            ]
        ),
        exp.SHA: rename_func("SHA1"),
        exp.SHA2: sha256_sql,
        exp.SHA1Digest: rename_func("SHA1"),
        exp.SHA2Digest: sha2_digest_sql,
        exp.StabilityProperty: lambda self, e: (
            "DETERMINISTIC" if e.name == "IMMUTABLE" else "NOT DETERMINISTIC"
        ),
        exp.String: rename_func("STRING"),
        exp.StrPosition: lambda self, e: strposition_sql(
            self, e, func_name="INSTR", supports_position=True, supports_occurrence=True
        ),
        exp.StrToDate: _str_to_datetime_sql,
        exp.StrToTime: _str_to_datetime_sql,
        exp.SessionUser: lambda *_: "SESSION_USER()",
        exp.Table: transforms.preprocess([transforms.unnest_generate_series]),
        exp.TimeAdd: date_add_interval_sql("TIME", "ADD"),
        exp.TimeFromParts: rename_func("TIME"),
        exp.TimestampFromParts: rename_func("DATETIME"),
        exp.TimeSub: date_add_interval_sql("TIME", "SUB"),
        exp.TimestampAdd: date_add_interval_sql("TIMESTAMP", "ADD"),
        exp.TimestampDiff: lambda self, e: self.func(
            "TIMESTAMP_DIFF", e.this, e.expression, e.unit
        ),
        exp.TimestampSub: date_add_interval_sql("TIMESTAMP", "SUB"),
        exp.TimeStrToTime: timestrtotime_sql,
        exp.Transaction: lambda *_: "BEGIN TRANSACTION",
        exp.TsOrDsAdd: _ts_or_ds_add_sql,
        exp.TsOrDsDiff: _ts_or_ds_diff_sql,
        exp.TsOrDsToTime: rename_func("TIME"),
        exp.TsOrDsToDatetime: rename_func("DATETIME"),
        exp.TsOrDsToTimestamp: rename_func("TIMESTAMP"),
        exp.Unhex: rename_func("FROM_HEX"),
        exp.UnixDate: rename_func("UNIX_DATE"),
        exp.UnixToTime: _unix_to_time_sql,
        exp.Uuid: lambda *_: "GENERATE_UUID()",
        exp.Values: _derived_table_values_to_unnest,
        exp.VariancePop: rename_func("VAR_POP"),
        exp.WeekOfYear: _extract_part("ISOWEEK"),
        exp.Year: _extract_part("YEAR"),
        exp.SafeDivide: rename_func("SAFE_DIVIDE"),
    }

    SUPPORTED_JSON_PATH_PARTS = {
        exp.JSONPathKey,
        exp.JSONPathRoot,
        exp.JSONPathSubscript,
    }

    TYPE_MAPPING = {
        **generator.Generator.TYPE_MAPPING,
        exp.DType.BIGDECIMAL: "BIGNUMERIC",
        exp.DType.BIGINT: "INT64",
        exp.DType.BINARY: "BYTES",
        exp.DType.BLOB: "BYTES",
        exp.DType.BOOLEAN: "BOOL",
        exp.DType.CHAR: "STRING",
        exp.DType.DECIMAL: "NUMERIC",
        exp.DType.DOUBLE: "FLOAT64",
        exp.DType.FLOAT: "FLOAT64",
        exp.DType.INT: "INT64",
        exp.DType.NCHAR: "STRING",
        exp.DType.NVARCHAR: "STRING",
        exp.DType.SMALLINT: "INT64",
        exp.DType.TEXT: "STRING",
        exp.DType.TIMESTAMP: "DATETIME",
        exp.DType.TIMESTAMPNTZ: "DATETIME",
        exp.DType.TIMESTAMPTZ: "TIMESTAMP",
        exp.DType.TIMESTAMPLTZ: "TIMESTAMP",
        exp.DType.TINYINT: "INT64",
        exp.DType.ROWVERSION: "BYTES",
        exp.DType.UUID: "STRING",
        exp.DType.VARBINARY: "BYTES",
        exp.DType.VARCHAR: "STRING",
        exp.DType.VARIANT: "ANY TYPE",
    }

    PROPERTIES_LOCATION = {
        **generator.Generator.PROPERTIES_LOCATION,
        exp.PartitionedByProperty: exp.Properties.Location.POST_SCHEMA,
        exp.VolatileProperty: exp.Properties.Location.UNSUPPORTED,
    }

    # WINDOW comes after QUALIFY
    # https://cloud.google.com/bigquery/docs/reference/standard-sql/query-syntax#window_clause
    # BigQuery requires QUALIFY before WINDOW
    AFTER_HAVING_MODIFIER_TRANSFORMS = {
        "qualify": generator.AFTER_HAVING_MODIFIER_TRANSFORMS["qualify"],
        "windows": generator.AFTER_HAVING_MODIFIER_TRANSFORMS["windows"],
    }

    # from: https://cloud.google.com/bigquery/docs/reference/standard-sql/lexical#reserved_keywords
    RESERVED_KEYWORDS = {
        "all",
        "and",
        "any",
        "array",
        "as",
        "asc",
        "assert_rows_modified",
        "at",
        "between",
        "by",
        "case",
        "cast",
        "collate",
        "contains",
        "create",
        "cross",
        "cube",
        "current",
        "default",
        "define",
        "desc",
        "distinct",
        "else",
        "end",
        "enum",
        "escape",
        "except",
        "exclude",
        "exists",
        "extract",
        "false",
        "fetch",
        "following",
        "for",
        "from",
        "full",
        "group",
        "grouping",
        "groups",
        "hash",
        "having",
        "if",
        "ignore",
        "in",
        "inner",
        "intersect",
        "interval",
        "into",
        "is",
        "join",
        "lateral",
        "left",
        "like",
        "limit",
        "lookup",
        "merge",
        "natural",
        "new",
        "no",
        "not",
        "null",
        "nulls",
        "of",
        "on",
        "or",
        "order",
        "outer",
        "over",
        "partition",
        "preceding",
        "proto",
        "qualify",
        "range",
        "recursive",
        "respect",
        "right",
        "rollup",
        "rows",
        "select",
        "set",
        "some",
        "struct",
        "tablesample",
        "then",
        "to",
        "treat",
        "true",
        "unbounded",
        "union",
        "unnest",
        "using",
        "when",
        "where",
        "window",
        "with",
        "within",
    }

    def __init__(
        self,
        pretty: bool | int | None = None,
        identify: str | bool = False,
        normalize: bool = False,
        pad: int = 2,
        indent: int = 2,
        normalize_functions: str | bool | None = None,
        unsupported_level: ErrorLevel = ErrorLevel.WARN,
        max_unsupported: int = 3,
        leading_comma: bool = False,
        max_text_width: int = 80,
        comments: bool = True,
        dialect: DialectType = None,
    ) -> None:
        super().__init__(
            pretty=pretty,
            identify=identify,
            normalize=normalize,
            pad=pad,
            indent=indent,
            normalize_functions=normalize_functions,
            unsupported_level=unsupported_level,
            max_unsupported=max_unsupported,
            leading_comma=leading_comma,
            max_text_width=max_text_width,
            comments=comments,
            dialect=dialect,
        )

        self._escaped_identifier_end = r"\`"

        # Escape existing backslashes before introducing new escape sequences.
        self._identifier_escaped_sequences = {
            **self._identifier_escaped_sequences,
            **self.dialect.ESCAPED_SEQUENCES,
        }

    def frombase_sql(self, expression: exp.FromBase) -> str:
        # Hex is the only base BigQuery can cast from, and the sign goes before the prefix, e.g. -0xff
        if not expression.this:
            return self.function_fallback_sql(expression)
        if not expression.expression or expression.expression.name != "16":
            self.unsupported("FROM_BASE is only supported for base 16")
            return self.function_fallback_sql(expression)

        prefixed = exp.func(
            "REGEXP_REPLACE",
            expression.this,
            exp.Literal.string("^([+-]?)"),
            exp.Literal.string("\\10x"),
            copy=False,
        )
        return self.sql(exp.cast(prefixed, exp.DType.BIGINT, copy=False))

    def approxquantile_sql(self, expression: exp.ApproxQuantile) -> str:
        node: exp.Expr = expression
        while node.parent and not isinstance(node.parent, (exp.Window, exp.AggFunc, exp.Select)):
            node = node.parent
        if isinstance(node.parent, exp.Window) and node.arg_key == "this":
            self.unsupported("APPROX_QUANTILES does not support window functions")
            return self.function_fallback_sql(expression)

        # The k/n quantile is APPROX_QUANTILES(x, n)[k], e.g. 0.95 -> n = 20, k = 19. n is at most
        # 100,000, so the quantile has at most 5 decimal places, and Decimal comparisons are exact
        quantile = expression.args.get("quantile")
        weight = expression.args.get("weight")
        value = Decimal(quantile.to_py()) if quantile and quantile.is_number else None
        if (
            value is None
            or not 0 <= value <= 1
            or round(value, 5) != value
            or (weight and (not weight.is_number or weight.to_py() != 1))
        ):
            self.unsupported("APPROX_QUANTILE needs a literal quantile and no weight")
            return self.function_fallback_sql(expression)

        fraction = Fraction(value)
        quantiles = exp.func("APPROX_QUANTILES", expression.this, fraction.denominator, copy=False)
        return self.sql(quantiles[fraction.numerator])

    def weekstart_sql(self, expression: exp.WeekStart) -> str:
        if expression.name.upper() == "SUNDAY":
            # BigQuery specific optimization since WEEK(SUNDAY) == WEEK
            return "WEEK"

        return self.func("WEEK", expression.this)

    def dateadd_sql(self, expression: exp.DateAdd | exp.DateSub) -> str:
        kind = "SUB" if isinstance(expression, exp.DateSub) else "ADD"
        this = expression.this
        if expression.text("unit") in ("WEEK", "MONTH", "QUARTER", "YEAR"):
            node = this
            while isinstance(node, FIRST_ARG_TYPED):
                node = node.this
            # TIME_STR_TO_TIME is written as CAST(x AS DATETIME) without a zone, whatever its type
            if node and (
                node.args.get("zone")
                if isinstance(node, exp.TimeStrToTime)
                else isinstance(node, TIMESTAMP_TYPED) or node.is_type(exp.DType.TIMESTAMPTZ)
            ):
                # TIMESTAMP arithmetic only takes units up to DAY, so use the UTC DATETIME instead
                shifted = (exp.DatetimeSub if kind == "SUB" else exp.DatetimeAdd)(
                    this=exp.TsOrDsToDatetime(this=this),
                    expression=expression.expression,
                    unit=expression.unit,
                )
                return self.func("TIMESTAMP", shifted)

        return date_add_interval_sql("DATE", kind)(self, expression)

    def datesub_sql(self, expression: exp.DateSub) -> str:
        return self.dateadd_sql(expression)

    def _trunc_unit_sql(
        self, expression: exp.DateTrunc | exp.TimestampTrunc | exp.DatetimeTrunc | exp.LastDay
    ) -> str:
        unit = expression.args.get("unit")
        if isinstance(unit, (exp.Literal, exp.Var)) and unit.name.upper() == "WEEK":
            # Bare WEEK comes from Monday-default dialects; BigQuery bare WEEK is Sunday
            return "WEEK(MONDAY)"
        return unit.name if unit and unit.is_string else self.sql(unit)

    def lastday_sql(self, expression: exp.LastDay) -> str:
        unit = expression.args.get("unit")
        if not unit:
            return self.func("LAST_DAY", expression.this)
        return self.func("LAST_DAY", expression.this, self._trunc_unit_sql(expression))

    def datetrunc_sql(self, expression: exp.DateTrunc) -> str:
        self._warn_unsupported_arg(expression, "century_from_zero")
        unit = expression.args.get("unit")
        if unit and unit.is_string and unit.name.upper() in ("WEEK_OF_MONTH", "WEEK_OF_YEAR"):
            self.unsupported(f"Unexpected interval unit: {unit.name}")
        return self.func(
            "DATE_TRUNC",
            expression.this,
            self._trunc_unit_sql(expression),
            expression.args.get("zone"),
        )

    def datetimetrunc_sql(self, expression: exp.DatetimeTrunc) -> str:
        return self.func(
            "DATETIME_TRUNC",
            expression.this,
            self._trunc_unit_sql(expression),
            expression.args.get("zone"),
        )

    def timestamptrunc_sql(self, expression: exp.TimestampTrunc) -> str:
        self._warn_unsupported_arg(expression, "century_from_zero")
        zone = expression.args.get("zone")
        this = expression.this
        func = "TIMESTAMP_TRUNC"
        if not zone and this:
            if this.is_type(exp.DType.DATE):
                func = "DATE_TRUNC"
            elif this.is_type(exp.DType.TIMESTAMP, exp.DType.TIMESTAMPNTZ, exp.DType.DATETIME):
                func = "DATETIME_TRUNC"
        return self.func(func, this, self._trunc_unit_sql(expression), zone)

    def mod_sql(self, expression: exp.Mod) -> str:
        this = expression.this
        expr = expression.expression
        if expr is not None and not self.dialect.SAFE_DIVISION and expression.args.get("safe"):
            expr = exp.Nullif(this=expr.copy(), expression=exp.Literal.number(0))
        return self.func(
            "MOD",
            (this.unnest() or this) if isinstance(this, exp.Paren) else this,
            (expr.unnest() or expr) if isinstance(expr, exp.Paren) else expr,
        )

    def column_parts(self, expression: exp.Column) -> str:
        if expression.meta_get("quoted_column"):
            # If a column reference is of the form `dataset.table`.name, we need
            # to preserve the quoted table path, otherwise the reference breaks
            table_parts = ".".join(p.name for p in expression.parts[:-1])
            table_path = self.sql(exp.Identifier(this=table_parts, quoted=True))
            return f"{table_path}.{self.sql(expression, 'this')}"

        return super().column_parts(expression)

    def table_parts(self, expression: exp.Table) -> str:
        # Depending on the context, `x.y` may not resolve to the same data source as `x`.`y`, so
        # we need to make sure the correct quoting is used in each case.
        #
        # For example, if there is a CTE x that clashes with a schema name, then the former will
        # return the table y in that schema, whereas the latter will return the CTE's y column:
        #
        # - WITH x AS (SELECT [1, 2] AS y) SELECT * FROM x, `x.y`   -> cross join
        # - WITH x AS (SELECT [1, 2] AS y) SELECT * FROM x, `x`.`y` -> implicit unnest
        if expression.meta_get("quoted_table"):
            table_parts = ".".join(p.name for p in expression.parts)
            return self.sql(exp.Identifier(this=table_parts, quoted=True))

        return super().table_parts(expression)

    def timetostr_sql(self, expression: exp.TimeToStr) -> str:
        this = expression.this
        unwrapped = this.unnest() if this else None
        if isinstance(this, exp.TsOrDsToDatetime):
            func_name = "FORMAT_DATETIME"
        elif isinstance(this, exp.TsOrDsToTimestamp):
            func_name = "FORMAT_TIMESTAMP"
        elif isinstance(this, exp.TsOrDsToTime):
            func_name = "FORMAT_TIME"
        elif isinstance(this, exp.TsOrDsToDate):
            func_name = "FORMAT_DATE"
        elif (
            this and this.is_type(exp.DType.DATETIME, exp.DType.TIMESTAMP, exp.DType.TIMESTAMPNTZ)
        ) or (
            unwrapped
            and unwrapped.is_type(exp.DType.DATETIME, exp.DType.TIMESTAMP, exp.DType.TIMESTAMPNTZ)
        ):
            func_name = "FORMAT_DATETIME"
        elif (this and this.is_type(exp.DType.TIMESTAMPTZ, exp.DType.TIMESTAMPLTZ)) or (
            unwrapped and unwrapped.is_type(exp.DType.TIMESTAMPTZ, exp.DType.TIMESTAMPLTZ)
        ):
            func_name = "FORMAT_TIMESTAMP"
        elif (this and this.is_type(exp.DType.TIME, exp.DType.TIMETZ)) or (
            unwrapped and unwrapped.is_type(exp.DType.TIME, exp.DType.TIMETZ)
        ):
            func_name = "FORMAT_TIME"
        else:
            func_name = "FORMAT_DATE"

        time_expr = this if isinstance(this, self.TS_OR_DS_TYPES) else expression
        return self.func(
            func_name, self.format_time(expression), time_expr.this, expression.args.get("zone")
        )

    def eq_sql(self, expression: exp.EQ) -> str:
        # Operands of = cannot be NULL in BigQuery
        if isinstance(expression.left, exp.Null) or isinstance(expression.right, exp.Null):
            if not isinstance(expression.parent, exp.Update):
                return "NULL"

        return self.binary(expression, "=")

    def escape_sql(self, expression: exp.Escape) -> str:
        # BigQuery's LIKE has no ESCAPE clause and always escapes with a backslash, so a literal
        # pattern is rewritten to backslash escapes. UPPER/LOWER around it can't change a
        # caseless escape character, e.g. ^, so those patterns are rewritten too.
        if not expression.this or not expression.expression:
            return super().escape_sql(expression)

        like, char = expression.this.copy(), expression.expression.name
        pattern = like.expression
        if isinstance(pattern, (exp.Upper, exp.Lower)) and char.upper() == char.lower():
            pattern = pattern.this
        e = re.escape(char)
        if not (
            isinstance(like, exp.Like)
            and expression.expression.is_string
            and len(char) == 1
            and pattern
            and pattern.is_string
            and re.fullmatch(f"(?:[^{e}]|{e}[%_{e}])*", pattern.name)
        ):
            return super().escape_sql(expression)

        # Escaped %, _ and backslash, and unescaped backslash, get a backslash
        pattern.set(
            "this",
            re.sub(
                f"{e}[%_{e}]|\\\\",
                lambda m: "\\" * (m[0][-1] in "%_\\") + m[0][-1],
                pattern.name,
            ),
        )
        return self.sql(like)

    def _native_dayofweek_sql(self, expression: exp.DayOfWeek) -> str:
        return self.sql(
            exp.Extract(
                this=exp.var("DAYOFWEEK"),
                expression=expression.this.copy() if expression.this else None,
            )
        )

    def dayofweekiso_sql(self, expression: exp.DayOfWeekIso) -> str:
        # DAYOFWEEK is Sunday=1..Saturday=7; ISO is Monday=1..Sunday=7 (or 0..6 if zero_based)
        if not expression.this:
            return self.func("DAYOFWEEK_ISO")
        template_sql = (
            "MOD(EXTRACT(DAYOFWEEK FROM :this) + 5, 7)"
            if expression.args.get("zero_based")
            else "(MOD(EXTRACT(DAYOFWEEK FROM :this) + 5, 7) + 1)"
        )
        template: exp.Expr = exp.maybe_parse(template_sql)
        return self.sql(exp.replace_placeholders(template, this=expression.this.copy()))

    def fromtimezone_sql(self, expression: exp.FromTimeZone) -> str:
        this = expression.this
        zone = expression.args.get("zone")
        if this is not None:
            inner = this.unnest() or this
            if inner.is_type(exp.DType.TIMESTAMPTZ, exp.DType.TIMESTAMPLTZ) or isinstance(
                inner, exp.CurrentTimestamp
            ):
                this = exp.cast(this.copy(), exp.DType.DATETIME)
        return self.func(
            "DATETIME",
            self.func("TIMESTAMP", this, zone),
            exp.Literal.string("UTC"),
        )

    def converttimezone_sql(self, expression: exp.ConvertTimezone) -> str:
        source_tz = expression.args.get("source_tz")
        target_tz = expression.args.get("target_tz")
        timestamp = expression.args.get("timestamp")
        if timestamp is None or target_tz is None:
            return super().converttimezone_sql(expression)

        inner = timestamp.unnest() or timestamp
        if source_tz is not None:
            if inner.is_type(exp.DType.TIMESTAMPTZ, exp.DType.TIMESTAMPLTZ) or isinstance(
                inner, exp.CurrentTimestamp
            ):
                timestamp = exp.cast(timestamp.copy(), exp.DType.DATETIME)
            return self.func(
                "DATETIME",
                self.func("TIMESTAMP", timestamp, source_tz),
                target_tz,
            )

        if (
            inner.is_string
            or inner.is_type(
                exp.DType.TIMESTAMP,
                exp.DType.TIMESTAMPNTZ,
                exp.DType.DATETIME,
                exp.DType.DATE,
                *exp.DataType.TEXT_TYPES,
            )
            or isinstance(inner, (exp.CurrentDate, exp.CurrentDatetime))
        ):
            timestamp = exp.cast(timestamp.copy(), exp.DType.TIMESTAMPTZ)
        return self.func("DATETIME", timestamp, target_tz)

    def attimezone_sql(self, expression: exp.AtTimeZone) -> str:
        parent = expression.parent

        # BigQuery allows CAST(.. AS {STRING|TIMESTAMP} [FORMAT <fmt> [AT TIME ZONE <tz>]]).
        # Only the TIMESTAMP one should use the below conversion, when AT TIME ZONE is included.
        if not isinstance(parent, exp.Cast) or not parent.is_type("text"):
            this = expression.this
            inner: exp.Expr | None = this
            while isinstance(inner, exp.Paren):
                inner = inner.this
            is_current_ts = isinstance(inner, (exp.CurrentTimestamp, exp.CurrentTimestampLTZ))
            if this is not None and expression.args.get("session_zone"):
                # DATETIME(<ts>, <zone>) only accepts a TIMESTAMP and BigQuery reads a DATETIME
                # cast to TIMESTAMP as UTC, so this assumes the source session time zone is UTC
                if not is_current_ts and (
                    inner is None
                    or not inner.is_type(exp.DType.TIMESTAMPTZ, exp.DType.TIMESTAMPLTZ)
                ):
                    this = exp.cast(this.copy(), exp.DType.TIMESTAMPTZ)
            elif (
                inner is not None
                and not is_current_ts
                and (
                    inner.is_type(
                        exp.DType.TIMESTAMP,
                        exp.DType.TIMESTAMPNTZ,
                        exp.DType.DATETIME,
                        exp.DType.DATE,
                    )
                    or isinstance(inner, (exp.CurrentDate, exp.CurrentDatetime, exp.Localtimestamp))
                )
            ):
                if isinstance(inner, exp.AtTimeZone):
                    this = exp.cast(this.copy(), exp.DType.DATETIME)
                return self.func("TIMESTAMP", this, expression.args.get("zone"))

            return self.func("TIMESTAMP", self.func("DATETIME", this, expression.args.get("zone")))

        return super().attimezone_sql(expression)

    def trycast_sql(self, expression: exp.TryCast) -> str:
        return self.cast_sql(expression, safe_prefix="SAFE_")

    def bracket_sql(self, expression: exp.Bracket) -> str:
        this = expression.this
        expressions = expression.expressions

        if len(expressions) == 1 and this and this.is_type(exp.DType.STRUCT):
            arg = expressions[0]
            if arg.type is None:
                from sqlglot.optimizer.annotate_types import annotate_types

                arg = annotate_types(arg, dialect=self.dialect)

            if arg.type and arg.type.this in exp.DataType.TEXT_TYPES:
                # BQ doesn't support bracket syntax with string values for structs
                return f"{self.sql(this)}.{arg.name}"

        offset = expression.args.get("offset")
        bracket_expressions = (
            self.bracket_offset_expressions(expression)
            if offset is None
            else expression.expressions
        )
        expressions_sql = (
            self.expressions(expression, flat=True)
            if bracket_expressions is expression.expressions
            else ", ".join(self.sql(e) for e in bracket_expressions)
        )

        if offset == 0:
            expressions_sql = f"OFFSET({expressions_sql})"
        elif offset == 1:
            expressions_sql = f"ORDINAL({expressions_sql})"
        elif offset is not None:
            self.unsupported(f"Unsupported array offset: {offset}")

        if expression.args.get("safe"):
            expressions_sql = f"SAFE_{expressions_sql}"

        return f"{self.sql(this)}[{expressions_sql}]"

    def in_unnest_op(self, expression: exp.Unnest) -> str:
        return self.sql(expression)

    def version_sql(self, expression: exp.Version) -> str:
        if expression.name == "TIMESTAMP":
            copied = expression.copy()
            copied.parent = expression.parent
            copied.set("this", "SYSTEM_TIME")
            expression = copied
        return super().version_sql(expression)

    def contains_sql(self, expression: exp.Contains) -> str:
        this = expression.this
        expr = expression.expression

        if isinstance(this, exp.Lower) and isinstance(expr, exp.Lower):
            this = this.this
            expr = expr.this

        return self.func("CONTAINS_SUBSTR", this, expr, expression.args.get("json_scope"))

    def parsejson_sql(self, expression: exp.ParseJSON) -> str:
        if expression.args.get("is_literal") is True:
            return f"JSON {self.sql(expression, 'this')}"
        if expression.args.get("safe") is True and not isinstance(expression.parent, exp.SafeFunc):
            return self.sql(
                exp.SafeFunc(
                    this=exp.ParseJSON(
                        this=expression.this.copy() if expression.this else None,
                        expression=expression.expression.copy() if expression.expression else None,
                    )
                )
            )
        return super().parsejson_sql(expression)

    def float64_sql(self, expression: exp.Float64) -> str:
        return self.function_fallback_sql(expression)

    @unsupported_args("expression")
    def jsontype_sql(self, expression: exp.JSONType) -> str:
        return self.func("JSON_TYPE", expression.this)

    def typeof_sql(self, expression: exp.Typeof) -> str:
        if expression.args.get("variant") is True and is_json_expr(
            expression.this, include_variant=True
        ):
            return self.func("JSON_TYPE", expression.this)
        return self.function_fallback_sql(expression)

    def cast_sql(self, expression: exp.Cast, safe_prefix: str | None = None) -> str:
        this = expression.this

        # This ensures that inline type-annotated ARRAY literals like ARRAY<INT64>[1, 2, 3]
        # are roundtripped unaffected. The inner check excludes ARRAY(SELECT ...) expressions,
        # because they aren't literals and so the above syntax is invalid BigQuery.
        if isinstance(this, exp.Array):
            elem = seq_get(this.expressions, 0)
            if not (elem and elem.find(exp.Query)):
                return f"{self.sql(expression, 'to')}{self.sql(this)}"

        return super().cast_sql(expression, safe_prefix=safe_prefix)

    def ordered_sql(self, expression: exp.Ordered) -> str:
        order = expression.parent
        window = order.parent if isinstance(order, exp.Order) else None
        if not isinstance(window, exp.Window) or not _nondefault_null_order(expression):
            return super().ordered_sql(expression)

        # A WINDOW definition can be used with different functions and frames.
        if isinstance(window.this, exp.Identifier):
            return super().ordered_sql(expression.copy())

        spec = window.args.get("spec")
        if not _is_value_window(window) or (spec and spec.text("kind").upper() != "RANGE"):
            return super().ordered_sql(expression)

        key = expression.this
        needs_null_key = key not in (window.args.get("partition_by") or [])
        if spec and any(isinstance(spec.args.get(bound), exp.Expr) for bound in ("start", "end")):
            # An offset RANGE allows only one key. With finite bounds, NULL keys can
            # only frame other NULLs, so their position relative to non-NULLs is immaterial.
            if needs_null_key and any(
                spec.text(bound).upper() == "UNBOUNDED" for bound in ("start", "end")
            ):
                return super().ordered_sql(expression)
            needs_null_key = False

        desc = expression.args.get("desc")
        expression = expression.copy()
        expression.set("nulls_first", not desc)
        sql = super().ordered_sql(expression)
        if not needs_null_key or not key:
            return sql

        if isinstance(key, (exp.Not, exp.Predicate)):
            key = exp.paren(key)
        is_null = key.is_(exp.null())
        return f"{self.sql(is_null)}{' DESC' if desc else ''}, {sql}"

    def clusterproperty_sql(self, expression: exp.ClusterProperty) -> str:
        if expression.this:
            self.unsupported(f"Unsupported CLUSTER BY {self.sql(expression, 'this')}")
            return ""
        return self.op_expressions("CLUSTER BY", expression)

    def arrayslice_sql(self, expression: exp.ArraySlice) -> str:
        start = expression.args.get("start")
        end = expression.args.get("end")
        if (
            expression.this is not None
            and start is not None
            and end is not None
            and expression.args.get("step") is None
        ):
            zero_based = bool(expression.args.get("zero_based"))
            is_length = expression.args.get("is_length")

            if zero_based and is_length is False and not expression.args.get("inclusive_end"):
                # Snowflake's 'to' bound is exclusive, whereas BigQuery's end offset is inclusive.
                # Guard end = 0 so it stays empty rather than becoming -1 (full slice to end).
                empty_start: exp.Expr = (
                    exp.Literal.number(1)
                    if start.is_int
                    else exp.case().when(start.copy().is_(exp.null()), exp.null()).else_(1)
                )
                if end.is_int:
                    end_val = int(end.to_py())
                    if end_val == 0:
                        return self.func(
                            "ARRAY_SLICE", expression.this, empty_start, exp.Literal.number(0)
                        )
                    return self.func(
                        "ARRAY_SLICE", expression.this, start, exp.Literal.number(end_val - 1)
                    )
                empty_slice = exp.ArraySlice(
                    this=expression.this.copy(), start=empty_start, end=exp.Literal.number(0)
                )
                shifted_slice = exp.ArraySlice(
                    this=expression.this.copy(), start=start.copy(), end=end.copy() - 1
                )
                case: exp.Expr = exp.case().when(end.copy().eq(0), empty_slice).else_(shifted_slice)
                if (
                    isinstance(expression.parent, (exp.Dot, exp.Bracket))
                    and expression.parent.this is expression
                ):
                    case = exp.paren(case, copy=False)
                return self.sql(case)

            if not zero_based and is_length is True and start.is_int and end.is_int:
                # 1-based start + length (Spark / Presto / ClickHouse) -> 0-based inclusive end.
                start_val = int(start.to_py())
                len_val = int(end.to_py())
                if start_val >= 1 and len_val >= 0:
                    if len_val == 0:
                        return self.func(
                            "ARRAY_SLICE",
                            expression.this,
                            exp.Literal.number(1),
                            exp.Literal.number(0),
                        )
                    return self.func(
                        "ARRAY_SLICE",
                        expression.this,
                        exp.Literal.number(start_val - 1),
                        exp.Literal.number(start_val + len_val - 2),
                    )

            if not zero_based and is_length is False:
                # 1-based inclusive bounds (DuckDB) -> 0-based inclusive bounds.
                # Guard end = 0 so it stays empty rather than becoming 0 (first element) or -1 (last).
                start_bq: exp.Expr = (
                    exp.Literal.number(
                        int(start.to_py()) - 1 if int(start.to_py()) > 0 else int(start.to_py())
                    )
                    if start.is_int
                    else exp.case().when(start.copy() > 0, start.copy() - 1).else_(start.copy())
                )
                empty_start = (
                    exp.Literal.number(1)
                    if start.is_int
                    else exp.case().when(start.copy().is_(exp.null()), exp.null()).else_(1)
                )
                if end.is_int:
                    end_val = int(end.to_py())
                    if end_val == 0:
                        return self.func(
                            "ARRAY_SLICE", expression.this, empty_start, exp.Literal.number(0)
                        )
                    return self.func(
                        "ARRAY_SLICE",
                        expression.this,
                        start_bq,
                        exp.Literal.number(end_val - 1 if end_val > 0 else end_val),
                    )
                end_bq = exp.case().when(end.copy() > 0, end.copy() - 1).else_(end.copy())
                empty_slice = exp.ArraySlice(
                    this=expression.this.copy(), start=empty_start, end=exp.Literal.number(0)
                )
                shifted_slice = exp.ArraySlice(
                    this=expression.this.copy(), start=start_bq, end=end_bq
                )
                case = exp.case().when(end.copy().eq(0), empty_slice).else_(shifted_slice)
                if (
                    isinstance(expression.parent, (exp.Dot, exp.Bracket))
                    and expression.parent.this is expression
                ):
                    case = exp.paren(case, copy=False)
                return self.sql(case)

        return self.function_fallback_sql(expression)

    def unixtostr_sql(self, expression: exp.UnixToStr) -> str:
        if not expression.this:
            return self.function_fallback_sql(expression)
        return self.func(
            "FORMAT_TIMESTAMP",
            self.format_time(expression) or self.dialect.TIME_FORMAT,
            exp.UnixToTime(this=expression.this.copy()),
        )

    def timestrtounix_sql(self, expression: exp.TimeStrToUnix) -> str:
        this = expression.this
        if not this:
            return self.function_fallback_sql(expression)
        if self._is_temporal_expr(this, (exp.DType.TIMESTAMPTZ, exp.DType.TIMESTAMPLTZ)):
            return self.func("UNIX_SECONDS", this)
        return self.func("UNIX_SECONDS", exp.cast(this, exp.DType.TIMESTAMPTZ, copy=True))

    def strtounix_sql(self, expression: exp.StrToUnix) -> str:
        this = expression.this
        if not this:
            return self.func("UNIX_SECONDS", exp.CurrentTimestamp())
        if self._is_temporal_expr(this, (exp.DType.TIMESTAMPTZ, exp.DType.TIMESTAMPLTZ)):
            return self.func("UNIX_SECONDS", this)
        if self._is_temporal_expr(this):
            return self.func("UNIX_SECONDS", exp.cast(this, exp.DType.TIMESTAMPTZ, copy=True))
        fmt = self.format_time(expression)
        if not fmt:
            return self.func("UNIX_SECONDS", exp.cast(this, exp.DType.TIMESTAMPTZ, copy=True))
        return self.func("UNIX_SECONDS", self.func("PARSE_TIMESTAMP", fmt, this))

    def regexpextract_sql(self, expression: exp.RegexpExtract) -> str:
        this = expression.this
        pattern = expression.expression
        if not this or not pattern:
            return self.func("REGEXP_EXTRACT", this, pattern)

        position = expression.args.get("position")
        occurrence = expression.args.get("occurrence")
        params = expression.args.get("parameters")
        group = expression.args.get("group")

        unwrapped_pattern = pattern
        while isinstance(unwrapped_pattern, exp.Paren):
            unwrapped_pattern = unwrapped_pattern.this
        count_target = (
            exp.Literal.string(unwrapped_pattern.name)
            if isinstance(unwrapped_pattern, exp.ByteString)
            else unwrapped_pattern
        )
        capture_count = regexp_capture_group_count(count_target)

        unwrapped_params = params
        while isinstance(unwrapped_params, exp.Paren):
            unwrapped_params = unwrapped_params.this

        if unwrapped_params and unwrapped_params.is_string:
            if "e" in unwrapped_params.name and group is None:
                group = exp.Literal.number(0 if capture_count == 0 else 1)

            unsupported_flags = [ch for ch in unwrapped_params.name if ch not in ("c", "e", "g")]
            if unsupported_flags:
                self.unsupported(
                    f"Regexp flags {sorted(set(unsupported_flags))} are not supported in BigQuery REGEXP_EXTRACT."
                )
        elif params is not None:
            self.unsupported("BigQuery REGEXP_EXTRACT does not support a parameters argument.")

        unwrapped_group = group
        while isinstance(unwrapped_group, exp.Paren):
            unwrapped_group = unwrapped_group.this

        if unwrapped_group is not None and not unwrapped_group.is_int:
            self.unsupported(
                "BigQuery REGEXP_EXTRACT does not support a dynamic capture group argument."
            )
        else:
            group_val = unwrapped_group.to_py() if unwrapped_group is not None else 0
            if group_val not in (0, 1):
                self.unsupported("BigQuery REGEXP_EXTRACT only supports capture group 0 or 1.")
            elif capture_count is not None and capture_count > 1:
                self.unsupported(
                    "BigQuery REGEXP_EXTRACT does not support patterns with more than 1 capturing group."
                )
            elif group_val == 0 and capture_count == 1:
                self.unsupported(
                    "BigQuery REGEXP_EXTRACT extracts the capturing group rather than group 0 when the pattern contains a capturing group."
                )
            elif group_val == 1 and capture_count == 0:
                self.unsupported(
                    "BigQuery REGEXP_EXTRACT requires a capturing group in the pattern to extract group 1."
                )

        args: list[exp.Expr | None] = [this, pattern]
        if occurrence is not None:
            args.extend([position if position is not None else exp.Literal.number(1), occurrence])
        elif position is not None:
            args.append(position)

        return self.func("REGEXP_EXTRACT", *args)

    def splitpart_sql(self, expression: exp.SplitPart) -> str:
        this = expression.this
        delimiter = expression.args.get("delimiter")
        part_index = expression.args.get("part_index")
        if this is None or delimiter is None or part_index is None:
            return self.function_fallback_sql(expression)

        zero_as_one = bool(expression.args.get("part_index_zero_as_one"))
        empty_whole = bool(expression.args.get("empty_delimiter_returns_whole"))

        unwrapped_this: exp.Expr | None = this
        while isinstance(unwrapped_this, exp.Paren):
            unwrapped_this = unwrapped_this.this
        this_is_str = unwrapped_this is not None and unwrapped_this.is_string

        unwrapped_delim: exp.Expr | None = delimiter
        while isinstance(unwrapped_delim, exp.Paren):
            unwrapped_delim = unwrapped_delim.this
        delim_str = (
            unwrapped_delim.name
            if unwrapped_delim is not None and unwrapped_delim.is_string
            else None
        )

        idx_val: int | None = None
        sign = 1
        cur: exp.Expr | None = part_index
        while True:
            if isinstance(cur, exp.Paren):
                cur = cur.this
            elif isinstance(cur, exp.Neg):
                sign = -sign
                cur = cur.this
            else:
                break
        if cur is not None and cur.is_int:
            idx_val = sign * int(cur.to_py())

        if zero_as_one and idx_val == 0:
            idx_val = 1

        null_checks: list[exp.Expr] = []
        if not this_is_str:
            null_checks.append(this.copy().is_(exp.null()))
        if delim_str is None:
            null_checks.append(delimiter.copy().is_(exp.null()))
        if idx_val is None:
            null_checks.append(part_index.copy().is_(exp.null()))

        def _wrap_null(result_expr: exp.Expr) -> str:
            if not null_checks:
                return self.sql(result_expr)
            return self.sql(exp.case().when(exp.or_(*null_checks), exp.null()).else_(result_expr))

        # Literal part_index = 0 without part_index_zero_as_one -> always '' (unless NULL)
        if idx_val == 0:
            return _wrap_null(exp.Literal.string(""))

        # Literal empty delimiter with empty_delimiter_returns_whole=True
        if empty_whole and delim_str == "":
            if idx_val is not None:
                return _wrap_null(this.copy() if idx_val in (1, -1) else exp.Literal.string(""))
            adj_idx = (
                exp.If(
                    this=part_index.copy().eq(0),
                    true=exp.Literal.number(1),
                    false=part_index.copy(),
                )
                if zero_as_one
                else part_index.copy()
            )
            empty_case = (
                exp.case()
                .when(
                    exp.or_(
                        adj_idx.copy().eq(exp.Literal.number(1)),
                        adj_idx.copy().eq(exp.Literal.number(-1)),
                    ),
                    this.copy(),
                )
                .else_(exp.Literal.string(""))
            )
            return _wrap_null(empty_case)

        def _split_expr() -> exp.Expr:
            return exp.Split(this=this.copy(), expression=delimiter.copy())

        def _pos_lookup(offset_expr: exp.Expr) -> exp.Expr:
            return exp.Coalesce(
                this=exp.Bracket(
                    this=_split_expr(),
                    expressions=[offset_expr],
                    offset=0,
                    safe=True,
                ),
                expressions=[exp.Literal.string("")],
            )

        def _neg_lookup(offset_expr: exp.Expr) -> exp.Expr:
            return exp.Coalesce(
                this=exp.Bracket(
                    this=exp.ArrayReverse(this=_split_expr()),
                    expressions=[offset_expr],
                    offset=0,
                    safe=True,
                ),
                expressions=[exp.Literal.string("")],
            )

        # Known non-empty delimiter or empty_whole=False with literal non-zero idx_val
        if idx_val is not None and not (empty_whole and delim_str is None):
            lookup = (
                _pos_lookup(exp.Literal.number(idx_val - 1))
                if idx_val > 0
                else _neg_lookup(exp.Literal.number(-idx_val - 1))
            )
            return _wrap_null(lookup)

        case_expr = exp.case()
        if null_checks:
            case_expr = case_expr.when(exp.or_(*null_checks), exp.null())

        if idx_val is not None:
            # Dynamic delimiter with empty_whole=True and known non-zero idx_val
            case_expr = case_expr.when(
                delimiter.copy().eq(exp.Literal.string("")),
                this.copy() if idx_val in (1, -1) else exp.Literal.string(""),
            )
            lookup = (
                _pos_lookup(exp.Literal.number(idx_val - 1))
                if idx_val > 0
                else _neg_lookup(exp.Literal.number(-idx_val - 1))
            )
            return self.sql(case_expr.else_(lookup))

        # Dynamic part_index
        eff_idx: exp.Expr = (
            exp.If(
                this=part_index.copy().eq(0), true=exp.Literal.number(1), false=part_index.copy()
            )
            if zero_as_one
            else part_index.copy()
        )
        if empty_whole and delim_str is None:
            empty_branch = (
                exp.case()
                .when(
                    exp.or_(
                        eff_idx.copy().eq(exp.Literal.number(1)),
                        eff_idx.copy().eq(exp.Literal.number(-1)),
                    ),
                    this.copy(),
                )
                .else_(exp.Literal.string(""))
            )
            case_expr = case_expr.when(delimiter.copy().eq(exp.Literal.string("")), empty_branch)

        if not zero_as_one:
            case_expr = case_expr.when(eff_idx.copy().eq(0), exp.Literal.string(""))

        neg_eff = (
            exp.Neg(this=exp.paren(eff_idx.copy(), copy=False))
            if isinstance(eff_idx, (exp.Binary, exp.Unary)) and not isinstance(eff_idx, exp.Paren)
            else exp.Neg(this=eff_idx.copy())
        )
        case_expr = case_expr.when(
            eff_idx.copy() > 0, _pos_lookup(eff_idx.copy() - exp.Literal.number(1))
        ).else_(_neg_lookup(neg_eff - exp.Literal.number(1)))
        return self.sql(case_expr)

    def round_sql(self, expression: exp.Round) -> str:
        this = expression.this
        if this is None:
            return self.function_fallback_sql(expression)

        truncate = expression.args.get("truncate")
        if truncate is None:
            return super().round_sql(expression)

        sign = 1
        cur: exp.Expr | None = truncate
        while True:
            if isinstance(cur, exp.Paren):
                cur = cur.this
            elif isinstance(cur, exp.Neg):
                sign = -sign
                cur = cur.this
            else:
                break

        trunc_out: exp.Expr | None = None
        if cur is not None and cur.is_string:
            mode = cur.name.upper()
            if mode in ("ROUND_HALF_AWAY_FROM_ZERO", "HALF_AWAY_FROM_ZERO"):
                trunc_out = exp.Literal.string("ROUND_HALF_AWAY_FROM_ZERO")
            elif mode in ("ROUND_HALF_EVEN", "HALF_TO_EVEN"):
                trunc_out = exp.Literal.string("ROUND_HALF_EVEN")
            else:
                self.unsupported(f"BigQuery ROUND does not support rounding mode {cur.name!r}.")
        elif cur is not None and cur.is_int and sign * int(cur.to_py()) == 0:
            trunc_out = None
        else:
            self.unsupported("BigQuery ROUND does not support this rounding or truncation mode.")

        decimals = expression.args.get("decimals")
        decimals_out = (
            decimals.copy()
            if decimals is not None
            else (exp.Literal.number(0) if trunc_out is not None else None)
        )
        return super().round_sql(
            exp.Round(
                this=this.copy(),
                decimals=decimals_out,
                truncate=trunc_out,
                negative_decimals_are_zero=expression.args.get("negative_decimals_are_zero"),
            )
        )

    def _fold_arrayagg_withingroup(
        self,
        expression: exp.WithinGroup,
        *,
        outer_null_wrapper: type[exp.IgnoreNulls] | type[exp.RespectNulls] | None = None,
    ) -> exp.Expr | None:
        func = expression.this
        null_wrapper: type[exp.IgnoreNulls] | type[exp.RespectNulls] | None = outer_null_wrapper
        array_agg: exp.ArrayAgg | None = None
        if isinstance(func, exp.ArrayAgg):
            array_agg = func
        elif isinstance(func, (exp.IgnoreNulls, exp.RespectNulls)) and isinstance(
            func.this, exp.ArrayAgg
        ):
            array_agg = func.this
            if null_wrapper is None:
                null_wrapper = type(func)

        order = expression.expression
        if (
            array_agg is None
            or not isinstance(order, exp.Order)
            or array_agg.this is None
            or isinstance(array_agg.this, (exp.Order, exp.Limit))
        ):
            return None

        copied = array_agg.copy()
        if isinstance(copied.this, (exp.IgnoreNulls, exp.RespectNulls)):
            if null_wrapper is None:
                null_wrapper = type(copied.this)
            copied.set("this", copied.this.this)

        if copied.this is None or isinstance(copied.this, (exp.Order, exp.Limit)):
            return None

        if copied.args.get("nulls_excluded") and null_wrapper is None:
            null_wrapper = exp.IgnoreNulls
        copied.set("nulls_excluded", None)

        copied.set(
            "this",
            exp.Order(
                this=copied.this.copy(),
                expressions=[e.copy() for e in order.expressions],
            ),
        )
        return null_wrapper(this=copied) if null_wrapper is not None else copied

    def withingroup_sql(self, expression: exp.WithinGroup) -> str:
        folded = self._fold_arrayagg_withingroup(expression)
        if folded is not None:
            folded.parent = expression.parent
            folded.arg_key = expression.arg_key
            folded.index = expression.index
            return self.sql(folded)
        return super().withingroup_sql(expression)

    def ignorenulls_sql(self, expression: exp.IgnoreNulls) -> str:
        if isinstance(expression.this, exp.WithinGroup):
            folded = self._fold_arrayagg_withingroup(
                expression.this, outer_null_wrapper=exp.IgnoreNulls
            )
            if folded is not None:
                folded.parent = expression.parent
                folded.arg_key = expression.arg_key
                folded.index = expression.index
                return self.sql(folded)
        return super().ignorenulls_sql(expression)

    def respectnulls_sql(self, expression: exp.RespectNulls) -> str:
        if isinstance(expression.this, exp.WithinGroup):
            folded = self._fold_arrayagg_withingroup(
                expression.this, outer_null_wrapper=exp.RespectNulls
            )
            if folded is not None:
                folded.parent = expression.parent
                folded.arg_key = expression.arg_key
                folded.index = expression.index
                return self.sql(folded)
        return super().respectnulls_sql(expression)
