from __future__ import annotations

import typing as t

from sqlglot import exp, generator, transforms
from sqlglot.dialects.dialect import (
    arrow_json_extract_sql,
    build_date_delta,
    build_date_delta_with_interval,
    count_if_to_count,
    date_add_interval_sql,
    date_arith_binary_sql,
    datestrtodate_sql,
    length_or_char_length_sql,
    logical_agg_to_max_min,
    max_or_greatest,
    min_or_least,
    no_ilike_sql,
    no_paren_current_date_sql,
    no_pivot_sql,
    no_tablesample_sql,
    no_trycast_sql,
    if_sql,
    is_datetime_timezone_expr,
    is_timestamp_timezone_expr,
    regexp_capture_group_count,
    remove_ts_or_ds_to_date,
    rename_func,
    strposition_sql,
    unit_to_var,
    trim_sql,
    timestrtotime_sql,
    week_unit_to_dow,
)
from sqlglot.generator import unsupported_args
from collections import defaultdict

_DATETIME_TYPES = exp.DataType.TEMPORAL_TYPES - {exp.DType.DATE, exp.DType.DATE32}
_DATETIME_EXPRS = (
    exp.CurrentTimestamp,
    exp.CurrentTimestampLTZ,
    exp.CurrentDatetime,
    exp.Localtimestamp,
    exp.Timestamp,
    exp.Datetime,
)


def _has_time_component(arg: exp.Expr | None) -> bool:
    inner = arg.unnest() if arg is not None else None
    if inner is None:
        return False
    return isinstance(inner, _DATETIME_EXPRS) or inner.is_type(*_DATETIME_TYPES)


def _date_trunc_sql(self: MySQLGenerator, expression: exp.DateTrunc) -> str:
    self._warn_unsupported_arg(expression, "zone")
    expr = self.sql(expression, "this")
    unit_expr = expression.args.get("unit")
    unit = (
        self.weekstart_name(unit_expr)
        if isinstance(unit_expr, exp.WeekStart)
        else expression.text("unit").upper()
    )

    if unit in ("WEEK", "ISOWEEK"):
        concat = f"CONCAT(YEAR({expr}), ' ', WEEK({expr}, 1), ' 1')"
        date_format = "%Y %u %w"
    elif unit == "MONTH":
        concat = f"CONCAT(YEAR({expr}), ' ', MONTH({expr}), ' 1')"
        date_format = "%Y %c %e"
    elif unit == "QUARTER":
        concat = f"CONCAT(YEAR({expr}), ' ', QUARTER({expr}) * 3 - 2, ' 1')"
        date_format = "%Y %c %e"
    elif unit == "YEAR":
        concat = f"CONCAT(YEAR({expr}), ' 1 1')"
        date_format = "%Y %c %e"
    else:
        if unit != "DAY":
            self.unsupported(f"Unexpected interval unit: {unit}")
        return self.func("DATE", expr)

    return self.func("STR_TO_DATE", concat, f"'{date_format}'")


def _str_to_date_sql(
    self: MySQLGenerator, expression: exp.StrToDate | exp.StrToTime | exp.TsOrDsToDate
) -> str:
    return self.func("STR_TO_DATE", expression.this, self.format_time(expression))


def _unix_to_time_sql(self: MySQLGenerator, expression: exp.UnixToTime) -> str:
    scale = expression.args.get("scale")
    timestamp = expression.this

    if scale in (None, exp.UnixToTime.SECONDS):
        return self.func("FROM_UNIXTIME", timestamp, self.format_time(expression))

    return self.func(
        "FROM_UNIXTIME",
        exp.Div(this=timestamp, expression=exp.func("POW", 10, scale)),
        self.format_time(expression),
    )


def date_add_sql(
    kind: str,
) -> t.Callable[[generator.Generator, exp.Func], str]:
    def func(self: generator.Generator, expression: exp.Func) -> str:
        if not expression.this or expression.expression is None:
            return self.function_fallback_sql(expression)
        amount = expression.expression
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
        return self.func(
            f"DATE_{kind}",
            expression.this,
            interval,
        )

    return func


_MAKE_INTERVAL_UNIT_ALIASES = {
    "years": "year",
    "months": "month",
    "weeks": "week",
    "days": "day",
    "hours": "hour",
    "minutes": "minute",
    "mins": "minute",
    "seconds": "second",
    "secs": "second",
}


def _ts_or_ds_to_date_sql(self: MySQLGenerator, expression: exp.TsOrDsToDate) -> str:
    time_format = expression.args.get("format")
    return _str_to_date_sql(self, expression) if time_format else self.func("DATE", expression.this)


class MySQLGenerator(generator.Generator):
    DAYOFWEEK_NAME = "DAYOFWEEK"
    DAYOFWEEK_ISO_NAME = "WEEKDAY"
    DAYOFWEEK_ISO_ZERO_BASED = True
    EXTRACT_DOW_IS_ZERO_BASED = False
    EXTRACT_ISODOW_SUPPORTED = False
    BYTE_STRING_FUNCTION = "UNHEX"
    VARIANCE_NAME = "VAR_SAMP"
    SELECT_KINDS = ()
    TRY_SUPPORTED = False
    SUPPORTS_UESCAPE = False
    SUPPORTS_DECODE_CASE = False
    SUPPORTS_MODIFY_COLUMN = True
    SUPPORTS_CHANGE_COLUMN = True
    SUPPORTS_ALTER_COLUMN_NULLABILITY = True

    AFTER_HAVING_MODIFIER_TRANSFORMS = generator.AFTER_HAVING_MODIFIER_TRANSFORMS

    INTERVAL_ALLOWS_PLURAL_FORM = False
    LOCKING_READS_SUPPORTED = True
    CAST_TO_INT_ROUNDS = True
    NULL_ORDERING_SUPPORTED: bool | None = None
    JOIN_HINTS = False
    TABLE_HINTS = True
    DUPLICATE_KEY_UPDATE_WITH_SET = False
    QUERY_HINT_SEP = " "
    VALUES_AS_TABLE = False
    NVL2_SUPPORTED = False
    LEFT_RIGHT_NEGATIVE_MODE = "empty"
    LAST_DAY_SUPPORTS_DATE_PART = False
    JSON_TYPE_REQUIRED_FOR_EXTRACTION = True
    JSON_PATH_BRACKETED_KEY_SUPPORTED = False
    JSON_KEY_VALUE_PAIR_SEP = ","
    SUPPORTS_TO_NUMBER = False
    PARSE_JSON_NAME: str | None = None
    PAD_FILL_PATTERN_IS_REQUIRED = True
    WRAP_DERIVED_VALUES = False
    VARCHAR_REQUIRES_SIZE = True
    SUPPORTS_MEDIAN = False
    SUPPORTS_TWO_ARG_ATAN = True
    SUPPORTS_CBRT = False
    SUPPORTS_HYPERBOLIC_TRIG = False
    SUPPORTS_INVERSE_HYPERBOLIC_TRIG = False
    SUPPORTS_SPECIAL_FLOATS = False
    UPDATE_STATEMENT_SUPPORTS_FROM = False

    ALTER_PARTITION_OPTIONS: t.ClassVar[tuple[type[exp.Expr], ...]] = (
        exp.PartitionByListProperty,
        exp.PartitionByRangeProperty,
    )

    TRANSFORMS = {
        # The base Postgres-style array operators (@>, <@) don't exist in MySQL, so drop
        # them to let arraycontainsall_sql / arraycontainedby_sql flag them as unsupported
        **{
            k: v
            for k, v in generator.Generator.TRANSFORMS.items()
            if k not in {exp.ArrayContainsAll, exp.ArrayContainedBy}
        },
        exp.ArrayAgg: rename_func("GROUP_CONCAT"),
        exp.BitwiseAndAgg: rename_func("BIT_AND"),
        exp.BitwiseOrAgg: rename_func("BIT_OR"),
        exp.BitwiseXorAgg: rename_func("BIT_XOR"),
        exp.BitwiseCount: rename_func("BIT_COUNT"),
        exp.Chr: lambda self, e: self.chr_sql(e, "CHAR"),
        exp.CurrentDate: no_paren_current_date_sql,
        exp.CurrentVersion: rename_func("VERSION"),
        exp.CountIf: count_if_to_count,
        exp.DateAdd: date_add_sql("ADD"),
        exp.DateStrToDate: datestrtodate_sql,
        exp.DateSub: date_add_sql("SUB"),
        exp.DatetimeAdd: date_add_sql("ADD"),
        exp.DatetimeSub: date_add_sql("SUB"),
        exp.DateTrunc: _date_trunc_sql,
        exp.Day: remove_ts_or_ds_to_date(),
        exp.DayOfMonth: remove_ts_or_ds_to_date(rename_func("DAYOFMONTH")),
        exp.DayOfWeek: remove_ts_or_ds_to_date(generator.Generator.dayofweek_sql),
        exp.DayOfYear: remove_ts_or_ds_to_date(rename_func("DAYOFYEAR")),
        exp.ILike: no_ilike_sql,
        # https://dev.mysql.com/doc/refman/9.7/en/flow-control-functions.html#function_if
        exp.If: if_sql(false_value="NULL"),
        exp.JSONExtractScalar: arrow_json_extract_sql,
        exp.Length: length_or_char_length_sql,
        exp.LogicalOr: logical_agg_to_max_min,
        exp.LogicalAnd: logical_agg_to_max_min,
        exp.Max: max_or_greatest,
        exp.Min: min_or_least,
        exp.Month: remove_ts_or_ds_to_date(),
        exp.NullSafeEQ: lambda self, e: self.binary(e, "<=>"),
        exp.NullSafeNEQ: lambda self, e: f"NOT {self.binary(e, '<=>')}",
        exp.NumberToStr: rename_func("FORMAT"),
        exp.Pivot: no_pivot_sql,
        exp.Select: transforms.preprocess(
            [
                transforms.eliminate_distinct_on,
                transforms.eliminate_semi_and_anti_joins,
                transforms.eliminate_qualify,
                transforms.eliminate_full_outer_join,
                transforms.unnest_generate_date_array_using_recursive_cte,
            ]
        ),
        exp.Stddev: rename_func("STDDEV_SAMP"),
        exp.StrPosition: lambda self, e: strposition_sql(
            self, e, func_name="LOCATE", supports_position=True
        ),
        exp.StrToDate: _str_to_date_sql,
        exp.StrToTime: _str_to_date_sql,
        exp.Stuff: rename_func("INSERT"),
        exp.SessionUser: lambda *_: "SESSION_USER()",
        exp.TableSample: no_tablesample_sql,
        exp.TimeFromParts: rename_func("MAKETIME"),
        exp.TimestampAdd: date_add_interval_sql("DATE", "ADD"),
        exp.TimestampDiff: lambda self, e: self.func(
            "TIMESTAMPDIFF", unit_to_var(e), e.expression, e.this
        ),
        exp.TimestampSub: date_add_interval_sql("DATE", "SUB"),
        exp.TimeStrToUnix: rename_func("UNIX_TIMESTAMP"),
        exp.TimeStrToTime: lambda self, e: timestrtotime_sql(
            self,
            e,
            include_precision=not e.args.get("zone"),
        ),
        exp.TimeToStr: remove_ts_or_ds_to_date(
            lambda self, e: self.func("DATE_FORMAT", e.this, self.format_time(e))
        ),
        exp.Trim: trim_sql,
        exp.Trunc: lambda self, e: self.func(
            "TRUNCATE", e.this, e.args.get("decimals") or exp.Literal.number(0)
        ),
        exp.TryCast: no_trycast_sql,
        exp.TsOrDsAdd: date_add_sql("ADD"),
        exp.TsOrDsToDate: _ts_or_ds_to_date_sql,
        exp.Unicode: lambda self, e: f"ORD(CONVERT({self.sql(e.this)} USING utf32))",
        exp.UnixToTime: _unix_to_time_sql,
        exp.VariancePop: rename_func("VAR_POP"),
        exp.Week: remove_ts_or_ds_to_date(),
        exp.WeekOfYear: remove_ts_or_ds_to_date(rename_func("WEEKOFYEAR")),
        exp.Year: remove_ts_or_ds_to_date(),
        exp.UtcTimestamp: rename_func("UTC_TIMESTAMP"),
        exp.UtcTime: rename_func("UTC_TIME"),
    }

    UNSIGNED_TYPE_MAPPING: t.ClassVar = {
        exp.DType.UBIGINT: "BIGINT",
        exp.DType.UINT: "INT",
        exp.DType.UMEDIUMINT: "MEDIUMINT",
        exp.DType.USMALLINT: "SMALLINT",
        exp.DType.UTINYINT: "TINYINT",
        exp.DType.UDECIMAL: "DECIMAL",
        exp.DType.UDOUBLE: "DOUBLE",
    }

    TIMESTAMP_TYPE_MAPPING: t.ClassVar = {
        exp.DType.DATETIME2: "DATETIME",
        exp.DType.SMALLDATETIME: "DATETIME",
        exp.DType.TIMESTAMP: "DATETIME",
        exp.DType.TIMESTAMPNTZ: "DATETIME",
        exp.DType.TIMESTAMPTZ: "TIMESTAMP",
        exp.DType.TIMESTAMPLTZ: "TIMESTAMP",
    }

    TYPE_MAPPING: t.ClassVar = {
        exp.DType.NCHAR: "CHAR",
        exp.DType.NVARCHAR: "VARCHAR",
        exp.DType.INET: "INET",
        exp.DType.ROWVERSION: "VARBINARY",
        exp.DType.UBIGINT: "BIGINT",
        exp.DType.UINT: "INT",
        exp.DType.UMEDIUMINT: "MEDIUMINT",
        exp.DType.USMALLINT: "SMALLINT",
        exp.DType.UTINYINT: "TINYINT",
        exp.DType.UDECIMAL: "DECIMAL",
        exp.DType.UDOUBLE: "DOUBLE",
        exp.DType.DATETIME2: "DATETIME",
        exp.DType.SMALLDATETIME: "DATETIME",
        exp.DType.TIMESTAMP: "DATETIME",
        exp.DType.TIMESTAMPNTZ: "DATETIME",
        exp.DType.TIMESTAMPTZ: "TIMESTAMP",
        exp.DType.TIMESTAMPLTZ: "TIMESTAMP",
    }

    PROPERTIES_LOCATION: t.ClassVar = {
        **generator.Generator.PROPERTIES_LOCATION,
        exp.TransientProperty: exp.Properties.Location.UNSUPPORTED,
        exp.VolatileProperty: exp.Properties.Location.UNSUPPORTED,
        exp.PartitionedByProperty: exp.Properties.Location.UNSUPPORTED,
        exp.PartitionByRangeProperty: exp.Properties.Location.POST_SCHEMA,
        exp.PartitionByListProperty: exp.Properties.Location.POST_SCHEMA,
        exp.Property: exp.Properties.Location.POST_SCHEMA,
    }

    LIMIT_FETCH = "LIMIT"

    LIMIT_ONLY_LITERALS = True

    CHAR_CAST_MAPPING: t.ClassVar = dict.fromkeys(
        (
            exp.DType.LONGTEXT,
            exp.DType.LONGBLOB,
            exp.DType.MEDIUMBLOB,
            exp.DType.MEDIUMTEXT,
            exp.DType.TEXT,
            exp.DType.TINYBLOB,
            exp.DType.TINYTEXT,
            exp.DType.VARCHAR,
        ),
        "CHAR",
    )
    SIGNED_CAST_MAPPING: t.ClassVar = dict.fromkeys(
        (
            exp.DType.BIGINT,
            exp.DType.BOOLEAN,
            exp.DType.INT,
            exp.DType.SMALLINT,
            exp.DType.TINYINT,
            exp.DType.MEDIUMINT,
        ),
        "SIGNED",
    )

    # MySQL doesn't support many datatypes in cast.
    # https://dev.mysql.com/doc/refman/8.0/en/cast-functions.html#function_cast
    CAST_MAPPING: t.ClassVar = {
        exp.DType.LONGTEXT: "CHAR",
        exp.DType.LONGBLOB: "CHAR",
        exp.DType.MEDIUMBLOB: "CHAR",
        exp.DType.MEDIUMTEXT: "CHAR",
        exp.DType.TEXT: "CHAR",
        exp.DType.TINYBLOB: "CHAR",
        exp.DType.TINYTEXT: "CHAR",
        exp.DType.VARCHAR: "CHAR",
        exp.DType.BIGINT: "SIGNED",
        exp.DType.BOOLEAN: "SIGNED",
        exp.DType.INT: "SIGNED",
        exp.DType.SMALLINT: "SIGNED",
        exp.DType.TINYINT: "SIGNED",
        exp.DType.MEDIUMINT: "SIGNED",
        exp.DType.UBIGINT: "UNSIGNED",
    }

    TIMESTAMP_FUNC_TYPES: t.ClassVar = {
        exp.DType.TIMESTAMPTZ,
        exp.DType.TIMESTAMPLTZ,
    }

    # https://dev.mysql.com/doc/refman/8.0/en/keywords.html
    RESERVED_KEYWORDS = {
        "accessible",
        "add",
        "all",
        "alter",
        "analyze",
        "and",
        "as",
        "asc",
        "asensitive",
        "before",
        "between",
        "bigint",
        "binary",
        "blob",
        "both",
        "by",
        "call",
        "cascade",
        "case",
        "change",
        "char",
        "character",
        "check",
        "collate",
        "column",
        "condition",
        "constraint",
        "continue",
        "convert",
        "create",
        "cross",
        "cube",
        "cume_dist",
        "current_date",
        "current_time",
        "current_timestamp",
        "current_user",
        "cursor",
        "database",
        "databases",
        "day_hour",
        "day_microsecond",
        "day_minute",
        "day_second",
        "dec",
        "decimal",
        "declare",
        "default",
        "delayed",
        "delete",
        "dense_rank",
        "desc",
        "describe",
        "deterministic",
        "distinct",
        "distinctrow",
        "div",
        "double",
        "drop",
        "dual",
        "each",
        "else",
        "elseif",
        "empty",
        "enclosed",
        "escaped",
        "except",
        "exists",
        "exit",
        "explain",
        "false",
        "fetch",
        "first_value",
        "float",
        "float4",
        "float8",
        "for",
        "force",
        "foreign",
        "from",
        "fulltext",
        "function",
        "generated",
        "get",
        "grant",
        "group",
        "grouping",
        "groups",
        "having",
        "high_priority",
        "hour_microsecond",
        "hour_minute",
        "hour_second",
        "if",
        "ignore",
        "in",
        "index",
        "infile",
        "inner",
        "inout",
        "insensitive",
        "insert",
        "int",
        "int1",
        "int2",
        "int3",
        "int4",
        "int8",
        "integer",
        "intersect",
        "interval",
        "into",
        "io_after_gtids",
        "io_before_gtids",
        "is",
        "iterate",
        "join",
        "json_table",
        "key",
        "keys",
        "kill",
        "lag",
        "last_value",
        "lateral",
        "lead",
        "leading",
        "leave",
        "left",
        "like",
        "limit",
        "linear",
        "lines",
        "load",
        "localtime",
        "localtimestamp",
        "lock",
        "long",
        "longblob",
        "longtext",
        "loop",
        "low_priority",
        "master_bind",
        "master_ssl_verify_server_cert",
        "match",
        "maxvalue",
        "mediumblob",
        "mediumint",
        "mediumtext",
        "middleint",
        "minute_microsecond",
        "minute_second",
        "mod",
        "modifies",
        "natural",
        "not",
        "no_write_to_binlog",
        "nth_value",
        "ntile",
        "null",
        "numeric",
        "of",
        "on",
        "optimize",
        "optimizer_costs",
        "option",
        "optionally",
        "or",
        "order",
        "out",
        "outer",
        "outfile",
        "over",
        "partition",
        "percent_rank",
        "precision",
        "primary",
        "procedure",
        "purge",
        "range",
        "rank",
        "read",
        "reads",
        "read_write",
        "real",
        "recursive",
        "references",
        "regexp",
        "release",
        "rename",
        "repeat",
        "replace",
        "require",
        "resignal",
        "restrict",
        "return",
        "revoke",
        "right",
        "rlike",
        "row",
        "rows",
        "row_number",
        "schema",
        "schemas",
        "second_microsecond",
        "select",
        "sensitive",
        "separator",
        "set",
        "show",
        "signal",
        "smallint",
        "spatial",
        "specific",
        "sql",
        "sqlexception",
        "sqlstate",
        "sqlwarning",
        "sql_big_result",
        "sql_calc_found_rows",
        "sql_small_result",
        "ssl",
        "starting",
        "stored",
        "straight_join",
        "system",
        "table",
        "terminated",
        "then",
        "tinyblob",
        "tinyint",
        "tinytext",
        "to",
        "trailing",
        "trigger",
        "true",
        "undo",
        "union",
        "unique",
        "unlock",
        "unsigned",
        "update",
        "usage",
        "use",
        "using",
        "utc_date",
        "utc_time",
        "utc_timestamp",
        "values",
        "varbinary",
        "varchar",
        "varcharacter",
        "varying",
        "virtual",
        "when",
        "where",
        "while",
        "window",
        "with",
        "write",
        "xor",
        "year_month",
        "zerofill",
    }

    SQL_SECURITY_VIEW_LOCATION: t.ClassVar = exp.Properties.Location.POST_CREATE

    def makeinterval_sql(self: MySQLGenerator, expression: exp.MakeInterval) -> str:
        intervals: list[exp.Interval] = []
        for arg_key, value in expression.args.items():
            if value is None:
                continue

            if isinstance(value, exp.Kwarg):
                raw_unit = value.this.name.lower() if value.this else ""
                unit_name = _MAKE_INTERVAL_UNIT_ALIASES.get(raw_unit, raw_unit)
                value = value.expression
            else:
                unit_name = arg_key

            if value is None or not unit_name:
                continue

            intervals.append(exp.Interval(this=value.copy(), unit=exp.var(unit_name.upper())))

        if not intervals:
            return self.function_fallback_sql(expression)

        parent = expression.parent
        sep = " - " if isinstance(parent, exp.Sub) and parent.expression is expression else " + "

        return sep.join(self.sql(interval) for interval in intervals)

    def locate_properties(self, properties: exp.Properties) -> defaultdict:
        locations = super().locate_properties(properties)

        # MySQL puts SQL SECURITY before VIEW but after the schema for functions/procedures
        if isinstance(create := properties.parent, exp.Create) and create.kind == "VIEW":
            post_schema = locations[exp.Properties.Location.POST_SCHEMA]
            for i, p in enumerate(post_schema):
                if isinstance(p, exp.SqlSecurityProperty):
                    post_schema.pop(i)
                    locations[self.SQL_SECURITY_VIEW_LOCATION].append(p)
                    break

        return locations

    def computedcolumnconstraint_sql(self, expression: exp.ComputedColumnConstraint) -> str:
        persisted = "STORED" if expression.args.get("persisted") else "VIRTUAL"
        this = expression.this.unnest() if expression.this else None
        return f"GENERATED ALWAYS AS ({self.sql(this)}) {persisted}"

    def array_sql(self, expression: exp.Array) -> str:
        self.unsupported("Arrays are not supported by MySQL")
        return self.function_fallback_sql(expression)

    def arraycontainsall_sql(self, expression: exp.ArrayContainsAll) -> str:
        self.unsupported("Array operations are not supported by MySQL")
        return self.function_fallback_sql(expression)

    def arraycontainedby_sql(self, expression: exp.ArrayContainedBy) -> str:
        self.unsupported("Array operations are not supported by MySQL")
        return self.function_fallback_sql(expression)

    _BITWISE_XOR_WRAP: t.ClassVar[tuple[type[exp.Expr], ...]] = (
        exp.Add,
        exp.Sub,
        exp.Mul,
        exp.Div,
        exp.IntDiv,
        exp.Mod,
        exp.BitwiseAnd,
        exp.BitwiseOr,
        exp.BitwiseLeftShift,
        exp.BitwiseRightShift,
    )

    def bitwisexor_sql(self, expression: exp.BitwiseXor) -> str:
        return self._bitwise_binary_sql(
            expression,
            "^",
            left_wrap=self._BITWISE_XOR_WRAP,
            right_wrap=(*self._BITWISE_XOR_WRAP, exp.BitwiseXor),
            outer_wrap=(exp.Neg, exp.Pos),
        )

    def dpipe_sql(self, expression: exp.DPipe) -> str:
        return self.func("CONCAT", *expression.flatten())

    def intdiv_sql(self, expression: exp.IntDiv) -> str:
        this_expr = expression.this
        divisor_expr = expression.expression
        if this_expr is None or divisor_expr is None:
            return self.binary(expression, "DIV")

        this = self.sql(exp._wrap(this_expr.copy(), exp.Binary))
        divisor = self.sql(exp._wrap(divisor_expr.copy(), exp.Binary))
        sql = f"{this} {self.maybe_comment('DIV', comments=expression.comments)} {divisor}"

        parent = expression.parent
        if isinstance(parent, (exp.Neg, exp.BitwiseNot)) or (
            isinstance(parent, (exp.Mul, exp.Div, exp.IntDiv, exp.Mod))
            and parent.expression is expression
        ):
            return f"({sql})"

        return sql

    def _native_dayofweekiso_sql(self, expression: exp.DayOfWeekIso) -> str:
        arg = expression.this
        if isinstance(arg, (exp.TsOrDsToDate, exp.TsOrDsToTimestamp)) and not arg.args.get(
            "format"
        ):
            arg = arg.this
        return self.func(self.DAYOFWEEK_ISO_NAME, arg)

    def extract_sql(self, expression: exp.Extract) -> str:
        unit = expression.name
        if unit and unit.lower() == "epoch":
            return self.func("UNIX_TIMESTAMP", expression.expression)

        return super().extract_sql(expression)

    def datatype_sql(self, expression: exp.DataType) -> str:
        if (
            self.VARCHAR_REQUIRES_SIZE
            and expression.is_type(exp.DType.VARCHAR)
            and not expression.expressions
        ):
            # `VARCHAR` must always have a size - if it doesn't, we always generate `TEXT`
            return "TEXT"

        # https://dev.mysql.com/doc/refman/8.0/en/numeric-type-syntax.html
        result = super().datatype_sql(expression)
        if expression.this in self.UNSIGNED_TYPE_MAPPING:
            result = f"{result} UNSIGNED"

        return result

    def jsonarraycontains_sql(self, expression: exp.JSONArrayContains) -> str:
        return f"{self.sql(expression, 'this')} MEMBER OF({self.sql(expression, 'expression')})"

    def cast_sql(self, expression: exp.Cast, safe_prefix: str | None = None) -> str:
        to = expression.args.get("to")
        if to:
            if to.this in self.TIMESTAMP_FUNC_TYPES:
                return self.func("TIMESTAMP", expression.this)

            mapped = self.CAST_MAPPING.get(to.this)
            if mapped:
                copied = expression.copy()
                copied.parent = expression.parent
                copied.args["to"].set("this", mapped)
                return super().cast_sql(copied)
        return super().cast_sql(expression)

    def show_sql(self, expression: exp.Show) -> str:
        this = f" {expression.name}"
        full = " FULL" if expression.args.get("full") else ""
        global_ = " GLOBAL" if expression.args.get("global_") else ""

        target = self.sql(expression, "target")

        # SHOW CREATE ... takes a possibly qualified name, it has no FROM clause
        # https://dev.mysql.com/doc/refman/8.4/en/show-create-table.html
        if expression.name.startswith("CREATE") and (db_id := self.sql(expression, "db")):
            target = f"{db_id}.{target}"
            db = ""
        else:
            db = self._prefixed_sql("FROM", expression, "db")

        target = f" {target}" if target else ""
        if expression.name in ("COLUMNS", "INDEX"):
            target = f" FROM{target}"
        elif expression.name == "GRANTS":
            target = f" FOR{target}"
        elif expression.name in ("LINKS", "PARTITIONS"):
            target = f" ON{target}" if target else ""
        elif expression.name == "PROJECTIONS":
            target = f" ON TABLE{target}" if target else ""

        like = self._prefixed_sql("LIKE", expression, "like")
        where = self.sql(expression, "where")

        types = self.expressions(expression, key="types")
        types = f" {types}" if types else types
        query = self._prefixed_sql("FOR QUERY", expression, "query")

        if expression.name == "PROFILE":
            offset = self._prefixed_sql("OFFSET", expression, "offset")
            limit = self._prefixed_sql("LIMIT", expression, "limit")
        else:
            offset = ""
            limit = self._oldstyle_limit_sql(expression)

        log = self._prefixed_sql("IN", expression, "log")
        position = self._prefixed_sql("FROM", expression, "position")

        channel = self._prefixed_sql("FOR CHANNEL", expression, "channel")

        if expression.name == "ENGINE":
            mutex_or_status = " MUTEX" if expression.args.get("mutex") else " STATUS"
        else:
            mutex_or_status = ""

        for_table = self._prefixed_sql("FOR TABLE", expression, "for_table")
        for_group = self._prefixed_sql("FOR GROUP", expression, "for_group")
        for_user = self._prefixed_sql("FOR USER", expression, "for_user")
        for_role = self._prefixed_sql("FOR ROLE", expression, "for_role")
        into_outfile = self._prefixed_sql("INTO OUTFILE", expression, "into_outfile")
        json = " JSON" if expression.args.get("json") else ""

        return f"SHOW{full}{global_}{this}{json}{target}{for_table}{types}{db}{query}{log}{position}{channel}{mutex_or_status}{like}{where}{offset}{limit}{for_group}{for_user}{for_role}{into_outfile}"

    def alterrename_sql(self, expression: exp.AlterRename, include_to: bool = True) -> str:
        """To avoid TO keyword in ALTER ... RENAME statements.
        It's moved from Doris, because it's the same for all MySQL, Doris, and StarRocks.
        """
        return super().alterrename_sql(expression, include_to=False)

    def altercolumn_sql(self, expression: exp.AlterColumn) -> str:
        dtype = self.sql(expression, "dtype")
        if not dtype:
            return super().altercolumn_sql(expression)

        if expression.args.get("exists"):
            self.unsupported("ALTER COLUMN IF EXISTS is not supported by this dialect")

        this = self.sql(expression, "this")
        null_constraint = self._alter_column_null_constraint_sql(expression)
        return f"MODIFY COLUMN {this} {dtype}{null_constraint}"

    def _prefixed_sql(self, prefix: str, expression: exp.Expr, arg: str) -> str:
        sql = self.sql(expression, arg)
        return f" {prefix} {sql}" if sql else ""

    def _oldstyle_limit_sql(self, expression: exp.Show) -> str:
        limit = self.sql(expression, "limit")
        offset = self.sql(expression, "offset")
        if limit:
            limit_offset = f"{offset}, {limit}" if offset else limit
            return f" LIMIT {limit_offset}"
        return ""

    def timestamptrunc_sql(self, expression: exp.TimestampTrunc) -> str:
        self._warn_unsupported_arg(expression, "zone")
        unit = expression.args.get("unit")
        if isinstance(unit, exp.WeekStart):
            unit = exp.var(self.weekstart_name(unit))
        elif isinstance(unit, (exp.Literal, exp.Var)) and unit.name.upper() == "ISOWEEK":
            unit = exp.var("WEEK")
        elif unit is not None:
            unit = unit.copy()

        # Pick an old-enough date to avoid negative timestamp diffs
        start_ts = "'0000-01-01 00:00:00'"

        # Source: https://stackoverflow.com/a/32955740
        this = expression.this.copy() if expression.this else None
        timestamp_diff = build_date_delta(exp.TimestampDiff)([unit, start_ts, this])
        interval = exp.Interval(this=timestamp_diff, unit=unit.copy() if unit else None)
        dateadd = build_date_delta_with_interval(exp.DateAdd)([start_ts, interval])

        return self.sql(dateadd)

    def converttimezone_sql(self, expression: exp.ConvertTimezone) -> str:
        from_tz = expression.args.get("source_tz")
        to_tz = expression.args.get("target_tz")
        dt = expression.args.get("timestamp")
        if from_tz is None and dt is not None and to_tz is not None:
            from_tz = exp.var("@@session.time_zone")

        return self.func("CONVERT_TZ", dt, from_tz, to_tz)

    def fromtimezone_sql(self, expression: exp.FromTimeZone) -> str:
        return self.func(
            "CONVERT_TZ",
            expression.this,
            expression.args.get("zone"),
            exp.Literal.string("UTC"),
        )

    def attimezone_sql(self, expression: exp.AtTimeZone) -> str:
        self.unsupported("AT TIME ZONE is not supported by MySQL")
        return self.sql(expression.this)

    def timestamp_sql(self, expression: exp.Timestamp) -> str:
        if expression.this is not None and is_timestamp_timezone_expr(expression):
            return self.func(
                "CONVERT_TZ",
                expression.this,
                expression.args.get("zone"),
                exp.Literal.string("UTC"),
            )
        return self.function_fallback_sql(expression)

    def datetime_sql(self, expression: exp.Datetime) -> str:
        this = expression.this
        if this is None:
            return self.function_fallback_sql(expression)
        expr = expression.expression
        if expr is None:
            return self.sql(exp.cast(this.copy(), exp.DType.DATETIME))
        if is_datetime_timezone_expr(expression):
            inner: exp.Expr | None = this
            while isinstance(inner, exp.Paren):
                inner = inner.this
            from_tz: exp.Expr = (
                exp.var("@@session.time_zone")
                if isinstance(inner, (exp.CurrentTimestamp, exp.CurrentTimestampLTZ))
                else exp.Literal.string("UTC")
            )
            return self.func("CONVERT_TZ", this, from_tz, expr)
        return self.func("TIMESTAMP", this, expr)

    def isascii_sql(self, expression: exp.IsAscii) -> str:
        return f"REGEXP_LIKE({self.sql(expression.this)}, '^[[:ascii:]]*$')"

    def ignorenulls_sql(self, expression: exp.IgnoreNulls) -> str:
        # https://dev.mysql.com/doc/refman/8.4/en/window-function-descriptions.html
        self.unsupported("MySQL does not support IGNORE NULLS.")
        return self.sql(expression.this)

    @unsupported_args("this")
    def currentschema_sql(self, expression: exp.CurrentSchema) -> str:
        return self.func("SCHEMA")

    def partition_sql(self, expression: exp.Partition) -> str:
        parent = expression.parent
        if isinstance(parent, (exp.PartitionByRangeProperty, exp.PartitionByListProperty)):
            return self.expressions(expression, flat=True)
        return super().partition_sql(expression)

    def _partition_by_sql(
        self, expression: exp.PartitionByRangeProperty | exp.PartitionByListProperty, kind: str
    ) -> str:
        partitions = self.expressions(expression, key="partition_expressions", flat=True)
        create = self.expressions(expression, key="create_expressions", flat=True)
        return f"PARTITION BY {kind} ({partitions}) ({create})"

    def partitionbyrangeproperty_sql(self, expression: exp.PartitionByRangeProperty) -> str:
        return self._partition_by_sql(expression, "RANGE")

    def partitionbylistproperty_sql(self, expression: exp.PartitionByListProperty) -> str:
        return self._partition_by_sql(expression, "LIST")

    def partitionlist_sql(self, expression: exp.PartitionList) -> str:
        name = self.sql(expression, "this")
        values = self.expressions(expression, flat=True)
        return f"PARTITION {name} VALUES IN ({values})"

    def partitionrange_sql(self, expression: exp.PartitionRange) -> str:
        name = self.sql(expression, "this")
        values = self.expressions(expression, flat=True)
        return f"PARTITION {name} VALUES LESS THAN ({values})"

    TIMESTAMPDIFF_UNITS: t.ClassVar[frozenset[str]] = frozenset(
        generator.Generator.TIME_PART_SINGULARS.values()
    )

    def _datediff_sql(self, expression: exp.DateDiff | exp.DatetimeDiff | exp.TsOrDsDiff) -> str:
        this = expression.this
        expr = expression.expression
        if isinstance(expression, exp.DateDiff):
            if isinstance(this, (exp.TsOrDsToDate, exp.TsOrDsToTimestamp)) and not this.args.get(
                "format"
            ):
                this = this.this
            if isinstance(expr, (exp.TsOrDsToDate, exp.TsOrDsToTimestamp)) and not expr.args.get(
                "format"
            ):
                expr = expr.this

        unit = unit_to_var(expression, default="")
        if unit is None:
            return self.func("DATEDIFF", this, expr)

        boundary = expression.args.get("date_part_boundary") is True
        if boundary and this is not None and expr is not None:
            dow: int | None = None
            unit_name_b = ""
            if isinstance(unit, exp.WeekStart):
                dow = week_unit_to_dow(unit)
                if dow is not None:
                    unit_name_b = "WEEK"
            elif isinstance(unit, exp.Var):
                unit_name_b = self.TIME_PART_SINGULARS.get(unit.name.upper(), unit.name.upper())
                if unit_name_b in ("WEEK", "ISOWEEK"):
                    dow = 1
                    unit_name_b = "WEEK"

            if unit_name_b == "YEAR":
                return self.sql(
                    exp.paren(exp.Year(this=this.copy()) - exp.Year(this=expr.copy()), copy=False)
                )
            if unit_name_b == "QUARTER":
                end_q = exp.paren(exp.Year(this=this.copy()) * 4, copy=False) + exp.Quarter(
                    this=this.copy()
                )
                start_q = exp.paren(exp.Year(this=expr.copy()) * 4, copy=False) + exp.Quarter(
                    this=expr.copy()
                )
                return self.sql(
                    exp.paren(
                        exp.paren(end_q, copy=False) - exp.paren(start_q, copy=False), copy=False
                    )
                )
            if unit_name_b == "MONTH":
                end_m = exp.paren(exp.Year(this=this.copy()) * 12, copy=False) + exp.Month(
                    this=this.copy()
                )
                start_m = exp.paren(exp.Year(this=expr.copy()) * 12, copy=False) + exp.Month(
                    this=expr.copy()
                )
                return self.sql(
                    exp.paren(
                        exp.paren(end_m, copy=False) - exp.paren(start_m, copy=False), copy=False
                    )
                )
            if unit_name_b == "WEEK" and dow is not None:

                def _week_start(arg: exp.Expr) -> exp.Expr:
                    wd: exp.Expr = exp.func("WEEKDAY", arg.copy())
                    offset = (
                        wd
                        if dow == 1
                        else exp.paren(wd + exp.Literal.number(8 - dow), copy=False) % 7
                    )
                    return exp.DateSub(
                        this=exp.Date(this=arg.copy()),
                        expression=offset,
                        unit=exp.var("DAY"),
                    )

                return self.func(
                    "TIMESTAMPDIFF", exp.var("WEEK"), _week_start(expr), _week_start(this)
                )
            if unit_name_b in ("HOUR", "MINUTE", "SECOND"):
                fmt = {
                    "HOUR": "%Y-%m-%d %H:00:00",
                    "MINUTE": "%Y-%m-%d %H:%i:00",
                    "SECOND": "%Y-%m-%d %H:%i:%s",
                }[unit_name_b]
                return self.func(
                    "TIMESTAMPDIFF",
                    exp.var(unit_name_b),
                    self.func("DATE_FORMAT", expr, exp.Literal.string(fmt)),
                    self.func("DATE_FORMAT", this, exp.Literal.string(fmt)),
                )

        unit_expr: exp.Expr
        if isinstance(unit, exp.WeekStart):
            unit_expr = exp.var(self.weekstart_name(unit))
        elif isinstance(unit, exp.Var):
            unit_name = self.TIME_PART_SINGULARS.get(unit.name.upper(), unit.name.upper())
            if unit_name == "DAY":
                if expression.args.get("date_part_boundary") is False and (
                    _has_time_component(this) or _has_time_component(expr)
                ):
                    return self.func("TIMESTAMPDIFF", exp.var("DAY"), expr, this)
                return self.func("DATEDIFF", this, expr)
            if unit_name not in self.TIMESTAMPDIFF_UNITS:
                self.unsupported(f"TIMESTAMPDIFF does not support unit '{unit_name}'.")
            unit_expr = exp.var(unit_name) if unit_name != unit.name else unit
        else:
            unit_expr = unit

        return self.func("TIMESTAMPDIFF", unit_expr, expr, this)

    @unsupported_args("zone")
    def datediff_sql(self, expression: exp.DateDiff) -> str:
        return self._datediff_sql(expression)

    def datetimediff_sql(self, expression: exp.DatetimeDiff) -> str:
        return self._datediff_sql(expression)

    def tsordsdiff_sql(self, expression: exp.TsOrDsDiff) -> str:
        return self._datediff_sql(expression)

    def groupconcat_sql(self, expression: exp.GroupConcat) -> str:
        this = expression.this
        if isinstance(this, exp.Limit):
            self.unsupported("GROUP_CONCAT does not support LIMIT.")
            this = this.this
        return f"""GROUP_CONCAT({self.sql(this)} SEPARATOR {self.sql(expression, "separator") or "','"})"""

    def unixtostr_sql(self, expression: exp.UnixToStr) -> str:
        return self.func("FROM_UNIXTIME", expression.this, self.format_time(expression))

    def timetounix_sql(self, expression: exp.TimeToUnix) -> str:
        this = expression.this
        if not this or (
            isinstance(this.unnest(), exp.CurrentTimestamp) and not any(this.unnest().args.values())
        ):
            return self.func("UNIX_TIMESTAMP")
        return self.func("UNIX_TIMESTAMP", this)

    def strtounix_sql(self, expression: exp.StrToUnix) -> str:
        this = expression.this
        if not this:
            return self.func("UNIX_TIMESTAMP")
        cur = this.unnest()
        if isinstance(cur, exp.CurrentTimestamp) and not any(cur.args.values()):
            return self.func("UNIX_TIMESTAMP")
        if self._is_temporal_expr(this):
            return self.func("UNIX_TIMESTAMP", this)
        fmt = self.format_time(expression)
        if not fmt:
            return self.func("UNIX_TIMESTAMP", this)
        return self.func("UNIX_TIMESTAMP", self.func("STR_TO_DATE", this, fmt))

    def regexpextract_sql(self, expression: exp.RegexpExtract) -> str:
        this = expression.this
        pattern = expression.expression
        if not this or not pattern:
            return self.func("REGEXP_SUBSTR", this, pattern)

        position = expression.args.get("position")
        occurrence = expression.args.get("occurrence")
        params = expression.args.get("parameters")
        group = expression.args.get("group")

        unwrapped_params = params
        while isinstance(unwrapped_params, exp.Paren):
            unwrapped_params = unwrapped_params.this

        if unwrapped_params and unwrapped_params.is_string:
            if "e" in unwrapped_params.name and group is None:
                unwrapped_pattern = pattern
                while isinstance(unwrapped_pattern, exp.Paren):
                    unwrapped_pattern = unwrapped_pattern.this
                count_target = (
                    exp.Literal.string(unwrapped_pattern.name)
                    if isinstance(unwrapped_pattern, exp.ByteString)
                    else unwrapped_pattern
                )
                group = exp.Literal.number(
                    0 if regexp_capture_group_count(count_target) == 0 else 1
                )

            translated: list[str] = []
            unsupported_flags: list[str] = []
            for ch in unwrapped_params.name:
                if ch in ("e", "g"):
                    continue
                if ch == "s":
                    mapped = "n"
                elif ch == "n":
                    mapped = "m"
                elif ch in "cimu":
                    mapped = ch
                else:
                    unsupported_flags.append(ch)
                    continue
                if mapped in ("m", "n") and mapped in translated:
                    continue
                translated.append(mapped)

            if unsupported_flags:
                self.unsupported(
                    f"Regexp flags {sorted(set(unsupported_flags))} are not supported in MySQL."
                )
            params = exp.Literal.string("".join(translated)) if translated else None

        unwrapped_group = group
        while isinstance(unwrapped_group, exp.Paren):
            unwrapped_group = unwrapped_group.this

        if unwrapped_group is not None and not (
            unwrapped_group.is_int and unwrapped_group.to_py() == 0
        ):
            self.unsupported("MySQL REGEXP_SUBSTR does not support extracting capture groups.")

        args: list[exp.Expr | None] = [this, pattern]
        if params is not None:
            args.extend(
                [
                    position if position is not None else exp.Literal.number(1),
                    occurrence if occurrence is not None else exp.Literal.number(1),
                    params,
                ]
            )
        elif occurrence is not None:
            args.extend([position if position is not None else exp.Literal.number(1), occurrence])
        elif position is not None:
            args.append(position)

        return self.func("REGEXP_SUBSTR", *args)

    def substring_sql(self, expression: exp.Substring) -> str:
        if expression.args.get("zero_start"):
            start = expression.args.get("start")
            if start is not None:
                unwrapped_start = start
                while isinstance(unwrapped_start, exp.Paren):
                    unwrapped_start = unwrapped_start.this
                if unwrapped_start and unwrapped_start.is_int:
                    if unwrapped_start.to_py() == 0:
                        start = exp.Literal.number(1)
                else:
                    start = exp.If(
                        this=start.copy().eq(0),
                        true=exp.Literal.number(1),
                        false=start.copy(),
                    )
            return self.func("SUBSTRING", expression.this, start, expression.args.get("length"))

        return self.function_fallback_sql(expression)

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

        # Clean fast-path for known non-empty delimiter with part_index 1 or -1
        if delim_str is not None and delim_str != "" and idx_val in (1, -1):
            return self.func("SUBSTRING_INDEX", this, delimiter, exp.Literal.number(idx_val))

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

        if idx_val == 0:
            return _wrap_null(exp.Literal.string(""))

        def _empty_delim_branch(eff_idx_expr: exp.Expr, known_idx: int | None) -> exp.Expr:
            if empty_whole:
                if known_idx is not None:
                    return this.copy() if known_idx in (1, -1) else exp.Literal.string("")
                return (
                    exp.case()
                    .when(
                        exp.or_(
                            eff_idx_expr.copy().eq(exp.Literal.number(1)),
                            eff_idx_expr.copy().eq(exp.Literal.number(-1)),
                        ),
                        this.copy(),
                    )
                    .else_(exp.Literal.string(""))
                )
            if known_idx is not None:
                if known_idx > 0:
                    return exp.Substring(
                        this=this.copy(),
                        start=exp.Literal.number(known_idx),
                        length=exp.Literal.number(1),
                    )
                neg_start: exp.Expr = (
                    exp.Length(this=this.copy())
                    if known_idx == -1
                    else exp.Length(this=this.copy()) - exp.Literal.number(-(known_idx + 1))
                )
                return (
                    exp.case()
                    .when(
                        exp.Length(this=this.copy()) >= exp.Literal.number(-known_idx),
                        exp.Substring(
                            this=this.copy(),
                            start=neg_start,
                            length=exp.Literal.number(1),
                        ),
                    )
                    .else_(exp.Literal.string(""))
                )
            return (
                exp.case()
                .when(
                    eff_idx_expr.copy() > 0,
                    exp.Substring(
                        this=this.copy(),
                        start=eff_idx_expr.copy(),
                        length=exp.Literal.number(1),
                    ),
                )
                .when(
                    exp.and_(
                        eff_idx_expr.copy() < 0,
                        exp.Length(this=this.copy()) >= exp.Abs(this=eff_idx_expr.copy()),
                    ),
                    exp.Substring(
                        this=this.copy(),
                        start=exp.Length(this=this.copy()) + eff_idx_expr.copy() + 1,
                        length=exp.Literal.number(1),
                    ),
                )
                .else_(exp.Literal.string(""))
            )

        if delim_str == "":
            eff_idx: exp.Expr = (
                exp.If(
                    this=part_index.copy().eq(0),
                    true=exp.Literal.number(1),
                    false=part_index.copy(),
                )
                if zero_as_one and idx_val is None
                else (exp.Literal.number(idx_val) if idx_val is not None else part_index.copy())
            )
            return _wrap_null(_empty_delim_branch(eff_idx, idx_val))

        def _parts_count() -> exp.Expr:
            replaced = exp.func("REPLACE", this.copy(), delimiter.copy(), exp.Literal.string(""))
            diff = exp.Length(this=this.copy()) - exp.Length(this=replaced)
            if delim_str is not None and len(delim_str) == 1:
                return diff + exp.Literal.number(1)
            denom: exp.Expr = (
                exp.Literal.number(len(delim_str))
                if delim_str is not None
                else exp.Length(this=delimiter.copy())
            )
            return exp.Div(this=exp.paren(diff, copy=False), expression=denom) + exp.Literal.number(
                1
            )

        def _extract_part(idx_expr: exp.Expr, positive: bool) -> exp.Expr:
            inner = exp.SubstringIndex(this=this.copy(), delimiter=delimiter.copy(), count=idx_expr)
            return exp.SubstringIndex(
                this=inner,
                delimiter=delimiter.copy(),
                count=exp.Literal.number(-1 if positive else 1),
            )

        case_expr = exp.case()
        if null_checks:
            case_expr = case_expr.when(exp.or_(*null_checks), exp.null())

        if idx_val is not None:
            if delim_str is None:
                case_expr = case_expr.when(
                    delimiter.copy().eq(exp.Literal.string("")),
                    _empty_delim_branch(exp.Literal.number(idx_val), idx_val),
                )
            if idx_val in (1, -1):
                return self.sql(
                    case_expr.else_(
                        exp.SubstringIndex(
                            this=this.copy(),
                            delimiter=delimiter.copy(),
                            count=exp.Literal.number(idx_val),
                        )
                    )
                )
            return self.sql(
                case_expr.when(
                    _parts_count() < exp.Literal.number(abs(idx_val)),
                    exp.Literal.string(""),
                ).else_(_extract_part(exp.Literal.number(idx_val), idx_val > 0))
            )

        eff_idx = (
            exp.If(
                this=part_index.copy().eq(0),
                true=exp.Literal.number(1),
                false=part_index.copy(),
            )
            if zero_as_one
            else part_index.copy()
        )
        if delim_str is None:
            case_expr = case_expr.when(
                delimiter.copy().eq(exp.Literal.string("")),
                _empty_delim_branch(eff_idx, None),
            )
        if not zero_as_one:
            case_expr = case_expr.when(eff_idx.copy().eq(0), exp.Literal.string(""))
        return self.sql(
            case_expr.when(
                _parts_count() < exp.Abs(this=eff_idx.copy()),
                exp.Literal.string(""),
            )
            .when(eff_idx.copy() > 0, _extract_part(eff_idx.copy(), True))
            .else_(_extract_part(eff_idx.copy(), False))
        )

    def regexpreplace_sql(self, expression: exp.RegexpReplace) -> str:
        this = expression.this
        pattern = expression.expression
        if this is None or pattern is None:
            return self.function_fallback_sql(expression)

        replacement = expression.args.get("replacement")
        position = expression.args.get("position")
        occurrence = expression.args.get("occurrence")
        modifiers = expression.args.get("modifiers")

        unwrapped_mod: exp.Expr | None = modifiers
        while isinstance(unwrapped_mod, exp.Paren):
            unwrapped_mod = unwrapped_mod.this

        has_g = False
        params_out: exp.Expr | None
        if unwrapped_mod is not None and unwrapped_mod.is_string:
            translated: list[str] = []
            unsupported_flags: list[str] = []
            for ch in unwrapped_mod.name:
                if ch == "g":
                    has_g = True
                    continue
                if ch == "s":
                    mapped = "n"
                elif ch in ("c", "i", "m", "n", "u"):
                    mapped = ch
                else:
                    unsupported_flags.append(ch)
                    continue
                if mapped in translated:
                    translated.remove(mapped)
                translated.append(mapped)
            if unsupported_flags:
                self.unsupported(
                    f"Regexp flags {sorted(set(unsupported_flags))} are not supported in MySQL REGEXP_REPLACE."
                )
            params_out = exp.Literal.string("".join(translated)) if translated else None
        else:
            if (
                unwrapped_mod is not None
                and not isinstance(unwrapped_mod, exp.Null)
                and occurrence is None
                and expression.args.get("single_replace")
            ):
                self.unsupported(
                    "MySQL REGEXP_REPLACE cannot determine global/single-replace mode from non-literal modifiers."
                )
            params_out = modifiers

        occ_out = occurrence
        if occ_out is None and expression.args.get("single_replace") and not has_g:
            occ_out = exp.Literal.number(1)

        repl_out = replacement if replacement is not None else exp.Literal.string("")
        args: list[exp.Expr | None] = [this, pattern, repl_out]
        if params_out is not None:
            args.extend(
                [
                    position if position is not None else exp.Literal.number(1),
                    occ_out if occ_out is not None else exp.Literal.number(0),
                    params_out,
                ]
            )
        elif occ_out is not None:
            args.extend([position if position is not None else exp.Literal.number(1), occ_out])
        elif position is not None:
            args.append(position)

        return self.func("REGEXP_REPLACE", *args)

    def add_sql(self, expression: exp.Add) -> str:
        return date_arith_binary_sql(self, expression, "+")

    def sub_sql(self, expression: exp.Sub) -> str:
        return date_arith_binary_sql(self, expression, "-", include_date_diff_unit=False)

    def _non_special_float_sql(self, expression: exp.IsNan | exp.IsInf) -> str:
        this = expression.this
        if this is None or self.SUPPORTS_SPECIAL_FLOATS:
            return self.function_fallback_sql(expression)

        arg: exp.Expr = this.copy()
        if isinstance(arg, (exp.Connector, exp.Predicate, exp.Not)):
            arg = exp.paren(arg, copy=False)
        return self.sql(exp.case().when(arg.is_(exp.null()), exp.null()).else_(exp.false()))

    def isnan_sql(self, expression: exp.IsNan) -> str:
        return self._non_special_float_sql(expression)

    def isinf_sql(self, expression: exp.IsInf) -> str:
        return self._non_special_float_sql(expression)

    def nanvl_sql(self, expression: exp.Nanvl) -> str:
        this = expression.this
        expr = expression.expression
        if not self.SUPPORTS_SPECIAL_FLOATS and this is not None and expr is not None:
            return self.sql(exp.case().when(exp.false(), expr.copy()).else_(this.copy()))
        return super().nanvl_sql(expression)
