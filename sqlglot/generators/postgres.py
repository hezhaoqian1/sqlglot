from __future__ import annotations

import typing as t

from sqlglot import exp, generator, transforms
from sqlglot.dialects.dialect import (
    DATE_ADD_OR_SUB,
    JSON_EXTRACT_TYPE,
    add_unnest_join_on_true,
    any_value_to_max_sql,
    arrow_json_extract_sql,
    array_append_sql,
    array_concat_sql,
    array_position_sql,
    bool_xor_sql,
    count_if_to_count,
    date_delta_to_binary_sql,
    datestrtodate_sql,
    filter_array_using_unnest,
    generate_series_sql,
    getbit_sql,
    groupconcat_sql,
    inline_array_sql,
    is_json_expr,
    json_extract_segments,
    json_path_key_only_name,
    max_or_greatest,
    merge_without_target_sql,
    min_or_least,
    no_datetime_sql,
    no_last_day_sql,
    no_map_from_entries_sql,
    no_paren_current_date_sql,
    no_pivot_sql,
    no_timestamp_sql,
    no_trycast_sql,
    object_agg_not_null_filter,
    regexp_capture_group_count,
    regexp_replace_global_modifier,
    rename_func,
    sha256_sql,
    sha2_digest_sql,
    strposition_sql,
    struct_extract_sql,
    timestrtotime_sql,
    trim_sql,
    ts_or_ds_add_cast,
    week_unit_to_dow,
    weekstart_unit_to_str,
)
from sqlglot.generator import unsupported_args
from sqlglot.helper import ensure_list, to_int


_REGEXP_FULL_MATCH_METACHARS = frozenset(r"\|*+?{}()[].^$%_")

DATE_DIFF_FACTOR = {
    "NANOSECOND": " * 1000000000",
    "MICROSECOND": " * 1000000",
    "MILLISECOND": " * 1000",
    "SECOND": "",
    "MINUTE": " / 60",
    "HOUR": " / 3600",
    "DAY": " / 86400",
}

DATE_DIFF_BOUNDARY_UNITS = {
    "MICROSECOND",
    "MILLISECOND",
    "SECOND",
    "MINUTE",
    "HOUR",
    "MONTH",
    "QUARTER",
    "YEAR",
}


def _date_add_sql(kind: str) -> t.Callable[[PostgresGenerator, DATE_ADD_OR_SUB], str]:
    def func(self: PostgresGenerator, expression: DATE_ADD_OR_SUB) -> str:
        if not expression.this or expression.expression is None:
            return self.function_fallback_sql(expression)

        if isinstance(expression, exp.TsOrDsAdd):
            expression = ts_or_ds_add_cast(expression)

        this = expression.this.copy()
        unit = expression.args.get("unit")
        unit = unit.copy() if unit else None

        e = self._simplify_unless_literal(expression.expression.copy())
        interval: exp.Expr
        if isinstance(e, exp.Interval):
            interval = e
        elif e.is_number or e.is_string:
            interval = exp.Interval(this=exp.Literal.string(e.to_py()), unit=unit)
        else:
            one = exp.Literal.number(1)
            interval = exp.Interval(this=one, unit=unit) * e

        return date_delta_to_binary_sql(
            self, expression, this + interval if kind == "+" else this - interval
        )

    return func


def _day_month_year_sql(self: PostgresGenerator, expression: exp.Day | exp.Month | exp.Year) -> str:
    this = expression.this
    value = this.this if isinstance(this, exp.TsOrDsToDate) else this

    if value.is_type(*exp.DataType.INTEGER_TYPES) and (
        default_date := this.args.get("default_date")
    ):
        this = exp.cast(default_date, exp.DType.DATE) + value

    return self.sql(exp.Extract(this=exp.var(expression.sql_name()), expression=this))


def _date_diff_sql(
    self: PostgresGenerator,
    expression: exp.DateDiff | exp.DatetimeDiff | exp.TimestampDiff | exp.TsOrDsDiff,
    *,
    truncate: bool = False,
) -> str:
    raw_unit = expression.args.get("unit")
    dow: int | None = None

    if isinstance(raw_unit, exp.WeekStart):
        dow = week_unit_to_dow(raw_unit)
        unit = (
            "WEEK"
            if expression.args.get("date_part_boundary") and dow is not None
            else self.weekstart_name(raw_unit)
        )
    else:
        raw_name = expression.text("unit").upper() or "DAY"
        unit = self.TIME_PART_SINGULARS.get(raw_name, raw_name)
        if unit in ("WEEK", "ISOWEEK"):
            dow = 1
            unit = "WEEK"

    # Dialects like MySQL count crossed day boundaries, which maps to DATE subtraction
    if (
        unit == "DAY"
        and expression.args.get("date_part_boundary")
        and expression.this
        and expression.expression
    ):
        this = exp.cast(expression.this, exp.DType.DATE)
        expr = exp.cast(expression.expression, exp.DType.DATE)
        return self.sql(exp.paren(this - expr))

    factor = DATE_DIFF_FACTOR.get(unit)

    end = f"CAST({self.sql(expression, 'this')} AS TIMESTAMP)"
    start = f"CAST({self.sql(expression, 'expression')} AS TIMESTAMP)"

    # The arithmetic below counts complete units between the operands, whereas dialects that set
    # date_part_boundary count unit boundary crossings, so the operands are truncated down to the
    # unit to make the two coincide (plain WEEK defaults to Monday-start for boundary dialects).
    if expression.args.get("date_part_boundary"):
        if dow is not None and expression.this and expression.expression:
            end_ts: exp.Expr = exp.cast(expression.this, exp.DType.TIMESTAMP)
            start_ts: exp.Expr = exp.cast(expression.expression, exp.DType.TIMESTAMP)
            shift_days = 1 if dow == 7 else 1 - dow
            if shift_days:
                delta = exp.Interval(this=exp.Literal.string(str(shift_days)), unit=exp.var("DAY"))
                end_ts = exp.Add(this=end_ts, expression=delta)
                start_ts = exp.Add(this=start_ts, expression=delta.copy())
            end = self.func("DATE_TRUNC", exp.Literal.string("WEEK"), end_ts)
            start = self.func("DATE_TRUNC", exp.Literal.string("WEEK"), start_ts)
        elif unit in DATE_DIFF_BOUNDARY_UNITS:
            end = self.func("DATE_TRUNC", exp.Literal.string(unit), end)
            start = self.func("DATE_TRUNC", exp.Literal.string(unit), start)

    if factor is not None:
        epoch_expr = f"EXTRACT(epoch FROM {end} - {start}){factor}"
        if truncate:
            epoch_expr = f"TRUNC({epoch_expr})"
        return f"CAST({epoch_expr} AS BIGINT)"

    age = f"AGE({end}, {start})"

    if unit == "WEEK":
        week_expr = f"EXTRACT(days FROM ({end} - {start})) / 7"
        unit = f"TRUNC({week_expr})" if truncate else week_expr
    elif unit == "MONTH":
        unit = f"EXTRACT(year FROM {age}) * 12 + EXTRACT(month FROM {age})"
    elif unit == "QUARTER":
        q_rem = f"EXTRACT(month FROM {age}) / 3"
        unit = f"EXTRACT(year FROM {age}) * 4 + {'TRUNC(' + q_rem + ')' if truncate else q_rem}"
    elif unit == "YEAR":
        unit = f"EXTRACT(year FROM {age})"
    else:
        unit = age

    return f"CAST({unit} AS BIGINT)"


def _auto_increment_to_serial(expression: exp.Expr) -> exp.Expr:
    auto = expression.find(exp.AutoIncrementColumnConstraint)

    if auto:
        expression.args["constraints"].remove(auto.parent)
        kind = expression.args["kind"]

        if kind.this == exp.DType.INT:
            kind.replace(exp.DataType(this=exp.DType.SERIAL))
        elif kind.this == exp.DType.SMALLINT:
            kind.replace(exp.DataType(this=exp.DType.SMALLSERIAL))
        elif kind.this == exp.DType.BIGINT:
            kind.replace(exp.DataType(this=exp.DType.BIGSERIAL))

    return expression


def _serial_to_generated(expression: exp.Expr) -> exp.Expr:
    if not isinstance(expression, exp.ColumnDef):
        return expression
    kind = expression.kind
    if not kind:
        return expression

    if kind.this == exp.DType.SERIAL:
        data_type = exp.DataType(this=exp.DType.INT)
    elif kind.this == exp.DType.SMALLSERIAL:
        data_type = exp.DataType(this=exp.DType.SMALLINT)
    elif kind.this == exp.DType.BIGSERIAL:
        data_type = exp.DataType(this=exp.DType.BIGINT)
    else:
        data_type = None

    if data_type:
        expression.args["kind"].replace(data_type)
        constraints = expression.args["constraints"]
        generated = exp.ColumnConstraint(kind=exp.GeneratedAsIdentityColumnConstraint(this=False))
        notnull = exp.ColumnConstraint(kind=exp.NotNullColumnConstraint())

        if notnull not in constraints:
            constraints.insert(0, notnull)
        if generated not in constraints:
            constraints.insert(0, generated)

    return expression


def _json_extract_sql(
    name: str, op: str
) -> t.Callable[[PostgresGenerator, JSON_EXTRACT_TYPE], str]:
    def _generate(self: PostgresGenerator, expression: JSON_EXTRACT_TYPE) -> str:
        path = expression.expression
        # Single non-literal segment: render as infix, not JSON_EXTRACT_PATH[_TEXT] (jsonb-unsafe).
        if not isinstance(path, (exp.JSONPath, exp.Variadic)) and not ensure_list(
            expression.args.get("expressions")
        ):
            return arrow_json_extract_sql(self, expression, op=op)

        # JSON_EXTRACT_PATH requires a key, so use an empty variadic array for the root path
        if len(path.expressions) == 1 and isinstance(path.expressions[0], exp.JSONPathRoot):
            copied = expression.copy()
            copied.set("expression", exp.Variadic(this=exp.Literal.string("{}")))
            copied.parent = expression.parent
            copied.arg_key = expression.arg_key
            copied.index = expression.index
            expression = copied

        if expression.args.get("only_json_types"):
            return json_extract_segments(name, quoted_index=False, op=op)(self, expression)
        return json_extract_segments(name)(self, expression)

    return _generate


def _unix_to_time_sql(self: PostgresGenerator, expression: exp.UnixToTime) -> str:
    scale = expression.args.get("scale")
    timestamp = expression.this

    if scale in (None, exp.UnixToTime.SECONDS):
        return self.func("TO_TIMESTAMP", timestamp, self.format_time(expression))

    return self.func(
        "TO_TIMESTAMP",
        exp.Div(this=timestamp, expression=exp.func("POW", 10, scale)),
        self.format_time(expression),
    )


def _levenshtein_sql(self: PostgresGenerator, expression: exp.Levenshtein) -> str:
    name = "LEVENSHTEIN_LESS_EQUAL" if expression.args.get("max_dist") else "LEVENSHTEIN"

    return rename_func(name)(self, expression)


def _versioned_anyvalue_sql(self: PostgresGenerator, expression: exp.AnyValue) -> str:
    # https://www.postgresql.org/docs/16/functions-aggregate.html
    # https://www.postgresql.org/about/featurematrix/
    if self.dialect.version < (16,):
        return any_value_to_max_sql(self, expression)

    return rename_func("ANY_VALUE")(self, expression)


def _round_sql(self: PostgresGenerator, expression: exp.Round) -> str:
    if expression.this is None:
        return self.function_fallback_sql(expression)

    truncate = expression.args.get("truncate")
    if truncate is not None:
        unwrapped_trunc: exp.Expr | None = truncate
        while isinstance(unwrapped_trunc, exp.Paren):
            unwrapped_trunc = unwrapped_trunc.this
        is_default_mode = unwrapped_trunc is not None and (
            (
                unwrapped_trunc.is_string
                and unwrapped_trunc.name.upper()
                in ("ROUND_HALF_AWAY_FROM_ZERO", "HALF_AWAY_FROM_ZERO")
            )
            or (unwrapped_trunc.is_int and int(unwrapped_trunc.to_py()) == 0)
        )
        if not is_default_mode:
            self.unsupported("Postgres ROUND does not support custom rounding or truncation modes.")

    this = self.sql(expression, "this")
    decimals_expr = expression.args.get("decimals")

    if decimals_expr is None:
        return self.func("ROUND", this)

    if expression.args.get("negative_decimals_are_zero"):
        sign = 1
        cur: exp.Expr | None = decimals_expr
        while True:
            if isinstance(cur, exp.Paren):
                cur = cur.this
            elif isinstance(cur, exp.Neg):
                sign = -sign
                cur = cur.this
            else:
                break
        if cur is not None and cur.is_int:
            if sign * int(cur.to_py()) < 0:
                decimals_expr = exp.Literal.number(0)
        else:
            cond_lhs = (
                exp.paren(decimals_expr.copy(), copy=False)
                if isinstance(decimals_expr, exp.Binary)
                else decimals_expr.copy()
            )
            decimals_expr = exp.If(
                this=exp.LT(this=cond_lhs, expression=exp.Literal.number(0)),
                true=exp.Literal.number(0),
                false=decimals_expr.copy(),
            )

    decimals = self.sql(decimals_expr)

    annotated = expression
    if not annotated.type:
        from sqlglot.optimizer.annotate_types import annotate_types

        annotated = annotate_types(expression.copy(), dialect=self.dialect)

    # ROUND(double precision, integer) is not permitted in Postgres
    # so it's necessary to cast to decimal before rounding.
    if annotated.this.is_type(exp.DType.DOUBLE):
        decimal_type = exp.DType.DECIMAL.into_expr(expressions=expression.expressions)
        this = self.sql(exp.Cast(this=this, to=decimal_type))

    return self.func("ROUND", this, decimals)


def _is_float_expr(expression: exp.Expr | None) -> bool:
    while isinstance(expression, (exp.Paren, exp.Neg, exp.Nullif)):
        expression = expression.this
    if expression is None:
        return False
    if expression.is_type(*exp.DataType.FLOAT_TYPES):
        return True
    if expression.is_type(*exp.DataType.INTEGER_TYPES) or expression.is_type(
        *exp.DataType.REAL_TYPES
    ):
        return False
    if isinstance(expression, (exp.Add, exp.Sub, exp.Mul, exp.Mod)):
        return _is_float_expr(expression.this) or _is_float_expr(expression.expression)
    if isinstance(expression, exp.Div):
        left, right = expression.this, expression.expression
        if (
            not expression.args.get("typed")
            and left is not None
            and right is not None
            and not left.is_type(*exp.DataType.REAL_TYPES)
            and not right.is_type(*exp.DataType.REAL_TYPES)
        ):
            return True
        return _is_float_expr(left) or _is_float_expr(right)
    if isinstance(expression, exp.Abs):
        return _is_float_expr(expression.this)
    if isinstance(expression, exp.Coalesce):
        return any(_is_float_expr(arg) for arg in (expression.this, *expression.expressions))
    if isinstance(expression, exp.If):
        return _is_float_expr(expression.args.get("true")) or _is_float_expr(
            expression.args.get("false")
        )
    if isinstance(expression, exp.Case):
        return any(
            _is_float_expr(if_.args.get("true")) for if_ in (expression.args.get("ifs") or ())
        ) or _is_float_expr(expression.args.get("default"))
    return False


def _intdiv_sql(self: PostgresGenerator, expression: exp.IntDiv) -> str:
    this = expression.this
    divisor = expression.expression
    if this is None or divisor is None:
        return self.func("DIV", this, divisor)

    if _is_float_expr(this):
        this = exp.cast(
            (this.unnest() or this).copy() if isinstance(this, exp.Paren) else this.copy(),
            exp.DType.DECIMAL,
        )
    if _is_float_expr(divisor):
        divisor = exp.cast(
            (divisor.unnest() or divisor).copy()
            if isinstance(divisor, exp.Paren)
            else divisor.copy(),
            exp.DType.DECIMAL,
        )

    return self.func("DIV", this, divisor)


def _mod_sql(self: PostgresGenerator, expression: exp.Mod) -> str:
    this = expression.this
    divisor = expression.expression
    if this is None or divisor is None:
        return generator.Generator.mod_sql(self, expression)

    cast_this = _is_float_expr(this)
    cast_divisor = _is_float_expr(divisor)
    if cast_this or cast_divisor:
        new_this = (
            exp.cast(
                (this.unnest() or this).copy() if isinstance(this, exp.Paren) else this.copy(),
                exp.DType.DECIMAL,
            )
            if cast_this
            else this.copy()
        )
        new_divisor = (
            exp.cast(
                (divisor.unnest() or divisor).copy()
                if isinstance(divisor, exp.Paren)
                else divisor.copy(),
                exp.DType.DECIMAL,
            )
            if cast_divisor
            else divisor.copy()
        )
        mod_expr = exp.Mod(
            this=new_this,
            expression=new_divisor,
            safe=expression.args.get("safe"),
        )
        mod_expr.comments = expression.comments
        sql = generator.Generator.mod_sql(self, mod_expr)
        parent = expression.parent
        if isinstance(parent, exp.BitwiseNot) or (
            isinstance(parent, self.MOD_PAREN_PARENT_TYPES) and parent.expression is expression
        ):
            return f"({sql})"
        return sql

    return generator.Generator.mod_sql(self, expression)


def _left_right_sql(self: PostgresGenerator, expression: exp.Left | exp.Right) -> str:
    length = expression.expression

    # Postgres drops characters from the other end for a negative length,
    # so clamp it to 0 to return an empty string instead
    if length is not None and expression.args.get("negative_length_returns_empty"):
        length = exp.If(this=length.copy() < 0, true=exp.Literal.number(0), false=length.copy())

    return self.func(expression.sql_name(), expression.this, length)


class PostgresGenerator(generator.Generator):
    DAYOFWEEK_ZERO_BASED = True
    SELECT_KINDS = ()
    VARIANCE_NAME = "VAR_SAMP"
    DATE_PART_WITH_EXPRESSION = "DATE_PART"
    TRY_SUPPORTED = False
    SUPPORTS_DECODE_CASE = False
    SUPPORTS_MULTI_ARG_CHR = False

    AFTER_HAVING_MODIFIER_TRANSFORMS = generator.AFTER_HAVING_MODIFIER_TRANSFORMS

    SINGLE_STRING_INTERVAL = True
    RENAME_TABLE_WITH_DB = False
    LOCKING_READS_SUPPORTED = True
    JOIN_HINTS = False
    TABLE_HINTS = False
    QUERY_HINTS = False
    NVL2_SUPPORTED = False
    PARAMETER_TOKEN = "$"
    NAMED_PLACEHOLDER_TOKEN = "%"
    TABLESAMPLE_SIZE_IS_ROWS = False
    TABLESAMPLE_SEED_KEYWORD = "REPEATABLE"
    SUPPORTS_SELECT_INTO = True
    JSON_TYPE_REQUIRED_FOR_EXTRACTION = True
    SUPPORTS_UNLOGGED_TABLES = True
    LIKE_PROPERTY_INSIDE_SCHEMA = True
    MULTI_ARG_DISTINCT = False
    CAN_IMPLEMENT_ARRAY_ANY = True
    SUPPORTS_WINDOW_EXCLUDE = True
    COPY_HAS_INTO_KEYWORD = False
    ARRAY_CONCAT_IS_VAR_LEN = False
    SUPPORTS_MEDIAN = False
    SUPPORTS_NANVL = False
    FLAT_BITWISE_PRECEDENCE = True
    ARRAY_SIZE_DIM_REQUIRED: bool | None = True
    SUPPORTS_BETWEEN_FLAGS = True
    SUPPORTS_JSONB = True
    INOUT_SEPARATOR = ""  # PostgreSQL uses "INOUT" (no space)

    SUPPORTED_JSON_PATH_PARTS = {
        exp.JSONPathKey,
        exp.JSONPathRoot,
        exp.JSONPathSubscript,
    }

    def lateral_sql(self, expression: exp.Lateral) -> str:
        sql = super().lateral_sql(expression)

        if expression.args.get("cross_apply") is not None:
            sql = f"{sql} ON TRUE"

        return sql

    def arraysize_sql(self, expression: exp.ArraySize) -> str:
        # ARRAY_LENGTH(arr, 1) returns NULL for an empty array, whereas CARDINALITY returns 0
        if not expression.expression:
            if is_json_expr(expression.this, include_variant=True):
                is_jsonb = self._is_jsonb_expr(expression.this)
                func_name = "JSONB_ARRAY_LENGTH" if is_jsonb else "JSON_ARRAY_LENGTH"
                return self.sql(
                    exp.case().when(
                        exp.JSONType(this=expression.this.copy(), jsonb=is_jsonb).eq(
                            exp.Literal.string("array")
                        ),
                        exp.func(func_name, expression.this.copy()),
                    )
                )
            return self.func("CARDINALITY", expression.this)

        return super().arraysize_sql(expression)

    def star_sql(self, expression: exp.Star) -> str:
        if self.STAR_EXCEPT == "EXCEPT" and expression.args.get("except_"):
            self.unsupported("PostgreSQL does not support EXCEPT in the SELECT projection")

        return super().star_sql(expression)

    TYPE_MAPPING = {
        **generator.Generator.TYPE_MAPPING,
        exp.DType.TINYINT: "SMALLINT",
        exp.DType.FLOAT: "REAL",
        exp.DType.DOUBLE: "DOUBLE PRECISION",
        exp.DType.BINARY: "BYTEA",
        exp.DType.VARBINARY: "BYTEA",
        exp.DType.ROWVERSION: "BYTEA",
        exp.DType.DATETIME: "TIMESTAMP",
        exp.DType.TIMESTAMPNTZ: "TIMESTAMP",
        exp.DType.BLOB: "BYTEA",
    }

    TRANSFORMS = {
        **{
            k: v
            for k, v in generator.Generator.TRANSFORMS.items()
            if k not in (exp.CommentColumnConstraint, exp.JSONObjectAgg)
        },
        exp.AnyValue: _versioned_anyvalue_sql,
        exp.ArrayConcat: array_concat_sql("ARRAY_CAT"),
        exp.ArrayPosition: array_position_sql(),
        exp.ArrayFilter: filter_array_using_unnest,
        exp.ArrayAppend: array_append_sql("ARRAY_APPEND"),
        exp.ArrayPrepend: array_append_sql("ARRAY_PREPEND", swap_params=True),
        exp.BitwiseAndAgg: rename_func("BIT_AND"),
        exp.BitwiseOrAgg: rename_func("BIT_OR"),
        exp.BitwiseXorAgg: rename_func("BIT_XOR"),
        exp.ColumnDef: transforms.preprocess([_auto_increment_to_serial, _serial_to_generated]),
        exp.ConvertToCharset: lambda self, e: self.func(
            "CONVERT", e.this, e.args.get("source"), e.args["dest"]
        ),
        exp.CurrentDate: no_paren_current_date_sql,
        exp.CurrentUser: lambda *_: "CURRENT_USER",
        exp.CurrentVersion: rename_func("VERSION"),
        exp.DateAdd: _date_add_sql("+"),
        exp.DateDiff: _date_diff_sql,
        exp.DateFromParts: rename_func("MAKE_DATE"),
        exp.DateStrToDate: datestrtodate_sql,
        exp.DateSub: _date_add_sql("-"),
        exp.Datetime: no_datetime_sql,
        exp.DatetimeAdd: _date_add_sql("+"),
        exp.DatetimeSub: _date_add_sql("-"),
        exp.Day: _day_month_year_sql,
        exp.Explode: rename_func("UNNEST"),
        exp.ExplodingGenerateSeries: rename_func("GENERATE_SERIES"),
        exp.GenerateSeries: generate_series_sql("GENERATE_SERIES"),
        exp.Getbit: getbit_sql,
        exp.GroupConcat: lambda self, e: groupconcat_sql(
            self, e, func_name="STRING_AGG", within_group=False
        ),
        exp.IntDiv: _intdiv_sql,
        exp.JSONArrayAgg: lambda self, e: self.func(
            "JSON_AGG",
            self.sql(e, "this"),
            suffix=f"{self.sql(e, 'order')})",
        ),
        exp.JSONExtract: _json_extract_sql("JSON_EXTRACT_PATH", "->"),
        exp.JSONExtractScalar: _json_extract_sql("JSON_EXTRACT_PATH_TEXT", "->>"),
        exp.JSONBExtract: lambda self, e: arrow_json_extract_sql(self, e, op="#>"),
        exp.JSONBExtractScalar: lambda self, e: arrow_json_extract_sql(self, e, op="#>>"),
        exp.ParseJSON: lambda self, e: (
            self.sql(exp.cast(e.this, exp.DType.JSON)) if e.this else self.function_fallback_sql(e)
        ),
        exp.JSONPathKey: json_path_key_only_name,
        exp.JSONPathRoot: lambda *_: "",
        exp.JSONPathSubscript: lambda self, e: self.json_path_part(e.this),
        exp.LastDay: no_last_day_sql,
        exp.Left: _left_right_sql,
        exp.LogicalOr: rename_func("BOOL_OR"),
        exp.LogicalAnd: rename_func("BOOL_AND"),
        exp.Max: max_or_greatest,
        exp.MapFromEntries: no_map_from_entries_sql,
        exp.Min: min_or_least,
        exp.Mod: _mod_sql,
        exp.Merge: merge_without_target_sql,
        exp.Month: _day_month_year_sql,
        exp.PartitionedByProperty: lambda self, e: f"PARTITION BY {self.sql(e, 'this')}",
        exp.PercentileCont: transforms.preprocess([transforms.add_within_group_for_percentiles]),
        exp.PercentileDisc: transforms.preprocess([transforms.add_within_group_for_percentiles]),
        exp.Pivot: no_pivot_sql,
        exp.Rand: rename_func("RANDOM"),
        exp.RegexpILike: lambda self, e: self.binary(e, "~*"),
        exp.Right: _left_right_sql,
        exp.Round: _round_sql,
        exp.Select: transforms.preprocess(
            [
                transforms.eliminate_semi_and_anti_joins,
                transforms.eliminate_qualify,
            ]
        ),
        exp.SHA2: lambda self, e: self.func(
            "ENCODE", sha256_sql(self, e), exp.Literal.string("hex")
        ),
        exp.SHA2Digest: sha2_digest_sql,
        exp.StrPosition: lambda self, e: strposition_sql(self, e, func_name="POSITION"),
        exp.StrToDate: lambda self, e: self.func("TO_DATE", e.this, self.format_time(e)),
        exp.StrToTime: lambda self, e: self.func("TO_TIMESTAMP", e.this, self.format_time(e)),
        exp.StructExtract: struct_extract_sql,
        exp.TimeFromParts: rename_func("MAKE_TIME"),
        exp.Timestamp: no_timestamp_sql,
        exp.TimestampFromParts: rename_func("MAKE_TIMESTAMP"),
        exp.TimestampAdd: _date_add_sql("+"),
        exp.TimestampSub: _date_add_sql("-"),
        exp.TimeStrToTime: timestrtotime_sql,
        exp.TimeToStr: lambda self, e: self.func("TO_CHAR", e.this, self.format_time(e)),
        exp.ToChar: lambda self, e: (
            self.function_fallback_sql(e) if e.args.get("format") else self.tochar_sql(e)
        ),
        exp.Trim: trim_sql,
        exp.TryCast: no_trycast_sql,
        exp.TsOrDsAdd: _date_add_sql("+"),
        exp.TsOrDsDiff: _date_diff_sql,
        exp.UnixToTime: lambda self, e: self.func("TO_TIMESTAMP", e.this),
        exp.Uuid: lambda *_: "GEN_RANDOM_UUID()",
        exp.TimeToUnix: lambda self, e: self.func("DATE_PART", exp.Literal.string("epoch"), e.this),
        exp.VariancePop: rename_func("VAR_POP"),
        exp.Xor: bool_xor_sql,
        exp.Year: _day_month_year_sql,
        exp.Unicode: rename_func("ASCII"),
        exp.UnixToTime: _unix_to_time_sql,
        exp.Levenshtein: _levenshtein_sql,
        exp.JSONBObjectAgg: rename_func("JSONB_OBJECT_AGG"),
        exp.CountIf: count_if_to_count,
        exp.FileFormatProperty: lambda self, e: f"USING {self.sql(e, 'this')}",
        exp.TableSpaceProperty: lambda self, e: f"TABLESPACE {self.sql(e, 'this')}",
    }

    PROPERTIES_LOCATION = {
        **generator.Generator.PROPERTIES_LOCATION,
        exp.FileFormatProperty: exp.Properties.Location.POST_SCHEMA,
        exp.OnCommitProperty: exp.Properties.Location.POST_WITH,
        exp.PartitionedByProperty: exp.Properties.Location.POST_SCHEMA,
        exp.TableSpaceProperty: exp.Properties.Location.POST_WITH,
        exp.TransientProperty: exp.Properties.Location.UNSUPPORTED,
        exp.VolatileProperty: exp.Properties.Location.UNSUPPORTED,
    }

    def with_properties(self, properties: exp.Properties) -> str:
        with_properties = []
        post_with = []
        for prop in properties.expressions:
            if isinstance(prop, (exp.OnCommitProperty, exp.TableSpaceProperty)):
                post_with.append(prop)
            else:
                with_properties.append(prop)

        post_with.sort(key=lambda prop: isinstance(prop, exp.TableSpaceProperty))
        sql = super().with_properties(exp.Properties(expressions=with_properties))
        post_sql = self.expressions(sqls=post_with, sep=" ", indent=False)
        return sql + self.seg(post_sql, sep=" " if sql else "") if post_sql else sql

    def _native_dayofweek_sql(self, expression: exp.DayOfWeek) -> str:
        return self.sql(
            exp.Extract(
                this=exp.var("DOW"),
                expression=expression.this.copy() if expression.this else None,
            )
        )

    def _native_dayofweekiso_sql(self, expression: exp.DayOfWeekIso) -> str:
        return self.sql(
            exp.Extract(
                this=exp.var("ISODOW"),
                expression=expression.this.copy() if expression.this else None,
            )
        )

    def weekofyear_sql(self, expression: exp.WeekOfYear) -> str:
        if expression.this is None:
            return self.function_fallback_sql(expression)
        this = expression.this
        cur = this.unnest()
        if isinstance(cur, exp.Literal) and cur.is_string:
            dtype = exp.DType.TIMESTAMP if ":" in cur.name else exp.DType.DATE
            arg: exp.Expr = exp.cast(cur.copy(), dtype)
        else:
            arg = this.copy()
        return self.sql(exp.Extract(this=exp.var("WEEK"), expression=arg))

    def extract_sql(self, expression: exp.Extract) -> str:
        if not expression.args.get("date_part"):
            return super().extract_sql(expression)

        part = expression.this
        name = self.DATE_PART_WITH_EXPRESSION
        if isinstance(part, exp.Var):
            part = self.extract_date_part(part)
            name = "DATE_PART"
            part = exp.Literal.string(part.name.lower())
        return self.func(name, part, expression.expression)

    def bytestring_sql(self, expression: exp.ByteString) -> str:
        if not expression.args.get("is_bytes"):
            return super().bytestring_sql(expression)

        return self.func(
            "DECODE",
            exp.Literal.string(expression.this.encode("latin-1").hex()),
            exp.Literal.string("hex"),
        )

    def jsonobjectagg_sql(self, expression: exp.JSONObjectAgg) -> str:
        args = expression.expressions
        pair = args[0] if len(args) == 1 else None
        # Only the SQL/JSON spelling, JSON_OBJECTAGG, accepts these clauses.
        if (
            isinstance(pair, exp.FormatJson)
            or expression.args.get("null_handling")
            or expression.args.get("unique_keys") is not None
            or expression.args.get("return_type")
            or expression.args.get("encoding")
        ):
            return self._jsonobject_sql(expression)

        if isinstance(pair, exp.JSONKeyValue):
            args = [pair.this, pair.expression]
        return self.func("JSON_OBJECT_AGG", *args)

    def _objectagg_sql(
        self,
        expression: exp.ObjectAgg,
        filter_condition: exp.Expr | None = None,
        wrap_coalesce: bool = True,
    ) -> str | None:
        key, value = expression.this, expression.expression
        if (
            not self.SUPPORTS_JSONB
            or not key
            or not value
            or (isinstance(value, exp.Order) and not value.this)
        ):
            return None
        agg: exp.Expr = exp.Filter(
            this=exp.JSONObjectAgg(expressions=[key.copy(), value.copy()]),
            expression=exp.Where(
                this=object_agg_not_null_filter(key, value, extra=filter_condition)
            ),
        )
        if wrap_coalesce:
            agg = exp.Coalesce(
                this=agg,
                expressions=[exp.cast(exp.Literal.string("{}"), exp.DType.JSON)],
            )
        return self.sql(agg)

    def objectagg_sql(self, expression: exp.ObjectAgg) -> str:
        key, value = expression.this, expression.expression
        if (
            not self.SUPPORTS_JSONB
            or not key
            or not value
            or (isinstance(value, exp.Order) and not value.this)
        ):
            return self.function_fallback_sql(expression)
        if isinstance(expression.parent, (exp.Filter, exp.Window, exp.WithinGroup)):
            return self.func("JSON_OBJECT_AGG", key, value)
        sql = self._objectagg_sql(expression)
        return sql if sql is not None else self.function_fallback_sql(expression)

    def filter_sql(self, expression: exp.Filter) -> str:
        if (
            isinstance(expression.this, exp.ObjectAgg)
            and not isinstance(expression.parent, (exp.Filter, exp.WithinGroup))
            and isinstance(where := expression.expression, exp.Where)
            and where.this is not None
        ):
            sql = self._objectagg_sql(
                expression.this,
                filter_condition=where.this,
                wrap_coalesce=not isinstance(expression.parent, exp.Window),
            )
            if sql is not None:
                return sql
        return super().filter_sql(expression)

    @unsupported_args("options")
    def jsonformat_sql(self, expression: exp.JSONFormat) -> str:
        if not expression.this:
            return self.function_fallback_sql(expression)
        if not self.SUPPORTS_JSONB:
            if expression.args.get("to_json") is True:
                return self.function_fallback_sql(expression)
            return self.func("JSON_SERIALIZE", expression.this)
        if expression.args.get("to_json") is True:
            return self.func("TO_JSON", expression.this)
        if expression.args.get("is_json") is True or is_json_expr(
            expression.this, include_variant=True
        ):
            return self.sql(exp.cast(expression.this, exp.DType.TEXT))
        return self.sql(exp.cast(exp.func("TO_JSON", expression.this.copy()), exp.DType.TEXT))

    def schemacommentproperty_sql(self, expression: exp.SchemaCommentProperty) -> str:
        self.unsupported("Table comments are not supported in the CREATE statement")
        return ""

    def commentcolumnconstraint_sql(self, expression: exp.CommentColumnConstraint) -> str:
        self.unsupported("Column comments are not supported in the CREATE statement")
        return ""

    def columndef_sql(self, expression: exp.ColumnDef, sep: str = " ") -> str:
        # PostgreSQL places parameter modes BEFORE parameter name
        param_constraint = expression.find(exp.InOutColumnConstraint)

        if param_constraint:
            mode_sql = self.sql(param_constraint)
            copied = expression.copy()
            copied_param = copied.find(exp.InOutColumnConstraint)
            if copied_param:
                copied_param.pop()  # Remove to prevent double-rendering
            copied.parent = expression.parent
            copied.arg_key = expression.arg_key
            copied.index = expression.index
            base_sql = super().columndef_sql(copied, sep)
            return f"{mode_sql} {base_sql}"

        return super().columndef_sql(expression, sep)

    def join_sql(self, expression: exp.Join, join_op: str | None = None) -> str:
        return super().join_sql(add_unnest_join_on_true(expression), join_op=join_op)

    def _is_jsonb_expr(self, expression: exp.Expr | None) -> bool:
        if not self.SUPPORTS_JSONB or not expression:
            return False
        cur: exp.Expr | None = expression.unnest()
        while cur is not None:
            if isinstance(cur, exp.JSONBExtract) or cur.is_type(exp.DType.JSONB):
                return True
            if isinstance(cur, (exp.JSONExtract, exp.Bracket)) or (
                isinstance(cur, exp.Dot) and not isinstance(cur.expression, exp.Func)
            ):
                cur = cur.this.unnest() if cur.this else None
            else:
                break
        return False

    def _json_scalar_text(self, expression: exp.Expr | None) -> exp.Expr | None:
        if not expression:
            return None
        if self._is_jsonb_expr(expression):
            this = expression.copy()
            if not isinstance(this, exp.Paren) and isinstance(this, (exp.Binary, exp.Unary)):
                this = exp.paren(this, copy=False)
            return exp.JSONBExtractScalar(this=this, expression=exp.Literal.string("{}"))
        return exp.JSONExtractScalar(
            this=expression.copy(),
            expression=exp.JSONPath(expressions=[exp.JSONPathRoot()]),
        )

    def string_sql(self, expression: exp.String) -> str:
        if not expression.args.get("zone") and is_json_expr(expression.this):
            extracted = self._json_scalar_text(expression.this)
            if extracted is not None:
                if (
                    isinstance(extracted, exp.JSONBExtractScalar)
                    and isinstance(expression.parent, (exp.Binary, exp.Bracket, exp.In, exp.Unary))
                    and not isinstance(expression.parent, exp.Paren)
                ):
                    extracted = exp.paren(extracted, copy=False)
                return self.sql(extracted)
        return super().string_sql(expression)

    def int64_sql(self, expression: exp.Int64) -> str:
        if not expression.this:
            return self.function_fallback_sql(expression)
        this = self._json_scalar_text(expression.this) or expression.this
        return self.sql(exp.cast(this, exp.DType.BIGINT))

    @unsupported_args("expression")
    def float64_sql(self, expression: exp.Float64) -> str:
        if not expression.this:
            return self.function_fallback_sql(expression)
        this = self._json_scalar_text(expression.this) or expression.this
        return self.sql(exp.cast(this, exp.DType.DOUBLE))

    def jsonbool_sql(self, expression: exp.JSONBool) -> str:
        if not expression.this:
            return self.function_fallback_sql(expression)
        this = self._json_scalar_text(expression.this) or expression.this
        return self.sql(exp.cast(this, exp.DType.BOOLEAN))

    @unsupported_args("expression")
    def jsontype_sql(self, expression: exp.JSONType) -> str:
        func_name = (
            "JSONB_TYPEOF"
            if self.SUPPORTS_JSONB
            and (expression.args.get("jsonb") is True or self._is_jsonb_expr(expression.this))
            else "JSON_TYPEOF"
        )
        return self.func(func_name, expression.this)

    def typeof_sql(self, expression: exp.Typeof) -> str:
        if expression.args.get("variant") is True and is_json_expr(
            expression.this, include_variant=True
        ):
            func_name = "JSONB_TYPEOF" if self._is_jsonb_expr(expression.this) else "JSON_TYPEOF"
            return self.func(func_name, expression.this)
        return self.func("PG_TYPEOF", expression.this)

    def unnest_sql(self, expression: exp.Unnest) -> str:
        if len(expression.expressions) == 1:
            arg = expression.expressions[0]
            if isinstance(arg, exp.GenerateDateArray):
                generate_series: exp.Expr = exp.GenerateSeries(**arg.args)
                if isinstance(expression.parent, (exp.From, exp.Join)):
                    generate_series = (
                        exp.select("value::date")
                        .from_(exp.Table(this=generate_series).as_("_t", table=["value"]))
                        .subquery(expression.args.get("alias") or "_unnested_generate_series")
                    )
                return self.sql(generate_series)

            from sqlglot.optimizer.annotate_types import annotate_types

            this = annotate_types(arg, dialect=self.dialect)
            if this.is_type("array<json>"):
                while isinstance(this, exp.Cast):
                    this = this.this

                arg_as_json = self.sql(exp.cast(this, exp.DType.JSON))
                alias = self.sql(expression, "alias")
                alias = f" AS {alias}" if alias else ""

                if expression.args.get("offset"):
                    self.unsupported("Unsupported JSON_ARRAY_ELEMENTS with offset")

                return f"JSON_ARRAY_ELEMENTS({arg_as_json}){alias}"

            # PostgreSQL before 16 requires an alias for subqueries in FROM.
            if query := transforms.unnest_with_offset(expression, require_alias=True):
                if isinstance(expression.parent, exp.Join):
                    return self.sql(exp.Lateral(this=query))
                return self.sql(query)

        return super().unnest_sql(expression)

    def bracket_sql(self, expression: exp.Bracket) -> str:
        """Forms like ARRAY[1, 2, 3][3] aren't allowed; we need to wrap the ARRAY."""
        if isinstance(expression.this, exp.Array):
            copied = expression.copy()
            copied.set("this", exp.paren(copied.this, copy=False))
            copied.parent = expression.parent
            copied.arg_key = expression.arg_key
            copied.index = expression.index
            return super().bracket_sql(copied)

        return super().bracket_sql(expression)

    def matchagainst_sql(self, expression: exp.MatchAgainst) -> str:
        this = self.sql(expression, "this")
        expressions = [f"{self.sql(e)} @@ {this}" for e in expression.expressions]
        sql = " OR ".join(expressions)
        return f"({sql})" if len(expressions) > 1 else sql

    def alterset_sql(self, expression: exp.AlterSet) -> str:
        exprs = self.expressions(expression, flat=True)
        exprs = f"({exprs})" if exprs else ""

        access_method = self.sql(expression, "access_method")
        access_method = f"ACCESS METHOD {access_method}" if access_method else ""
        tablespace = self.sql(expression, "tablespace")
        tablespace = f"TABLESPACE {tablespace}" if tablespace else ""
        option = self.sql(expression, "option")

        return f"SET {exprs}{access_method}{tablespace}{option}"

    def datatype_sql(self, expression: exp.DataType) -> str:
        if expression.is_type(exp.DType.ARRAY):
            if expression.expressions:
                values = self.expressions(expression, key="values", flat=True)
                return f"{self.expressions(expression, flat=True)}[{values}]"
            return "ARRAY"

        if expression.is_type(exp.DType.ENUM):
            return f"ENUM ({self.expressions(expression, flat=True)})"

        if expression.is_type(exp.DType.DOUBLE, exp.DType.FLOAT) and expression.expressions:
            # Postgres doesn't support precision for REAL and DOUBLE PRECISION types
            return f"FLOAT({self.expressions(expression, flat=True)})"

        return super().datatype_sql(expression)

    def cast_sql(self, expression: exp.Cast, safe_prefix: str | None = None) -> str:
        this = expression.this

        # Postgres casts DIV() to decimal for transpilation but when roundtripping it's superfluous
        if (
            isinstance(this, exp.IntDiv)
            and exp.IntDiv in self.TRANSFORMS
            and expression.to == exp.DType.DECIMAL.into_expr()
        ):
            return self.sql(this)

        return super().cast_sql(expression, safe_prefix=safe_prefix)

    def array_sql(self, expression: exp.Array) -> str:
        exprs = expression.expressions
        func_name = self.normalize_func("ARRAY")

        if (
            len(exprs) == 1
            and isinstance(exprs[0], (exp.Query, exp.Values))
            and not expression.args.get("value_constructor")
        ):
            return f"{func_name}({self.sql(exprs[0])})"

        return f"{func_name}{inline_array_sql(self, expression)}"

    def computedcolumnconstraint_sql(self, expression: exp.ComputedColumnConstraint) -> str:
        return f"GENERATED ALWAYS AS ({self.sql(expression, 'this')}) STORED"

    def isascii_sql(self, expression: exp.IsAscii) -> str:
        return f"({self.sql(expression.this)} ~ '^[[:ascii:]]*$')"

    def ignorenulls_sql(self, expression: exp.IgnoreNulls) -> str:
        # https://www.postgresql.org/docs/current/functions-window.html
        self.unsupported("PostgreSQL does not support IGNORE NULLS.")
        return self.sql(expression.this)

    def respectnulls_sql(self, expression: exp.RespectNulls) -> str:
        # https://www.postgresql.org/docs/current/functions-window.html
        self.unsupported("PostgreSQL does not support RESPECT NULLS.")
        return self.sql(expression.this)

    @unsupported_args("options")
    def regexpfullmatch_sql(self, expression: exp.RegexpFullMatch) -> str:
        pattern = expression.expression.unnest()
        if not pattern.is_string or not _REGEXP_FULL_MATCH_METACHARS.isdisjoint(pattern.name):
            self.unsupported(
                "Only plain literal REGEXP_FULL_MATCH patterns translate to SIMILAR TO"
            )

        predicate = exp.SimilarTo(this=expression.this, expression=expression.expression)
        return self.sql(exp.paren(predicate, copy=False))

    # PostgreSQL reads adjacent +~ and ~+ as single operator names.
    def pos_sql(self, expression: exp.Pos) -> str:
        operand = self.sql(expression, "this")
        return f"+ {operand}" if operand.startswith("~") else f"+{operand}"

    def bitwisenot_sql(self, expression: exp.BitwiseNot) -> str:
        this = expression.this
        if isinstance(this, (exp.Binary, exp.Predicate, exp.Not)):
            return f"~{self.sql(exp.paren(this.copy(), copy=False))}"
        operand = self.sql(this)
        return f"~ {operand}" if operand.startswith("+") else f"~{operand}"

    def bitwisexor_sql(self, expression: exp.BitwiseXor) -> str:
        return self._bitwise_binary_sql(
            expression,
            "#",
            left_wrap=(exp.BitwiseOr,),
            right_wrap=(exp.BitwiseOr,),
        )

    def regexpextract_sql(self, expression: exp.RegexpExtract) -> str:
        this = expression.this
        pattern = expression.expression
        position = expression.args.get("position")
        occurrence = expression.args.get("occurrence")
        params = expression.args.get("parameters")
        group = expression.args.get("group")

        if params and params.is_string:
            if "e" in params.name and group is None:
                group = exp.Literal.number(1)
            cleaned = "".join(ch for ch in params.name if ch not in ("e", "g"))
            params = exp.Literal.string(cleaned) if cleaned else None

        is_default_group = group is None or (group.is_int and group.to_py() == 0)

        if this and pattern and not position and not occurrence and not params:
            unwrapped_pattern = pattern.unnest()
            count_target = (
                exp.Literal.string(unwrapped_pattern.name)
                if isinstance(unwrapped_pattern, exp.ByteString)
                else unwrapped_pattern
            )
            capture_count = regexp_capture_group_count(count_target)
            if (capture_count == 0 and is_default_group) or (
                capture_count is not None
                and capture_count >= 1
                and group is not None
                and group.is_int
                and group.to_py() == 1
            ):
                return self.sql(exp.Substring(this=this.copy(), start=pattern.copy()))

        args: list[exp.Expr | None] = [this, pattern]
        if not is_default_group:
            args.extend(
                [
                    position or exp.Literal.number(1),
                    occurrence or exp.Literal.number(1),
                    params or exp.Literal.string(""),
                    group,
                ]
            )
        elif params:
            args.extend(
                [
                    position or exp.Literal.number(1),
                    occurrence or exp.Literal.number(1),
                    params,
                ]
            )
        elif occurrence:
            args.extend([position or exp.Literal.number(1), occurrence])
        elif position:
            args.append(position)

        return self.func("REGEXP_SUBSTR", *args)

    def substring_sql(self, expression: exp.Substring) -> str:
        this = expression.this
        start = expression.args.get("start")
        length = expression.args.get("length")

        if this and expression.args.get("zero_start"):
            if start is not None:
                unwrapped_start = start
                while isinstance(unwrapped_start, exp.Paren):
                    unwrapped_start = unwrapped_start.this
                if unwrapped_start and unwrapped_start.is_int:
                    val = unwrapped_start.to_py()
                    if val == 0:
                        start = exp.Literal.number(1)
                    elif val < 0:
                        len_expr = exp.Length(this=this.copy())
                        start = len_expr if val == -1 else len_expr - (-(val + 1))
                else:
                    start = (
                        exp.case()
                        .when(start.copy().eq(0), exp.Literal.number(1))
                        .when(start.copy() < 0, exp.Length(this=this.copy()) + 1 + start.copy())
                        .else_(start.copy())
                    )

            if length is not None:
                unwrapped_length = length
                while isinstance(unwrapped_length, exp.Paren):
                    unwrapped_length = unwrapped_length.this
                if unwrapped_length and unwrapped_length.is_int:
                    if unwrapped_length.to_py() < 0:
                        length = exp.Literal.number(0)
                else:
                    length = exp.If(
                        this=length.copy() < 0,
                        true=exp.Literal.number(0),
                        false=length.copy(),
                    )

        this_sql = self.sql(this)
        start_sql = self.sql(start)
        length_sql = self.sql(length)

        from_part = f" FROM {start_sql}" if start_sql else ""
        for_part = f" FOR {length_sql}" if length_sql else ""

        return f"SUBSTRING({this_sql}{from_part}{for_part})"

    def substringindex_sql(self, expression: exp.SubstringIndex) -> str:
        this = expression.this
        delimiter = expression.args.get("delimiter")
        count = expression.args.get("count")
        if not this or delimiter is None or count is None:
            return self.function_fallback_sql(expression)

        unwrapped_delim = delimiter
        while isinstance(unwrapped_delim, exp.Paren):
            unwrapped_delim = unwrapped_delim.this
        unwrapped_count = count
        while isinstance(unwrapped_count, exp.Paren):
            unwrapped_count = unwrapped_count.this

        delim_is_str = unwrapped_delim is not None and unwrapped_delim.is_string
        delim_is_empty = delim_is_str and unwrapped_delim.name == ""
        delim_is_nonempty = delim_is_str and unwrapped_delim.name != ""
        count_val = (
            unwrapped_count.to_py()
            if unwrapped_count is not None and unwrapped_count.is_int
            else None
        )

        if count_val == 0 or delim_is_empty:
            null_conds: list[exp.Expr] = [this.copy().is_(exp.null())]
            if not delim_is_str:
                null_conds.append(delimiter.copy().is_(exp.null()))
            if count_val is None:
                null_conds.append(count.copy().is_(exp.null()))
            return self.sql(
                exp.case()
                .when(exp.or_(*null_conds, copy=False), exp.null())
                .else_(exp.Literal.string(""))
            )

        delim_expr = unwrapped_delim if delim_is_str else delimiter

        def _make_pos(end_expr: exp.Expr) -> exp.Expr:
            arr = exp.StringToArray(this=this.copy(), expression=delim_expr.copy())
            sliced = exp.Bracket(
                this=exp.paren(arr, copy=False),
                expressions=[exp.Slice(this=exp.Literal.number(1), expression=end_expr)],
                offset=1,
            )
            return exp.ArrayToString(this=sliced, expression=delim_expr.copy())

        def _make_neg(count_expr: exp.Expr, known_val: int | None) -> exp.Expr:
            arr = exp.StringToArray(this=this.copy(), expression=delim_expr.copy())
            card = exp.ArraySize(
                this=exp.StringToArray(this=this.copy(), expression=delim_expr.copy())
            )
            if known_val == -1:
                idx: exp.Expr = card
            elif known_val is not None:
                idx = card - (-(known_val + 1))
            else:
                idx = card + count_expr + 1
            start_idx = exp.Greatest(this=exp.Literal.number(1), expressions=[idx])
            sliced = exp.Bracket(
                this=exp.paren(arr, copy=False),
                expressions=[exp.Slice(this=start_idx)],
                offset=1,
            )
            return exp.ArrayToString(this=sliced, expression=delim_expr.copy())

        if delim_is_nonempty and count_val is not None:
            if count_val > 0:
                return self.sql(_make_pos(exp.Literal.number(count_val)))
            return self.sql(_make_neg(exp.Literal.number(count_val), count_val))

        null_conds = [this.copy().is_(exp.null())]
        if not delim_is_str:
            null_conds.append(delimiter.copy().is_(exp.null()))
        if count_val is None:
            null_conds.append(count.copy().is_(exp.null()))

        case = exp.case().when(exp.or_(*null_conds, copy=False), exp.null())
        empty_conds: list[exp.Expr] = []
        if count_val is None:
            empty_conds.append(count.copy().eq(0))
        if not delim_is_nonempty:
            empty_conds.append(delimiter.copy().eq(exp.Literal.string("")))
        if empty_conds:
            case = case.when(exp.or_(*empty_conds, copy=False), exp.Literal.string(""))

        if count_val is not None:
            body = (
                _make_pos(exp.Literal.number(count_val))
                if count_val > 0
                else _make_neg(exp.Literal.number(count_val), count_val)
            )
            return self.sql(case.else_(body))

        return self.sql(
            case.when(count.copy() > 0, _make_pos(count.copy())).else_(
                _make_neg(count.copy(), None)
            )
        )

    def regexplike_sql(self, expression: exp.RegexpLike) -> str:
        flag = expression.args.get("flag")
        if not flag:
            return self.binary(expression, "~")

        # Postgres has no flags argument for ~, only the case-insensitive ~* operator. Of the
        # case flags, the last one wins, e.g. 'ic' is case-sensitive and 'ci' is not
        flags = flag.name if flag.is_string else ""
        if not flag.is_string or set(flags) - {"i", "c"}:
            self.unsupported("Only the case flags 'i' and 'c' are supported for ~ in Postgres")

        return self.binary(expression, "~*" if flags.rfind("i") > flags.rfind("c") else "~")

    @unsupported_args("this")
    def currentschema_sql(self, expression: exp.CurrentSchema) -> str:
        return "CURRENT_SCHEMA"

    def currenttime_sql(self, expression: exp.CurrentTime) -> str:
        precision = expression.this
        return self.func("CURRENT_TIME", precision) if precision else "CURRENT_TIME"

    def currenttimestamp_sql(self, expression: exp.CurrentTimestamp) -> str:
        # Other dialects can use this argument for a time zone instead of a precision.
        precision = expression.this
        if precision and precision.is_int:
            return self.func("CURRENT_TIMESTAMP", precision)
        return "CURRENT_TIMESTAMP"

    def interval_sql(self, expression: exp.Interval) -> str:
        unit = expression.text("unit").lower()

        this = expression.this
        if unit.startswith("quarter") and isinstance(this, exp.Literal):
            # Postgres has no QUARTER unit and no exponents in interval strings
            quarters = to_int(this.to_py())
            if quarters is None:
                self.unsupported("Postgres intervals need a whole number of quarters")
            else:
                copied = expression.copy()
                copied.set("this", exp.Literal.string(quarters * 3))
                copied.set("unit", exp.var("MONTH"))
                copied.parent = expression.parent
                copied.arg_key = expression.arg_key
                copied.index = expression.index
                return super().interval_sql(copied)

        return super().interval_sql(expression)

    def placeholder_sql(self, expression: exp.Placeholder) -> str:
        if expression.args.get("jdbc"):
            return "?"

        this = f"({expression.name})" if expression.this else ""
        return f"{self.NAMED_PLACEHOLDER_TOKEN}{this}s"

    def arraycontains_sql(self, expression: exp.ArrayContains) -> str:
        # Convert DuckDB's LIST_CONTAINS(array, value) to PostgreSQL
        # DuckDB behavior:
        #   - LIST_CONTAINS([1,2,3], 2) -> true
        #   - LIST_CONTAINS([1,2,3], 4) -> false
        #   - LIST_CONTAINS([1,2,NULL], 4) -> false (not NULL)
        #   - LIST_CONTAINS([1,2,3], NULL) -> NULL
        #   - LIST_CONTAINS(NULL, 1) -> NULL
        #
        # PostgreSQL equivalent: CASE WHEN [array IS NULL OR] value IS NULL THEN NULL
        #                            ELSE COALESCE(value = ANY(array), FALSE) END
        value = expression.expression
        array = expression.this
        if value is None or array is None:
            return self.function_fallback_sql(expression)

        val_lhs: exp.Expr = (
            exp.paren(value.copy(), copy=False)
            if isinstance(value, (exp.Between, exp.In))
            else value
        )
        coalesce_expr = exp.Coalesce(
            this=val_lhs.eq(exp.Any(this=exp.paren(expression=array.copy(), copy=False))),
            expressions=[exp.false()],
        )

        cond: exp.Expr = val_lhs.is_(exp.null())
        unwrapped_array: exp.Expr = array
        while isinstance(unwrapped_array, exp.Paren) and unwrapped_array.this is not None:
            unwrapped_array = unwrapped_array.this
        if not isinstance(unwrapped_array, exp.Array):
            cond = exp.or_(array.is_(exp.null()), cond, copy=False)

        case_expr = exp.Case().when(cond, exp.null(), copy=False).else_(coalesce_expr, copy=False)

        return self.sql(case_expr)

    def unixtostr_sql(self, expression: exp.UnixToStr) -> str:
        if not expression.this:
            return self.function_fallback_sql(expression)
        return self.func(
            "TO_CHAR",
            exp.UnixToTime(this=expression.this.copy()),
            self.format_time(expression) or self.dialect.TIME_FORMAT,
        )

    def _trunc_sql(self, expression: exp.DateTrunc | exp.TimestampTrunc) -> str:
        zone = expression.args.get("zone")
        if zone and not self.DATE_TRUNC_SUPPORTS_ZONE:
            self._warn_unsupported_arg(expression, "zone")
            zone = None

        raw_unit = expression.args.get("unit")
        if (
            isinstance(raw_unit, exp.WeekStart)
            and expression.this
            and (dow := week_unit_to_dow(raw_unit)) is not None
            and dow != 1
        ):
            target: exp.Expr = expression.this.copy()
            zone_expr: exp.Expr | None = None
            if zone:
                if isinstance(target, exp.Binary):
                    target = exp.Paren(this=target)
                zone_expr = (
                    exp.Paren(this=zone.copy()) if isinstance(zone, exp.Binary) else zone.copy()
                )
                target = exp.AtTimeZone(this=target, zone=zone_expr)

            if dow == 7:
                shifted: exp.Expr = exp.DateAdd(
                    this=target, expression=exp.Literal.number(1), unit=exp.var("DAY")
                )
                trunc = exp.TimestampTrunc(this=shifted, unit=exp.Literal.string("WEEK"))
                unshifted: exp.Expr = exp.DateSub(
                    this=trunc, expression=exp.Literal.number(1), unit=exp.var("DAY")
                )
            else:
                delta = dow - 1
                shifted = exp.DateSub(
                    this=target, expression=exp.Literal.number(delta), unit=exp.var("DAY")
                )
                trunc = exp.TimestampTrunc(this=shifted, unit=exp.Literal.string("WEEK"))
                unshifted = exp.DateAdd(
                    this=trunc, expression=exp.Literal.number(delta), unit=exp.var("DAY")
                )

            if zone_expr is not None:
                return self.sql(
                    exp.AtTimeZone(this=exp.Paren(this=unshifted), zone=zone_expr.copy())
                )
            if isinstance(expression, exp.DateTrunc):
                return self.sql(exp.cast(unshifted, exp.DType.DATE))
            if isinstance(expression.parent, (exp.Binary, exp.Unary, exp.AtTimeZone)):
                unshifted = exp.Paren(this=unshifted)
            return self.sql(unshifted)

        unit = weekstart_unit_to_str(self, expression)
        return self.func("DATE_TRUNC", unit, expression.this, zone)

    def datetrunc_sql(self, expression: exp.DateTrunc) -> str:
        return self._trunc_sql(expression)

    def timestamptrunc_sql(self, expression: exp.TimestampTrunc) -> str:
        return self._trunc_sql(expression)

    def timestrtounix_sql(self, expression: exp.TimeStrToUnix) -> str:
        this = expression.this
        if not this:
            return self.function_fallback_sql(expression)
        if self._is_temporal_expr(this):
            return self.func("DATE_PART", exp.Literal.string("epoch"), this)
        return self.func(
            "DATE_PART", exp.Literal.string("epoch"), exp.cast(this, exp.DType.TIMESTAMP, copy=True)
        )

    def strtounix_sql(self, expression: exp.StrToUnix) -> str:
        this = expression.this
        if not this:
            return self.func("DATE_PART", exp.Literal.string("epoch"), exp.CurrentTimestamp())
        if self._is_temporal_expr(this):
            return self.func("DATE_PART", exp.Literal.string("epoch"), this)
        fmt = self.format_time(expression)
        if not fmt:
            return self.func(
                "DATE_PART",
                exp.Literal.string("epoch"),
                exp.cast(this, exp.DType.TIMESTAMP, copy=True),
            )
        return self.func(
            "DATE_PART", exp.Literal.string("epoch"), self.func("TO_TIMESTAMP", this, fmt)
        )

    def splitpart_sql(self, expression: exp.SplitPart) -> str:
        this = expression.this
        delimiter = expression.args.get("delimiter")
        part_index = expression.args.get("part_index")
        if this is None or delimiter is None or part_index is None:
            return self.function_fallback_sql(expression)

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

        if expression.args.get("part_index_zero_as_one"):
            if idx_val == 0:
                return self.func("SPLIT_PART", this, delimiter, exp.Literal.number(1))
            if idx_val is None:
                adjusted = (
                    exp.case()
                    .when(part_index.copy().eq(0), exp.Literal.number(1))
                    .else_(part_index.copy())
                )
                return self.func("SPLIT_PART", this, delimiter, adjusted)
        elif idx_val == 0:
            # Postgres SPLIT_PART raises an error for part_index = 0.
            null_checks: list[exp.Expr] = []
            if not this.is_string:
                null_checks.append(this.copy().is_(exp.null()))
            if not delimiter.is_string:
                null_checks.append(delimiter.copy().is_(exp.null()))
            if not null_checks:
                return self.sql(exp.Literal.string(""))
            return self.sql(
                exp.case().when(exp.or_(*null_checks), exp.null()).else_(exp.Literal.string(""))
            )

        return self.func("SPLIT_PART", this, delimiter, part_index)

    def regexpreplace_sql(self, expression: exp.RegexpReplace) -> str:
        if expression.this is None or expression.expression is None:
            return self.function_fallback_sql(expression)

        replacement = expression.args.get("replacement") or exp.Literal.string("")
        position = expression.args.get("position")
        occurrence = expression.args.get("occurrence")
        raw_mod = expression.args.get("modifiers")
        single_replace = bool(expression.args.get("single_replace"))

        unwrapped_mod: exp.Expr | None = raw_mod
        while isinstance(unwrapped_mod, exp.Paren):
            unwrapped_mod = unwrapped_mod.this
        mod_is_str = unwrapped_mod is not None and unwrapped_mod.is_string
        has_g = mod_is_str and unwrapped_mod is not None and "g" in unwrapped_mod.name

        # PostgreSQL 15+ overloads are strictly:
        #   (source, pattern, replacement [, flags])
        #   (source, pattern, replacement, start [, N [, flags]])
        # Never emit 5-arg (..., start, flags) or shift occurrence into start.
        if position is not None or occurrence is not None:
            pos_out: exp.Expr = position if position is not None else exp.Literal.number(1)
            occ_out: exp.Expr | None = occurrence
            mod_out: exp.Expr | None

            if occurrence is not None:
                mod_out = raw_mod if has_g else regexp_replace_global_modifier(expression)
            elif not single_replace or has_g:
                occ_out = exp.Literal.number(0)
                if mod_is_str and unwrapped_mod is not None:
                    stripped = unwrapped_mod.name.replace("g", "")
                    mod_out = exp.Literal.string(stripped) if stripped else None
                else:
                    mod_out = raw_mod
            elif raw_mod is not None:
                occ_out = exp.Literal.number(1)
                mod_out = raw_mod
            else:
                mod_out = None

            return self.func(
                "REGEXP_REPLACE",
                expression.this,
                expression.expression,
                replacement,
                pos_out,
                occ_out,
                mod_out,
            )

        modifiers = raw_mod if has_g else regexp_replace_global_modifier(expression)
        return self.func(
            "REGEXP_REPLACE",
            expression.this,
            expression.expression,
            replacement,
            modifiers,
        )

    def fromtimezone_sql(self, expression: exp.FromTimeZone) -> str:
        this = expression.this
        zone = expression.args.get("zone")
        if this is None or zone is None:
            return super().fromtimezone_sql(expression)

        inner = this.unnest() or this
        if inner.is_type(exp.DType.TIMESTAMPTZ, exp.DType.TIMESTAMPLTZ) or isinstance(
            inner, exp.CurrentTimestamp
        ):
            lhs: exp.Expr = exp.cast(this.copy(), exp.DType.TIMESTAMP)
        else:
            lhs = exp._wrap(this.copy(), exp.Binary)

        zone_expr = exp._wrap(zone.copy(), exp.Binary)
        return self.sql(
            exp.AtTimeZone(
                this=exp.AtTimeZone(this=lhs, zone=zone_expr),
                zone=exp.Literal.string("UTC"),
            )
        )

    def attimezone_sql(self, expression: exp.AtTimeZone) -> str:
        this = expression.this
        zone = expression.args.get("zone")
        if this is None or zone is None:
            return super().attimezone_sql(expression)

        inner: exp.Expr | None = this
        while isinstance(inner, exp.Paren):
            inner = inner.this
        if (
            expression.args.get("session_zone")
            and inner is not None
            and not isinstance(inner, (exp.CurrentTimestamp, exp.CurrentTimestampLTZ))
            and inner.is_type(exp.DType.TIMESTAMP, exp.DType.TIMESTAMPNTZ, exp.DType.DATETIME)
        ):
            lhs = exp._wrap(this.copy(), exp.Binary)
            zone_expr = exp._wrap(zone.copy(), exp.Binary)
            return self.sql(
                exp.AtTimeZone(
                    this=exp.AtTimeZone(this=lhs, zone=exp.Literal.string("UTC")),
                    zone=zone_expr,
                )
            )

        if isinstance(this, exp.Binary) or isinstance(zone, exp.Binary):
            return self.sql(
                exp.AtTimeZone(
                    this=exp._wrap(this.copy(), exp.Binary),
                    zone=exp._wrap(zone.copy(), exp.Binary),
                )
            )

        return super().attimezone_sql(expression)

    def datetimediff_sql(self, expression: exp.DatetimeDiff) -> str:
        return _date_diff_sql(self, expression, truncate=True)

    def timestampdiff_sql(self, expression: exp.TimestampDiff) -> str:
        return _date_diff_sql(self, expression, truncate=True)

    def isnan_sql(self, expression: exp.IsNan) -> str:
        this = expression.this
        if this is None:
            return self.function_fallback_sql(expression)

        result: exp.Expr = exp.EQ(
            this=exp.cast(this.copy(), exp.DType.DOUBLE, copy=False),
            expression=exp.cast(exp.Literal.string("NaN"), exp.DType.DOUBLE, copy=False),
        )
        return self.sql(self._wrap_predicate(expression, result))

    def isinf_sql(self, expression: exp.IsInf) -> str:
        this = expression.this
        if this is None:
            return self.function_fallback_sql(expression)

        result: exp.Expr = exp.In(
            this=exp.cast(this.copy(), exp.DType.DOUBLE, copy=False),
            expressions=[
                exp.cast(exp.Literal.string("Infinity"), exp.DType.DOUBLE, copy=False),
                exp.cast(exp.Literal.string("-Infinity"), exp.DType.DOUBLE, copy=False),
            ],
        )
        return self.sql(self._wrap_predicate(expression, result))

    def endswith_sql(self, expression: exp.EndsWith) -> str:
        this = expression.this
        suffix = expression.expression
        if this is None or suffix is None:
            return self.function_fallback_sql(expression)

        len_this = exp.Length(this=this.copy())
        len_suffix = exp.Length(this=suffix.copy())
        rhs: exp.Expr = (
            exp.paren(suffix.copy(), copy=False)
            if isinstance(suffix, (exp.Connector, exp.Not, exp.Predicate))
            else suffix.copy()
        )
        result = exp.and_(
            len_this >= len_suffix,
            exp.Substring(
                this=this.copy(),
                start=exp.Add(
                    this=exp.Sub(this=len_this.copy(), expression=len_suffix.copy()),
                    expression=exp.Literal.number(1),
                ),
                length=len_suffix.copy(),
            ).eq(rhs),
        )
        return self.sql(self._wrap_predicate(expression, result))

    @unsupported_args("json_scope")
    def contains_sql(self, expression: exp.Contains) -> str:
        this = expression.this
        expr = expression.expression
        if this is None or expr is None:
            return self.function_fallback_sql(expression)

        result = exp.StrPosition(this=this.copy(), substr=expr.copy()) > 0
        return self.sql(self._wrap_predicate(expression, result))
