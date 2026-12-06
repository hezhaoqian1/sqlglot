from __future__ import annotations

import typing as t
from functools import reduce

from sqlglot import exp, generator, transforms
from sqlglot.dialects.dialect import (
    any_value_to_max_sql,
    build_logical_agg_max_min,
    date_arith_binary_sql,
    date_delta_sql,
    datestrtodate_sql,
    generatedasidentitycolumnconstraint_sql,
    max_or_greatest,
    min_or_least,
    no_filter_sql,
    remove_ts_or_ds_to_date,
    rename_func,
    strposition_sql,
    timestrtotime_sql,
    trim_sql,
    unit_to_var,
    week_unit_to_dow,
)
from sqlglot.helper import is_int, seq_get
from sqlglot.parsers.tsql import OPTIONS_THAT_REQUIRE_EQUAL
from sqlglot.time import format_time
from collections import defaultdict

DATE_PART_UNMAPPING = {
    "ISOWEEK": "ISO_WEEK",
    "WEEKISO": "ISO_WEEK",
    "DAYOFWEEK": "WEEKDAY",
    "TIMEZONE_MINUTE": "TZOFFSET",
}

BIT_TYPES = {exp.EQ, exp.NEQ, exp.Is, exp.In, exp.Select, exp.Alias}

_Q = t.TypeVar("_Q", bound=exp.Query)

SET_OP_MODIFIERS = ("limit", "offset", "order", "for_", "options")


def _format_sql(self: TSQLGenerator, expression: exp.NumberToStr | exp.TimeToStr) -> str:
    fmt = expression.args.get("format")

    if not isinstance(expression, exp.NumberToStr):
        if fmt and fmt.is_string:
            from sqlglot.dialects.tsql import TSQL

            mapped_fmt = format_time(fmt.name, TSQL.INVERSE_TIME_MAPPING)
            fmt_sql = self.sql(exp.Literal.string(mapped_fmt or ""))
        else:
            fmt_sql = self.format_time(expression) or self.sql(fmt)
    else:
        fmt_sql = self.sql(fmt)

    return self.func("FORMAT", expression.this, fmt_sql, expression.args.get("culture"))


def _sha2_sql(self: TSQLGenerator, expression: exp.SHA2 | exp.SHA2Digest) -> str:
    return self.func(
        "HASHBYTES",
        exp.Literal.string(f"SHA2_{expression.args.get('length', 256)}"),
        expression.this,
    )


def _string_agg_sql(self: TSQLGenerator, expression: exp.GroupConcat) -> str:
    this = expression.this
    if isinstance(this, exp.Limit):
        self.unsupported("T-SQL STRING_AGG doesn't support LIMIT.")
        this = this.this

    order = ""
    if isinstance(this, exp.Order):
        order_expr = this.copy()
        this = order_expr.this
        order_expr.set("this", None)
        # Order has a leading space
        order = f" WITHIN GROUP ({self.sql(order_expr)[1:]})"

    if isinstance(this, exp.Distinct):
        self.unsupported("T-SQL STRING_AGG doesn't support DISTINCT.")
        this = seq_get(this.expressions, 0)

    separator = expression.args.get("separator") or exp.Literal.string(",")
    return f"STRING_AGG({self.format_args(this, separator)}){order}"


def qualify_derived_table_outputs(expression: exp.Expr) -> exp.Expr:
    """Ensures all (unnamed) output columns are aliased for CTEs and Subqueries."""
    alias = expression.args.get("alias")

    if (
        isinstance(expression, (exp.CTE, exp.Subquery))
        and isinstance(alias, exp.TableAlias)
        and not alias.columns
        and isinstance(expression.this, exp.Query)
    ):
        from sqlglot.dialects.tsql import TSQL
        from sqlglot.optimizer.qualify_columns import qualify_outputs

        # We keep track of the unaliased column projection indexes instead of the expressions
        # themselves, because the latter are going to be replaced by new nodes when the aliases
        # are added and hence we won't be able to reach these newly added Alias parents
        query = expression.this
        unaliased_column_indexes = (
            i for i, c in enumerate(query.selects) if isinstance(c, exp.Column) and not c.alias
        )

        qualify_outputs(query, dialect=TSQL())

        # Preserve the quoting information of columns for newly added Alias nodes
        query_selects = query.selects
        for select_index in unaliased_column_indexes:
            alias = query_selects[select_index]
            column = alias.this
            if isinstance(column.this, exp.Identifier):
                alias.args["alias"].set("quoted", column.this.quoted)

    return expression


def _json_extract_sql(
    self: TSQLGenerator, expression: exp.JSONExtract | exp.JSONExtractScalar
) -> str:
    # JSON_QUERY returns objects and arrays, JSON_VALUE returns scalars. A scalar-only
    # extraction maps to JSON_VALUE; a source that also returns non-scalar values as
    # text (e.g. SQLite's ->>) needs to try both, like a generic JSONExtract does
    if isinstance(expression, exp.JSONExtractScalar) and expression.args.get("scalar_only"):
        return self.func("JSON_VALUE", expression.this, expression.expression)

    json_query = self.func("JSON_QUERY", expression.this, expression.expression)
    if expression.args.get("json_query"):
        return json_query

    json_value = self.func("JSON_VALUE", expression.this, expression.expression)
    return self.func("ISNULL", json_query, json_value)


def _timestrtotime_sql(self: TSQLGenerator, expression: exp.TimeStrToTime):
    sql = timestrtotime_sql(self, expression)
    if expression.args.get("zone"):
        # If there is a timezone, produce an expression like:
        # CAST('2020-01-01 12:13:14-08:00' AS DATETIMEOFFSET) AT TIME ZONE 'UTC'
        # If you dont have AT TIME ZONE 'UTC', wrapping that expression in another cast back to DATETIME2 just drops the timezone information
        return self.sql(exp.AtTimeZone(this=sql, zone=exp.Literal.string("UTC")))
    return sql


class TSQLGenerator(generator.Generator):
    SELECT_KINDS = ()
    TRY_SUPPORTED = False
    SUPPORTS_UESCAPE = False
    SUPPORTS_DECODE_CASE = False
    SUPPORTS_MULTI_ARG_CHR = False
    SUPPORTS_ROUND_TRUNCATE_ARG = True

    AFTER_HAVING_MODIFIER_TRANSFORMS = generator.AFTER_HAVING_MODIFIER_TRANSFORMS

    LIMIT_IS_TOP = True
    SET_OP_LIMITS = True
    QUERY_HINTS = False
    RETURNING_END = False
    NVL2_SUPPORTED = False
    ALTER_TABLE_INCLUDE_COLUMN_KEYWORD = False
    ALTER_TABLE_ADD_COLUMNS_WRAPPED = False
    LIMIT_FETCH = "FETCH"
    LIMIT_SUPPORTS_PERCENT = True
    LIMIT_SUPPORTS_WITH_TIES = True
    FETCH_SUPPORTS_PERCENT = False
    FETCH_SUPPORTS_WITH_TIES = False
    COMPUTED_COLUMN_WITH_TYPE = False
    CTE_RECURSIVE_KEYWORD_REQUIRED = False
    ENSURE_BOOLS = True
    NULL_ORDERING_SUPPORTED: bool | None = None
    SUPPORTS_SINGLE_ARG_CONCAT = False
    TABLESAMPLE_SEED_KEYWORD = "REPEATABLE"
    SUPPORTS_SELECT_INTO = True
    JSON_PATH_BRACKETED_KEY_SUPPORTED = False
    SUPPORTS_TO_NUMBER = False
    COPY_PARAMS_EQ_REQUIRED = True
    PARSE_JSON_NAME: str | None = None
    EXCEPT_INTERSECT_SUPPORT_ALL_CLAUSE = False
    ALTER_SET_WRAPPED = True
    ALTER_SET_TYPE = ""
    SUPPORTS_ALTER_COLUMN_NULLABILITY = True
    SUPPORTS_CBRT = False
    SUPPORTS_HYPERBOLIC_TRIG = False
    SUPPORTS_INVERSE_HYPERBOLIC_TRIG = False
    SUPPORTS_NANVL = False
    FLAT_BITWISE_PRECEDENCE = True
    BITWISE_EQUAL_ADDITIVE_PRECEDENCE = True
    LEFT_RIGHT_NEGATIVE_MODE = "error"

    EXPRESSIONS_WITHOUT_NESTED_CTES = {
        exp.Create,
        exp.Delete,
        exp.Insert,
        exp.Intersect,
        exp.Except,
        exp.Merge,
        exp.Select,
        exp.Subquery,
        exp.Union,
        exp.Update,
    }

    SUPPORTED_JSON_PATH_PARTS = {
        exp.JSONPathKey,
        exp.JSONPathRoot,
        exp.JSONPathSubscript,
    }

    TYPE_MAPPING = {
        **{
            k: v
            for k, v in generator.Generator.TYPE_MAPPING.items()
            if k not in (exp.DType.NCHAR, exp.DType.NVARCHAR)
        },
        exp.DType.BOOLEAN: "BIT",
        exp.DType.DATETIME2: "DATETIME2",
        exp.DType.DECIMAL: "NUMERIC",
        exp.DType.DOUBLE: "FLOAT",
        exp.DType.INT: "INTEGER",
        exp.DType.ROWVERSION: "ROWVERSION",
        exp.DType.TEXT: "VARCHAR(MAX)",
        exp.DType.TIMESTAMP: "DATETIME2",
        exp.DType.TIMESTAMPNTZ: "DATETIME2",
        exp.DType.TIMESTAMPTZ: "DATETIMEOFFSET",
        exp.DType.SMALLDATETIME: "SMALLDATETIME",
        exp.DType.TINYINT: "SMALLINT",
        exp.DType.UTINYINT: "TINYINT",
        exp.DType.VARIANT: "SQL_VARIANT",
        exp.DType.UUID: "UNIQUEIDENTIFIER",
    }

    TRANSFORMS = {
        **{
            k: v
            for k, v in generator.Generator.TRANSFORMS.items()
            if k not in (exp.Ceil, exp.ReturnsProperty)
        },
        exp.AnyValue: any_value_to_max_sql,
        exp.Atan2: rename_func("ATN2"),
        exp.ArrayToString: rename_func("STRING_AGG"),
        exp.AutoIncrementColumnConstraint: lambda *_: "IDENTITY",
        exp.Chr: lambda self, e: self.chr_sql(e, "CHAR"),
        exp.DateAdd: date_delta_sql("DATEADD"),
        exp.DatetimeAdd: date_delta_sql("DATEADD"),
        exp.CTE: transforms.preprocess([qualify_derived_table_outputs]),
        exp.CurrentDate: rename_func("GETDATE"),
        exp.CurrentTimestamp: rename_func("GETDATE"),
        exp.CurrentTimestampLTZ: rename_func("SYSDATETIMEOFFSET"),
        exp.DateStrToDate: datestrtodate_sql,
        exp.Day: remove_ts_or_ds_to_date(),
        exp.Filter: no_filter_sql,
        exp.GeneratedAsIdentityColumnConstraint: generatedasidentitycolumnconstraint_sql,
        exp.GroupConcat: _string_agg_sql,
        exp.If: rename_func("IIF"),
        exp.JSONExtract: _json_extract_sql,
        exp.JSONExtractScalar: _json_extract_sql,
        exp.Ln: rename_func("LOG"),
        exp.Max: max_or_greatest,
        exp.MD5: lambda self, e: self.func("HASHBYTES", exp.Literal.string("MD5"), e.this),
        exp.Min: min_or_least,
        exp.Month: remove_ts_or_ds_to_date(),
        exp.NumberToStr: _format_sql,
        exp.Repeat: rename_func("REPLICATE"),
        exp.CurrentSchema: rename_func("SCHEMA_NAME"),
        exp.Select: transforms.preprocess(
            [
                transforms.eliminate_distinct_on,
                transforms.eliminate_semi_and_anti_joins,
                transforms.eliminate_qualify,
                transforms.unnest_generate_date_array_using_recursive_cte,
            ]
        ),
        exp.Stddev: rename_func("STDEV"),
        exp.StrPosition: lambda self, e: strposition_sql(
            self, e, func_name="CHARINDEX", supports_position=True, supports_clamp_position=True
        ),
        exp.Subquery: transforms.preprocess([qualify_derived_table_outputs]),
        exp.SHA: lambda self, e: self.func("HASHBYTES", exp.Literal.string("SHA1"), e.this),
        exp.SHA1Digest: lambda self, e: self.func("HASHBYTES", exp.Literal.string("SHA1"), e.this),
        exp.SHA2: _sha2_sql,
        exp.SHA2Digest: _sha2_sql,
        exp.TemporaryProperty: lambda self, e: "",
        exp.TimeStrToTime: _timestrtotime_sql,
        exp.TimeToStr: _format_sql,
        exp.TimestampAdd: date_delta_sql("DATEADD"),
        exp.Trim: trim_sql,
        exp.TsOrDsAdd: date_delta_sql("DATEADD", cast=True),
        exp.TsOrDsDiff: date_delta_sql("DATEDIFF"),
        exp.Trunc: lambda self, e: self.func(
            "ROUND",
            e.this,
            e.args.get("decimals") or exp.Literal.number(0),
            exp.Literal.number(1),
        ),
        exp.Uuid: lambda *_: "NEWID()",
        exp.Year: remove_ts_or_ds_to_date(),
        exp.DateFromParts: rename_func("DATEFROMPARTS"),
        exp.DayOfYear: lambda self, e: self.func("DATEPART", "DAYOFYEAR", e.this),
    }

    PROPERTIES_LOCATION = {
        **generator.Generator.PROPERTIES_LOCATION,
        exp.VolatileProperty: exp.Properties.Location.UNSUPPORTED,
    }

    def scope_resolution(self, rhs: str, scope_name: str) -> str:
        return f"{scope_name}::{rhs}"

    # Inline unsupported check: mypyc cannot compile @unsupported_args on an
    # override of an undecorated base-class method.
    def datetrunc_sql(self, expression: exp.DateTrunc | exp.TimestampTrunc) -> str:
        self._warn_unsupported_arg(expression, "zone")
        self._warn_unsupported_arg(expression, "century_from_zero")
        unit_expr = expression.args.get("unit")
        if isinstance(unit_expr, exp.WeekStart):
            unit_var = exp.var(
                "ISO_WEEK" if unit_expr.name.upper() == "MONDAY" else self.weekstart_name(unit_expr)
            )
            if unit_expr.comments:
                unit_var.add_comments(list(unit_expr.comments))
            unit: exp.Expr | None = unit_var
        else:
            if (
                unit_expr
                and unit_expr.is_string
                and unit_expr.name.upper() in ("WEEK_OF_MONTH", "WEEK_OF_YEAR")
            ):
                self.unsupported(f"Unexpected interval unit: {unit_expr.name}")
            unit = unit_to_var(expression)
            if isinstance(unit, exp.Var) and unit.name.upper() in ("WEEK", "ISOWEEK"):
                unit = exp.var("ISO_WEEK")
        return self.func("DATETRUNC", unit, expression.this)

    def timestamptrunc_sql(self, expression: exp.TimestampTrunc) -> str:
        return self.datetrunc_sql(expression)

    def select_sql(self, expression: exp.Select) -> str:
        parent = expression.parent
        prepared = self._prepare_limit_offset(expression)

        # Handles transpiling a query like the following to T-SQL:
        #   SELECT 1 AS x ORDER BY x NULLS FIRST FETCH FIRST 1 ROWS ONLY UNION ALL SELECT 2 AS x
        if isinstance(parent, exp.SetOperation) and isinstance(
            prepared.args.get("limit"), exp.Fetch
        ):
            sub = prepared.copy() if prepared is expression else prepared
            return self.sql(exp.select("*").from_(sub.subquery("_l_0", copy=False), copy=False))

        return super().select_sql(prepared)

    def set_operations(self, expression: exp.SetOperation) -> str:
        transformed = transforms.unnest_generate_date_array_using_recursive_cte(expression)
        if isinstance(transformed, exp.SetOperation):
            expression = transformed

        limit = expression.args.get("limit")
        offset = expression.args.get("offset")
        order = expression.args.get("order")

        # Set operations cannot order by the CASE used to emulate null ordering,
        # or by expressions that aren't in their select list.
        wrap_order = False
        if order:
            selects = {select.unalias().unnest() for select in expression.selects}
            for ordered in order.expressions:
                this = ordered.this.unnest()
                if this.is_int:
                    continue

                desc = ordered.args.get("desc")
                nulls_first = ordered.args.get("nulls_first")

                emulate_null_ordering = (desc and nulls_first) or (not desc and not nulls_first)
                if emulate_null_ordering or (
                    not isinstance(this, exp.Column) and this not in selects
                ):
                    wrap_order = True
                    break

        if (
            wrap_order
            or (isinstance(limit, exp.Limit) and not offset)
            or (not order and (offset or isinstance(limit, exp.Fetch)))
        ):
            cloned = expression.copy()
            select = self._move_ctes_to_top_level(
                exp.subquery(cloned, "_l_0", copy=False).select("*", copy=False)
            )
            for arg in SET_OP_MODIFIERS:
                value = cloned.args.get(arg)
                if value:
                    cloned.set(arg, None)
                    select.set(arg, value)

            return self.sql(select)

        prepared = self._prepare_limit_offset(expression)
        return super().set_operations(prepared)

    def _prepare_limit_offset(self, expression: _Q) -> _Q:
        limit = expression.args.get("limit")
        offset = expression.args.get("offset")

        needs_fetch_opts = isinstance(limit, exp.Fetch) and bool(limit.args.get("limit_options"))
        needs_zero_offset = isinstance(limit, exp.Fetch) and not offset
        has_offset = bool(offset) or needs_zero_offset
        needs_order = has_offset and not expression.args.get("order")
        needs_limit_to_fetch = (
            has_offset and isinstance(limit, exp.Limit) and not limit.is_limit_all
        )
        needs_top_pop_copy = (
            isinstance(limit, exp.Limit)
            and self.LIMIT_IS_TOP
            and isinstance(expression, exp.Select)
        )
        if not (
            needs_fetch_opts
            or needs_zero_offset
            or needs_order
            or needs_limit_to_fetch
            or needs_top_pop_copy
        ):
            return expression

        expression = expression.copy()
        limit = expression.args.get("limit")
        offset = expression.args.get("offset")

        if isinstance(limit, exp.Fetch):
            converted_opts = self._convert_limit_options(
                limit.args.get("limit_options"), to_fetch=True
            )
            if limit.args.get("limit_options") and converted_opts is None:
                limit.set("limit_options", None)
            if not offset:
                # Dialects like Oracle can FETCH directly from a row set but
                # T-SQL requires an ORDER BY + OFFSET clause in order to FETCH
                offset = exp.Offset(expression=exp.Literal.number(0))
                expression.set("offset", offset)

        if offset:
            if not expression.args.get("order"):
                # ORDER BY is required in order to use OFFSET in a query, so we use
                # a noop order by, since we don't really care about the order.
                # See: https://www.microsoftpressstore.com/articles/article.aspx?p=2314819
                expression.order_by(exp.select(exp.null()).subquery(), copy=False)

            if isinstance(limit, exp.Limit) and not limit.is_limit_all:
                # TOP and OFFSET can't be combined, we need use FETCH instead of TOP
                # we replace here because otherwise TOP would be generated in select_sql
                limit.replace(
                    exp.Fetch(
                        direction="FIRST",
                        count=limit.expression,
                        limit_options=self._convert_limit_options(
                            limit.args.get("limit_options"), to_fetch=True
                        ),
                    )
                )

        return expression

    def convert_sql(self, expression: exp.Convert) -> str:
        name = "TRY_CONVERT" if expression.args.get("safe") else "CONVERT"
        return self.func(name, expression.this, expression.expression, expression.args.get("style"))

    def queryoption_sql(self, expression: exp.QueryOption) -> str:
        option = self.sql(expression, "this")
        value = self.sql(expression, "expression")
        if value:
            optional_equal_sign = "= " if option in OPTIONS_THAT_REQUIRE_EQUAL else ""
            return f"{option} {optional_equal_sign}{value}"
        return option

    def lateral_op(self, expression: exp.Lateral) -> str:
        cross_apply = expression.args.get("cross_apply")
        if cross_apply is True:
            return "CROSS APPLY"
        if cross_apply is False:
            return "OUTER APPLY"

        # TODO: perhaps we can check if the parent is a Join and transpile it appropriately
        self.unsupported("LATERAL clause is not supported.")
        return "LATERAL"

    def splitpart_sql(self, expression: exp.SplitPart) -> str:
        this = expression.this
        delimiter = expression.args.get("delimiter")
        part_index = expression.args.get("part_index")

        if (
            not (
                this
                and this.is_string
                and delimiter
                and delimiter.is_string
                and delimiter.name == "."
                and isinstance(part_index, exp.Literal)
                and part_index.is_int
            )
            or (split_count := len(this.name.split("."))) > 4
            or not isinstance(part_index_val := part_index.to_py(), int)
            or not (1 <= part_index_val <= split_count + 1)
        ):
            self.unsupported(
                "SPLIT_PART can be transpiled to PARSENAME only for '.' delimiter and literal values"
            )
            return ""

        return self.func("PARSENAME", this, exp.Literal.number(split_count + 1 - part_index_val))

    def _native_dayofweek_sql(self, expression: exp.DayOfWeek) -> str:
        return self.func("DATEPART", "WEEKDAY", expression.this)

    def dayofweekiso_sql(self, expression: exp.DayOfWeekIso) -> str:
        dow = exp.DayOfWeek(this=expression.this.copy()) if expression.this else exp.DayOfWeek()
        zero_based_expr = exp.paren(exp.paren(dow + 5, copy=False) % 7, copy=False)
        if expression.args.get("zero_based"):
            return self.sql(zero_based_expr)
        return self.sql(exp.paren(zero_based_expr + 1, copy=False))

    def extract_sql(self, expression: exp.Extract) -> str:
        if (
            expression.args.get("uses_session_timezone")
            and expression.this
            and expression.expression
            and expression.expression.is_type(exp.DType.TIMESTAMPTZ)
        ):
            self.unsupported(
                f"Extracting {expression.this.name.upper()} from TIMESTAMPTZ depends on the source session time zone. "
                "Use AT TIME ZONE on the input to make the time zone explicit."
            )

        if expression.args.get("zero_based_dow") and expression.expression:
            # The earliest SQL Server date was a Monday, so the dividend is always positive.
            days = exp.DateDiff(
                this=exp.cast(expression.expression, exp.DType.DATE, dialect=self.dialect),
                expression=exp.Literal.string("00010101"),
                unit=exp.var("DAY"),
            )
            result: exp.Expr = (days + 1) % 7
        else:
            part = expression.this
            name = ""
            if part and (
                not expression.args.get("date_part") or isinstance(part, (exp.Var, exp.Literal))
            ):
                name = part.name.upper()
            if name in ("ISODOW", "DAYOFWEEKISO", "DOW_ISO") and expression.expression:
                return self.dayofweekiso_sql(exp.DayOfWeekIso(this=expression.expression.copy()))
            if name != "DOY":
                return self.func(
                    "DATEPART", DATE_PART_UNMAPPING.get(name) or part, expression.expression
                )
            result = exp.DayOfYear(
                this=expression.expression.copy() if expression.expression else None
            )

        if expression.type and not expression.is_type(exp.DType.INT, exp.DType.UNKNOWN):
            result = exp.cast(result, expression.type, copy=False)
        elif isinstance(result, exp.Mod):
            result = exp.paren(result, copy=False)
        return self.sql(result)

    def timefromparts_sql(self, expression: exp.TimeFromParts) -> str:
        copied = expression.copy()
        copied.parent = expression.parent
        nano = copied.args.get("nano")
        if nano is not None:
            nano.pop()
            self.unsupported("Specifying nanoseconds is not supported in TIMEFROMPARTS.")

        if copied.args.get("fractions") is None:
            copied.set("fractions", exp.Literal.number(0))
        if copied.args.get("precision") is None:
            copied.set("precision", exp.Literal.number(0))

        return rename_func("TIMEFROMPARTS")(self, copied)

    def timestampfromparts_sql(self, expression: exp.TimestampFromParts) -> str:
        copied = expression.copy()
        copied.parent = expression.parent
        zone = copied.args.get("zone")
        if zone is not None:
            zone.pop()
            self.unsupported("Time zone is not supported in DATETIMEFROMPARTS.")

        nano = copied.args.get("nano")
        if nano is not None:
            nano.pop()
            self.unsupported("Specifying nanoseconds is not supported in DATETIMEFROMPARTS.")

        if copied.args.get("milli") is None:
            copied.set("milli", exp.Literal.number(0))

        return rename_func("DATETIMEFROMPARTS")(self, copied)

    def setitem_sql(self, expression: exp.SetItem) -> str:
        this = expression.this
        if isinstance(this, exp.EQ) and not isinstance(this.left, exp.Parameter):
            # T-SQL does not use '=' in SET command, except when the LHS is a variable.
            return f"{self.sql(this.left)} {self.sql(this.right)}"

        return super().setitem_sql(expression)

    def boolean_sql(self, expression: exp.Boolean) -> str:
        if type(expression.parent) in BIT_TYPES or isinstance(
            expression.find_ancestor(exp.Values, exp.Select), exp.Values
        ):
            return "1" if expression.this else "0"

        return "(1 = 1)" if expression.this else "(1 = 0)"

    def is_sql(self, expression: exp.Is) -> str:
        negate = expression.args.get("negate")
        if isinstance(expression.expression, exp.Boolean):
            return self.binary(expression, "<>" if negate else "=")
        return self.binary(expression, "IS NOT" if negate else "IS")

    def createable_sql(self, expression: exp.Create, locations: defaultdict) -> str:
        sql = self.sql(expression, "this")
        properties = expression.args.get("properties")

        start = self._identifier_start
        if (
            not sql.startswith("#")
            and not sql.startswith(f"{start}#")
            and any(
                isinstance(prop, exp.TemporaryProperty)
                for prop in (properties.expressions if properties else [])
            )
        ):
            sql = f"{start}#{sql[len(start) :]}" if sql.startswith(start) else f"#{sql}"

        return sql

    def create_sql(self, expression: exp.Create) -> str:
        kind = expression.kind
        exists = expression.args.get("exists")
        if (
            exists
            or kind in ("VIEW", "FUNCTION")
            or (kind == "TABLE" and (expression.expression or expression.find(exp.LikeProperty)))
        ):
            copied = expression.copy()
            copied.parent = expression.parent
            expression = copied
            if exists:
                expression.set("exists", None)

        like_property = expression.find(exp.LikeProperty)
        if like_property:
            ctas_expression = like_property.this
        else:
            ctas_expression = expression.expression

        if kind == "VIEW":
            expression.this.set("catalog", None)
            with_ = expression.args.get("with_")
            if ctas_expression and with_:
                # We've already preprocessed the Create expression to bubble up any nested CTEs,
                # but CREATE VIEW actually requires the WITH clause to come after it so we need
                # to amend the AST by moving the CTEs to the CREATE VIEW statement's query.
                ctas_expression.set("with_", with_.pop())
        elif (
            kind == "FUNCTION"
            and isinstance(ctas_expression, exp.Return)
            and isinstance(body := ctas_expression.this.unnest(), exp.Query)
            and (with_ := expression.args.get("with_"))
        ):
            # Similar to the VIEW branch, the table-valued functions require the WITH clause
            # to stay inside the RETURN body, so we move back any CTEs that were bubbled up.
            body.set("with_", with_.pop())

        table = expression.find(exp.Table)

        # Convert CTAS statement to SELECT .. INTO ..
        if kind == "TABLE" and ctas_expression:
            if isinstance(ctas_expression, exp.UNWRAPPED_QUERIES):
                ctas_expression = ctas_expression.subquery()

            properties = expression.args.get("properties") or exp.Properties()
            is_temp = any(isinstance(p, exp.TemporaryProperty) for p in properties.expressions)

            select_into = exp.select("*").from_(exp.alias_(ctas_expression, "temp", table=True))
            select_into.set("into", exp.Into(this=table, temporary=is_temp))

            if like_property:
                select_into.limit(0, copy=False)

            sql = self.sql(select_into)
        else:
            sql = super().create_sql(expression)

        if exists:
            identifier = self.sql(exp.Literal.string(exp.table_name(table) if table else ""))
            sql_with_ctes = self.prepend_ctes(expression, sql)
            sql_literal = self.sql(exp.Literal.string(sql_with_ctes))
            if kind == "SCHEMA":
                return f"""IF NOT EXISTS (SELECT * FROM INFORMATION_SCHEMA.SCHEMATA WHERE SCHEMA_NAME = {identifier}) EXEC({sql_literal})"""
            elif kind == "TABLE":
                assert table
                where = exp.and_(
                    exp.column("TABLE_NAME").eq(table.name),
                    exp.column("TABLE_SCHEMA").eq(table.db) if table.db else None,
                    exp.column("TABLE_CATALOG").eq(table.catalog) if table.catalog else None,
                )
                return f"""IF NOT EXISTS (SELECT * FROM INFORMATION_SCHEMA.TABLES WHERE {where}) EXEC({sql_literal})"""
            elif kind == "INDEX":
                index = self.sql(exp.Literal.string(expression.this.text("this")))
                return f"""IF NOT EXISTS (SELECT * FROM sys.indexes WHERE object_id = object_id({identifier}) AND name = {index}) EXEC({sql_literal})"""
        elif expression.args.get("replace"):
            sql = sql.replace("CREATE OR REPLACE ", "CREATE OR ALTER ", 1)

        return self.prepend_ctes(expression, sql)

    @generator.unsupported_args("unlogged", "expressions")
    def into_sql(self, expression: exp.Into) -> str:
        if expression.args.get("temporary"):
            # If the Into expression has a temporary property, push this down to the Identifier
            table = expression.find(exp.Table)
            if table and isinstance(table.this, exp.Identifier):
                copied = expression.copy()
                copied.parent = expression.parent
                copied_table = copied.find(exp.Table)
                if copied_table and isinstance(copied_table.this, exp.Identifier):
                    copied_table.this.set("temporary", True)
                expression = copied

        return f"{self.seg('INTO')} {self.sql(expression, 'this')}"

    def count_sql(self, expression: exp.Count) -> str:
        func_name = "COUNT_BIG" if expression.args.get("big_int") else "COUNT"
        return rename_func(func_name)(self, expression)

    def countif_sql(self, expression: exp.CountIf) -> str:
        # T-SQL has no COUNT_IF, so count the rows where the predicate holds instead
        cond = expression.this
        is_distinct = isinstance(cond, exp.Distinct)
        if is_distinct:
            cond = seq_get(cond.expressions, 0)

        if cond is None:
            return self.func("COUNT")

        if_expr: exp.Expr = transforms.ensure_bools(
            exp.If(this=cond.copy(), true=exp.Literal.number(1), false=exp.null())
        )
        if is_distinct:
            if_expr = exp.Distinct(expressions=[if_expr])

        return self.func("COUNT", if_expr)

    def datediff_sql(self, expression: exp.DateDiff) -> str:
        func_name = "DATEDIFF_BIG" if expression.args.get("big_int") else "DATEDIFF"
        return date_delta_sql(func_name)(self, expression)

    def offset_sql(self, expression: exp.Offset) -> str:
        return f"{super().offset_sql(expression)} ROWS"

    def version_sql(self, expression: exp.Version) -> str:
        name = "SYSTEM_TIME" if expression.name == "TIMESTAMP" else expression.name
        this = f"FOR {name}"
        expr = expression.expression
        kind = expression.text("kind")
        if kind in ("FROM", "BETWEEN"):
            args = expr.expressions
            sep = "TO" if kind == "FROM" else "AND"
            expr_sql = f"{self.sql(seq_get(args, 0))} {sep} {self.sql(seq_get(args, 1))}"
        else:
            expr_sql = self.sql(expr)

        expr_sql = f" {expr_sql}" if expr_sql else ""
        return f"{this} {kind}{expr_sql}"

    def returnsproperty_sql(self, expression: exp.ReturnsProperty) -> str:
        table = expression.args.get("table")
        table = f"{table} " if table else ""
        return f"RETURNS {table}{self.sql(expression, 'this')}"

    def returning_sql(self, expression: exp.Returning) -> str:
        into = self.sql(expression, "into")
        into = self.seg(f"INTO {into}") if into else ""
        return f"{self.seg('OUTPUT')} {self.expressions(expression, flat=True)}{into}"

    def transaction_sql(self, expression: exp.Transaction) -> str:
        this = self.sql(expression, "this")
        this = f" {this}" if this else ""
        mark = self.sql(expression, "mark")
        mark = f" WITH MARK {mark}" if mark else ""
        return f"BEGIN TRANSACTION{this}{mark}"

    def commit_sql(self, expression: exp.Commit) -> str:
        this = self.sql(expression, "this")
        this = f" {this}" if this else ""
        durability = expression.args.get("durability")
        durability = (
            f" WITH (DELAYED_DURABILITY = {'ON' if durability else 'OFF'})"
            if durability is not None
            else ""
        )
        return f"COMMIT TRANSACTION{this}{durability}"

    def rollback_sql(self, expression: exp.Rollback) -> str:
        this = self.sql(expression, "this")
        this = f" {this}" if this else ""
        return f"ROLLBACK TRANSACTION{this}"

    def identifier_sql(self, expression: exp.Identifier) -> str:
        identifier = super().identifier_sql(expression)

        if expression.args.get("global_"):
            prefix = "##"
        elif expression.args.get("temporary"):
            prefix = "#"
        else:
            return identifier

        start = self._identifier_start
        if expression.quoted and identifier.startswith(start):
            return f"{start}{prefix}{identifier[len(start) :]}"

        return f"{prefix}{identifier}"

    def constraint_sql(self, expression: exp.Constraint) -> str:
        this = self.sql(expression, "this")
        expressions = self.expressions(expression, flat=True, sep=" ")
        return f"CONSTRAINT {this} {expressions}"

    def length_sql(self, expression: exp.Length) -> str:
        return self._uncast_text(expression, "LEN")

    def right_sql(self, expression: exp.Right) -> str:
        return self._uncast_text(expression, "RIGHT", self._left_right_length(expression))

    def left_sql(self, expression: exp.Left) -> str:
        return self._uncast_text(expression, "LEFT", self._left_right_length(expression))

    def _uncast_text(self, expression: exp.Expr, name: str, arg: exp.Expr | None = None) -> str:
        this = expression.this
        if isinstance(this, exp.Cast) and this.is_type(exp.DType.TEXT):
            this_sql = self.sql(this, "this")
        else:
            this_sql = self.sql(this)
        expression_sql = self.sql(arg) if arg is not None else self.sql(expression, "expression")
        return self.func(name, this_sql, expression_sql if expression_sql else None)

    def partition_sql(self, expression: exp.Partition) -> str:
        return f"WITH (PARTITIONS({self.expressions(expression, flat=True)}))"

    def alter_sql(self, expression: exp.Alter) -> str:
        actions = expression.args.get("actions") or []
        if len(actions) == 1 and isinstance(actions[0], exp.AlterRename):
            old_name = self.sql(exp.Literal.string(self.sql(expression.this)))
            new_name = self.sql(exp.Literal.string(actions[0].this.name))
            return f"EXEC sp_rename {old_name}, {new_name}"
        return super().alter_sql(expression)

    def drop_sql(self, expression: exp.Drop) -> str:
        if expression.args.get("kind") == "VIEW" and any(
            isinstance(table, exp.Expr) and table.args.get("catalog")
            for table in expression.args.get("tables") or []
        ):
            copied = expression.copy()
            copied.parent = expression.parent
            for table in copied.args.get("tables") or []:
                if isinstance(table, exp.Expr):
                    table.set("catalog", None)
            return super().drop_sql(copied)
        return super().drop_sql(expression)

    def options_modifier(self, expression: exp.Expr) -> str:
        options = self.expressions(expression, key="options")
        return f" OPTION{self.wrap(options)}" if options else ""

    def dpipe_sql(self, expression: exp.DPipe) -> str:
        return self.sql(reduce(lambda x, y: exp.Add(this=x, expression=y), expression.flatten()))

    def isascii_sql(self, expression: exp.IsAscii) -> str:
        return f"(PATINDEX(CONVERT(VARCHAR(MAX), 0x255b5e002d7f5d25) COLLATE Latin1_General_BIN, {self.sql(expression.this)}) = 0)"

    def columndef_sql(self, expression: exp.ColumnDef, sep: str = " ") -> str:
        this = super().columndef_sql(expression, sep)
        default = self.sql(expression, "default")
        default = f" = {default}" if default else ""
        output = self.sql(expression, "output")
        output = f" {output}" if output else ""
        return f"{this}{default}{output}"

    def coalesce_sql(self, expression: exp.Coalesce) -> str:
        func_name = "ISNULL" if expression.args.get("is_null") else "COALESCE"
        return rename_func(func_name)(self, expression)

    def storedprocedure_sql(self, expression: exp.StoredProcedure) -> str:
        this = self.sql(expression, "this")
        expressions = self.expressions(expression)
        expressions = (
            self.wrap(expressions) if expression.args.get("wrapped") else f" {expressions}"
        )
        return f"{this}{expressions}" if expressions.strip() != "" else this

    def ifblock_sql(self, expression: exp.IfBlock) -> str:
        this = self.sql(expression, "this")
        true = self.sql(expression, "true")
        true = f" {true}" if true else " "
        false = self.sql(expression, "false")
        false = f"; ELSE BEGIN {false}" if false else ""
        return f"IF {this} BEGIN{true}{false}"

    def whileblock_sql(self, expression: exp.WhileBlock) -> str:
        this = self.sql(expression, "this")
        body = self.sql(expression, "body")
        body = f" {body}" if body else " "
        return f"WHILE {this} BEGIN{body}"

    def execute_sql(self, expression: exp.Execute) -> str:
        this = self.sql(expression, "this")
        expressions = self.expressions(expression)
        expressions = f" {expressions}" if expressions else ""
        return_status = self.sql(expression, "return_status")
        return_status = f"{return_status} = " if return_status else ""
        return f"EXECUTE {return_status}{this}{expressions}"

    def executesql_sql(self, expression: exp.ExecuteSql) -> str:
        return self.execute_sql(expression)

    def lastday_sql(self, expression: exp.LastDay) -> str:
        unit_expr = expression.args.get("unit")
        if not unit_expr or (
            isinstance(unit_expr, (exp.Var, exp.Literal)) and unit_expr.name.upper() == "MONTH"
        ):
            return self.func("EOMONTH", expression.this)

        if not expression.this:
            return self.function_fallback_sql(expression)

        date_expr: exp.Expr = expression.this.copy()
        unwrapped_date = date_expr.unnest()
        if isinstance(unwrapped_date, exp.Null) or (
            isinstance(unwrapped_date, exp.Literal) and unwrapped_date.is_string
        ):
            date_expr = exp.cast(date_expr, exp.DType.DATE)
        dow = week_unit_to_dow(unit_expr)
        if dow is not None:
            shift = (8 - dow) % 7
            add_back = 6 - shift
            shifted: exp.Expr = (
                exp.DateAdd(
                    this=date_expr,
                    expression=exp.Literal.number(shift),
                    unit=exp.var("DAY"),
                )
                if shift
                else date_expr
            )
            trunc = exp.TimestampTrunc(this=shifted, unit=exp.var("ISO_WEEK"))
            res: exp.Expr = (
                exp.DateAdd(
                    this=trunc,
                    expression=exp.Literal.number(add_back),
                    unit=exp.var("DAY"),
                )
                if add_back
                else trunc
            )
            return self.sql(exp.cast(res, exp.DType.DATE))

        if isinstance(unit_expr, (exp.Var, exp.Literal)):
            unit = unit_expr.name.upper()
            if unit == "YEAR":
                trunc = exp.TimestampTrunc(this=date_expr, unit=exp.var("YEAR"))
                plus_one = exp.DateAdd(
                    this=trunc,
                    expression=exp.Literal.number(1),
                    unit=exp.var("YEAR"),
                )
                minus_one = exp.DateAdd(
                    this=plus_one,
                    expression=exp.Literal.number(-1),
                    unit=exp.var("DAY"),
                )
                return self.sql(exp.cast(minus_one, exp.DType.DATE))

            if unit == "QUARTER":
                trunc = exp.TimestampTrunc(this=date_expr, unit=exp.var("QUARTER"))
                plus_three = exp.DateAdd(
                    this=trunc,
                    expression=exp.Literal.number(3),
                    unit=exp.var("MONTH"),
                )
                minus_one = exp.DateAdd(
                    this=plus_three,
                    expression=exp.Literal.number(-1),
                    unit=exp.var("DAY"),
                )
                return self.sql(exp.cast(minus_one, exp.DType.DATE))

        self.unsupported(f"Unsupported date part '{unit_expr}' in LAST_DAY function")
        return self.function_fallback_sql(expression)

    def _date_sub_sql(self, expression: exp.DateSub | exp.DatetimeSub | exp.TimestampSub) -> str:
        if not expression.this or expression.expression is None:
            return self.function_fallback_sql(expression)

        amount: exp.Expr = expression.expression
        unit = unit_to_var(expression)
        if isinstance(amount, exp.Interval) and amount.this is not None:
            if not expression.args.get("unit") and amount.unit:
                unit = unit_to_var(amount)
            amount = amount.this

        cur = amount.unnest()
        if isinstance(cur, exp.Neg) and cur.this is not None:
            negated: exp.Expr = cur.this.copy()
        elif isinstance(cur, exp.Literal) and is_int(cur.name):
            negated = exp.Literal.number(-int(cur.name))
        elif cur.is_string:
            negated = exp.Neg(this=exp.cast(cur.copy(), exp.DType.INT))
        elif isinstance(cur, (exp.Column, exp.Func, exp.Literal, exp.Null)):
            negated = exp.Neg(this=cur.copy())
        else:
            negated = exp.Neg(this=exp.paren(cur.copy(), copy=False))

        return self.func("DATEADD", unit, negated, expression.this)

    def datesub_sql(self, expression: exp.DateSub) -> str:
        return self._date_sub_sql(expression)

    def datetimesub_sql(self, expression: exp.DatetimeSub) -> str:
        return self._date_sub_sql(expression)

    def timestampsub_sql(self, expression: exp.TimestampSub) -> str:
        return self._date_sub_sql(expression)

    def substring_sql(self, expression: exp.Substring) -> str:
        this = expression.this
        start = expression.args.get("start")
        length = expression.args.get("length")
        if not this or start is None:
            return self.func("SUBSTRING", this, start, length)

        zero_start = bool(expression.args.get("zero_start"))
        unwrapped_start = start
        while isinstance(unwrapped_start, exp.Paren):
            unwrapped_start = unwrapped_start.this

        start_expr: exp.Expr = start
        if length is None:
            # T-SQL SUBSTRING requires 3 args; clamp start >= 1 so virtual start <= 0
            # does not consume the supplied LEN(this) budget before index 1.
            if unwrapped_start and unwrapped_start.is_int:
                val = unwrapped_start.to_py()
                if zero_start and val < 0:
                    len_expr = exp.Length(this=this.copy())
                    shifted = len_expr if val == -1 else len_expr - (-(val + 1))
                    start_expr = exp.If(
                        this=shifted.copy() < 1,
                        true=exp.Literal.number(1),
                        false=shifted,
                    )
                elif val < 1:
                    start_expr = exp.Literal.number(1)
            elif zero_start:
                shifted = exp.Length(this=this.copy()) + 1 + start.copy()
                start_expr = (
                    exp.case()
                    .when(
                        exp.and_(start.copy() < 0, shifted.copy() >= 1, copy=False),
                        shifted,
                    )
                    .when(start.copy() <= 0, exp.Literal.number(1))
                    .else_(start.copy())
                )
            else:
                start_expr = exp.If(
                    this=start.copy() < 1,
                    true=exp.Literal.number(1),
                    false=start.copy(),
                )
            length_expr: exp.Expr = exp.Length(this=this.copy())
        else:
            if zero_start:
                if unwrapped_start and unwrapped_start.is_int:
                    val = unwrapped_start.to_py()
                    if val == 0:
                        start_expr = exp.Literal.number(1)
                    elif val < 0:
                        len_expr = exp.Length(this=this.copy())
                        start_expr = len_expr if val == -1 else len_expr - (-(val + 1))
                else:
                    start_expr = (
                        exp.case()
                        .when(start.copy().eq(0), exp.Literal.number(1))
                        .when(start.copy() < 0, exp.Length(this=this.copy()) + 1 + start.copy())
                        .else_(start.copy())
                    )

            length_expr = length
            if zero_start:
                unwrapped_length = length
                while isinstance(unwrapped_length, exp.Paren):
                    unwrapped_length = unwrapped_length.this
                if unwrapped_length and unwrapped_length.is_int:
                    if unwrapped_length.to_py() < 0:
                        length_expr = exp.Literal.number(0)
                else:
                    length_expr = exp.If(
                        this=length.copy() < 0,
                        true=exp.Literal.number(0),
                        false=length.copy(),
                    )

        return self.func("SUBSTRING", this, start_expr, length_expr)

    def round_sql(self, expression: exp.Round) -> str:
        this = expression.this
        if this is None:
            return self.function_fallback_sql(expression)

        decimals = expression.args.get("decimals")
        truncate = expression.args.get("truncate")
        trunc_out: exp.Expr | None = truncate.copy() if truncate is not None else None

        if truncate is not None:
            unwrapped: exp.Expr | None = truncate
            while isinstance(unwrapped, exp.Paren):
                unwrapped = unwrapped.this
            if unwrapped is not None and unwrapped.is_string:
                if unwrapped.name.upper() not in (
                    "ROUND_HALF_AWAY_FROM_ZERO",
                    "HALF_AWAY_FROM_ZERO",
                ):
                    self.unsupported(
                        f"T-SQL ROUND does not support rounding mode {unwrapped.name!r}."
                    )
                trunc_out = None

        decimals_out = decimals.copy() if decimals is not None else exp.Literal.number(0)
        return super().round_sql(
            exp.Round(
                this=this.copy(),
                decimals=decimals_out,
                truncate=trunc_out,
                negative_decimals_are_zero=expression.args.get("negative_decimals_are_zero"),
            )
        )

    def add_sql(self, expression: exp.Add) -> str:
        return date_arith_binary_sql(self, expression, "+")

    def sub_sql(self, expression: exp.Sub) -> str:
        return date_arith_binary_sql(self, expression, "-")

    def _ceil_floor_power_base(self) -> exp.Expr:
        return exp.cast(exp.Literal.number(10), exp.DType.DOUBLE)

    def _cbrt_power_base(self, expression: exp.Expr) -> exp.Expr:
        return exp.Abs(this=exp.cast(expression, exp.DType.DOUBLE, copy=False))

    def ceil_sql(self, expression: exp.Ceil) -> str:
        if (
            expression.args.get("decimals") is not None
            and expression.this is not None
            and not expression.args.get("to")
        ):
            return self.ceil_floor(expression)
        return self.func("CEILING", expression.this)

    def _is_boolean_predicate_context(self, expression: exp.Expr) -> bool:
        node: exp.Expr = expression
        parent = node.parent
        while isinstance(parent, exp.Paren):
            node = parent
            parent = node.parent

        return (
            isinstance(
                parent,
                (
                    exp.Where,
                    exp.Having,
                    exp.Qualify,
                    exp.Connector,
                    exp.Not,
                    exp.Check,
                    exp.CheckColumnConstraint,
                ),
            )
            or (
                isinstance(parent, exp.If)
                and (node is parent.this or node.arg_key == "this")
                and not (isinstance(parent.parent, exp.Case) and parent.parent.this is not None)
            )
            or (
                isinstance(parent, (exp.Join, exp.Merge))
                and (node is parent.args.get("on") or node.arg_key == "on")
            )
            or (
                isinstance(parent, exp.When)
                and (node is parent.args.get("condition") or node.arg_key == "condition")
            )
        )

    def _non_special_float_predicate_sql(self, expression: exp.IsNan | exp.IsInf) -> str:
        this = expression.this
        if this is None:
            return self.function_fallback_sql(expression)

        arg: exp.Expr = this.copy()
        if isinstance(arg, (exp.Connector, exp.Predicate, exp.Not)):
            arg = exp.paren(arg, copy=False)

        result: exp.Expr = (
            exp.case()
            .when(arg.is_(exp.null()), exp.null())
            .else_(exp.cast(exp.Literal.number(0), exp.DType.BOOLEAN))
        )
        if self._is_boolean_predicate_context(expression):
            result = self._wrap_predicate(
                expression,
                exp.EQ(this=result, expression=exp.Literal.number(1)),
            )
        return self.sql(result)

    def isnan_sql(self, expression: exp.IsNan) -> str:
        return self._non_special_float_predicate_sql(expression)

    def isinf_sql(self, expression: exp.IsInf) -> str:
        return self._non_special_float_predicate_sql(expression)

    def nanvl_sql(self, expression: exp.Nanvl) -> str:
        this = expression.this
        expr = expression.expression
        if this is None or expr is None:
            return self.function_fallback_sql(expression)

        return self.sql(exp.case().when(exp.false(), expr.copy()).else_(this.copy()))

    def _bool_func_sql(self, expression: exp.Boolnot | exp.Booland | exp.Boolor) -> str:
        cond = self._bool_cond_expr(expression)
        if cond is None:
            return self.function_fallback_sql(expression)

        if self._is_boolean_predicate_context(expression):
            if isinstance(expression, (exp.Booland, exp.Boolor)):
                if not isinstance(expression.parent, exp.Paren):
                    cond = exp.paren(cond, copy=False)
            else:
                cond = self._wrap_predicate(expression, cond)
            return self.sql(cond)

        not_cond = exp.not_(
            cond.copy() if isinstance(cond, exp.Paren) else exp.paren(cond.copy(), copy=False),
            copy=False,
        )
        return self.sql(
            exp.case()
            .when(cond, exp.cast(exp.Literal.number(1), exp.DType.BOOLEAN))
            .when(not_cond, exp.cast(exp.Literal.number(0), exp.DType.BOOLEAN))
        )

    def boolnot_sql(self, expression: exp.Boolnot) -> str:
        return self._bool_func_sql(expression)

    def booland_sql(self, expression: exp.Booland) -> str:
        return self._bool_func_sql(expression)

    def boolor_sql(self, expression: exp.Boolor) -> str:
        return self._bool_func_sql(expression)

    def _wrap_tsql_bool_expr(self, context_node: exp.Expr, expr: exp.Expr) -> str:
        if self._is_boolean_predicate_context(context_node):
            return self.sql(
                self._wrap_predicate(
                    context_node,
                    exp.EQ(this=expr, expression=exp.Literal.number(1)),
                )
            )
        return self.sql(exp.cast(expr, exp.DType.BOOLEAN))

    def _logical_agg_sql(self, expression: exp.LogicalOr | exp.LogicalAnd) -> str:
        context_node: exp.Expr = expression
        while (
            isinstance(context_node.parent, (exp.Filter, exp.IgnoreNulls))
            and context_node.arg_key == "this"
        ):
            context_node = context_node.parent
        agg_expr = transforms.ensure_bools(build_logical_agg_max_min(expression, case_when=True))
        return self._wrap_tsql_bool_expr(context_node, agg_expr)

    def logicalor_sql(self, expression: exp.LogicalOr) -> str:
        return self._logical_agg_sql(expression)

    def logicaland_sql(self, expression: exp.LogicalAnd) -> str:
        return self._logical_agg_sql(expression)

    def ignorenulls_sql(self, expression: exp.IgnoreNulls) -> str:
        inner: exp.Expr | None = expression.this
        while isinstance(inner, (exp.Filter, exp.IgnoreNulls)):
            inner = inner.this
        if isinstance(inner, (exp.LogicalOr, exp.LogicalAnd)):
            return self.sql(expression.this)
        return super().ignorenulls_sql(expression)

    def window_sql(self, expression: exp.Window) -> str:
        this = expression.this
        filter_cond: exp.Expr | None = None
        while isinstance(this, (exp.Filter, exp.IgnoreNulls)):
            if isinstance(this, exp.Filter) and isinstance(this.expression, exp.Where):
                if filter_cond is None:
                    filter_cond = this.expression.this
                else:
                    filter_cond = exp.and_(filter_cond, this.expression.this)
            this = this.this

        if isinstance(this, (exp.LogicalOr, exp.LogicalAnd)) and expression.text("over") != "KEEP":
            agg_expr = transforms.ensure_bools(
                build_logical_agg_max_min(this, case_when=True, filter_cond=filter_cond)
            )
            win_copy = expression.copy()
            win_copy.set("this", agg_expr)
            return self._wrap_tsql_bool_expr(expression, win_copy)

        return super().window_sql(expression)

    def getbit_sql(self, expression: exp.Getbit) -> str:
        if expression.args.get("zero_is_msb"):
            self.unsupported("T-SQL GET_BIT uses 0-based LSB indexing, not MSB.")
        return self.func("GET_BIT", expression.this, expression.expression)
