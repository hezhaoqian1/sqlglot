from __future__ import annotations

import typing as t

from sqlglot import exp, generator, transforms
from sqlglot.dialects.dialect import (
    DATETIME_LITERAL_RE,
    any_value_to_max_sql,
    arrow_json_extract_sql,
    count_if_to_count,
    date_arith_binary_sql,
    generate_series_sql,
    getbit_bitwise_sql,
    groupconcat_sql,
    is_date_only_expr,
    is_json_expr,
    logical_agg_to_max_min,
    no_ilike_sql,
    no_pivot_sql,
    no_tablesample_sql,
    no_trycast_sql,
    object_agg_not_null_filter,
    rename_func,
    strposition_sql,
    week_unit_to_dow,
)
from sqlglot.generator import unsupported_args
from sqlglot.optimizer.helpers import projection_has_aggregate
from sqlglot.parsers.sqlite import SQLITE_NOW
from sqlglot.tokens import TokenType

DATETIME_TYPES = (
    exp.DType.DATETIME,
    exp.DType.TIMESTAMP,
    exp.DType.TIMESTAMPNTZ,
    exp.DType.TIMESTAMPTZ,
    exp.DType.TIMESTAMPLTZ,
)
DATE_PART_FORMATS = {
    "YEAR": "%Y",
    "MONTH": "%m",
    "DAY": "%d",
    "DOY": "%j",
    "DAYOFYEAR": "%j",
    "QUARTER": "%m",
}
SQLITE_ISO_UNIX_FORMATS = {
    "'%Y-%m-%d'",
    "'%Y-%m-%d %H:%M:%S'",
    "'%Y-%m-%d %T'",
    "'%Y-%m-%dT%H:%M:%S'",
    "'%Y-%m-%d %H:%M'",
    "'%Y-%m-%dT%H:%M'",
}


def _transform_create(expression: exp.Expr) -> exp.Expr:
    """Move primary key to a column and place auto_increment after it."""
    schema = expression.this

    if isinstance(expression, exp.Create) and isinstance(schema, exp.Schema):
        defs: dict[str, exp.ColumnDef] = {}
        primary_key = None

        for e in schema.expressions:
            if isinstance(e, exp.ColumnDef):
                defs[e.name.lower()] = e
            elif isinstance(e, exp.PrimaryKey):
                primary_key = e

        inline_pk_col: str | None = None
        inline_pk_desc: bool | None = None
        if (
            primary_key
            and len(primary_key.expressions) == 1
            and not primary_key.args.get("options")
            and not (
                isinstance(include := primary_key.args.get("include"), exp.Expr)
                and include.expressions
            )
        ):
            pk_expr = primary_key.expressions[0]
            if (
                isinstance(pk_expr, exp.Ordered)
                and isinstance(pk_expr.this, (exp.Column, exp.Identifier))
                and not pk_expr.args.get("nulls_first")
            ):
                pk_key = pk_expr.this.name.lower()
                if pk_key in defs:
                    inline_pk_col = pk_key
                    inline_pk_desc = pk_expr.args.get("desc")
            elif isinstance(pk_expr, (exp.Column, exp.Identifier)):
                pk_key = pk_expr.name.lower()
                if pk_key in defs:
                    inline_pk_col = pk_key

        needs_reorder = False
        if inline_pk_col is None:
            for column in defs.values():
                pk_idx = -1
                ai_idx = -1
                for i, constraint in enumerate(column.constraints):
                    if isinstance(constraint.kind, exp.PrimaryKeyColumnConstraint):
                        pk_idx = i
                    elif isinstance(constraint.kind, exp.AutoIncrementColumnConstraint):
                        ai_idx = i
                if 0 <= ai_idx < pk_idx:
                    needs_reorder = True
                    break

        if inline_pk_col is not None or needs_reorder:
            copied = expression.copy()
            copied.parent = expression.parent
            copied_schema = copied.this
            assert isinstance(copied_schema, exp.Schema)
            copied_defs: dict[str, exp.ColumnDef] = {}
            copied_pk = None
            for e in copied_schema.expressions:
                if isinstance(e, exp.ColumnDef):
                    copied_defs[e.name.lower()] = e
                elif isinstance(e, exp.PrimaryKey):
                    copied_pk = e

            if inline_pk_col is not None and copied_pk is not None:
                pk_constraint = exp.PrimaryKeyColumnConstraint(desc=inline_pk_desc)
                copied_defs[inline_pk_col].append(
                    "constraints", exp.ColumnConstraint(kind=pk_constraint)
                )
                copied_schema.expressions.remove(copied_pk)

            for column in copied_defs.values():
                primary_key_index = -1
                auto_increment = None
                auto_increment_index = -1

                for i, constraint in enumerate(column.constraints):
                    if isinstance(constraint.kind, exp.PrimaryKeyColumnConstraint):
                        primary_key_index = i
                    elif isinstance(constraint.kind, exp.AutoIncrementColumnConstraint):
                        auto_increment = constraint
                        auto_increment_index = i

                if auto_increment is not None and 0 <= auto_increment_index < primary_key_index:
                    column.constraints.remove(auto_increment)
                    column.constraints.insert(primary_key_index, auto_increment)

            return copied

    return expression


def _generated_to_auto_increment(expression: exp.Expr) -> exp.Expr:
    if not isinstance(expression, exp.ColumnDef):
        return expression

    generated = expression.find(exp.GeneratedAsIdentityColumnConstraint)

    # Only rewrite true identity columns. Expression-bearing forms are computed
    # columns (GENERATED ALWAYS AS (expr)) and must keep their expression.
    if generated and generated.expression is None:
        t.cast(exp.ColumnConstraint, generated.parent).pop()

        not_null = expression.find(exp.NotNullColumnConstraint)
        if not_null:
            t.cast(exp.ColumnConstraint, not_null.parent).pop()

        expression.append(
            "constraints", exp.ColumnConstraint(kind=exp.AutoIncrementColumnConstraint())
        )

    return expression


def _extract_int_literal(expr: exp.Expr) -> int | None:
    sign = 1
    cur: exp.Expr | None = expr
    while True:
        if isinstance(cur, exp.Paren):
            cur = cur.this
        elif isinstance(cur, exp.Neg):
            sign = -sign
            cur = cur.this
        else:
            break
    if cur is not None and cur.is_int:
        return sign * int(cur.to_py())
    return None


def _parenthesize_for_dpipe(expr: exp.Expr) -> exp.Expr:
    if isinstance(expr, (exp.Binary, exp.Unary)) and not isinstance(expr, (exp.DPipe, exp.Paren)):
        return exp.paren(expr, copy=False)
    return expr


def _negate_expr(expr: exp.Expr) -> exp.Expr:
    if isinstance(expr, (exp.Binary, exp.Unary)) and not isinstance(expr, exp.Paren):
        return exp.Neg(this=exp.paren(expr, copy=False))
    return exp.Neg(this=expr)


def _is_sqlite_aggregate(func: exp.AggFunc) -> bool:
    # SQLite's MIN and MAX are scalar when called with multiple arguments.
    return not isinstance(func, (exp.Min, exp.Max)) or (
        not func.expressions and func.args.get("count") is None
    )


def _has_aggregate_projection(select: exp.Select) -> bool:
    # SQLite requires a projected aggregate outside any window to allow ungrouped HAVING.
    if select.args.get("having"):
        return any(
            isinstance(node, exp.AggFunc) and _is_sqlite_aggregate(node)
            for projection in select.selects
            for node in projection.walk(prune=lambda n: isinstance(n, (exp.Query, exp.Window)))
        )

    return any(
        projection_has_aggregate(
            p, select.args.get("windows"), aggregate_filter=_is_sqlite_aggregate
        )
        for p in select.selects
    )


class SQLiteGenerator(generator.Generator):
    SELECT_KINDS = ()
    TRY_SUPPORTED = False
    SUPPORTS_UESCAPE = False
    SUPPORTS_DECODE_CASE = False
    SUPPORTS_NANVL = False
    SET_OP_PARENTHESIZED_OPERANDS = False

    AFTER_HAVING_MODIFIER_TRANSFORMS = generator.AFTER_HAVING_MODIFIER_TRANSFORMS

    DAYOFWEEK_ZERO_BASED = True
    EXTRACT_DOW_IS_ZERO_BASED = False
    JOIN_HINTS = False
    TABLE_HINTS = False
    QUERY_HINTS = False
    NVL2_SUPPORTED = False
    JSON_PATH_BRACKETED_KEY_SUPPORTED = False
    SUPPORTS_CREATE_TABLE_LIKE = False
    SUPPORTS_TABLE_ALIAS_COLUMNS = False
    SUPPORTS_TO_NUMBER = False
    SUPPORTS_WINDOW_EXCLUDE = True
    EXCEPT_INTERSECT_SUPPORT_ALL_CLAUSE = False
    SUPPORTS_MEDIAN = False
    SUPPORTS_CBRT = False
    SUPPORTS_COT = False
    FLAT_BITWISE_PRECEDENCE = True
    JSON_KEY_VALUE_PAIR_SEP = ","
    PARSE_JSON_NAME: str | None = None

    SUPPORTED_JSON_PATH_PARTS = {
        exp.JSONPathKey,
        exp.JSONPathRoot,
        exp.JSONPathSubscript,
    }

    TYPE_MAPPING = {
        **{k: v for k, v in generator.Generator.TYPE_MAPPING.items() if k != exp.DType.BLOB},
        exp.DType.BOOLEAN: "INTEGER",
        exp.DType.TINYINT: "INTEGER",
        exp.DType.SMALLINT: "INTEGER",
        exp.DType.INT: "INTEGER",
        exp.DType.BIGINT: "INTEGER",
        exp.DType.FLOAT: "REAL",
        exp.DType.DOUBLE: "REAL",
        exp.DType.DECIMAL: "REAL",
        exp.DType.CHAR: "TEXT",
        exp.DType.NCHAR: "TEXT",
        exp.DType.VARCHAR: "TEXT",
        exp.DType.NVARCHAR: "TEXT",
        exp.DType.BINARY: "BLOB",
        exp.DType.VARBINARY: "BLOB",
    }

    def nullsafeeq_sql(self, expression: exp.NullSafeEQ) -> str:
        return self.binary(expression, "IS")

    def nullsafeneq_sql(self, expression: exp.NullSafeNEQ) -> str:
        return self.binary(expression, "IS NOT")

    TOKEN_MAPPING = {
        TokenType.AUTO_INCREMENT: "AUTOINCREMENT",
    }

    TRANSFORMS = {
        **generator.Generator.TRANSFORMS,
        exp.AnyValue: any_value_to_max_sql,
        exp.ByteLength: rename_func("OCTET_LENGTH"),
        exp.Chr: rename_func("CHAR"),
        exp.CountIf: count_if_to_count,
        exp.Create: transforms.preprocess([_transform_create]),
        exp.CurrentDate: lambda *_: "CURRENT_DATE",
        exp.CurrentTime: lambda *_: "CURRENT_TIME",
        exp.CurrentTimestamp: lambda *_: "CURRENT_TIMESTAMP",
        exp.CurrentVersion: lambda *_: "SQLITE_VERSION()",
        exp.ColumnDef: transforms.preprocess([_generated_to_auto_increment]),
        exp.DateStrToDate: lambda self, e: self.sql(e, "this"),
        exp.If: rename_func("IIF"),
        exp.ILike: no_ilike_sql,
        exp.JSONArrayAgg: unsupported_args("order", "null_handling", "return_type", "strict")(
            rename_func("JSON_GROUP_ARRAY")
        ),
        exp.JSONObjectAgg: lambda self, e: self._jsonobject_sql(e, name="JSON_GROUP_OBJECT"),
        exp.Levenshtein: unsupported_args("ins_cost", "del_cost", "sub_cost", "max_dist")(
            rename_func("EDITDIST3")
        ),
        exp.LogicalOr: logical_agg_to_max_min,
        exp.LogicalAnd: logical_agg_to_max_min,
        exp.Pivot: no_pivot_sql,
        exp.RegexpLike: lambda self, e: self.binary(e, "REGEXP"),
        exp.Select: transforms.preprocess(
            [
                transforms.eliminate_distinct_on,
                transforms.eliminate_qualify,
                transforms.eliminate_semi_and_anti_joins,
            ]
        ),
        exp.StrPosition: lambda self, e: strposition_sql(self, e, func_name="INSTR"),
        exp.TableSample: no_tablesample_sql,
        exp.TimeStrToTime: lambda self, e: self.sql(e, "this"),
        exp.TimeToStr: lambda self, e: self.func("STRFTIME", self.format_time(e), e.this),
        exp.TryCast: no_trycast_sql,
        exp.TsOrDsToTimestamp: lambda self, e: self.sql(e, "this"),
    }

    # SQLite doesn't generally support CREATE TABLE .. properties
    # https://www.sqlite.org/lang_createtable.html
    PROPERTIES_LOCATION = {
        **{
            prop: exp.Properties.Location.UNSUPPORTED
            for prop in generator.Generator.PROPERTIES_LOCATION
        },
        # There are a few exceptions (e.g. temporary tables) which are supported or
        # can be transpiled to SQLite, so we explicitly override them accordingly
        exp.LikeProperty: exp.Properties.Location.POST_SCHEMA,
        exp.ModuleProperty: exp.Properties.Location.POST_SCHEMA,
        exp.StrictProperty: exp.Properties.Location.POST_SCHEMA,
        exp.TemporaryProperty: exp.Properties.Location.POST_CREATE,
        exp.VirtualProperty: exp.Properties.Location.POST_CREATE,
        exp.WithoutRowidProperty: exp.Properties.Location.POST_SCHEMA,
    }

    LIMIT_FETCH = "LIMIT"

    def root_properties(self, properties: exp.Properties) -> str:
        return self.expressions(properties, indent=False, sep=", ")

    def group_sql(self, expression: exp.Group) -> str:
        if any(isinstance(e, exp.Tuple) and not e.expressions for e in expression.expressions):
            select = expression.parent
            if (
                len(expression.expressions) == 1
                and not any(
                    expression.args.get(k) for k in ("grouping_sets", "cube", "rollup", "totals")
                )
                and isinstance(select, exp.Select)
                and _has_aggregate_projection(select)
            ):
                return ""

            self.unsupported("SQLite does not support GROUP BY ()")

        return super().group_sql(expression)

    def offset_limit_modifiers(
        self, expression: exp.Expr, fetch: bool, limit: exp.Fetch | exp.Limit | None
    ) -> list[str]:
        if expression.args.get("offset") and (
            not limit or (isinstance(limit, exp.Limit) and limit.is_limit_all)
        ):
            limit = exp.Limit(expression=exp.Literal.number(-1))
        return super().offset_limit_modifiers(expression, fetch, limit)

    def subquery_sql(self, expression: exp.Subquery, sep: str = " AS ") -> str:
        if any(expression.args.get(key) for key in ("order", "limit", "offset")):
            query = expression.this
            keys = ("order", "limit", "offset", "with_")
            # Merge grouping modifiers unless doing so would overwrite an inner clause.
            if any(expression.args.get(key) and query.args.get(key) for key in keys):
                query = exp.select("*").from_(query.subquery(copy=False), copy=False)
            for key in keys:
                if value := expression.args.get(key):
                    query.set(key, value.pop())
            return self.sql(query)

        return super().subquery_sql(expression, sep=sep)

    def autoincrementcolumnconstraint_sql(
        self, expression: exp.AutoIncrementColumnConstraint
    ) -> str:
        column = expression.find_ancestor(exp.ColumnDef)
        if column and column.find(exp.PrimaryKeyColumnConstraint):
            return super().autoincrementcolumnconstraint_sql(expression)

        self.unsupported("SQLite AUTOINCREMENT requires an INTEGER PRIMARY KEY")
        return ""

    def insert_sql(self, expression: exp.Insert) -> str:
        if expression.args.get("ignore"):
            expression.set("ignore", False)
            expression.set("alternative", "IGNORE")

        return super().insert_sql(expression)

    def rand_sql(self, expression: exp.Rand) -> str:
        random = self.func("RANDOM", expression.this)
        if any(expression.args.values()):
            return random

        # Keep 53 bits so even the largest draw is exactly representable and strictly below 1 after division.
        return f"(CAST({random} & 9007199254740991 AS REAL) / 9007199254740992)"

    @unsupported_args("padside")
    def bitwisexor_sql(self, expression: exp.BitwiseXor) -> str:
        this = expression.this
        rhs = expression.expression
        if this is None or rhs is None:
            return self.binary(expression, "^")

        lhs: exp.Expr = this.copy()
        if isinstance(lhs, (exp.Binary, exp.Not, exp.Predicate)):
            lhs = exp.paren(lhs, copy=False)

        right: exp.Expr = rhs.copy()
        if isinstance(right, (exp.Binary, exp.Not, exp.Predicate)):
            right = exp.paren(right, copy=False)

        result: exp.Expr = exp.BitwiseAnd(
            this=exp.paren(exp.BitwiseOr(this=lhs, expression=right), copy=False),
            expression=exp.BitwiseNot(
                this=exp.paren(exp.BitwiseAnd(this=lhs.copy(), expression=right.copy()), copy=False)
            ),
        )
        parent = expression.parent
        if isinstance(parent, (exp.Unary, exp.Binary)) and not isinstance(
            parent, (exp.Paren, exp.Predicate, exp.Connector)
        ):
            result = exp.paren(result, copy=False)
        return self.sql(result)

    def bitwiseandagg_sql(self, expression: exp.BitwiseAndAgg) -> str:
        self.unsupported("BITWISE_AND aggregation is not supported in SQLite")
        return self.function_fallback_sql(expression)

    def bitwiseoragg_sql(self, expression: exp.BitwiseOrAgg) -> str:
        self.unsupported("BITWISE_OR aggregation is not supported in SQLite")
        return self.function_fallback_sql(expression)

    def bitwisexoragg_sql(self, expression: exp.BitwiseXorAgg) -> str:
        self.unsupported("BITWISE_XOR aggregation is not supported in SQLite")
        return self.function_fallback_sql(expression)

    def jsonextract_sql(self, expression: exp.JSONExtract) -> str:
        if expression.expressions:
            return self.function_fallback_sql(expression)
        return arrow_json_extract_sql(self, expression)

    def jsonextractscalar_sql(self, expression: exp.JSONExtractScalar) -> str:
        if expression.args.get("json_subtype"):
            # json_extract() keeps the JSON subtype on object/array results;
            # ->> strips it, observable when the result feeds another JSON function
            return self.func("JSON_EXTRACT", expression.this, expression.expression)
        if (
            expression.args.get("scalar_only") is True
            and expression.this
            and expression.expression
            and not expression.expressions
        ):
            json_type = exp.JSONType(
                this=expression.this.copy(), expression=expression.expression.copy()
            )
            extract = self._json_scalar_extract(expression.this, expression.expression)
            as_text = exp.cast(extract.copy(), exp.DType.TEXT)
            return self.sql(
                exp.case(json_type)
                .when(exp.Literal.string("text"), extract)
                .when(exp.Literal.string("integer"), as_text)
                .when(exp.Literal.string("real"), as_text.copy())
                .when(exp.Literal.string("true"), exp.Literal.string("true"))
                .when(exp.Literal.string("false"), exp.Literal.string("false"))
            )
        return arrow_json_extract_sql(self, expression)

    def _json_scalar_extract(
        self, expression: exp.Expr, path: exp.Expr | None = None
    ) -> exp.JSONExtractScalar:
        this = expression.copy()
        if not isinstance(this, exp.Paren):
            unwrapped: exp.Expr | None = this
            while isinstance(unwrapped, exp.ParseJSON) and unwrapped.args.get("safe") is not True:
                unwrapped = unwrapped.this
            if isinstance(unwrapped, (exp.Binary, exp.Unary)) and not isinstance(
                unwrapped, exp.Paren
            ):
                this = exp.paren(this, copy=False)
        return exp.JSONExtractScalar(
            this=this,
            expression=path.copy() if path else exp.JSONPath(expressions=[exp.JSONPathRoot()]),
        )

    def string_sql(self, expression: exp.String) -> str:
        if not expression.args.get("zone") and is_json_expr(expression.this):
            extract: exp.Expr = self._json_scalar_extract(expression.this)
            if isinstance(
                expression.parent, (exp.Binary, exp.Bracket, exp.In, exp.Unary)
            ) and not isinstance(expression.parent, exp.Paren):
                extract = exp.paren(extract, copy=False)
            return self.sql(extract)
        return super().string_sql(expression)

    def int64_sql(self, expression: exp.Int64) -> str:
        if not expression.this:
            return self.function_fallback_sql(expression)
        return self.sql(exp.cast(self._json_scalar_extract(expression.this), exp.DType.BIGINT))

    @unsupported_args("expression")
    def float64_sql(self, expression: exp.Float64) -> str:
        if not expression.this:
            return self.function_fallback_sql(expression)
        return self.sql(exp.cast(self._json_scalar_extract(expression.this), exp.DType.DOUBLE))

    def jsonbool_sql(self, expression: exp.JSONBool) -> str:
        if not expression.this:
            return self.function_fallback_sql(expression)
        return self.sql(exp.cast(self._json_scalar_extract(expression.this), exp.DType.BOOLEAN))

    def jsontype_sql(self, expression: exp.JSONType) -> str:
        if expression.args.get("standard") is True and expression.this:
            raw = exp.JSONType(
                this=expression.this.copy(),
                expression=expression.expression.copy() if expression.expression else None,
            )
            return self.sql(
                exp.case(raw)
                .when(exp.Literal.string("object"), exp.Literal.string("object"))
                .when(exp.Literal.string("array"), exp.Literal.string("array"))
                .when(exp.Literal.string("text"), exp.Literal.string("string"))
                .when(exp.Literal.string("integer"), exp.Literal.string("number"))
                .when(exp.Literal.string("real"), exp.Literal.string("number"))
                .when(exp.Literal.string("true"), exp.Literal.string("boolean"))
                .when(exp.Literal.string("false"), exp.Literal.string("boolean"))
                .when(exp.Literal.string("null"), exp.Literal.string("null"))
            )
        return self.function_fallback_sql(expression)

    def typeof_sql(self, expression: exp.Typeof) -> str:
        if expression.args.get("variant") is True and is_json_expr(
            expression.this, include_variant=True
        ):
            return self.sql(
                exp.case(exp.JSONType(this=expression.this.copy()))
                .when(exp.Literal.string("object"), exp.Literal.string("OBJECT"))
                .when(exp.Literal.string("array"), exp.Literal.string("ARRAY"))
                .when(exp.Literal.string("text"), exp.Literal.string("VARCHAR"))
                .when(exp.Literal.string("integer"), exp.Literal.string("INTEGER"))
                .when(exp.Literal.string("real"), exp.Literal.string("DOUBLE"))
                .when(exp.Literal.string("true"), exp.Literal.string("BOOLEAN"))
                .when(exp.Literal.string("false"), exp.Literal.string("BOOLEAN"))
                .when(exp.Literal.string("null"), exp.Literal.string("NULL_VALUE"))
            )
        return self.function_fallback_sql(expression)

    def parsejson_sql(self, expression: exp.ParseJSON) -> str:
        arg = expression.this
        if expression.args.get("safe") is True and arg:
            return self.sql(
                exp.case()
                .when(exp.func("json_valid", arg.copy()), exp.cast(arg.copy(), exp.DType.JSON))
                .else_(exp.null())
            )
        return super().parsejson_sql(expression)

    def arraysize_sql(self, expression: exp.ArraySize) -> str:
        if not expression.expression and is_json_expr(expression.this, include_variant=True):
            return self.sql(
                exp.case().when(
                    exp.JSONType(this=expression.this.copy()).eq(exp.Literal.string("array")),
                    exp.func("JSON_ARRAY_LENGTH", expression.this.copy()),
                )
            )
        return super().arraysize_sql(expression)

    def _objectagg_val_arg(self, value: exp.Expr) -> exp.Expr:
        val_expr = value.this if isinstance(value, exp.Order) else value
        val_arg: exp.Expr = value.copy()
        if (
            val_expr is not None
            and is_json_expr(val_expr, include_variant=True)
            and not (isinstance(val_expr, exp.ParseJSON) and val_expr.args.get("safe") is True)
            and not (isinstance(val_expr, exp.Cast) and val_expr.is_type(exp.DType.JSON))
        ):
            wrapped: exp.Expr = exp.cast(val_expr.copy(), exp.DType.JSON)
            if isinstance(value, exp.Order):
                val_arg = value.copy()
                val_arg.set("this", wrapped)
            else:
                val_arg = wrapped
        return val_arg

    def _objectagg_sql(
        self, expression: exp.ObjectAgg, filter_condition: exp.Expr | None = None
    ) -> str | None:
        key, value = expression.this, expression.expression
        if not key or not value or (isinstance(value, exp.Order) and not value.this):
            return None

        val_arg = self._objectagg_val_arg(value)
        return self.sql(
            exp.Filter(
                this=exp.JSONObjectAgg(expressions=[key.copy(), val_arg]),
                expression=exp.Where(
                    this=object_agg_not_null_filter(key, value, extra=filter_condition)
                ),
            )
        )

    def objectagg_sql(self, expression: exp.ObjectAgg) -> str:
        key, value = expression.this, expression.expression
        if not key or not value or (isinstance(value, exp.Order) and not value.this):
            return self.function_fallback_sql(expression)

        if isinstance(expression.parent, (exp.Filter, exp.Window, exp.WithinGroup)):
            return self.func("JSON_GROUP_OBJECT", key, self._objectagg_val_arg(value))
        sql = self._objectagg_sql(expression)
        return sql if sql is not None else self.function_fallback_sql(expression)

    def filter_sql(self, expression: exp.Filter) -> str:
        if (
            isinstance(expression.this, exp.ObjectAgg)
            and not isinstance(expression.parent, (exp.Filter, exp.WithinGroup))
            and isinstance(where := expression.expression, exp.Where)
            and where.this is not None
        ):
            sql = self._objectagg_sql(expression.this, filter_condition=where.this)
            if sql is not None:
                return sql
        return super().filter_sql(expression)

    @unsupported_args("options")
    def jsonformat_sql(self, expression: exp.JSONFormat) -> str:
        if not expression.this:
            return self.function_fallback_sql(expression)
        if expression.args.get("is_json") is True or is_json_expr(
            expression.this, include_variant=True
        ):
            return self.func("JSON", expression.this)
        if expression.args.get("to_json") is True:
            return self.func("JSON_QUOTE", expression.this)
        cond: exp.Expr = expression.this.copy()
        if isinstance(cond, (exp.Connector, exp.Predicate, exp.Not)):
            cond = exp.paren(cond, copy=False)
        return self.sql(
            exp.case()
            .when(cond.is_(exp.null()), exp.null())
            .else_(exp.func("JSON_QUOTE", expression.this.copy()))
        )

    def attimezone_sql(self, expression: exp.AtTimeZone) -> str:
        if expression == SQLITE_NOW:
            # SQLite date functions accept 'now' directly and retain its milliseconds.
            if expression.arg_key == "this" and isinstance(
                expression.parent, (exp.Date, exp.TimeToStr)
            ):
                return "'now'"
            return self.func("STRFTIME", "'%Y-%m-%d %H:%M:%f'", "'now'")
        return super().attimezone_sql(expression)

    def _native_dayofweek_sql(self, expression: exp.DayOfWeek) -> str:
        if not expression.this:
            return self.func("DAYOFWEEK")
        return self.sql(
            exp.cast(
                exp.TimeToStr(this=expression.this.copy(), format=exp.Literal.string("%w")),
                exp.DType.INT,
                copy=False,
            )
        )

    def dayofweekiso_sql(self, expression: exp.DayOfWeekIso) -> str:
        if not expression.this:
            return self.func("DAYOFWEEK_ISO")
        dow = exp.cast(
            exp.TimeToStr(this=expression.this.copy(), format=exp.Literal.string("%w")),
            exp.DType.INT,
            copy=False,
        )
        zero_based_expr = exp.paren(exp.paren(dow + 6, copy=False) % 7, copy=False)
        if expression.args.get("zero_based"):
            return self.sql(zero_based_expr)
        return self.sql(exp.paren(zero_based_expr + 1, copy=False))

    def weekofyear_sql(self, expression: exp.WeekOfYear) -> str:
        this = expression.this
        if this is None:
            return self.function_fallback_sql(expression)
        if self.dialect.version >= (3, 46):
            return self.sql(
                exp.cast(
                    exp.func("STRFTIME", exp.Literal.string("%V"), this.copy()),
                    exp.DType.INT,
                    copy=False,
                )
            )
        thursday = exp.Date(
            this=this.copy(),
            expressions=[exp.Literal.string("-3 days"), exp.Literal.string("weekday 4")],
        )
        doy = exp.cast(
            exp.func("STRFTIME", exp.Literal.string("%j"), thursday),
            exp.DType.INT,
            copy=False,
        )
        week = exp.Div(
            this=exp.paren(doy - 1, copy=False),
            expression=exp.Literal.number(7),
            typed=True,
        )
        return self.sql(exp.paren(week + 1, copy=False))

    def extract_sql(self, expression: exp.Extract) -> str:
        part = expression.name.upper()
        value = expression.expression
        if value:
            if expression.args.get("zero_based_dow"):
                return self.dayofweek_sql(exp.DayOfWeek(this=value.copy(), zero_based=True))
            if part in ("DOW", "DAYOFWEEK", "WEEKDAY"):
                return self.dayofweek_sql(exp.DayOfWeek(this=value.copy(), zero_based=False))
            if part in ("ISODOW", "DAYOFWEEKISO", "DOW_ISO"):
                return self.dayofweekiso_sql(exp.DayOfWeekIso(this=value.copy()))

        fmt = DATE_PART_FORMATS.get(part)
        # PostgreSQL DATE_PART returns double precision even for integral fields.
        if (
            fmt
            and value
            and value.unnest().is_type(exp.DType.DATE)
            and not expression.args.get("date_part")
        ):
            field: exp.Expr = exp.TimeToStr(this=value.copy(), format=exp.Literal.string(fmt))
            if part == "QUARTER":
                # Adding 2 to the two-digit month coerces it to an integer before division.
                quarter = (field + 2) / 3
                quarter.set("typed", True)
                field = quarter
            # Default to REAL so division preserves fractions when EXTRACT is untyped.
            dtype = (
                exp.DType.INT
                if expression.is_type(*exp.DataType.INTEGER_TYPES)
                else exp.DType.DOUBLE
            )
            return self.sql(exp.cast(field, dtype, copy=False))

        return super().extract_sql(expression)

    def dateadd_sql(self, expression: exp.DateAdd) -> str:
        return self._date_delta_sql(expression, expression.this, expression.expression)

    def _build_date_delta(
        self,
        expression: exp.Expr,
        base: exp.Expr,
        modifier: exp.Expr,
        *,
        unit: exp.Expr | None = None,
    ) -> tuple[str, exp.Expr, exp.Expr, str | None]:
        unit = unit or expression.args.get("unit")
        modifier = modifier.copy()
        # An INTERVAL amount carries its own unit, e.g. DATE_ADD(d, INTERVAL 1 DAY);
        # unwrap it so the unit is not left inside the quoted modifier string.
        if isinstance(modifier, exp.Interval):
            unit = unit or modifier.unit
            if modifier.this is not None:
                modifier = modifier.this

        if unit is None and isinstance(expression, exp.TsOrDsAdd):
            unit = exp.var("DAY")

        if isinstance(expression, (exp.Sub, exp.DateSub, exp.DatetimeSub, exp.TimestampSub)):
            modifier = self._negate_date_modifier(modifier)

        # Plural units (e.g. Postgres INTERVAL '2 hours') are valid SQLite modifiers
        unit_name = unit.name.upper().removesuffix("S") if unit else ""
        if unit_name == "WEEK":
            if isinstance(modifier, exp.Binary):
                modifier = exp.paren(modifier, copy=False)
            modifier = modifier * 7
            unit = exp.var("DAY")
            unit_name = "DAY"
        elif unit_name == "QUARTER":
            if isinstance(modifier, exp.Binary):
                modifier = exp.paren(modifier, copy=False)
            modifier = modifier * 3
            unit = exp.var("MONTH")
            unit_name = "MONTH"
        elif unit_name and unit_name not in {"YEAR", "MONTH", "DAY", "HOUR", "MINUTE", "SECOND"}:
            self.unsupported(f"SQLite does not support '{unit_name}' in date arithmetic.")

        floor = None
        if unit_name in ("MONTH", "YEAR"):
            # SQLite otherwise rolls overflowing days into the following month.
            if self.dialect.version >= (3, 46):
                floor = "'floor'"
            else:
                self.unsupported("Clamping month-end interval arithmetic requires SQLite 3.46+")

        # DATE + INTERVAL can return DATE or TIMESTAMP depending on the source dialect.
        return_type = expression.args.get("return_type")
        if (
            isinstance(expression, exp.TsOrDsAdd)
            and not (return_type and return_type.is_type(*DATETIME_TYPES))
            and unit_name not in ("HOUR", "MINUTE", "SECOND")
        ) or expression.is_type(exp.DType.DATE, exp.DType.DATE32):
            func = "DATE"
        elif expression.is_type(exp.DType.TIME, exp.DType.TIMETZ):
            func = "TIME"
        elif (
            isinstance(
                expression,
                (exp.TimestampAdd, exp.TimestampSub, exp.DatetimeAdd, exp.DatetimeSub),
            )
            or (return_type is not None and return_type.is_type(*DATETIME_TYPES))
            or expression.is_type(*exp.DataType.TEMPORAL_TYPES)
            or unit_name in ("HOUR", "MINUTE", "SECOND")
            or isinstance(base, exp.CurrentTimestamp)
            or base.is_type(*DATETIME_TYPES)
            or (base.is_string and bool(DATETIME_LITERAL_RE.search(base.name)))
        ):
            func = "DATETIME"
        else:
            if (
                unit_name in ("DAY", "MONTH", "YEAR")
                and not is_date_only_expr(base)
                and (not base.type or base.is_type(exp.DType.UNKNOWN, *exp.DataType.TEXT_TYPES))
            ):
                self.unsupported(
                    "SQLite DATE() may discard the time in interval arithmetic. Cast text operands "
                    "to a temporal type, or qualify untyped columns and use annotate_types "
                    "with the source schema."
                )
            func = "DATE"

        comments: list[str] = []
        while isinstance(modifier, exp.Paren):
            if modifier.comments:
                comments.extend(modifier.comments)
            if modifier.this is None:
                break
            modifier = modifier.this

        is_neg_num_literal = (
            isinstance(modifier, exp.Neg)
            and isinstance(modifier.this, exp.Literal)
            and modifier.this.is_number
        )
        if unit and not isinstance(modifier, exp.Literal) and not is_neg_num_literal:
            lhs = (
                modifier.copy()
                if isinstance(modifier, exp.Paren)
                else exp.paren(modifier.copy(), copy=False)
            )
            modifier_expr: exp.Expr = exp.DPipe(
                this=lhs,
                expression=exp.Literal.string(f" {unit.name}"),
            )
            if comments:
                modifier_expr.comments = comments
        else:
            if modifier.comments:
                comments.extend(modifier.comments)
            if isinstance(modifier, exp.Literal):
                value = modifier.name
            elif is_neg_num_literal:
                if modifier.this.comments:
                    comments.extend(modifier.this.comments)
                value = f"-{modifier.this.name}"
            else:
                value = self.sql(modifier, comment=False)
            modifier_expr = exp.Literal.string(f"{value} {unit.name}" if unit else value)
            if comments:
                modifier_expr.comments = comments
        return func, base, modifier_expr, floor

    def _date_delta_sql(
        self,
        expression: exp.Expr,
        base: exp.Expr | None,
        modifier: exp.Expr | None,
        *,
        unit: exp.Expr | None = None,
    ) -> str:
        if (
            not base
            or not modifier
            or (isinstance(modifier, exp.Interval) and modifier.this is None)
        ):
            if isinstance(expression, exp.Func):
                return self.function_fallback_sql(expression)
            return ""
        func, base_expr, modifier_expr, floor = self._build_date_delta(
            expression, base, modifier, unit=unit
        )
        return self.func(func, base_expr, modifier_expr, floor)

    def tsordsadd_sql(self, expression: exp.TsOrDsAdd) -> str:
        return self._date_delta_sql(expression, expression.this, expression.expression)

    def timestampadd_sql(self, expression: exp.TimestampAdd) -> str:
        return self._date_delta_sql(expression, expression.this, expression.expression)

    def timestampsub_sql(self, expression: exp.TimestampSub) -> str:
        return self._date_delta_sql(expression, expression.this, expression.expression)

    def datetimeadd_sql(self, expression: exp.DatetimeAdd) -> str:
        return self._date_delta_sql(expression, expression.this, expression.expression)

    def datetimesub_sql(self, expression: exp.DatetimeSub) -> str:
        return self._date_delta_sql(expression, expression.this, expression.expression)

    def addmonths_sql(self, expression: exp.AddMonths) -> str:
        if not expression.this or not expression.expression:
            return self.function_fallback_sql(expression)

        if not expression.args.get("preserve_end_of_month"):
            return self._date_delta_sql(
                expression, expression.this, expression.expression, unit=exp.var("MONTH")
            )

        func, base_expr, modifier_expr, floor = self._build_date_delta(
            expression, expression.this, expression.expression, unit=exp.var("MONTH")
        )
        added_args: list[exp.Expr] = [base_expr.copy(), modifier_expr]
        if floor is not None:
            added_args.append(exp.Literal.string("floor"))
        added_expr = exp.Anonymous(this=func, expressions=added_args)

        is_eom = exp.EQ(
            this=exp.Date(
                this=base_expr.copy(),
                expressions=[
                    exp.Literal.string("start of month"),
                    exp.Literal.string("+1 month"),
                    exp.Literal.string("-1 day"),
                ],
            ),
            expression=exp.Date(this=base_expr.copy()),
        )
        eom_date = exp.Date(
            this=added_expr.copy(),
            expressions=[
                exp.Literal.string("start of month"),
                exp.Literal.string("+1 month"),
                exp.Literal.string("-1 day"),
            ],
        )
        eom_result: exp.Expr = (
            exp.Anonymous(
                this="DATETIME",
                expressions=[
                    exp.DPipe(
                        this=exp.DPipe(this=eom_date, expression=exp.Literal.string(" ")),
                        expression=exp.Time(this=base_expr.copy()),
                    )
                ],
            )
            if func == "DATETIME"
            else eom_date
        )
        return self.sql(exp.case().when(is_eom, eom_result).else_(added_expr))

    # SQLite has no INTERVAL type, so `x +/- INTERVAL n unit` uses date modifiers.
    # Intervals without a unit (e.g. Postgres INTERVAL '1 day 2 hours') are left as is.
    def _interval_delta_sql(self, expression: exp.Add | exp.Sub) -> str | None:
        if isinstance(expression, exp.Add):
            this, other = expression.this, expression.expression
            if isinstance(this, exp.Interval) and not isinstance(other, exp.Interval):
                this, other = other, this
            if isinstance(other, exp.Interval) and other.unit:
                return self._date_delta_sql(expression, this, other)
        else:
            interval = expression.expression
            if isinstance(interval, exp.Interval) and interval.unit:
                return self._date_delta_sql(expression, expression.this, interval)
        return None

    def add_sql(self, expression: exp.Add) -> str:
        return date_arith_binary_sql(
            self, expression, "+", interval_handler=self._interval_delta_sql
        )

    def sub_sql(self, expression: exp.Sub) -> str:
        return date_arith_binary_sql(
            self, expression, "-", interval_handler=self._interval_delta_sql
        )

    def datesub_sql(self, expression: exp.DateSub) -> str:
        return self._date_delta_sql(expression, expression.this, expression.expression)

    def _negate_date_modifier(self, amount: exp.Expr) -> exp.Expr:
        amount = amount.unnest()
        if isinstance(amount, exp.Neg):
            return amount.this
        if isinstance(amount, exp.Literal):
            text = amount.name.removeprefix("+")
            return exp.Literal.string(text[1:] if text.startswith("-") else f"-{text}")
        return exp.Neg(
            this=amount
            if isinstance(amount, (exp.Column, exp.Func))
            else exp.paren(amount, copy=False)
        )

    def cast_sql(self, expression: exp.Cast, safe_prefix: str | None = None) -> str:
        if expression.is_type("date"):
            return self.func("DATE", expression.this)
        if expression.is_type(*DATETIME_TYPES):
            return self.func("DATETIME", expression.this)
        if expression.is_type("time"):
            return self.func("TIME", expression.this)
        if expression.is_type("json", "jsonb"):
            return self.func("JSON", expression.this)

        return super().cast_sql(expression)

    # https://www.sqlite.org/gencol.html
    # Inline unsupported check: mypyc cannot compile @unsupported_args on an
    # override of an undecorated base-class method.
    def computedcolumnconstraint_sql(self, expression: exp.ComputedColumnConstraint) -> str:
        if expression.args.get("data_type"):
            self.unsupported("SQLite generated columns do not support a data type")

        this = expression.this
        this_sql = self.sql(this) if isinstance(this, exp.Paren) else f"({self.sql(this)})"
        storage = " STORED" if expression.args.get("persisted") else ""
        not_null = " NOT NULL" if expression.args.get("not_null") else ""
        return f"AS {this_sql}{storage}{not_null}"

    # Note: SQLite's TRUNC always returns REAL (e.g., trunc(10.99) -> 10.0), not INTEGER.
    # This creates a transpilation gap affecting division semantics, similar to Presto.
    # Unlike Presto where this only affects decimals=0, SQLite has no decimals parameter
    # so every use of TRUNC is affected. Modeling precisely would require exp.FloatTrunc.
    @unsupported_args("decimals")
    def trunc_sql(self, expression: exp.Trunc) -> str:
        return self.func("TRUNC", expression.this)

    def round_sql(self, expression: exp.Round) -> str:
        this = expression.this
        if this is None:
            return self.function_fallback_sql(expression)

        decimals = expression.args.get("decimals")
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
                self.unsupported(
                    "SQLite ROUND does not support custom rounding or truncation modes."
                )

        if decimals is None or expression.args.get("negative_decimals_are_zero"):
            return self.func("ROUND", this, decimals)

        sign = 1
        cur: exp.Expr | None = decimals
        while True:
            if isinstance(cur, exp.Paren):
                cur = cur.this
            elif isinstance(cur, exp.Neg):
                sign = -sign
                cur = cur.this
            else:
                break

        if cur is not None and cur.is_int:
            dec_val = sign * int(cur.to_py())
            if dec_val >= 0:
                return self.func("ROUND", this, decimals)

            k = -dec_val
            if k >= 309:
                return self.sql(
                    exp.case()
                    .when(this.copy().is_(exp.null()), exp.null())
                    .else_(exp.Literal.number("0.0"))
                )
            factor: exp.Expr = (
                exp.Literal.number(f"{10**k}.0")
                if k <= 15
                else exp.Pow(this=exp.Literal.number("10.0"), expression=exp.Literal.number(k))
            )
            div_lhs = (
                exp.paren(this.copy(), copy=False)
                if isinstance(this, (exp.Binary, exp.Not))
                else this.copy()
            )
            scaled: exp.Expr = exp.Mul(
                this=exp.Round(this=exp.Div(this=div_lhs, expression=factor.copy())),
                expression=factor,
            )
            if isinstance(expression.parent, (exp.Binary, exp.Unary)):
                scaled = exp.paren(scaled, copy=False)
            return self.sql(scaled)

        neg_inner = (
            exp.paren(decimals.copy(), copy=False)
            if isinstance(decimals, (exp.Binary, exp.Unary))
            else decimals.copy()
        )
        factor = exp.Pow(this=exp.Literal.number("10.0"), expression=exp.Neg(this=neg_inner))
        cond_lhs = (
            exp.paren(decimals.copy(), copy=False)
            if isinstance(decimals, exp.Binary)
            else decimals.copy()
        )
        div_lhs = (
            exp.paren(this.copy(), copy=False)
            if isinstance(this, (exp.Binary, exp.Not))
            else this.copy()
        )
        return self.sql(
            exp.case()
            .when(
                exp.LTE(this=cond_lhs.copy(), expression=exp.Literal.number(-309)),
                exp.case()
                .when(this.copy().is_(exp.null()), exp.null())
                .else_(exp.Literal.number("0.0")),
            )
            .when(
                exp.LT(this=cond_lhs, expression=exp.Literal.number(0)),
                exp.Mul(
                    this=exp.Round(this=exp.Div(this=div_lhs, expression=factor.copy())),
                    expression=factor,
                ),
            )
            .else_(
                exp.Round(
                    this=this.copy(),
                    decimals=decimals.copy(),
                    negative_decimals_are_zero=True,
                )
            )
        )

    def generateseries_sql(self, expression: exp.GenerateSeries) -> str:
        parent = expression.parent
        alias = parent and parent.args.get("alias")

        if isinstance(alias, exp.TableAlias) and alias.columns:
            column_alias = alias.columns[0]
            alias.set("columns", None)
            sql = self.sql(
                exp.select(exp.alias_("value", column_alias)).from_(expression).subquery()
            )
        else:
            sql = generate_series_sql("GENERATE_SERIES")(self, expression)

        return sql

    def _datediff_sql(self, expression: exp.DateDiff | exp.DatetimeDiff | exp.TimestampDiff) -> str:
        raw_unit = expression.args.get("unit")
        boundary = expression.args.get("date_part_boundary") is True
        dow: int | None = None

        if isinstance(raw_unit, exp.WeekStart):
            dow = week_unit_to_dow(raw_unit)
            unit = "WEEK" if boundary and dow is not None else self.weekstart_name(raw_unit)
        else:
            raw_name = raw_unit.name.upper() if raw_unit else "DAY"
            unit = self.TIME_PART_SINGULARS.get(raw_name, raw_name)
            if unit in ("WEEK", "ISOWEEK"):
                dow = 1
                unit = "WEEK"

        def _int_strftime(fmt: str, arg: exp.Expr) -> exp.Expr:
            return exp.cast(
                exp.func("STRFTIME", exp.Literal.string(fmt), arg.copy()), exp.DType.INT
            )

        if boundary and expression.this and expression.expression:
            end_expr, start_expr = expression.this, expression.expression

            def _trunc_epoch(fmt: str, arg: exp.Expr) -> exp.Expr:
                return exp.cast(
                    exp.func(
                        "STRFTIME",
                        exp.Literal.string("%s"),
                        exp.func("STRFTIME", exp.Literal.string(fmt), arg.copy()),
                    ),
                    exp.DType.INT,
                )

            if unit == "YEAR":
                return self.sql(
                    exp.paren(
                        _int_strftime("%Y", end_expr) - _int_strftime("%Y", start_expr), copy=False
                    )
                )
            if unit == "QUARTER":
                end_q = (_int_strftime("%Y", end_expr) * 4) + exp.Div(
                    this=exp.paren(_int_strftime("%m", end_expr) - 1, copy=False),
                    expression=exp.Literal.number(3),
                    typed=True,
                )
                start_q = (_int_strftime("%Y", start_expr) * 4) + exp.Div(
                    this=exp.paren(_int_strftime("%m", start_expr) - 1, copy=False),
                    expression=exp.Literal.number(3),
                    typed=True,
                )
                return self.sql(exp.paren(end_q - start_q, copy=False))
            if unit == "MONTH":
                end_m = (_int_strftime("%Y", end_expr) * 12) + _int_strftime("%m", end_expr)
                start_m = (_int_strftime("%Y", start_expr) * 12) + _int_strftime("%m", start_expr)
                return self.sql(exp.paren(end_m - start_m, copy=False))
            if unit == "HOUR":
                diff_s = _trunc_epoch("%Y-%m-%d %H:00:00", end_expr) - _trunc_epoch(
                    "%Y-%m-%d %H:00:00", start_expr
                )
                return self.sql(
                    exp.paren(
                        exp.Div(
                            this=exp.paren(diff_s, copy=False),
                            expression=exp.Literal.number(3600),
                            typed=True,
                        ),
                        copy=False,
                    )
                )
            if unit == "MINUTE":
                diff_s = _trunc_epoch("%Y-%m-%d %H:%M:00", end_expr) - _trunc_epoch(
                    "%Y-%m-%d %H:%M:00", start_expr
                )
                return self.sql(
                    exp.paren(
                        exp.Div(
                            this=exp.paren(diff_s, copy=False),
                            expression=exp.Literal.number(60),
                            typed=True,
                        ),
                        copy=False,
                    )
                )
            if unit == "SECOND":
                return self.sql(
                    exp.paren(
                        _int_strftime("%s", end_expr) - _int_strftime("%s", start_expr), copy=False
                    )
                )

        is_exact_diff = (
            isinstance(expression, (exp.TimestampDiff, exp.DatetimeDiff))
            or expression.args.get("date_part_boundary") is False
        )

        def _unwrap_dt(arg: exp.Expr) -> exp.Expr:
            inner = arg.unnest()
            if type(inner) is exp.Cast and inner.is_type(*DATETIME_TYPES) and inner.this:
                return inner.this
            return arg

        if (
            not boundary
            and expression.this
            and expression.expression
            and self.dialect.version >= (3, 46)
            and (unit == "QUARTER" or (is_exact_diff and unit in ("MONTH", "YEAR")))
        ):
            end_expr, start_expr = expression.this, expression.expression

            def _subsec_dt(arg: exp.Expr, *mods: exp.Expr) -> exp.Expr:
                return exp.Anonymous(
                    this="DATETIME",
                    expressions=[_unwrap_dt(arg).copy(), *mods, exp.Literal.string("subsec")],
                )

            def _months_diff(hi: exp.Expr, lo: exp.Expr) -> exp.Expr:
                return (_int_strftime("%Y", hi) - _int_strftime("%Y", lo)) * 12 + (
                    _int_strftime("%m", hi) - _int_strftime("%m", lo)
                )

            raw_months = _months_diff(end_expr, start_expr)
            end_dt = _subsec_dt(end_expr)
            start_dt = _subsec_dt(start_expr)
            fwd_shift = _subsec_dt(
                start_expr,
                exp.DPipe(
                    this=exp.paren(raw_months.copy(), copy=False),
                    expression=exp.Literal.string(" months"),
                ),
                exp.Literal.string("floor"),
            )
            rev_shift = _subsec_dt(
                end_expr,
                exp.DPipe(
                    this=exp.paren(_months_diff(start_expr, end_expr), copy=False),
                    expression=exp.Literal.string(" months"),
                ),
                exp.Literal.string("floor"),
            )
            adj = (
                exp.case()
                .when(exp.and_(end_dt > start_dt, fwd_shift > end_dt.copy()), exp.Literal.number(1))
                .when(
                    exp.and_(end_dt.copy() < start_dt.copy(), rev_shift > start_dt.copy()),
                    exp.Literal.number(-1),
                )
                .else_(exp.Literal.number(0))
            )
            months_expr = exp.paren(raw_months - adj, copy=False)
            if unit == "MONTH":
                return self.sql(months_expr)
            divisor = 3 if unit == "QUARTER" else 12
            return self.sql(
                exp.paren(
                    exp.Div(
                        this=months_expr,
                        expression=exp.Literal.number(divisor),
                        typed=True,
                    ),
                    copy=False,
                )
            )

        subsec_units = ("MILLISECOND", "MICROSECOND", "NANOSECOND")
        if (
            is_exact_diff
            and expression.this
            and expression.expression
            and self.dialect.version >= (3, 42)
            and (
                unit in subsec_units
                or (not boundary and unit in ("WEEK", "DAY", "HOUR", "MINUTE", "SECOND"))
            )
        ):
            end_u = exp.Anonymous(
                this="UNIXEPOCH",
                expressions=[_unwrap_dt(expression.this).copy(), exp.Literal.string("subsec")],
            )
            start_u = exp.Anonymous(
                this="UNIXEPOCH",
                expressions=[
                    _unwrap_dt(expression.expression).copy(),
                    exp.Literal.string("subsec"),
                ],
            )
            diff_ms: exp.Expr = exp.cast(
                exp.Round(
                    this=exp.Mul(
                        this=exp.paren(end_u - start_u, copy=False),
                        expression=exp.Literal.number("1000.0"),
                    )
                ),
                exp.DType.INT,
            )
            divisors = {
                "WEEK": 604800000,
                "DAY": 86400000,
                "HOUR": 3600000,
                "MINUTE": 60000,
                "SECOND": 1000,
            }
            multipliers = {
                "MICROSECOND": 1000,
                "NANOSECOND": 1000000,
            }
            if unit in divisors:
                return self.sql(
                    exp.paren(
                        exp.Div(
                            this=diff_ms,
                            expression=exp.Literal.number(divisors[unit]),
                            typed=True,
                        ),
                        copy=False,
                    )
                )
            if unit in multipliers:
                return self.sql(
                    exp.paren(
                        diff_ms * exp.Literal.number(multipliers[unit]),
                        copy=False,
                    )
                )
            return self.sql(diff_ms)

        if unit == "WEEK" and boundary and dow is not None:
            modifiers: tuple[exp.Expr, ...] = (
                exp.Literal.string("start of day"),
                exp.Literal.string(f"weekday {(dow - 1) % 7}"),
            )
        elif unit == "DAY" and boundary:
            modifiers = (exp.Literal.string("start of day"),)
        else:
            modifiers = ()

        end = self.func("JULIANDAY", expression.this, *modifiers)
        start = self.func("JULIANDAY", expression.expression, *modifiers)
        sql = f"({end} - {start})"

        if unit == "WEEK":
            sql = f"{sql} / 7.0"
        elif unit == "MONTH":
            sql = f"{sql} / 30.0"
        elif unit == "QUARTER":
            sql = f"{sql} / 90.0"
        elif unit == "YEAR":
            sql = f"{sql} / 365.0"
        elif unit == "HOUR":
            sql = f"{sql} * 24.0"
        elif unit == "MINUTE":
            sql = f"{sql} * 1440.0"
        elif unit == "SECOND":
            sql = f"{sql} * 86400.0"
        elif unit == "MILLISECOND":
            sql = f"{sql} * 86400000.0"
        elif unit == "MICROSECOND":
            sql = f"{sql} * 86400000000.0"
        elif unit == "NANOSECOND":
            sql = f"{sql} * 86400000000000.0"
        elif unit != "DAY":
            self.unsupported(f"DATEDIFF unsupported for '{unit}'.")

        return f"CAST({sql} AS INTEGER)"

    def datediff_sql(self, expression: exp.DateDiff) -> str:
        return self._datediff_sql(expression)

    def datetimediff_sql(self, expression: exp.DatetimeDiff) -> str:
        return self._datediff_sql(expression)

    def timestampdiff_sql(self, expression: exp.TimestampDiff) -> str:
        return self._datediff_sql(expression)

    def groupconcat_sql(self, expression: exp.GroupConcat) -> str:
        node = expression.parent if isinstance(expression.parent, exp.Filter) else expression
        window = node.parent

        this = expression.this
        limit: exp.Limit | None = None
        if isinstance(this, exp.Limit):
            limit = this
            this = limit.this

        if isinstance(this, exp.Order) and isinstance(window, exp.Window) and window.this is node:
            self.unsupported(
                "SQLite GROUP_CONCAT window functions do not support argument ORDER BY"
            )
            this = this.this
            expression = expression.copy()
            if limit:
                new_limit = limit.copy()
                new_limit.set("this", this.copy() if this else None)
                expression.set("this", new_limit)
            else:
                expression.set("this", this.copy() if this else None)

        inner = this.this if isinstance(this, exp.Order) else this
        if isinstance(inner, exp.Distinct) and expression.args.get(
            "separator"
        ) == exp.Literal.string(","):
            # DISTINCT aggregates accept one argument; SQLite already defaults to a comma separator.
            expression = expression.copy()
            expression.set("separator", None)

        return groupconcat_sql(
            self, expression, func_name="GROUP_CONCAT", sep=None, within_group=False
        )

    def _greatest_least_sql(self, expression: exp.Greatest | exp.Least) -> str:
        if not expression.expressions:
            return self.sql(expression, "this")

        name = "MAX" if isinstance(expression, exp.Greatest) else "MIN"

        if (
            not expression.args.get("ignore_nulls")
            or expression.this is None
            or any(arg is None for arg in expression.expressions)
        ):
            return rename_func(name)(self, expression)

        # SQLite's multi-argument MAX/MIN return NULL if any argument is NULL.
        # GREATEST(a, b, c) -> MAX(COALESCE(a, b, c), COALESCE(b, c, a), COALESCE(c, a, b)).
        args = [expression.this, *expression.expressions]

        coalesces = []
        for i in range(len(args)):
            rotated = [arg.copy() for arg in args[i:] + args[:i]]
            coalesces.append(exp.Coalesce(this=rotated[0], expressions=rotated[1:]))

        return self.func(name, *coalesces)

    def greatest_sql(self, expression: exp.Greatest) -> str:
        return self._greatest_least_sql(expression)

    def least_sql(self, expression: exp.Least) -> str:
        return self._greatest_least_sql(expression)

    def transaction_sql(self, expression: exp.Transaction) -> str:
        this = expression.this
        this = f" {this}" if this else ""
        return f"BEGIN{this} TRANSACTION"

    def isascii_sql(self, expression: exp.IsAscii) -> str:
        return f"(NOT {self.sql(expression.this)} GLOB CAST(x'2a5b5e012d7f5d2a' AS TEXT))"

    def unixtostr_sql(self, expression: exp.UnixToStr) -> str:
        if not expression.this:
            return self.function_fallback_sql(expression)
        return self.func(
            "STRFTIME",
            self.format_time(expression) or self.dialect.TIME_FORMAT,
            expression.this,
            exp.Literal.string("unixepoch"),
        )

    def lastday_sql(self, expression: exp.LastDay) -> str:
        if not expression.this:
            return self.function_fallback_sql(expression)

        date_expr = expression.this.copy()
        unit_expr = expression.args.get("unit")
        dow = week_unit_to_dow(unit_expr, allow_literal=True)
        if dow is not None:
            sqlite_last_dow = (dow - 1) % 7
            return self.func("DATE", date_expr, exp.Literal.string(f"weekday {sqlite_last_dow}"))

        if not unit_expr or (
            isinstance(unit_expr, (exp.Var, exp.Literal)) and unit_expr.name.upper() == "MONTH"
        ):
            return self.func(
                "DATE",
                date_expr,
                exp.Literal.string("start of month"),
                exp.Literal.string("+1 month"),
                exp.Literal.string("-1 day"),
            )

        if isinstance(unit_expr, (exp.Var, exp.Literal)):
            unit = unit_expr.name.upper()
            if unit == "YEAR":
                return self.func(
                    "DATE",
                    date_expr,
                    exp.Literal.string("start of year"),
                    exp.Literal.string("+1 year"),
                    exp.Literal.string("-1 day"),
                )
            if unit == "QUARTER":
                month_int = exp.cast(
                    exp.func("STRFTIME", exp.Literal.string("%m"), date_expr.copy()),
                    exp.DType.INT,
                )
                q_months = exp.paren(
                    exp.paren(
                        exp.Div(
                            this=exp.paren(month_int - 1, copy=False),
                            expression=exp.Literal.number(3),
                            typed=True,
                        )
                        + 1,
                        copy=False,
                    )
                    * 3,
                    copy=False,
                )
                offset = exp.DPipe(
                    this=exp.DPipe(this=exp.Literal.string("+"), expression=q_months),
                    expression=exp.Literal.string(" months"),
                )
                return self.func(
                    "DATE",
                    date_expr,
                    exp.Literal.string("start of year"),
                    offset,
                    exp.Literal.string("-1 day"),
                )

        self.unsupported(f"Unsupported date part '{unit_expr}' in LAST_DAY function")
        return self.function_fallback_sql(expression)

    @unsupported_args("this")
    def currentschema_sql(self, expression: exp.CurrentSchema) -> str:
        return "'main'"

    def ignorenulls_sql(self, expression: exp.IgnoreNulls) -> str:
        self.unsupported("SQLite does not support IGNORE NULLS.")
        return self.sql(expression.this)

    def respectnulls_sql(self, expression: exp.RespectNulls) -> str:
        return self.sql(expression.this)

    def windowspec_sql(self, expression: exp.WindowSpec) -> str:
        if (
            expression.text("kind").upper() == "RANGE"
            and expression.text("start").upper() == "CURRENT ROW"
            and expression.args.get("end") is None
        ):
            return "RANGE CURRENT ROW"

        return super().windowspec_sql(expression)

    def _unixepoch_sql(self, this: exp.Expr | None) -> str:
        if this is None:
            return self.func("UNIXEPOCH")
        cur = this.unnest()
        if (isinstance(cur, exp.CurrentTimestamp) and not any(cur.args.values())) or (
            cur == SQLITE_NOW
        ):
            return self.func("UNIXEPOCH")
        return self.func("UNIXEPOCH", this)

    def timetounix_sql(self, expression: exp.TimeToUnix) -> str:
        if not expression.this:
            return self.function_fallback_sql(expression)
        return self._unixepoch_sql(expression.this)

    def timestrtounix_sql(self, expression: exp.TimeStrToUnix) -> str:
        if not expression.this:
            return self.function_fallback_sql(expression)
        return self._unixepoch_sql(expression.this)

    def strtounix_sql(self, expression: exp.StrToUnix) -> str:
        this = expression.this
        if not this:
            return self.func("UNIXEPOCH")
        if self._is_temporal_expr(this):
            return self._unixepoch_sql(this)
        raw_fmt = expression.args.get("format")
        if not raw_fmt:
            return self._unixepoch_sql(this)
        if raw_fmt.is_string and self.format_time(expression) in SQLITE_ISO_UNIX_FORMATS:
            return self._unixepoch_sql(this)
        self.unsupported("SQLite does not support parsing custom timestamp formats in STR_TO_UNIX")
        return self.function_fallback_sql(expression)

    def substring_sql(self, expression: exp.Substring) -> str:
        if expression.args.get("zero_start"):
            start = expression.args.get("start")
            length = expression.args.get("length")

            if start is not None:
                unwrapped_start = start
                while isinstance(unwrapped_start, exp.Paren):
                    unwrapped_start = unwrapped_start.this
                if unwrapped_start.is_int:
                    if unwrapped_start.to_py() == 0:
                        start = exp.Literal.number(1)
                else:
                    start = exp.If(
                        this=start.copy().eq(0),
                        true=exp.Literal.number(1),
                        false=start.copy(),
                    )

            if length is not None:
                unwrapped_length = length
                while isinstance(unwrapped_length, exp.Paren):
                    unwrapped_length = unwrapped_length.this
                if unwrapped_length.is_int:
                    if unwrapped_length.to_py() < 0:
                        length = exp.Literal.number(0)
                else:
                    length = exp.If(
                        this=length.copy() < 0,
                        true=exp.Literal.number(0),
                        false=length.copy(),
                    )

            return self.func("SUBSTRING", expression.this, start, length)

        return self.function_fallback_sql(expression)

    def left_sql(self, expression: exp.Left) -> str:
        this = expression.this
        length = expression.expression
        if this is None or length is None:
            return self.function_fallback_sql(expression)

        # SQLite SUBSTRING(s, 1, n) returns '' for n <= 0 (no chars before index 1),
        # propagates NULL, and returns s when n > LENGTH(s).
        if expression.args.get("negative_length_returns_empty"):
            return self.func("SUBSTRING", this, exp.Literal.number(1), length)

        length_val = _extract_int_literal(length)
        if length_val is not None:
            if length_val >= 0:
                return self.func(
                    "SUBSTRING", this, exp.Literal.number(1), exp.Literal.number(length_val)
                )
            pos_len = exp.Max(
                this=exp.Literal.number(0),
                expressions=[exp.Length(this=this.copy()) - exp.Literal.number(-length_val)],
            )
            return self.func("SUBSTRING", this, exp.Literal.number(1), pos_len)

        neg_len = exp.Max(
            this=exp.Literal.number(0),
            expressions=[exp.Length(this=this.copy()) + length.copy()],
        )
        clamped = exp.If(this=length.copy() < 0, true=neg_len, false=length.copy())
        return self.func("SUBSTRING", this, exp.Literal.number(1), clamped)

    def right_sql(self, expression: exp.Right) -> str:
        this = expression.this
        length = expression.expression
        if this is None or length is None:
            return self.function_fallback_sql(expression)

        neg_empty = bool(expression.args.get("negative_length_returns_empty"))
        length_val = _extract_int_literal(length)

        if length_val is not None:
            if length_val > 0:
                return self.func("SUBSTRING", this, exp.Literal.number(-length_val))
            if length_val == 0 or neg_empty:
                return self.sql(
                    exp.case()
                    .when(this.copy().is_(exp.null()), exp.null())
                    .else_(exp.Literal.string(""))
                )
            return self.func("SUBSTRING", this, exp.Literal.number(1 - length_val))

        null_cond = exp.or_(this.copy().is_(exp.null()), length.copy().is_(exp.null()))
        pos_branch = exp.Substring(this=this.copy(), start=_negate_expr(length.copy()))

        if neg_empty:
            return self.sql(
                exp.case()
                .when(null_cond, exp.null())
                .when(length.copy() <= 0, exp.Literal.string(""))
                .else_(pos_branch)
            )

        neg_branch = exp.Substring(
            this=this.copy(),
            start=exp.Literal.number(1) - length.copy(),
        )
        return self.sql(
            exp.case()
            .when(null_cond, exp.null())
            .when(length.copy() > 0, pos_branch)
            .when(length.copy().eq(0), exp.Literal.string(""))
            .else_(neg_branch)
        )

    def repeat_sql(self, expression: exp.Repeat) -> str:
        this = expression.this
        times = expression.args.get("times")
        if this is None or times is None:
            return self.function_fallback_sql(expression)

        unwrapped_this: exp.Expr | None = this
        while isinstance(unwrapped_this, exp.Paren):
            unwrapped_this = unwrapped_this.this
        this_is_str = unwrapped_this is not None and unwrapped_this.is_string

        times_val = _extract_int_literal(times)
        if times_val is not None:
            if times_val <= 0:
                if this_is_str:
                    return self.sql(exp.Literal.string(""))
                return self.sql(
                    exp.case()
                    .when(this.copy().is_(exp.null()), exp.null())
                    .else_(exp.Literal.string(""))
                )
            return self.func(
                "REPLACE",
                exp.Hex(
                    this=exp.Anonymous(this="ZEROBLOB", expressions=[exp.Literal.number(times_val)])
                ),
                exp.Literal.string("00"),
                this,
            )

        null_cond: exp.Expr = times.copy().is_(exp.null())
        if not this_is_str:
            null_cond = exp.or_(this.copy().is_(exp.null()), null_cond)

        repeat_expr = exp.func(
            "REPLACE",
            exp.Hex(this=exp.Anonymous(this="ZEROBLOB", expressions=[times.copy()])),
            exp.Literal.string("00"),
            this.copy(),
        )
        return self.sql(
            exp.case()
            .when(null_cond, exp.null())
            .when(times.copy() <= 0, exp.Literal.string(""))
            .else_(repeat_expr)
        )

    def space_sql(self, expression: exp.Space) -> str:
        if expression.this is None:
            return self.function_fallback_sql(expression)
        return self.repeat_sql(
            exp.Repeat(this=exp.Literal.string(" "), times=expression.this.copy())
        )

    def pad_sql(self, expression: exp.Pad) -> str:
        this = expression.this
        length = expression.expression
        if this is None or length is None:
            return self.function_fallback_sql(expression)

        is_left = bool(expression.args.get("is_left"))
        fill: exp.Expr = expression.args.get("fill_pattern") or exp.Literal.string(" ")

        unwrapped_this: exp.Expr | None = this
        while isinstance(unwrapped_this, exp.Paren):
            unwrapped_this = unwrapped_this.this
        this_is_str = unwrapped_this is not None and unwrapped_this.is_string

        unwrapped_fill: exp.Expr | None = fill
        while isinstance(unwrapped_fill, exp.Paren):
            unwrapped_fill = unwrapped_fill.this
        fill_str = (
            unwrapped_fill.name if unwrapped_fill is not None and unwrapped_fill.is_string else None
        )

        length_val = _extract_int_literal(length)

        null_checks: list[exp.Expr] = []
        if not this_is_str:
            null_checks.append(this.copy().is_(exp.null()))
        if length_val is None:
            null_checks.append(length.copy().is_(exp.null()))
        if fill_str is None:
            null_checks.append(fill.copy().is_(exp.null()))

        if length_val is not None and length_val <= 0:
            if not null_checks:
                return self.sql(exp.Literal.string(""))
            return self.sql(
                exp.case().when(exp.or_(*null_checks), exp.null()).else_(exp.Literal.string(""))
            )

        case_expr = exp.case()
        if null_checks:
            case_expr = case_expr.when(exp.or_(*null_checks), exp.null())
        if length_val is None:
            case_expr = case_expr.when(length.copy() <= 0, exp.Literal.string(""))

        target_len_expr = (
            exp.Literal.number(length_val) if length_val is not None else length.copy()
        )
        case_expr = case_expr.when(
            exp.Length(this=this.copy()) >= target_len_expr.copy(),
            exp.Substring(
                this=this.copy(), start=exp.Literal.number(1), length=target_len_expr.copy()
            ),
        )

        if fill_str == "":
            return self.sql(case_expr.else_(this.copy()))

        if fill_str is None:
            case_expr = case_expr.when(fill.copy().eq(exp.Literal.string("")), this.copy())

        pad_needed = target_len_expr.copy() - exp.Length(this=this.copy())
        if fill_str is not None and len(fill_str) == 1:
            pad_expr: exp.Expr = exp.func(
                "REPLACE",
                exp.Hex(this=exp.Anonymous(this="ZEROBLOB", expressions=[pad_needed])),
                exp.Literal.string("00"),
                exp.Literal.string(fill_str),
            )
        else:
            fill_len: exp.Expr = (
                exp.Literal.number(len(fill_str))
                if fill_str is not None
                else exp.Length(this=fill.copy())
            )
            rep_count = exp.Div(
                this=exp.paren(pad_needed.copy(), copy=False),
                expression=fill_len,
                typed=True,
            ) + exp.Literal.number(1)
            repeated_fill = exp.func(
                "REPLACE",
                exp.Hex(this=exp.Anonymous(this="ZEROBLOB", expressions=[rep_count])),
                exp.Literal.string("00"),
                exp.Literal.string(fill_str) if fill_str is not None else fill.copy(),
            )
            pad_expr = exp.Substring(
                this=repeated_fill,
                start=exp.Literal.number(1),
                length=pad_needed,
            )

        this_dpipe = _parenthesize_for_dpipe(this.copy())
        combined = (
            exp.DPipe(this=pad_expr, expression=this_dpipe)
            if is_left
            else exp.DPipe(this=this_dpipe, expression=pad_expr)
        )
        return self.sql(case_expr.else_(combined))

    def mod_sql(self, expression: exp.Mod) -> str:
        this = expression.this
        expr = expression.expression
        if this is None or expr is None:
            return super().mod_sql(expression)

        if not expression.args.get("truncating") and (
            self._is_non_integer_expr(this) or self._is_non_integer_expr(expr)
        ):
            return self.func(
                "MOD",
                (this.unnest() or this) if isinstance(this, exp.Paren) else this,
                (expr.unnest() or expr) if isinstance(expr, exp.Paren) else expr,
            )

        return super().mod_sql(expression)

    def isnan_sql(self, expression: exp.IsNan) -> str:
        this = expression.this
        if this is None:
            return self.function_fallback_sql(expression)

        arg: exp.Expr = this.copy()
        if isinstance(arg, (exp.Connector, exp.Predicate, exp.Not)):
            arg = exp.paren(arg, copy=False)
        return self.sql(exp.case().when(arg.is_(exp.null()), exp.null()).else_(exp.false()))

    def isinf_sql(self, expression: exp.IsInf) -> str:
        this = expression.this
        if this is None:
            return self.function_fallback_sql(expression)

        result: exp.Expr = exp.In(
            this=exp.cast(this.copy(), exp.DType.DOUBLE, copy=False),
            expressions=[
                exp.Literal.number("1E999"),
                exp.Neg(this=exp.Literal.number("1E999")),
            ],
        )
        return self.sql(self._wrap_predicate(expression, result))

    def nanvl_sql(self, expression: exp.Nanvl) -> str:
        this = expression.this
        expr = expression.expression
        if this is None or expr is None:
            return self.function_fallback_sql(expression)

        return self.sql(exp.case().when(exp.false(), expr.copy()).else_(this.copy()))

    def tablealias_sql(self, expression: exp.TableAlias) -> str:
        parent = expression.parent
        columns = expression.columns
        if isinstance(parent, exp.Values) and columns:
            default_aliases = self.dialect.generate_values_aliases(parent)
            if len(columns) == len(default_aliases) and all(
                isinstance(col, exp.Identifier) and col.name == default.name
                for col, default in zip(columns, default_aliases)
            ):
                return self.sql(expression, "this") or self._next_name()
        return super().tablealias_sql(expression)

    def getbit_sql(self, expression: exp.Getbit) -> str:
        value = expression.this
        position = expression.expression
        if value is None or position is None:
            return self.function_fallback_sql(expression)
        if expression.args.get("zero_is_msb") or value.is_type(
            *exp.DataType.BINARY_TYPES, exp.DType.BIT
        ):
            self.unsupported("SQLite does not support MSB-indexed or binary GET_BIT.")
            return self.function_fallback_sql(expression)
        return getbit_bitwise_sql(self, expression)

    def _fresh_cte_names(self, expression: exp.Expr, prefix: str) -> tuple[str, str]:
        used: set[str] = set()
        for node in expression.root().walk():
            if isinstance(node, exp.Column):
                if node.table:
                    used.add(node.table.lower())
            elif isinstance(node, (exp.Table, exp.TableAlias)):
                if node.name:
                    used.add(node.name.lower())
            elif isinstance(node, (exp.Subquery, exp.CTE)):
                name = node.alias_or_name
                if name:
                    used.add(name.lower())

        in_name = f"{prefix}_in"
        rec_name = prefix
        suffix = 0
        while in_name.lower() in used or rec_name.lower() in used:
            suffix += 1
            in_name = f"{prefix}_in_{suffix}"
            rec_name = f"{prefix}_{suffix}"
        return in_name, rec_name

    def splitpart_sql(self, expression: exp.SplitPart) -> str:
        this = expression.this
        delimiter = expression.args.get("delimiter")
        part_index = expression.args.get("part_index")
        if this is None or delimiter is None or part_index is None:
            return self.function_fallback_sql(expression)

        zero_as_one = bool(expression.args.get("part_index_zero_as_one"))
        empty_whole = bool(expression.args.get("empty_delimiter_returns_whole"))
        in_name, rec_name = self._fresh_cte_names(expression, "_sp")

        col_s = exp.column("_s")
        col_d = exp.column("_d")
        col_n = exp.column("_n")
        col_idx = exp.column("_idx")
        col_part = exp.column("_part")
        col_rest = exp.column("_rest")
        col_done = exp.column("_done")

        eff_n: exp.Expr = (
            exp.case().when(col_n.copy().eq(0), exp.Literal.number(1)).else_(col_n.copy())
            if zero_as_one
            else col_n.copy()
        )

        in_select = exp.select(
            exp.cast(this.copy(), exp.DType.TEXT),
            exp.cast(delimiter.copy(), exp.DType.TEXT),
            exp.cast(part_index.copy(), exp.DType.INT),
        )

        anchor_conds: list[exp.Expr] = [
            col_s.copy().is_(exp.null()).not_(),
            col_d.copy().is_(exp.null()).not_(),
            col_n.copy().is_(exp.null()).not_(),
            col_d.copy().neq(exp.Literal.string("")),
        ]
        if not zero_as_one:
            anchor_conds.append(col_n.copy().neq(0))

        anchor_select = (
            exp.select(
                exp.Literal.number(0),
                exp.Literal.string(""),
                col_s.copy(),
                exp.Literal.number(0),
                col_d.copy(),
                eff_n.copy(),
            )
            .from_(exp.table_(in_name))
            .where(exp.and_(*anchor_conds))
        )

        instr_rest = exp.func("INSTR", col_rest.copy(), col_d.copy())
        has_delim = instr_rest.copy() > 0
        step_select = (
            exp.select(
                col_idx.copy() + 1,
                exp.case()
                .when(
                    has_delim.copy(),
                    exp.func(
                        "SUBSTR", col_rest.copy(), exp.Literal.number(1), instr_rest.copy() - 1
                    ),
                )
                .else_(col_rest.copy()),
                exp.case()
                .when(
                    has_delim.copy(),
                    exp.func(
                        "SUBSTR",
                        col_rest.copy(),
                        instr_rest.copy() + exp.func("LENGTH", col_d.copy()),
                    ),
                )
                .else_(exp.Literal.string("")),
                exp.case()
                .when(has_delim.copy(), exp.Literal.number(0))
                .else_(exp.Literal.number(1)),
                col_d.copy(),
                col_n.copy(),
            )
            .from_(exp.table_(rec_name))
            .where(
                exp.and_(
                    col_done.copy().eq(0),
                    exp.paren(exp.or_(col_n.copy() < 0, col_idx.copy() < col_n.copy()), copy=False),
                )
            )
        )

        if empty_whole:
            whole_targets = (
                [exp.Literal.number(0), exp.Literal.number(1), exp.Literal.number(-1)]
                if zero_as_one
                else [exp.Literal.number(1), exp.Literal.number(-1)]
            )
            empty_delim_expr: exp.Expr = (
                exp.case()
                .when(exp.In(this=col_n.copy(), expressions=whole_targets), col_s.copy())
                .else_(exp.Literal.string(""))
            )
        else:
            pos_empty_cond = col_n.copy() >= 0 if zero_as_one else col_n.copy() > 0
            empty_delim_expr = (
                exp.case()
                .when(
                    pos_empty_cond,
                    exp.func("SUBSTR", col_s.copy(), eff_n.copy(), exp.Literal.number(1)),
                )
                .when(
                    exp.func("LENGTH", col_s.copy()) + col_n.copy() >= 0,
                    exp.func(
                        "SUBSTR",
                        col_s.copy(),
                        exp.func("LENGTH", col_s.copy()) + 1 + col_n.copy(),
                        exp.Literal.number(1),
                    ),
                )
                .else_(exp.Literal.string(""))
            )

        max_idx_subquery = exp.Subquery(
            this=exp.select(exp.func("MAX", col_idx.copy())).from_(exp.table_(rec_name))
        )
        pos_lookup = exp.Coalesce(
            this=exp.Subquery(
                this=exp.select(col_part.copy())
                .from_(exp.table_(rec_name))
                .where(exp.and_(col_idx.copy() > 0, col_idx.copy().eq(col_n.copy())))
            ),
            expressions=[exp.Literal.string("")],
        )
        neg_lookup = exp.Coalesce(
            this=exp.Subquery(
                this=exp.select(col_part.copy())
                .from_(exp.table_(rec_name))
                .where(
                    exp.and_(
                        col_idx.copy() > 0,
                        col_idx.copy().eq(max_idx_subquery + 1 + col_n.copy()),
                    )
                )
            ),
            expressions=[exp.Literal.string("")],
        )

        result_case = exp.case().when(
            exp.or_(
                col_s.copy().is_(exp.null()),
                col_d.copy().is_(exp.null()),
                col_n.copy().is_(exp.null()),
            ),
            exp.null(),
        )
        if not zero_as_one:
            result_case = result_case.when(col_n.copy().eq(0), exp.Literal.string(""))
        result_case = (
            result_case.when(col_d.copy().eq(exp.Literal.string("")), empty_delim_expr)
            .when(col_n.copy() >= 0 if zero_as_one else col_n.copy() > 0, pos_lookup)
            .else_(neg_lookup)
        )

        in_cte = exp.CTE(
            this=in_select,
            alias=exp.TableAlias(
                this=exp.to_identifier(in_name),
                columns=[exp.to_identifier("_s"), exp.to_identifier("_d"), exp.to_identifier("_n")],
            ),
        )
        rec_cte = exp.CTE(
            this=exp.union(anchor_select, step_select, distinct=False),
            alias=exp.TableAlias(
                this=exp.to_identifier(rec_name),
                columns=[
                    exp.to_identifier("_idx"),
                    exp.to_identifier("_part"),
                    exp.to_identifier("_rest"),
                    exp.to_identifier("_done"),
                    exp.to_identifier("_d"),
                    exp.to_identifier("_n"),
                ],
            ),
        )
        query = exp.Select(
            expressions=[result_case],
            from_=exp.From(this=exp.table_(in_name)),
            with_=exp.With(expressions=[in_cte, rec_cte], recursive=True),
        )
        return self.sql(exp.Subquery(this=query))

    def substringindex_sql(self, expression: exp.SubstringIndex) -> str:
        this = expression.this
        delimiter = expression.args.get("delimiter")
        count = expression.args.get("count")
        if this is None or delimiter is None or count is None:
            return self.function_fallback_sql(expression)

        in_name, rec_name = self._fresh_cte_names(expression, "_si")

        col_s = exp.column("_s")
        col_d = exp.column("_d")
        col_c = exp.column("_c")
        col_k = exp.column("_k")
        col_pos = exp.column("_pos")
        col_rest = exp.column("_rest")

        in_select = exp.select(
            exp.cast(this.copy(), exp.DType.TEXT),
            exp.cast(delimiter.copy(), exp.DType.TEXT),
            exp.cast(count.copy(), exp.DType.INT),
        )

        instr_s = exp.func("INSTR", col_s.copy(), col_d.copy())
        len_d = exp.func("LENGTH", col_d.copy())
        anchor_select = (
            exp.select(
                exp.Literal.number(1),
                instr_s.copy(),
                exp.func("SUBSTR", col_s.copy(), instr_s.copy() + len_d.copy()),
                col_d.copy(),
                col_c.copy(),
            )
            .from_(exp.table_(in_name))
            .where(
                exp.and_(
                    col_s.copy().is_(exp.null()).not_(),
                    col_d.copy().is_(exp.null()).not_(),
                    col_c.copy().is_(exp.null()).not_(),
                    col_c.copy().neq(0),
                    col_d.copy().neq(exp.Literal.string("")),
                    instr_s.copy() > 0,
                )
            )
        )

        instr_rest = exp.func("INSTR", col_rest.copy(), col_d.copy())
        step_select = (
            exp.select(
                col_k.copy() + 1,
                col_pos.copy() + len_d.copy() - 1 + instr_rest.copy(),
                exp.func("SUBSTR", col_rest.copy(), instr_rest.copy() + len_d.copy()),
                col_d.copy(),
                col_c.copy(),
            )
            .from_(exp.table_(rec_name))
            .where(
                exp.and_(
                    instr_rest.copy() > 0,
                    exp.paren(exp.or_(col_c.copy() < 0, col_k.copy() < col_c.copy()), copy=False),
                )
            )
        )

        max_k_subquery = exp.Subquery(
            this=exp.select(exp.func("MAX", col_k.copy())).from_(exp.table_(rec_name))
        )
        pos_lookup = exp.Coalesce(
            this=exp.Subquery(
                this=exp.select(
                    exp.func("SUBSTR", col_s.copy(), exp.Literal.number(1), col_pos.copy() - 1)
                )
                .from_(exp.table_(rec_name))
                .where(col_k.copy().eq(col_c.copy()))
            ),
            expressions=[col_s.copy()],
        )
        neg_lookup = exp.Coalesce(
            this=exp.Subquery(
                this=exp.select(exp.func("SUBSTR", col_s.copy(), col_pos.copy() + len_d.copy()))
                .from_(exp.table_(rec_name))
                .where(col_k.copy().eq(max_k_subquery + 1 + col_c.copy()))
            ),
            expressions=[col_s.copy()],
        )

        result_case = (
            exp.case()
            .when(
                exp.or_(
                    col_s.copy().is_(exp.null()),
                    col_d.copy().is_(exp.null()),
                    col_c.copy().is_(exp.null()),
                ),
                exp.null(),
            )
            .when(
                exp.or_(col_c.copy().eq(0), col_d.copy().eq(exp.Literal.string(""))),
                exp.Literal.string(""),
            )
            .when(col_c.copy() > 0, pos_lookup)
            .else_(neg_lookup)
        )

        in_cte = exp.CTE(
            this=in_select,
            alias=exp.TableAlias(
                this=exp.to_identifier(in_name),
                columns=[exp.to_identifier("_s"), exp.to_identifier("_d"), exp.to_identifier("_c")],
            ),
        )
        rec_cte = exp.CTE(
            this=exp.union(anchor_select, step_select, distinct=False),
            alias=exp.TableAlias(
                this=exp.to_identifier(rec_name),
                columns=[
                    exp.to_identifier("_k"),
                    exp.to_identifier("_pos"),
                    exp.to_identifier("_rest"),
                    exp.to_identifier("_d"),
                    exp.to_identifier("_c"),
                ],
            ),
        )
        query = exp.Select(
            expressions=[result_case],
            from_=exp.From(this=exp.table_(in_name)),
            with_=exp.With(expressions=[in_cte, rec_cte], recursive=True),
        )
        return self.sql(exp.Subquery(this=query))

    def startswith_sql(self, expression: exp.StartsWith) -> str:
        this = expression.this
        prefix = expression.expression
        if this is None or prefix is None:
            return self.function_fallback_sql(expression)

        rhs: exp.Expr = (
            exp.paren(prefix.copy(), copy=False)
            if isinstance(prefix, (exp.Connector, exp.Not, exp.Predicate))
            else prefix.copy()
        )
        result = exp.Substring(
            this=this.copy(),
            start=exp.Literal.number(1),
            length=exp.Length(this=prefix.copy()),
        ).eq(rhs)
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

    def bitlength_sql(self, expression: exp.BitLength) -> str:
        this = expression.this
        if this is None:
            return self.function_fallback_sql(expression)

        result: exp.Expr = exp.ByteLength(this=this.copy()) * exp.Literal.number(8)
        parent = expression.parent
        if isinstance(
            parent,
            (exp.Div, exp.IntDiv, exp.Mod, exp.Pow, exp.DPipe, exp.Collate, exp.Unary),
        ) and not isinstance(parent, exp.Paren):
            result = exp.paren(result, copy=False)
        return self.sql(result)

    def ascii_sql(self, expression: exp.Ascii) -> str:
        this = expression.this
        if this is None:
            return self.function_fallback_sql(expression)

        lhs: exp.Expr = (
            exp.paren(this.copy(), copy=False)
            if isinstance(this, (exp.Connector, exp.Not, exp.Predicate))
            else this.copy()
        )
        return self.sql(
            exp.case()
            .when(lhs.eq(exp.Literal.string("")), exp.Literal.number(0))
            .else_(exp.Unicode(this=this.copy()))
        )
