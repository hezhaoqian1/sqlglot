from __future__ import annotations

import typing as t

from sqlglot import exp, generator, transforms
from sqlglot.dialects.dialect import (
    array_position_sql,
    array_sort_order,
    array_slice_to_slice_sql,
    bool_xor_sql,
    bracket_to_element_at_sql,
    date_arith_binary_sql,
    datestrtodate_sql,
    encode_decode_sql,
    if_sql,
    is_json_expr,
    left_to_substring_sql,
    no_ilike_sql,
    no_pivot_sql,
    no_timestamp_sql,
    regexp_extract_sql,
    rename_func,
    right_to_substring_sql,
    strposition_sql,
    struct_extract_sql,
    timestrtotime_sql,
    ts_or_ds_add_cast,
    unit_to_str,
    week_unit_to_dow,
    weekstart_unit_to_str,
    sequence_sql,
    explode_to_unnest_sql,
)
from sqlglot.dialects.hive import Hive
from sqlglot.generator import unsupported_args
from sqlglot.helper import find_new_name, is_float
from sqlglot.optimizer.scope import find_all_in_scope


def _rewrite_delete_alias_columns(
    delete: exp.Delete,
    alias_lower: str,
    target_table: exp.Table,
) -> None:
    table_ident = target_table.this if isinstance(target_table.this, exp.Identifier) else None
    db_ident = (
        target_table.args.get("db")
        if isinstance(target_table.args.get("db"), exp.Identifier)
        else None
    )
    catalog_ident = (
        target_table.args.get("catalog")
        if isinstance(target_table.args.get("catalog"), exp.Identifier)
        else None
    )
    target_name_lower = table_ident.name.lower() if table_ident and table_ident.name else ""
    target_db_lower = db_ident.name.lower() if db_ident and db_ident.name else ""
    target_cat_lower = catalog_ident.name.lower() if catalog_ident and catalog_ident.name else ""

    target_names = {alias_lower}
    if target_name_lower:
        target_names.add(target_name_lower)

    where = delete.args.get("where")
    if not where:
        return

    def _set_target_qualifier(col: exp.Column) -> None:
        col.set("table", table_ident.copy() if table_ident else None)
        col.set("db", db_ident.copy() if db_ident else None)
        col.set("catalog", catalog_ident.copy() if catalog_ident else None)

    def _rewrite_col(
        col: exp.Column,
        renames: dict[tuple[str, str, str], str],
        can_rewrite_alias: bool,
    ) -> bool:
        if col.table:
            new_alias = renames.get((col.catalog.lower(), col.db.lower(), col.table.lower()))
            if new_alias is not None:
                col.set("table", exp.to_identifier(new_alias))
                col.set("db", None)
                col.set("catalog", None)
                return False
        if (
            can_rewrite_alias
            and not col.db
            and not col.catalog
            and col.table.lower() == alias_lower
        ):
            _set_target_qualifier(col)
            return True
        return False

    used_names: set[str] = set(target_names)
    for node in delete.find_all(exp.Table, exp.Subquery, exp.CTE, exp.UDTF, exp.Column):
        if isinstance(node, exp.Column):
            if node.table:
                used_names.add(node.table.lower())
        else:
            name = node.alias_or_name
            if name:
                used_names.add(name.lower())

    nested_queries: list[exp.Query] = []
    for node in find_all_in_scope(where, exp.Column, *exp.UNWRAPPED_QUERIES):
        if isinstance(node, exp.Column):
            if not node.db and not node.catalog and node.table.lower() in target_names:
                node.set("table", None)
        elif isinstance(node, exp.Query):
            nested_queries.append(node)

    def _filter_renames_by_unqualified(
        renames_map: dict[tuple[str, str, str], str], names: set[str]
    ) -> dict[tuple[str, str, str], str]:
        return {k: v for k, v in renames_map.items() if k[0] or k[1] or k[2] not in names}

    stack: list[tuple[exp.Query, frozenset[str], dict[tuple[str, str, str], str]]] = [
        (q, frozenset(), {}) for q in nested_queries
    ]
    while stack:
        query, shadowed, renames = stack.pop()
        cte_names: set[str] = set()
        if with_ := query.args.get("with_"):
            all_cte_names = {cte.alias.lower() for cte in with_.expressions if cte.alias}
            cte_shadowed = shadowed | all_cte_names if with_.recursive else shadowed
            cte_renames = (
                _filter_renames_by_unqualified(renames, all_cte_names)
                if with_.recursive
                else dict(renames)
            )
            for cte in with_.expressions:
                if (alias_lower not in cte_shadowed or cte_renames) and isinstance(
                    cte.this, exp.Expr
                ):
                    cte_query = cte.this.unnest()
                    if isinstance(cte_query, exp.Query):
                        stack.append((cte_query, cte_shadowed, dict(cte_renames)))
                if cte.alias:
                    cte_lower = cte.alias.lower()
                    cte_names.add(cte_lower)
                    if not with_.recursive:
                        cte_shadowed = cte_shadowed | {cte_lower}
                        cte_renames = _filter_renames_by_unqualified(cte_renames, {cte_lower})

        local_names: set[str] = set(cte_names)
        local_shadow_keys: set[tuple[str, str, str]] = {("", "", name) for name in cte_names}
        local_renames: dict[tuple[str, str, str], str] = {}
        single_table: exp.Table | None = None
        source_count = 0

        if isinstance(query, exp.Select):
            from_ = query.args.get("from_")
            joins = query.args.get("joins") or []
            sources = ([from_.this] if from_ and from_.this else []) + [j.this for j in joins]
            derived_shadowed = shadowed | cte_names
            derived_renames = _filter_renames_by_unqualified(renames, cte_names)
            query_has_alias_ref = alias_lower not in derived_shadowed and any(
                not c.db and not c.catalog and c.table.lower() == alias_lower
                for c in query.find_all(exp.Column)
            )
            source_aliases_lower = {
                src.alias_or_name.lower()
                for src in sources
                if src is not None and src.alias_or_name
            }
            alias_shadowed_by_source = alias_lower in source_aliases_lower

            for src in sources:
                if src is None:
                    continue
                source_count += 1
                preceding_shadowed = shadowed | local_names
                preceding_renames = {
                    k: v for k, v in renames.items() if k not in local_shadow_keys
                } | local_renames

                if isinstance(src, exp.Subquery):
                    if (alias_lower not in derived_shadowed or derived_renames) and isinstance(
                        inner := src.unnest(), exp.Query
                    ):
                        stack.append((inner, derived_shadowed, dict(derived_renames)))
                elif isinstance(src, exp.Lateral):
                    if (alias_lower not in preceding_shadowed or preceding_renames) and isinstance(
                        src.this, exp.Expr
                    ):
                        inner = src.this.unnest()
                        if isinstance(inner, exp.Query):
                            stack.append((inner, preceding_shadowed, dict(preceding_renames)))
                        else:
                            for node in src.this.walk(
                                prune=lambda n: isinstance(n, (exp.Query, exp.Subquery))
                            ):
                                if isinstance(node, exp.Column):
                                    _rewrite_col(
                                        node,
                                        preceding_renames,
                                        alias_lower not in preceding_shadowed,
                                    )
                                elif isinstance(node, exp.Query):
                                    stack.append(
                                        (node, preceding_shadowed, dict(preceding_renames))
                                    )
                elif isinstance(src, exp.UDTF):
                    if alias_lower not in preceding_shadowed or preceding_renames:
                        for arg_key, arg_val in src.args.items():
                            if arg_key == "alias" or not arg_val:
                                continue
                            roots = arg_val if isinstance(arg_val, list) else [arg_val]
                            for root in roots:
                                if not isinstance(root, exp.Expr):
                                    continue
                                for node in root.walk(
                                    prune=lambda n: isinstance(n, (exp.Query, exp.Subquery))
                                ):
                                    if isinstance(node, exp.Column):
                                        _rewrite_col(
                                            node,
                                            preceding_renames,
                                            alias_lower not in preceding_shadowed,
                                        )
                                    elif isinstance(node, exp.Query):
                                        stack.append(
                                            (node, preceding_shadowed, dict(preceding_renames))
                                        )

                # If an inner source collides with the outer target table qualifier
                # while this subquery references the outer DELETE alias, re-alias the
                # inner source so rewritten outer target refs stay unambiguous.
                src_name_lower = src.alias_or_name.lower() if src.alias_or_name else ""
                collides_with_target = False
                if (
                    query_has_alias_ref
                    and not alias_shadowed_by_source
                    and target_name_lower
                    and src_name_lower
                    and src_name_lower != alias_lower
                ):
                    if target_db_lower:
                        if isinstance(src, exp.Table) and not src.alias:
                            src_db_lower = src.db.lower()
                            src_cat_lower = src.catalog.lower()
                            collides_with_target = src.name.lower() == target_name_lower and (
                                (src_cat_lower, src_db_lower) == (target_cat_lower, target_db_lower)
                                or not src_db_lower
                            )
                    else:
                        collides_with_target = src_name_lower == target_name_lower

                if collides_with_target:
                    fresh_alias = find_new_name(used_names, "_t")
                    used_names.add(fresh_alias)
                    if isinstance(src, exp.Table) and not src.alias:
                        src_cat = src.catalog.lower()
                        src_db = src.db.lower()
                        src_tbl = src.name.lower()
                        local_renames[(src_cat, src_db, src_tbl)] = fresh_alias
                        if src_cat and src_db:
                            local_renames[("", src_db, src_tbl)] = fresh_alias
                        local_renames[("", "", src_tbl)] = fresh_alias
                        src.set("alias", exp.TableAlias(this=exp.to_identifier(fresh_alias)))
                    elif isinstance(src.args.get("alias"), exp.TableAlias):
                        local_renames[("", "", src_name_lower)] = fresh_alias
                        src.args["alias"].set("this", exp.to_identifier(fresh_alias))
                    fresh_lower = fresh_alias.lower()
                    local_names.add(fresh_lower)
                    local_shadow_keys.add(("", "", fresh_lower))
                else:
                    if isinstance(src, exp.Table) and not src.alias and src.name:
                        src_cat = src.catalog.lower()
                        src_db = src.db.lower()
                        src_tbl = src.name.lower()
                        local_names.add(src_tbl)
                        local_shadow_keys.add((src_cat, src_db, src_tbl))
                        if src_cat and src_db:
                            local_shadow_keys.add(("", src_db, src_tbl))
                        local_shadow_keys.add(("", "", src_tbl))
                    elif src_name_lower:
                        local_names.add(src_name_lower)
                        local_shadow_keys.add(("", "", src_name_lower))

                if isinstance(src, exp.Table) and not joins:
                    single_table = src

        next_shadowed = shadowed | local_names
        next_renames = {
            k: v for k, v in renames.items() if k not in local_shadow_keys
        } | local_renames
        if alias_lower in next_shadowed and not next_renames:
            continue

        query_cols: list[exp.Column] = []
        child_queries: list[exp.Query] = []
        for node in find_all_in_scope(query, exp.Column, *exp.UNWRAPPED_QUERIES):
            if node is query:
                continue
            if isinstance(node, exp.Column):
                query_cols.append(node)
            elif isinstance(node, exp.Query):
                child_queries.append(node)

        can_rewrite_alias = alias_lower not in next_shadowed
        has_correlated_alias = False
        for col in query_cols:
            if _rewrite_col(col, next_renames, can_rewrite_alias):
                has_correlated_alias = True

        if (
            not has_correlated_alias
            and not next_renames
            and source_count == 1
            and single_table is not None
            and single_table.db
            and not single_table.alias
        ):
            sole_db = single_table.db.lower()
            sole_name = single_table.name.lower()
            for col in query_cols:
                if col.db.lower() == sole_db and col.table.lower() == sole_name:
                    col.set("db", None)
                    col.set("table", None)
                    col.set("catalog", None)

        for child in child_queries:
            stack.append((child, next_shadowed, dict(next_renames)))


DATE_ADD_OR_SUB = t.Union[
    exp.DateAdd,
    exp.DateSub,
    exp.DatetimeAdd,
    exp.DatetimeSub,
    exp.TimestampAdd,
    exp.TimestampSub,
]


def _sha2_digest_sql(self: PrestoGenerator, expression: exp.SHA2Digest) -> str:
    length = expression.text("length") or "256"
    if length not in ("256", "512"):
        self.unsupported(f"SHA{length} is not supported in Presto")

    this = expression.this
    if this.is_type(*exp.DataType.TEXT_TYPES):
        # the native digest takes VARBINARY, so a text-typed argument needs encoding
        this = exp.Encode(this=this, charset=exp.Literal.string("utf-8"))

    return self.func(f"SHA{length}", this)


def _initcap_sql(self: PrestoGenerator, expression: exp.Initcap) -> str:
    delimiters = expression.expression
    if delimiters and not (
        delimiters.is_string and delimiters.this == self.dialect.INITCAP_DEFAULT_DELIMITER_CHARS
    ):
        self.unsupported("INITCAP does not support custom delimiters")

    regex = r"(\w)(\w*)"
    return f"REGEXP_REPLACE({self.sql(expression, 'this')}, '{regex}', x -> UPPER(x[1]) || LOWER(x[2]))"


def _array_sort_sql(self: PrestoGenerator, expression: exp.ArraySort) -> str:
    if expression.expression:
        return self.func("ARRAY_SORT", expression.this, expression.expression)

    # ARRAY_SORT puts NULLs last, so reversing it sorts descending with NULLs first
    asc, nulls_first = array_sort_order(expression) or (True, True)
    if nulls_first == asc:
        self.unsupported(
            "ARRAY_SORT can't sort ascending with NULLs first or descending with NULLs last"
        )
    sort = self.func("ARRAY_SORT", expression.this)
    return sort if asc else self.func("REVERSE", sort)


def _schema_sql(self: PrestoGenerator, expression: exp.Schema) -> str:
    if isinstance(expression.parent, exp.PartitionedByProperty):
        # Any columns in the ARRAY[] string literals should not be quoted
        expression.transform(lambda n: n.name if isinstance(n, exp.Identifier) else n, copy=False)

        partition_exprs = [
            self.sql(c) if isinstance(c, (exp.Func, exp.Property)) else self.sql(c, "this")
            for c in expression.expressions
        ]
        return self.sql(exp.Array(expressions=[exp.Literal.string(c) for c in partition_exprs]))

    if expression.parent:
        for schema in expression.parent.find_all(exp.Schema):
            if schema is expression:
                continue

            column_defs = schema.find_all(exp.ColumnDef)
            if column_defs and isinstance(schema.parent, exp.Property):
                expression.expressions.extend(column_defs)

    return self.schema_sql(expression)


def _quantile_sql(self: PrestoGenerator, expression: exp.Quantile) -> str:
    self.unsupported("Presto does not support exact quantiles")
    return self.func("APPROX_PERCENTILE", expression.this, expression.args.get("quantile"))


def _str_to_time_sql(
    self: PrestoGenerator, expression: exp.StrToDate | exp.StrToTime | exp.TsOrDsToDate
) -> str:
    return self.func("DATE_PARSE", expression.this, self.format_time(expression))


def _ts_or_ds_to_date_sql(self: PrestoGenerator, expression: exp.TsOrDsToDate) -> str:
    time_format = self.format_time(expression)
    dialect_class = type(self.dialect)
    if time_format and time_format not in (dialect_class.TIME_FORMAT, dialect_class.DATE_FORMAT):
        return self.sql(exp.cast(_str_to_time_sql(self, expression), exp.DType.DATE))
    return self.sql(exp.cast(exp.cast(expression.this, exp.DType.TIMESTAMP), exp.DType.DATE))


def _ts_or_ds_add_sql(self: PrestoGenerator, expression: exp.TsOrDsAdd) -> str:
    expression = ts_or_ds_add_cast(expression)
    unit = unit_to_str(expression)
    return self.func("DATE_ADD", unit, expression.expression, expression.this)


def _ts_or_ds_diff_sql(self: PrestoGenerator, expression: exp.TsOrDsDiff) -> str:
    this = exp.cast(expression.this, exp.DType.TIMESTAMP)
    expr = exp.cast(expression.expression, exp.DType.TIMESTAMP)
    unit = unit_to_str(expression)
    return self.func("DATE_DIFF", unit, expr, this)


def _first_last_sql(self: PrestoGenerator, expression: exp.Func) -> str:
    """
    Trino doesn't support FIRST / LAST as functions, but they're valid in the context
    of MATCH_RECOGNIZE, so we need to preserve them in that case. In all other cases
    they're converted into an ARBITRARY call.

    Reference: https://trino.io/docs/current/sql/match-recognize.html#logical-navigation-functions
    """
    if isinstance(expression.find_ancestor(exp.MatchRecognize, exp.Select), exp.MatchRecognize):
        return self.function_fallback_sql(expression)

    return rename_func("ARBITRARY")(self, expression)


def _unix_to_time_sql(self: PrestoGenerator, expression: exp.UnixToTime) -> str:
    scale = expression.args.get("scale")
    timestamp = self.sql(expression, "this")
    if scale in (None, exp.UnixToTime.SECONDS):
        return rename_func("FROM_UNIXTIME")(self, expression)

    return f"FROM_UNIXTIME(CAST({timestamp} AS DOUBLE) / POW(10, {scale}))"


def _to_int(self: PrestoGenerator, expression: exp.Expr) -> exp.Expr:
    if not expression.type:
        from sqlglot.optimizer.annotate_types import annotate_types

        annotate_types(expression, dialect=self.dialect)
    if expression.type and expression.type.this not in exp.DataType.INTEGER_TYPES:
        return exp.cast(expression, to=exp.DType.BIGINT)
    return expression


def _date_delta_sql(
    name: str, negate_interval: bool = False
) -> t.Callable[[PrestoGenerator, DATE_ADD_OR_SUB], str]:
    def _delta_sql(self: PrestoGenerator, expression: DATE_ADD_OR_SUB) -> str:
        if not expression.this or expression.expression is None:
            return self.function_fallback_sql(expression)

        amount = expression.expression
        unit = unit_to_str(expression)
        if isinstance(amount, exp.Interval) and amount.this is not None:
            if not expression.args.get("unit") and amount.unit:
                unit = unit_to_str(amount)
            amount = amount.this

        interval = _to_int(self, amount.copy())
        return self.func(
            name,
            unit,
            interval * (-1) if negate_interval else interval,
            expression.this,
        )

    return _delta_sql


def _date_diff_sql(
    self: PrestoGenerator, expression: exp.DateDiff | exp.DatetimeDiff | exp.TimestampDiff
) -> str:
    # Presto/Trino only expose date_diff(unit, ts1, ts2); it returns ts2 - ts1, so the
    # operands are emitted as (expression, this) to preserve `this - expression` semantics.
    this: exp.Expr = expression.this
    expr: exp.Expr = expression.expression
    unit = unit_to_str(expression)

    # DATE_DIFF counts complete units between its operands, whereas dialects that set
    # date_part_boundary count unit boundary crossings, so the operands are truncated
    # down to the unit to make the two coincide
    if unit and expression.args.get("date_part_boundary"):
        raw_unit = expression.args.get("unit")
        dow = week_unit_to_dow(raw_unit, allow_literal=True)

        if dow is not None:
            unit = exp.Literal.string("WEEK")

            # DATE_TRUNC('WEEK', ...) is Monday-based; shifting both operands by the same
            # delta realigns it to the requested week start without changing the diff
            shift_days = 1 if dow == 7 else 1 - dow
            if shift_days:
                delta = exp.Interval(this=exp.Literal.string(str(shift_days)), unit=exp.var("DAY"))
                this = exp.Add(this=this, expression=delta)
                expr = exp.Add(this=expr, expression=delta.copy())

        if not isinstance(raw_unit, exp.WeekStart) or dow is not None:
            this = exp.DateTrunc(unit=unit.copy(), this=this)
            expr = exp.DateTrunc(unit=unit.copy(), this=expr)

    return self.func("DATE_DIFF", unit, expr, this)


def _explode_to_unnest_sql(self: PrestoGenerator, expression: exp.Lateral) -> str:
    explode = expression.this
    if isinstance(explode, exp.Explode):
        exploded_type = explode.this.type
        alias = expression.args.get("alias")

        # This attempts a best-effort transpilation of LATERAL VIEW EXPLODE on a struct array
        if (
            isinstance(alias, exp.TableAlias)
            and isinstance(exploded_type, exp.DataType)
            and exploded_type.is_type(exp.DType.ARRAY)
            and exploded_type.expressions
            and exploded_type.expressions[0].is_type(exp.DType.STRUCT)
        ):
            # When unnesting a ROW in Presto, it produces N columns, so we need to fix the alias
            alias.set("columns", [c.this.copy() for c in exploded_type.expressions[0].expressions])
    elif isinstance(explode, exp.Inline):
        explode.replace(exp.Explode(this=explode.this.copy()))

    return explode_to_unnest_sql(
        self, expression, supports_left_join_unnest=self.SUPPORTS_LEFT_JOIN_UNNEST
    )


def amend_exploded_column_table(expression: exp.Expr) -> exp.Expr:
    # We check for expression.type because the columns can be amended only if types were inferred
    if isinstance(expression, exp.Select) and expression.type:
        for lateral in expression.args.get("laterals") or []:
            alias = lateral.args.get("alias")
            if (
                not isinstance(lateral.this, exp.Explode)
                or not isinstance(alias, exp.TableAlias)
                or len(alias.columns) != 1
            ):
                continue

            new_table = alias.this
            old_table = alias.columns[0].name.lower()

            # When transpiling a LATERAL VIEW EXPLODE Spark query, the exploded fields may be qualified
            # with the struct column, resulting in invalid Presto references that need to be amended
            for column in find_all_in_scope(expression, exp.Column, include_udtfs=True):
                if column.db.lower() == old_table:
                    column.set("table", column.args["db"].pop())
                elif column.table.lower() == old_table:
                    column.set("table", new_table.copy())
                elif column.name.lower() == old_table and isinstance(column.parent, exp.Dot):
                    column.parent.replace(exp.column(column.parent.expression, table=new_table))

    return expression


class PrestoGenerator(generator.Generator):
    DAYOFWEEK_ZERO_BASED = True
    DAYOFWEEK_ISO_NAME = "DAY_OF_WEEK"
    EXTRACT_DOW_IS_ZERO_BASED = False
    EXTRACT_ISODOW_SUPPORTED = False
    SELECT_KINDS = ()
    SUPPORTS_EXECUTE_IMMEDIATE = False
    SUPPORTS_DECODE_CASE = False
    SUPPORTS_MULTI_ARG_CHR = False
    SUPPORTS_TEMPORAL_PRECISION = False
    ANY_VALUE_IGNORES_NULLS = True
    # https://github.com/prestodb/presto/issues/8200
    SUPPORTS_LEFT_JOIN_UNNEST = False

    AFTER_HAVING_MODIFIER_TRANSFORMS = generator.AFTER_HAVING_MODIFIER_TRANSFORMS

    INTERVAL_ALLOWS_PLURAL_FORM = False
    JOIN_HINTS = False
    CAST_TO_INT_ROUNDS = True
    TABLE_HINTS = False
    QUERY_HINTS = False
    IS_BOOL_ALLOWED = False
    TZ_TO_WITH_TIME_ZONE = True
    NVL2_SUPPORTED = False
    STRUCT_DELIMITER = ("(", ")")
    LIMIT_ONLY_LITERALS = True
    SUPPORTS_SINGLE_ARG_CONCAT = False
    LIKE_PROPERTY_INSIDE_SCHEMA = True
    MULTI_ARG_DISTINCT = False
    SUPPORTS_TO_NUMBER = False
    HEX_FUNC = "TO_HEX"
    PARSE_JSON_NAME: str | None = "JSON_PARSE"
    PAD_FILL_PATTERN_IS_REQUIRED = True
    EXCEPT_INTERSECT_SUPPORT_ALL_CLAUSE = False
    SUPPORTS_MEDIAN = False
    SUPPORTS_COT = False
    SUPPORTS_SINH = False
    SUPPORTS_INVERSE_HYPERBOLIC_TRIG = False
    SUPPORTS_NANVL = False
    ARRAY_SIZE_NAME = "CARDINALITY"

    PROPERTIES_LOCATION = {
        **generator.Generator.PROPERTIES_LOCATION,
        exp.LocationProperty: exp.Properties.Location.UNSUPPORTED,
        exp.VolatileProperty: exp.Properties.Location.UNSUPPORTED,
    }

    TYPE_MAPPING = {
        **generator.Generator.TYPE_MAPPING,
        exp.DType.BINARY: "VARBINARY",
        exp.DType.BIT: "BOOLEAN",
        exp.DType.DATETIME: "TIMESTAMP",
        exp.DType.DATETIME64: "TIMESTAMP",
        exp.DType.FLOAT: "REAL",
        exp.DType.HLLSKETCH: "HYPERLOGLOG",
        exp.DType.INT: "INTEGER",
        exp.DType.STRUCT: "ROW",
        exp.DType.TEXT: "VARCHAR",
        exp.DType.TIMESTAMPTZ: "TIMESTAMP",
        exp.DType.TIMESTAMPNTZ: "TIMESTAMP",
        exp.DType.TIMETZ: "TIME",
    }

    TRANSFORMS = {
        **generator.Generator.TRANSFORMS,
        exp.AnyValue: rename_func("ARBITRARY"),
        exp.ApproxQuantile: lambda self, e: self.func(
            "APPROX_PERCENTILE",
            e.this,
            e.args.get("weight"),
            e.args.get("quantile"),
            e.args.get("accuracy"),
        ),
        exp.ArgMax: rename_func("MAX_BY"),
        exp.ArgMin: rename_func("MIN_BY"),
        exp.Array: transforms.preprocess(
            [transforms.inherit_struct_field_names],
            generator=lambda self, e: (
                self.func("ARRAY", e.expressions[0])
                if len(e.expressions) == 1
                and isinstance(e.expressions[0], (exp.Query, exp.Values))
                and not e.args.get("value_constructor")
                else f"ARRAY[{self.expressions(e, flat=True)}]"
            ),
        ),
        exp.ArrayAny: rename_func("ANY_MATCH"),
        exp.ArrayConcat: rename_func("CONCAT"),
        exp.ArrayContains: rename_func("CONTAINS"),
        exp.ArrayOverlaps: rename_func("ARRAYS_OVERLAP"),
        exp.ArrayPosition: array_position_sql(zero_on_miss=True),
        exp.ArraySort: _array_sort_sql,
        exp.ArrayToString: rename_func("ARRAY_JOIN"),
        exp.ArrayUniqueAgg: rename_func("SET_AGG"),
        exp.ArraySlice: array_slice_to_slice_sql,
        exp.AtTimeZone: rename_func("AT_TIMEZONE"),
        exp.BitwiseAnd: lambda self, e: self.func("BITWISE_AND", e.this, e.expression),
        exp.BitwiseLeftShift: rename_func("BITWISE_LEFT_SHIFT"),
        exp.BitwiseNot: lambda self, e: self.func("BITWISE_NOT", e.this),
        exp.BitwiseOr: lambda self, e: self.func("BITWISE_OR", e.this, e.expression),
        exp.BitwiseRightShift: rename_func("BITWISE_RIGHT_SHIFT"),
        exp.BitwiseXor: lambda self, e: self.func("BITWISE_XOR", e.this, e.expression),
        exp.Cast: transforms.preprocess([transforms.epoch_cast_to_ts]),
        exp.CurrentTime: lambda *_: "CURRENT_TIME",
        exp.CurrentTimestamp: lambda *_: "CURRENT_TIMESTAMP",
        exp.CurrentUser: lambda *_: "CURRENT_USER",
        exp.DateAdd: _date_delta_sql("DATE_ADD"),
        exp.DateDiff: _date_diff_sql,
        exp.DatetimeAdd: _date_delta_sql("DATE_ADD"),
        exp.DatetimeSub: _date_delta_sql("DATE_ADD", negate_interval=True),
        exp.DatetimeDiff: _date_diff_sql,
        exp.TimestampDiff: _date_diff_sql,
        exp.DateStrToDate: datestrtodate_sql,
        exp.DateToDi: lambda self, e: (
            f"CAST(DATE_FORMAT({self.sql(e, 'this')}, {type(self.dialect).DATEINT_FORMAT}) AS INT)"
        ),
        exp.DateSub: _date_delta_sql("DATE_ADD", negate_interval=True),
        exp.Decode: lambda self, e: encode_decode_sql(self, e, "FROM_UTF8"),
        exp.DiToDate: lambda self, e: (
            f"CAST(DATE_PARSE(CAST({self.sql(e, 'this')} AS VARCHAR), {type(self.dialect).DATEINT_FORMAT}) AS DATE)"
        ),
        exp.Encode: lambda self, e: encode_decode_sql(self, e, "TO_UTF8"),
        exp.FileFormatProperty: lambda self, e: f"format={self.sql(exp.Literal.string(e.name))}",
        exp.First: _first_last_sql,
        exp.FromISO8601Date: rename_func("FROM_ISO8601_DATE"),
        exp.FromISO8601Timestamp: rename_func("FROM_ISO8601_TIMESTAMP"),
        exp.FromTimeZone: lambda self, e: (
            f"WITH_TIMEZONE({self.sql(e, 'this')}, {self.sql(e, 'zone')}) AT TIME ZONE 'UTC'"
        ),
        exp.GenerateSeries: sequence_sql,
        exp.GenerateDateArray: sequence_sql,
        exp.If: if_sql(),
        exp.ILike: no_ilike_sql,
        exp.Initcap: _initcap_sql,
        exp.IsInf: rename_func("IS_INFINITE"),
        exp.Last: _first_last_sql,
        exp.Lateral: _explode_to_unnest_sql,
        exp.Left: left_to_substring_sql,
        exp.Levenshtein: unsupported_args("ins_cost", "del_cost", "sub_cost", "max_dist")(
            rename_func("LEVENSHTEIN_DISTANCE")
        ),
        exp.LogicalAnd: rename_func("BOOL_AND"),
        exp.LogicalOr: rename_func("BOOL_OR"),
        exp.Pivot: no_pivot_sql,
        exp.Quantile: _quantile_sql,
        exp.RegexpExtract: regexp_extract_sql,
        exp.RegexpExtractAll: regexp_extract_sql,
        exp.Right: right_to_substring_sql,
        exp.Schema: _schema_sql,
        exp.SchemaCommentProperty: lambda self, e: self.naked_property(e),
        exp.Select: transforms.preprocess(
            [
                transforms.eliminate_window_clause,
                transforms.eliminate_qualify,
                transforms.eliminate_distinct_on,
                transforms.explode_projection_to_unnest(1, unnest_map=True),
                transforms.eliminate_semi_and_anti_joins,
                amend_exploded_column_table,
            ]
        ),
        exp.SqlSecurityProperty: lambda self, e: f"SECURITY {self.sql(e.this)}",
        exp.StrPosition: lambda self, e: strposition_sql(self, e, supports_occurrence=True),
        exp.StrToDate: lambda self, e: f"CAST({_str_to_time_sql(self, e)} AS DATE)",
        exp.StrToMap: rename_func("SPLIT_TO_MAP"),
        exp.StrToTime: _str_to_time_sql,
        exp.StructExtract: struct_extract_sql,
        exp.Table: transforms.preprocess([transforms.unnest_generate_series]),
        exp.Timestamp: no_timestamp_sql,
        exp.TimestampAdd: _date_delta_sql("DATE_ADD"),
        exp.TimestampSub: _date_delta_sql("DATE_ADD", negate_interval=True),
        exp.TimeStrToDate: timestrtotime_sql,
        exp.TimeStrToTime: timestrtotime_sql,
        exp.TimeStrToUnix: lambda self, e: self.func(
            "TO_UNIXTIME", self.func("DATE_PARSE", e.this, type(self.dialect).TIME_FORMAT)
        ),
        exp.TimeToUnix: rename_func("TO_UNIXTIME"),
        exp.ToChar: lambda self, e: self.func("DATE_FORMAT", e.this, self.format_time(e)),
        exp.TryCast: transforms.preprocess([transforms.epoch_cast_to_ts]),
        exp.TsOrDiToDi: lambda self, e: (
            f"CAST(SUBSTR(REPLACE(CAST({self.sql(e, 'this')} AS VARCHAR), '-', ''), 1, 8) AS INT)"
        ),
        exp.TsOrDsAdd: _ts_or_ds_add_sql,
        exp.TsOrDsDiff: _ts_or_ds_diff_sql,
        exp.TsOrDsToDate: _ts_or_ds_to_date_sql,
        exp.Unhex: rename_func("FROM_HEX"),
        exp.UnixToStr: lambda self, e: self.func(
            "DATE_FORMAT",
            self.func("FROM_UNIXTIME", e.this),
            self.format_time(e) or self.dialect.TIME_FORMAT,
        ),
        exp.UnixToTime: _unix_to_time_sql,
        exp.UnixToTimeStr: lambda self, e: f"CAST(FROM_UNIXTIME({self.sql(e, 'this')}) AS VARCHAR)",
        exp.VariancePop: rename_func("VAR_POP"),
        exp.With: transforms.preprocess([transforms.add_recursive_cte_column_names]),
        exp.WithinGroup: transforms.preprocess([transforms.remove_within_group_for_percentiles]),
        # Note: Presto's TRUNCATE always returns DOUBLE, even with decimals=0, whereas
        # most dialects return INT (SQLite also returns REAL, see sqlite.py). This creates
        # a bidirectional transpilation gap: Presto→Other may change float division to int
        # division, and vice versa. Modeling precisely would require exp.FloatTrunc or
        # similar, deemed overengineering for this subtle semantic difference.
        exp.Trunc: rename_func("TRUNCATE"),
        exp.Xor: bool_xor_sql,
        exp.MD5Digest: rename_func("MD5"),
        exp.SHA: rename_func("SHA1"),
        exp.SHA1Digest: rename_func("SHA1"),
        exp.SHA2Digest: _sha2_digest_sql,
    }

    RESERVED_KEYWORDS = {
        "alter",
        "and",
        "as",
        "between",
        "by",
        "case",
        "cast",
        "constraint",
        "create",
        "cross",
        "current_time",
        "current_timestamp",
        "deallocate",
        "delete",
        "describe",
        "distinct",
        "drop",
        "else",
        "end",
        "escape",
        "except",
        "execute",
        "exists",
        "extract",
        "false",
        "for",
        "from",
        "full",
        "group",
        "having",
        "in",
        "inner",
        "insert",
        "intersect",
        "into",
        "is",
        "join",
        "left",
        "like",
        "natural",
        "not",
        "null",
        "on",
        "or",
        "order",
        "outer",
        "prepare",
        "right",
        "select",
        "table",
        "then",
        "true",
        "union",
        "using",
        "values",
        "when",
        "where",
        "with",
    }

    def datatype_sql(self, expression: exp.DataType) -> str:
        if not self.SUPPORTS_TEMPORAL_PRECISION and expression.this in exp.DataType.TEMPORAL_TYPES:
            if expression.expressions:
                if expression.expressions[0].name != "3":
                    self.unsupported(
                        "Presto only supports millisecond precision for temporal types"
                    )
                copied = expression.copy()
                copied.set("expressions", None)
                copied.parent = expression.parent
                copied.arg_key = expression.arg_key
                copied.index = expression.index
                expression = copied
        return super().datatype_sql(expression)

    def exists_sql(self, expression: exp.Exists) -> str:
        if expression.expression:
            return self.func("ANY_MATCH", expression.this, expression.expression)

        return super().exists_sql(expression)

    def _native_dayofweek_sql(self, expression: exp.DayOfWeek) -> str:
        # ISO Sunday is 7, so modulo 7 gives Sunday = 0.
        return self.sql(
            exp.paren(
                exp.DayOfWeekIso(this=expression.this.copy() if expression.this else None) % 7,
                copy=False,
            )
        )

    def extract_sql(self, expression: exp.Extract) -> str:
        date_part = expression.name

        if not date_part.startswith("EPOCH"):
            return super().extract_sql(expression)

        if date_part == "EPOCH_MILLISECOND":
            scale = 10**3
        elif date_part == "EPOCH_MICROSECOND":
            scale = 10**6
        elif date_part == "EPOCH_NANOSECOND":
            scale = 10**9
        else:
            scale = None

        value = expression.expression

        ts = exp.cast(value, to=exp.DType.TIMESTAMP.into_expr())
        to_unix: exp.Expr = exp.TimeToUnix(this=ts)

        if scale:
            to_unix = exp.Mul(this=to_unix, expression=exp.Literal.number(scale))

        return self.sql(to_unix)

    def addmonths_sql(self, expression: exp.AddMonths) -> str:
        this = expression.this
        if this.is_string or this.is_type(*exp.DataType.TEXT_TYPES):
            this = exp.TimeStrToTime(this=this)
        if expression.is_type(exp.DType.DATE) and not this.is_type(exp.DType.DATE):
            this = exp.cast(this, exp.DType.DATE)

        added = exp.DateAdd(this=this, expression=expression.expression, unit=exp.var("MONTH"))

        if not expression.args.get("preserve_end_of_month"):
            return self.sql(added)

        # Shift the original value by whole days to preserve its time of day.
        eom_shift = exp.DateDiff(
            this=exp.LastDay(this=added.copy()),
            expression=exp.cast(this, exp.DType.DATE),
            unit=exp.var("DAY"),
        )
        to_eom = exp.DateAdd(this=this.copy(), expression=eom_shift, unit=exp.var("DAY"))
        is_eom = exp.Day(this=this.copy()).eq(exp.Day(this=exp.LastDay(this=this.copy())))

        return self.sql(exp.case().when(is_eom, to_eom).else_(added))

    def jsonformat_sql(self, expression: exp.JSONFormat) -> str:
        this = expression.this
        is_json = expression.args.get("is_json")

        if this is None:
            return self.function_fallback_sql(expression)

        typed_this = this
        if not (is_json or typed_this.type):
            from sqlglot.optimizer.annotate_types import annotate_types

            typed_this = annotate_types(this.copy(), dialect=self.dialect)

        if not (is_json or typed_this.is_type(exp.DType.JSON)):
            copied = expression.copy()
            copied.set("this", exp.cast(this.copy(), exp.DType.JSON))
            copied.parent = expression.parent
            copied.arg_key = expression.arg_key
            copied.index = expression.index
            return self.function_fallback_sql(copied)

        return self.function_fallback_sql(expression)

    def md5_sql(self, expression: exp.MD5) -> str:
        this = expression.this

        if not this.type:
            from sqlglot.optimizer.annotate_types import annotate_types

            this = annotate_types(this, dialect=self.dialect)

        if this.is_type(*exp.DataType.TEXT_TYPES):
            this = exp.Encode(this=this, charset=exp.Literal.string("utf-8"))

        return self.func("LOWER", self.func("TO_HEX", self.func("MD5", self.sql(this))))

    def sha2_sql(self, expression: exp.SHA2) -> str:
        length = expression.text("length") or "256"
        if length not in ("256", "512"):
            self.unsupported(f"SHA{length} is not supported in Presto")

        this = expression.this

        if this.is_type(*exp.DataType.TEXT_TYPES):
            this = exp.Encode(this=this, charset=exp.Literal.string("utf-8"))

        return self.func("LOWER", self.func("TO_HEX", self.func(f"SHA{length}", self.sql(this))))

    def timetostr_sql(self, expression: exp.TimeToStr) -> str:
        if expression.args.get("joda"):
            from sqlglot.dialects.presto import Presto

            return self.func(
                "FORMAT_DATETIME",
                expression.this,
                self.format_time(
                    expression, Presto.INVERSE_JODA_TIME_MAPPING, Presto.INVERSE_JODA_TIME_TRIE
                ),
            )

        return self.func("DATE_FORMAT", expression.this, self.format_time(expression))

    def strtounix_sql(self, expression: exp.StrToUnix) -> str:
        # Since `TO_UNIXTIME` requires a `TIMESTAMP`, we need to parse the argument into one.
        # To do this, we first try to `DATE_PARSE` it, but since this can fail when there's a
        # timezone involved, we wrap it in a `TRY` call and use `PARSE_DATETIME` as a fallback,
        # which seems to be using the same time mapping as Hive, as per:
        # https://joda-time.sourceforge.net/apidocs/org/joda/time/format/DateTimeFormat.html
        this = expression.this
        value_as_text = exp.cast(this, exp.DType.TEXT)
        value_as_timestamp = exp.cast(this, exp.DType.TIMESTAMP) if this.is_string else this

        parse_without_tz = self.func("DATE_PARSE", value_as_text, self.format_time(expression))

        formatted_value = self.func("DATE_FORMAT", value_as_timestamp, self.format_time(expression))
        parse_with_tz = self.func(
            "PARSE_DATETIME",
            formatted_value,
            self.format_time(expression, Hive.INVERSE_TIME_MAPPING, Hive.INVERSE_TIME_TRIE),
        )
        coalesced = self.func("COALESCE", self.func("TRY", parse_without_tz), parse_with_tz)
        return self.func("TO_UNIXTIME", coalesced)

    def bracket_sql(self, expression: exp.Bracket) -> str:
        if expression.args.get("safe"):
            return bracket_to_element_at_sql(self, expression)
        return super().bracket_sql(expression)

    def struct_sql(self, expression: exp.Struct) -> str:
        if not expression.type:
            from sqlglot.optimizer.annotate_types import annotate_types

            annotate_types(expression, dialect=self.dialect)

        values: list[str] = []
        schema: list[str] = []
        unknown_type = False

        for e in expression.expressions:
            if isinstance(e, exp.PropertyEQ):
                if e.type and e.type.is_type(exp.DType.UNKNOWN):
                    unknown_type = True
                else:
                    schema.append(f"{self.sql(e, 'this')} {self.sql(e.type)}")
                values.append(self.sql(e, "expression"))
            else:
                values.append(self.sql(e))

        size = len(expression.expressions)

        if not size or len(schema) != size:
            if unknown_type:
                self.unsupported(
                    "Cannot convert untyped key-value definitions (try annotate_types)."
                )
            return self.func("ROW", *values)
        return f"CAST(ROW({', '.join(values)}) AS ROW({', '.join(schema)}))"

    def interval_sql(self, expression: exp.Interval) -> str:
        this = expression.this
        if this and expression.text("unit").upper().startswith("WEEK"):
            if not this.is_string:
                return f"({self.sql(this)} * INTERVAL '7' DAY)"
            if is_float(this.name):
                return f"({this.name} * INTERVAL '7' DAY)"
        return super().interval_sql(expression)

    def transaction_sql(self, expression: exp.Transaction) -> str:
        modes = expression.args.get("modes")
        modes = f" {', '.join(modes)}" if modes else ""
        return f"START TRANSACTION{modes}"

    def offset_limit_modifiers(
        self, expression: exp.Expr, fetch: bool, limit: exp.Fetch | exp.Limit | None
    ) -> list[str]:
        return [
            self.sql(expression, "offset"),
            self.sql(limit),
        ]

    def create_sql(self, expression: exp.Create) -> str:
        """
        Presto doesn't support CREATE VIEW with expressions (ex: `CREATE VIEW x (cola)` then `(cola)` is the expression),
        so we need to remove them
        """
        kind = expression.args["kind"]
        schema = expression.this
        if kind == "VIEW" and schema.expressions:
            copied = expression.copy()
            copied.this.set("expressions", None)
            copied.parent = expression.parent
            copied.arg_key = expression.arg_key
            copied.index = expression.index
            expression = copied
        return super().create_sql(expression)

    def delete_sql(self, expression: exp.Delete) -> str:
        """
        Presto only supports DELETE FROM for a single table without an alias, so we need
        to remove the unnecessary parts. If the original DELETE statement contains more
        than one table to be deleted, we can't safely map it 1-1 to a Presto statement.
        """
        tables = expression.args.get("tables") or [expression.this]
        if len(tables) > 1:
            return super().delete_sql(expression)

        copied = expression.copy()
        copied_tables = copied.args.get("tables") or [copied.this]
        table = copied_tables[0]
        copied.set("this", table)
        copied.set("tables", None)

        if isinstance(table, exp.Table):
            table_alias = table.args.get("alias")
            if table_alias:
                alias_lower = table_alias.name.lower()
                table_alias.pop()
                if alias_lower:
                    _rewrite_delete_alias_columns(copied, alias_lower, table)

        copied.parent = expression.parent
        copied.arg_key = expression.arg_key
        copied.index = expression.index
        return super().delete_sql(copied)

    def jsonextract_sql(self, expression: exp.JSONExtract) -> str:
        is_json_extract = self.dialect.settings.get("variant_extract_is_json_extract", True)

        # Generate JSON_EXTRACT unless the user has configured that a Snowflake / Databricks
        # VARIANT extract (e.g. col:x.y) should map to dot notation (i.e ROW access) in Presto/Trino
        if not expression.args.get("variant_extract") or is_json_extract:
            return self.func(
                "JSON_EXTRACT", expression.this, expression.expression, *expression.expressions
            )

        this = self.sql(expression, "this")

        # Convert the JSONPath extraction `JSON_EXTRACT(col, '$.x.y) to a ROW access col.x.y
        segments = []
        for path_key in expression.expression.expressions[1:]:
            if not isinstance(path_key, exp.JSONPathKey):
                # Cannot transpile subscripts, wildcards etc to dot notation
                self.unsupported(f"Cannot transpile JSONPath segment '{path_key}' to ROW access")
                continue
            key = path_key.this
            if not exp.SAFE_IDENTIFIER_RE.match(key):
                key = f'"{key}"'
            segments.append(f".{key}")

        expr = "".join(segments)

        return f"{this}{expr}"

    def groupconcat_sql(self, expression: exp.GroupConcat) -> str:
        this = expression.this
        if isinstance(this, exp.Limit):
            self.unsupported("ARRAY_AGG does not support LIMIT.")
            this = this.this
        return self.func(
            "ARRAY_JOIN",
            self.func("ARRAY_AGG", this),
            expression.args.get("separator") or exp.Literal.string(","),
        )

    def unnest_sql(self, expression: exp.Unnest) -> str:
        if query := transforms.unnest_with_offset(
            expression, input_columns=("_value", "_ordinality")
        ):
            if isinstance(expression.parent, exp.Join):
                return self.sql(exp.Lateral(this=query))
            return self.sql(query)
        return super().unnest_sql(expression)

    def parsejson_sql(self, expression: exp.ParseJSON) -> str:
        if expression.args.get("safe") is True and not isinstance(expression.parent, exp.Try):
            return self.sql(
                exp.Try(
                    this=exp.ParseJSON(
                        this=expression.this.copy() if expression.this else None,
                        expression=expression.expression.copy() if expression.expression else None,
                    )
                )
            )
        return super().parsejson_sql(expression)

    def arraysize_sql(self, expression: exp.ArraySize) -> str:
        if not expression.expression and is_json_expr(expression.this, include_variant=True):
            return self.func("JSON_ARRAY_LENGTH", expression.this)
        return super().arraysize_sql(expression)

    def lastday_sql(self, expression: exp.LastDay) -> str:
        unit_expr = expression.args.get("unit")
        if not unit_expr or (
            isinstance(unit_expr, (exp.Var, exp.Literal)) and unit_expr.name.upper() == "MONTH"
        ):
            return self.func("LAST_DAY_OF_MONTH", expression.this)

        if not expression.this:
            return self.function_fallback_sql(expression)

        date_expr = expression.this.copy()
        dow = week_unit_to_dow(unit_expr, allow_literal=True)
        if dow is not None:
            shift = (8 - dow) % 7
            add_back = 6 - shift
            shifted: exp.Expr = (
                exp.DateAdd(
                    this=date_expr,
                    expression=exp.Literal.number(shift),
                    unit=exp.Literal.string("DAY"),
                )
                if shift
                else date_expr
            )
            trunc = exp.TimestampTrunc(this=shifted, unit=exp.Literal.string("WEEK"))
            res: exp.Expr = (
                exp.DateAdd(
                    this=trunc,
                    expression=exp.Literal.number(add_back),
                    unit=exp.Literal.string("DAY"),
                )
                if add_back
                else trunc
            )
            return self.sql(exp.cast(res, exp.DType.DATE))

        if isinstance(unit_expr, (exp.Var, exp.Literal)):
            unit = unit_expr.name.upper()
            if unit == "YEAR":
                trunc = exp.TimestampTrunc(this=date_expr, unit=exp.Literal.string("YEAR"))
                plus_one = exp.DateAdd(
                    this=trunc,
                    expression=exp.Literal.number(1),
                    unit=exp.Literal.string("YEAR"),
                )
                minus_one = exp.DateAdd(
                    this=plus_one,
                    expression=exp.Literal.number(-1),
                    unit=exp.Literal.string("DAY"),
                )
                return self.sql(exp.cast(minus_one, exp.DType.DATE))

            if unit == "QUARTER":
                trunc = exp.TimestampTrunc(this=date_expr, unit=exp.Literal.string("QUARTER"))
                plus_three = exp.DateAdd(
                    this=trunc,
                    expression=exp.Literal.number(3),
                    unit=exp.Literal.string("MONTH"),
                )
                minus_one = exp.DateAdd(
                    this=plus_three,
                    expression=exp.Literal.number(-1),
                    unit=exp.Literal.string("DAY"),
                )
                return self.sql(exp.cast(minus_one, exp.DType.DATE))

        self.unsupported(f"Unsupported date part '{unit_expr}' in LAST_DAY function")
        return self.function_fallback_sql(expression)

    def _trunc_sql(self, expression: exp.DateTrunc | exp.TimestampTrunc) -> str:
        self._warn_unsupported_arg(expression, "zone")
        raw_unit = expression.args.get("unit")
        if (
            isinstance(raw_unit, exp.WeekStart)
            and expression.this
            and (dow := week_unit_to_dow(raw_unit)) is not None
            and dow != 1
        ):
            shift_days = 1 if dow == 7 else 1 - dow
            shifted = exp.DateAdd(
                this=expression.this.copy(),
                expression=exp.Literal.number(shift_days),
                unit=exp.Literal.string("DAY"),
            )
            trunc = exp.TimestampTrunc(this=shifted, unit=exp.Literal.string("WEEK"))
            unshifted = exp.DateAdd(
                this=trunc,
                expression=exp.Literal.number(-shift_days),
                unit=exp.Literal.string("DAY"),
            )
            return self.sql(unshifted)

        return self.func("DATE_TRUNC", weekstart_unit_to_str(self, expression), expression.this)

    def datetrunc_sql(self, expression: exp.DateTrunc) -> str:
        return self._trunc_sql(expression)

    def timestamptrunc_sql(self, expression: exp.TimestampTrunc) -> str:
        return self._trunc_sql(expression)

    def substring_sql(self, expression: exp.Substring) -> str:
        start = expression.args.get("start")
        if expression.args.get("zero_start") and start is not None:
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
        return self.func("SUBSTR", expression.this, start, expression.args.get("length"))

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
            arr = exp.Split(this=this.copy(), expression=delim_expr.copy())
            sliced = exp.func("SLICE", arr, exp.Literal.number(1), end_expr)
            return exp.ArrayToString(this=sliced, expression=delim_expr.copy())

        def _make_neg(count_expr: exp.Expr, known_val: int | None) -> exp.Expr:
            arr = exp.Split(this=this.copy(), expression=delim_expr.copy())
            card = exp.ArraySize(this=exp.Split(this=this.copy(), expression=delim_expr.copy()))
            if known_val == -1:
                idx: exp.Expr = card
                length: exp.Expr = exp.Literal.number(1)
            elif known_val is not None:
                idx = card - (-(known_val + 1))
                length = exp.Literal.number(-known_val)
            else:
                idx = card + count_expr + 1
                length = exp.Abs(this=count_expr.copy())
            start_idx = exp.Greatest(this=exp.Literal.number(1), expressions=[idx])
            sliced = exp.func("SLICE", arr, start_idx, length)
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

        # Preserve native Presto/Trino/Athena round-trip and NULL-on-OOB semantics when no
        # cross-dialect flag is set, delimiter is not '', and index is positive or dynamic.
        if (
            not empty_whole
            and not zero_as_one
            and delim_str != ""
            and (idx_val is None or idx_val > 0)
        ):
            return self.func("SPLIT_PART", this, delimiter, part_index)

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
            # Presto/Trino SPLIT/SPLIT_PART throw on '' delimiter; emulate char-splitting via SUBSTR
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

        def _coalesced_split_part(pos_idx: int) -> exp.Expr:
            return exp.Coalesce(
                this=exp.Anonymous(
                    this="SPLIT_PART",
                    expressions=[this.copy(), delimiter.copy(), exp.Literal.number(pos_idx)],
                ),
                expressions=[exp.Literal.string("")],
            )

        def _element_at(idx_expr: exp.Expr) -> exp.Expr:
            return exp.Coalesce(
                this=exp.func(
                    "ELEMENT_AT",
                    exp.Split(this=this.copy(), expression=delimiter.copy()),
                    idx_expr,
                ),
                expressions=[exp.Literal.string("")],
            )

        if idx_val is not None and delim_str is not None:
            body = (
                _coalesced_split_part(idx_val)
                if idx_val > 0
                else _element_at(exp.Literal.number(idx_val))
            )
            return _wrap_null(body)

        case_expr = exp.case()
        if null_checks:
            case_expr = case_expr.when(exp.or_(*null_checks), exp.null())

        if idx_val is not None:
            # Dynamic delimiter with known non-zero index: guard d = '' before SPLIT/SPLIT_PART
            case_expr = case_expr.when(
                delimiter.copy().eq(exp.Literal.string("")),
                _empty_delim_branch(exp.Literal.number(idx_val), idx_val),
            )
            body = (
                _coalesced_split_part(idx_val)
                if idx_val > 0
                else _element_at(exp.Literal.number(idx_val))
            )
            return self.sql(case_expr.else_(body))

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
        return self.sql(case_expr.else_(_element_at(eff_idx)))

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
        if unwrapped_mod is not None and unwrapped_mod.is_string:
            has_g = "g" in unwrapped_mod.name
            extra_flags = sorted({ch for ch in unwrapped_mod.name if ch != "g"})
            if extra_flags:
                self.unsupported(
                    f"Regexp flags {extra_flags} are not supported in Presto REGEXP_REPLACE."
                )
        elif modifiers is not None:
            self.unsupported("Presto REGEXP_REPLACE does not support the modifiers parameter.")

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
                self.unsupported("Presto REGEXP_REPLACE does not support the position parameter.")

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
                self.unsupported("Presto REGEXP_REPLACE does not support the occurrence parameter.")
        elif expression.args.get("single_replace") and not has_g:
            self.unsupported("Presto REGEXP_REPLACE always replaces all occurrences.")

        return self.func(
            "REGEXP_REPLACE",
            this,
            pattern,
            replacement if replacement is not None else exp.Literal.string(""),
        )

    def add_sql(self, expression: exp.Add) -> str:
        return date_arith_binary_sql(self, expression, "+")

    def sub_sql(self, expression: exp.Sub) -> str:
        return date_arith_binary_sql(self, expression, "-")
