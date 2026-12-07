from __future__ import annotations

import itertools
import re
import typing as t
from collections import Counter

from sqlglot import alias, exp
from sqlglot.dialects.dialect import (
    AliasPrecedence,
    Dialect,
    DialectType,
    NormalizationStrategy,
    UsingColumnOrder,
)
from sqlglot.errors import OptimizeError, highlight_sql
from sqlglot.helper import tsort
from sqlglot.optimizer.annotate_types import TypeAnnotator
from sqlglot.optimizer.helpers import (
    SHADOWED_OUTER_META,
    enclosing_semi_join,
    is_comma_join,
    is_implicit_group_by_all,
    is_implicit_lateral_dialect,
    is_lambda_param,
)
from sqlglot.optimizer.resolver import Resolver
from sqlglot.optimizer.scope import (
    Scope,
    build_scope,
    find_all_in_scope,
    find_in_scope,
    is_in_query_order,
    query_orders,
    traverse_scope,
    walk_in_scope,
)
from sqlglot.optimizer.simplify import simplify_parens
from sqlglot.schema import Schema, ensure_schema

if t.TYPE_CHECKING:
    from sqlglot._typing import E
    from collections.abc import Iterable


GROUPING_CONTAINERS = (exp.Group, exp.GroupingSets, exp.Cube, exp.Rollup, exp.Tuple, exp.Paren)
_SET_OP_ORDER_OUTPUT_REF_META = "set_op_order_output_ref"
_DOT_TARGET_TYPES = (
    *exp.DataType.NESTED_TYPES,
    exp.DType.JSON,
    exp.DType.JSONB,
    exp.DType.VARIANT,
    exp.DType.SUPER,
    exp.DType.NULL,
    exp.DType.UNKNOWN,
)


def qualify_columns(
    expression: E,
    schema: dict[str, object] | Schema,
    expand_alias_refs: bool = True,
    expand_stars: bool = True,
    allow_partial_qualification: bool = False,
    dialect: DialectType = None,
) -> E:
    """
    Rewrite sqlglot AST to have fully qualified columns.

    Example:
        >>> import sqlglot
        >>> schema = {"tbl": {"col": "INT"}}
        >>> expression = sqlglot.parse_one("SELECT col FROM tbl")
        >>> qualify_columns(expression, schema).sql()
        'SELECT tbl.col AS col FROM tbl'

    Args:
        expression: Expr to qualify.
        schema: Database schema.
        expand_alias_refs: Whether to expand references to aliases.
        expand_stars: Whether to expand star queries. This is a necessary step
            for most of the optimizer's rules to work; do not set to False unless you
            know what you're doing!
        allow_partial_qualification: Whether to allow partial qualification.

    Returns:
        The qualified expression.

    Notes:
        - A source may carry a chain of (UN)PIVOT operators; each one is resolved against
          the output of the one before it, and the last one's alias names the result
        - Alias expansion requires known source columns when an input column could shadow
          the alias. An unresolved collision raises an OptimizeError.
    """
    schema = ensure_schema(schema, dialect=dialect)
    annotator = TypeAnnotator(schema)
    dialect = schema.dialect or Dialect()
    pseudocolumns = dialect.PSEUDOCOLUMNS
    convert_dots_early = expand_alias_refs and dialect.PREFER_PROJECTION_ALIASES_IN_DOT_PATHS
    expand_forward = expand_alias_refs and dialect.SUPPORTS_FORWARD_ALIAS_REFS
    prepare_projection_aliases = convert_dots_early or expand_forward

    # Qualified scopes that still lack types, in traversal order (sources precede dependents)
    unannotated_scopes: list[Scope] = []
    scope_renamed_outputs: dict[int, dict[str, str]] = {}
    preserved_outer_column_scopes: set[int] = set()
    all_scopes = traverse_scope(expression)

    # Pre-check SetOperations whose ORDER BY subqueries reference a renamed outer_column
    # that would collide with a subquery source/projection; preserve outer_columns on the
    # SetOperation wrapper instead of pushing them into the SetOperation's branches.
    for s in all_scopes:
        if (
            isinstance(s.expression, exp.SetOperation)
            and s.outer_columns
            and _has_unsafe_order_by_subquery_rename(s, Resolver(s, schema), schema, dialect)
        ):
            preserved_outer_column_scopes.add(id(s.expression))
            s.outer_columns = []
            stack = list(s.set_operation_scopes)
            while stack:
                branch = stack.pop()
                branch.outer_columns = []
                stack.extend(branch.set_operation_scopes)

    for scope in all_scopes:
        if dialect.PREFER_CTE_ALIAS_COLUMN:
            pushdown_cte_alias_columns(scope)

        scope_expression = scope.expression
        is_select = isinstance(scope_expression, exp.Select)

        _separate_pseudocolumns(scope, pseudocolumns)

        scope._ensure_collected()
        for column in scope._raw_columns:
            if column.meta_get(SHADOWED_OUTER_META):
                column.meta.pop(SHADOWED_OUTER_META, None)

        resolver = Resolver(scope, schema)

        _qualify_comprehensions(scope, resolver)

        _pop_table_column_aliases(scope.ctes, preserved_outer_column_scopes)
        _pop_table_column_aliases(scope.derived_tables, preserved_outer_column_scopes)

        using_column_tables, using_columns = _expand_using(scope, resolver)

        if prepare_projection_aliases:
            if convert_dots_early:
                _convert_columns_to_dots(scope, resolver, prefer_projection_aliases=True)
            if expand_forward:
                _expand_forward_alias_refs(scope, resolver)

        if dialect.FORCE_EARLY_ALIAS_REF_EXPANSION and expand_alias_refs:
            _expand_alias_refs(
                scope,
                resolver,
                dialect,
                expand_only_groupby=dialect.EXPAND_ONLY_GROUP_ALIAS_REF,
            )

        if not convert_dots_early:
            _convert_columns_to_dots(scope, resolver)

        _qualify_columns(
            scope,
            resolver,
            allow_partial_qualification=allow_partial_qualification,
        )

        # Refresh classification caches: a column just qualified in place may have been cached as external
        scope.clear_column_cache()

        if is_select and expand_stars:
            _expand_stars(
                scope,
                resolver,
                using_column_tables,
                using_columns,
                pseudocolumns,
                annotator,
                unannotated_scopes,
            )

        # HAVING precedence can depend on positional GROUP BY targets within a star.
        if expand_alias_refs:
            _expand_alias_refs(scope, resolver, dialect)

        renamed_outputs: dict[str, str] = {}
        if isinstance(scope_expression, exp.Select):
            if scope.outer_columns:
                if _has_unsafe_order_by_subquery_rename(scope, resolver, schema, dialect):
                    preserved_outer_column_scopes.add(id(scope_expression))
                    scope.outer_columns = []
                else:
                    pre_selects = scope_expression.named_selects
                    case_insensitive = (
                        dialect.normalization_strategy in _CASE_INSENSITIVE_STRATEGIES
                    )
                    counts = Counter(s.lower() if case_insensitive else s for s in pre_selects)
                    renamed_outputs = {
                        old: new
                        for old, new in zip(pre_selects, scope.outer_columns)
                        if old
                        and new
                        and old != new
                        and counts[old.lower() if case_insensitive else old] == 1
                    }
                    scope_renamed_outputs[id(scope)] = renamed_outputs
            qualify_outputs(scope, dialect=dialect)
        elif isinstance(scope_expression, exp.SetOperation) and scope.set_operation_scopes:
            left_renames = scope_renamed_outputs.get(id(scope.set_operation_scopes[0]), {})
            if scope_expression.args.get("by_name"):
                right_renames = scope_renamed_outputs.get(id(scope.set_operation_scopes[1]), {})
                renamed_outputs = {**right_renames, **left_renames}
            else:
                renamed_outputs = left_renames
            if renamed_outputs:
                scope_renamed_outputs[id(scope)] = renamed_outputs

        _expand_group_by(scope, dialect)

        # DISTINCT ON and ORDER BY follow the same rules (tested in DuckDB, Postgres, ClickHouse)
        # https://www.postgresql.org/docs/current/sql-select.html#SQL-DISTINCT
        _expand_order_by_and_distinct_on(
            scope, resolver, using_column_tables, renamed_outputs=renamed_outputs
        )

        if isinstance(scope_expression, exp.SetOperation):
            _tag_set_operation_order_subquery_refs(scope, schema, dialect)

        if dialect.ANNOTATE_ALL_SCOPES:
            annotator.annotate_scope(scope)
        elif dialect.SUPPORTS_STRUCT_STAR_EXPANSION:
            unannotated_scopes.append(scope)

    return expression


_CASE_INSENSITIVE_STRATEGIES = (
    NormalizationStrategy.CASE_INSENSITIVE,
    NormalizationStrategy.CASE_INSENSITIVE_UPPERCASE,
    NormalizationStrategy.CASE_INSENSITIVE_EXCEPT_TABLES,
)


def _names_match(left: str, right: str, dialect: Dialect | None = None) -> bool:
    if dialect is not None and dialect.normalization_strategy in _CASE_INSENSITIVE_STRATEGIES:
        return left.lower() == right.lower()
    return left == right


def _lookup_rename(name: str, renames: dict[str, str], dialect: Dialect) -> tuple[str, str] | None:
    if name in renames:
        return name, renames[name]
    if dialect.normalization_strategy in _CASE_INSENSITIVE_STRATEGIES:
        lowered = name.lower()
        for old, new in renames.items():
            if old.lower() == lowered:
                return old, new
    return None


def _tag_set_operation_order_subquery_refs(scope: Scope, schema: Schema, dialect: Dialect) -> None:
    query = scope.expression
    if not isinstance(query, exp.SetOperation):
        return
    orders = query_orders(query)
    if not orders:
        return

    for order in orders:
        for col in order.find_all(exp.Column):
            if col.meta_get(_SET_OP_ORDER_OUTPUT_REF_META):
                col.meta.pop(_SET_OP_ORDER_OUTPUT_REF_META, None)

    output_names = [name for name in query.named_selects if name]
    if not output_names:
        return

    top_queries: list[exp.Query] = []
    for order in orders:
        for node in order.walk(
            prune=lambda n: isinstance(n, exp.Query) and not isinstance(n, exp.Subquery)
        ):
            if isinstance(node, exp.Query) and not isinstance(node, exp.Subquery):
                top_queries.append(node)

    if not top_queries:
        return

    cte_sources = scope.cte_sources
    resolver_cache: dict[int, Resolver] = {}

    def _get_resolver(s: Scope) -> Resolver:
        sid = id(s)
        res = resolver_cache.get(sid)
        if res is None:
            res = Resolver(s, schema)
            resolver_cache[sid] = res
        return res

    def _resolves_locally(col: exp.Column, sub_scope: Scope) -> bool:
        cur: Scope | None = sub_scope
        while cur is not None:
            cur_resolver = _get_resolver(cur)
            if any(_names_match(col.name, c, dialect) for c in cur_resolver.all_columns):
                return True
            if cte_sources:
                for src_node, _ in cur.selected_sources.values():
                    if isinstance(src_node, exp.Table) and not src_node.db and not src_node.catalog:
                        cte_scope = cte_sources.get(src_node.name)
                        if (
                            cte_scope is None
                            and dialect.normalization_strategy in _CASE_INSENSITIVE_STRATEGIES
                        ):
                            cte_scope = next(
                                (
                                    cs
                                    for cname, cs in cte_sources.items()
                                    if _names_match(src_node.name, cname, dialect)
                                ),
                                None,
                            )
                        if (
                            cte_scope is not None
                            and isinstance(cte_scope.expression, exp.Query)
                            and any(
                                _names_match(col.name, sel, dialect)
                                for sel in cte_scope.expression.named_selects
                                if sel
                            )
                        ):
                            return True
            if isinstance(cur.expression, exp.Query):
                clause = col.find_ancestor(exp.Order, exp.Group, exp.Having, exp.Qualify, exp.Query)
                in_alias_clause = is_in_query_order(col, cur.expression) or (
                    clause is not None
                    and not isinstance(clause, exp.Query)
                    and clause.parent is cur.expression
                )
                if in_alias_clause and any(
                    _names_match(col.name, sel, dialect)
                    for sel in cur.expression.named_selects
                    if sel
                ):
                    return True
            if not cur.can_be_correlated:
                break
            cur = cur.parent
        return False

    for order_query in top_queries:
        for sub_scope in traverse_scope(order_query):
            if not isinstance(sub_scope.expression, exp.Query):
                continue
            sub_scope._ensure_collected()
            for col in sub_scope._raw_columns:
                if col.table:
                    continue
                matched = next(
                    (out for out in output_names if _names_match(col.name, out, dialect)),
                    None,
                )
                if matched is not None and not _resolves_locally(col, sub_scope):
                    col.meta[_SET_OP_ORDER_OUTPUT_REF_META] = matched


def _is_in_nested_query(node: exp.Expr, stop: exp.Expr) -> bool:
    cur: exp.Expr | None = node
    while cur is not None and cur is not stop:
        if isinstance(cur, exp.Query):
            return True
        cur = cur.parent
    return False


def _is_in_query_order_subquery(
    column: exp.Column, query: exp.Query, orders: list[exp.Order]
) -> bool:
    seen_query = False
    cur: exp.Expr | None = column.parent
    while cur is not None:
        if isinstance(cur, exp.Order) and any(cur is o for o in orders):
            return seen_query
        if cur is query:
            return False
        if isinstance(cur, exp.Query):
            seen_query = True
        cur = cur.parent
    return False


def _has_unsafe_order_by_subquery_rename(
    scope: Scope,
    resolver: Resolver,
    schema: Schema,
    dialect: Dialect,
) -> bool:
    query = scope.expression
    if not isinstance(query, exp.Query) or not scope.outer_columns:
        return False

    pre_selects = query.named_selects
    case_insensitive = dialect.normalization_strategy in _CASE_INSENSITIVE_STRATEGIES
    counts = Counter(s.lower() if case_insensitive else s for s in pre_selects)
    renames = {
        old: new
        for old, new in zip(pre_selects, scope.outer_columns)
        if old and new and old != new and counts[old.lower() if case_insensitive else old] == 1
    }

    if isinstance(query, exp.SetOperation):
        # SetOperation ORDER BY subqueries are not scoped by traverse_scope, so preserve
        # outer_columns whenever any ORDER BY query references a renamed output column
        # (or the SetOperation uses star / BY NAME projections whose pre-qualify names can shift).
        orders = query_orders(query)
        if not orders:
            return False
        order_queries = [q for order in orders for q in order.find_all(exp.Query)]
        if not order_queries:
            return False
        has_by_name = bool(query.args.get("by_name"))
        if not has_by_name:
            branch_stack = list(scope.set_operation_scopes)
            while branch_stack:
                branch = branch_stack.pop()
                if isinstance(branch.expression, exp.SetOperation):
                    if branch.expression.args.get("by_name"):
                        has_by_name = True
                        break
                    branch_stack.extend(branch.set_operation_scopes)
        if "*" in pre_selects or any(s.is_star for s in query.selects) or has_by_name:
            return True
        return bool(renames) and any(
            not col.table and any(_names_match(col.name, old, dialect) for old in renames)
            for order_query in order_queries
            for col in order_query.find_all(exp.Column)
        )

    if not renames:
        return False

    orders = query_orders(query)
    if not orders:
        return False

    order_subq_cols = [
        (col, matched)
        for col in scope.unqualified_columns
        if (matched := _lookup_rename(col.name, renames, dialect)) is not None
        and _is_in_query_order_subquery(col, query, orders)
    ]
    if not order_subq_cols:
        return False

    existing_outputs = set(pre_selects)
    tables_as_cols = bool(dialect.TABLES_REFERENCEABLE_AS_COLUMNS)
    column_scope_map = _build_column_scope_map(scope)

    for col, (old_name, new_name) in order_subq_cols:
        if (
            resolver.has_unknown_sources
            or any(_names_match(c, new_name, dialect) for c in resolver.all_columns)
            or (
                tables_as_cols
                and any(_names_match(src, new_name, dialect) for src in scope.selected_sources)
            )
            or sum(1 for c in scope.outer_columns if c and _names_match(c, new_name, dialect)) > 1
            or any(
                not _names_match(other, old_name, dialect)
                and _names_match(other, new_name, dialect)
                for other in existing_outputs
            )
        ):
            return True

        cur = column_scope_map.get(id(col))
        while cur is not None and cur is not scope:
            cur_resolver = Resolver(cur, schema)
            if cur_resolver.has_unknown_sources or any(
                _names_match(c, new_name, dialect) for c in cur_resolver.all_columns
            ):
                return True
            if tables_as_cols and any(
                _names_match(src, new_name, dialect) for src in cur.selected_sources
            ):
                return True
            if isinstance(cur.expression, exp.Query) and any(
                _names_match(sel_name, new_name, dialect)
                for sel_name in cur.expression.named_selects
                if sel_name
            ):
                return True
            cur = cur.parent

    return False


def _is_valid_shadowed_outer(column: exp.Column, scope: Scope) -> bool:
    return bool(
        column.meta_get(SHADOWED_OUTER_META)
        and (scope.can_be_correlated or id(column) not in scope.column_index)
    )


def _is_inner_order_by_alias(
    column: exp.Column, stop_expr: exp.Expr, dialect: Dialect | None = None
) -> bool:
    if column.table:
        return False
    cur: exp.Expr | None = column.parent
    while cur is not None and cur is not stop_expr:
        if (
            isinstance(cur, exp.Query)
            and is_in_query_order(column, cur)
            and any(_names_match(column.name, sel, dialect) for sel in cur.named_selects if sel)
        ):
            return True
        cur = cur.parent
    return False


def _is_valid_order_by_alias(
    column: exp.Column, scope: Scope, dialect: Dialect | None = None
) -> bool:
    if column.table:
        return False
    if id(column) not in scope.column_index and _is_inner_order_by_alias(
        column, scope.expression, dialect
    ):
        return True
    cur: Scope | None = scope
    while cur is not None:
        if (
            isinstance(cur.expression, exp.Query)
            and is_in_query_order(column, cur.expression)
            and any(
                _names_match(column.name, sel, dialect)
                for sel in cur.expression.named_selects
                if sel
            )
        ):
            return True
        if not cur.can_be_correlated:
            break
        cur = cur.parent
    return False


def _is_bound_in_parent(prev: Scope, cur: Scope, table: str) -> bool:
    if prev.is_cte or prev.is_derived_table:
        return False
    if prev.is_udtf:
        return table in prev.lateral_sources and table not in cur.semi_or_anti_join_tables
    if table in cur.semi_or_anti_join_tables:
        return enclosing_semi_join(prev.expression, cur) == table
    return table in cur.selected_sources


def _is_implicit_lateral_column(column: exp.Column, scope: Scope, dialect: Dialect | None) -> bool:
    if not (column.table and is_implicit_lateral_dialect(dialect)):
        return False
    cur: Scope | None = scope
    prev: Scope | None = None
    while cur is not None:
        if prev is not None and _is_bound_in_parent(prev, cur, column.table):
            return False
        if cur.is_derived_table:
            parent = cur.parent
            if (
                parent is not None
                and column.table in cur._preceding_sources
                and column.table not in parent.semi_or_anti_join_tables
            ):
                return True
        if not (
            cur.can_be_correlated or cur.is_set_operation or cur.is_cte or cur.is_derived_table
        ):
            break
        prev = cur
        cur = cur.parent
    return False


def _is_bound_within_derived_table(inner: Scope, dts: Scope, col_table: str) -> bool:
    cur: Scope | None = inner
    prev: Scope | None = None
    while cur is not None and cur is not dts:
        if prev is not None and _is_bound_in_parent(prev, cur, col_table):
            return True
        if (
            cur.is_derived_table
            and cur.parent is not None
            and col_table in cur._preceding_sources
            and col_table not in cur.parent.semi_or_anti_join_tables
        ):
            return True
        prev = cur
        cur = cur.parent
    return prev is not None and _is_bound_in_parent(prev, dts, col_table)


def validate_qualify_columns(
    expression: E, sql: str | None = None, dialect: DialectType = None
) -> E:
    """Raise an `OptimizeError` if any columns aren't qualified"""
    resolved_dialect = Dialect.get_or_raise(dialect) if dialect is not None else None
    all_unqualified_columns = []
    for scope in traverse_scope(expression):
        if isinstance(scope.expression, exp.Select):
            unqualified_columns = [
                c
                for c in scope.unqualified_columns
                if not _is_valid_shadowed_outer(c, scope)
                and not _is_valid_order_by_alias(c, scope, resolved_dialect)
            ]
            external_columns = [
                c
                for c in scope.external_columns
                if not _is_valid_shadowed_outer(c, scope)
                and not _is_valid_order_by_alias(c, scope, resolved_dialect)
                and not _is_implicit_lateral_column(c, scope, resolved_dialect)
            ]

            if external_columns and not scope.is_correlated_subquery and not scope.pivots:
                column = external_columns[0]
                for_table = f" for table: '{column.table}'" if column.table else ""
                line = column.this.meta_get("line")
                col = column.this.meta_get("col")
                start = column.this.meta_get("start")
                end = column.this.meta_get("end")

                error_msg = f"Column '{column.name}' could not be resolved{for_table}."
                if line and col:
                    error_msg += f" Line: {line}, Col: {col}"
                if sql and start is not None and end is not None:
                    formatted_sql = highlight_sql(sql, [(start, end)])[0]
                    error_msg += f"\n  {formatted_sql}"

                raise OptimizeError(error_msg)

            all_unqualified_columns.extend(unqualified_columns)

    if all_unqualified_columns:
        first_column = all_unqualified_columns[0]
        line = first_column.this.meta_get("line")
        col = first_column.this.meta_get("col")
        start = first_column.this.meta_get("start")
        end = first_column.this.meta_get("end")

        error_msg = f"Ambiguous column '{first_column.name}'"
        if line and col:
            error_msg += f" (Line: {line}, Col: {col})"
        if sql and start is not None and end is not None:
            formatted_sql = highlight_sql(sql, [(start, end)])[0]
            error_msg += f"\n  {formatted_sql}"

        raise OptimizeError(error_msg)

    return expression


def _separate_pseudocolumns(scope: Scope, pseudocolumns: set[str]) -> None:
    if not pseudocolumns:
        return

    has_pseudocolumns = False
    scope_expression = scope.expression

    for column in scope.columns:
        name = column.name.upper()
        if name not in pseudocolumns:
            continue

        if name != "LEVEL" or (
            isinstance(scope_expression, exp.Select) and scope_expression.args.get("connect")
        ):
            column.replace(exp.Pseudocolumn(**column.args))
            has_pseudocolumns = True

    if has_pseudocolumns:
        scope.clear_cache()


def _pop_table_column_aliases(
    derived_tables: Iterable[exp.Expr],
    preserved_scopes: set[int] | None = None,
) -> None:
    """
    Remove table column aliases.

    For example, `col1` and `col2` will be dropped in SELECT ... FROM (SELECT ...) AS foo(col1, col2)
    """
    for derived_table in derived_tables:
        if isinstance(derived_table.parent, exp.With) and derived_table.parent.recursive:
            continue
        if preserved_scopes and id(derived_table.this.unnest()) in preserved_scopes:
            continue
        table_alias = derived_table.args.get("alias")
        if table_alias:
            table_alias.set("columns", None)


def _expand_using(
    scope: Scope, resolver: Resolver
) -> tuple[dict[str, list[dict[str, t.Any]]], list[str]]:
    columns: dict[str, str] = {}

    def _update_source_columns(source_name: str) -> None:
        for column_name in resolver.get_source_columns(source_name):
            if column_name not in columns:
                columns[column_name] = source_name

    joins = scope.joins
    if not joins:
        return {}, []

    names = {join.alias_or_name for join in joins}
    ordered = [key for key in scope.selected_sources if key not in names]

    if names and not ordered:
        raise OptimizeError(f"Joins {names} missing source table {scope.expression}")

    # Mapping of automatically joined column names to a list of per-comma-group ordered sets of
    # source names (dict), so independent comma-separated USING/NATURAL groups never merge.
    column_tables: dict[str, list[dict[str, t.Any]]] = {}

    # USING columns to list first in star expansion, each join's columns preceding those of earlier
    # joins; empty when they keep their position
    using_columns: list[str] = []

    if not any(join.args.get("using") or join.method == "NATURAL" for join in joins):
        return column_tables, using_columns

    for source_name in ordered:
        _update_source_columns(source_name)

    column_order = resolver.dialect.USING_COLUMN_ORDER
    move_using_columns = column_order is not UsingColumnOrder.IN_PLACE

    group_ordered = list(ordered)
    group_column_tables: dict[str, dict[str, t.Any]] = {}
    group_using_columns: list[str] = []
    group_join_index = 0

    for join in joins:
        join_table = join.alias_or_name
        if is_comma_join(join):
            # `,` has lower precedence than JOIN, so `a, b JOIN c USING (k)` is `a, (b JOIN c USING (k))`.
            # Reset LHS scope state at each comma-join boundary so preceding comma-group tables never
            # leak into subsequent USING/NATURAL joins, and keep USING columns in place after a comma.
            move_using_columns = False
            columns.clear()
            root_table = join_table or (join.this.unnest().alias_or_name if join.this else "")
            group_ordered = [root_table] if root_table else []
            group_column_tables = {}
            group_using_columns = []
            group_join_index = 0
            continue

        source_table = group_ordered[-1] if group_ordered else ""
        if source_table:
            _update_source_columns(source_table)

        group_ordered.append(join_table)
        join_columns = resolver.get_source_columns(join_table)
        current_join_index = group_join_index
        group_join_index += 1

        # The order in which the current comma group's left side outputs its columns
        left_columns = group_using_columns + [c for c in columns if c not in group_using_columns]

        using = join.args.get("using")
        if using is None and join.method == "NATURAL":
            # A NATURAL JOIN is a USING join over the columns common to both sides, in the
            # order the left side outputs them; when those can't be determined (unknown schema,
            # no common columns), NATURAL stays
            if columns and "*" not in columns and join_columns and "*" not in join_columns:
                using = [
                    exp.to_identifier(column_name)
                    for column_name in left_columns
                    if column_name in join_columns
                ]
                if using:
                    join.set("method", None)
        if not using:
            continue

        conditions = []
        using_identifier_count = len(using)
        is_semi_or_anti_join = join.is_semi_or_anti_join

        join_keys = [identifier.name for identifier in using]
        if column_order is UsingColumnOrder.LEFT_TABLE:
            join_keys = [name for name in left_columns if name in join_keys]
        group_using_columns = join_keys + [
            name for name in group_using_columns if name not in join_keys
        ]
        if move_using_columns:
            using_columns = list(group_using_columns)

        for identifier in using:
            identifier = identifier.name
            table = columns.get(identifier)

            if not table or identifier not in join_columns:
                if (columns and "*" not in columns) and join_columns:
                    raise OptimizeError(f"Cannot automatically join: {identifier}")

            table = table or source_table

            if tables := group_column_tables.get(identifier):
                lhs: exp.Expr = exp.func(
                    "coalesce",
                    *[exp.column(identifier, table=t) for t in tables],
                )
            elif current_join_index == 0 or using_identifier_count == 1:
                lhs = exp.column(identifier, table=table)
            else:
                coalesce_columns = [
                    exp.column(identifier, table=t)
                    for t in group_ordered[:-1]
                    if identifier in resolver.get_source_columns(t)
                ]
                if len(coalesce_columns) > 1:
                    lhs = exp.func("coalesce", *coalesce_columns)
                else:
                    lhs = exp.column(identifier, table=table)

            conditions.append(lhs.eq(exp.column(identifier, table=join_table)))

            # Do not update the dict if this was a SEMI/ANTI join in
            # order to avoid generating COALESCE columns for this join pair
            if not is_semi_or_anti_join:
                # Set all values in the dict to None, because we only
                # care about the key ordering
                tables = group_column_tables.get(identifier)
                if tables is None:
                    tables = group_column_tables[identifier] = {}
                    column_tables.setdefault(identifier, []).append(tables)
                if table not in tables:
                    tables[table] = None
                if join_table not in tables:
                    tables[join_table] = None

        join.set("using", None)
        join.set("on", exp.and_(*conditions, copy=False))

    if column_tables:
        columns_to_expand: list[tuple[exp.Column, exp.Table | None]] = [
            (column, resolver._get_tvf_table(column)) for column in scope.columns
        ]
        for tvf_node in scope.tables:
            if not isinstance(tvf_node.this, exp.Func) or isinstance(
                tvf_node.this, exp.GenerateSeries
            ):
                continue
            for col in _qualifiable_tvf_columns(tvf_node):
                columns_to_expand.append((col, tvf_node))

        for column, tvf_table in columns_to_expand:
            if (
                not column.table
                and not column.meta_get(SHADOWED_OUTER_META)
                and (groups := column_tables.get(column.name))
            ):
                coalesce_tables: Iterable[str] | None = None
                join_context = resolver._get_column_join_context(tvf_table or column)
                if join_context is not None:
                    exclude_join = tvf_table is not None
                    group_sources = resolver._get_available_source_columns(
                        join_context, join_group=True, exclude_join=exclude_join
                    )
                    matching = [
                        visible
                        for group in groups
                        if len(visible := [src for src in group if src in group_sources]) >= 2
                    ]
                    if len(matching) == 1:
                        coalesce_tables = matching[0]
                    elif not matching and not any(
                        column.name in cols for cols in group_sources.values()
                    ):
                        all_avail = resolver._get_available_source_columns(
                            join_context, join_group=False, exclude_join=exclude_join
                        )
                        all_matching = [
                            visible
                            for group in groups
                            if len(visible := [src for src in group if src in all_avail]) >= 2
                        ]
                        if len(all_matching) == 1:
                            coalesce_tables = all_matching[0]
                elif tvf_table is None and len(groups) == 1:
                    coalesce_tables = groups[0]

                if not coalesce_tables:
                    continue

                coalesce_args = [exp.column(column.name, table=table) for table in coalesce_tables]
                replacement: exp.Expr = exp.func("coalesce", *coalesce_args)

                if isinstance(column.parent, exp.Select):
                    # Ensure the USING column keeps its name if it's projected
                    replacement = alias(replacement, alias=column.name, copy=False)
                elif isinstance(column.parent, exp.Struct):
                    # Ensure the USING column keeps its name if it's an anonymous STRUCT field
                    replacement = exp.PropertyEQ(
                        this=exp.to_identifier(column.name), expression=replacement
                    )

                scope.replace(column, replacement)

    return column_tables, using_columns


def _expand_forward_alias_refs(scope: Scope, resolver: Resolver) -> None:
    expression = scope.expression
    if not isinstance(expression, exp.Select) or len(expression.selects) < 2:
        return

    selects = expression.selects
    aliases = {s.alias: i for i, s in enumerate(selects) if isinstance(s, exp.Alias)}
    if not aliases:
        return

    references: dict[int, list[tuple[exp.Column, int]]] = {}
    self_references = []
    for i, projection in enumerate(selects):
        for column in walk_in_scope(projection, prune=lambda n: n.is_star):
            if not isinstance(column, exp.Column) or column.table:
                continue
            target = aliases.get(column.name)
            if target is None:
                continue
            if column.name == projection.alias:
                self_references.append(column)
            else:
                references.setdefault(i, []).append((column, target))

    if not references and not self_references:
        return

    try:
        order = tsort({i: {target for _, target in columns} for i, columns in references.items()})
    except ValueError as e:
        raise OptimizeError("Cannot expand cyclic projection aliases") from e

    # In x + 1 AS x, x is the input column. Bind it before copying the expression
    # so the subsequent alias expansion cannot substitute x a second time.
    for column in self_references:
        table = resolver.get_table(column)
        if not table and scope.can_be_correlated and not resolver.has_unknown_sources:
            table = _get_outer_column_table(column, resolver)
        if table:
            column.set("table", table)

    for i in order:
        projection = selects[i]
        for column, target in references.get(i, ()):
            definition = selects[target].this
            if column is projection.unnest():
                # SELECT x, 1 AS x exposes two columns named x.
                projection.replace(alias(definition, column.this))
            else:
                replacement = column.replace(exp.paren(definition))
                simplified = simplify_parens(replacement, resolver.dialect)
                if simplified is not replacement:
                    replacement.replace(simplified)

    scope.clear_cache()


def _expand_alias_refs(
    scope: Scope, resolver: Resolver, dialect: Dialect, expand_only_groupby: bool = False
) -> None:
    """
    Expand references to aliases.
    Example:
        SELECT y.foo AS bar, bar * 2 AS baz FROM y
     => SELECT y.foo AS bar, y.foo * 2 AS baz FROM y
    """
    expression = scope.expression

    if not isinstance(expression, exp.Select) or dialect.DISABLES_ALIAS_REF_EXPANSION:
        return

    alias_to_expression: dict[str, tuple[exp.Expr, int]] = {}
    agg_alias_cache: dict[int, bool] = {}
    window_alias_cache: dict[int, bool] = {}
    grouped_columns: set[tuple[str, str]] = set()
    group_by_all_has_star = False
    projections = {s.alias_or_name for s in expression.selects}
    replaced = False

    def _alias_has_agg(expr: exp.Expr) -> bool:
        expr_id = id(expr)
        cached = agg_alias_cache.get(expr_id)
        if cached is None:
            cached = bool(find_in_scope(expr, exp.AggFunc))
            agg_alias_cache[expr_id] = cached
        return cached

    def _alias_has_window(expr: exp.Expr) -> bool:
        expr_id = id(expr)
        cached = window_alias_cache.get(expr_id)
        if cached is None:
            cached = bool(find_in_scope(expr, exp.Window))
            window_alias_cache[expr_id] = cached
        return cached

    def replace_columns(
        node: exp.Expr | None, resolve_table: bool = False, literal_index: bool = False
    ) -> None:
        nonlocal replaced
        is_group_by = isinstance(node, exp.Group)
        is_having = isinstance(node, exp.Having)
        is_qualify = isinstance(node, exp.Qualify)
        if not node or (expand_only_groupby and not is_group_by):
            return

        precedence = dialect.column_alias_precedence(node)
        for column in walk_in_scope(node, prune=lambda node: node.is_star):
            if not isinstance(column, exp.Column):
                continue

            # BigQuery's GROUP BY allows alias expansion only for standalone names, e.g:
            #   SELECT FUNC(col) AS col FROM t GROUP BY col --> Can be expanded
            #   SELECT FUNC(col) AS col FROM t GROUP BY FUNC(col)  --> Shouldn't be expanded, will result to FUNC(FUNC(col))
            # This not required for the HAVING clause as it can evaluate expressions using both the alias & the table columns
            if expand_only_groupby and is_group_by and column.parent is not node:
                continue

            skip_replace = False
            table = resolver.get_table(column) if resolve_table and not column.table else None
            alias_expr, i = alias_to_expression.get(column.name, (None, 1))

            if alias_expr:
                # An aggregate alias must not be expanded into a GROUP BY or another (non-window) aggregate.
                # A window alias must not be expanded into WHERE, GROUP BY, HAVING, an aggregate, or another window.
                if is_group_by:
                    skip_replace = _alias_has_agg(alias_expr) or _alias_has_window(alias_expr)
                else:
                    ancestor = column.find_ancestor(
                        exp.AggFunc,
                        exp.Filter,
                        exp.WithinGroup,
                        exp.Window,
                        exp.Select,
                    )
                    if isinstance(ancestor, (exp.AggFunc, exp.Filter, exp.WithinGroup, exp.Window)):
                        if (
                            not isinstance(ancestor, exp.Window)
                            and (
                                isinstance(ancestor, exp.AggFunc)
                                or isinstance(
                                    ancestor.find_ancestor(exp.AggFunc, exp.Select), exp.AggFunc
                                )
                            )
                            and not isinstance(
                                ancestor.find_ancestor(exp.Window, exp.Select), exp.Window
                            )
                            and _alias_has_agg(alias_expr)
                        ):
                            skip_replace = True
                        elif _alias_has_window(alias_expr):
                            skip_replace = True
                    elif (
                        is_having or isinstance(node, (exp.Where, exp.Window))
                    ) and _alias_has_window(alias_expr):
                        skip_replace = True

                # BigQuery's having clause gets confused if an alias matches a source.
                # SELECT x.a, max(x.b) as x FROM x GROUP BY 1 HAVING x > 1;
                # If "HAVING x" is expanded to "HAVING max(x.b)", BQ would blindly replace the "x" reference with the projection MAX(x.b)
                # i.e HAVING MAX(MAX(x.b).b), resulting in the error: "Aggregations of aggregations are not allowed"
                if (is_having or is_qualify) and dialect.PROJECTION_ALIASES_SHADOW_SOURCE_NAMES:
                    skip_replace = skip_replace or any(
                        node.parts[0].name in projections
                        for node in alias_expr.find_all(exp.Column)
                    )
            in_having_agg = False
            agg_ancestor: exp.Expr | None = None
            if is_having:
                agg_ancestor = column.find_ancestor(
                    exp.AggFunc, exp.Filter, exp.WithinGroup, exp.Having
                )
                in_having_agg = isinstance(agg_ancestor, (exp.AggFunc, exp.WithinGroup)) or (
                    isinstance(agg_ancestor, exp.Filter)
                    and isinstance(agg_ancestor.this, (exp.AggFunc, exp.WithinGroup))
                )

            prefer_column = precedence in (AliasPrecedence.SOURCE, AliasPrecedence.MERGED_SOURCE)
            if precedence == AliasPrecedence.GROUPED_SOURCE:
                if in_having_agg:
                    skip_replace = True
                    prefer_column = True
                elif table:
                    prefer_column = (table.name, column.name) in grouped_columns
                    # An unexpanded star may group this input. Let the engine resolve the collision.
                    if group_by_all_has_star and alias_expr and not prefer_column:
                        continue

            if (
                not table
                and not column.table
                and resolve_table
                and scope.can_be_correlated
                and not resolver.has_unknown_sources
                and (
                    (
                        is_having
                        and (
                            not in_having_agg
                            or (
                                agg_ancestor is not None
                                and _agg_references_local_source(agg_ancestor, scope, resolver)
                            )
                        )
                        and (
                            not alias_expr
                            or (in_having_agg and precedence == AliasPrecedence.GROUPED_SOURCE)
                        )
                    )
                    or (is_qualify and (not alias_expr or prefer_column))
                )
            ):
                outer_table, has_outer = _resolve_outer_column(column, resolver)
                if outer_table:
                    table = outer_table
                elif has_outer:
                    skip_replace = True
                    _mark_shadowed_outer(column, dialect)

            if table and (not alias_expr or skip_replace or prefer_column):
                column.set("table", table)
                replaced = True
            elif (
                not column.table
                and not column.meta_get(SHADOWED_OUTER_META)
                and alias_expr
                and not skip_replace
            ):
                # For queries like SELECT x + 1 AS y FROM read_parquet('f') WHERE y > 1, we can't
                # determine whether y in y > 1 refers to the alias or a source column, so we bail
                if resolver.has_unknown_sources:
                    raise OptimizeError(
                        f"Cannot resolve '{column.name}' due to missing source schemas"
                    )

                if (isinstance(alias_expr, exp.Literal) or alias_expr.is_number) and (
                    literal_index or resolve_table
                ):
                    if literal_index:
                        column.replace(exp.Literal.number(i))
                        replaced = True
                else:
                    replaced = True
                    column = column.replace(exp.paren(alias_expr))
                    simplified = simplify_parens(column, dialect)
                    if simplified is not column:
                        column.replace(simplified)
                        column = simplified

                    if resolve_table:
                        # Qualify any unqualified columns inside the spliced alias expression.
                        for inner in walk_in_scope(column):
                            if isinstance(inner, exp.Column) and not inner.table:
                                if inner_table := resolver.get_table(inner):
                                    inner.set("table", inner_table)
                                elif _qualify_table_column(inner, scope, resolver, dialect):
                                    replaced = True
            elif (
                not column.table
                and not column.meta_get(SHADOWED_OUTER_META)
                and resolve_table
                and (not alias_expr or skip_replace or prefer_column)
                and _qualify_table_column(column, scope, resolver, dialect)
            ):
                replaced = True

    for i, projection in enumerate(expression.selects):
        replace_columns(projection)
        if isinstance(projection, exp.Alias):
            alias_to_expression[projection.alias] = (projection.this, i + 1)

    child_scope: Scope | None = scope
    parent_scope: Scope | None = scope
    on_right_sub_tree = False
    while parent_scope and not parent_scope.is_cte:
        child_scope = parent_scope
        if parent_scope := parent_scope.parent:
            if isinstance(parent_scope.expression, exp.Union):
                # Access the arg directly instead of the right property, because set operation
                # operands aren't guaranteed to be Query nodes, e.g. SELECT 1 UNION ALL VALUES (2).
                # Unnest to see through parenthesized operands, whose scope is the inner query
                on_right_sub_tree = (
                    parent_scope.expression.expression.unnest() is child_scope.expression
                )

    # We shouldn't expand aliases if they match the recursive CTE's columns
    # and we are in the recursive part (right sub tree) of the CTE
    if parent_scope and on_right_sub_tree:
        if cte := parent_scope.expression.parent:
            with_ = cte.find_ancestor(exp.With)
            if with_ and with_.recursive:
                for recursive_cte_column in cte.args["alias"].columns or cte.this.selects:
                    alias_to_expression.pop(recursive_cte_column.output_name, None)

    replace_columns(expression.args.get("where"))
    replace_columns(expression.args.get("group"), literal_index=True)

    for window in expression.args.get("windows") or ():
        replace_columns(window)

    if (
        (having := expression.args.get("having"))
        and dialect.column_alias_precedence(having) == AliasPrecedence.GROUPED_SOURCE
        and (group := expression.args.get("group"))
    ):
        # Only standalone grouping columns shadow HAVING aliases, not columns inside expressions.
        for grouping in group.walk(prune=lambda node: not isinstance(node, GROUPING_CONTAINERS)):
            if isinstance(grouping, exp.Literal) and grouping.is_int:
                index = int(grouping.to_py()) - 1
                if 0 <= index < len(expression.selects):
                    grouping = expression.selects[index].unalias().unnest()
            if isinstance(grouping, exp.Column):
                grouped_columns.add((grouping.table, grouping.name))

        min_version = dialect.GROUP_BY_ALL_HAVING_MIN_VERSION
        if min_version and dialect.version >= min_version and is_implicit_group_by_all(expression):
            for projection in expression.selects:
                grouping = projection.unalias().unnest()
                if isinstance(grouping, (exp.Star, exp.Column, exp.Dot)) and grouping.is_star:
                    group_by_all_has_star = True
                elif isinstance(grouping, exp.Column):
                    grouped_columns.add((grouping.table, grouping.name))

    replace_columns(expression.args.get("having"), resolve_table=True)
    replace_columns(expression.args.get("qualify"), resolve_table=True)

    if dialect.SUPPORTS_ALIAS_REFS_IN_JOIN_CONDITIONS:
        for join in expression.args.get("joins") or []:
            replace_columns(join)

    if dialect.PROJECTION_ALIASES_SHADOW_SOURCE_NAMES:
        # In BigQuery's GROUP BY, HAVING and QUALIFY clauses, a qualifier that collides with a
        # projection alias resolves to the projection instead of the source. For instance:
        # SELECT id, ARRAY_AGG(col) AS custom_fields FROM custom_fields GROUP BY custom_fields.id
        # fails with "Column custom_fields contains an aggregation function, which is not
        # allowed in GROUP BY", so such references must be rendered as bare names. We keep the
        # columns qualified and mark them, deferring to Generator.column_parts
        for clause in (
            expression.args.get("group"),
            expression.args.get("having"),
            expression.args.get("qualify"),
        ):
            if not clause:
                continue

            for column in find_all_in_scope(clause, exp.Column):
                if column.table and not column.db:
                    column.set("shadow", column.table in projections or None)

    if replaced:
        scope.clear_cache()


def _expand_group_by(scope: Scope, dialect: Dialect) -> None:
    expression = scope.expression
    group = expression.args.get("group")
    if not group:
        return

    group.set("expressions", _expand_positional_references(scope, group.expressions, dialect))
    expression.set("group", group)


def _expand_order_by_and_distinct_on(
    scope: Scope,
    resolver: Resolver,
    using_column_tables: dict[str, list[dict[str, t.Any]]],
    renamed_outputs: dict[str, str] | None = None,
) -> None:
    expression = scope.expression

    if not isinstance(expression, exp.Selectable):
        return

    alias_names = {name for name, count in Counter(expression.named_selects).items() if count == 1}

    # TODO (mypyc): rebind to exp.Expr to avoid Selectable trait vtable dispatch for .args
    expr: exp.Expr = expression

    clauses: list[tuple[str, exp.Expr]] = []
    for modifier_key in ("order", "distinct"):
        clause = expr.args.get(modifier_key)
        if isinstance(clause, exp.Expr):
            clauses.append((modifier_key, clause))

    parent_expr = scope.parent.expression if scope.parent else None
    wrapper = expr.parent
    while isinstance(wrapper, exp.Subquery) and wrapper is not parent_expr:
        if isinstance(wrapper_order := wrapper.args.get("order"), exp.Expr):
            clauses.append(("order", wrapper_order))
        wrapper = wrapper.parent

    for modifier_key, clause in clauses:
        modifier = clause.args.get("on") if isinstance(clause, exp.Distinct) else clause

        if not isinstance(modifier, exp.Expr):
            continue

        modifier_expressions = modifier.expressions
        if modifier_key == "order":
            modifier_expressions = [ordered.this for ordered in modifier_expressions]

        for original, expanded in zip(
            modifier_expressions,
            _expand_positional_references(
                scope, modifier_expressions, resolver.dialect, alias_names=alias_names
            ),
        ):
            precedence = resolver.dialect.column_alias_precedence(clause, original)
            prefer_column = precedence in (AliasPrecedence.SOURCE, AliasPrecedence.MERGED_SOURCE)
            for node in (original,) if prefer_column else find_all_in_scope(original, exp.AggFunc):
                for col in find_all_in_scope(node, exp.Column):
                    if not col.table:
                        if prefer_column and (groups := using_column_tables.get(col.name)):
                            if len(groups) > 1 or (
                                precedence == AliasPrecedence.SOURCE
                                and any(
                                    col.name in resolver.get_source_columns(source)
                                    for source in scope.selected_sources
                                    if source not in groups[0]
                                )
                            ):
                                raise OptimizeError(f"Ambiguous column: {col.name}")
                            col.replace(
                                exp.func(
                                    "coalesce",
                                    *[exp.column(col.name, table) for table in groups[0]],
                                )
                            )
                        elif table := resolver.get_table(col):
                            col.set("table", table)
                            col.meta.pop("dot_parts", None)
                        elif prefer_column and col.name in resolver.all_columns:
                            raise OptimizeError(f"Ambiguous column: {col.name}")

            if renamed_outputs and original is expanded:
                unqualified_ids = (
                    {id(c) for c in scope.unqualified_columns} if modifier_key == "order" else None
                )
                cols = (
                    original.find_all(exp.Column)
                    if modifier_key == "order"
                    else find_all_in_scope(original, exp.Column)
                )
                for col in cols:
                    if (
                        col.table
                        or (matched := _lookup_rename(col.name, renamed_outputs, resolver.dialect))
                        is None
                    ):
                        continue
                    new_name = matched[1]
                    in_order_subquery = modifier_key == "order" and _is_in_nested_query(
                        col, original
                    )
                    if (
                        in_order_subquery
                        and unqualified_ids is not None
                        and id(col) not in unqualified_ids
                    ):
                        continue
                    col.set("this", exp.to_identifier(new_name))
                    if in_order_subquery:
                        alias_ancestor = col.find_ancestor(exp.Alias, exp.Select)
                        if (
                            isinstance(alias_ancestor, exp.Alias)
                            and isinstance(inner_select := alias_ancestor.parent, exp.Select)
                            and _names_match(alias_ancestor.alias, new_name, resolver.dialect)
                        ):
                            subq = inner_select.parent
                            if (
                                isinstance(subq, exp.Subquery)
                                and not subq.alias
                                and not isinstance(subq.parent, (exp.From, exp.Join))
                            ):
                                sibling_names = set(inner_select.named_selects) | {
                                    c.name
                                    for c in find_all_in_scope(inner_select, exp.Column)
                                    if not c.table and c.name
                                }
                                idx = 0
                                while True:
                                    cand = f"_col_{idx}"
                                    if not _names_match(
                                        cand, new_name, resolver.dialect
                                    ) and not any(
                                        _names_match(cand, s, resolver.dialect)
                                        for s in sibling_names
                                        if s
                                    ):
                                        break
                                    idx += 1
                                new_alias_id = exp.to_identifier(cand)
                                resolver.dialect.normalize_identifier(new_alias_id)
                                alias_ancestor.set("alias", new_alias_id)
                            elif alias_ancestor.this.unnest() is col:
                                alias_ancestor.replace(col)

            if original is not expanded:
                original.replace(expanded)

        if expr.args.get("group"):
            selects = {s.this: s for s in expression.selects if s.alias_or_name in alias_names}

            for node in modifier_expressions:
                # Remaining ordinals reference duplicate aliases and must stay positional.
                if not node.is_int and (replacement := selects.get(node)) is not None:
                    # Normalized expressions can match despite different case-sensitive keys.
                    if not _same_dot_parts(node, replacement.this):
                        continue
                    node.replace(exp.column(replacement.alias_or_name))

        scope.clear_column_cache()


def _same_dot_parts(left: exp.Expr, right: exp.Expr) -> bool:
    """Compare original path spellings in structurally equal expressions."""
    stack = [(left, right)]
    while stack:
        left, right = stack.pop()
        if (left.meta_get("dot_parts") or None) != (right.meta_get("dot_parts") or None):
            return False
        for child in left.iter_expressions():
            assert child.arg_key is not None
            other = right.args[child.arg_key]
            if child.index is not None:
                other = other[child.index]
            stack.append((child, other))
    return True


def _expand_positional_references(
    scope: Scope,
    expressions: Iterable[exp.Expr],
    dialect: Dialect,
    alias_names: set[str] | None = None,
) -> list[exp.Expr]:
    new_nodes: list[exp.Expr] = []
    ambiguous_projections = None

    expression = scope.expression

    if not isinstance(expression, exp.Selectable):
        return new_nodes

    for node in expressions:
        if node.is_int and isinstance(node, exp.Literal):
            select = _select_by_pos(expression, node)

            if alias_names is not None:
                new_nodes.append(
                    exp.column(select.args["alias"].copy()) if select.alias in alias_names else node
                )
            else:
                # TODO (mypyc): use a separate variable to avoid reusing `select` (Alias) with a different type
                select_expr: exp.Expr = select.this

                if dialect.PROJECTION_ALIASES_SHADOW_SOURCE_NAMES:
                    if ambiguous_projections is None:
                        # When a projection name is also a source name and it is referenced in the
                        # GROUP BY clause, BQ can't understand what the identifier corresponds to
                        ambiguous_projections = {
                            s.alias_or_name
                            for s in expression.selects
                            if s.alias_or_name in scope.selected_sources
                        }

                    ambiguous = any(
                        column.parts[0].name in ambiguous_projections
                        for column in select_expr.find_all(exp.Column)
                    )
                else:
                    ambiguous = False

                if (
                    isinstance(select_expr, exp.CONSTANTS)
                    or select_expr.is_number
                    or select_expr.find(exp.Explode, exp.Unnest)
                    or ambiguous
                ):
                    new_nodes.append(node)
                else:
                    new_nodes.append(select_expr.copy())
        else:
            new_nodes.append(node)

    return new_nodes


def _select_by_pos(expression: exp.Selectable, node: exp.Literal) -> exp.Alias:
    try:
        select = expression.selects[int(node.this) - 1]
    except IndexError:
        raise OptimizeError(f"Unknown output column: {node.name}")

    if not isinstance(select, exp.Alias):
        raise OptimizeError(f"Cannot resolve positional reference {node.name} to {select.sql()}")

    return select


def _qualify_comprehensions(scope: Scope, resolver: Resolver) -> None:
    converted = False
    for comprehension in scope.comprehensions:
        names = {
            variable.name
            for key in ("expression", "position")
            if (variable := comprehension.args.get(key)) is not None
        }
        for key in ("this", "condition"):
            body = comprehension.args.get(key)
            if body is None:
                continue

            for column in find_all_in_scope(body, exp.Column):
                parts = column.parts
                if parts[0].name not in names:
                    continue

                # Local table-qualified columns take precedence over lambda struct fields.
                if (
                    len(parts) > 1
                    and parts[0].name in scope.selected_sources
                    and parts[1].name in resolver.get_source_columns(parts[0].name)
                ):
                    continue

                column.replace(column.to_dot(include_dots=False))
                converted = True

    if converted:
        scope.clear_cache()


def _enclosing_join_on(node: exp.Expr, scope: Scope) -> exp.Join | None:
    cur: exp.Expr | None = node
    while cur is not None and cur is not scope.expression:
        parent = cur.parent
        if (
            isinstance(parent, exp.Join)
            and cur.arg_key == "on"
            and parent.find_ancestor(exp.Select) is scope.expression
        ):
            return parent
        cur = parent
    return None


def _enclosing_join_target(node: exp.Expr, scope: Scope) -> exp.Join | None:
    cur: exp.Expr | None = node
    while cur is not None and cur is not scope.expression:
        parent = cur.parent
        if (
            isinstance(parent, exp.Join)
            and cur.arg_key == "this"
            and parent.find_ancestor(exp.Select) is scope.expression
        ):
            return parent
        cur = parent
    return None


def _is_in_from_target(node: exp.Expr, scope: Scope) -> bool:
    cur: exp.Expr | None = node
    while cur is not None and cur is not scope.expression:
        parent = cur.parent
        if (
            isinstance(parent, exp.From)
            and cur.arg_key == "this"
            and parent.parent is scope.expression
        ):
            return True
        cur = parent
    return False


def _get_source_alias_columns(scope: Scope, table_name: str) -> list[str]:
    node: exp.Expr | Scope | None = (scope.selected_sources.get(table_name) or (None, None))[0]
    if node is None and table_name in scope.lateral_sources:
        cur = scope
        while cur.parent and table_name in cur.lateral_sources:
            cur = cur.parent
            if parent_selected := cur.selected_sources.get(table_name):
                node = parent_selected[0]
                break
    if node is None:
        node = scope.sources.get(table_name)
    if isinstance(node, Scope):
        return node.expression.alias_column_names
    if isinstance(node, exp.Expr):
        return node.alias_column_names
    return []


def _lookup_source_in_scope(
    scope: Scope, table_name: str
) -> tuple[Scope | exp.Table | None, list[str]]:
    cur: Scope | None = scope
    while cur is not None:
        is_semi_anti_lateral = bool(
            cur.is_udtf and cur.parent and table_name in cur.parent.semi_or_anti_join_tables
        )
        if not is_semi_anti_lateral:
            if table_name in cur.lateral_sources:
                return cur.lateral_sources[table_name], _get_source_alias_columns(cur, table_name)
            if (
                table_name in cur.selected_sources
                or table_name in cur.semi_or_anti_join_tables
                or (
                    table_name in cur.sources
                    and cur.sources[table_name] is not cur.cte_sources.get(table_name)
                )
            ):
                return cur.sources[table_name], _get_source_alias_columns(cur, table_name)
        if not (cur.can_be_correlated or cur.is_udtf):
            break
        if cur.is_cte or cur.is_udtf:
            while cur is not None and (cur.is_cte or cur.is_udtf):
                cur = cur.parent
            cur = cur.parent if cur is not None else None
        else:
            cur = cur.parent
    return None, []


def _map_aliased_column(
    base_cols: t.Sequence[str], alias_cols: t.Sequence[str], col_name: str
) -> str | None:
    if not alias_cols:
        return col_name
    if not base_cols or "*" in base_cols:
        return None
    effective = [alias or name for name, alias in itertools.zip_longest(base_cols, alias_cols)]
    if col_name not in effective:
        return None
    idx = effective.index(col_name)
    return base_cols[idx] if idx < len(base_cols) else None


def _reconcile_column_types(types: list[exp.DataType | None]) -> exp.DataType | None:
    if not types:
        return None
    non_null = [
        dtype for dtype in types if not (dtype is not None and dtype.is_type(exp.DType.NULL))
    ]
    if not non_null:
        return exp.DataType.build(exp.DType.NULL)
    if any(dtype is None or dtype.is_type(*_DOT_TARGET_TYPES) for dtype in non_null):
        return None
    return non_null[0]


def _resolve_subquery_type(
    schema: Schema,
    scope: Scope,
    query: exp.Expr,
    seen: set[tuple[int, str, tuple[str, ...]]],
    memo: dict[tuple[int, str, tuple[str, ...]], exp.DataType | None],
) -> exp.DataType | None:
    if isinstance(query, exp.Query) and isinstance(query, exp.Selectable):
        selects = query.named_selects
        if len(selects) == 1:
            for subq_scope in scope.subquery_scopes:
                if subq_scope.expression is query:
                    return _resolve_column_type(schema, subq_scope, selects[0], seen, memo=memo)
    return None


def _annotate_expr_in_scope(
    schema: Schema,
    scope: Scope,
    expression: exp.Expr,
    seen: set[tuple[int, str, tuple[str, ...]]],
    memo: dict[tuple[int, str, tuple[str, ...]], exp.DataType | None],
) -> exp.DataType | None:
    if expression.type and not expression.type.is_type(exp.DType.UNKNOWN):
        return expression.type
    if isinstance(expression, exp.Null):
        return exp.DataType.build(exp.DType.NULL)
    if isinstance(expression, exp.Column) and expression.table:
        ref_source, ref_alias_cols = _lookup_source_in_scope(scope, expression.table)
        return _resolve_column_type(schema, ref_source, expression.name, seen, ref_alias_cols, memo)
    if isinstance(expression, exp.Query):
        return _resolve_subquery_type(schema, scope, expression, seen, memo)

    expr_copy = expression.copy()
    for col in find_all_in_scope(expr_copy, exp.Column):
        if col.table and (not col.type or col.type.is_type(exp.DType.UNKNOWN)):
            ref_source, ref_alias_cols = _lookup_source_in_scope(scope, col.table)
            col_t = _resolve_column_type(schema, ref_source, col.name, seen, ref_alias_cols, memo)
            if col_t:
                col.type = col_t.copy()
    if scope.subquery_scopes:
        for orig_subq, copy_subq in zip(
            find_all_in_scope(expression, exp.Subquery),
            find_all_in_scope(expr_copy, exp.Subquery),
        ):
            if isinstance(orig_subq.parent, exp.Exists):
                continue
            if not copy_subq.type or copy_subq.type.is_type(exp.DType.UNKNOWN):
                subq_t = _resolve_subquery_type(schema, scope, orig_subq.unnest(), seen, memo)
                if subq_t:
                    copy_subq.type = subq_t.copy()

    annotated = TypeAnnotator(schema, overwrite_types=False).annotate(expr_copy)
    if annotated.type and not annotated.type.is_type(exp.DType.UNKNOWN):
        return annotated.type
    return None


def _resolve_unnest_type(
    schema: Schema,
    scope: Scope,
    unnest: exp.Unnest,
    col_name: str,
    seen: set[tuple[int, str, tuple[str, ...]]],
    alias_cols: t.Sequence[str],
    memo: dict[tuple[int, str, tuple[str, ...]], exp.DataType | None],
) -> exp.DataType | None:
    offset = unnest.args.get("offset") or scope.expression.args.get("offset")
    if isinstance(offset, exp.Identifier) and col_name == offset.name:
        return exp.DataType.build(exp.DType.BIGINT)
    base_cols = unnest.alias_column_names or scope.outer_columns or unnest.named_selects
    names = (
        [alias or name for name, alias in itertools.zip_longest(base_cols, alias_cols)]
        if alias_cols
        else list(base_cols)
    )
    if col_name not in names:
        return None
    idx = names.index(col_name)
    if idx >= len(unnest.expressions):
        return None
    arr_type = _annotate_expr_in_scope(schema, scope, unnest.expressions[idx], seen, memo)
    if arr_type and arr_type.is_type(exp.DType.ARRAY) and arr_type.expressions:
        elem = arr_type.expressions[0]
        if isinstance(elem, exp.DataType) and not elem.is_type(exp.DType.UNKNOWN):
            return elem
    return None


def _resolve_scope_column_type(
    schema: Schema,
    source: Scope,
    col_name: str,
    seen: set[tuple[int, str, tuple[str, ...]]],
    alias_cols: t.Sequence[str],
    memo: dict[tuple[int, str, tuple[str, ...]], exp.DataType | None],
) -> exp.DataType | None:
    expr = source.expression
    if isinstance(expr, exp.Lateral):
        effective_aliases = alias_cols or source.outer_columns or expr.alias_column_names
        if source.subquery_scopes:
            return _resolve_column_type(
                schema, source.subquery_scopes[0], col_name, seen, effective_aliases, memo
            )
        if isinstance(expr.this, exp.Unnest):
            return _resolve_unnest_type(
                schema, source, expr.this, col_name, seen, effective_aliases, memo
            )
        return None

    if isinstance(expr, exp.Unnest):
        return _resolve_unnest_type(schema, source, expr, col_name, seen, alias_cols, memo)

    if isinstance(expr, exp.SetOperation):
        if not source.set_operation_scopes:
            return None
        if expr.args.get("by_name"):
            names = list(
                dict.fromkeys(
                    name
                    for arm in source.set_operation_scopes
                    if isinstance(arm.expression, exp.Selectable)
                    for name in arm.expression.named_selects
                )
            )
            mapped = _map_aliased_column(names, alias_cols, col_name)
            if mapped is None:
                return None
            arm_types = [
                _resolve_column_type(schema, arm, mapped, seen, memo=memo)
                for arm in source.set_operation_scopes
                if isinstance(arm.expression, exp.Selectable)
                and mapped in arm.expression.named_selects
            ]
        else:
            names = expr.named_selects
            if alias_cols:
                if not names or "*" in names:
                    return None
                effective = [
                    alias or name for name, alias in itertools.zip_longest(names, alias_cols)
                ]
                if col_name not in effective:
                    return None
                idx = effective.index(col_name)
            else:
                if col_name not in names:
                    return None
                idx = names.index(col_name)
            arm_types = []
            for arm in source.set_operation_scopes:
                arm_names = (
                    arm.expression.named_selects
                    if isinstance(arm.expression, exp.Selectable)
                    else []
                )
                arm_types.append(
                    _resolve_column_type(schema, arm, arm_names[idx], seen, memo=memo)
                    if idx < len(arm_names)
                    else None
                )
        return _reconcile_column_types(arm_types)

    if isinstance(expr, exp.Values):
        base_cols = source.outer_columns or expr.alias_column_names
        names = (
            [alias or name for name, alias in itertools.zip_longest(base_cols, alias_cols)]
            if alias_cols
            else list(base_cols)
        )
        if col_name not in names:
            return None
        idx = names.index(col_name)
        val_types: list[exp.DataType | None] = []
        for row in expr.expressions:
            if not isinstance(row, exp.Tuple) or idx >= len(row.expressions):
                return None
            val_types.append(
                _annotate_expr_in_scope(schema, source, row.expressions[idx], seen, memo)
            )
        return _reconcile_column_types(val_types)

    if isinstance(expr, exp.Select):
        projection: exp.Expr | None
        if alias_cols:
            base_cols = expr.named_selects
            if not base_cols or "*" in base_cols:
                return None
            effective = [
                alias or name for name, alias in itertools.zip_longest(base_cols, alias_cols)
            ]
            if col_name not in effective:
                return None
            idx = effective.index(col_name)
            if idx >= len(expr.selects):
                return None
            projection = expr.selects[idx]
        else:
            projection = next(
                (p for p in expr.selects if p.alias_or_name == col_name),
                None,
            )
            if projection is None:
                return None

        if projection.type and not projection.type.is_type(exp.DType.UNKNOWN):
            return projection.type
        return _annotate_expr_in_scope(schema, source, projection.unalias().unnest(), seen, memo)

    return None


def _resolve_column_type(
    schema: Schema,
    source: Scope | exp.Table | None,
    col_name: str,
    seen: set[tuple[int, str, tuple[str, ...]]] | None = None,
    alias_cols: t.Sequence[str] = (),
    memo: dict[tuple[int, str, tuple[str, ...]], exp.DataType | None] | None = None,
) -> exp.DataType | None:
    if source is None:
        return None
    if isinstance(source, exp.Table):
        effective_aliases = alias_cols or source.alias_column_names
        lookup_col = _map_aliased_column(schema.column_names(source), effective_aliases, col_name)
        if lookup_col is None:
            return None
        col_type = schema.get_column_type(source, exp.column(lookup_col))
        return col_type if col_type and not col_type.is_type(exp.DType.UNKNOWN) else None

    key = (id(source), col_name, tuple(alias_cols))
    if memo is None:
        memo = {}
    if key in memo:
        return memo[key]
    if seen is None:
        seen = set()
    if key in seen:
        return None
    seen.add(key)
    try:
        result = _resolve_scope_column_type(schema, source, col_name, seen, alias_cols, memo)
    finally:
        seen.discard(key)
    memo[key] = result
    return result


def _is_known_scalar_column(resolver: Resolver, table_name: str, col_name: str) -> bool:
    col_type = _resolve_column_type(
        resolver.schema,
        resolver.scope.sources.get(table_name),
        col_name,
        alias_cols=_get_source_alias_columns(resolver.scope, table_name),
    )
    return col_type is not None and not col_type.is_type(*_DOT_TARGET_TYPES)


def _iter_outer_visible_sources(
    scope: Scope, resolver: Resolver, join_group: bool = True
) -> t.Iterator[tuple[Scope, set[str]]]:
    cur: Scope | None = scope
    if scope.is_udtf and scope.parent:
        semi_anti = scope.parent.semi_or_anti_join_tables
        yield scope.parent, {name for name in scope.lateral_sources if name not in semi_anti}
        cur = scope.parent if scope.can_be_correlated else None
    while cur and cur.can_be_correlated and (parent := cur.parent):
        if cur.is_cte:
            while cur and cur.is_cte:
                cur = cur.parent if cur.can_be_correlated else None
            continue
        if parent.is_udtf:
            host = parent.parent
            if host:
                semi_anti = host.semi_or_anti_join_tables
                yield host, {name for name in parent.lateral_sources if name not in semi_anti}
            cur = host if parent.can_be_correlated else None
            continue

        join = _enclosing_join_on(cur.expression, parent)
        if join is not None:
            parent_resolver = Resolver(parent, resolver.schema)
            yield (
                parent,
                set(parent_resolver._get_available_source_columns(join, join_group=join_group)),
            )
        elif (join := _enclosing_join_target(cur.expression, parent)) is not None:
            parent_resolver = Resolver(parent, resolver.schema)
            yield (
                parent,
                set(
                    parent_resolver._get_available_source_columns(
                        join, join_group=join_group, exclude_join=True
                    )
                ),
            )
        elif _is_in_from_target(cur.expression, parent):
            yield parent, set()
        else:
            yield (
                parent,
                {
                    name
                    for name, (_, source) in parent.selected_sources.items()
                    if source is not cur
                },
            )
        cur = parent


def _convert_columns_to_dots(
    scope: Scope, resolver: Resolver, prefer_projection_aliases: bool = False
) -> None:
    """
    Converts `Column` instances that represent STRUCT or JSON field lookup into chained `Dots`.

    These lookups may be parsed as columns (e.g. "col"."field"."field2"), but they need to be
    normalized to `Dot(Dot(...(<table>.<column>, field1), field2, ...))` to be qualified properly.
    """
    converted = False
    scope_sources = scope.selected_sources
    semi_or_anti_join_tables = scope.semi_or_anti_join_tables
    alias_roots = (
        resolver.select_aliases.difference(scope_sources, semi_or_anti_join_tables)
        if prefer_projection_aliases
        else None
    )
    if alias_roots:
        for outer in resolver.outer_resolvers():
            alias_roots.difference_update(outer.scope.selected_sources)

    join_columns: dict[str, set[str]] = {}
    join_group_sources_cache: dict[int, dict[str, t.Sequence[str]]] = {}
    outer_visible: list[tuple[Scope, set[str]]] | None = None
    outer_visible_all: list[tuple[Scope, set[str]]] | None = None
    outer_resolvers: dict[int, Resolver] = {}

    def _get_outer_visible() -> list[tuple[Scope, set[str]]]:
        nonlocal outer_visible
        if outer_visible is None:
            outer_visible = list(_iter_outer_visible_sources(scope, resolver, join_group=True))
        return outer_visible

    def _get_outer_visible_all() -> list[tuple[Scope, set[str]]]:
        nonlocal outer_visible_all
        if outer_visible_all is None:
            outer_visible_all = list(_iter_outer_visible_sources(scope, resolver, join_group=False))
        return outer_visible_all

    def _get_outer_resolver(outer_scope: Scope) -> Resolver:
        scope_id = id(outer_scope)
        outer_resolver = outer_resolvers.get(scope_id)
        if outer_resolver is None:
            outer_resolver = outer_resolvers[scope_id] = Resolver(outer_scope, resolver.schema)
        return outer_resolver

    def _is_outer_source_column(
        root_name: str, field_name: str, visible: list[tuple[Scope, set[str]]] | None = None
    ) -> bool:
        for outer_scope, visible_names in visible if visible is not None else _get_outer_visible():
            if root_name not in visible_names:
                continue
            cols = _get_outer_resolver(outer_scope).get_source_columns(root_name)
            return not cols or "*" in cols or field_name in cols
        return False

    def _has_outer_dot_target(root_name: str) -> bool:
        for outer_scope, visible_names in _get_outer_visible():
            outer_resolver = _get_outer_resolver(outer_scope)
            for src_name in visible_names:
                if root_name in outer_resolver.get_source_columns(
                    src_name
                ) and not _is_known_scalar_column(outer_resolver, src_name, root_name):
                    return True
        return False

    column_scope_map: dict[int, Scope] | None = None

    for column in itertools.chain(scope.columns, scope.stars):
        if isinstance(column, exp.Dot):
            continue

        column_table: str | exp.Identifier | None = column.table
        is_star = isinstance(column.this, exp.Star)
        dot_parts = column.meta.pop("dot_parts", [])
        if (
            alias_roots
            and column_table
            and not is_star
            and (column.catalog or column.db or column_table) in alias_roots
            # scope.columns includes correlated references from child scopes.
            and id(column) in scope.column_index
        ):
            # Leave the root unqualified so alias expansion can resolve it.
            alias_root, *fields = column.parts
            path: exp.Expr = column
            while isinstance(path.parent, exp.Dot) and isinstance(
                path.parent.expression, exp.Identifier
            ):
                path = path.parent
                fields.append(path.expression)
            dot = exp.Dot.build([exp.column(alias_root, copy=False), *fields])
            if len(fields) > 1:
                dot.set("subcolumn_depth", len(fields))
            path.replace(dot)
            converted = True
            continue

        root_resolver: Resolver | None = None
        if semi_or_anti_join_tables and column_table:
            root = column.args.get("catalog") or column.args.get("db")
            root_name = root.name if root else column_table
            if (
                root_name in semi_or_anti_join_tables
                and (join_name := enclosing_semi_join(column, scope)) is not None
                and join_name == root_name
            ):
                source_columns = join_columns.get(join_name)
                if source_columns is None:
                    source_columns = join_columns[join_name] = set(
                        resolver.get_source_columns(join_name)
                    )
                field = column.parts[1] if root else column.this
                if (
                    field.is_star
                    or not source_columns
                    or field.name in source_columns
                    or "*" in source_columns
                ):
                    # Prefer the join's own columns, preserving struct fallback for missing ones.
                    if not column.db:
                        continue
                    root_resolver = resolver

        if (
            column_table
            and not is_star
            and not root_resolver
            and (join := _enclosing_join_on(column, scope)) is not None
        ):
            join_id = id(join)
            join_sources = join_group_sources_cache.get(join_id)
            if join_sources is None:
                join_sources = join_group_sources_cache[join_id] = (
                    resolver._get_available_source_columns(join, join_group=True)
                )
            root_ident = column.parts[0]
            if root_ident.name in scope_sources and root_ident.name not in join_sources:
                try:
                    group_table = resolver.get_table(
                        root_ident.assert_is(exp.Identifier), source_columns=join_sources
                    )
                except OptimizeError:
                    group_table = None
                if group_table and not _is_known_scalar_column(
                    resolver, group_table.name, root_ident.name
                ):
                    converted = True
                    placeholder = exp.Null()
                    column.replace(exp.Dot.build([placeholder, *column.parts[1:]]))
                    column.set("catalog", None)
                    column.set("db", None)
                    column.set("this", root_ident)
                    column.set("table", exp.to_identifier(group_table))
                    if dot_parts:
                        column.meta["dot_parts"] = dot_parts[1:]
                    placeholder.replace(column)
                    continue

        if not root_resolver and not is_star and column.db and column_table in scope_sources:
            root, field = column.parts[:2]
            if root.name in scope_sources:
                if field.name in resolver.get_source_columns(root.name):
                    root_resolver = resolver
            elif scope.can_be_correlated:
                for outer_scope, visible_names in _get_outer_visible():
                    if root.name not in visible_names:
                        continue
                    candidate_resolver = _get_outer_resolver(outer_scope)
                    if field.name in candidate_resolver.get_source_columns(root.name):
                        root_resolver = candidate_resolver
                    break

        if (
            column_table
            and (column_table not in scope_sources or (is_star and column.db) or root_resolver)
            and (
                root_resolver
                or is_star
                or not scope.can_be_correlated
                or column.parts[0].name in scope_sources
                or not _is_outer_source_column(column.parts[0].name, column.parts[1].name)
            )
        ):
            root, *parts = column.parts
            was_qualified = False

            # Correlated stars cannot be deferred; qualified paths use their root source's resolver.
            resolvers: t.Iterable[Resolver] = (
                itertools.chain((resolver,), resolver.outer_resolvers())
                if is_star
                else (root_resolver or resolver,)
            )
            shadowing_sources: set[str] | None = None
            is_shadowed = False
            for source_resolver in resolvers:
                selected_sources = source_resolver.scope.selected_sources
                if not column.db and column.table in selected_sources:
                    # The star is over a table, so it's expanded as is
                    column_table = None
                    break

                if isinstance(root, exp.Identifier) and (
                    root_resolver or root.name in selected_sources
                ):
                    # The struct is already qualified, but we still need to change the AST
                    column_table = root
                    root, *parts = parts
                    was_qualified = True
                    break

                if (
                    is_star
                    and root.name not in source_resolver.all_columns
                    and source_resolver.has_unknown_sources
                ):
                    # An unknown source may own the star, so it's preserved instead of inferred
                    column_table = None
                    break

                column_table = source_resolver.get_table(root.assert_is(exp.Identifier))
                if column_table:
                    if (
                        not is_star
                        and scope.can_be_correlated
                        and _is_known_scalar_column(source_resolver, column_table.name, root.name)
                        and (
                            _is_outer_source_column(
                                root.name, parts[0].name, _get_outer_visible_all()
                            )
                            or _has_outer_dot_target(root.name)
                        )
                    ):
                        column_table = None
                    elif not was_qualified:
                        if source_resolver is not resolver:
                            if shadowing_sources and column_table.name in shadowing_sources:
                                is_shadowed = True
                        elif id(column) not in scope.column_index:
                            if column_scope_map is None:
                                column_scope_map = _build_column_scope_map(scope)
                            is_shadowed = column_table.name in _get_shadowing_sources(
                                scope, column, column_scope_map
                            )
                    break

                if shadowing_sources is None:
                    shadowing_sources = set()
                    if id(column) not in scope.column_index:
                        if column_scope_map is None:
                            column_scope_map = _build_column_scope_map(scope)
                        shadowing_sources.update(
                            _get_shadowing_sources(scope, column, column_scope_map)
                        )
                shadowing_sources.update(_scope_source_names(source_resolver.scope))

            if column_table:
                converted = True
                column_table_name = (
                    column_table.name if isinstance(column_table, exp.Identifier) else column_table
                )

                # The column becomes the root of the Dots, so other scopes' references to it,
                # e.g. a correlated subquery's, stay in the tree
                placeholder = exp.Null()
                column.replace(exp.Dot.build([placeholder, *parts]))
                column.set("catalog", None)
                column.set("db", None)
                column.set("this", root)
                column.set("table", None if is_shadowed else exp.to_identifier(column_table))

                if dot_parts:
                    # Remove the actual column parts from the rest of dot parts
                    column.meta["dot_parts"] = dot_parts[2 if was_qualified else 1 :]

                placeholder.replace(column)
                if is_shadowed:
                    _mark_shadowed_outer(column, resolver.dialect)
                    if is_star and resolver.dialect.SUPPORTS_STRUCT_STAR_EXPANSION:
                        col_type = _resolve_column_type(
                            source_resolver.schema,
                            source_resolver.scope.sources.get(column_table_name),
                            root.name,
                            alias_cols=_get_source_alias_columns(
                                source_resolver.scope, column_table_name
                            ),
                        )
                        if col_type:
                            column.type = col_type.copy()

    if converted:
        # We want to re-aggregate the converted columns, otherwise they'd be skipped in
        # a `for column in scope.columns` iteration, even though they shouldn't be
        scope.clear_cache()


def _qualify_positional_column(
    scope: Scope,
    resolver: Resolver,
    column: exp.Column,
    column_table: str,
    column_source: exp.Expr | Scope,
    source_columns: t.Sequence[str],
    pivots: t.Sequence[exp.Pivot],
    allow_partial_qualification: bool,
) -> bool:
    """Resolve a positional column, returning whether to skip further qualification."""
    if (
        not resolver.dialect.SUPPORTS_POSITIONAL_COLUMN_REFS
        or not isinstance(column.this, exp.Parameter)
        or not isinstance(position := column.this.this, exp.Literal)
        or not position.is_int
    ):
        return False

    # Pivots from unrelated sources may share this scope, so prefer an exact
    # output-alias match. For an aliasless chain, fall back to the last operator
    # on the referenced source.
    scope_pivot = next((pivot for pivot in scope.pivots if pivot.alias == column_table), None)
    if not scope_pivot:
        scope_pivot = next(
            (
                pivot
                for pivot in reversed(scope.pivots)
                if pivot.parent and pivot.parent.alias_or_name == column_table
            ),
            None,
        )

    if pivots or scope_pivot or not source_columns or "*" in source_columns:
        if scope_pivot:
            column.set("table", exp.to_identifier(scope_pivot.alias))

        return True

    position_value = int(position.to_py())
    if isinstance(column_source, exp.Table):
        alias_columns = column_source.alias_column_names
        source_columns_without_aliases = resolver.schema.column_names(
            column_source, only_visible=True
        )
        source_columns_incomplete = (
            not source_columns_without_aliases or "*" in source_columns_without_aliases
        )
    else:
        alias_columns = []
        source_columns_incomplete = False

    if alias_columns and position_value > len(alias_columns) and source_columns_incomplete:
        return True

    positional_columns = resolver.get_source_columns(column_table, only_visible=True)
    if not 1 <= position_value <= len(positional_columns):
        if allow_partial_qualification:
            return True
        raise OptimizeError(
            f"Positional reference ${position_value} is out of range for source '{column_table}'"
        )

    positional_name = positional_columns[position_value - 1]
    if positional_columns.count(positional_name) > 1:
        return True

    if isinstance(column_source, Scope):
        source_expression = column_source.expression
        if not isinstance(source_expression, exp.Query):
            return True

        source_selects = source_expression.selects
        selection = (
            source_selects[position_value - 1] if position_value <= len(source_selects) else None
        )
        source_identifier = _output_identifier(selection)
        if not source_identifier or source_identifier.name != positional_name:
            return True

        positional_identifier = source_identifier.copy()
    else:
        positional_identifier = exp.to_identifier(positional_name)
        resolver.dialect.quote_identifier(positional_identifier, identify=False)

    column.set("this", positional_identifier)

    return False


def _agg_references_local_source(agg: exp.Expr, scope: Scope, resolver: Resolver) -> bool:
    agg_root = agg
    while isinstance(agg_root.parent, (exp.Filter, exp.WithinGroup)):
        agg_root = agg_root.parent
    for col in find_all_in_scope(agg_root, exp.Column):
        if col.table:
            if col.table in scope.selected_sources:
                return True
        elif resolver.get_table(col) is not None:
            return True
    return False


def _scope_source_names(scope: Scope) -> set[str]:
    names = {name for name, _ in scope.references if name}
    if scope.pivots:
        names.update(pivot.alias for pivot in scope.pivots if pivot.alias)
    return names


def _build_column_scope_map(scope: Scope) -> dict[int, Scope]:
    mapping: dict[int, Scope] = {}
    for inner in scope.traverse():
        if inner is not scope:
            for col_id in inner.column_index:
                mapping[col_id] = inner
    return mapping


def _mark_shadowed_outer(column: exp.Column, dialect: Dialect) -> None:
    column.meta[SHADOWED_OUTER_META] = True
    if not dialect.CYCLIC_SELF_ALIAS_SHADOWS_OUTER:
        return

    node: exp.Expr = column
    while isinstance(node.parent, exp.Paren) or (
        isinstance(node.parent, exp.Dot) and node.parent.this is node
    ):
        node = node.parent

    parent = node.parent
    if (
        isinstance(parent, exp.Alias)
        and parent.this is node
        and isinstance(parent.parent, exp.Select)
    ):
        alias_name = parent.alias
        col_name = column.name
        out_name = node.output_name
        if dialect.NORMALIZATION_STRATEGY == NormalizationStrategy.CASE_INSENSITIVE:
            matches = alias_name.lower() == col_name.lower() == out_name.lower()
        else:
            matches = alias_name == col_name == out_name
        if matches:
            parent.replace(node)


def _get_shadowing_sources(
    scope: Scope,
    column: exp.Column,
    column_scope_map: dict[int, Scope] | None = None,
) -> set[str]:
    if id(column) in scope.column_index:
        return set()

    if column_scope_map is not None:
        column_scope = column_scope_map.get(id(column))
    else:
        column_scope = next(
            (
                inner
                for inner in scope.traverse()
                if inner is not scope and id(column) in inner.column_index
            ),
            None,
        )

    shadowing: set[str] = set()
    while column_scope is not None and column_scope is not scope:
        shadowing.update(_scope_source_names(column_scope))
        if column_scope.is_cte or column_scope.is_udtf:
            while (
                column_scope is not None
                and column_scope is not scope
                and (column_scope.is_cte or column_scope.is_udtf)
            ):
                if column_scope.is_udtf:
                    parent_semi_anti = (
                        column_scope.parent.semi_or_anti_join_tables if column_scope.parent else ()
                    )
                    shadowing.update(
                        name
                        for name in column_scope.lateral_sources
                        if name and name not in parent_semi_anti
                    )
                column_scope = column_scope.parent
            if column_scope is not None and column_scope is not scope:
                column_scope = column_scope.parent
        else:
            column_scope = column_scope.parent
    return shadowing


def _resolve_outer_column(
    column: exp.Column, resolver: Resolver, *, stop_on_unknown: bool = False
) -> tuple[exp.Identifier | None, bool]:
    column_name = column.name
    scope = resolver.scope
    shadowing_sources = _scope_source_names(scope)

    # Correlated columns can reach this scope from a descendant with shadowing aliases.
    shadowing_sources.update(_get_shadowing_sources(scope, column))

    for outer_resolver in resolver.outer_resolvers():
        source_columns = outer_resolver._get_all_source_columns()
        if scope.is_subquery or scope.is_cte or scope.is_udtf:
            if (join := _enclosing_join_on(scope.expression, outer_resolver.scope)) is not None:
                source_columns = outer_resolver._get_available_source_columns(join, join_group=True)
            elif (
                join := _enclosing_join_target(scope.expression, outer_resolver.scope)
            ) is not None:
                source_columns = outer_resolver._get_available_source_columns(
                    join, join_group=True, exclude_join=True
                )
            elif _is_in_from_target(scope.expression, outer_resolver.scope):
                source_columns = {}

            if any(column_name in columns for columns in source_columns.values()):
                table = outer_resolver.get_table(column, source_columns)

                # A source in between with the same name would capture the qualified column
                return (table if table and table.name not in shadowing_sources else None), True

            if stop_on_unknown and any(not cols or "*" in cols for cols in source_columns.values()):
                return None, False

        scope = outer_resolver.scope
        shadowing_sources.update(source_columns)
        shadowing_sources.update(_scope_source_names(scope))

    return None, False


def _qualifiable_tvf_columns(table: exp.Table) -> list[exp.Column]:
    return [
        col
        for col in walk_in_scope(table.this)
        if isinstance(col, exp.Column)
        and not col.table
        and not (isinstance(col.parent, exp.Alias) and col.parent.arg_key == "rename")
        and not is_lambda_param(col, table.this)
        and not (
            isinstance(col.parent, exp.EQ)
            and col.arg_key == "this"
            and col.parent.parent is table.this
        )
    ]


def _qualify_tvf_columns(
    scope: Scope,
    resolver: Resolver,
    udtf_column_sources: dict[int, dict[str, exp.Table | Scope]],
) -> None:
    has_laterals_or_pivots = bool(
        scope.expression.args.get("laterals") or scope.expression.args.get("pivots")
    )
    for table in scope.tables:
        if not isinstance(table.this, exp.Func) or isinstance(table.this, exp.GenerateSeries):
            continue

        tvf_cols = _qualifiable_tvf_columns(table)
        if not tvf_cols:
            continue

        join_context = resolver._get_column_join_context(table)
        preceding_sources: dict[str, t.Sequence[str]] = (
            dict(
                resolver._get_available_source_columns(
                    join_context, join_group=False, exclude_join=True
                )
            )
            if join_context is not None
            else {}
        )
        if scope.lateral_sources:
            for name in scope.lateral_sources:
                preceding_sources.setdefault(name, resolver.get_source_columns(name))

        has_unknown_preceding = has_laterals_or_pivots or any(
            not cols or "*" in cols for cols in preceding_sources.values()
        )

        for col in tvf_cols:
            try:
                target = resolver.get_table(col)
            except OptimizeError:
                target = None

            lateral_sources = udtf_column_sources.get(id(col))
            if target and lateral_sources is not None and target.name not in lateral_sources:
                target = None

            if target:
                col.set("table", target)
            elif (
                scope.can_be_correlated
                and not has_unknown_preceding
                and not any(col.name in cols for cols in preceding_sources.values())
            ):
                try:
                    outer_table, _ = _resolve_outer_column(col, resolver, stop_on_unknown=True)
                except OptimizeError:
                    outer_table = None
                if outer_table:
                    col.set("table", outer_table)


def _has_outer_table_source(column: exp.Column, resolver: Resolver) -> bool:
    column_name = column.name
    scope = resolver.scope
    for outer_resolver in resolver.outer_resolvers():
        outer_scope = outer_resolver.scope
        if scope.is_subquery or scope.is_cte or scope.is_udtf:
            if outer_scope.is_udtf:
                parent_semi_anti = (
                    outer_scope.parent.semi_or_anti_join_tables if outer_scope.parent else ()
                )
                source_columns: dict[str, t.Sequence[str]] = {
                    n: outer_resolver.get_source_columns(n)
                    for n in outer_scope.lateral_sources
                    if n not in parent_semi_anti
                }
            elif (join := _enclosing_join_on(scope.expression, outer_scope)) is not None:
                source_columns = outer_resolver._get_available_source_columns(join, join_group=True)
            elif (join := _enclosing_join_target(scope.expression, outer_scope)) is not None:
                source_columns = outer_resolver._get_available_source_columns(
                    join, join_group=True, exclude_join=True
                )
            elif _is_in_from_target(scope.expression, outer_scope):
                source_columns = {}
            else:
                source_columns = outer_resolver._get_all_source_columns()

            if any(not cols or "*" in cols for cols in source_columns.values()):
                return False

            is_table_alias = column_name in source_columns
            is_visible_col = any(column_name in cols for cols in source_columns.values())
            if is_visible_col:
                if is_table_alias:
                    return bool(resolver.dialect.TABLE_ALIASES_SHADOW_COLUMN_NAMES)
                return False
            if is_table_alias:
                return True
        scope = outer_scope
    return False


def _qualify_table_column(
    column: exp.Column, scope: Scope, resolver: Resolver, dialect: Dialect
) -> bool:
    if (
        not dialect.TABLES_REFERENCEABLE_AS_COLUMNS
        or len(column.parts) != 1
        or resolver.has_unknown_sources
        or (isinstance(column.parent, exp.Alias) and column.parent.arg_key == "rename")
        or is_lambda_param(column, scope.expression)
    ):
        return False
    if column.name not in scope.selected_sources and not (
        scope.can_be_correlated and _has_outer_table_source(column, resolver)
    ):
        return False
    outer_table, has_outer = (
        _resolve_outer_column(column, resolver)
        if scope.can_be_correlated and dialect.OUTER_COLUMNS_SHADOW_TABLE_ALIASES
        else (None, False)
    )
    if outer_table:
        column.set("table", outer_table)
        return True
    if has_outer:
        _mark_shadowed_outer(column, dialect)
        return False
    column.replace(exp.TableColumn(this=column.this))
    return True


def _get_outer_column_table(column: exp.Column, resolver: Resolver) -> exp.Identifier | None:
    return _resolve_outer_column(column, resolver)[0]


def _has_visible_source_column(
    column: exp.Column,
    scope: Scope,
    resolver: Resolver,
    lateral_sources: t.Collection[str] | None,
) -> bool:
    column_name = column.name
    if lateral_sources is not None:
        return any(
            column_name in resolver.get_source_columns(name)
            for name in lateral_sources
            if name in scope.selected_sources
        )
    if (join := _enclosing_join_on(column, scope)) is not None:
        visible = resolver._get_available_source_columns(join, join_group=True)
        return any(column_name in cols for cols in visible.values())
    if (join := _enclosing_join_target(column, scope)) is not None:
        visible = resolver._get_available_source_columns(join, join_group=True, exclude_join=True)
        return any(column_name in cols for cols in visible.values())
    if _is_in_from_target(column, scope):
        return False
    return column_name in resolver.all_columns


def _qualify_columns(
    scope: Scope,
    resolver: Resolver,
    allow_partial_qualification: bool,
) -> None:
    """Disambiguate columns, ensuring each column specifies a source"""
    udtf_column_sources: dict[int, dict[str, exp.Table | Scope]] = {}
    for udtf in scope.udtf_scopes:
        for inner in udtf.traverse():
            for col_id in inner.column_index:
                udtf_column_sources[col_id] = udtf.lateral_sources

    implicit_lateral = is_implicit_lateral_dialect(resolver.dialect)
    derived_table_allowed: dict[int, frozenset[str]] | None = None
    column_scope_map: dict[int, Scope] | None = None

    def _is_shadowed_in_descendant(col: exp.Column, table_name: str) -> bool:
        nonlocal column_scope_map
        if id(col) in scope.column_index:
            return False
        if column_scope_map is None:
            column_scope_map = _build_column_scope_map(scope)
        return table_name in _get_shadowing_sources(scope, col, column_scope_map)

    columns = scope.columns
    if implicit_lateral and scope.derived_table_scopes:
        extra_columns: list[exp.Column] = []
        seen_col_ids = {id(c) for c in columns}
        for dts in scope.derived_table_scopes:
            if not dts.can_be_correlated and dts._preceding_sources:
                for inner in dts.traverse():
                    inner_col_index = inner.column_index
                    for col in inner.external_columns:
                        if id(col) not in inner_col_index or id(col) in seen_col_ids:
                            continue
                        col_table = col.text("catalog") or col.text("db") or col.text("table")
                        if not col_table or (
                            col_table in dts._preceding_sources
                            and col_table not in scope.semi_or_anti_join_tables
                            and not _is_bound_within_derived_table(inner, dts, col_table)
                        ):
                            extra_columns.append(col)
                            seen_col_ids.add(id(col))
        if extra_columns:
            columns = [*columns, *extra_columns]

    for column in columns:
        column_table = column.table
        column_name = column.name

        allowed_sources: frozenset[str] | None = None
        if id(column) not in scope.column_index and scope.derived_table_scopes:
            if derived_table_allowed is None:
                derived_table_allowed = {}
                for dts in scope.derived_table_scopes:
                    allowed = dts._preceding_sources if implicit_lateral else frozenset()
                    for inner in dts.traverse():
                        for col_id in inner.column_index:
                            derived_table_allowed[col_id] = allowed
            allowed_sources = derived_table_allowed.get(id(column))

        is_non_lateral_derived_col = (
            bool(column_table)
            and allowed_sources is not None
            and column_table not in allowed_sources
        )

        if (
            column_table
            and not is_non_lateral_derived_col
            and column_table in scope.sources
            and (
                column_table not in scope.semi_or_anti_join_tables
                or enclosing_semi_join(column, scope) == column_table
            )
        ):
            column_source = scope.sources[column_table]
            source_columns = resolver.get_source_columns(column_table)
            pivots = (
                column_source.args.get("pivots", []) if isinstance(column_source, exp.Table) else []
            )
            if pivots and source_columns and "*" not in source_columns:
                # Each operator's input is the previous one's output
                for pivot in pivots:
                    source_columns = pivot.output_columns(source_columns)

            if _qualify_positional_column(
                scope,
                resolver,
                column,
                column_table,
                column_source,
                source_columns,
                pivots,
                allow_partial_qualification,
            ):
                continue
            column_name = column.name
            if (
                not allow_partial_qualification
                and source_columns
                and column_name not in source_columns
                and "*" not in source_columns
            ):
                raise OptimizeError(f"Unknown column: {column_name}")

        if not column_table:
            if column.meta_get(SHADOWED_OUTER_META):
                continue

            if id(column) not in scope.column_index and _is_inner_order_by_alias(
                column, scope.expression, resolver.dialect
            ):
                continue

            if scope.pivots and not column.find_ancestor(exp.Pivot):
                if resolver.dialect.TABLE_ALIASES_SHADOW_COLUMN_NAMES and any(
                    pivot.alias == column_name
                    and (allowed_sources is None or pivot.alias in allowed_sources)
                    for pivot in scope.pivots
                ):
                    scope.replace(column, exp.TableColumn(this=column.this))
                    continue

                # If the column is under the Pivot expression, we need to qualify it
                # using the name of the pivoted source instead of the pivot's alias
                pivot_alias = scope.pivots[-1].alias
                if allowed_sources is None or pivot_alias in allowed_sources:
                    if pivot_alias and _is_shadowed_in_descendant(column, pivot_alias):
                        _mark_shadowed_outer(column, resolver.dialect)
                    else:
                        column.set("table", exp.to_identifier(pivot_alias))
                    continue

            lateral_sources = udtf_column_sources.get(id(column))
            restricted_sources: t.Collection[str] | None = (
                lateral_sources if lateral_sources is not None else allowed_sources
            )

            # column_table can be a '' because bigquery unnest has no table alias
            if allowed_sources is not None:
                if allowed_sources:
                    allowed_source_columns = {
                        name: resolver.get_source_columns(name)
                        for name in allowed_sources
                        if name in scope.selected_sources
                    }
                    table = (
                        resolver.get_table(column, source_columns=allowed_source_columns)
                        if allowed_source_columns
                        else None
                    )
                else:
                    table = None
            else:
                table = resolver.get_table(column)
                if table and lateral_sources is not None and table.name not in lateral_sources:
                    table = None

            if (
                table
                and isinstance(source := scope.sources.get(table.name), Scope)
                and id(column) in source.column_index
            ):
                continue

            has_unknown = (
                any(
                    not (cols := resolver.get_source_columns(name)) or "*" in cols
                    for name in restricted_sources
                    if name in scope.selected_sources
                )
                if restricted_sources is not None
                else resolver.has_unknown_sources
            )

            if table:
                if _is_shadowed_in_descendant(column, table.name):
                    _mark_shadowed_outer(column, resolver.dialect)
                else:
                    column.set("table", table)
            elif scope.can_be_correlated and has_unknown:
                raise OptimizeError(f"Cannot resolve '{column_name}' due to missing source schemas")
            elif _is_valid_order_by_alias(
                column, scope, resolver.dialect
            ) and _has_visible_source_column(column, scope, resolver, restricted_sources):
                raise OptimizeError(f"Ambiguous column: {column_name}")
            elif (
                resolver.dialect.TABLES_REFERENCEABLE_AS_COLUMNS
                and len(column.parts) == 1
                and not has_unknown
            ):
                if restricted_sources is not None:
                    table_col_sources: t.Collection[str] = restricted_sources
                elif (join := _enclosing_join_on(column, scope)) is not None:
                    table_col_sources = resolver._get_available_source_columns(
                        join, join_group=True
                    )
                elif (join := _enclosing_join_target(column, scope)) is not None:
                    table_col_sources = resolver._get_available_source_columns(
                        join, join_group=True, exclude_join=True
                    )
                elif _is_in_from_target(column, scope):
                    table_col_sources = ()
                else:
                    table_col_sources = scope.selected_sources

                if column_name in table_col_sources:
                    outer_table, has_outer = (
                        _resolve_outer_column(column, resolver)
                        if resolver.dialect.OUTER_COLUMNS_SHADOW_TABLE_ALIASES
                        else (None, False)
                    )
                    if outer_table:
                        column.set("table", outer_table)
                    elif has_outer:
                        _mark_shadowed_outer(column, resolver.dialect)
                    else:
                        # BigQuery and Postgres allow tables to be referenced as columns, treating them as structs/records
                        scope.replace(column, exp.TableColumn(this=column.this))

    _qualify_tvf_columns(scope, resolver, udtf_column_sources)

    pivots = scope.pivots

    # A chained operator's IN-list may name columns produced by earlier operators, which no
    # source exposes; track the chain's accumulated output to resolve them. Attribution is
    # only unambiguous when all pivots share one parent, i.e. there's a single pivoted source.
    single_chain = bool(pivots) and pivots[0].parent is pivots[-1].parent
    produced: set[str] = set()
    pivoted_source = pivots[-1].alias if single_chain else ""
    available: t.Collection[str] = (
        resolver.get_source_columns(pivoted_source) if pivoted_source in scope.sources else []
    )

    for pivot in pivots:
        for column in pivot.find_all(exp.Column):
            if column.table:
                continue
            if column.name in resolver.all_columns:
                table = resolver.get_table(column)
                if table:
                    column.set("table", table)
            elif single_chain and column.name in produced:
                column.set("table", exp.to_identifier(pivoted_source))

        if single_chain:
            available = pivot.output_columns(available)
            produced.update(available)


def _expand_struct_stars(expression: exp.Dot, dialect: Dialect) -> list[exp.Alias]:
    operand = expression.this
    requires_parens = dialect.REQUIRES_PARENTHESIZED_STRUCT_ACCESS
    if requires_parens and not isinstance(operand, exp.Paren):
        return []

    root = operand
    while isinstance(root, (exp.Dot, exp.Paren)):
        if isinstance(root, exp.Paren):
            if not requires_parens:
                return []
        elif not isinstance(root.expression, exp.Identifier):
            return []
        root = root.this

    if not isinstance(root, exp.Column) or not operand.is_type(exp.DType.STRUCT):
        return []

    taken_names = set()
    new_selections = []
    for field in t.cast(exp.DataType, operand.type).expressions:
        if not isinstance(field, exp.ColumnDef) or not isinstance(field.this, exp.Identifier):
            return []
        if field.name in taken_names:
            return []
        taken_names.add(field.name)
        new_selections.append(
            alias(
                exp.Dot(this=operand.copy(), expression=field.this.copy()),
                field.this.copy(),
                copy=False,
            ).assert_is(exp.Alias)
        )

    return new_selections


def _expand_stars(
    scope: Scope,
    resolver: Resolver,
    using_column_tables: dict[str, list[dict[str, t.Any]]],
    using_columns: list[str],
    pseudocolumns: set[str],
    annotator: TypeAnnotator,
    unannotated_scopes: list[Scope],
) -> None:
    """Expand stars to lists of column selections"""

    new_selections: list[exp.Expr] = []

    dialect = resolver.dialect

    if dialect.SUPPORTS_STRUCT_STAR_EXPANSION:
        for struct_star in scope.stars:
            if isinstance(struct_star, exp.Dot):
                # The operand's type may come from sources that were qualified but not annotated
                for unannotated_scope in unannotated_scopes:
                    annotator.annotate_scope(unannotated_scope)
                unannotated_scopes.clear()
                if not struct_star.this.type or struct_star.this.is_type(exp.DType.UNKNOWN):
                    annotator.annotate_expression(struct_star.this, scope)

    scope_expression = scope.expression

    if not isinstance(scope_expression, exp.Selectable):
        return

    if any(
        not pivot.unpivot and pivot.args.get("columns") == [] and not pivot.alias_column_names
        for pivot in scope.pivots
    ):
        return

    for expression in scope_expression.selects:
        tables: list[str] = []
        except_columns: dict[int, set[str]] = {}
        replace_columns: dict[int, dict[str, exp.Alias]] = {}
        rename_columns: dict[int, dict[str, exp.Identifier]] = {}
        ilike_pattern: str | None = None
        is_unqualified_star = isinstance(expression, exp.Star)
        coalesced_columns: set[tuple[str, int]] = set()

        if is_unqualified_star:
            # Only a string literal ILIKE pattern can filter the expansion at optimization time
            ilike = expression.args.get("ilike")
            if ilike and not ilike.is_string:
                new_selections.append(expression)
                continue

            tables.extend(scope.selected_sources)
            _add_except_columns(expression, tables, except_columns)
            _add_replace_columns(expression, tables, replace_columns)
            _add_rename_columns(expression, tables, rename_columns)
            ilike_pattern = _add_ilike_columns(expression, dialect)
        elif expression.is_star:
            if isinstance(expression, exp.Column):
                ilike = expression.this.args.get("ilike")
                if ilike and not ilike.is_string:
                    new_selections.append(expression)
                    continue

                tables.append(expression.table)
                _add_except_columns(expression.this, tables, except_columns)
                _add_replace_columns(expression.this, tables, replace_columns)
                _add_rename_columns(expression.this, tables, rename_columns)
                ilike_pattern = _add_ilike_columns(expression.this, dialect)
            elif isinstance(expression, exp.Dot):
                struct_fields = (
                    _expand_struct_stars(expression, dialect)
                    if dialect.SUPPORTS_STRUCT_STAR_EXPANSION
                    else []
                )

                if struct_fields:
                    star = expression.expression
                    excluded = {e.name for e in star.args.get("except_") or []}
                    replaced = {e.alias: e for e in star.args.get("replace") or []}
                    new_selections.extend(
                        replaced.get(f.alias) or f for f in struct_fields if f.alias not in excluded
                    )
                    continue

        if not tables:
            new_selections.append(expression)
            continue

        start = len(new_selections)
        # The selections of the USING columns, which go first, in order
        using_selections: dict[str, exp.Expr | None] = (
            dict.fromkeys(using_columns) if is_unqualified_star else {}
        )

        for table in tables:
            source = scope.sources.get(table)
            source_resolver = resolver
            pivots: list[exp.Pivot] | None = None
            source_table = table

            if source is None:
                # The chain's final alias names the resulting source, but only the underlying
                # source is registered in `scope.sources`, so resolve through the chain's parent.
                # Attribution is only unambiguous for a single chain (all pivots share a parent)
                chain = scope.pivots
                parent = (
                    chain[-1].parent
                    if chain and chain[0].parent is chain[-1].parent and chain[-1].alias == table
                    else None
                )
                if parent:
                    pivots = chain
                    source_table = parent.alias_or_name
                    source = scope.sources.get(source_table)

                if source is None:
                    # Correlated stars, e.g. (SELECT AS STRUCT x.* EXCEPT (a)), expand an outer source
                    for source_resolver in itertools.chain((resolver,), resolver.outer_resolvers()):
                        source = source_resolver.scope.sources.get(table)
                        if source or source_resolver.has_unknown_sources:
                            break
                    else:
                        raise OptimizeError(f"Unknown table: {table}")

                if source is None:
                    # An unknown source may own the star, so it's preserved instead of expanded
                    new_selections.append(expression)
                    break

            columns = source_resolver.get_source_columns(source_table, only_visible=True)
            columns = columns or scope.outer_columns

            if pseudocolumns and dialect.EXCLUDES_PSEUDOCOLUMNS_FROM_STAR:
                columns = [name for name in columns if name.upper() not in pseudocolumns]

            # If a source exposes duplicate output names (e.g. a derived table re-exposing
            # colliding star-expanded columns), expanding this star would produce ambiguous
            # projections, so we leave it unexpanded.
            if not columns or "*" in columns or len(columns) != len(set(columns)):
                return

            table_id = id(table)
            columns_to_exclude = except_columns.get(table_id) or set()
            renamed_columns = rename_columns.get(table_id, {})
            replaced_columns = replace_columns.get(table_id, {})

            # Preserve case-sensitivity of quoted source columns when expanding stars,
            # so the generated alias isn't folded by dialect normalization
            source_expression = source.expression if isinstance(source, Scope) else None
            quoted_columns = (
                {
                    s.output_name
                    for s in source_expression.selects
                    if _is_output_identifier_quoted(s)
                }
                if isinstance(source_expression, exp.Query)
                else set()
            )

            # The operators belong to a specific source, so a star over a source joined
            # alongside it must expand from that source's own columns
            if pivots is None:
                selected_node, _ = scope.selected_sources.get(table, (None, None))
                if selected_node is None and isinstance(source, exp.Table):
                    # A pivoted CTE reference is registered under the pivot's alias, a name
                    # `references` doesn't know, so it's absent from `selected_sources`
                    selected_node = source

                pivots = (
                    selected_node.args.get("pivots")
                    if isinstance(selected_node, exp.Expr)
                    else None
                )

            if pivots:
                # Each operator consumes the previous one's output, so fold them in order
                pivot_columns: t.Collection[str] = columns
                for pivot in pivots:
                    pivot_columns = pivot.output_columns(pivot_columns) or pivot.alias_column_names

                if pivot_columns:
                    new_selections.extend(
                        alias(exp.column(name, table=pivots[-1].alias or None), name, copy=False)
                        for name in pivot_columns
                        if name not in columns_to_exclude
                    )
                    continue

            for name in columns:
                if name in columns_to_exclude:
                    continue
                if ilike_pattern and not re.fullmatch(ilike_pattern, name, re.IGNORECASE):
                    continue
                using_tables = (
                    next(
                        (tables for tables in using_column_tables.get(name, ()) if table in tables),
                        None,
                    )
                    if is_unqualified_star
                    else None
                )
                if using_tables is not None:
                    group_key = (name, id(using_tables))
                    if group_key in coalesced_columns:
                        continue
                    coalesced_columns.add(group_key)
                    coalesce_args = [exp.column(name, table=src) for src in using_tables]

                    selection = alias(exp.func("coalesce", *coalesce_args), alias=name, copy=False)
                else:
                    quoted = name in quoted_columns or (
                        # if it has characters that the dialect would have changed, infer that it was quoted.
                        isinstance(source, exp.Table) and dialect.case_sensitive(name)
                    )
                    selection = exp.column(name, table=table, quoted=quoted)

                selection = replaced_columns.get(name) or selection
                if alias_ := renamed_columns.get(name):
                    selection = alias(selection, alias_)

                if name in using_selections and using_selections[name] is None:
                    using_selections[name] = selection
                else:
                    new_selections.append(selection)

        new_selections[start:start] = [s for s in using_selections.values() if s is not None]

    # Ensures we don't overwrite the initial selections with an empty list
    if new_selections and isinstance(scope_expression, exp.Select):
        scope_expression.set("expressions", new_selections)
        # The parent scope sees this scope's columns, so they must reflect the expansions
        scope.clear_cache()


def _output_identifier(selection: exp.Expr | None) -> exp.Identifier | None:
    if isinstance(selection, exp.Alias):
        identifier = selection.args.get("alias")
    elif isinstance(selection, exp.Column):
        identifier = selection.this
    else:
        identifier = None

    return identifier if isinstance(identifier, exp.Identifier) else None


def _is_output_identifier_quoted(selection: exp.Expr) -> bool:
    """Whether a projection's output column name is a quoted (case-sensitive) identifier."""
    identifier = _output_identifier(selection)
    return bool(identifier and identifier.quoted)


def _add_ilike_columns(expression: exp.Expr, dialect: Dialect) -> str | None:
    ilike = expression.args.get("ilike")

    if not ilike:
        return None

    i = 0
    chars = []
    pattern = ilike.name
    len_pattern = len(pattern)

    while i < len_pattern:
        c = pattern[i]

        if c == "\\" and dialect.STAR_ILIKE_BACKSLASH_ESCAPE and i + 1 < len_pattern:
            i += 1
            chars.append(re.escape(pattern[i]))
        elif c == "%":
            chars.append(".*")
        elif c == "_":
            chars.append(".")
        else:
            chars.append(re.escape(c))

        i += 1

    return "".join(chars)


def _add_except_columns(expression: exp.Expr, tables, except_columns: dict[int, set[str]]) -> None:
    except_ = expression.args.get("except_")

    if not except_:
        return

    columns = set()
    qualified_columns: dict[str, set[str]] = {}

    for e in except_:
        # A qualified exclusion only applies to the source it references
        if isinstance(e, exp.Column) and e.table:
            qualified_columns.setdefault(e.table, set()).add(e.name)
        else:
            columns.add(e.name)

    for table in tables:
        table_qualified = qualified_columns.get(table)
        table_columns = columns | table_qualified if table_qualified else columns

        if table_columns:
            except_columns[id(table)] = table_columns


def _add_rename_columns(
    expression: exp.Expr, tables, rename_columns: dict[int, dict[str, exp.Identifier]]
) -> None:
    rename = expression.args.get("rename")

    if not rename:
        return

    columns = {e.this.name: e.args["alias"] for e in rename}

    for table in tables:
        rename_columns[id(table)] = columns


def _add_replace_columns(
    expression: exp.Expr, tables, replace_columns: dict[int, dict[str, exp.Alias]]
) -> None:
    replace = expression.args.get("replace")

    if not replace:
        return

    columns = {e.alias: e for e in replace}

    for table in tables:
        replace_columns[id(table)] = columns


def qualify_outputs(scope_or_expression: Scope | exp.Expr, dialect: Dialect) -> None:
    """Ensure all output columns are aliased"""
    if isinstance(scope_or_expression, exp.Expr):
        scope = build_scope(scope_or_expression)
        if not isinstance(scope, Scope):
            return
    else:
        scope = scope_or_expression

    expression = scope.expression

    if not isinstance(expression, exp.Selectable):
        return

    new_selections: list[exp.Expr] = []
    reserved_order_aliases: list[str] | None = None

    def _next_synthetic_alias(start: int) -> str:
        nonlocal reserved_order_aliases
        if reserved_order_aliases is None:
            reserved_order_aliases = [
                *(c.name for c in scope.columns if not c.table and c.name),
                *(name for name in expression.named_selects if name),
            ]
        assigned = [s.alias_or_name for s in new_selections if s.alias_or_name]
        idx = start
        while True:
            cand = f"_col_{idx}"
            if not any(_names_match(cand, r, dialect) for r in reserved_order_aliases) and not any(
                _names_match(cand, a, dialect) for a in assigned
            ):
                return cand
            idx += 1

    def _conflicts_with_order_alias(candidate: str) -> bool:
        return any(
            not c.table
            and _names_match(c.name, candidate, dialect)
            and _is_valid_order_by_alias(c, scope, dialect)
            for c in scope.columns
        )

    for i, (selection, aliased_column) in enumerate(
        itertools.zip_longest(expression.selects, scope.outer_columns)
    ):
        if selection is None or isinstance(selection, exp.QueryTransform):
            break

        if isinstance(selection, exp.Subquery):
            if not selection.output_name:
                subq_alias = (
                    _next_synthetic_alias(i)
                    if scope.can_be_correlated
                    and not aliased_column
                    and _conflicts_with_order_alias(f"_col_{i}")
                    else f"_col_{i}"
                )
                alias_identifier = exp.to_identifier(subq_alias)
                dialect.normalize_identifier(alias_identifier)
                selection = exp.Alias(this=selection, alias=alias_identifier)
        elif not isinstance(selection, (exp.Alias, exp.Aliases)) and not selection.is_star:
            unwrapped = selection.unnest()
            if isinstance(unwrapped, exp.Column):
                source_identifier = unwrapped.this
            elif isinstance(unwrapped, exp.Dot):
                source_identifier = unwrapped.expression
            else:
                source_identifier = None

            if (
                isinstance(unwrapped, exp.Column)
                and not unwrapped.table
                and _is_valid_order_by_alias(unwrapped, scope, dialect)
            ):
                # Self-aliasing an outer ORDER BY projection alias (`SELECT x AS x`) triggers a
                # circular-alias binder error in DuckDB. Use a distinct synthetic alias for scalar
                # subqueries, and avoid redundant self-aliasing when the output name must stay `x`.
                if scope.is_subquery and not aliased_column:
                    selection = alias(selection, alias=_next_synthetic_alias(i), copy=False)
                    dialect.normalize_identifier(selection.args["alias"])
                elif aliased_column and not _names_match(aliased_column, unwrapped.name, dialect):
                    selection = alias(selection, alias=aliased_column, copy=False)
                new_selections.append(selection)
                continue

            default_alias = selection.output_name
            if not default_alias:
                default_alias = (
                    _next_synthetic_alias(i)
                    if scope.can_be_correlated
                    and not aliased_column
                    and _conflicts_with_order_alias(f"_col_{i}")
                    else f"_col_{i}"
                )
            selection = alias(
                selection,
                alias=default_alias,
                copy=False,
            )
            if isinstance(source_identifier, exp.Identifier):
                # The alias copies the exact spelling of an existing identifier, so folding it
                # here would desync it from other occurrences of that identifier; its casing
                # is `normalize_identifiers`' concern, which has already run (or was skipped
                # deliberately) by this point
                if source_identifier.quoted:
                    selection.args["alias"].set("quoted", True)
            else:
                dialect.normalize_identifier(selection.args["alias"])
        if aliased_column is not None:
            if (
                isinstance(selection, exp.Alias)
                and isinstance(inner_col := selection.this.unnest(), exp.Column)
                and not inner_col.table
                and _is_valid_order_by_alias(inner_col, scope, dialect)
                and _names_match(aliased_column, inner_col.name, dialect)
            ):
                selection = inner_col
            else:
                selection.set(
                    "alias",
                    exp.to_identifier(
                        aliased_column, quoted=True if aliased_column == "" else None
                    ),
                )

        new_selections.append(selection)

    if new_selections and isinstance(expression, exp.Select):
        expression.set("expressions", new_selections)


def quote_identifiers(expression: E, dialect: DialectType = None, identify: bool = True) -> E:
    """Makes sure all identifiers that need to be quoted are quoted."""
    dialect = Dialect.get_or_raise(dialect)

    # `quote_identifier` only mutates identifiers in place, so we avoid `transform` here
    # because its node replacement machinery is wasteful for this case.
    for node in expression.walk():
        if isinstance(node, exp.Identifier):
            dialect.quote_identifier(node, identify=identify)

    return expression


def pushdown_cte_alias_columns(scope: Scope) -> None:
    """
    Pushes down the CTE alias columns into the projection,

    This step is useful in Snowflake where the CTE alias columns can be referenced in the HAVING.

    Args:
        scope: Scope to find ctes to pushdown aliases.
    """
    for cte in scope.ctes:
        if cte.alias_column_names and isinstance(cte.this, exp.Select):
            new_expressions = []
            for _alias, projection in zip(cte.args["alias"].columns, cte.this.expressions):
                if isinstance(projection, exp.Alias):
                    projection.set("alias", _alias.copy())
                else:
                    projection = alias(projection, alias=_alias)
                new_expressions.append(projection)
            cte.this.set("expressions", new_expressions)
