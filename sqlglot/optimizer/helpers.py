from __future__ import annotations

import itertools
import typing as t

from sqlglot import exp
from sqlglot.dialects.dialect import Dialect, DialectType
from sqlglot.optimizer.scope import (
    Scope,
    build_scope,
    find_all_in_scope,
    find_in_scope,
    walk_in_scope,
)

WINDOW_HAS_AGGREGATE = "window_has_aggregate"
SHADOWED_OUTER_META = "_shadowed_outer"


def is_implicit_group_by_all(select: exp.Select) -> bool:
    """Bare GROUP BY ALL infers its keys from the SELECT list, unlike ALL as a
    grouping-sets modifier (e.g. GROUP BY ALL CUBE (...) or GROUP BY ALL a, b)."""
    group = select.args.get("group")
    if not group or not group.args.get("all"):
        return False

    return not (
        group.expressions
        or group.args.get("cube")
        or group.args.get("rollup")
        or group.args.get("grouping_sets")
    )


def is_auto_grouping_element(key: exp.Expr) -> bool:
    return isinstance(key, exp.Var) and key.name.upper() == "AUTO"


def has_implicit_grouping(select: exp.Select) -> bool:
    """Bare GROUP BY ALL and Trino's AUTO grouping element infer keys from the SELECT list."""
    group = select.args.get("group")
    if not group:
        return False
    if group.expressions:
        return any(is_auto_grouping_element(key) for key in group.expressions)
    return is_implicit_group_by_all(select)


def projection_has_aggregate(
    projection: exp.Expr,
    windows: list[exp.Window] | None = None,
    *,
    aggregate_filter: t.Callable[[exp.AggFunc], bool] | None = None,
) -> bool:
    windowed_aggregates: set[int] = set()
    remaining_windows = {window.name: window for window in windows or []}

    for node in find_all_in_scope(projection, exp.Window, exp.AggFunc):
        if isinstance(node, exp.Window):
            target = node.this

            # parens, FILTER and IGNORE NULLS wrap that function without changing which one it is
            while isinstance(target, exp.Expr) and not isinstance(target, exp.Func):
                target = target.this

            if isinstance(target, exp.AggFunc):
                windowed_aggregates.add(id(target))

            # WINDOW w AS (...)
            #        ^ this is the node's alias
            name = node.alias

            # The loop below handles named window inheritance, e.g.:
            # WINDOW w1 AS (PARTITION BY SUM(x)), w2 AS (w1 ORDER BY 1), w3 AS (w2)
            while name:
                window = remaining_windows.pop(name, None)
                if window is None:
                    break

                if aggregate_filter is None:
                    has_aggregate = window.meta_get(WINDOW_HAS_AGGREGATE)
                    if has_aggregate is None:
                        has_aggregate = bool(find_in_scope(window, exp.AggFunc))
                        window.meta[WINDOW_HAS_AGGREGATE] = has_aggregate
                else:
                    has_aggregate = any(
                        aggregate_filter(agg) for agg in find_all_in_scope(window, exp.AggFunc)
                    )
                if has_aggregate:
                    return True

                name = window.alias
        elif (
            isinstance(node, exp.AggFunc)
            and id(node) not in windowed_aggregates
            and (aggregate_filter is None or aggregate_filter(node))
        ):
            return True

    return False


def is_comma_join(join: exp.Join) -> bool:
    return (
        not any(join.args.get(k) for k in exp.Join.QUALIFIERS)
        and not join.args.get("match_condition")
        and not (
            isinstance(join.this, exp.Lateral) and join.this.args.get("cross_apply") is not None
        )
    )


def is_lambda_param(column: exp.Column, stop: exp.Expr) -> bool:
    cur = column.parent
    while cur is not None and cur is not stop:
        if isinstance(cur, exp.Lambda) and any(p.name == column.name for p in cur.expressions):
            return True
        cur = cur.parent
    return False


def unqualified_tvf_columns(scope: Scope) -> list[exp.Column]:
    cols: list[exp.Column] = []
    for table in scope.tables:
        if not isinstance(table.this, exp.Func) or isinstance(table.this, exp.GenerateSeries):
            continue
        for node in walk_in_scope(table.this):
            if (
                isinstance(node, exp.Column)
                and not node.table
                and not (isinstance(node.parent, exp.Alias) and node.parent.arg_key == "rename")
                and not is_lambda_param(node, table.this)
            ):
                cols.append(node)
    return cols


def unqualified_having_or_qualify_columns(scope: Scope) -> list[exp.Column]:
    if not isinstance(scope.expression, exp.Select):
        return []

    named_selects = set(scope.expression.named_selects)
    cols: list[exp.Column] = []
    for clause in (scope.expression.args.get("having"), scope.expression.args.get("qualify")):
        if not clause:
            continue
        is_having = isinstance(clause, exp.Having)
        for node in walk_in_scope(clause):
            if (
                isinstance(node, exp.Column)
                and not node.table
                and not (isinstance(node.parent, exp.Alias) and node.parent.arg_key == "rename")
                and not is_lambda_param(node, clause)
                and (
                    node.meta_get(SHADOWED_OUTER_META)
                    or node.name not in named_selects
                    or (
                        is_having
                        and isinstance(
                            node.find_ancestor(exp.AggFunc, exp.WithinGroup, exp.Having),
                            (exp.AggFunc, exp.WithinGroup),
                        )
                    )
                )
            ):
                cols.append(node)
    return cols


def has_unqualified_correlated_column(
    scope: Scope, *, include_self: bool = True, assume_correlated: bool = False
) -> bool:
    for cur in scope.traverse():
        if cur is scope:
            if not include_self:
                continue
        elif not assume_correlated and not cur.can_be_correlated:
            continue

        cols = (
            cur.columns if assume_correlated and not cur.can_be_correlated else cur.external_columns
        )
        if (
            any(not col.table for col in cols)
            or bool(unqualified_tvf_columns(cur))
            or bool(unqualified_having_or_qualify_columns(cur))
        ):
            return True

        if isinstance(cur.expression, exp.SetOperation):
            branch_exprs = {id(child.expression) for child in cur.set_operation_scopes}
            for subq in cur.subqueries:
                subq_expr = subq.unnest()
                if id(subq_expr) not in branch_exprs:
                    nested_scope = build_scope(subq_expr)
                    if nested_scope and has_unqualified_correlated_column(
                        nested_scope, assume_correlated=True
                    ):
                        return True
    return False


def has_unqualified_column(expression: exp.Expr | None) -> bool:
    if not expression:
        return False
    subqueries: list[exp.Expr] = []
    for node in find_all_in_scope(expression, exp.Column, *exp.UNWRAPPED_QUERIES):
        if isinstance(node, exp.Column):
            if (
                not node.table
                and not (isinstance(node.parent, exp.Alias) and node.parent.arg_key == "rename")
                and not is_lambda_param(node, expression)
            ):
                return True
        else:
            subqueries.append(node)
    for subquery in subqueries:
        subquery_scope = build_scope(subquery)
        if subquery_scope and has_unqualified_correlated_column(
            subquery_scope, assume_correlated=True
        ):
            return True
    return False


def enclosing_semi_join(node: exp.Expr, target: Scope) -> str | None:
    if not target.semi_or_anti_join_tables:
        return None
    cur: exp.Expr | None = node
    while cur is not None and cur is not target.expression:
        parent = cur.parent
        if (
            isinstance(parent, exp.Join)
            and cur.arg_key == "on"
            and parent.is_semi_or_anti_join
            and parent.find_ancestor(exp.Select) is target.expression
        ):
            return parent.alias_or_name or None
        cur = parent
    return None


def external_table_column_names(scope: Scope, *, assume_correlated: bool = False) -> set[str]:
    """Return names of `exp.TableColumn` nodes in `scope` (and correlated descendants)
    that reference sources outside `scope`."""
    names: set[str] = set()
    stack: list[tuple[Scope, frozenset[str]]] = [(scope, frozenset())]
    while stack:
        cur, bound = stack.pop()
        semi_anti = cur.semi_or_anti_join_tables
        local = bound | {name for name, _ in cur.references if name not in semi_anti}
        if cur is not scope and cur.is_udtf:
            parent_semi_anti = cur.parent.semi_or_anti_join_tables if cur.parent else ()
            local |= {name for name in cur.lateral_sources if name not in parent_semi_anti}
        for tc in cur.table_columns:
            if tc.name not in local and (
                tc.name not in semi_anti or tc.name != enclosing_semi_join(tc, cur)
            ):
                names.add(tc.name)
        for child in cur.subquery_scopes:
            if assume_correlated or child.can_be_correlated:
                child_bound = local
                if semi_anti and (sj := enclosing_semi_join(child.expression, cur)):
                    child_bound = local | {sj}
                stack.append((child, child_bound))
        for child in cur.derived_table_scopes:
            if assume_correlated or child.can_be_correlated:
                preceding: set[str] = set()
                child_expr = child.expression
                for ref_name, reference in cur.references:
                    if reference is child_expr or reference.unnest() is child_expr:
                        break
                    if ref_name not in semi_anti:
                        preceding.add(ref_name)
                stack.append((child, bound | preceding))
        for child in itertools.chain(
            cur.cte_scopes,
            cur.udtf_scopes,
            cur.set_operation_scopes,
        ):
            if assume_correlated or child.can_be_correlated:
                stack.append((child, bound))
    return names


def _has_unqualified_correlated_source(join: exp.Join) -> bool:
    target = join.this
    if isinstance(target, exp.Lateral):
        return has_unqualified_column(target.this)
    if isinstance(target, exp.UDTF) or (
        isinstance(target, exp.Table) and isinstance(target.this, exp.Func)
    ):
        return has_unqualified_column(target)
    return False


def comma_join_has_tighter_follower(join: exp.Join) -> bool:
    """
    Comma joins bind looser than explicit JOINs in ANSI SQL: `a, b RIGHT JOIN c` parses as
    `a, (b RIGHT JOIN c)`. Rewriting `, b` to `CROSS JOIN b` or `JOIN b ON ...` regroups it as
    `(a JOIN b) RIGHT JOIN c`, which changes semantics whenever a following join in the
    same explicit-join segment depends on its LHS row set or column scope.
    """
    parent = join.parent
    if parent is None:
        return False

    siblings: list[exp.Join] = parent.args.get("joins") or []
    idx = next((i for i, sibling in enumerate(siblings) if sibling is join), None)
    if idx is None:
        return False

    for follower in siblings[idx + 1 :]:
        if is_comma_join(follower):
            break
        if (
            follower.side in ("RIGHT", "FULL")
            or follower.method in ("NATURAL", "POSITIONAL", "ASOF")
            or follower.kind in ("PASTE", "ASOF", "ANY", "ARRAY")
            or follower.args.get("using")
            or follower.args.get("nearest")
            or has_unqualified_column(follower.args.get("on"))
            or _has_unqualified_correlated_source(follower)
        ):
            return True

    return False


_POSITIONAL_LITERALS = (
    *exp.CONSTANTS,
    exp.HexString,
    exp.BitString,
    exp.RawString,
    exp.ByteString,
    exp.UnicodeString,
    exp.National,
)
_GROUP_CONTAINERS = (exp.Paren, exp.Tuple, exp.Rollup, exp.Cube, exp.GroupingSets)


def is_positional_literal(node: exp.Expr) -> bool:
    """Return True if `node` is a literal (optionally wrapped in parens, unary sign,
    or COLLATE) that SQL dialects may treat as a positional ordinal or reject as a bare
    literal in ORDER BY, GROUP BY, or DISTINCT ON clauses."""
    cur: exp.Expr | None = node
    while isinstance(cur, (exp.Paren, exp.Neg, exp.Pos, exp.Collate)):
        cur = cur.this
    return isinstance(cur, _POSITIONAL_LITERALS)


def is_positional_ordinal_slot(node: exp.Expr) -> bool:
    """Return True if `node` sits directly in a clause slot where a bare literal can be
    interpreted as a positional ordinal or rejected by SQL engines (ORDER BY, DISTINCT ON,
    GROUP BY / ROLLUP / CUBE / GROUPING SETS)."""
    cur = node
    parent = cur.parent
    while isinstance(parent, (exp.Paren, exp.Neg, exp.Pos)) or (
        isinstance(parent, exp.Collate) and cur.arg_key == "this"
    ):
        cur = parent
        parent = cur.parent

    if isinstance(parent, exp.Ordered):
        return cur.arg_key == "this"

    if (isinstance(parent, exp.Distinct) and cur.arg_key == "on") or (
        isinstance(parent, exp.Tuple)
        and parent.arg_key == "on"
        and isinstance(parent.parent, exp.Distinct)
    ):
        return True

    while isinstance(parent, _GROUP_CONTAINERS):
        cur = parent
        parent = cur.parent

    return isinstance(parent, exp.Group) and cur.arg_key in (
        "expressions",
        "grouping_sets",
        "cube",
        "rollup",
    )


def is_materialized_cte(scope: Scope) -> bool:
    parent = scope.expression.parent
    while isinstance(parent, exp.Subquery):
        parent = parent.parent
    return isinstance(parent, exp.CTE) and parent.args.get("materialized") is True


def is_implicit_lateral_dialect(dialect: DialectType) -> bool:
    if not dialect:
        return False
    return any(cls.__name__ == "DuckDB" for cls in type(Dialect.get_or_raise(dialect)).__mro__)
