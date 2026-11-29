from __future__ import annotations

from collections import Counter
import typing as t

from sqlglot import expressions as exp
from sqlglot.optimizer.helpers import (
    comma_join_has_tighter_follower,
    is_auto_grouping_element,
    is_comma_join,
    unqualified_tvf_columns,
)
from sqlglot.optimizer.normalize import normalized
from sqlglot.optimizer.scope import Scope, find_in_scope, traverse_scope

if t.TYPE_CHECKING:
    from sqlglot._typing import E

SOURCE_MODIFIER_KEYS = (
    "pivots",
    "sample",
    "laterals",
    "joins",
    "ordinality",
    "changes",
)

SUBQUERY_WRAPPER_MODIFIER_KEYS = (
    *SOURCE_MODIFIER_KEYS,
    "limit",
    "offset",
    "where",
    "prewhere",
    "group",
    "having",
    "qualify",
    "match",
    "connect",
)


def eliminate_joins(expression: E) -> E:
    """
    Remove unused joins from an expression.

    This only removes joins when we know that the join condition doesn't produce duplicate rows.

    Example:
        >>> import sqlglot
        >>> sql = "SELECT x.a FROM x LEFT JOIN (SELECT DISTINCT y.b FROM y) AS y ON x.b = y.b"
        >>> expression = sqlglot.parse_one(sql)
        >>> eliminate_joins(expression).sql()
        'SELECT x.a FROM x'

    Args:
        expression: expression to optimize

    Returns:
        The optimized expression
    """
    for scope in traverse_scope(expression):
        joins: list[exp.Join] = scope.expression.args.get("joins", [])
        if not joins:
            continue

        # If any columns in this scope aren't qualified or a star scans subscope columns,
        # it's hard to determine if a join isn't used.
        # It's probably possible to infer this from the outputs of derived tables.
        # But for now, let's just skip this rule.
        if (
            scope.unqualified_columns
            or scope.scans_all_subscope_columns
            or unqualified_tvf_columns(scope)
        ):
            continue

        # Reverse the joins so we can remove chains of unused joins
        for join in reversed(joins):
            if (
                join.is_semi_or_anti_join
                or join.method == "POSITIONAL"
                or join.kind == "PASTE"
                or join.args.get("nearest")
                or join.args.get("joins")
                or join.this.args.get("joins")
            ):
                continue

            alias = join.alias_or_name
            if _should_eliminate_join(scope, join, alias):
                join.pop()
                scope.remove_source(alias)

    return expression


def _should_eliminate_join(scope: Scope, join: exp.Join, alias: str) -> bool:
    inner_source = scope.sources.get(alias)
    if not isinstance(inner_source, Scope):
        return False

    if isinstance(join.this, exp.Subquery) and inner_source.expression is not join.this.unnest():
        return False

    if _has_source_modifiers(join, inner_source) or _has_blocking_following_join(join):
        return False

    return not _join_is_used(scope, join, alias, inner_source) and (
        (
            join.side == "LEFT"
            and join.kind in ("", "OUTER")
            and not join.method
            and not join.args.get("expressions")
            and _is_joined_on_all_unique_outputs(inner_source, join)
        )
        or (
            not join.side
            and join.kind in ("", "CROSS", "INNER")
            and not join.method
            and not join.args.get("expressions")
            and not join.args.get("on")
            and not join.args.get("using")
            and not join.args.get("match_condition")
            and _has_single_output_row(inner_source)
        )
    )


def _has_with_fill(expr: exp.Expr) -> bool:
    order = expr.args.get("order")
    return bool(order and find_in_scope(order, exp.WithFill))


def _has_blocking_following_join(join: exp.Join) -> bool:
    if is_comma_join(join) and comma_join_has_tighter_follower(join):
        return True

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
        if follower.method == "NATURAL" or follower.args.get("using"):
            return True

    return False


def _has_source_modifiers(join: exp.Join, inner_source: Scope) -> bool:
    if join.args.get("pivots"):
        return True

    node: exp.Expr = join.this
    if isinstance(node, exp.Subquery):
        while isinstance(node, exp.Subquery):
            if any(node.args.get(key) for key in SUBQUERY_WRAPPER_MODIFIER_KEYS) or _has_with_fill(
                node
            ):
                return True
            if node is inner_source.expression:
                break
            node = node.this
    elif any(node.args.get(key) for key in SOURCE_MODIFIER_KEYS):
        return True

    return False


def _join_is_used(scope: Scope, join: exp.Join, alias: str, inner_source: Scope) -> bool:
    # We need to find all columns that reference this join.
    # But columns in the ON clause shouldn't count.
    on: exp.Expr | None = join.args.get("on")
    if on is not None:
        on_clause_nodes: set[int] = {id(node) for node in on.find_all(exp.Column, exp.TableColumn)}
    else:
        on_clause_nodes = set()

    alias_lower = alias.lower()

    if any(
        column.text("table").lower() == alias_lower and id(column) not in on_clause_nodes
        for column in scope.columns
    ):
        return True

    if any(
        tc.name.lower() == alias_lower and id(tc) not in on_clause_nodes
        for tc in scope.table_columns
    ):
        return True

    stack: list[Scope] = [
        child
        for child in (
            *scope.subquery_scopes,
            *scope.udtf_scopes,
            *scope.derived_table_scopes,
        )
        if child is not inner_source
    ]
    while stack:
        child = stack.pop()
        stack.extend(child.cte_scopes)
        stack.extend(child.udtf_scopes)
        stack.extend(d for d in child.derived_table_scopes if d is not inner_source)

        if child.can_be_correlated and unqualified_tvf_columns(child):
            return True

        if (
            any(name == alias for name, _ in child.references)
            or alias in child.semi_or_anti_join_tables
        ):
            continue

        if any(
            col.text("table").lower() == alias_lower and id(col) not in on_clause_nodes
            for col in child.external_columns
        ):
            return True

        if any(
            tc.name.lower() == alias_lower and id(tc) not in on_clause_nodes
            for tc in child.table_columns
        ):
            return True

        if any(
            isinstance(star, exp.Column)
            and star.table.lower() == alias_lower
            and id(star) not in on_clause_nodes
            for star in child.stars
        ):
            return True

        stack.extend(child.subquery_scopes)
        stack.extend(child.set_operation_scopes)

    return False


def _is_joined_on_all_unique_outputs(scope: Scope, join: exp.Join) -> bool:
    unique_outputs = _unique_outputs(scope, join)
    if not unique_outputs:
        return False

    _, join_keys, _ = join_condition(join)

    # we check for columns because transformations can map distinct values to the same join key
    remaining_unique_outputs = unique_outputs - {
        c.name for c in join_keys if isinstance(c, exp.Column)
    }
    return not remaining_unique_outputs


def _raw_output_names(expr: exp.Expr) -> list[str] | None:
    if isinstance(expr, exp.Select):
        if not expr.selects:
            return None
        names: list[str] = []
        for select in expr.selects:
            if select.is_star or isinstance(select, exp.Aliases):
                return None
            names.append(select.output_name)
        return names

    if isinstance(expr, exp.SetOperation):
        if expr.args.get("on") or expr.args.get("side") or expr.args.get("kind"):
            return None
        if expr.args.get("by_name"):
            left_names = _raw_output_names(expr.this.unnest())
            right_names = _raw_output_names(expr.expression.unnest())
            if (
                not left_names
                or not right_names
                or any(not name for name in left_names)
                or any(not name for name in right_names)
                or len(set(left_names)) != len(left_names)
                or len(set(right_names)) != len(right_names)
            ):
                return None
            return list(dict.fromkeys((*left_names, *right_names)))
        return _raw_output_names(expr.this.unnest())

    return None


def _resolve_output_names(scope: Scope, join: exp.Join) -> list[str] | None:
    names = _raw_output_names(scope.expression)
    if names is None:
        return None

    join_columns = (
        join.this.alias_column_names if isinstance(join.this, (exp.Table, exp.Subquery)) else []
    )
    outer_columns = scope.outer_columns
    if len(join_columns) > len(names) or len(outer_columns) > len(names):
        return None

    if outer_columns or join_columns:
        names = [
            (
                join_columns[i]
                if i < len(join_columns) and join_columns[i]
                else outer_columns[i]
                if i < len(outer_columns) and outer_columns[i]
                else name
            )
            for i, name in enumerate(names)
        ]

    return names


def _unique_outputs(scope: Scope, join: exp.Join) -> set[str]:
    """Determine output columns of `scope` that must have a unique combination per row"""
    expr = scope.expression
    if not isinstance(expr, (exp.Select, exp.SetOperation)) or expr.args.get("pivots"):
        return set()

    output_names = _resolve_output_names(scope, join)

    # Set operations store a bool here, which is False for UNION ALL, INTERSECT ALL and EXCEPT ALL
    if (distinct := expr.args.get("distinct")) and not (
        isinstance(distinct, exp.Distinct) and distinct.args.get("on")
    ):
        if (
            output_names
            and all(output_names)
            and len({name.lower() for name in output_names}) == len(output_names)
        ):
            return set(output_names)

    if isinstance(expr, exp.Select) and (group := expr.args.get("group")) is not None:
        if (
            any(group.args.get(key) for key in ("rollup", "cube", "grouping_sets", "totals", "all"))
            or not group.expressions
            or output_names is None
            or any(find_in_scope(select, *exp.SET_RETURNING_FUNCTIONS) for select in expr.selects)
        ):
            return set()

        grouped_expressions: set[exp.Expr] = set()
        for key in group.expressions:
            if (
                isinstance(key, (exp.Rollup, exp.Cube, exp.GroupingSets, exp.Tuple))
                or is_auto_grouping_element(key)
                or (isinstance(key, exp.Literal) and key.is_int)
                or (
                    isinstance(key, exp.Column)
                    and not key.table
                    and any(
                        select.alias.lower() == key.name.lower() and select.unalias() != key
                        for select in expr.selects
                    )
                )
            ):
                return set()
            grouped_expressions.add(key)

        name_counts = Counter(name.lower() for name in output_names if name)
        grouped_outputs: set[exp.Expr] = set()
        unique_outputs: set[str] = set()
        for select, name in zip(expr.selects, output_names):
            output = select.unalias()
            if output in grouped_expressions and name and name_counts[name.lower()] == 1:
                grouped_outputs.add(output)
                unique_outputs.add(name)

        # All the grouped expressions must be in the output
        if not grouped_expressions.difference(grouped_outputs):
            return unique_outputs
        return set()

    if _is_limit_1(scope) or _has_single_output_row(scope):
        if output_names is not None:
            return {name for name in output_names if name}
        return set()

    return set()


def _has_single_output_row(scope: Scope) -> bool:
    expression = scope.expression
    if not isinstance(expression, exp.Select) or not expression.selects:
        return False

    args = expression.args
    if any(
        args.get(key)
        for key in (
            "group",
            "having",
            "qualify",
            "limit",
            "offset",
            "laterals",
            "pivots",
            "sample",
            "match",
            "connect",
        )
    ):
        return False
    if _has_with_fill(expression):
        return False
    if any(find_in_scope(select, *exp.SET_RETURNING_FUNCTIONS) for select in expression.selects):
        return False
    if any(args.get(key) for key in ("from_", "joins", "where", "prewhere")):
        return all(isinstance(select.unalias(), exp.AggFunc) for select in expression.selects)
    return True


def _is_limit_1(scope: Scope) -> bool:
    limit = scope.expression.args.get("limit")
    if (
        not isinstance(limit, exp.Limit)
        or limit.args.get("expressions")
        or _has_with_fill(scope.expression)
    ):
        return False

    limit_options = limit.args.get("limit_options")
    if limit_options and (limit_options.args.get("percent") or limit_options.args.get("with_ties")):
        return False

    return (
        isinstance(limit.expression, exp.Literal)
        and limit.expression.is_int
        and limit.expression.to_py() == 1
    )


def join_condition(join: exp.Join) -> tuple[list[exp.Expr], list[exp.Expr], exp.Expr]:
    """
    Extract the join condition from a join expression.

    Args:
        join (exp.Join)
    Returns:
        tuple[list[str], list[str], exp.Expr]:
            Tuple of (source key, join key, remaining predicate)
    """
    name = join.alias_or_name
    on: exp.Expr = (join.args.get("on") or exp.true()).copy()
    source_key: list[exp.Expr] = []
    join_key: list[exp.Expr] = []

    def extract_condition(condition: exp.Expr) -> None:
        left, right = condition.unnest_operands()
        left_tables = exp.column_table_names(left)
        right_tables = exp.column_table_names(right)

        if name in left_tables and name not in right_tables:
            join_key.append(left)
            source_key.append(right)
            condition.replace(exp.true())
        elif name in right_tables and name not in left_tables:
            join_key.append(right)
            source_key.append(left)
            condition.replace(exp.true())

    # find the join keys
    # SELECT
    # FROM x
    # JOIN y
    #   ON x.a = y.b AND y.b > 1
    #
    # should pull y.b as the join key and x.a as the source key
    if normalized(on):
        on = on if isinstance(on, exp.And) else exp.and_(on, exp.true(), copy=False)

        for condition in on.flatten():
            if isinstance(condition, exp.EQ):
                extract_condition(condition)
    elif normalized(on, dnf=True):
        conditions: list[exp.EQ] | None = None
        on_unnested = on.unnest()
        disjuncts = on_unnested.flatten() if isinstance(on_unnested, exp.Or) else (on_unnested,)

        for condition in disjuncts:
            condition = condition.unnest()
            conjuncts = condition.flatten() if isinstance(condition, exp.And) else (condition,)
            parts = [part for part in conjuncts if isinstance(part, exp.EQ)]
            if conditions is None:
                conditions = parts
            else:
                temp: list[exp.EQ] = []
                for p in parts:
                    cs = [c for c in conditions if p == c]

                    if cs:
                        temp.append(p)
                        temp.extend(cs)
                conditions = temp

            if not conditions:
                break

        for condition in conditions or ():
            extract_condition(condition)

    return source_key, join_key, on
