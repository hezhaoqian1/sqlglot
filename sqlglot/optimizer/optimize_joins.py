from __future__ import annotations
from collections.abc import Iterable

from sqlglot import exp
from sqlglot.errors import OptimizeError
from sqlglot._typing import E
from sqlglot.helper import tsort
from sqlglot.optimizer.scope import build_scope, find_all_in_scope


def optimize_joins(expression: E) -> E:
    """
    Removes cross joins if possible and reorder joins based on predicate dependencies.

    Example:
        >>> from sqlglot import parse_one
        >>> optimize_joins(parse_one("SELECT * FROM x CROSS JOIN y JOIN z ON x.a = z.a AND y.a = z.a")).sql()
        'SELECT * FROM x JOIN z ON x.a = z.a AND TRUE JOIN y ON y.a = z.a'
    """

    for select in expression.find_all(exp.Select):
        joins: list[exp.Join] = select.args.get("joins", [])

        if not _is_reorderable(joins):
            continue

        references: dict[str, list[exp.Join]] = {}
        cross_joins: list[tuple[str, exp.Join]] = []
        dag: dict[str, set[str]] = {}

        for join in joins:
            join_name = join.alias_or_name
            tables = other_table_names(join)
            dag[join_name] = tables

            if tables:
                for table in tables:
                    references[table] = references.get(table, []) + [join]
            elif not (
                join.is_semi_or_anti_join
                or join.method == "NATURAL"
                or join.args.get("using")
                or _is_correlated_join_source(join)
            ):
                cross_joins.append((join_name, join))

        for name, join in cross_joins:
            for dep in references.get(name, []):
                # A SEMI or ANTI join's ON clause only filters its LHS by existence/non-existence,
                # so its conjuncts can't be extracted into another join's ON clause
                if dep.is_semi_or_anti_join:
                    continue

                on = dep.args["on"]

                # Only conjuncts can be extracted, i.e. `a OR b` is not `b AND (a OR TRUE)`
                if isinstance(on, exp.And):
                    if len(other_table_names(dep)) < 2:
                        continue

                    matching: list[exp.Expr] = []
                    remaining: list[exp.Expr] = []
                    for predicate in on.flatten():
                        if name in _in_scope_table_names(predicate):
                            matching.append(predicate)
                        else:
                            remaining.append(predicate)

                    if not matching:
                        continue

                    dep_name = dep.alias_or_name
                    new_name_deps = set(dag[name])
                    for predicate in matching:
                        new_name_deps |= _in_scope_table_names(predicate, name)

                    new_dep_deps: set[str] = set()
                    for predicate in remaining:
                        new_dep_deps |= _in_scope_table_names(predicate, dep_name)

                    if _creates_cycle(dag, name, new_name_deps, dep_name, new_dep_deps):
                        continue

                    for predicate in matching:
                        predicate.replace(exp.true())
                        predicate = exp._combine(
                            [join.args.get("on"), predicate], exp.And, copy=False
                        )
                        join.on(predicate, append=False, copy=False)

                    dag[name] = new_name_deps
                    dag[dep_name] = new_dep_deps

    expression = reorder_joins(expression)
    expression = normalize(expression)
    return expression


def reorder_joins(expression: E) -> E:
    """
    Reorder joins by topological sort order based on predicate references.
    """
    for from_ in expression.find_all(exp.From):
        parent = from_.parent
        if parent is None:
            raise OptimizeError("FROM clause without parent expression")
        joins: list[exp.Join] = parent.args.get("joins", [])

        if not _is_reorderable(joins):
            continue

        joins_by_name = {join.alias_or_name: join for join in joins}
        dag = {name: other_table_names(join) for name, join in joins_by_name.items()}
        parent.set(
            "joins",
            [
                joins_by_name[name]
                for name in tsort(dag)
                if name != from_.alias_or_name and name in joins_by_name
            ],
        )
    return expression


def normalize(expression: E) -> E:
    """
    Remove INNER and OUTER from joins as they are optional.
    """
    for join in expression.find_all(exp.Join):
        if (
            join.kind in ("ASOF", "PASTE", "ARRAY")
            or join.method in ("ASOF", "POSITIONAL")
            or join.args.get("nearest")
            or (
                isinstance(join.this, exp.Lateral) and join.this.args.get("cross_apply") is not None
            )
        ):
            continue

        if _is_comma_join(join):
            if _comma_join_has_tighter_follower(join):
                continue
            join.set("kind", "CROSS")

        if join.kind == "CROSS":
            # SQLite and MySQL allow CROSS JOIN predicates, which must keep filtering rows.
            on = join.args.get("on")
            if join.args.get("using") or (on and on != exp.true()):
                join.set("kind", None)
            else:
                join.set("on", None)
        else:
            if join.kind in ("INNER", "OUTER"):
                join.set("kind", None)

            if not join.args.get("on") and not join.args.get("using"):
                join.set("on", exp.true())
    return expression


def _in_scope_table_names(expression: exp.Expr, exclude: str = "") -> set[str]:
    tables = {c.table for c in find_all_in_scope(expression, exp.Column) if c.table}
    for subquery in find_all_in_scope(expression, *exp.UNWRAPPED_QUERIES):
        subquery_scope = build_scope(subquery)
        if subquery_scope:
            tables.update(c.table for c in subquery_scope.external_columns if c.table)
    tables.discard(exclude)
    return tables


def other_table_names(join: exp.Join) -> set[str]:
    on = join.args.get("on")
    return _in_scope_table_names(on, join.alias_or_name) if on else set()


def _creates_cycle(
    dag: dict[str, set[str]],
    source: str,
    source_deps: set[str],
    dep: str,
    dep_deps: set[str],
) -> bool:
    stack = list(source_deps)
    visited: set[str] = set()
    while stack:
        curr = stack.pop()
        if curr == source:
            return True
        if curr in visited:
            continue
        visited.add(curr)
        next_deps = dep_deps if curr == dep else dag.get(curr)
        if next_deps:
            stack.extend(next_deps)
    return False


def _is_comma_join(join: exp.Join) -> bool:
    return (
        not any(join.args.get(k) for k in exp.Join.QUALIFIERS)
        and not join.args.get("match_condition")
        and not (
            isinstance(join.this, exp.Lateral) and join.this.args.get("cross_apply") is not None
        )
    )


def _comma_join_has_tighter_follower(join: exp.Join) -> bool:
    """
    Comma joins bind looser than explicit JOINs in ANSI SQL: `a, b RIGHT JOIN c` parses as
    `a, (b RIGHT JOIN c)`. Rewriting `, b` to `CROSS JOIN b` regroups it as
    `(a CROSS JOIN b) RIGHT JOIN c`, which changes semantics whenever a following join in the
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
        if _is_comma_join(follower):
            break
        if (
            follower.side in ("RIGHT", "FULL")
            or follower.method in ("NATURAL", "POSITIONAL", "ASOF")
            or follower.kind in ("PASTE", "ASOF", "ANY", "ARRAY")
            or follower.args.get("using")
            or follower.args.get("nearest")
        ):
            return True

    return False


def _is_correlated_join_source(join: exp.Join) -> bool:
    target = join.this
    if isinstance(target, exp.Lateral):
        return True
    if isinstance(target, exp.UDTF) or (
        isinstance(target, exp.Table) and isinstance(target.this, exp.Func)
    ):
        return bool(_in_scope_table_names(target))
    return False


def _is_reorderable(joins: Iterable[exp.Join]) -> bool:
    """
    Checks if joins can be reordered without changing query semantics.

    Joins with a side (LEFT, RIGHT, FULL) cannot be reordered easily,
    the order affects which rows are included in the result.
    PASTE and POSITIONAL joins pair rows by position, so reordering changes their pairings.
    ASOF and ANY joins select a match based on all their predicates and input rows.
    NEAREST joins select top-k matches, which depend on the input rows.
    Unnamed join operands, such as parenthesized joins, cannot be tracked by name.

    Example:
        >>> from sqlglot import parse_one, exp
        >>> from sqlglot.optimizer.optimize_joins import _is_reorderable
        >>> ast = parse_one("SELECT * FROM x JOIN y ON x.id = y.id JOIN z ON y.id = z.id")
        >>> _is_reorderable(ast.find(exp.Select).args.get("joins", []))
        True
        >>> ast = parse_one("SELECT * FROM x LEFT JOIN y ON x.id = y.id JOIN z ON y.id = z.id")
        >>> _is_reorderable(ast.find(exp.Select).args.get("joins", []))
        False
    """
    return not any(
        join.side
        or join.is_semi_or_anti_join
        or join.kind in ("ASOF", "ANY", "PASTE", "ARRAY")
        or join.method in ("ASOF", "POSITIONAL", "NATURAL")
        or join.args.get("using")
        or join.args.get("nearest")
        or _is_correlated_join_source(join)
        or (_is_comma_join(join) and _comma_join_has_tighter_follower(join))
        or not join.alias_or_name
        for join in joins
    )
