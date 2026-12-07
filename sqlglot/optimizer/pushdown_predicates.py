from __future__ import annotations

from collections.abc import Iterable, Mapping
import itertools
import typing as t

from sqlglot import Dialect, Schema, exp
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.optimizer.helpers import (
    comma_join_has_tighter_follower,
    enclosing_semi_join,
    has_unqualified_column,
    is_comma_join,
    is_implicit_lateral_dialect,
    is_materialized_cte,
    projection_has_aggregate,
    unqualified_having_or_qualify_columns,
    unqualified_tvf_columns,
)
from sqlglot.optimizer.normalize import normalized
from sqlglot.optimizer.scope import build_scope, find_all_in_scope, find_in_scope, Scope
from sqlglot.optimizer.simplify import simplify

if t.TYPE_CHECKING:
    from sqlglot._typing import E
    from sqlglot.dialects.dialect import DialectType

    Sources = Mapping[str, tuple[exp.Selectable, t.Union[exp.Table, Scope]]]


class _JoinGroups(t.NamedTuple):
    comma_joins: frozenset[int]
    locked_comma_joins: frozenset[int]
    group_by_position: Mapping[int, int]
    locked_group_by_position: Mapping[int, int]


_WINDOW_AND_SRF_TYPES = (exp.Window, *exp.SET_RETURNING_FUNCTIONS)


class _SelectPushdownInfo:
    __slots__ = (
        "select",
        "can_push_static",
        "has_star",
        "invalid_star",
        "star_tables",
        "select_names",
        "select_names_lower",
        "aliases",
        "projs_by_lower",
        "nondet_aliases",
        "is_scalar_agg",
    )

    def __init__(self, select: exp.Select) -> None:
        self.select = select
        self.has_star = False
        self.invalid_star = False
        self.star_tables: set[str] | None = None
        self.select_names: set[str] = set()
        self.select_names_lower: dict[str, int] = {}
        self.aliases: dict[str, exp.Expr] = {}
        self.projs_by_lower: dict[str, list[exp.Expr]] = {}
        self.nondet_aliases: dict[str, bool] = {}
        self.is_scalar_agg: bool | None = None

        args = select.args
        distinct = args.get("distinct")
        if not (
            args.get("from_")
            and not args.get("group")
            and not args.get("limit")
            and not args.get("offset")
            and not args.get("qualify")
            and not args.get("sample")
            and not args.get("match")
            and not args.get("connect")
            and not args.get("pivots")
            and not (distinct and distinct.args.get("on"))
            and not _has_blocking_order(select)
        ):
            self.can_push_static = False
            return

        selects = select.selects
        for projection in selects:
            if find_in_scope(projection, *_WINDOW_AND_SRF_TYPES):
                self.can_push_static = False
                return

        self.can_push_static = True
        select_names = self.select_names
        select_names_lower = self.select_names_lower
        aliases = self.aliases
        projs_by_lower = self.projs_by_lower

        for projection in selects:
            aon_lower = projection.alias_or_name.lower()
            bucket = projs_by_lower.get(aon_lower)
            if bucket is None:
                projs_by_lower[aon_lower] = [projection]
            else:
                bucket.append(projection)

            if projection.is_star:
                self.has_star = True
                if isinstance(projection, exp.Column):
                    if projection.db or projection.catalog:
                        self.invalid_star = True
                    elif projection.table:
                        if self.star_tables is None:
                            self.star_tables = {projection.table}
                        else:
                            self.star_tables.add(projection.table)
                    star = projection.this
                else:
                    star = projection
                if not isinstance(star, exp.Star) or any(star.args.values()):
                    self.invalid_star = True
                continue

            is_named_col = isinstance(projection, exp.Column) and isinstance(
                projection.this, exp.Identifier
            )
            if isinstance(projection, exp.Alias):
                name = projection.alias
                aliases[name] = projection.this
            else:
                name = projection.name
                if name or is_named_col:
                    aliases[name] = projection

            if isinstance(projection, exp.Alias) or is_named_col or name:
                select_names.add(name)
                lower = name.lower()
                select_names_lower[lower] = select_names_lower.get(lower, 0) + 1

    def has_nondet_reference(self, referenced_lower: set[str]) -> bool:
        nondet_aliases = self.nondet_aliases
        projs_by_lower = self.projs_by_lower
        for ref in referenced_lower:
            cached = nondet_aliases.get(ref)
            if cached is None:
                projs = projs_by_lower.get(ref)
                cached = bool(projs and any(p.find(*exp.NONDETERMINISTIC_FUNCTIONS) for p in projs))
                nondet_aliases[ref] = cached
            if cached:
                return True
        return False

    def columns_resolvable(
        self, source: exp.Table | Scope | None, table: str, columns: list[exp.Column]
    ) -> bool:
        if self.invalid_star:
            return False
        star_tables = self.star_tables
        if star_tables and (len(star_tables) > 1 or table not in star_tables):
            return False

        single_matching_source = (
            isinstance(source, Scope)
            and len(source.selected_sources) == 1
            and table in source.selected_sources
        )
        has_star = self.has_star
        select_names = self.select_names
        select_names_lower = self.select_names_lower

        for col in columns:
            if col.table != table:
                continue
            lower_name = col.name.lower()
            count = select_names_lower.get(lower_name, 0)
            if has_star and count:
                return False
            if count == 1 and col.name in select_names:
                continue
            if count or not single_matching_source:
                return False

        return True

    def check_scalar_aggregate(self) -> bool:
        cached = self.is_scalar_agg
        if cached is None:
            cached = _is_scalar_aggregate(self.select)
            self.is_scalar_agg = cached
        return cached


def _get_select_info(
    select: exp.Select, select_cache: dict[int, _SelectPushdownInfo] | None
) -> _SelectPushdownInfo:
    if select_cache is None:
        return _SelectPushdownInfo(select)
    sid = id(select)
    info = select_cache.get(sid)
    if info is None:
        info = _SelectPushdownInfo(select)
        select_cache[sid] = info
    return info


def _build_join_groups(joins: list[exp.Join]) -> _JoinGroups:
    comma_joins: set[int] = set()
    locked_comma_joins: set[int] = set()
    group_by_position: dict[int, int] = {-1: 0}
    locked_group_by_position: dict[int, int] = {-1: 0}
    group = 0
    locked_group = 0

    for i, join in enumerate(joins):
        if is_comma_join(join):
            comma_joins.add(i)
            group += 1
            if comma_join_has_tighter_follower(join):
                locked_comma_joins.add(i)
                locked_group += 1
        group_by_position[i] = group
        locked_group_by_position[i] = locked_group

    return _JoinGroups(
        comma_joins=frozenset(comma_joins),
        locked_comma_joins=frozenset(locked_comma_joins),
        group_by_position=group_by_position,
        locked_group_by_position=locked_group_by_position,
    )


def _can_push_to_join(
    name: str,
    predicate_tables: set[str],
    source_positions: Mapping[str, int],
    join_groups: _JoinGroups | None = None,
) -> bool:
    this_index = source_positions[name]
    if not all(
        table in source_positions and source_positions[table] < this_index
        for table in predicate_tables
    ):
        return False

    if join_groups is None:
        return True

    if this_index in join_groups.locked_comma_joins:
        return False

    groups = (
        join_groups.locked_group_by_position
        if this_index in join_groups.comma_joins
        else join_groups.group_by_position
    )
    this_group = groups[this_index]
    return all(groups[source_positions[table]] == this_group for table in predicate_tables)


WRAPPER_MODIFIER_KEYS = (
    "pivots",
    "sample",
    "joins",
    "laterals",
    "ordinality",
    "changes",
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


TEMPORAL_PREDICATE_NODES = (
    exp.Interval,
    exp.IntervalOp,
    exp.DateTrunc,
    exp.TimestampTrunc,
    exp.TsOrDsToDate,
    exp.AtTimeZone,
)


def _has_temporal_expression(condition: exp.Expr) -> bool:
    return any(
        isinstance(node, TEMPORAL_PREDICATE_NODES)
        or (isinstance(node, exp.Cast) and node.to.is_type(*exp.DataType.TEMPORAL_TYPES))
        for node in condition.walk()
    )


def pushdown_predicates(
    expression: E,
    dialect: DialectType = None,
    schema: dict[str, object] | Schema | None = None,
) -> E:
    """
    Rewrite sqlglot AST to pushdown predicates in FROMS and JOINS

    Example:
        >>> import sqlglot
        >>> sql = "SELECT y.a AS a FROM (SELECT x.a AS a FROM x AS x) AS y WHERE y.a = 1"
        >>> expression = sqlglot.parse_one(sql)
        >>> pushdown_predicates(expression).sql()
        'SELECT y.a AS a FROM (SELECT x.a AS a FROM x AS x WHERE x.a = 1) AS y WHERE TRUE'

    Args:
        expression (sqlglot.Expr): expression to optimize
        dialect: target dialect
        schema: database schema for type-aware predicate simplification
    Returns:
        sqlglot.Expr: optimized expression
    """
    from sqlglot.dialects.athena import Athena
    from sqlglot.dialects.presto import Presto

    root = build_scope(expression)

    dialect = Dialect.get_or_raise(dialect)
    unnest_requires_cross_join = isinstance(dialect, (Athena, Presto))
    annotated = False

    def maybe_annotate(condition: exp.Expr | None) -> None:
        nonlocal annotated
        if not annotated and condition and _has_temporal_expression(condition):
            annotate_types(expression, schema=schema, dialect=dialect, overwrite_types=False)
            annotated = True

    if root:
        scope_ref_count = root.ref_count()
        select_cache: dict[int, _SelectPushdownInfo] = {}

        for scope in reversed(list(root.traverse())):
            select = scope.expression
            where: exp.Expr | None = select.args.get("where")
            joins: list[exp.Join] = select.args.get("joins") or []

            # Filtering join inputs can change which rows these joins pair or select.
            if any(
                join.method in ("ASOF", "POSITIONAL")
                or join.kind in ("ASOF", "ANY", "PASTE", "ARRAY")
                or join.args.get("nearest")
                for join in scope.joins
            ):
                continue

            if where:
                selected_sources: Sources = scope.selected_sources
                source_positions: dict[str, int] = {}

                # A RIGHT or FULL join null-extends everything joined before it, and an outer WHERE filter
                # removes those rows, so a source can only be pushed into if no such join comes after it.
                last_null_extending = max(
                    (i for i, join in enumerate(joins) if join.side in ("RIGHT", "FULL")),
                    default=-1,
                )

                # Presto, trino and athena don't support inner joins where the RHS is an UNNEST expression
                pushdown_allowed = True
                reachable: dict[str, tuple[exp.Selectable, exp.Table | Scope]] = {}
                for k, (node, source) in selected_sources.items():
                    parent = node.find_ancestor(exp.Join, exp.From)
                    if isinstance(parent, exp.Join):
                        if isinstance(node, exp.Unnest) and unnest_requires_cross_join:
                            pushdown_allowed = False
                            break
                        position = parent.index if parent.parent is select else None
                    elif isinstance(parent, exp.From) and parent.parent is select:
                        position = -1
                    else:
                        continue

                    # Only direct joins have a position in this select.
                    if position is None:
                        continue

                    # Keep dependency positions even for sources we cannot safely push filters into.
                    source_positions[k] = position

                    # Sources nested inside a parenthesized join tree (e.g. FROM (x RIGHT JOIN y))
                    # can be null-extended by joins inside that subtree and must not receive outer WHERE filters.
                    in_nested_join = bool(parent.args.get("joins"))
                    cursor: exp.Expr | None = node
                    while not in_nested_join and cursor is not None and cursor is not parent:
                        if cursor is not node or isinstance(cursor, exp.Table):
                            if cursor.args.get("joins"):
                                in_nested_join = True
                                break
                        cursor = cursor.parent

                    if not in_nested_join and position >= last_null_extending:
                        reachable[k] = (node, source)

                selected_sources = reachable

                if pushdown_allowed:
                    join_groups = _build_join_groups(joins)
                    maybe_annotate(where.this)
                    pushdown(
                        where.this,
                        selected_sources,
                        scope_ref_count,
                        dialect,
                        source_positions,
                        join_groups=join_groups,
                        select_cache=select_cache,
                    )

            # joins should only pushdown into itself, not to other joins
            # so we limit the selected sources to only itself
            for join in joins:
                name = join.alias_or_name

                if (
                    join.side in ("RIGHT", "FULL")
                    or join.is_semi_or_anti_join
                    or join.kind == "ARRAY"
                    or join.method == "NATURAL"
                    or join.args.get("using")
                    or join.args.get("pivots")
                    or isinstance(join.this, exp.Lateral)
                ):
                    continue

                if name in scope.selected_sources:
                    on = join.args.get("on")
                    maybe_annotate(on)
                    pushdown(
                        on,
                        {name: scope.selected_sources[name]},
                        scope_ref_count,
                        dialect,
                        select_cache=select_cache,
                    )

    return expression


def pushdown(
    condition: exp.Expr | None,
    sources: Sources,
    scope_ref_count: Mapping[int, int],
    dialect: DialectType,
    source_positions: Mapping[str, int] | None = None,
    join_groups: _JoinGroups | None = None,
    select_cache: dict[int, _SelectPushdownInfo] | None = None,
) -> None:
    if not condition:
        return

    condition = condition.replace(simplify(condition, dialect=dialect))
    cnf_like = normalized(condition) or not normalized(condition, dnf=True)

    predicates = list(
        condition.flatten()
        if isinstance(condition, exp.And if cnf_like else exp.Or)
        else [condition]
    )

    if cnf_like:
        pushdown_cnf(
            predicates,
            sources,
            scope_ref_count,
            source_positions=source_positions,
            join_groups=join_groups,
            dialect=dialect,
            select_cache=select_cache,
        )
    else:
        pushdown_dnf(
            predicates,
            sources,
            scope_ref_count,
            source_positions=source_positions,
            join_groups=join_groups,
            dialect=dialect,
            select_cache=select_cache,
        )


def pushdown_cnf(
    predicates: Iterable[exp.Expr],
    sources: Sources,
    scope_ref_count: Mapping[int, int],
    source_positions: Mapping[str, int] | None = None,
    join_groups: _JoinGroups | None = None,
    dialect: DialectType = None,
    select_cache: dict[int, _SelectPushdownInfo] | None = None,
) -> None:
    """
    If the predicates are in CNF like form, we can simply replace each block in the parent.
    """
    if select_cache is None:
        select_cache = {}
    for predicate in predicates:
        nodes, tables = _nodes_and_tables_for_predicate(
            predicate, sources, scope_ref_count, dialect=dialect, select_cache=select_cache
        )
        for name, node in nodes.items():
            if isinstance(node, exp.Join):
                predicate_tables = tables - {name} if name in tables else tables

                if source_positions is not None and _can_push_to_join(
                    name, predicate_tables, source_positions, join_groups
                ):
                    predicate.replace(exp.true())
                    node.on(predicate, copy=False)
                    break
            if isinstance(node, exp.Select):
                info = _get_select_info(node, select_cache)
                predicate.replace(exp.true())
                inner_predicate = replace_aliases(node, predicate, table=name, aliases=info.aliases)
                if info.check_scalar_aggregate():
                    node.having(inner_predicate, copy=False)
                else:
                    node.where(inner_predicate, copy=False)


def pushdown_dnf(
    predicates: Iterable[exp.Expr],
    sources: Sources,
    scope_ref_count: Mapping[int, int],
    source_positions: Mapping[str, int] | None = None,
    join_groups: _JoinGroups | None = None,
    dialect: DialectType = None,
    select_cache: dict[int, _SelectPushdownInfo] | None = None,
) -> None:
    """
    If the predicates are in DNF form, we can only push down conditions that are in all blocks.
    Additionally, we can't remove predicates from their original form.
    """
    if select_cache is None:
        select_cache = {}
    # find all the tables that can be pushdown too
    # these are tables that are referenced in all blocks of a DNF
    # (a.x AND b.x) OR (a.y AND c.y)
    # only table a can be push down
    pushdown_tables: set[str] = set()

    for i, predicate in enumerate(predicates):
        tables = _predicate_table_names(predicate, dialect=dialect)
        if i == 0:
            pushdown_tables = tables
        else:
            pushdown_tables &= tables

        if not pushdown_tables:
            break

    conditions: dict[str, exp.Expr] = {}

    # pushdown all predicates to their respective nodes
    for table in sorted(pushdown_tables):
        table_node: exp.Expr | None = None
        incomplete = False

        for predicate in predicates:
            nodes = nodes_for_predicate(
                predicate,
                sources,
                scope_ref_count,
                allow_uncorrelated_scalar_subquery=False,
                dialect=dialect,
                select_cache=select_cache,
            )

            if table not in nodes:
                # An arm that can't be pushed would leave an incomplete OR, so skip this table
                incomplete = True
                break

            table_node = nodes[table]
            conditions[table] = (
                exp.or_(conditions[table], predicate) if table in conditions else predicate
            )

        if incomplete:
            conditions.pop(table, None)
            continue

        predicate = conditions[table]

        if isinstance(table_node, exp.Join):
            if source_positions is not None:
                predicate_tables = _predicate_table_names(predicate, table, dialect=dialect)
                if not _can_push_to_join(table, predicate_tables, source_positions, join_groups):
                    continue
            table_node.on(predicate, copy=False)
        elif isinstance(table_node, exp.Select):
            info = _get_select_info(table_node, select_cache)
            inner_predicate = replace_aliases(
                table_node, predicate, table=table, aliases=info.aliases
            )
            if info.check_scalar_aggregate():
                table_node.having(inner_predicate, copy=False)
            else:
                table_node.where(inner_predicate, copy=False)


def _subquery_external_refs(
    scope: Scope, dialect: DialectType = None
) -> tuple[list[exp.Column], set[str], bool]:
    implicit_lateral = is_implicit_lateral_dialect(dialect)
    ext_columns: list[exp.Column] = []
    ext_table_cols: set[str] = set()
    has_unqualified_external = False
    stack: list[tuple[Scope, frozenset[str]]] = [(scope, frozenset())]
    while stack:
        cur, bound = stack.pop()
        semi_anti = cur.semi_or_anti_join_tables
        local = bound | {name for name, _ in cur.references if name not in semi_anti}
        if cur is not scope and cur.is_udtf:
            parent_semi_anti = cur.parent.semi_or_anti_join_tables if cur.parent else ()
            local |= {name for name in cur.lateral_sources if name not in parent_semi_anti}
        col_index = cur.column_index
        for col in cur.columns:
            if id(col) not in col_index:
                continue
            table = col.table
            if table:
                if table not in local and (
                    table not in semi_anti or table != enclosing_semi_join(col, cur)
                ):
                    ext_columns.append(col)
            else:
                has_unqualified_external = True
        if not has_unqualified_external and (
            unqualified_having_or_qualify_columns(cur) or unqualified_tvf_columns(cur)
        ):
            has_unqualified_external = True
        for tc in cur.table_columns:
            if tc.name not in local and (
                tc.name not in semi_anti or tc.name != enclosing_semi_join(tc, cur)
            ):
                ext_table_cols.add(tc.name)
        for _, reference in cur.references:
            unwrapped = reference.unnest()
            if isinstance(unwrapped, exp.Values):
                for node in find_all_in_scope(
                    unwrapped, exp.Column, exp.TableColumn, *exp.UNWRAPPED_QUERIES
                ):
                    if isinstance(node, exp.Column):
                        if node.table:
                            if node.table not in bound:
                                ext_columns.append(node)
                        else:
                            has_unqualified_external = True
                    elif isinstance(node, exp.TableColumn):
                        if node.name not in bound:
                            ext_table_cols.add(node.name)
                    elif nested_scope := build_scope(node):
                        stack.append((nested_scope, bound))
        if isinstance(cur.expression, exp.SetOperation):
            branch_exprs = {id(child.expression) for child in cur.set_operation_scopes}
            for subq in cur.subqueries:
                subq_expr = subq.unnest()
                if id(subq_expr) not in branch_exprs and (nested_scope := build_scope(subq_expr)):
                    stack.append((nested_scope, bound))
        for child in cur.subquery_scopes:
            child_bound = local
            if semi_anti and (sj := enclosing_semi_join(child.expression, cur)):
                child_bound = local | {sj}
            stack.append((child, child_bound))
        for child in cur.derived_table_scopes:
            child_bound = (
                bound | {name for name in child._preceding_sources if name not in semi_anti}
                if implicit_lateral
                else bound
            )
            stack.append((child, child_bound))
        for child in itertools.chain(
            cur.cte_scopes,
            cur.udtf_scopes,
            cur.set_operation_scopes,
        ):
            stack.append((child, bound))
    return ext_columns, ext_table_cols, has_unqualified_external


def _is_pushable_join_subquery(predicate: exp.Expr, subqueries: list[exp.Expr]) -> bool:
    if (
        not isinstance(predicate, (exp.GT, exp.GTE, exp.LT, exp.LTE))
        or len(subqueries) != 1
        or not isinstance(subqueries[0], exp.Select)
    ):
        return False
    left, right = predicate.this, predicate.expression
    return (
        isinstance(left, exp.Column)
        and isinstance(right, exp.Subquery)
        and right.this is subqueries[0]
    ) or (
        isinstance(right, exp.Column)
        and isinstance(left, exp.Subquery)
        and left.this is subqueries[0]
    )


def _predicate_columns(
    predicate: exp.Expr, dialect: DialectType = None
) -> tuple[list[exp.Column], set[str], list[exp.Expr], bool]:
    columns: list[exp.Column] = []
    table_columns: set[str] = set()
    subqueries: list[exp.Expr] = []
    for node in find_all_in_scope(
        predicate, exp.Column, exp.TableColumn, *exp.UNWRAPPED_QUERIES, exp.Values
    ):
        if isinstance(node, exp.Column):
            columns.append(node)
        elif isinstance(node, exp.TableColumn):
            table_columns.add(node.name)
        else:
            subqueries.append(node)
    has_correlated_subquery = False
    for subquery in subqueries:
        if isinstance(subquery, exp.Values):
            for node in find_all_in_scope(subquery, exp.Column, exp.TableColumn):
                has_correlated_subquery = True
                if isinstance(node, exp.Column):
                    columns.append(node)
                else:
                    table_columns.add(node.name)
            continue
        subquery_scope = build_scope(subquery)
        if subquery_scope:
            ext_cols, ext_table_cols, has_unqual_ext = _subquery_external_refs(
                subquery_scope, dialect=dialect
            )
            if ext_cols or ext_table_cols or has_unqual_ext:
                has_correlated_subquery = True
                columns.extend(ext_cols)
                table_columns.update(ext_table_cols)
    return columns, table_columns, subqueries, has_correlated_subquery


def _predicate_table_names(
    predicate: exp.Expr, exclude: str = "", dialect: DialectType = None
) -> set[str]:
    columns, table_columns, _, _ = _predicate_columns(predicate, dialect=dialect)
    tables = {c.table for c in columns if c.table} | table_columns
    tables.discard(exclude)
    return tables


def _has_blocking_order(expr: exp.Expr) -> bool:
    order = expr.args.get("order")
    return bool(
        order
        and find_in_scope(
            order, exp.WithFill, exp.Window, exp.AggFunc, *exp.SET_RETURNING_FUNCTIONS
        )
    )


def _has_wrapper_modifiers(node: exp.Expr, target: exp.Expr) -> bool:
    parent = target.parent
    while isinstance(parent, exp.Subquery):
        if any(parent.args.get(key) for key in WRAPPER_MODIFIER_KEYS) or _has_blocking_order(
            parent
        ):
            return True
        parent = parent.parent
    if isinstance(node, exp.Subquery):
        while isinstance(node, exp.Subquery):
            if any(node.args.get(key) for key in WRAPPER_MODIFIER_KEYS) or _has_blocking_order(
                node
            ):
                return True
            if node is target:
                break
            node = node.this
        return False
    return bool(
        any(
            node.args.get(key)
            for key in ("pivots", "sample", "joins", "laterals", "ordinality", "changes")
        )
    )


def _has_wrapper_alias_columns(node: exp.Expr | None, target: exp.Expr) -> bool:
    if isinstance(node, exp.Subquery):
        while isinstance(node, exp.Subquery):
            if node.alias_column_names:
                return True
            if node is target:
                break
            node = node.this
        return False
    return isinstance(node, exp.Table) and bool(node.alias_column_names)


def nodes_for_predicate(
    predicate: exp.Expr,
    sources: Sources,
    scope_ref_count: Mapping[int, int],
    allow_uncorrelated_scalar_subquery: bool = True,
    dialect: DialectType = None,
    select_cache: dict[int, _SelectPushdownInfo] | None = None,
) -> dict[str, exp.Expr]:
    return _nodes_and_tables_for_predicate(
        predicate,
        sources,
        scope_ref_count,
        allow_uncorrelated_scalar_subquery=allow_uncorrelated_scalar_subquery,
        dialect=dialect,
        select_cache=select_cache,
    )[0]


def _nodes_and_tables_for_predicate(
    predicate: exp.Expr,
    sources: Sources,
    scope_ref_count: Mapping[int, int],
    allow_uncorrelated_scalar_subquery: bool = True,
    dialect: DialectType = None,
    select_cache: dict[int, _SelectPushdownInfo] | None = None,
) -> tuple[dict[str, exp.Expr], set[str]]:
    if predicate.find(*exp.NONDETERMINISTIC_FUNCTIONS):
        return {}, set()
    nodes: dict[str, exp.Expr] = {}
    if has_unqualified_column(predicate):
        return {}, set()
    columns, table_columns, subqueries, has_correlated_subquery = _predicate_columns(
        predicate, dialect=dialect
    )
    has_subquery = bool(subqueries)
    tables = {c.table for c in columns if c.table} | table_columns
    where_condition = isinstance(predicate.find_ancestor(exp.Join, exp.Where), exp.Where)

    for table in sorted(tables):
        node: exp.Expr | None
        node, source = sources.get(table) or (None, None)
        wrapper_node: exp.Expr | None = None

        # if the predicate is in a where statement we can try to push it down
        # we want to find the root join or from statement
        if node and where_condition:
            node = node.find_ancestor(exp.Join, exp.From)

        # a node can reference a CTE which should be pushed down

        if isinstance(node, exp.From) and not isinstance(source, exp.Table) and source is not None:
            parent = source.parent
            if parent is None:
                raise ValueError("Source node has no parent")
            with_: exp.With | None = parent.expression.args.get("with_")
            if with_ and with_.recursive:
                return {}, tables
            wrapper_node = node.this
            if _has_wrapper_modifiers(wrapper_node, source.expression):
                return {}, tables
            node = source.expression

        if isinstance(node, exp.Join):
            if node.side:
                # A right join preserves its own source, so a WHERE predicate on it can only be
                # pushed into that source, never into the match-only ON clause.
                pushable_source = (
                    source if node.side == "RIGHT" and not isinstance(source, exp.Table) else None
                )
                if (
                    not pushable_source
                    or node.args.get("pivots")
                    or _has_wrapper_modifiers(node.this, pushable_source.expression)
                ):
                    return {}, tables

                wrapper_node = node.this
                node = pushable_source.expression
            elif is_comma_join(node) and comma_join_has_tighter_follower(node):
                continue
            elif (
                node.args.get("using")
                or node.args.get("pivots")
                or node.method == "NATURAL"
                or node.kind == "ARRAY"
                or node.is_semi_or_anti_join
                or isinstance(node.this, exp.Lateral)
                or (
                    has_subquery
                    and (
                        not allow_uncorrelated_scalar_subquery
                        or has_correlated_subquery
                        or not _is_pushable_join_subquery(predicate, subqueries)
                    )
                )
            ):
                return {}, tables
            else:
                nodes[table] = node

        if isinstance(node, exp.Select) and len(tables) == 1 and table not in table_columns:
            if not where_condition and isinstance(node.parent, exp.Subquery):
                wrapper_node = node.parent
                while isinstance(wrapper_node.parent, exp.Subquery):
                    wrapper_node = wrapper_node.parent
                if _has_wrapper_modifiers(wrapper_node, node) or (
                    isinstance(wrapper_node.parent, exp.Join)
                    and wrapper_node.parent.args.get("pivots")
                ):
                    return {}, tables

            # we can't push down predicates to select statements if they are referenced in
            # multiple places.
            if (
                not has_subquery
                and scope_ref_count[id(source)] < 2
                and not (isinstance(source, Scope) and is_materialized_cte(source))
                and not (
                    (isinstance(source, Scope) and bool(source.outer_columns))
                    or _has_wrapper_alias_columns(wrapper_node, node)
                )
            ):
                info = _get_select_info(node, select_cache)
                if (
                    info.can_push_static
                    and info.columns_resolvable(source, table, columns)
                    and not info.has_nondet_reference(
                        {c.name.lower() for c in columns if c.table == table}
                    )
                ):
                    nodes[table] = node
    return nodes, tables


def _is_scalar_aggregate(select: exp.Select) -> bool:
    if select.args.get("having"):
        return True

    windows = select.args.get("windows")
    order = select.args.get("order")
    return any(projection_has_aggregate(s, windows) for s in select.selects) or (
        order is not None and projection_has_aggregate(order, windows)
    )


OPERATOR_EXPRESSIONS = (exp.Binary, exp.Unary, exp.Predicate, exp.AtTimeZone, exp.FromTimeZone)


def replace_aliases(
    source: exp.Select,
    predicate: exp.Expr,
    table: str | None = None,
    aliases: Mapping[str, exp.Expr] | None = None,
) -> exp.Expr:
    if aliases is None:
        built_aliases: dict[str, exp.Expr] = {}
        for select in source.selects:
            if select.is_star:
                continue
            if isinstance(select, exp.Alias):
                built_aliases[select.alias] = select.this
            elif select.name:
                built_aliases[select.name] = select
        aliases = built_aliases

    predicate = predicate.copy()
    for column in list(find_all_in_scope(predicate, exp.Column)):
        if (table is None or column.table == table) and column.name in aliases:
            replaced = aliases[column.name].copy()
            parent = column.parent
            if isinstance(replaced, OPERATOR_EXPRESSIONS) and (
                isinstance(parent, OPERATOR_EXPRESSIONS)
                or (isinstance(parent, exp.Bracket) and column.arg_key == "this")
            ):
                replaced = exp.paren(replaced, copy=False)
            if column is predicate:
                return replaced
            column.replace(replaced)

    return predicate
