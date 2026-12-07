from __future__ import annotations

import typing as t

from collections import Counter, defaultdict
from itertools import chain

from sqlglot import expressions as exp
from sqlglot.helper import find_new_name, seq_get
from sqlglot.optimizer.helpers import (
    enclosing_semi_join,
    external_table_column_names,
    is_comma_join,
    is_implicit_group_by_all,
    is_materialized_cte,
    is_positional_literal,
    is_positional_ordinal_slot,
    projection_has_aggregate,
    unqualified_having_or_qualify_columns,
    unqualified_tvf_columns,
)
from sqlglot.optimizer.scope import (
    Scope,
    find_all_in_scope,
    find_in_scope,
    traverse_scope,
)

if t.TYPE_CHECKING:
    from sqlglot._typing import E

    FromOrJoin = t.Union[exp.From, exp.Join]

ORDER_SENSITIVE_AGG_FUNCS = (
    exp.AIAgg,
    exp.AISummarizeAgg,
    exp.AnonymousAggFunc,
    exp.AnyValue,
    exp.ArgMax,
    exp.ArgMin,
    exp.ArrayAgg,
    exp.ArrayConcatAgg,
    exp.ArrayUnionAgg,
    exp.ArrayUniqueAgg,
    exp.CombinedAggFunc,
    exp.CombinedParameterizedAgg,
    exp.First,
    exp.FirstValue,
    exp.GroupConcat,
    exp.JSONArrayAgg,
    exp.JSONBObjectAgg,
    exp.JSONObjectAgg,
    exp.Last,
    exp.LastValue,
    exp.Mode,
    exp.NthValue,
    exp.ObjectAgg,
    exp.ParameterizedAgg,
)


class CopyBudget:
    """
    Merging copies an inner projection into every outer reference to it, so chained merges of
    repeatedly referenced projections can grow the AST exponentially. The number of copied nodes
    is capped per statement, relative to its size, and merges that would exceed the cap are skipped.
    """

    MAX_COPY_FACTOR = 8
    """Smallest factor that changed no ordinary query among 1,121 real-world queries"""

    MIN_COPY_BUDGET = 1000
    """Spares small statements"""

    def __init__(
        self,
        expression: exp.Expr,
        max_copy_factor: int | None = MAX_COPY_FACTOR,
        min_copy_budget: int = MIN_COPY_BUDGET,
    ) -> None:
        self.expression = expression
        self.max_copy_factor = max_copy_factor
        self.min_copy_budget = min_copy_budget
        self.remaining: int | None = None

    def consume(
        self,
        outer_scope: Scope,
        inner_scope: Scope,
        alias: str,
        source: exp.Selectable | None = None,
    ) -> bool:
        """Charges the copies needed to merge `inner_scope` into `outer_scope`, if they fit."""
        if self.max_copy_factor is None:
            return True

        if self.remaining is None:
            # Sized on first use, which precedes any merge, so statements with nothing to merge skip it
            size = sum(1 for _ in self.expression.walk())
            self.remaining = max(self.max_copy_factor * size, self.min_copy_budget)

        references = Counter(c.name for c in _source_columns_for_alias(outer_scope, alias))
        inner_select = inner_scope.expression
        exposed_names = _exposed_projection_names(inner_scope, source)
        inner_order = inner_select.args.get("order")
        order_copies: Counter[int] = Counter()
        if inner_order and _should_merge_order(outer_scope):
            preserved = _outer_preserved_aliases(
                t.cast(exp.Select, outer_scope.expression),
                alias,
                t.cast(exp.Select, inner_select),
                exposed_names,
            )
            inner_by_name = {
                s.alias_or_name: idx
                for idx, s in enumerate(inner_select.expressions)
                if s.alias_or_name
            }
            for ordered in inner_order.expressions:
                if isinstance(ordered.this, exp.Literal) and ordered.this.is_int:
                    pos = int(ordered.this.to_py())
                    if 1 <= pos <= len(inner_select.expressions):
                        order_copies[pos - 1] += 1
            for col in find_all_in_scope(inner_order, exp.Column):
                if not col.table and col.name not in preserved and col.name in inner_by_name:
                    order_copies[inner_by_name[col.name]] += 1

        copies = 0
        for idx, (exposed_name, projection) in enumerate(
            zip(exposed_names, inner_select.expressions)
        ):
            # The last outer reference receives the projection itself rather than a copy,
            # while every _prepare_order substitution copies the projection.
            ref_count = references.get(exposed_name, 0) if exposed_name is not None else 0
            count = max(ref_count - 1, 0) + order_copies.get(idx, 0)
            if count > 0:
                for _ in projection.unalias().walk():
                    copies += count
                    if copies > self.remaining:
                        return False

        self.remaining -= copies
        return True


def merge_subqueries(
    expression: E,
    leave_tables_isolated: bool = False,
    max_copy_factor: int | None = CopyBudget.MAX_COPY_FACTOR,
    min_copy_budget: int = CopyBudget.MIN_COPY_BUDGET,
) -> E:
    """
    Rewrite sqlglot AST to merge derived tables into the outer query.

    This also merges CTEs if they are selected from only once.

    Example:
        >>> import sqlglot
        >>> expression = sqlglot.parse_one("SELECT a FROM (SELECT x.a FROM x) CROSS JOIN y")
        >>> merge_subqueries(expression).sql()
        'SELECT x.a FROM x CROSS JOIN y'

    If `leave_tables_isolated` is True, this will not merge inner queries into outer
    queries if it would result in multiple table selects in a single query:
        >>> expression = sqlglot.parse_one("SELECT a FROM (SELECT x.a FROM x) CROSS JOIN y")
        >>> merge_subqueries(expression, leave_tables_isolated=True).sql()
        'SELECT a FROM (SELECT x.a FROM x) CROSS JOIN y'

    Inspired by https://dev.mysql.com/doc/refman/8.0/en/derived-table-optimization.html

    Args:
        expression (sqlglot.Expr): expression to optimize
        leave_tables_isolated (bool):
        max_copy_factor: see `CopyBudget.MAX_COPY_FACTOR`; `None` disables the copy budget.
        min_copy_budget: see `CopyBudget.MIN_COPY_BUDGET`.
    Returns:
        sqlglot.Expr: optimized expression
    """
    # Shared across both passes so the scope tree is only built once, as long as merge_ctes
    # doesn't mutate the AST; if it does, the scopes it was given are no longer valid, so the
    # scope tree needs to be rebuilt before merge_derived_tables runs.
    scopes = traverse_scope(expression)

    copy_budget = CopyBudget(
        expression, max_copy_factor=max_copy_factor, min_copy_budget=min_copy_budget
    )
    expression, merged_ctes = merge_ctes(
        expression, leave_tables_isolated, scopes=scopes, copy_budget=copy_budget
    )

    if merged_ctes:
        scopes = traverse_scope(expression)

    expression = merge_derived_tables(
        expression, leave_tables_isolated, scopes=scopes, copy_budget=copy_budget
    )
    return expression


# If a derived table has these Select args, it can't be merged
UNMERGABLE_ARGS = set(exp.Select.arg_types) - {
    "expressions",
    "from_",
    "joins",
    "where",
    "order",
    "hint",
}


# Projections in the outer query that are instances of these types can be replaced
# without getting wrapped in parentheses, because the precedence won't be altered.
SAFE_TO_REPLACE_UNWRAPPED = (
    exp.Column,
    exp.Func,
    exp.Paren,
)


# These Binary subclasses are opaque to the NULL-propagation check. This is a
# conservative list, not a claim that every instance returns a non-NULL value.
NULL_PROPAGATION_EXCEPTIONS = (
    exp.Func,  # Binary functions include AND/OR, which need not propagate NULL.
    exp.Is,  # IS NULL/TRUE/FALSE return booleans for NULL inputs.
    exp.NullSafeEQ,
    exp.NullSafeNEQ,
    exp.Match,  # MATCH can invoke a user-defined function, e.g., in SQLite.
    exp.DPipe,  # Concatenation ignores NULL operands in some dialects.
    exp.NestedJSONSelect,  # Dialect-specific JSON field access.
    exp.Operator,  # User-defined operators have unknown NULL behavior.
    exp.PropertyEQ,  # Named field syntax: name := value.
    exp.Kwarg,  # Named argument syntax: name => value.
)


def merge_ctes(
    expression: E,
    leave_tables_isolated: bool = False,
    scopes: list[Scope] | None = None,
    copy_budget: CopyBudget | None = None,
) -> tuple[E, bool]:
    copy_budget = copy_budget or CopyBudget(expression)
    scopes = traverse_scope(expression) if scopes is None else scopes
    scope_lookup = {id(scope.expression): scope for scope in scopes}

    # All places where we select from CTEs.
    # We key on the CTE scope so we can detect CTES that are selected from multiple times.
    cte_selections = defaultdict(list)
    for outer_scope in scopes:
        for table, inner_scope in chain(
            outer_scope.selected_sources.values(), outer_scope.table_argument_sources()
        ):
            if isinstance(inner_scope, Scope) and inner_scope.is_cte:
                cte_selections[id(inner_scope)].append(
                    (
                        outer_scope,
                        inner_scope,
                        table,
                    )
                )
        for name, table in outer_scope.references:
            if name in outer_scope.semi_or_anti_join_tables:
                semi_scope = outer_scope.sources.get(name)
                if isinstance(semi_scope, Scope) and semi_scope.is_cte:
                    cte_selections[id(semi_scope)].append(
                        (
                            outer_scope,
                            semi_scope,
                            table,
                        )
                    )

    merged = False
    singular_cte_selections = [v[0] for k, v in cte_selections.items() if len(v) == 1]
    for outer_scope, inner_scope, table in singular_cte_selections:
        from_or_join = table.find_ancestor(exp.From, exp.Join, exp.TableArgument)
        if not isinstance(from_or_join, (exp.From, exp.Join)):
            continue
        alias = table.alias_or_name
        if _mergeable(
            outer_scope, inner_scope, leave_tables_isolated, from_or_join, table, scope_lookup
        ) and copy_budget.consume(outer_scope, inner_scope, alias, table):
            _rename_inner_sources(outer_scope, inner_scope, alias, scope_lookup)
            merged_order = _prepare_order(outer_scope, inner_scope, alias, table)
            _merge_from(outer_scope, inner_scope, table, alias)
            _merge_expressions(outer_scope, inner_scope, alias, table, from_or_join)
            if merged_order is not None:
                outer_scope.expression.set("order", merged_order)
            _merge_joins(outer_scope, inner_scope, from_or_join)
            _merge_where(outer_scope, inner_scope, from_or_join)
            _merge_hints(outer_scope, inner_scope)
            _pop_cte(inner_scope)
            outer_scope.clear_cache()
            merged = True
    return expression, merged


def merge_derived_tables(
    expression: E,
    leave_tables_isolated: bool = False,
    scopes: list[Scope] | None = None,
    copy_budget: CopyBudget | None = None,
) -> E:
    copy_budget = copy_budget or CopyBudget(expression)
    scopes = traverse_scope(expression) if scopes is None else scopes
    scope_lookup = {id(scope.expression): scope for scope in scopes}

    for outer_scope in scopes:
        for subquery in outer_scope.derived_tables:
            from_or_join = subquery.find_ancestor(exp.From, exp.Join)
            if not isinstance(from_or_join, (exp.From, exp.Join)):
                continue
            alias = subquery.alias_or_name
            inner_scope = outer_scope.sources[alias]
            if not isinstance(inner_scope, Scope):
                continue
            if _mergeable(
                outer_scope,
                inner_scope,
                leave_tables_isolated,
                from_or_join,
                subquery,
                scope_lookup,
            ) and copy_budget.consume(outer_scope, inner_scope, alias, subquery):
                _rename_inner_sources(outer_scope, inner_scope, alias, scope_lookup)
                merged_order = _prepare_order(outer_scope, inner_scope, alias, subquery)
                _merge_from(outer_scope, inner_scope, subquery, alias)
                _merge_expressions(outer_scope, inner_scope, alias, subquery, from_or_join)
                if merged_order is not None:
                    outer_scope.expression.set("order", merged_order)
                _merge_joins(outer_scope, inner_scope, from_or_join)
                _merge_where(outer_scope, inner_scope, from_or_join)
                _merge_hints(outer_scope, inner_scope)
                outer_scope.clear_cache()

    return expression


def _mergeable(
    outer_scope: Scope,
    inner_scope: Scope,
    leave_tables_isolated: bool,
    from_or_join: FromOrJoin,
    source: exp.Selectable,
    scope_lookup: dict[int, Scope],
) -> bool:
    """
    Return True if `inner_select` can be merged into outer query.
    """
    inner_select = inner_scope.expression.unnest()
    outer = outer_scope.expression
    outer_args = outer.args
    inner_name = source.alias_or_name

    def _constant_projection_empties_group_by_all(column_free_aliases: set[str]) -> bool:
        """
        GROUP BY ALL infers its keys from the SELECT list, but engines (e.g. DuckDB) drop any
        column-free SELECT item from that inferred set, unlike a column reference to the same
        constant. Only unsafe if inlining would empty out every remaining key; a constant key
        beside a real column key is harmless.
        """
        if not column_free_aliases or not is_implicit_group_by_all(t.cast(exp.Select, outer)):
            return False

        windows = outer_args.get("windows")
        for s in t.cast(exp.Select, outer).selects:
            if projection_has_aggregate(s, windows):
                continue
            if any(
                column.table != inner_name or column.name not in column_free_aliases
                for column in find_all_in_scope(s, exp.Column)
            ):
                return False

        return True

    def _window_projection_blocks_merge(window_aliases: set[str]) -> bool:
        """A window function's result depends on the full row set it sees, so merging the
        subquery into the outer query is unsafe when:
          - the outer query filters, joins, groups, aggregates, samples, or expands rows,
            which changes the row set seen by the window function, or
          - a window column is referenced in a clause/context where inlining a window is
            invalid or changes semantics (GROUP BY, ORDER BY, HAVING, QUALIFY, DISTINCT ON,
            aggregate, window, lambda, or nested subquery).
        """
        if not window_aliases:
            return False

        if any(
            outer_args.get(arg)
            for arg in (
                "where",
                "joins",
                "laterals",
                "sample",
                "prewhere",
                "connect",
                "match",
                "group",
                "having",
            )
        ) or any(
            projection_has_aggregate(s) or find_in_scope(s, *exp.SET_RETURNING_FUNCTIONS)
            for s in t.cast(exp.Select, outer).selects
        ):
            return True

        return any(
            column.name in window_aliases
            and column.find_ancestor(
                exp.Group,
                exp.Order,
                exp.Having,
                exp.Qualify,
                exp.Distinct,
                exp.AggFunc,
                exp.Window,
                exp.Lambda,
                exp.Select,
            )
            is not outer
            for column in _source_columns_for_alias(outer_scope, inner_name)
        )

    def _positional_literal_unmergeable(positional_literal_aliases: set[str]) -> bool:
        """
        A literal projection can't be inlined directly into a positional ORDER BY, DISTINCT ON,
        or GROUP BY slot. A top-level outer GROUP BY item can merge as the ordinal of the outer
        projection that selects it; any other positional reference (ORDER BY, DISTINCT ON,
        ROLLUP / CUBE / GROUPING SETS, tuples, unary/COLLATE wrappers, or a correlated
        subquery's GROUP BY) blocks the merge.
        """
        if not positional_literal_aliases:
            return False

        outer_group = outer_args.get("group")
        top_level_ids = {id(e.unnest()) for e in outer_group.expressions} if outer_group else set()
        grouped: set[str] = set()

        for col in _source_columns_for_alias(outer_scope, inner_name):
            if col.name not in positional_literal_aliases or not is_positional_ordinal_slot(col):
                continue
            ancestor = col.find_ancestor(exp.Group, exp.Ordered, exp.Distinct, exp.Select)
            if isinstance(ancestor, exp.Group):
                if ancestor is not outer_group or id(col) not in top_level_ids:
                    return True
                grouped.add(col.name)
            else:
                return True

        if not grouped:
            return False

        projected = set()
        for s in t.cast(exp.Select, outer).selects:
            unaliased = s.unalias()
            if isinstance(unaliased, exp.Column) and unaliased.table == inner_name:
                projected.add(unaliased.name)

        return not grouped <= projected

    def _outer_select_joins_on_inner_select_join(projections: dict[str, exp.Expr]) -> bool:
        """
        All columns from the inner select in the ON clause must be from the first FROM table.

        That is, this can be merged:
            SELECT * FROM x JOIN (SELECT y.a AS a FROM y JOIN z) AS q ON x.a = q.a
                                         ^^^           ^
        But this can't:
            SELECT * FROM x JOIN (SELECT z.a AS a FROM y JOIN z) AS q ON x.a = q.a
                                         ^^^                  ^
        """
        if not isinstance(from_or_join, exp.Join):
            return False

        on = from_or_join.args.get("on")
        if not on:
            return False
        selections = [c.name for c in find_all_in_scope(on, exp.Column) if c.table == inner_name]
        inner_from = inner_scope.expression.args.get("from_")
        if not inner_from:
            return False
        inner_from_table = inner_from.alias_or_name
        return any(
            selection not in projections
            or any(
                col.table != inner_from_table for col in projections[selection].find_all(exp.Column)
            )
            for selection in selections
        )

    def _is_recursive() -> bool:
        # Recursive CTEs look like this:
        #     WITH RECURSIVE cte AS (
        #       SELECT * FROM x  <-- inner scope
        #       UNION ALL
        #       SELECT * FROM cte  <-- outer scope
        #     )
        cte = inner_scope.expression.parent
        while isinstance(cte, exp.Subquery):
            cte = cte.parent
        node = outer.parent

        while node:
            if node is cte:
                return True
            node = node.parent
        return False

    def _is_null_propagating(expression: exp.Expr) -> bool:
        """Conservatively check whether the projection is NULL when all inner sources are NULL."""
        stack = [expression]
        while stack:
            node = stack.pop().unalias().unnest()
            if isinstance(node, exp.Null) or (
                isinstance(node, exp.Column) and node.table in inner_scope.selected_sources
            ):
                return True
            if isinstance(node, exp.Dot):
                if isinstance(node.expression, exp.Identifier):
                    stack.append(node.this)
            elif isinstance(node, (exp.Cast, exp.Unary)):
                stack.append(node.this)
            elif isinstance(node, exp.Binary) and not isinstance(node, NULL_PROPAGATION_EXCEPTIONS):
                stack.extend((node.expression, node.this))
        return False

    def _is_null_extended() -> bool:
        node: exp.Expr = source
        joins = node.args.get("joins", [])
        while True:
            if (
                (isinstance(node, exp.Join) and node.side in ("LEFT", "FULL"))
                or (
                    isinstance(node, exp.Lateral)
                    and (node.args.get("cross_apply") is False or bool(node.args.get("outer")))
                )
                or any(j.side in ("RIGHT", "FULL") for j in joins)
            ):
                return True
            if node is outer or not node.parent:
                return False
            # Include later joins and enclosing parenthesized joins that null-extend this source.
            start = node.index + 1 if node.arg_key == "joins" and node.index is not None else 0
            joins = node.parent.args.get("joins", [])[start:]
            node = node.parent

    def _where_blocks_merge() -> bool:
        where = inner_select.args.get("where")
        if not where or not where.this:
            return False

        if isinstance(from_or_join, exp.Join):
            if (
                from_or_join.side
                or from_or_join.is_semi_or_anti_join
                or from_or_join.args.get("using")
                or from_or_join.method
                or from_or_join.kind not in ("", "INNER", "CROSS")
                or from_or_join.args.get("match_condition")
                or isinstance(from_or_join.this, exp.Lateral)
            ):
                return True

            if not _is_null_extended():
                return False

            if (
                not _can_merge_where_into_on(outer, from_or_join)
                or where.find(exp.Query)
                or _has_unqualified_in_scope_column(where.this)
            ):
                return True

            inner_from = inner_select.args.get("from_")
            inner_from_alias = inner_from.alias_or_name if inner_from else ""
            if not inner_from_alias:
                return True

            return not (_in_scope_table_names(where.this) <= {inner_from_alias})

        return _is_null_extended()

    def _outer_join_blocks_merge(projections: dict[str, exp.Expr]) -> bool:
        if not _is_null_extended():
            return False

        referenced = {c.name for c in _source_columns_for_alias(outer_scope, inner_name)}
        return any(
            name in referenced and not _is_null_propagating(projection)
            for name, projection in projections.items()
        )

    def _has_table_column_ref() -> bool:
        if any(tc.name == inner_name for tc in outer_scope.table_columns):
            return True

        stack: list[Scope] = [
            child
            for child in chain(
                outer_scope.derived_table_scopes,
                outer_scope.subquery_scopes,
                outer_scope.udtf_scopes,
                outer_scope.set_operation_scopes,
            )
            if child is not inner_scope
            and child.expression is not inner_scope.expression
            and child.can_be_correlated
        ]
        while stack:
            cur = stack.pop()
            shadows_inner = any(
                name == inner_name and name not in cur.semi_or_anti_join_tables
                for name, _ in cur.references
            )
            for child in chain(cur.cte_scopes, cur.derived_table_scopes):
                if (
                    child is not inner_scope
                    and child.expression is not inner_scope.expression
                    and child.can_be_correlated
                ):
                    stack.append(child)
            for child in cur.udtf_scopes:
                if (
                    child is not inner_scope
                    and child.expression is not inner_scope.expression
                    and child.can_be_correlated
                    and (not shadows_inner or inner_name not in child.lateral_sources)
                ):
                    stack.append(child)
            if shadows_inner:
                continue
            if any(tc.name == inner_name for tc in cur.table_columns):
                return True
            for child in chain(cur.subquery_scopes, cur.set_operation_scopes):
                if (
                    child is not inner_scope
                    and child.expression is not inner_scope.expression
                    and child.can_be_correlated
                ):
                    stack.append(child)
        return False

    if (
        not isinstance(outer, exp.Select)
        or outer.is_star
        or not isinstance(inner_select, exp.Select)
        or inner_select.is_star
        or is_materialized_cte(inner_scope)
        or any(v for k, v in inner_select.args.items() if k in UNMERGABLE_ARGS)
        or _has_subquery_modifiers(inner_scope)
        or inner_select.args.get("from_") is None
        or source.args.get("sample")
        or outer_scope.pivots
        # Merging can move filters and projections across row pairing and padding.
        or any(
            join.method in ("ASOF", "POSITIONAL")
            or join.kind in ("ASOF", "ANY", "PASTE")
            or join.args.get("nearest")
            for scope in (outer_scope, inner_scope)
            for join in scope.joins
        )
        # Unexpanded NATURAL / USING joins in the outer query depend on the subquery's exact output
        # column names; merging exposes underlying table columns or changes aliased join keys.
        or any(join.method == "NATURAL" or join.args.get("using") for join in outer_scope.joins)
        or (leave_tables_isolated and len(outer_scope.references) > 1)
        or (
            (inner_joins := inner_select.args.get("joins"))
            and (
                isinstance(from_or_join, exp.Join)
                or source.args.get("joins")
                or from_or_join.this is not source
                or (
                    (outer_joins := outer_args.get("joins"))
                    and not is_comma_join(outer_joins[0])
                    and any(is_comma_join(join) for join in inner_joins)
                )
            )
        )
        or _has_nested_from_joins(inner_select)
        or inner_select.args["from_"].this.alias_or_name not in inner_scope.sources
        or (
            source.args.get("joins")
            and "joins" not in inner_select.args["from_"].this.arg_types
            and not isinstance(source.parent, exp.Join)
        )
        or _where_blocks_merge()
        or _has_table_column_ref()
        or (inner_select.args.get("order") and outer_scope.is_set_operation)
        or isinstance(seq_get(inner_select.expressions, 0), exp.QueryTransform)
    ):
        return False

    source_alias_cols = source.alias_column_names
    outer_cols = inner_scope.outer_columns
    has_alias_cols = bool(source_alias_cols or outer_cols)
    if has_alias_cols and (
        len(source_alias_cols) > len(inner_select.selects)
        or len(outer_cols) > len(inner_select.selects)
    ):
        return False

    exposed_names = _exposed_projection_names(inner_scope, source)
    exposed_counts = Counter(n for n in exposed_names if n is not None)
    if has_alias_cols and any(count > 1 for count in exposed_counts.values()):
        return False
    if exposed_counts.get("", 0) > 1:
        return False

    # Single pass over the projections: replaces the separate AggFunc/Select/Explode and
    # Window tree walks, and precomputes what the checks below need per-projection.
    window_aliases: set[str] = set()
    volatile_aliases: set[str] = set()
    window_indices: set[int] = set()
    volatile_indices: set[int] = set()
    positional_literal_aliases: set[str] = set()
    column_free_aliases: set[str] = set()
    projections: dict[str, exp.Expr] = {}

    for idx, (name, s) in enumerate(zip(exposed_names, inner_select.selects)):
        if name is not None:
            projections[name] = s
            if is_positional_literal(s.unalias()):
                positional_literal_aliases.add(name)
        has_column = False
        for node in s.walk():
            if isinstance(node, (exp.AggFunc, exp.Select, *exp.SET_RETURNING_FUNCTIONS)):
                return False
            if isinstance(node, exp.Window):
                window_indices.add(idx)
                if name is not None:
                    window_aliases.add(name)
            elif isinstance(node, exp.NONDETERMINISTIC_FUNCTIONS):
                volatile_indices.add(idx)
                if name is not None:
                    volatile_aliases.add(name)
            if isinstance(node, (exp.Column, exp.TableColumn)):
                has_column = True
        if not has_column and name is not None:
            column_free_aliases.add(name)

    if volatile_aliases:
        seen: set[str] = set()
        for column in _source_columns_for_alias(outer_scope, inner_name):
            name = column.name
            if name in volatile_aliases:
                if name in seen or column.find_ancestor(exp.Lambda, exp.Select) is not outer:
                    return False
                seen.add(name)

        # Even one reference may be evaluated repeatedly if the outer query multiplies rows.
        if seen and (
            outer_scope.find(exp.Join, exp.Lateral)
            or any(find_in_scope(s, *exp.SET_RETURNING_FUNCTIONS) for s in outer.selects)
        ):
            return False

    external_sources = _external_source_names(inner_scope)
    if external_sources:
        # Ancestor sources cannot be renamed here, so skip merges that would capture them.
        if external_sources.intersection(
            name for name, _ in outer_scope.references if name != inner_name
        ):
            return False

        outer_columns = _source_columns_for_alias(outer_scope, inner_name)
        for name, projection in projections.items():
            sources = external_sources.intersection(
                node.table if isinstance(node, exp.Column) else node.name
                for node in projection.find_all(exp.Column, exp.TableColumn)
            )
            if sources and sources.intersection(
                _nested_source_names(
                    outer_scope,
                    (column for column in outer_columns if column.name == name),
                    scope_lookup,
                )
            ):
                return False

    def _order_blocks_merge(
        projections: dict[str, exp.Expr],
        window_aliases: set[str],
        volatile_aliases: set[str],
    ) -> bool:
        inner_order = inner_select.args.get("order")
        if not inner_order:
            return False

        # Aggregates or SRFs in ORDER BY affect row count (e.g. ORDER BY COUNT(*) on empty input).
        if find_in_scope(inner_order, exp.AggFunc, *exp.SET_RETURNING_FUNCTIONS):
            return True

        # Outer DISTINCT ON depends on inner ORDER BY to pick rows (even with outer ORDER BY ties).
        outer_distinct = outer_args.get("distinct")
        if isinstance(outer_distinct, exp.Distinct) and outer_distinct.args.get("on"):
            return True

        # Outer window functions, order-sensitive aggregates, and Anonymous functions (which may be
        # dialect-specific aggregates) can depend on the row order produced by the inner ORDER BY.
        if find_in_scope(outer, exp.Window, exp.Anonymous, *ORDER_SENSITIVE_AGG_FUNCS):
            return True

        if not _should_merge_order(outer_scope):
            return False

        # Window functions directly in ORDER BY depend on the inner row set before outer filtering.
        outer_select = t.cast(exp.Select, outer)
        if find_in_scope(inner_order, exp.Window) and (
            any(
                outer_args.get(arg)
                for arg in ("where", "qualify", "sample", "prewhere", "laterals", "joins")
            )
            or any(find_in_scope(s, *exp.SET_RETURNING_FUNCTIONS) for s in outer_select.selects)
        ):
            return True

        # ORDER BY ALL sorts by all inner projections in order; outer may project different columns.
        if any(
            isinstance(ordered.this, exp.Var) and ordered.this.name.upper() == "ALL"
            for ordered in inner_order.expressions
        ):
            return True

        preserved = _outer_preserved_aliases(outer_select, inner_name, inner_select, exposed_names)
        outer_alias_names = {s.alias_or_name for s in outer_select.selects if s.alias_or_name}
        inner_alias_counts = Counter(
            s.alias_or_name for s in inner_select.selects if s.alias_or_name
        )
        inner_idx_by_name = {
            s.alias_or_name: idx for idx, s in enumerate(inner_select.selects) if s.alias_or_name
        }
        outer_ref_names = {c.name for c in _source_columns_for_alias(outer_scope, inner_name)}

        # Subqueries inside ORDER BY can correlate to inner aliases; block if any bare column
        # inside a nested query matches an unpreserved inner alias or outer alias.
        for query in inner_order.find_all(*exp.UNWRAPPED_QUERIES):
            for col in query.find_all(exp.Column):
                if not col.table and (
                    (col.name in inner_idx_by_name and col.name not in preserved)
                    or col.name in outer_alias_names
                ):
                    return True

        seen_volatile_order: set[int] = set()

        def _target_uninlineable(idx: int) -> bool:
            exp_name = exposed_names[idx]
            target = inner_select.selects[idx].unalias()
            if idx in window_indices or is_positional_literal(target):
                return True
            if idx in volatile_indices and (
                (exp_name is not None and exp_name in outer_ref_names) or idx in seen_volatile_order
            ):
                return True
            if idx in volatile_indices:
                seen_volatile_order.add(idx)
            return any(not c.table for c in find_all_in_scope(target, exp.Column))

        for ordered in inner_order.expressions:
            if isinstance(ordered.this, exp.Literal) and ordered.this.is_int:
                pos = int(ordered.this.to_py())
                if pos < 1 or pos > len(inner_select.selects):
                    return True
                if _target_uninlineable(pos - 1):
                    return True
            elif is_positional_literal(ordered.this):
                return True

        for col in find_all_in_scope(inner_order, exp.Column):
            if col.table:
                continue
            name = col.name
            if name in inner_idx_by_name:
                if inner_alias_counts[name] > 1:
                    return True
                if name in preserved:
                    continue
                if _target_uninlineable(inner_idx_by_name[name]):
                    return True
            elif name in outer_alias_names:
                return True

        return False

    def _unqualified_ref_blocks_merge(projections: dict[str, exp.Expr]) -> bool:
        has_star = any(s.is_star for s in inner_select.selects)
        inner_names = (
            set(projections) | set(inner_scope.outer_columns) | set(source.alias_column_names)
        )
        stack: list[Scope] = [outer_scope]
        while stack:
            cur = stack.pop()
            if cur is inner_scope or cur.expression is inner_scope.expression:
                continue
            if any(has_star or col.name in inner_names for col in unqualified_tvf_columns(cur)):
                return True
            if cur is not outer_scope or outer_scope.can_be_correlated:
                if unqualified_tvf_columns(cur) or unqualified_having_or_qualify_columns(cur):
                    return True
                col_index = cur.column_index
                if any(not col.table and id(col) in col_index for col in cur.columns):
                    return True
            for child in chain(
                cur.cte_scopes,
                cur.derived_table_scopes,
                cur.subquery_scopes,
                cur.udtf_scopes,
                cur.set_operation_scopes,
            ):
                if (
                    child is not inner_scope
                    and child.expression is not inner_scope.expression
                    and child.can_be_correlated
                ):
                    stack.append(child)
        return False

    return (
        not _constant_projection_empties_group_by_all(column_free_aliases)
        and not _outer_select_joins_on_inner_select_join(projections)
        and not _window_projection_blocks_merge(window_aliases)
        and not _positional_literal_unmergeable(positional_literal_aliases)
        and not _outer_join_blocks_merge(projections)
        and not _order_blocks_merge(projections, window_aliases, volatile_aliases)
        and not _unqualified_ref_blocks_merge(projections)
        and not (inner_scope.is_cte and _is_recursive())
    )


def _nested_source_names(
    scope: Scope, columns: t.Iterable[exp.Expr], scope_lookup: dict[int, Scope]
) -> set[str]:
    names: set[str] = set()
    seen = {id(scope.expression)}
    for column in columns:
        if id(column) in scope.column_index:
            continue

        # Only scopes on a reference's path can capture it. Shared paths are visited once.
        node = column.parent
        while node is not None and id(node) not in seen:
            seen.add(id(node))
            if nested_scope := scope_lookup.get(id(node)):
                names.update(name for name, _ in nested_scope.references)
            node = node.parent

    return names


def _preceding_non_semi_reference(parent: Scope, child: Scope, name: str) -> bool:
    semi_anti = parent.semi_or_anti_join_tables
    child_expr = child.expression
    for ref_name, reference in parent.references:
        if reference is child_expr or reference.unnest() is child_expr:
            return False
        if ref_name == name and ref_name not in semi_anti:
            return True
    return False


def _table_column_binds_to_inner_scope(
    table_col: exp.TableColumn, owner_scope: Scope, inner_scope: Scope
) -> bool:
    name = table_col.name
    is_semi = name in inner_scope.semi_or_anti_join_tables
    if owner_scope is inner_scope:
        return (name == enclosing_semi_join(table_col, inner_scope)) == is_semi

    if not owner_scope.can_be_correlated:
        return False

    if any(
        ref_name == name and ref_name not in owner_scope.semi_or_anti_join_tables
        for ref_name, _ in owner_scope.references
    ):
        return False
    if name == enclosing_semi_join(table_col, owner_scope):
        return False

    cur: Scope | None = owner_scope
    while cur is not None and cur is not inner_scope:
        parent = cur.parent
        if parent is None:
            return False

        if cur.is_udtf:
            parent_semi_anti = parent.semi_or_anti_join_tables
            if name in cur.lateral_sources and name not in parent_semi_anti:
                return parent is inner_scope
        elif cur.is_subquery:
            if parent.is_udtf:
                grandparent_semi_anti = (
                    parent.parent.semi_or_anti_join_tables if parent.parent else ()
                )
                if name in parent.lateral_sources and name not in grandparent_semi_anti:
                    return parent.parent is inner_scope
            elif parent is inner_scope:
                return (name == enclosing_semi_join(cur.expression, inner_scope)) == is_semi
            elif any(
                ref_name == name and ref_name not in parent.semi_or_anti_join_tables
                for ref_name, _ in parent.references
            ) or name == enclosing_semi_join(cur.expression, parent):
                return False
        elif cur.is_derived_table:
            if _preceding_non_semi_reference(parent, cur, name):
                return parent is inner_scope

        cur = parent

    return False


def _external_source_names(scope: Scope) -> set[str]:
    names = {column.table for column in scope.external_columns}
    names.update(external_table_column_names(scope))
    if semi_anti := scope.semi_or_anti_join_tables:
        names.update(
            column.table
            for column in scope.columns
            if column.table in semi_anti and enclosing_semi_join(column, scope) != column.table
        )
    return names


def _source_columns_for_alias(scope: Scope, alias: str) -> list[exp.Column]:
    cols = scope.source_columns(alias)
    if alias not in scope.semi_or_anti_join_tables:
        return cols
    return [col for col in cols if enclosing_semi_join(col, scope) == alias]


def _rename_inner_sources(
    outer_scope: Scope, inner_scope: Scope, alias: str, scope_lookup: dict[int, Scope]
) -> None:
    """
    Renames any sources in the inner query that conflict with names in the outer query.
    """
    inner_sources: dict[str, exp.Selectable] = {}
    for name, node in inner_scope.references:
        if name in inner_scope.sources and name not in inner_sources:
            inner_sources[name] = node
    inner_semi_anti = set(inner_scope.semi_or_anti_join_tables)
    inner_taken = set(inner_sources)
    outer_taken = {name for name, _ in outer_scope.references if name != alias}
    outer_taken.update(_external_source_names(outer_scope))
    outer_taken.update(
        _nested_source_names(
            outer_scope, _source_columns_for_alias(outer_scope, alias), scope_lookup
        )
    )

    conflicts = outer_taken.intersection(inner_taken)
    if not conflicts:
        return

    taken = outer_taken.union(name for name, _ in inner_scope.references)
    taken.update(_external_source_names(inner_scope))
    table_columns = [
        column
        for scope in inner_scope.traverse()
        for column in scope.table_columns
        if column.name in conflicts
        and _table_column_binds_to_inner_scope(column, scope, inner_scope)
    ]
    conflict_columns = [
        column
        for column in inner_scope.columns
        if column.table in conflicts
        and (
            column.table not in inner_semi_anti
            or enclosing_semi_join(column, inner_scope) == column.table
        )
    ]
    taken.update(
        _nested_source_names(
            inner_scope,
            chain(conflict_columns, table_columns),
            scope_lookup,
        )
    )

    for conflict in [name for name in inner_sources if name in conflicts]:
        new_name = find_new_name(taken, conflict)
        taken.add(new_name)

        source = inner_sources[conflict]
        alias_holder = source.parent if isinstance(source.parent, exp.Subquery) else source
        table_alias = alias_holder.args.get("alias") or exp.TableAlias()
        table_alias.set("this", exp.to_identifier(new_name))
        alias_holder.set("alias", table_alias)

        for join_hint in inner_scope.join_hints:
            for table in join_hint.find_all(exp.Table):
                if table.alias_or_name == conflict:
                    table.set("this", exp.to_identifier(new_name))

        for column in conflict_columns:
            if column.table == conflict:
                column.set("table", exp.to_identifier(new_name))

        for table_column in table_columns:
            if table_column.name == conflict:
                table_column.set("this", exp.to_identifier(new_name))

        inner_scope.rename_source(conflict, new_name)

    inner_scope.clear_cache()


def _has_nested_from_joins(select: exp.Select) -> bool:
    from_ = select.args.get("from_")
    node: exp.Expr | None = from_.this if from_ else None
    while node is not None:
        if node.args.get("joins"):
            return True
        if isinstance(node, (exp.Subquery, exp.Final)) and not isinstance(node.this, exp.Query):
            node = node.this
        else:
            break
    return False


def _merge_from(
    outer_scope: Scope,
    inner_scope: Scope,
    node_to_replace: exp.Selectable,
    alias: str,
) -> None:
    """
    Merge FROM clause of inner query into outer query.
    """
    new_subquery = inner_scope.expression.args["from_"].this
    outer_joins = node_to_replace.args.get("joins")
    if outer_joins:
        if "joins" in new_subquery.arg_types:
            existing_joins = new_subquery.args.get("joins")
            new_subquery.set(
                "joins", [*existing_joins, *outer_joins] if existing_joins else outer_joins
            )
        elif isinstance(node_to_replace.parent, exp.Join):
            existing_joins = node_to_replace.parent.args.get("joins")
            node_to_replace.parent.set(
                "joins", [*outer_joins, *existing_joins] if existing_joins else outer_joins
            )
    node_to_replace.replace(new_subquery)
    for join_hint in outer_scope.join_hints:
        tables = join_hint.find_all(exp.Table)
        for table in tables:
            if table.alias_or_name == node_to_replace.alias_or_name:
                table.set("this", exp.to_identifier(new_subquery.alias_or_name))
    outer_scope.remove_source(alias)
    outer_scope.add_source(
        new_subquery.alias_or_name, inner_scope.sources[new_subquery.alias_or_name]
    )


def _merge_joins(outer_scope: Scope, inner_scope: Scope, from_or_join: FromOrJoin) -> None:
    """
    Merge JOIN clauses of inner query into outer query.
    """

    new_joins = []

    joins = inner_scope.expression.args.get("joins") or []

    for join in joins:
        new_joins.append(join)
        outer_scope.add_source(join.alias_or_name, inner_scope.sources[join.alias_or_name])

    if new_joins:
        outer_joins = outer_scope.expression.args.get("joins", [])

        # Maintain the join order
        if isinstance(from_or_join, exp.From):
            position = 0
        else:
            position = outer_joins.index(from_or_join) + 1
        outer_joins[position:position] = new_joins

        outer_scope.expression.set("joins", outer_joins)


def _exposed_projection_names(
    inner_scope: Scope, source: exp.Selectable | None = None
) -> list[str | None]:
    inner_select = inner_scope.expression.unnest()
    outer_cols = inner_scope.outer_columns
    source_cols = source.alias_column_names if source is not None else []
    names: list[str | None] = []
    for idx, projection in enumerate(inner_select.expressions):
        if idx < len(source_cols):
            names.append(source_cols[idx])
        elif idx < len(outer_cols):
            names.append(outer_cols[idx])
        elif isinstance(projection, exp.Alias):
            names.append(projection.alias)
        elif (
            isinstance(projection, exp.Column) and isinstance(projection.this, exp.Identifier)
        ) or projection.alias_or_name:
            names.append(projection.alias_or_name)
        else:
            names.append(None)
    return names


def _is_in_join_on(node: exp.Expr, join: exp.Join, stop: exp.Expr) -> bool:
    cur: exp.Expr | None = node
    while cur is not None and cur is not stop:
        parent = cur.parent
        if parent is join:
            return cur.arg_key == "on"
        cur = parent
    return False


def _merge_expressions(
    outer_scope: Scope,
    inner_scope: Scope,
    alias: str,
    source: exp.Selectable | None = None,
    from_or_join: FromOrJoin | None = None,
) -> None:
    """
    Merge projections of inner query into outer query.

    Args:
        outer_scope (sqlglot.optimizer.scope.Scope)
        inner_scope (sqlglot.optimizer.scope.Scope)
        alias (str)
        source (exp.Selectable | None)
        from_or_join (FromOrJoin | None)
    """
    # Collect all columns that reference the alias of the inner query.
    # For SEMI/ANTI joins, _merge_from has already replaced the join target so filter by
    # the join's ON clause rather than outer_scope.semi_or_anti_join_tables.
    semi_anti_join = (
        from_or_join
        if isinstance(from_or_join, exp.Join) and from_or_join.is_semi_or_anti_join
        else None
    )
    outer_columns = defaultdict(list)
    for column in outer_scope.columns:
        if column.table == alias and (
            semi_anti_join is None or _is_in_join_on(column, semi_anti_join, outer_scope.expression)
        ):
            outer_columns[column.name].append(column)

    group = outer_scope.expression.args.get("group")
    exposed_names = _exposed_projection_names(inner_scope, source)

    # Replace columns with the projection expression in the inner query
    for projection_name, expression in zip(exposed_names, inner_scope.expression.expressions):
        if projection_name is None:
            continue
        columns_to_replace = outer_columns.get(projection_name, [])
        if not columns_to_replace:
            continue

        expression = expression.unalias()

        is_positional_lit = is_positional_literal(expression)
        last = len(columns_to_replace) - 1

        group_ordinal = None
        if is_positional_lit and isinstance(outer_scope.expression, exp.Select):
            # Find the ordinal of the outer SELECT that references this inner projection.
            for j, s in enumerate(outer_scope.expression.selects):
                unaliased = s.unalias()
                if (
                    isinstance(unaliased, exp.Column)
                    and unaliased.table == alias
                    and unaliased.name == projection_name
                ):
                    group_ordinal = j + 1
                    break

        for i, column in enumerate(columns_to_replace):
            parent = column.parent

            # A literal projection can't be inlined into a top-level GROUP BY item
            # (positional context), canonicalize to the projection's ordinal to match
            # qualify. _mergeable guarantees the ordinal exists.
            if is_positional_lit and group:
                item = next((e for e in group.expressions if e.unnest() is column), None)
                if item is not None:
                    item.replace(exp.Literal.number(group_ordinal))
                    continue

            # Skip the expensive deep copy for the last reference since the inner query
            # is about to be removed, so we can move the expression directly
            replacement = expression.copy() if i < last else expression

            # Ensures we don't alter the intended operator precedence if there's additional
            # context surrounding the outer expression (i.e. it's not a simple projection).
            if _must_wrap(expression, column):
                replacement = exp.paren(replacement, copy=False)

            # make sure we do not accidentally change the name of the column
            if isinstance(parent, exp.Select) and (
                column.name != expression.name
                or (
                    column.name == ""
                    and not (
                        isinstance(expression, exp.Column)
                        and isinstance(expression.this, exp.Identifier)
                    )
                )
            ):
                alias_ident = (
                    column.this.copy() if isinstance(column.this, exp.Identifier) else column.name
                )
                replacement = exp.alias_(replacement, alias_ident, copy=False)

            column.replace(replacement)

    if outer_columns:
        for scope in outer_scope.traverse():
            scope.clear_cache()


def _must_wrap(expression: exp.Expr, column: exp.Column) -> bool:
    parent = column.parent

    if isinstance(parent, exp.Paren) or not (
        isinstance(parent, (exp.Unary, exp.Binary, exp.Between, exp.AtTimeZone, exp.FromTimeZone))
        or (isinstance(parent, (exp.In, exp.Bracket)) and column.arg_key == "this")
    ):
        return False

    # AND / OR are Funcs, but they bind looser than any operator they can be nested in
    if isinstance(expression, exp.Connector):
        return True

    # = and <> are safe under AND / OR, but e.g. Postgres binds IN and BETWEEN tighter than them
    if isinstance(expression, (exp.EQ, exp.NEQ)):
        return not isinstance(parent, exp.Connector)

    # Binary Funcs such as JSONExtract (`->`) and Collate render as infix operators in
    # SQL dialects and alter precedence if substituted unwrapped.
    if isinstance(expression, (exp.Binary, exp.AtTimeZone, exp.FromTimeZone)):
        return True

    return not isinstance(expression, SAFE_TO_REPLACE_UNWRAPPED)


def _can_merge_where_into_on(outer: exp.Expr, join: exp.Join) -> bool:
    return (
        join.parent is outer
        and not is_comma_join(join)
        and not join.side
        and not join.method
        and join.kind in ("", "INNER", "CROSS")
        and not join.args.get("using")
        and not join.args.get("match_condition")
        and not isinstance(join.this, exp.Lateral)
    )


def _in_scope_table_names(expression: exp.Expr) -> set[str]:
    tables = {
        node.table if isinstance(node, exp.Column) else node.name
        for node in find_all_in_scope(expression, exp.Column, exp.TableColumn)
    }
    tables.discard("")
    return tables


def _has_unqualified_in_scope_column(expression: exp.Expr) -> bool:
    return any(not col.table for col in find_all_in_scope(expression, exp.Column))


def _join_available_sources(expression: exp.Expr, target_join: exp.Join) -> set[str]:
    from_ = expression.args.get("from_")
    sources = {from_.alias_or_name} if from_ and from_.alias_or_name else set()

    for join in expression.args.get("joins") or ():
        if is_comma_join(join):
            sources = {join.alias_or_name} if join.alias_or_name else set()
        elif join.alias_or_name:
            sources.add(join.alias_or_name)
        if join is target_join:
            break

    return sources


def _merge_where(outer_scope: Scope, inner_scope: Scope, from_or_join: FromOrJoin) -> None:
    """
    Merge WHERE clause of inner query into outer query.

    Args:
        outer_scope (sqlglot.optimizer.scope.Scope)
        inner_scope (sqlglot.optimizer.scope.Scope)
        from_or_join (exp.From|exp.Join)
    """
    where = inner_scope.expression.args.get("where")
    if not where or not where.this:
        return

    expression = outer_scope.expression

    if (
        isinstance(from_or_join, exp.Join)
        and _can_merge_where_into_on(expression, from_or_join)
        and not where.find(exp.Query)
        and not _has_unqualified_in_scope_column(where.this)
    ):
        # Merge predicates from a join's inner WHERE into its ON clause
        # if all in-scope table references are already joined.
        sources = _join_available_sources(expression, from_or_join)

        if _in_scope_table_names(where.this) <= sources:
            from_or_join.on(where.this, copy=False)
            return

    t.cast(exp.Select, expression).where(where.this, copy=False)


def _should_merge_order(outer_scope: Scope) -> bool:
    outer = outer_scope.expression
    windows = outer.args.get("windows")
    qualify = outer.args.get("qualify")
    return not (
        any(outer.args.get(arg) for arg in ("group", "distinct", "having", "order"))
        or len(outer_scope.selected_sources) != 1
        or bool(outer_scope.semi_or_anti_join_tables)
        or any(projection_has_aggregate(expression, windows) for expression in outer.expressions)
        or (qualify is not None and projection_has_aggregate(qualify, windows))
    )


def _outer_preserved_aliases(
    outer: exp.Select,
    inner_name: str,
    inner_select: exp.Select | None = None,
    exposed_names: list[str | None] | None = None,
) -> set[str]:
    counts = Counter(s.alias_or_name for s in outer.selects if s.alias_or_name)
    expected_source_col: dict[str, str] = {}
    if inner_select is not None and exposed_names is not None:
        inner_counts = Counter(s.alias_or_name for s in inner_select.selects if s.alias_or_name)
        for s_in, exp_name in zip(inner_select.selects, exposed_names):
            in_name = s_in.alias_or_name
            if in_name and exp_name is not None and inner_counts[in_name] == 1:
                expected_source_col[in_name] = exp_name

    preserved: set[str] = set()
    for s in outer.selects:
        name = s.alias_or_name
        if not name or counts[name] != 1:
            continue
        unaliased = s.unalias()
        if (
            isinstance(unaliased, exp.Column)
            and unaliased.table == inner_name
            and unaliased.name == expected_source_col.get(name, name)
        ):
            preserved.add(name)
    return preserved


def _prepare_order(
    outer_scope: Scope,
    inner_scope: Scope,
    alias: str,
    source: exp.Selectable | None = None,
) -> exp.Order | None:
    """
    Resolve inner ORDER BY aliases and ordinals before inner projections are merged into outer.
    """
    inner_order = inner_scope.expression.args.get("order")
    if not inner_order or not _should_merge_order(outer_scope):
        return None

    inner_select = t.cast(exp.Select, inner_scope.expression)
    outer_select = t.cast(exp.Select, outer_scope.expression)
    preserved = _outer_preserved_aliases(
        outer_select, alias, inner_select, _exposed_projection_names(inner_scope, source)
    )
    inner_projections = {
        s.alias_or_name: s.unalias() for s in inner_select.selects if s.alias_or_name
    }

    for ordered in inner_order.expressions:
        if isinstance(ordered.this, exp.Literal) and ordered.this.is_int:
            pos = int(ordered.this.to_py())
            if 1 <= pos <= len(inner_select.selects):
                ordered.set("this", inner_select.selects[pos - 1].unalias().copy())

    for col in list(find_all_in_scope(inner_order, exp.Column)):
        if col.table:
            continue
        name = col.name
        if name in preserved or name not in inner_projections:
            continue
        target = inner_projections[name]
        replacement = target.copy()
        if _must_wrap(target, col):
            replacement = exp.paren(replacement, copy=False)
        col.replace(replacement)

    return inner_order


def _merge_hints(outer_scope: Scope, inner_scope: Scope) -> None:
    inner_scope_hint = inner_scope.expression.args.get("hint")
    if not inner_scope_hint:
        return
    outer_scope_hint = outer_scope.expression.args.get("hint")
    if outer_scope_hint:
        for hint_expression in inner_scope_hint.expressions:
            outer_scope_hint.append("expressions", hint_expression)
    else:
        outer_scope.expression.set("hint", inner_scope_hint)


_SUBQUERY_MERGEABLE_ARGS = frozenset(("this", "alias", "joins"))


def _has_subquery_modifiers(inner_scope: Scope) -> bool:
    parent = inner_scope.expression.parent
    while isinstance(parent, exp.Subquery):
        if any(v is not None and k not in _SUBQUERY_MERGEABLE_ARGS for k, v in parent.args.items()):
            return True
        parent = parent.parent
    return False


def _pop_cte(inner_scope: Scope) -> None:
    """
    Remove CTE from the AST.

    Args:
        inner_scope (sqlglot.optimizer.scope.Scope)
    """
    cte = inner_scope.expression.parent
    while isinstance(cte, exp.Subquery):
        cte = cte.parent
    if not isinstance(cte, exp.CTE):
        return
    with_ = cte.parent
    if not with_:
        return
    if len(with_.expressions) == 1:
        with_.pop()
    else:
        cte.pop()
