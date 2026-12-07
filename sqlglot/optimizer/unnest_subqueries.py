from __future__ import annotations

import functools
import typing as t

from sqlglot import exp
from sqlglot.dialects.dialect import Dialect, DialectType
from sqlglot.generator import Generator
from sqlglot.helper import find_new_name, name_sequence
from sqlglot.optimizer.scope import (
    Scope,
    ScopeType,
    find_all_in_scope,
    find_in_scope,
    traverse_scope,
)
from sqlglot.optimizer.helpers import (
    comma_join_has_tighter_follower,
    external_table_column_names,
    has_unqualified_correlated_column,
    is_auto_grouping_element,
    is_comma_join,
    is_implicit_group_by_all,
    is_lambda_param,
    is_positional_literal,
    projection_has_aggregate,
)
from sqlglot._typing import E


_INPUT_ROW_CLAUSES = ("with_", "from_", "laterals", "joins", "where")
_BLOCKED_ENCLOSING_CLAUSES = ("from_", "laterals", "limit", "offset", "fetch", "sample")
_SCALAR_AGGREGATES = (exp.Avg, exp.Count, exp.Max, exp.Min, exp.Sum)
_AGG_CLAUSE_WRAPPERS = (exp.Filter, exp.WithinGroup, exp.HavingMax)
_AGG_WRAPPERS = (*_AGG_CLAUSE_WRAPPERS, exp.IgnoreNulls, exp.RespectNulls, exp.Paren)
_SUBQUERY_TYPES = (exp.Subquery, *exp.UNWRAPPED_QUERIES, exp.Values)
_GENERATOR_ARRAY_ANY_UNSAFE_NULLS = frozenset({"ClickHouseGenerator"})
_GENERATOR_ARRAY_ANY_NO_SCALAR_NULLS = frozenset({"BigQueryGenerator"})
_GENERATOR_SPARK_CLASSES = frozenset({"Spark2Generator"})
_GENERATOR_NAMED_STRUCT_CLASSES = frozenset(
    {"DuckDBGenerator", "BigQueryGenerator", "Spark2Generator"}
)


def unnest_subqueries(
    expression: E,
    dialect: DialectType = None,
    strict_exists_nulls: bool = False,
) -> E:
    """
    Rewrite sqlglot AST to convert some predicates with subqueries into joins.

    Convert scalar subqueries into cross joins.
    Convert correlated or vectorized subqueries into a group by so it is not a many to many left join.

    Example:
        >>> import sqlglot
        >>> expression = sqlglot.parse_one("SELECT * FROM x AS x WHERE (SELECT SUM(y.a) AS a FROM y AS y WHERE x.a = y.a) = 1 ")
        >>> unnest_subqueries(expression).sql()
        'SELECT * FROM x AS x LEFT JOIN (SELECT SUM(y.a) AS a, y.a AS _u_1 FROM y AS y WHERE TRUE GROUP BY y.a) AS _u_0 ON x.a = _u_0._u_1 WHERE _u_0.a = 1'

    Args:
        expression (sqlglot.Expr): expression to unnest
        dialect: target dialect, used to avoid emitting unsupported array/struct rewrites
        strict_exists_nulls: if True, avoid unnesting NOT EXISTS with non-equality
            correlated predicates even on the default dialect, preventing 3VL NULL divergence
    Returns:
        sqlglot.Expr: unnested expression
    """
    next_alias_name = name_sequence("_u_")
    resolved_dialect = Dialect.get_or_raise(dialect) if dialect is not None else None

    scopes = traverse_scope(expression)
    outer_aggregates = _outer_aggregate_scopes(scopes)

    for scope in scopes:
        select = scope.expression
        parent = select.parent_select
        if not parent or (
            scope.parent is not None
            and isinstance(scope.parent.expression, exp.Query)
            and scope.parent.expression is not parent
        ):
            continue

        if isinstance(select.find_ancestor(exp.Anonymous, exp.Select), exp.Anonymous):
            continue

        if _is_post_aggregation(select, parent):
            if _has_subquery_key(parent):
                continue
            if not _has_plain_explicit_group(parent) and (
                scope.parent in outer_aggregates
                or any(
                    find_in_scope(clause, exp.Anonymous)
                    for clause in parent.iter_expressions()
                    if clause.arg_key not in _INPUT_ROW_CLAUSES
                )
                or (
                    scope.parent
                    and scope.parent.expression is parent
                    and scope.parent.is_correlated_subquery
                    and (parent.args.get("having") or projection_has_aggregate(parent))
                )
            ):
                # An ungrouped aggregate can produce a row even when the joined input is empty.
                continue

        if has_unqualified_correlated_column(scope) or external_table_column_names(scope):
            continue

        if scope.external_columns:
            # a correlated set operation branch can't be hoisted out on its own
            if scope.scope_type != ScopeType.SET_OPERATION:
                decorrelate(
                    select,
                    parent,
                    scope.external_columns,
                    next_alias_name,
                    dialect=resolved_dialect,
                    strict_exists_nulls=strict_exists_nulls,
                )
        elif scope.scope_type == ScopeType.SUBQUERY:
            unnest(select, parent, next_alias_name)

    return expression


def unnest(select, parent_select, next_alias_name):
    if len(select.selects) > 1:
        return

    enclosing = _enclosing_clause(select, parent_select)
    if (
        enclosing is None
        or enclosing.arg_key in _BLOCKED_ENCLOSING_CLAUSES
        or (isinstance(enclosing, exp.Join) and not _is_in_join_on(select, enclosing))
    ):
        return

    predicate = select.find_ancestor(exp.Condition)
    if (
        not predicate
        # EXISTS tests row presence; ALL quantifies over all rows and cannot be unnested into a scalar cross join.
        or isinstance(predicate, (exp.Exists, exp.All))
        # Scalar IN-list elements cannot replace the entire membership predicate.
        or (isinstance(predicate, exp.In) and predicate.expressions)
        # Do not unnest subqueries inside table-valued functions such as
        # FROM GENERATE_SERIES(...), FROM UNNEST(...) etc in order to preserve join order
        or (
            isinstance(predicate, exp.Func)
            and isinstance(predicate.parent, (exp.Table, exp.From, exp.Join))
        )
        or parent_select is not predicate.parent_select
        or not parent_select.args.get("from_")
        or _has_enclosing_limit_or_offset(select)
    ):
        return

    clause = predicate.find_ancestor(exp.Having, exp.Where, exp.Join, exp.Select)
    if isinstance(clause, exp.Join) and (
        clause.parent is not parent_select
        or clause.side
        or clause.kind not in ("", "INNER")
        or clause.method
        or clause.args.get("match_condition")
        or not isinstance(predicate, (exp.In, exp.Any))
    ):
        return

    if isinstance(select, exp.SetOperation):
        inner_alias = next_alias_name()
        select = exp.select(
            *(
                exp.alias_(exp.column(s.alias_or_name, inner_alias), s.alias_or_name)
                for s in select.selects
            )
        ).from_(select.subquery(inner_alias))

    if (
        isinstance(predicate, (exp.In, exp.Any))
        and not select.args.get("group")
        and not find_in_scope(select.selects[0], exp.AggFunc)
        and find_in_scope(select.selects[0], exp.Anonymous)
    ):
        return

    alias = next_alias_name()

    # This subquery returns a scalar and can just be converted to a cross join
    if not isinstance(predicate, (exp.In, exp.Any)):
        column = exp.column(select.selects[0].alias_or_name, alias)

        # ARRAY(SELECT ...), ALL (SELECT ...) and set operations are left in place
        if not isinstance(select.parent, exp.Subquery) or not _returns_single_row(select):
            return

        if _is_post_aggregation(select, parent_select):
            # Aggregates aren't allowed in a window function's FILTER (e.g. in Postgres)
            if _has_plain_explicit_group(parent_select) and not isinstance(
                select.find_ancestor(exp.Where, exp.Select), exp.Where
            ):
                column = exp.Max(this=column)
            elif (
                parent_select.args.get("group")
                or parent_select.args.get("having")
                or projection_has_aggregate(parent_select)
            ):
                # Any other aggregation can return a row for no input rows, where MAX(...) would
                # be NULL, and whether it aggregates at all can depend on the dialect (e.g. HAVING)
                return

        _replace(select.parent, column)
        parent_select.join(select, join_type="CROSS", join_alias=alias, copy=False)

        return

    if find_in_scope(select, exp.Limit, exp.Offset, exp.Fetch):
        return

    if isinstance(predicate, exp.Any):
        predicate = predicate.parent

        if not isinstance(predicate, exp.EQ) or parent_select is not predicate.parent_select:
            return

    # Filters and searched CASE conditions treat UNKNOWN like FALSE, including through AND/OR.
    child = predicate
    ancestor = predicate.parent
    while isinstance(ancestor, (exp.And, exp.Or, exp.Paren)):
        # Moving a predicate from ON to WHERE is only safe for an inner-join conjunct.
        if isinstance(ancestor, exp.Or) and isinstance(clause, exp.Join):
            return
        child = ancestor
        ancestor = ancestor.parent
    if (
        isinstance(ancestor, exp.If)
        and ancestor.this is child
        and isinstance(ancestor.parent, exp.Case)
        and ancestor.parent.this is None
    ):
        # ON hoisting would discard ELSE rows; other clauses can be evaluated after aggregation.
        if not isinstance(clause, exp.Where):
            return
    elif not isinstance(ancestor, (exp.Where, exp.Join)) or ancestor is not clause:
        return

    if isinstance(clause, exp.Join):
        # Later joins can pad or pair rows before the hoisted WHERE filters them.
        joins = parent_select.args.get("joins") or []
        if any(
            join.side in ("RIGHT", "FULL") or join.method == "POSITIONAL" or join.kind == "PASTE"
            for join in joins[joins.index(clause) + 1 :]
        ):
            return

    column = _other_operand(predicate)
    if column is None or column.find(exp.Subquery):
        return

    visible_aliases, crossed_locked_comma = _visible_source_aliases(parent_select)
    has_laterals = bool(parent_select.args.get("laterals"))
    if any(
        (c.table not in visible_aliases) if c.table else (crossed_locked_comma or has_laterals)
        for c in column.find_all(exp.Column)
    ):
        return

    value = select.selects[0]

    join_key = exp.column(value.alias, alias)
    join_key_not_null = join_key.is_(exp.null()).not_()

    if isinstance(clause, exp.Join):
        _replace(predicate, exp.true())
        parent_select.where(join_key_not_null, copy=False)
    else:
        _replace(predicate, join_key_not_null)

    group = select.args.get("group")
    distinct = select.args.get("distinct")
    distinct_on = (
        distinct if isinstance(distinct, exp.Distinct) and distinct.args.get("on") else None
    )
    order = select.args.get("order")
    has_clause_srf = bool(
        (order and find_in_scope(order, *exp.SET_RETURNING_FUNCTIONS))
        or (distinct_on and find_in_scope(distinct_on, *exp.SET_RETURNING_FUNCTIONS))
    )
    needs_wrap = False

    if group:
        needs_wrap = (
            has_clause_srf or not _is_plain_group(group) or {value.this} != set(group.expressions)
        )
    else:
        has_window_or_srf = has_clause_srf or bool(
            find_in_scope(value.this, exp.Window, *exp.SET_RETURNING_FUNCTIONS)
        )
        is_scalar_agg = not has_window_or_srf and (
            projection_has_aggregate(value.this, select.args.get("windows"))
            or _has_order_aggregate(select)
        )
        if has_window_or_srf or (
            not is_scalar_agg
            and (
                select.args.get("having")
                or select.args.get("qualify")
                or select.args.get("windows")
                or order
                or distinct_on
            )
        ):
            needs_wrap = True
        elif not is_scalar_agg:
            group_key = value.this
            if isinstance(group_key, exp.Expression) and group_key.is_int:
                group_key = group_key + exp.Literal.number(0)
            select = select.group_by(group_key, copy=False)

    if needs_wrap:
        select = (
            exp.select(exp.alias_(exp.column(value.alias, "_q"), value.alias))
            .from_(select.subquery("_q", copy=False), copy=False)
            .group_by(exp.column(value.alias, "_q"), copy=False)
        )

    _promote_preceding_comma_joins(parent_select)

    parent_select.join(
        select,
        on=column.eq(join_key),
        join_type="LEFT",
        join_alias=alias,
        copy=False,
    )


def decorrelate(
    select,
    parent_select,
    external_columns,
    next_alias_name,
    dialect=None,
    strict_exists_nulls: bool = False,
):
    where = select.args.get("where")
    parent_from = parent_select.args.get("from_")

    if (
        not where
        or not parent_from
        or where.find(exp.Or)
        or select.find(exp.Limit, exp.Offset, exp.Fetch)
        or _has_enclosing_limit_or_offset(select)
    ):
        return

    enclosing = _enclosing_clause(select, parent_select)
    if (
        enclosing is None
        or enclosing.arg_key in _BLOCKED_ENCLOSING_CLAUSES
        or (isinstance(enclosing, exp.Join) and not _is_in_join_on(select, enclosing))
    ):
        return

    parent_predicate = select.find_ancestor(exp.Predicate)

    # find_ancestor crosses query boundaries, so the predicate can belong to another query
    if parent_predicate is not None and parent_predicate.parent_select is not parent_select:
        return

    parent_op = parent_predicate.parent if parent_predicate else None
    if isinstance(parent_predicate, (exp.All, exp.Any)) and (
        not isinstance(parent_op, exp.Binary)
        or isinstance(parent_op, exp.Is)
        or parent_op.expression is not parent_predicate
        or isinstance(parent_op.parent, exp.Escape)
    ):
        return

    if not isinstance(parent_predicate, exp.Exists) and len(select.selects) != 1:
        return

    distinct = select.args.get("distinct")
    distinct_on = (
        distinct if isinstance(distinct, exp.Distinct) and distinct.args.get("on") else None
    )
    other = _other_operand(parent_predicate)
    if isinstance(parent_predicate, (exp.In, exp.Any, exp.All)) and (
        select.args.get("group")
        or select.args.get("having")
        or select.args.get("qualify")
        or select.args.get("windows")
        or select.args.get("order")
        or distinct_on
        or find_in_scope(
            select, exp.AggFunc, exp.Anonymous, exp.Window, *exp.SET_RETURNING_FUNCTIONS
        )
        or (
            isinstance(parent_predicate, exp.In)
            and parent_predicate.args.get("query") is not select.parent
        )
        # Hoisting the other operand can suppress scalar errors or put subqueries in array lambdas.
        or other is None
        or other.find(exp.Subquery)
    ):
        return

    # A missing join match makes IN / ANY NULL instead of FALSE, which is only safe in AND/OR filters
    if isinstance(parent_predicate, (exp.In, exp.Any)):
        ancestor = (
            parent_op.parent
            if isinstance(parent_predicate, exp.Any) and parent_op is not None
            else parent_predicate.parent
        )
        if not _is_in_monotonic_filter(ancestor):
            return

    # Determine which direct sources of parent_select are visible at the LEFT JOIN insertion point
    # (excludes grandparent scopes, SEMI/ANTI RHS tables, post-JOIN LATERAL clauses, and sources
    # separated by a locked comma join such as `a, b RIGHT JOIN c`).
    on_clause_join_index = None
    joins = parent_select.args.get("joins") or []
    if isinstance(enclosing, exp.Join):
        if (
            not enclosing.args.get("on")
            or enclosing.side
            or enclosing.kind not in ("", "INNER")
            or enclosing.method
            or enclosing.args.get("match_condition")
        ):
            return
        on_clause_join_index = next(
            (index for index, join in enumerate(joins) if join is enclosing),
            None,
        )
        if on_clause_join_index is None:
            return
        available_source_aliases, _ = _visible_source_aliases(parent_select, stop_join=enclosing)
    else:
        available_source_aliases, _ = _visible_source_aliases(parent_select)

    if not all(column.table in available_source_aliases for column in external_columns):
        return

    zero_fill = False

    if isinstance(parent_predicate, exp.Exists):
        order = select.args.get("order")
        if (
            select.args.get("having")
            or select.args.get("qualify")
            or any(
                find_in_scope(projection, *exp.SET_RETURNING_FUNCTIONS)
                for projection in select.selects
            )
            or (order and find_in_scope(order, *exp.SET_RETURNING_FUNCTIONS))
            or (distinct_on and find_in_scope(distinct_on, *exp.SET_RETURNING_FUNCTIONS))
        ):
            return

        group = select.args.get("group")
        windows = select.args.get("windows")
        external_col_ids = {id(column) for column in external_columns}
        is_local_agg = functools.partial(
            _is_local_aggregate,
            select=select,
            external_col_ids=external_col_ids,
        )
        has_proj_agg: bool | None = None
        if is_implicit_group_by_all(select):
            has_proj_agg = False
            has_grouping_key = False
            for projection in select.selects:
                if projection_has_aggregate(projection, windows, aggregate_filter=is_local_agg):
                    has_proj_agg = True
                elif find_in_scope(projection, *_SUBQUERY_TYPES):
                    return
                elif find_in_scope(projection, exp.Column, exp.TableColumn):
                    has_grouping_key = True
        else:
            has_grouping_key = bool(group)

        # GROUP BY ALL infers grouping keys only from non-aggregate projections with columns.
        if not has_grouping_key:
            has_distinct_agg = bool(
                distinct_on
                and projection_has_aggregate(distinct_on, windows, aggregate_filter=is_local_agg)
            )
            if (
                (
                    has_proj_agg
                    if has_proj_agg is not None
                    else _has_aggregate_projection(select, aggregate_filter=is_local_agg)
                )
                or _has_order_aggregate(select, aggregate_filter=is_local_agg)
                or has_distinct_agg
            ):
                _replace(parent_predicate, exp.true())
                return
        elif not _is_plain_group(group):
            return
    elif not isinstance(parent_predicate, (exp.All, exp.Any, exp.In)):
        value = select.selects[0]
        group = select.args.get("group")
        if group and not _has_plain_explicit_group(select):
            return

        if (
            select.args.get("qualify")
            or select.args.get("windows")
            or select.args.get("order")
            or distinct_on
            or (not group and select.args.get("having"))
        ):
            return

        if isinstance(value.unalias(), exp.Subquery) or find_in_scope(
            value, exp.Window, *exp.SET_RETURNING_FUNCTIONS
        ):
            return

        if find_in_scope(value, exp.AggFunc):
            projection = value.unalias().unnest()
            if (
                not value.alias
                or len(select.selects) != 1
                or not _is_supported_scalar_aggregate(projection)
            ):
                return

            # Key-grouped COUNT returns scalar NULL when no group matches.
            zero_fill = not group and isinstance(projection, exp.Count)
        elif parent_predicate is not None:
            # Grouping non-aggregate scalar values can suppress multiple-row errors.
            return

    # Joined columns may not be grouped, so keep post-group subqueries correlated.
    parent_group = parent_select.args.get("group")
    if parent_group and _is_post_aggregation(select, parent_select):
        return

    table_alias = next_alias_name()
    keys = []
    eq_count = 0
    external_ids = set()
    seen_predicates: dict[int, exp.Expr] = {}

    # for all external columns in the where statement, find the relevant predicate
    # keys to convert it into a join
    for column in external_columns:
        if not column.table or column.find_ancestor(exp.Where) is not where:
            return

        # The predicate is replaced with TRUE below, which is only sound if its result flows
        # into the WHERE through conjunctions; wrappers like NOT would invert that TRUE.
        predicate = column.find_ancestor(exp.Predicate)
        ancestor = predicate.parent if predicate else None
        while isinstance(ancestor, (exp.And, exp.Paren)):
            ancestor = ancestor.parent

        if ancestor is not where:
            return

        # IS only accepts NULL, TRUE or FALSE on its right side, so that side can't be used as a key
        if isinstance(predicate, exp.Binary) and not isinstance(predicate, exp.Is):
            key = (
                predicate.right
                if any(node is column for node in predicate.left.walk())
                else predicate.left
            )
        else:
            return

        external_ids.add(id(column))
        pred_id = id(predicate)
        if pred_id in seen_predicates:
            if seen_predicates[pred_id] is not key:
                return
            continue
        seen_predicates[pred_id] = key

        keys.append((key, column, predicate))
        eq_count += isinstance(predicate, exp.EQ)

    # Non-EQ predicates are replaced with TRUE in the subquery, so they no longer filter the rows
    # feeding its projections. Their keys are instead collected with ARRAY_AGG per EQ group and
    # re-checked in the outer query with ARRAY_ANY, which is only correct for EXISTS: a projected
    # value like SUM would otherwise be computed over the unfiltered rows
    if not eq_count or (len(keys) > eq_count and not isinstance(parent_predicate, exp.Exists)):
        return

    is_subquery_projection = any(
        node is select.parent
        for node in map(lambda s: s.unalias(), parent_select.selects)
        if isinstance(node, exp.Subquery)
    )

    value = select.selects[0]
    key_aliases = {}
    group_by = []

    for key, _, predicate in keys:
        # The key is projected by the subquery and the other side is moved out of it, so
        # neither can reference columns from the opposite scope
        other_key = predicate.right if key is predicate.left else predicate.left
        if (
            any(id(c) in external_ids for c in key.find_all(exp.Column))
            or any(id(c) not in external_ids for c in other_key.find_all(exp.Column))
            or other_key.find(exp.TableColumn)
        ):
            return

        # if we filter on the value of the subquery, it needs to be unique
        if key == value.this and isinstance(predicate, exp.EQ):
            key_aliases[key] = value.alias
            if key not in group_by:
                group_by.append(key)
        else:
            if key not in key_aliases:
                key_aliases[key] = next_alias_name()
            # all predicates that are equalities must also be in the unique
            # so that we don't do a many to many join
            if isinstance(predicate, exp.EQ) and key not in group_by:
                group_by.append(key)

    # When the subquery is embedded inside a function (e.g. COALESCE, TRIM) in the SELECT list,
    # the ancestor chain contains no Predicate node AND the subquery is not a direct projection.
    if parent_predicate is None and not is_subquery_projection:
        return

    array_keys = [key for key in key_aliases if key not in group_by]
    use_struct = len(array_keys) > 1
    is_exists = isinstance(parent_predicate, exp.Exists)
    if any(is_positional_literal(key) for key in group_by):
        return
    if not is_exists:
        group = select.args.get("group")
        if group and any(
            is_positional_literal(key) or key not in group_by for key in group.expressions
        ):
            return
    needs_array_all = isinstance(parent_predicate, exp.All) and value.this not in group_by
    needs_array_any = bool(array_keys) or (
        isinstance(parent_predicate, (exp.Any, exp.In)) and value.this not in group_by
    )

    # ARRAY_ANY over NULL elements yields UNKNOWN under 3VL (e.g. Presto/Trino ANY_MATCH and
    # sqlglot.executor), which diverges from 2VL EXISTS under NOT EXISTS or SELECT EXISTS.
    # For the default dialect (dialect=None), keep WHERE NOT EXISTS unnested to preserve
    # upstream TPC-H Q21 (`tests/fixtures/optimizer/tpc-h/tpc-h.sql`), while still guarding
    # SELECT/CASE EXISTS and guarding both NOT EXISTS and SELECT EXISTS on explicit dialects.
    if is_exists and array_keys:
        parent_node = parent_predicate.parent
        is_allowed_default_not = (
            not strict_exists_nulls
            and _is_default_dialect(dialect)
            and isinstance(parent_node, exp.Not)
            and _is_in_monotonic_filter(parent_node.parent)
        )
        if not _is_in_monotonic_filter(parent_node) and not is_allowed_default_not:
            return

    if needs_array_all and not _supports_array_all(dialect):
        return
    if needs_array_any and not _supports_array_any(
        dialect, use_struct=use_struct, is_exists=is_exists
    ):
        return
    if use_struct and not _supports_named_struct(dialect):
        return
    if (
        array_keys
        and dialect is not None
        and not dialect.ARRAY_AGG_INCLUDES_NULLS
        and any(
            isinstance(predicate, (exp.NullSafeEQ, exp.NullSafeNEQ))
            for key, _, predicate in keys
            if key not in group_by
        )
    ):
        return

    lambda_var = "_x"
    if needs_array_all or needs_array_any:
        lambda_body_exprs = []
        if isinstance(parent_predicate, (exp.All, exp.Any)):
            lambda_body_exprs.append(other)
        elif isinstance(parent_predicate, exp.In):
            lambda_body_exprs.append(parent_predicate.this)
        if array_keys:
            lambda_body_exprs.extend(
                predicate.right if key is predicate.left else predicate.left
                for key, _, predicate in keys
                if key not in group_by
            )
        lambda_var = _find_lambda_var(
            select,
            parent_select,
            available_source_aliases,
            table_alias,
            lambda_body_exprs,
        )

    # if the value of the subquery is not an agg or a key, we need to collect it into an array
    # so that it can be grouped. For subquery projections, we use a MAX aggregation instead.
    agg_func = exp.Max if is_subquery_projection else exp.ArrayAgg
    if (
        not isinstance(parent_predicate, exp.Exists)
        and not isinstance(value, exp.Subquery)
        and not find_in_scope(value, exp.AggFunc)
        and value.this not in group_by
    ):
        select.select(
            exp.alias_(agg_func(this=value.this), value.alias, quoted=False),
            append=False,
            copy=False,
        )

    # exists queries should not have any selects as it only checks if there are any rows
    # all selects will be added by the optimizer and only used for join keys
    if isinstance(parent_predicate, exp.Exists):
        select.set("expressions", [])
        # These can't change whether any row is returned, but a GROUP BY would break the
        # uniqueness of the join keys below, which is what prevents the join from fanning out
        select.set("group", None)
        select.set("distinct", None)
        select.set("order", None)
        select.set("windows", None)

    for key in group_by:
        # add all keys to the projections of the subquery so that we can use it as a join key
        if isinstance(parent_predicate, exp.Exists) or key != value.this:
            select.select(exp.alias_(key, key_aliases[key]), copy=False)

    if array_keys:
        # Multiple keys are collected as one struct per row, so that all of their predicates are
        # checked against the same row below
        array_alias = next_alias_name() if use_struct else key_aliases[array_keys[0]]
        array_item = (
            exp.Struct(
                expressions=[
                    exp.PropertyEQ(this=exp.to_identifier(key_aliases[key]), expression=key.copy())
                    for key in array_keys
                ]
            )
            if use_struct
            else array_keys[0].copy()
        )
        select.select(
            exp.alias_(exp.ArrayAgg(this=array_item), array_alias, quoted=False), copy=False
        )

    alias: exp.Expr = exp.column(value.alias, table_alias)

    if isinstance(parent_predicate, exp.Exists):
        alias = exp.column(next(key_aliases[key] for key in group_by), table_alias)
        parent_predicate = _replace(parent_predicate, alias.is_(exp.null()).not_())
    elif isinstance(parent_predicate, exp.All):
        assert isinstance(parent_op, exp.Binary)
        assert other is not None
        if value.this in group_by:
            predicate = _rebuild_quantified_op(parent_op, other.copy(), alias)
        else:
            predicate = exp.ArrayAll(
                this=alias,
                expression=exp.Lambda(
                    this=_rebuild_quantified_op(
                        parent_op, other.copy(), exp.to_identifier(lambda_var)
                    ),
                    expressions=[exp.to_identifier(lambda_var)],
                ),
            )
        # ALL is true over an empty set, represented by a missing LEFT JOIN match.
        parent_predicate = _replace(parent_op, exp.paren(alias.is_(exp.null()).or_(predicate)))
    elif isinstance(parent_predicate, exp.Any):
        assert isinstance(parent_op, exp.Binary)
        assert other is not None
        if value.this in group_by:
            predicate = _rebuild_quantified_op(parent_op, other.copy(), alias)
        else:
            predicate = exp.ArrayAny(
                this=alias,
                expression=exp.Lambda(
                    this=_rebuild_quantified_op(
                        parent_op, other.copy(), exp.to_identifier(lambda_var)
                    ),
                    expressions=[exp.to_identifier(lambda_var)],
                ),
            )
        parent_predicate = _replace(parent_op, predicate)
    elif isinstance(parent_predicate, exp.In):
        assert other is not None
        if value.this in group_by:
            parent_predicate = _replace(
                parent_predicate, exp.EQ(this=other.copy(), expression=alias)
            )
        else:
            parent_predicate = _replace(
                parent_predicate,
                exp.ArrayAny(
                    this=alias,
                    expression=exp.Lambda(
                        this=exp.EQ(
                            this=exp.to_identifier(lambda_var),
                            expression=parent_predicate.this.copy(),
                        ),
                        expressions=[exp.to_identifier(lambda_var)],
                    ),
                ),
            )
    else:
        if zero_fill:
            alias = exp.Coalesce(this=alias, expressions=[exp.Literal.number(0)])

        if is_subquery_projection and select.parent.alias:
            alias = exp.alias_(alias, select.parent.alias)

        select.parent.replace(alias)

    array_predicates = []

    for key, _, predicate in keys:
        predicate.replace(exp.true())

        if key in group_by:
            key.replace(exp.column(key_aliases[key], table_alias))
        else:
            key.replace(
                exp.Dot(
                    this=exp.to_identifier(lambda_var),
                    expression=exp.to_identifier(key_aliases[key]),
                )
                if use_struct
                else exp.to_identifier(lambda_var)
            )
            array_predicates.append(predicate)

    if array_predicates:
        # Built as AST rather than a SQL string, because dialect-specific operators such as
        # Postgres' `@>` can't be round-tripped through the default dialect's parser.
        right = exp.ArrayAny(
            this=exp.column(array_alias, table_alias),
            expression=exp.Lambda(
                this=exp.and_(*array_predicates, copy=False),
                expressions=[exp.to_identifier(lambda_var)],
            ),
        )
        parent_predicate = _replace(
            parent_predicate, exp.paren(exp.and_(parent_predicate.copy(), right, copy=False))
        )

    _promote_preceding_comma_joins(parent_select, stop_index=on_clause_join_index)

    group = select.args.get("group")
    parent_select.join(
        select.group_by(
            *(key for key in group_by if not group or key not in group.expressions), copy=False
        ),
        # A grouped key is constant per group, so any predicate on it can be checked in the join
        on=[predicate for key, _, predicate in keys if key in group_by],
        join_type="LEFT",
        join_alias=table_alias,
        copy=False,
    )

    if on_clause_join_index is not None:
        # Move the generated LEFT JOIN before the join that owns the ON clause
        joins = parent_select.args["joins"]
        parent_select.set("joins", joins.pop(), index=on_clause_join_index, overwrite=False)


def _replace(expression: exp.Expr, condition: exp.ExpOrStr) -> exp.Expr:
    return expression.replace(exp.condition(condition))


def _is_plain_group(group: exp.Group) -> bool:
    # Grouping sets can produce a grand total on empty input. AUTO can infer no keys at all.
    return not any(
        group.args.get(arg) for arg in ("grouping_sets", "cube", "rollup", "totals")
    ) and not any(
        isinstance(e, (exp.Rollup, exp.Cube, exp.GroupingSets))
        or is_auto_grouping_element(e)
        or (isinstance(e, exp.Tuple) and not e.expressions)
        for e in group.expressions
    )


def _has_plain_explicit_group(select: exp.Select) -> bool:
    group = select.args.get("group")
    return (
        isinstance(group, exp.Group)
        and bool(group.expressions)
        and not group.args.get("all")
        and _is_plain_group(group)
    )


def _has_subquery_key(select: exp.Select) -> bool:
    # GROUP BY and DISTINCT can require the same expression in two clauses. Hoisting them
    # independently produces different columns, and MAX is never valid in a grouping key.
    group = select.args.get("group")
    if group and (
        group.find(exp.Subquery)
        or any(
            key.is_int or (isinstance(key, exp.Column) and not key.table)
            for key in group.expressions
        )
    ):
        return True
    order = select.args.get("order")
    return bool(select.args.get("distinct") and order and order.find(exp.Subquery))


def _returns_single_row(select: exp.Select) -> bool:
    # A scalar subquery yields NULL on empty input. A CROSS JOIN would drop the outer row.
    if any(
        value and key not in ("expressions", "with_", "from_", "joins", "where")
        for key, value in select.args.items()
    ):
        return False

    has_aggregate = False
    pending = [select.selects[0].unalias()]
    while pending:
        node = pending.pop()
        if isinstance(node, _SCALAR_AGGREGATES) and not node.expressions:
            has_aggregate = True
        elif isinstance(node, (exp.Binary, exp.Neg, exp.Paren)):
            pending.extend(node.iter_expressions())
        elif not isinstance(node, (exp.Subquery, exp.Literal, exp.Null, exp.Boolean)):
            # A projection can itself generate rows, e.g. UNNEST or a user-defined function.
            return False

    return has_aggregate or not any(select.args.get(key) for key in ("from_", "joins", "where"))


def _outer_aggregate_scopes(scopes: list[Scope]) -> set[Scope]:
    # An aggregate in a subquery can group an outer SELECT when its arguments or FILTER
    # refer to that SELECT's rows. Resolve those references before rewriting any siblings.
    owners: set[Scope] = set()
    for scope in scopes:
        if not scope.parent:
            continue
        local_tables = {name for name, _ in scope.references}
        for column in scope.find_all(exp.Column, exp.TableColumn):
            table = column.table if isinstance(column, exp.Column) else column.name
            if table and table in local_tables:
                continue
            aggregate = column.find_ancestor(
                exp.AggFunc, exp.Anonymous, exp.Filter, exp.WithinGroup
            )
            if aggregate is None:
                continue

            aggregate_select = aggregate.parent_select
            current: Scope | None = scope.parent
            aggregate_is_nested = scope.expression is aggregate_select
            while current:
                if any(not table or table == name for name, _ in current.references):
                    if aggregate_is_nested:
                        owners.add(current)
                    if table:
                        break
                aggregate_is_nested = aggregate_is_nested or current.expression is aggregate_select
                current = current.parent
    return owners


def _is_post_aggregation(expression: exp.Expr, select: exp.Select) -> bool:
    # The nearest ordinary aggregate consumes input rows, even inside a window.
    # A window aggregate consumes post-group rows.
    ancestor = expression.find_ancestor(exp.AggFunc, exp.Filter, exp.Select)
    if isinstance(ancestor, exp.Filter):
        ancestor = ancestor.this.unnest()
    if isinstance(ancestor, exp.AggFunc):
        # Look through FILTER, IGNORE NULLS and parentheses for an enclosing window.
        while (
            ancestor.parent is not select
            and ancestor.parent
            and ancestor.arg_key == "this"
            and not isinstance(ancestor.parent, (exp.Func, exp.Window))
        ):
            ancestor = ancestor.parent
        if not (ancestor.arg_key == "this" and isinstance(ancestor.parent, exp.Window)):
            return False

    node: exp.Expr | None = expression
    while node is not None and node.parent is not select:
        node = node.parent
    return node is not None and node.arg_key not in _INPUT_ROW_CLAUSES


def _is_supported_scalar_aggregate(expression: exp.Expr) -> bool:
    expression = expression.unnest()
    if isinstance(expression, _SCALAR_AGGREGATES):
        return True
    if isinstance(expression, exp.Literal):
        return expression.is_number
    if isinstance(expression, exp.Neg):
        operands = [expression.this]
    elif isinstance(expression, (exp.Add, exp.Sub, exp.Mul, exp.Div, exp.IntDiv, exp.Mod, exp.Pow)):
        operands = [expression.this, expression.expression]
    else:
        return False
    # COUNT inside arithmetic would need a non-NULL default for missing keys
    return all(
        not isinstance(operand.unnest(), exp.Count) and _is_supported_scalar_aggregate(operand)
        for operand in operands
    )


def _is_windowed_agg(node: exp.Expr) -> bool:
    cur: exp.Expr = node
    while cur.arg_key == "this" and isinstance(cur.parent, _AGG_WRAPPERS):
        cur = cur.parent
    return isinstance(cur.parent, exp.Window) and cur.arg_key == "this"


def _is_local_aggregate(
    agg: exp.AggFunc,
    *,
    select: exp.Select,
    external_col_ids: set[int],
) -> bool:
    root: exp.Expr = agg
    while root.arg_key == "this" and isinstance(root.parent, _AGG_WRAPPERS):
        root = root.parent

    if find_in_scope(root, *_SUBQUERY_TYPES):
        return False

    if any(node is not agg for node in find_all_in_scope(root, exp.AggFunc)):
        return False

    parent = root.parent
    while parent is not None and parent is not select and not isinstance(parent, _SUBQUERY_TYPES):
        if isinstance(parent, (exp.AggFunc, *_AGG_CLAUSE_WRAPPERS)) and not _is_windowed_agg(
            parent
        ):
            return False
        parent = parent.parent

    has_local = False
    has_external = False
    local_aliases: set[str] | None = None
    for node in find_all_in_scope(root, exp.Column, exp.TableColumn):
        if isinstance(node, exp.TableColumn):
            if local_aliases is None:
                local_aliases, _ = _visible_source_aliases(select)
            if node.name in local_aliases:
                has_local = True
            else:
                has_external = True
        elif id(node) in external_col_ids:
            has_external = True
        elif (
            isinstance(node, exp.Column)
            and not (isinstance(node.parent, exp.Alias) and node.parent.arg_key == "rename")
            and not is_lambda_param(node, root)
        ):
            if not node.table:
                return False
            has_local = True

    return has_local or not has_external


def _has_aggregate_projection(
    select: exp.Select,
    *,
    aggregate_filter: t.Callable[[exp.AggFunc], bool] | None = None,
) -> bool:
    windows = select.args.get("windows")
    return any(
        projection_has_aggregate(projection, windows, aggregate_filter=aggregate_filter)
        for projection in select.selects
    )


def _has_order_aggregate(
    select: exp.Select,
    *,
    aggregate_filter: t.Callable[[exp.AggFunc], bool] | None = None,
) -> bool:
    order = select.args.get("order")
    return order is not None and projection_has_aggregate(
        order, select.args.get("windows"), aggregate_filter=aggregate_filter
    )


def _has_enclosing_limit_or_offset(select: exp.Expr) -> bool:
    parent = select.parent
    while isinstance(parent, exp.Subquery):
        if parent.args.get("limit") or parent.args.get("offset"):
            return True
        parent = parent.parent
    return False


def _other_operand(expression: object) -> exp.Expr | None:
    if isinstance(expression, (exp.Any, exp.All)):
        expression = expression.parent

    if isinstance(expression, (exp.In, exp.Binary)):
        return expression.this

    return None


def _enclosing_clause(expression: exp.Expr, parent_select: exp.Select) -> exp.Expr | None:
    node: exp.Expr | None = expression
    while node is not None and node.parent is not parent_select:
        node = node.parent
    return node


def _is_in_join_on(expression: exp.Expr, join: exp.Join) -> bool:
    node: exp.Expr | None = expression
    while node is not None and node.parent is not join:
        node = node.parent
    return node is not None and node.arg_key == "on"


def _collect_source_aliases(source: exp.Expr, aliases: set[str]) -> None:
    if isinstance(source, exp.Join):
        source = source.this
    if (
        isinstance(source, exp.Lateral)
        and not source.args.get("alias")
        and isinstance(source.this, exp.Expr)
    ):
        source = source.this

    if (
        isinstance(source, exp.Table)
        or not isinstance(source, exp.Subquery)
        or source.args.get("alias")
    ):
        alias_name = source.alias_or_name
        if not alias_name:
            alias_arg = source.args.get("alias")
            if isinstance(alias_arg, exp.TableAlias) and len(alias_arg.columns) == 1:
                alias_name = alias_arg.columns[0].name
        if alias_name:
            aliases.add(alias_name)
    elif isinstance(source.this, exp.Expr):
        _collect_source_aliases(source.this, aliases)

    for pivot in source.args.get("pivots") or ():
        if pivot.alias:
            aliases.add(pivot.alias)

    if not isinstance(source, exp.Query) or (
        isinstance(source, exp.Subquery) and not source.args.get("alias")
    ):
        for join in source.args.get("joins") or ():
            if not join.is_semi_or_anti_join:
                _collect_source_aliases(join, aliases)


def _is_default_dialect(dialect: Dialect | None) -> bool:
    return dialect is None or type(dialect) is Dialect


def _has_generator_base(gen_cls: type[Generator], names: frozenset[str]) -> bool:
    return any(base.__name__ in names for base in gen_cls.__mro__)


def _is_in_monotonic_filter(node: exp.Expr | None) -> bool:
    while isinstance(node, (exp.And, exp.Or, exp.Paren)):
        node = node.parent
    return isinstance(node, (exp.Where, exp.Having, exp.Qualify, exp.Join))


def _rebuild_quantified_op(parent_op: exp.Binary, lhs: exp.Expr, rhs: exp.Expr) -> exp.Binary:
    rebuilt = parent_op.copy()
    rebuilt.set("this", lhs)
    rebuilt.set("expression", rhs)
    return rebuilt


def _promote_preceding_comma_joins(
    parent_select: exp.Select, stop_index: int | None = None
) -> None:
    joins = parent_select.args.get("joins") or []
    limit = len(joins) if stop_index is None else stop_index
    for join in joins[:limit]:
        if is_comma_join(join) and not comma_join_has_tighter_follower(join):
            join.set("kind", "CROSS")


def _visible_source_aliases(
    parent_select: exp.Select, stop_join: exp.Join | None = None
) -> tuple[set[str], bool]:
    aliases: set[str] = set()
    crossed_locked_comma = False
    if parent_from := parent_select.args.get("from_"):
        _collect_source_aliases(parent_from.this, aliases)

    for join in parent_select.args.get("joins") or ():
        if join is stop_join:
            break
        if is_comma_join(join) and comma_join_has_tighter_follower(join):
            aliases.clear()
            crossed_locked_comma = True
        if not join.is_semi_or_anti_join:
            _collect_source_aliases(join, aliases)

    return aliases, crossed_locked_comma


def _supports_array_any(
    dialect: Dialect | None,
    *,
    use_struct: bool,
    is_exists: bool,
) -> bool:
    if _is_default_dialect(dialect):
        return True
    assert dialect is not None
    gen_cls = dialect.generator_class
    if exp.ArrayAny in gen_cls.TRANSFORMS or gen_cls.arrayany_sql is not Generator.arrayany_sql:
        return True
    if not gen_cls.CAN_IMPLEMENT_ARRAY_ANY:
        return False
    # Generator.arrayany_sql lowers to (ARRAY_SIZE(a) = 0 OR ARRAY_SIZE(ARRAY_FILTER(...)) <> 0).
    # Spark/Databricks natively support FILTER(arr, lambda) (exp.ArrayFilter's default name);
    # all other dialects must explicitly implement exp.ArrayFilter (excludes Teradata).
    is_spark = _has_generator_base(gen_cls, _GENERATOR_SPARK_CLASSES)
    if (
        not is_spark
        and exp.ArrayFilter not in gen_cls.TRANSFORMS
        and not hasattr(gen_cls, "arrayfilter_sql")
    ):
        return False
    if _has_generator_base(gen_cls, _GENERATOR_ARRAY_ANY_UNSAFE_NULLS):
        return False
    if not use_struct:
        if _has_generator_base(gen_cls, _GENERATOR_ARRAY_ANY_NO_SCALAR_NULLS):
            return False
        # NULL-skipping ARRAY_AGG (e.g. Spark COLLECT_LIST) produces [] on all-NULL groups,
        # tripping ARRAY_SIZE([]) = 0 -> TRUE. Preserve Spark EXISTS parity (optimizer.sql #77),
        # while guarding correlated IN / ANY.
        if not dialect.ARRAY_AGG_INCLUDES_NULLS and not (is_spark and is_exists):
            return False
    return True


def _supports_array_all(dialect: Dialect | None) -> bool:
    if _is_default_dialect(dialect):
        return True
    assert dialect is not None
    if not dialect.ARRAY_AGG_INCLUDES_NULLS:
        return False
    gen_cls = dialect.generator_class
    return exp.ArrayAll in gen_cls.TRANSFORMS or hasattr(gen_cls, "arrayall_sql")


def _supports_named_struct(dialect: Dialect | None) -> bool:
    if _is_default_dialect(dialect):
        return True
    assert dialect is not None
    return _has_generator_base(dialect.generator_class, _GENERATOR_NAMED_STRUCT_CLASSES)


def _find_lambda_var(
    select: exp.Expr,
    parent_select: exp.Select,
    available_source_aliases: set[str],
    table_alias: str,
    expressions: t.Iterable[exp.Expr | None],
) -> str:
    taken = {name.lower() for name in available_source_aliases if name}
    taken.add(table_alias.lower())

    node: exp.Expr | None = select.parent
    while node is not None and node is not parent_select:
        if isinstance(node, exp.Lambda):
            for param in node.expressions:
                if param.name:
                    taken.add(param.name.lower())
        node = node.parent

    for expr in expressions:
        if expr is None:
            continue
        for child in expr.walk():
            if isinstance(child, exp.Identifier):
                if child.name:
                    taken.add(child.name.lower())
            elif isinstance(child, exp.Column):
                if child.table:
                    taken.add(child.table.lower())
                if child.name:
                    taken.add(child.name.lower())
            elif isinstance(child, exp.TableColumn):
                if child.name:
                    taken.add(child.name.lower())
            elif isinstance(child, exp.Lambda):
                for param in child.expressions:
                    if param.name:
                        taken.add(param.name.lower())

    return find_new_name(taken, "_x")
