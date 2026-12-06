from __future__ import annotations

from collections import Counter
import typing as t

from sqlglot import Schema, expressions as exp
from sqlglot.optimizer.annotate_types import TypeAnnotator
from sqlglot.optimizer.helpers import (
    comma_join_has_tighter_follower,
    enclosing_semi_join,
    has_unqualified_correlated_column,
    is_auto_grouping_element,
    is_comma_join,
    unqualified_having_or_qualify_columns,
    unqualified_tvf_columns,
)
from sqlglot.optimizer.normalize import normalized
from sqlglot.optimizer.scope import Scope, find_in_scope, traverse_scope
from sqlglot.schema import ensure_schema

if t.TYPE_CHECKING:
    from sqlglot._typing import E
    from sqlglot.dialects.dialect import DialectType

_VARIABLE_TEXT_TYPES = frozenset(
    {
        exp.DType.VARCHAR,
        exp.DType.TEXT,
        exp.DType.NVARCHAR,
        exp.DType.TINYTEXT,
        exp.DType.MEDIUMTEXT,
        exp.DType.LONGTEXT,
    }
)

_NAIVE_TIMESTAMP_TYPES = frozenset(
    {
        exp.DType.TIMESTAMP,
        exp.DType.TIMESTAMPNTZ,
    }
)

_VARIABLE_BINARY_TYPES = frozenset(
    {
        exp.DType.VARBINARY,
        exp.DType.BLOB,
        exp.DType.TINYBLOB,
        exp.DType.MEDIUMBLOB,
        exp.DType.LONGBLOB,
    }
)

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


def eliminate_joins(
    expression: E,
    schema: dict[str, object] | Schema | None = None,
    dialect: DialectType = None,
) -> E:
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
        schema: optional database schema used to detect non-injective cross-type join conditions
        dialect: optional SQL dialect for type annotation

    Returns:
        The optimized expression
    """
    ensured_schema = ensure_schema(schema, dialect=dialect)
    annotator: TypeAnnotator | None = None

    def maybe_annotate() -> TypeAnnotator:
        nonlocal annotator
        if annotator is None:
            annotator = TypeAnnotator(
                schema=ensured_schema,
                overwrite_types=not ensured_schema.empty,
            )
            annotator.annotate(expression)
        return annotator

    def annotate_key(key: exp.Expr, key_scope: Scope) -> None:
        if ensured_schema.empty and not _is_concrete_type(key.type):
            maybe_annotate().annotate_expression(key, key_scope)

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
            or has_unqualified_correlated_column(scope, include_self=False)
            or (scope.can_be_correlated and unqualified_having_or_qualify_columns(scope))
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
            if _should_eliminate_join(
                scope, join, alias, maybe_annotate, annotate_key, ensured_schema.empty
            ):
                join.pop()
                scope.remove_source(alias)

    return expression


def _should_eliminate_join(
    scope: Scope,
    join: exp.Join,
    alias: str,
    maybe_annotate: t.Callable[[], TypeAnnotator],
    annotate_key: t.Callable[[exp.Expr, Scope], None],
    has_empty_schema: bool,
) -> bool:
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
            and _is_joined_on_all_unique_outputs(
                scope, inner_source, join, maybe_annotate, annotate_key, has_empty_schema
            )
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

        if child.can_be_correlated and (
            unqualified_tvf_columns(child) or unqualified_having_or_qualify_columns(child)
        ):
            return True

        semi_anti = child.semi_or_anti_join_tables
        if any(name == alias and name not in semi_anti for name, _ in child.references):
            continue

        if any(
            col.text("table").lower() == alias_lower and id(col) not in on_clause_nodes
            for col in child.external_columns
        ):
            return True

        if any(
            tc.name.lower() == alias_lower
            and id(tc) not in on_clause_nodes
            and (tc.name not in semi_anti or enclosing_semi_join(tc, child) != tc.name)
            for tc in child.table_columns
        ):
            return True

        if any(
            isinstance(star, exp.Column)
            and star.table.lower() == alias_lower
            and id(star) not in on_clause_nodes
            and (star.table not in semi_anti or enclosing_semi_join(star, child) != star.table)
            for star in child.stars
        ):
            return True

        stack.extend(
            sub
            for sub in child.subquery_scopes
            if alias not in semi_anti or enclosing_semi_join(sub.expression, child) != alias
        )
        stack.extend(child.set_operation_scopes)

    return False


def _is_concrete_type(dtype: exp.DataType | None) -> bool:
    return dtype is not None and not dtype.is_type(exp.DType.UNKNOWN, exp.DType.NULL)


def _struct_field_types(dtype: exp.DataType) -> list[exp.DataType | None] | None:
    fields: list[exp.DataType | None] = []
    for field in dtype.expressions:
        if isinstance(field, exp.ColumnDef):
            fields.append(field.kind if isinstance(field.kind, exp.DataType) else None)
        elif isinstance(field, exp.DataType):
            fields.append(field)
        else:
            return None
    return fields


def _types_allow_injective_eq(
    source_type: exp.DataType | None,
    join_type: exp.DataType | None,
    *,
    allow_unknown: bool = True,
) -> bool:
    if not _is_concrete_type(source_type) or not _is_concrete_type(join_type):
        return allow_unknown

    assert source_type is not None and join_type is not None
    st = source_type.this
    jt = join_type.this

    if st in exp.DataType.NESTED_TYPES or jt in exp.DataType.NESTED_TYPES:
        if st in exp.DataType.ARRAY_TYPES and jt in exp.DataType.ARRAY_TYPES:
            s_elems = [e for e in source_type.expressions if isinstance(e, exp.DataType)]
            j_elems = [e for e in join_type.expressions if isinstance(e, exp.DataType)]
            return (
                len(s_elems) == 1
                and len(j_elems) == 1
                and _types_allow_injective_eq(s_elems[0], j_elems[0], allow_unknown=False)
            )

        if st == exp.DType.MAP and jt == exp.DType.MAP:
            s_elems = [e for e in source_type.expressions if isinstance(e, exp.DataType)]
            j_elems = [e for e in join_type.expressions if isinstance(e, exp.DataType)]
            return (
                len(s_elems) == 2
                and len(j_elems) == 2
                and _types_allow_injective_eq(s_elems[0], j_elems[0], allow_unknown=False)
                and _types_allow_injective_eq(s_elems[1], j_elems[1], allow_unknown=False)
            )

        if st == exp.DType.STRUCT and jt == exp.DType.STRUCT:
            s_fields = _struct_field_types(source_type)
            j_fields = _struct_field_types(join_type)
            return bool(
                s_fields
                and j_fields
                and len(s_fields) == len(j_fields)
                and all(
                    _types_allow_injective_eq(sf, jf, allow_unknown=False)
                    for sf, jf in zip(s_fields, j_fields)
                )
            )

        return False

    if st == jt:
        return True

    if st in exp.DataType.SIGNED_INTEGER_TYPES and jt in exp.DataType.SIGNED_INTEGER_TYPES:
        return True
    if st in exp.DataType.UNSIGNED_INTEGER_TYPES and jt in exp.DataType.UNSIGNED_INTEGER_TYPES:
        return True
    if st in _VARIABLE_TEXT_TYPES and jt in _VARIABLE_TEXT_TYPES:
        return True
    if st in exp.DataType.FLOAT_TYPES and jt in exp.DataType.FLOAT_TYPES:
        return True
    if st in _NAIVE_TIMESTAMP_TYPES and jt in _NAIVE_TIMESTAMP_TYPES:
        return True
    if st in _VARIABLE_BINARY_TYPES and jt in _VARIABLE_BINARY_TYPES:
        return True

    return False


def _find_selected_source(scope: Scope, table: str) -> tuple[exp.Expr, Scope] | None:
    cur: Scope | None = scope
    while cur is not None:
        selected = cur.selected_sources.get(table)
        if selected is not None:
            ref_node, source = selected
            return (ref_node, source) if isinstance(source, Scope) else None
        cur = cur.parent
    return None


def _scope_output_names(scope: Scope, ref_node: exp.Expr | None = None) -> list[str] | None:
    names = _raw_output_names(scope.expression)
    if names is None:
        return None

    if isinstance(ref_node, (exp.Table, exp.Subquery)):
        ref_columns = ref_node.alias_column_names
    else:
        parent = scope.expression.parent
        ref_columns = parent.alias_column_names if isinstance(parent, exp.Subquery) else []
    outer_columns = scope.outer_columns
    if len(ref_columns) > len(names) or len(outer_columns) > len(names):
        return None

    if outer_columns or ref_columns:
        names = [
            (
                ref_columns[i]
                if i < len(ref_columns) and ref_columns[i]
                else outer_columns[i]
                if i < len(outer_columns) and outer_columns[i]
                else name
            )
            for i, name in enumerate(names)
        ]

    return names


def _scope_any_has_collate(source: Scope, visiting: set[tuple[int, int]]) -> bool:
    key = (id(source), -2)
    if key in visiting:
        return False
    visiting.add(key)
    try:
        if source.expression.find(exp.Collate) is not None:
            return True
        for branch in source.set_operation_scopes:
            if _scope_any_has_collate(branch, visiting):
                return True
        for _, child_src in source.selected_sources.values():
            if isinstance(child_src, Scope) and _scope_any_has_collate(child_src, visiting):
                return True
        return False
    finally:
        visiting.discard(key)


def _scope_index_has_collate(source: Scope, idx: int, visiting: set[tuple[int, int]]) -> bool:
    key = (id(source), idx)
    if key in visiting:
        return False
    visiting.add(key)
    try:
        source_expr = source.expression
        if isinstance(source_expr, exp.Select):
            selects = source_expr.selects
            if any(s.is_star or isinstance(s, exp.Aliases) for s in selects):
                if len(selects) == 1 and selects[0].is_star and len(source.selected_sources) == 1:
                    _, child_src = next(iter(source.selected_sources.values()))
                    return isinstance(child_src, Scope) and _scope_index_has_collate(
                        child_src, idx, visiting
                    )
                if (
                    idx < len(selects)
                    and not selects[idx].is_star
                    and not any(s.is_star or isinstance(s, exp.Aliases) for s in selects[: idx + 1])
                ):
                    return _has_collate(source, selects[idx].unalias(), visiting)
                return _scope_any_has_collate(source, visiting)
            if idx >= len(selects):
                return False
            return _has_collate(source, selects[idx].unalias(), visiting)

        if isinstance(source_expr, exp.SetOperation):
            if source_expr.find(exp.Collate) is not None:
                return True
            set_op_scopes = source.set_operation_scopes
            if not set_op_scopes:
                return False
            if source_expr.args.get("by_name"):
                raw_names = _raw_output_names(source_expr)
                if not raw_names or idx >= len(raw_names):
                    return False
                col_lower = raw_names[idx].lower()
                return any(
                    _scope_column_has_collate(branch, col_lower, None, visiting)
                    for branch in set_op_scopes
                )
            return any(_scope_index_has_collate(branch, idx, visiting) for branch in set_op_scopes)

        return False
    finally:
        visiting.discard(key)


def _scope_column_has_collate(
    source: Scope,
    col_lower: str,
    ref_node: exp.Expr | None,
    visiting: set[tuple[int, int]],
) -> bool:
    names = _scope_output_names(source, ref_node)
    if names is None:
        key = (id(source), -1)
        if key in visiting:
            return False
        visiting.add(key)
        try:
            if source.expression.find(exp.Collate) is not None:
                return True
            for branch in source.set_operation_scopes:
                if _scope_column_has_collate(branch, col_lower, None, visiting):
                    return True
            for child_ref, child_src in source.selected_sources.values():
                if isinstance(child_src, Scope) and _scope_column_has_collate(
                    child_src, col_lower, child_ref, visiting
                ):
                    return True
            return False
        finally:
            visiting.discard(key)

    idx = next((i for i, name in enumerate(names) if name.lower() == col_lower), None)
    if idx is None:
        return False
    return _scope_index_has_collate(source, idx, visiting)


def _find_subquery_scope(scope: Scope, query: exp.Expr) -> Scope | None:
    inner = query.unnest()
    for sub_scope in scope.subquery_scopes:
        if sub_scope.expression is inner or sub_scope.expression == inner:
            return sub_scope
    return None


def _has_collate(
    scope: Scope, expr: exp.Expr, visiting: set[tuple[int, int]] | None = None
) -> bool:
    if expr.find(exp.Collate) is not None:
        return True

    if visiting is None:
        visiting = set()

    for query_node in expr.find_all(exp.Subquery, *exp.UNWRAPPED_QUERIES):
        sub_scope = _find_subquery_scope(scope, query_node)
        if sub_scope is not None and _scope_index_has_collate(sub_scope, 0, visiting):
            return True

    for col in expr.find_all(exp.Column):
        if not col.table:
            continue
        selected = _find_selected_source(scope, col.table)
        if not selected:
            continue
        ref_node, source = selected
        if _scope_column_has_collate(source, col.name.lower(), ref_node, visiting):
            return True

    return False


def _scope_index_types(
    source: Scope,
    idx: int,
    visiting: set[tuple[int, int]],
    memo: dict[tuple[int, int], list[exp.DataType]],
) -> list[exp.DataType]:
    key = (id(source), idx)
    if key in memo:
        return memo[key]
    if key in visiting:
        return []
    visiting.add(key)
    try:
        result: list[exp.DataType] = []
        source_expr = source.expression
        if isinstance(source_expr, exp.Select):
            selects = source_expr.selects
            if any(s.is_star or isinstance(s, exp.Aliases) for s in selects):
                if len(selects) == 1 and selects[0].is_star and len(source.selected_sources) == 1:
                    _, child_src = next(iter(source.selected_sources.values()))
                    if isinstance(child_src, Scope):
                        result.extend(_scope_index_types(child_src, idx, visiting, memo))
                elif (
                    idx < len(selects)
                    and not selects[idx].is_star
                    and not any(s.is_star or isinstance(s, exp.Aliases) for s in selects[: idx + 1])
                ):
                    select = selects[idx]
                    if _is_concrete_type(select.type):
                        assert select.type is not None
                        result.append(select.type)
                    result.extend(_resolve_expr_types(source, select.unalias(), visiting, memo))
            elif idx < len(selects):
                select = selects[idx]
                if _is_concrete_type(select.type):
                    assert select.type is not None
                    result.append(select.type)
                result.extend(_resolve_expr_types(source, select.unalias(), visiting, memo))
        elif isinstance(source_expr, exp.SetOperation):
            set_op_scopes = source.set_operation_scopes
            if source_expr.args.get("by_name"):
                raw_names = _raw_output_names(source_expr)
                if raw_names and idx < len(raw_names):
                    col_lower = raw_names[idx].lower()
                    for branch in set_op_scopes:
                        result.extend(_scope_column_types(branch, col_lower, None, visiting, memo))
            else:
                for branch in set_op_scopes:
                    result.extend(_scope_index_types(branch, idx, visiting, memo))

        deduped: list[exp.DataType] = []
        for dt in result:
            if dt not in deduped:
                deduped.append(dt)
        memo[key] = deduped
        return deduped
    finally:
        visiting.discard(key)


def _scope_column_types(
    source: Scope,
    col_lower: str,
    ref_node: exp.Expr | None,
    visiting: set[tuple[int, int]],
    memo: dict[tuple[int, int], list[exp.DataType]],
) -> list[exp.DataType]:
    names = _scope_output_names(source, ref_node)
    if names is None:
        key = (id(source), -1)
        if key in visiting:
            return []
        visiting.add(key)
        try:
            result: list[exp.DataType] = []
            for branch in source.set_operation_scopes:
                for dt in _scope_column_types(branch, col_lower, None, visiting, memo):
                    if dt not in result:
                        result.append(dt)
            for child_ref, child_src in source.selected_sources.values():
                if isinstance(child_src, Scope):
                    for dt in _scope_column_types(child_src, col_lower, child_ref, visiting, memo):
                        if dt not in result:
                            result.append(dt)
            return result
        finally:
            visiting.discard(key)

    idx = next((i for i, name in enumerate(names) if name.lower() == col_lower), None)
    if idx is None:
        return []
    return _scope_index_types(source, idx, visiting, memo)


def _resolve_expr_types(
    scope: Scope,
    expr: exp.Expr,
    visiting: set[tuple[int, int]] | None = None,
    memo: dict[tuple[int, int], list[exp.DataType]] | None = None,
) -> list[exp.DataType]:
    if visiting is None:
        visiting = set()
    if memo is None:
        memo = {}

    types: list[exp.DataType] = []

    def add_type(dt: exp.DataType | None) -> None:
        if _is_concrete_type(dt):
            assert dt is not None
            if dt not in types:
                types.append(dt)

    add_type(expr.type)

    if isinstance(expr, (exp.Paren, exp.Alias)):
        if expr.this is not None:
            for dt in _resolve_expr_types(scope, expr.this, visiting, memo):
                add_type(dt)
    elif isinstance(expr, (exp.Coalesce, exp.Greatest, exp.Least)):
        for arg in (expr.this, *expr.expressions):
            if isinstance(arg, exp.Expr):
                for dt in _resolve_expr_types(scope, arg, visiting, memo):
                    add_type(dt)
    elif isinstance(expr, exp.If):
        for branch in (expr.args.get("true"), expr.args.get("false")):
            if isinstance(branch, exp.Expr):
                for dt in _resolve_expr_types(scope, branch, visiting, memo):
                    add_type(dt)
    elif isinstance(expr, exp.Case):
        for if_ in expr.args.get("ifs") or ():
            if isinstance(if_, exp.If) and isinstance(branch := if_.args.get("true"), exp.Expr):
                for dt in _resolve_expr_types(scope, branch, visiting, memo):
                    add_type(dt)
        if isinstance(default := expr.args.get("default"), exp.Expr):
            for dt in _resolve_expr_types(scope, default, visiting, memo):
                add_type(dt)
    elif isinstance(expr, exp.Nullif):
        if expr.this is not None:
            for dt in _resolve_expr_types(scope, expr.this, visiting, memo):
                add_type(dt)
    elif isinstance(expr, (exp.Subquery, exp.Query)):
        sub_scope = _find_subquery_scope(scope, expr)
        if sub_scope is not None:
            for dt in _scope_index_types(sub_scope, 0, visiting, memo):
                add_type(dt)
    elif isinstance(expr, exp.Column) and expr.table:
        selected = _find_selected_source(scope, expr.table)
        if selected:
            ref_node, source = selected
            for dt in _scope_column_types(source, expr.name.lower(), ref_node, visiting, memo):
                add_type(dt)

    return types


def _is_joined_on_all_unique_outputs(
    outer_scope: Scope,
    scope: Scope,
    join: exp.Join,
    maybe_annotate: t.Callable[[], TypeAnnotator],
    annotate_key: t.Callable[[exp.Expr, Scope], None],
    has_empty_schema: bool,
) -> bool:
    unique_outputs = _unique_outputs(scope, join)
    if not unique_outputs:
        return False

    maybe_annotate()
    source_keys, join_keys, _ = join_condition(join)
    type_memo: dict[tuple[int, int], list[exp.DataType]] = {}

    # Check both columns and injective equality semantics (no collation override or lossy coercion)
    covered_unique_outputs: set[str] = set()
    for source_key, join_key in zip(source_keys, join_keys):
        if not isinstance(join_key, exp.Column):
            continue
        if source_key.find(*exp.NONDETERMINISTIC_FUNCTIONS, exp.TableSample):
            continue
        if _has_collate(outer_scope, source_key):
            continue
        annotate_key(source_key, outer_scope)
        annotate_key(join_key, outer_scope)
        source_types = _resolve_expr_types(outer_scope, source_key, memo=type_memo)
        join_types: list[exp.DataType] = []
        if _is_concrete_type(join_key.type):
            assert join_key.type is not None
            join_types.append(join_key.type)
        for dt in _scope_column_types(scope, join_key.name.lower(), join.this, set(), type_memo):
            if dt not in join_types:
                join_types.append(dt)
        if not source_types or not join_types:
            if not has_empty_schema:
                continue
        elif not all(_types_allow_injective_eq(st, jt) for st in source_types for jt in join_types):
            continue
        covered_unique_outputs.add(join_key.name)

    remaining_unique_outputs = unique_outputs - covered_unique_outputs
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
    return _scope_output_names(scope, join.this)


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


def _expr_table_names(expression: exp.Expr) -> set[str]:
    tables = exp.column_table_names(expression)
    for table_col in expression.find_all(exp.TableColumn):
        if table_col.name:
            tables.add(table_col.name)
    return tables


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
        left_tables = _expr_table_names(left)
        right_tables = _expr_table_names(right)

        if left_tables == {name} and name not in right_tables:
            join_key.append(left)
            source_key.append(right)
            condition.replace(exp.true())
        elif right_tables == {name} and name not in left_tables:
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
