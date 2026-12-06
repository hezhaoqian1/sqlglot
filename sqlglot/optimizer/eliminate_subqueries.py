from __future__ import annotations

import itertools
import typing as t
from collections import defaultdict

from sqlglot import expressions as exp
from sqlglot.helper import find_new_name
from sqlglot.optimizer.helpers import (
    SHADOWED_OUTER_META,
    enclosing_semi_join,
    is_lambda_param,
    unqualified_tvf_columns,
)
from sqlglot.optimizer.scope import Scope, build_scope, walk_in_scope
from sqlglot._typing import E

if t.TYPE_CHECKING:
    ExistingCTEsMapping = dict[exp.Expr, str]
    TakenNameMapping = dict[str, t.Union[Scope, exp.Expr]]

_DERIVED_TABLE_PRESERVED_ARGS = frozenset(("this", "alias", "joins"))


def _is_non_deduplicable_root_cte(cte: exp.CTE, recursive: bool) -> bool:
    if (
        cte.args.get("scalar")
        or cte.args.get("key_expressions")
        or cte.args.get("materialized") is not None
        or not cte.this
    ):
        return True
    if not recursive:
        return False
    alias = cte.alias
    if not alias:
        return False
    alias_lower = alias.lower()
    return any(
        not table.db and table.name.lower() == alias_lower for table in cte.this.find_all(exp.Table)
    )


def _find_cte(expression: exp.Expr) -> exp.CTE | None:
    parent = expression.parent
    while isinstance(parent, exp.Subquery):
        parent = parent.parent
    return parent if isinstance(parent, exp.CTE) else None


def _has_unpreserved_subquery_args(subquery: exp.Subquery) -> bool:
    return any(
        v is not None and k not in _DERIVED_TABLE_PRESERVED_ARGS for k, v in subquery.args.items()
    )


def _parent_subquery_blocks_replace(to_replace: exp.Subquery) -> bool:
    parent = to_replace.parent
    return isinstance(parent, exp.Subquery) and (
        not to_replace.args.get("joins") or not parent.is_wrapper
    )


def eliminate_subqueries(expression: E) -> E:
    """
    Rewrite derived tables as CTES, deduplicating if possible.

    Example:
        >>> import sqlglot
        >>> expression = sqlglot.parse_one("SELECT a FROM (SELECT * FROM x) AS y")
        >>> eliminate_subqueries(expression).sql()
        'WITH y AS (SELECT * FROM x) SELECT a FROM y AS y'

    This also deduplicates common subqueries:
        >>> expression = sqlglot.parse_one("SELECT a FROM (SELECT * FROM x) AS y CROSS JOIN (SELECT * FROM x) AS z")
        >>> eliminate_subqueries(expression).sql()
        'WITH y AS (SELECT * FROM x) SELECT a FROM y AS y CROSS JOIN y AS z'

    Args:
        expression (sqlglot.Expr): expression
    Returns:
        sqlglot.Expr: expression
    """
    if isinstance(expression, exp.Subquery):
        # It's possible to have subqueries at the root, e.g. (SELECT * FROM x) LIMIT 1
        eliminate_subqueries(expression.this)
        return expression

    root = build_scope(expression)

    if not root:
        return expression

    # Map of alias->Scope|Table
    # These are all aliases that are already used in the expression.
    # We don't want to create new CTEs that conflict with these names.
    taken: TakenNameMapping = {}

    # All CTE aliases in the root scope are taken (including non-query scalar/lambda CTEs)
    with_: exp.With | None = root.expression.args.get("with_")
    for scope in root.cte_scopes:
        parent = _find_cte(scope.expression)
        if parent:
            taken[parent.alias] = scope
    if with_:
        for cte_expr in with_.expressions:
            if cte_expr.alias and cte_expr.alias not in taken:
                taken[cte_expr.alias] = root

    # All table names are taken
    for scope in root.traverse():
        taken.update(
            {
                source.name: source
                for _, source in scope.sources.items()
                if isinstance(source, exp.Table)
            }
        )

        for table, source in scope.table_argument_sources():
            if source is table and not table.db:
                taken[table.name] = table

    # Map of Expr->alias
    # Existing CTES in the root expression. We'll use this for deduplication.
    existing_ctes: ExistingCTEsMapping = {}

    recursive: bool | None = with_.args.get("recursive") if with_ else False
    new_ctes: list[exp.Expr] = []
    unhoisted_ctes: dict[int, set[str]] = defaultdict(set)

    cte_scopes_by_cte: dict[int, Scope] = {}
    for cte_scope in root.cte_scopes:
        cte_parent = _find_cte(cte_scope.expression)
        if cte_parent is not None:
            cte_scopes_by_cte[id(cte_parent)] = cte_scope

    # We're adding more CTEs, but we want to maintain the DAG order.
    # Derived tables within an existing CTE need to come before the existing CTE.
    if with_:
        for cte_expr in with_.expressions:
            matched_scope = cte_scopes_by_cte.get(id(cte_expr))
            if matched_scope is None:
                # Non-query CTEs (e.g. ClickHouse scalar/lambda expressions) have no scope in
                # root.cte_scopes; preserve them verbatim in original order.
                new_ctes.append(cte_expr)
                continue

            # Append all the new CTEs from this existing CTE
            for scope in matched_scope.traverse():
                if scope is matched_scope:
                    # Don't try to eliminate this CTE itself
                    continue
                new_cte = _eliminate(scope, root, existing_ctes, taken, unhoisted_ctes)
                if new_cte:
                    new_ctes.append(new_cte)

            # Append the existing CTE itself, then register it for deduplicating later scopes.
            new_ctes.append(cte_expr)
            if (
                isinstance(cte_expr, exp.CTE)
                and not cte_expr.alias_column_names
                and _is_deduplicable_cte(cte_expr.this)
                and not _is_non_deduplicable_root_cte(cte_expr, bool(recursive))
                and cte_expr.this not in existing_ctes
            ):
                existing_ctes[cte_expr.this] = cte_expr.alias

    # Now append the rest
    for scope in itertools.chain(
        root.set_operation_scopes, root.subquery_scopes, root.table_scopes
    ):
        for child_scope in scope.traverse():
            new_cte = _eliminate(child_scope, root, existing_ctes, taken, unhoisted_ctes)
            if new_cte:
                new_ctes.append(new_cte)

    if new_ctes:
        query = expression.expression if isinstance(expression, exp.DDL) else expression
        if not isinstance(query, exp.Query):
            # This can be reached for DMLs, which shouldn't hold the WITH clause; attach it to
            # the root query, which is also where any pre-existing CTEs in `new_ctes` came from
            query = root.expression.unnest()

        query.set("with_", exp.With(expressions=new_ctes, recursive=recursive))

    return expression


def _has_from_source(scope: Scope) -> bool:
    return bool(
        scope.semi_or_anti_join_tables
        or scope.table_scopes
        or scope.derived_tables
        or any(not isinstance(table.parent, exp.TableArgument) for table in scope.tables)
    )


def _has_other_from_source(parent: Scope, cur: Scope) -> bool:
    if parent.semi_or_anti_join_tables:
        return True
    if any(source is not cur for source in parent.table_scopes):
        return True
    if any(dt.unnest() is not cur.expression for dt in parent.derived_tables):
        return True
    return any(
        not isinstance(table.parent, exp.TableArgument)
        and parent.sources.get(table.alias_or_name) is not cur
        for table in parent.tables
    )


def _has_lost_outer_source(scope: Scope, root: Scope) -> bool:
    cur: Scope | None = scope
    while cur and cur is not root and cur.can_be_correlated and cur.parent:
        parent = cur.parent
        if parent.is_udtf:
            if parent.lateral_sources or (
                parent.parent is not None and _has_other_from_source(parent.parent, parent)
            ):
                return True
            cur = parent.parent if parent.can_be_correlated else None
            continue
        if _has_other_from_source(parent, cur):
            return True
        cur = parent
    return False


def _matches_local_source(
    target: Scope,
    col: exp.Column | exp.TableColumn,
    semi_join_name: str | None = None,
    *,
    case_insensitive: bool = False,
) -> bool:
    semi_anti = target.semi_or_anti_join_tables
    if case_insensitive:
        semi_anti_cmp: t.Collection[str] = {s.lower() for s in semi_anti} if semi_anti else ()
        semi_join_cmp = semi_join_name.lower() if semi_join_name is not None else None
    else:
        semi_anti_cmp = semi_anti
        semi_join_cmp = semi_join_name

    if isinstance(col, exp.TableColumn) or not col.db:
        name = col.name if isinstance(col, exp.TableColumn) else col.table
        name_cmp = name.lower() if case_insensitive else name
        if name_cmp in semi_anti_cmp:
            return name_cmp == semi_join_cmp
        if any(
            not isinstance(table.parent, exp.TableArgument)
            and (table.alias_or_name.lower() if case_insensitive else table.alias_or_name)
            == name_cmp
            for table in target.tables
        ):
            return True
        return any(
            (dt.alias.lower() if case_insensitive else dt.alias) == name_cmp
            for dt in target.derived_tables
        ) or any(
            (u.expression.alias.lower() if case_insensitive else u.expression.alias) == name_cmp
            for u in target.udtf_scopes
        )

    root_name = col.parts[0].name
    root_cmp = root_name.lower() if case_insensitive else root_name
    if root_cmp in semi_anti_cmp:
        if root_cmp == semi_join_cmp:
            return True
    else:
        if any(
            (dt.alias.lower() if case_insensitive else dt.alias) == root_cmp
            for dt in target.derived_tables
        ) or any(
            (u.expression.alias.lower() if case_insensitive else u.expression.alias) == root_cmp
            for u in target.udtf_scopes
        ):
            return True

    target_parts = (
        (col.catalog.lower(), col.db.lower(), col.table.lower())
        if case_insensitive
        else (col.catalog, col.db, col.table)
    )
    for table in target.tables:
        if isinstance(table.parent, exp.TableArgument):
            continue
        alias_or_name = table.alias_or_name
        alias_cmp = alias_or_name.lower() if case_insensitive else alias_or_name
        if alias_cmp in semi_anti_cmp and alias_cmp != semi_join_cmp:
            continue
        if alias_cmp == root_cmp:
            return True
        table_parts = (
            (table.catalog.lower(), table.db.lower(), alias_cmp)
            if case_insensitive
            else (table.catalog, table.db, alias_or_name)
        )
        if table_parts == target_parts:
            return True
    return False


def _matches_named_sources(
    allowed: t.Collection[str],
    sources: t.Mapping[str, t.Any],
    semi_anti: t.Collection[str],
    col: exp.Column | exp.TableColumn,
    *,
    case_insensitive: bool = False,
) -> bool:
    if isinstance(col, exp.TableColumn) or not col.db:
        name = col.name if isinstance(col, exp.TableColumn) else col.table
        if name in allowed and name not in semi_anti:
            return True
        if not case_insensitive:
            return False
        name_lower = name.lower()
        return any(k.lower() == name_lower and k not in semi_anti for k in allowed)

    root_name = col.parts[0].name
    if root_name in allowed and root_name not in semi_anti:
        return True
    if case_insensitive:
        root_lower = root_name.lower()
        if any(k.lower() == root_lower and k not in semi_anti for k in allowed):
            return True
        target = (col.catalog.lower(), col.db.lower(), col.table.lower())
        return any(
            name in allowed
            and name not in semi_anti
            and isinstance(src, exp.Table)
            and (src.catalog.lower(), src.db.lower(), src.alias_or_name.lower()) == target
            for name, src in sources.items()
        )
    return any(
        name in allowed
        and name not in semi_anti
        and isinstance(src, exp.Table)
        and (src.catalog, src.db, src.alias_or_name) == (col.catalog, col.db, col.table)
        for name, src in sources.items()
    )


def _matches_lateral_source(
    udtf: Scope, col: exp.Column | exp.TableColumn, *, case_insensitive: bool = False
) -> bool:
    if not udtf.lateral_sources:
        return False
    semi_anti = udtf.parent.semi_or_anti_join_tables if udtf.parent else ()
    return _matches_named_sources(
        udtf.lateral_sources,
        udtf.lateral_sources,
        semi_anti,
        col,
        case_insensitive=case_insensitive,
    )


def _matches_preceding_source(
    dt: Scope, col: exp.Column | exp.TableColumn, *, case_insensitive: bool = False
) -> bool:
    parent = dt.parent
    if not parent or not dt._preceding_sources:
        return False
    return _matches_named_sources(
        dt._preceding_sources,
        parent.sources,
        parent.semi_or_anti_join_tables,
        col,
        case_insensitive=case_insensitive,
    )


def _has_enclosing_preceding_source(scope: Scope, root: Scope) -> bool:
    cur: Scope | None = scope
    while cur is not None and cur is not root:
        if (
            cur.is_derived_table
            and cur._preceding_sources
            and cur.parent is not None
            and (
                not (sa := cur.parent.semi_or_anti_join_tables)
                or not cur._preceding_sources.issubset(sa)
            )
        ):
            return True
        cur = cur.parent
    return False


def _matches_enclosing_source(scope: Scope, root: Scope, col: exp.Column | exp.TableColumn) -> bool:
    cur: Scope | None = scope
    while cur is not None and cur is not root:
        if cur.is_derived_table and _matches_preceding_source(cur, col, case_insensitive=True):
            return True
        parent = cur.parent
        if parent is None:
            break
        if cur.is_udtf and _matches_lateral_source(cur, col, case_insensitive=True):
            return True
        if (
            cur.is_subquery
            and not parent.is_udtf
            and _matches_local_source(
                parent, col, enclosing_semi_join(cur.expression, parent), case_insensitive=True
            )
        ):
            return True
        cur = parent
    return False


def _is_internal_source(
    child: Scope,
    scope: Scope,
    col: exp.Column | exp.TableColumn,
    *,
    implicit_lateral: bool = False,
) -> bool:
    if _matches_local_source(child, col, enclosing_semi_join(col, child)):
        return True
    if child is not scope and child.is_udtf and _matches_lateral_source(child, col):
        return True

    cur = child
    while cur is not scope and cur.parent is not None:
        parent = cur.parent
        if implicit_lateral and cur.is_derived_table:
            if _matches_preceding_source(cur, col):
                return True
        elif cur.is_subquery:
            if parent.is_udtf:
                if _matches_lateral_source(parent, col):
                    return True
            elif _matches_local_source(parent, col, enclosing_semi_join(cur.expression, parent)):
                return True
        cur = parent
    return False


def _has_internal_from_source(child: Scope, scope: Scope) -> bool:
    if _has_from_source(child):
        return True
    if child is not scope and child.is_udtf and child.lateral_sources:
        return True

    cur = child
    while cur is not scope and cur.parent is not None:
        parent = cur.parent
        if cur.is_subquery:
            if parent.is_udtf:
                if parent.lateral_sources:
                    return True
            elif _has_other_from_source(parent, cur):
                return True
        cur = parent
    return False


def _lost_outer_select_aliases(scope: Scope, root: Scope) -> tuple[bool, set[str]]:
    aliases: set[str] = set()
    cur: Scope | None = scope
    while cur and cur is not root and cur.can_be_correlated and cur.parent:
        parent = cur.parent
        if parent.is_udtf:
            cur = parent.parent if parent.can_be_correlated else None
            continue
        if cur.is_subquery and isinstance(parent.expression, exp.Query):
            for name in parent.expression.named_selects:
                if name == "*":
                    return True, aliases
                if name:
                    aliases.add(name.lower())
        cur = parent
    return False, aliases


def _unqualified_having_or_qualify_cols(scope: Scope) -> list[exp.Column]:
    if not isinstance(scope.expression, exp.Select):
        return []
    cols: list[exp.Column] = []
    for clause in (scope.expression.args.get("having"), scope.expression.args.get("qualify")):
        if not clause:
            continue
        for node in walk_in_scope(clause):
            if (
                isinstance(node, exp.Column)
                and not node.table
                and not (isinstance(node.parent, exp.Alias) and node.parent.arg_key == "rename")
                and not is_lambda_param(node, clause)
            ):
                cols.append(node)
    return cols


def _has_external_correlation(scope: Scope, root: Scope) -> bool:
    implicit_lateral = not scope.can_be_correlated
    if implicit_lateral and not _has_enclosing_preceding_source(scope, root):
        return False

    has_lost_outer: bool | None = None
    lost_select_aliases: tuple[bool, set[str]] | None = None

    def _loses_outer() -> bool:
        nonlocal has_lost_outer
        if has_lost_outer is None:
            has_lost_outer = _has_lost_outer_source(scope, root)
        return has_lost_outer

    def _loses_select_alias(names: set[str]) -> bool:
        nonlocal lost_select_aliases
        if lost_select_aliases is None:
            lost_select_aliases = _lost_outer_select_aliases(scope, root)
        has_star, aliases = lost_select_aliases
        return has_star or bool(names & aliases)

    stack = [scope]
    while stack:
        cur = stack.pop()
        if cur is not scope:
            if cur.is_cte:
                cte = _find_cte(cur.expression)
                if cte and cte.parent is None:
                    continue
            elif cur.is_derived_table:
                parent_node = cur.expression.parent
                while isinstance(parent_node, exp.Subquery):
                    parent_node = parent_node.parent
                if parent_node is None or (
                    isinstance(parent_node, exp.CTE) and parent_node.parent is None
                ):
                    continue

        stop = cur.parent.expression if cur.parent else None
        wrapper: exp.Expr = cur.expression
        while (
            wrapper.arg_key == "this"
            and isinstance(wrapper.parent, exp.Subquery)
            and wrapper.parent is not stop
        ):
            wrapper = wrapper.parent
            sub_with = wrapper.args.get("with_")
            if isinstance(sub_with, exp.With):
                for sub_col in sub_with.find_all(exp.Column, exp.TableColumn):
                    if sub_col.meta_get(SHADOWED_OUTER_META):
                        return True
                    if isinstance(sub_col, exp.Column) and not sub_col.table:
                        if not is_lambda_param(sub_col, sub_with):
                            return True
                    elif isinstance(
                        sub_col, (exp.Column, exp.TableColumn)
                    ) and _matches_enclosing_source(scope, root, sub_col):
                        return True

        unqualified_names: set[str] = set()
        col_index = cur.column_index
        for col in cur.columns:
            if id(col) not in col_index:
                continue
            if col.meta_get(SHADOWED_OUTER_META):
                return True
            if col.table:
                if not _is_internal_source(cur, scope, col, implicit_lateral=implicit_lateral) and (
                    not implicit_lateral or _matches_enclosing_source(scope, root, col)
                ):
                    return True
            else:
                unqualified_names.add(col.name.lower())

        for table_col in cur.table_columns:
            if table_col.meta_get(SHADOWED_OUTER_META):
                return True
            if not _is_internal_source(
                cur, scope, table_col, implicit_lateral=implicit_lateral
            ) and (not implicit_lateral or _matches_enclosing_source(scope, root, table_col)):
                return True

        for extra_col in itertools.chain(
            _unqualified_having_or_qualify_cols(cur), unqualified_tvf_columns(cur)
        ):
            if extra_col.meta_get(SHADOWED_OUTER_META):
                return True
            unqualified_names.add(extra_col.name.lower())

        if unqualified_names and (
            not _has_internal_from_source(cur, scope)
            or (not implicit_lateral and (_loses_outer() or _loses_select_alias(unqualified_names)))
        ):
            return True

        for child in itertools.chain(
            cur.cte_scopes,
            cur.derived_table_scopes,
            cur.subquery_scopes,
            cur.udtf_scopes,
            cur.set_operation_scopes,
        ):
            if implicit_lateral or child.can_be_correlated:
                stack.append(child)

    return False


def _cannot_hoist(
    scope: Scope,
    root: Scope,
    unhoisted_ctes: dict[int, set[str]],
    extra_unhoisted: dict[int, set[str]] | None = None,
) -> bool:
    if _has_external_correlation(scope, root):
        return True

    blocked_names: set[str] = set()
    parent = scope.parent
    while parent is not None:
        if parent.is_cte:
            cte = _find_cte(parent.expression)
            if (
                cte
                and cte.alias
                and isinstance(cte.parent, exp.With)
                and cte.parent.args.get("recursive")
            ):
                blocked_names.add(cte.alias.lower())
        pid = id(parent)
        if local_blocked := unhoisted_ctes.get(pid):
            blocked_names.update(local_blocked)
        if extra_unhoisted and (extra_blocked := extra_unhoisted.get(pid)):
            blocked_names.update(extra_blocked)
        parent = parent.parent

    if not blocked_names:
        return False

    return any(
        not table.db and table.name.lower() in blocked_names
        for table in scope.expression.find_all(exp.Table)
    )


def _is_non_hoistable_cte(cte: exp.CTE) -> bool:
    return (
        bool(cte.args.get("scalar"))
        or bool(cte.args.get("key_expressions"))
        or (isinstance(cte.parent, exp.With) and bool(cte.parent.args.get("recursive")))
    )


def _shadowed_cte_names(
    scope: Scope, root: Scope, unhoisted_ctes: dict[int, set[str]]
) -> set[str] | None:
    if scope.parent is None or scope.parent is root:
        return None
    shadowed: set[str] = set()
    extra_unhoisted: dict[int, set[str]] = {}
    processed: set[int] = set()
    self_cte = _find_cte(scope.expression) if scope.is_cte else None

    def _add_local_with(target: Scope) -> None:
        if target is root:
            return
        tid = id(target)
        if tid in processed:
            return
        processed.add(tid)
        existing_blocked = unhoisted_ctes.get(tid)
        if existing_blocked:
            shadowed.update(existing_blocked)
        stop = target.parent.expression if target.parent else None
        node: exp.Expr | None = target.expression
        while node is not None and node is not stop:
            with_ = node.args.get("with_")
            if isinstance(with_, exp.With):
                if node is not target.expression:
                    for cte in with_.expressions:
                        if cte is not self_cte and cte.alias:
                            alias_lower = cte.alias.lower()
                            shadowed.add(alias_lower)
                            extra_unhoisted.setdefault(tid, set()).add(alias_lower)
                else:
                    cte_scopes_by_id = {
                        id(c): cs
                        for cs in target.cte_scopes
                        if (c := _find_cte(cs.expression)) is not None
                    }
                    for cte in with_.expressions:
                        if cte is self_cte or not cte.alias:
                            continue
                        alias_lower = cte.alias.lower()
                        if existing_blocked and alias_lower in existing_blocked:
                            continue
                        cte_scope = cte_scopes_by_id.get(id(cte))
                        if (
                            cte_scope is None
                            or _is_non_hoistable_cte(cte)
                            or _cannot_hoist(cte_scope, root, unhoisted_ctes, extra_unhoisted)
                        ):
                            shadowed.add(alias_lower)
                            extra_unhoisted.setdefault(tid, set()).add(alias_lower)
            parent = node.parent
            node = parent if isinstance(parent, exp.Subquery) and node.arg_key == "this" else None

    ancestors: list[Scope] = []
    cur: Scope | None = scope.parent
    while cur is not None and cur is not root:
        ancestors.append(cur)
        cur = cur.parent

    for anc in reversed(ancestors):
        if anc.is_cte:
            parent_cte = _find_cte(anc.expression)
            if (
                parent_cte
                and isinstance(parent_cte.parent, exp.With)
                and parent_cte.parent.args.get("recursive")
            ):
                for sibling_cte in parent_cte.parent.expressions:
                    if sibling_cte.alias:
                        shadowed.add(sibling_cte.alias.lower())
        _add_local_with(anc)

    if scope.is_cte:
        for child_scope in scope.parent.traverse():
            if child_scope is scope or child_scope is scope.parent:
                continue
            refs_scope = any(
                source is scope for _, source in child_scope.table_argument_sources()
            ) or any(
                isinstance(table, exp.Table) and child_scope.sources.get(ref_name) is scope
                for ref_name, table in child_scope.references
            )
            if not refs_scope:
                continue
            desc_path: list[Scope] = []
            desc: Scope | None = child_scope
            while desc is not None and desc is not scope.parent:
                desc_path.append(desc)
                desc = desc.parent
            for node_scope in reversed(desc_path):
                _add_local_with(node_scope)

    return shadowed or None


def _eliminate(
    scope: Scope,
    root: Scope,
    existing_ctes: ExistingCTEsMapping,
    taken: TakenNameMapping,
    unhoisted_ctes: dict[int, set[str]],
) -> exp.Expr | None:
    if scope.is_derived_table:
        if _cannot_hoist(scope, root, unhoisted_ctes):
            return None
        shadowed = _shadowed_cte_names(scope, root, unhoisted_ctes)
        return _eliminate_derived_table(scope, existing_ctes, taken, shadowed)

    if scope.is_cte:
        cte = _find_cte(scope.expression)
        is_non_hoistable_cte = cte is not None and _is_non_hoistable_cte(cte)
        if is_non_hoistable_cte or _cannot_hoist(scope, root, unhoisted_ctes):
            if scope.parent and cte and cte.alias:
                unhoisted_ctes[id(scope.parent)].add(cte.alias.lower())
            return None
        shadowed = _shadowed_cte_names(scope, root, unhoisted_ctes)
        return _eliminate_cte(scope, existing_ctes, taken, shadowed)

    return None


def _eliminate_derived_table(
    scope: Scope,
    existing_ctes: ExistingCTEsMapping,
    taken: TakenNameMapping,
    shadowed: set[str] | None,
) -> exp.Expr | None:
    # This makes sure that we don't:
    # - drop the "pivot" arg from a pivoted subquery
    # - eliminate a lateral correlated subquery
    parent_scope = scope.parent
    if not parent_scope or parent_scope.pivots or isinstance(parent_scope.expression, exp.Lateral):
        return None

    expr_parent = scope.expression.parent
    if not isinstance(expr_parent, exp.Subquery) or expr_parent is parent_scope.expression:
        # In the latter case the wrapper is the parent scope's root, e.g., the FROM clause
        # of a DML statement or a parenthesized DDL source, not one of its derived tables
        return None

    # Get rid of redundant exp.Subquery expressions, i.e. those that are just used as wrappers
    to_replace = expr_parent.unwrap()
    if _has_unpreserved_subquery_args(to_replace) or _parent_subquery_blocks_replace(to_replace):
        return None

    name, cte = _new_cte(scope, existing_ctes, taken, shadowed)
    alias_expr = to_replace.args.get("alias")
    if isinstance(alias_expr, exp.TableAlias) and alias_expr.columns:
        table_alias = alias_expr.copy()
        if not table_alias.this:
            table_alias.set("this", exp.to_identifier(name))
        table: exp.Expr = exp.table_(name)
        table.set("alias", table_alias)
    else:
        table = exp.alias_(exp.table_(name), alias=to_replace.alias or name)
    table.set("joins", to_replace.args.get("joins"))

    to_replace.replace(table)

    return cte


def _eliminate_cte(
    scope: Scope,
    existing_ctes: ExistingCTEsMapping,
    taken: TakenNameMapping,
    shadowed: set[str] | None,
) -> exp.Expr | None:
    parent = _find_cte(scope.expression)
    if not parent:
        return None
    name, cte = _new_cte(scope, existing_ctes, taken, shadowed)

    with_ = parent.parent
    parent.pop()
    if with_ and not with_.expressions:
        with_.pop()

    # Rename references to this CTE
    if not scope.parent:
        return cte
    for child_scope in scope.parent.traverse():
        for arg, source in child_scope.table_argument_sources():
            if source is scope:
                arg.set("this", exp.to_identifier(name))
        for ref_name, table in child_scope.references:
            if isinstance(table, exp.Table) and child_scope.sources.get(ref_name) is scope:
                alias_expr = table.args.get("alias")
                if isinstance(alias_expr, exp.TableAlias):
                    if not alias_expr.this:
                        alias_expr.set("this", exp.to_identifier(table.alias_or_name))
                else:
                    table.set("alias", exp.TableAlias(this=exp.to_identifier(table.alias_or_name)))
                table.set("this", exp.to_identifier(name))

    return cte


def _is_deduplicable_cte(cte_expr: exp.Expr) -> bool:
    return not cte_expr.find(*exp.NONDETERMINISTIC_FUNCTIONS, exp.TableSample)


def _new_cte(
    scope: Scope,
    existing_ctes: ExistingCTEsMapping,
    taken: TakenNameMapping,
    shadowed: set[str] | None = None,
) -> tuple[str, exp.Expr | None]:
    """
    Returns:
        tuple of (name, cte)
        where `name` is a new name for this CTE in the root scope and `cte` is a new CTE instance.
        If this CTE duplicates an existing CTE, `cte` will be None.
    """
    cte_node = _find_cte(scope.expression)
    parent: exp.Expr | None = cte_node or scope.expression.parent
    cte_expr = cte_node.this if cte_node else scope.expression
    cte_alias = cte_node.args.get("alias") if cte_node else None
    has_alias_columns = isinstance(cte_alias, exp.TableAlias) and bool(cte_alias.columns)
    has_materialized_hint = bool(cte_node and cte_node.args.get("materialized") is not None)
    deduplicable = (
        not has_alias_columns and not has_materialized_hint and _is_deduplicable_cte(cte_expr)
    )
    duplicate_cte_alias = existing_ctes.get(cte_expr) if deduplicable else None
    if duplicate_cte_alias and shadowed and duplicate_cte_alias.lower() in shadowed:
        duplicate_cte_alias = None
    name = parent.alias if parent else ""
    base = name or "cte"

    if not name:
        name = find_new_name(taken=taken, base=base)

    if duplicate_cte_alias:
        name = duplicate_cte_alias
    elif name in taken or (shadowed and name.lower() in shadowed):
        if shadowed:
            taken_lower = {k.lower() for k in taken}
            suffix = 2
            while name.lower() in taken_lower or name.lower() in shadowed:
                name = f"{base}_{suffix}"
                suffix += 1
        else:
            name = find_new_name(taken=taken, base=name)

    taken[name] = scope

    if not duplicate_cte_alias:
        if deduplicable:
            existing_ctes.setdefault(cte_expr, name)
        if has_alias_columns and isinstance(cte_alias, exp.TableAlias):
            new_alias = cte_alias.copy()
            new_alias.set("this", exp.to_identifier(name))
        else:
            new_alias = exp.TableAlias(this=exp.to_identifier(name))
        cte = exp.CTE(this=cte_expr, alias=new_alias)
        if cte_node and (materialized := cte_node.args.get("materialized")) is not None:
            cte.set("materialized", materialized)
    else:
        cte = None
    return name, cte
