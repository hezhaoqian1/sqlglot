from __future__ import annotations

import itertools
import typing as t
from collections import defaultdict

from sqlglot import expressions as exp
from sqlglot.helper import find_new_name
from sqlglot.optimizer.scope import Scope, build_scope
from sqlglot._typing import E

if t.TYPE_CHECKING:
    ExistingCTEsMapping = dict[exp.Expr, str]
    TakenNameMapping = dict[str, t.Union[Scope, exp.Expr]]

_DERIVED_TABLE_PRESERVED_ARGS = frozenset(("this", "alias", "joins"))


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

    # All CTE aliases in the root scope are taken
    for scope in root.cte_scopes:
        parent = _find_cte(scope.expression)
        if parent:
            taken[parent.alias] = scope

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

    with_: exp.With | None = root.expression.args.get("with_")
    recursive: bool | None = False
    if with_:
        recursive = with_.args.get("recursive")
        with_exprs: list[exp.CTE] = with_.expressions
        for cte in with_exprs:
            if not cte.alias_column_names:
                existing_ctes[cte.this] = cte.alias
    new_ctes: list[exp.Expr] = []
    unhoisted_ctes: dict[int, set[str]] = defaultdict(set)

    # We're adding more CTEs, but we want to maintain the DAG order.
    # Derived tables within an existing CTE need to come before the existing CTE.
    for cte_scope in root.cte_scopes:
        # Append all the new CTEs from this existing CTE
        for scope in cte_scope.traverse():
            if scope is cte_scope:
                # Don't try to eliminate this CTE itself
                continue
            new_cte = _eliminate(scope, existing_ctes, taken, unhoisted_ctes)
            if new_cte:
                new_ctes.append(new_cte)

        # Append the existing CTE itself
        cte_parent = _find_cte(cte_scope.expression)
        if cte_parent:
            new_ctes.append(cte_parent)

    # Now append the rest
    for scope in itertools.chain(
        root.set_operation_scopes, root.subquery_scopes, root.table_scopes
    ):
        for child_scope in scope.traverse():
            new_cte = _eliminate(child_scope, existing_ctes, taken, unhoisted_ctes)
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


def _cannot_hoist(scope: Scope, unhoisted_ctes: dict[int, set[str]]) -> bool:
    if (
        scope.can_be_correlated
        and scope.external_columns
        and (not scope.sources or any(col.table for col in scope.external_columns))
    ):
        return True

    blocked_names: set[str] = set()
    parent = scope.parent
    while parent is not None:
        if parent.is_cte:
            cte = _find_cte(parent.expression)
            if cte and isinstance(cte.parent, exp.With) and cte.parent.args.get("recursive"):
                blocked_names.add(cte.alias)
        if local_blocked := unhoisted_ctes.get(id(parent)):
            blocked_names.update(local_blocked)
        parent = parent.parent

    if not blocked_names:
        return False

    return any(
        not table.db and table.name in blocked_names
        for table in scope.expression.find_all(exp.Table)
    )


def _eliminate(
    scope: Scope,
    existing_ctes: ExistingCTEsMapping,
    taken: TakenNameMapping,
    unhoisted_ctes: dict[int, set[str]],
) -> exp.Expr | None:
    if scope.is_derived_table:
        if _cannot_hoist(scope, unhoisted_ctes):
            return None
        return _eliminate_derived_table(scope, existing_ctes, taken)

    if scope.is_cte:
        cte = _find_cte(scope.expression)
        is_recursive_cte = (
            cte is not None
            and isinstance(cte.parent, exp.With)
            and bool(cte.parent.args.get("recursive"))
        )
        if is_recursive_cte or _cannot_hoist(scope, unhoisted_ctes):
            if scope.parent and cte and cte.alias:
                unhoisted_ctes[id(scope.parent)].add(cte.alias)
            return None
        return _eliminate_cte(scope, existing_ctes, taken)

    return None


def _eliminate_derived_table(
    scope: Scope, existing_ctes: ExistingCTEsMapping, taken: TakenNameMapping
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

    name, cte = _new_cte(scope, existing_ctes, taken)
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
    scope: Scope, existing_ctes: ExistingCTEsMapping, taken: TakenNameMapping
) -> exp.Expr | None:
    parent = _find_cte(scope.expression)
    if not parent:
        return None
    name, cte = _new_cte(scope, existing_ctes, taken)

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


def _new_cte(
    scope: Scope, existing_ctes: ExistingCTEsMapping, taken: TakenNameMapping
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
    duplicate_cte_alias = None if has_alias_columns else existing_ctes.get(cte_expr)
    name = parent.alias if parent else ""

    if not name:
        name = find_new_name(taken=taken, base="cte")

    if duplicate_cte_alias:
        name = duplicate_cte_alias
    elif taken.get(name):
        name = find_new_name(taken=taken, base=name)

    taken[name] = scope

    if not duplicate_cte_alias:
        if not has_alias_columns:
            existing_ctes[cte_expr] = name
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
