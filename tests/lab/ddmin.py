from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import TypeVar

import sqlglot
from sqlglot import ErrorLevel, exp
from sqlglot.dialects.dialect import DialectType

T = TypeVar("T")

_OPTIONAL_CLAUSES: tuple[str, ...] = (
    "order",
    "limit",
    "offset",
    "having",
    "qualify",
    "group",
    "distinct",
    "where",
    "windows",
    "prewhere",
    "sample",
    "laterals",
    "hint",
    "locks",
)


@dataclasses.dataclass(frozen=True)
class MinimizeResult:
    original_sql: str
    minimized_sql: str
    original_len: int
    minimized_len: int
    original_nodes: int
    minimized_nodes: int
    steps: int
    cache_hits: int


def count_ast_nodes(expr: exp.Expr) -> int:
    return sum(1 for _ in expr.walk())


def ddmin_list(
    items: Sequence[T],
    predicate: Callable[[list[T]], bool],
    min_size: int = 0,
) -> list[T]:
    """Classic Zeller ddmin algorithm finding a 1-minimal failing sublist.

    Assumes ``predicate(list(items))`` is ``True`` (or returns ``list(items)`` if
    already at/below ``min_size``).
    """
    current = list(items)
    if len(current) <= min_size:
        return current

    n = 2
    while len(current) > min_size:
        size = len(current)
        if n > size:
            n = size
        base, rem = divmod(size, n)

        boundaries: list[tuple[int, int]] = []
        pos = 0
        for idx in range(n):
            chunk_len = base + (1 if idx < rem else 0)
            boundaries.append((pos, pos + chunk_len))
            pos += chunk_len

        reduced = False

        # 1. Try reducing directly to a single chunk (O(log N) on single-element causes)
        if n > 1:
            for start, end in boundaries:
                chunk = current[start:end]
                if len(chunk) >= min_size and len(chunk) < size and predicate(chunk):
                    current = chunk
                    n = 2
                    reduced = True
                    break
        if reduced:
            continue

        # 2. Try removing a chunk (testing each complement)
        for start, end in boundaries:
            complement = current[:start] + current[end:]
            if len(complement) >= min_size and len(complement) < size and predicate(complement):
                current = complement
                n = max(n - 1, 2)
                reduced = True
                break
        if reduced:
            continue

        # 3. Increase granularity until n == len(current) (1-minimal fixpoint)
        if n < size:
            n = min(size, n * 2)
        else:
            break

    return current


class _BudgetedPredicate:
    """Memoizing, step-budgeted SQL failure predicate wrapper."""

    def __init__(
        self,
        predicate: Callable[[str], bool],
        read: DialectType,
        max_steps: int,
        verify_parse: bool,
    ) -> None:
        self._predicate = predicate
        self._read = read
        self._max_steps = max_steps
        self._verify_parse = verify_parse
        self._cache: dict[str, bool] = {}
        self.steps = 0
        self.cache_hits = 0

    def has_budget(self) -> bool:
        return self.steps < self._max_steps

    def test(self, sql: str) -> bool:
        if not sql or not sql.strip():
            return False
        cached = self._cache.get(sql)
        if cached is not None:
            self.cache_hits += 1
            return cached
        if not self.has_budget():
            return False
        if self._verify_parse:
            try:
                sqlglot.parse_one(sql, read=self._read, error_level=ErrorLevel.RAISE)
            except Exception:
                self._cache[sql] = False
                return False
        self.steps += 1
        try:
            result = bool(self._predicate(sql))
        except Exception:
            result = False
        self._cache[sql] = result
        return result


def _safe_sql(expr: exp.Expr, write: DialectType) -> str | None:
    try:
        return expr.sql(dialect=write)
    except Exception:
        return None


def _ast_size_key(expr: exp.Expr, sql: str) -> tuple[int, int]:
    return (count_ast_nodes(expr), len(sql))


def _replace_at_path(
    root: exp.Expr, path: tuple[tuple[str, int | None], ...], new: exp.Expr
) -> exp.Expr:
    clone = root.copy()
    target: exp.Expr = clone
    for key, index in path:
        child = target.args.get(key)
        if index is not None:
            if not isinstance(child, list) or index >= len(child):
                return clone
            target = child[index]
        else:
            if not isinstance(child, exp.Expr):
                return clone
            target = child
    if target is clone:
        return new
    target.replace(new)
    return clone


def _node_path(node: exp.Expr) -> tuple[tuple[str, int | None], ...]:
    parts: list[tuple[str, int | None]] = []
    cur: exp.Expr | None = node
    while cur is not None and cur.parent is not None:
        key = cur.arg_key
        if key is None:
            break
        parts.append((key, cur.index))
        cur = cur.parent
    parts.reverse()
    return tuple(parts)


def _node_at_path(root: exp.Expr, path: tuple[tuple[str, int | None], ...]) -> exp.Expr | None:
    cur: exp.Expr = root
    for key, index in path:
        child = cur.args.get(key)
        if index is not None:
            if not isinstance(child, list) or index >= len(child):
                return None
            item = child[index]
            if not isinstance(item, exp.Expr):
                return None
            cur = item
        else:
            if not isinstance(child, exp.Expr):
                return None
            cur = child
    return cur


def _pass_statement_and_ctes(
    ast: exp.Expr, write: DialectType, budget: _BudgetedPredicate
) -> tuple[exp.Expr, bool]:
    changed = False

    # 1a. Try promoting inner queries (set-op branches, CTE bodies, derived tables) directly to root
    promoted: list[exp.Expr] = []
    if isinstance(ast, exp.SetOperation):
        if ast.this is not None:
            promoted.append(ast.this.unnest())
        if ast.expression is not None:
            promoted.append(ast.expression.unnest())
    for query in ast.find_all(exp.Query):
        if query is not ast:
            promoted.append(query)

    cur_nodes = count_ast_nodes(ast)
    promoted.sort(key=count_ast_nodes)
    for cand in promoted:
        if not budget.has_budget():
            return ast, changed
        if count_ast_nodes(cand) >= cur_nodes:
            continue
        cand_sql = _safe_sql(cand, write)
        if cand_sql and budget.test(cand_sql):
            return cand.copy(), True

    # 1b. Prune CTEs in any WITH clause via ddmin_list
    with_paths = [_node_path(w) for w in ast.find_all(exp.With)]
    for path in with_paths:
        if not budget.has_budget():
            break
        with_node = _node_at_path(ast, path)
        if not isinstance(with_node, exp.With) or not with_node.expressions:
            continue

        ctes = list(with_node.expressions)

        def _test_ctes(subset: list[exp.CTE], p: tuple[tuple[str, int | None], ...] = path) -> bool:
            if not budget.has_budget():
                return False
            clone = ast.copy()
            w = _node_at_path(clone, p)
            if not isinstance(w, exp.With):
                return False
            if not subset:
                if w.parent is not None and w.arg_key is not None:
                    w.parent.set(w.arg_key, None)
                else:
                    return False
            else:
                w.set("expressions", [c.copy() for c in subset])
            cand_sql = _safe_sql(clone, write)
            return bool(cand_sql and budget.test(cand_sql))

        kept = ddmin_list(ctes, _test_ctes, min_size=0)
        if len(kept) < len(ctes):
            clone = ast.copy()
            w = _node_at_path(clone, path)
            if isinstance(w, exp.With):
                if not kept and w.parent is not None and w.arg_key is not None:
                    w.parent.set(w.arg_key, None)
                else:
                    w.set("expressions", [c.copy() for c in kept])
                ast = clone
                changed = True

    return ast, changed


def _pass_clauses(
    ast: exp.Expr, write: DialectType, budget: _BudgetedPredicate
) -> tuple[exp.Expr, bool]:
    changed = False
    query_paths = [_node_path(q) for q in ast.find_all(exp.Query, exp.Subquery)]

    for path in query_paths:
        if not budget.has_budget():
            break
        node = _node_at_path(ast, path)
        if node is None:
            continue
        for clause in _OPTIONAL_CLAUSES:
            if not budget.has_budget():
                break
            if node.args.get(clause) is None:
                continue
            clone = ast.copy()
            target = _node_at_path(clone, path)
            if target is None:
                continue
            target.set(clause, None)
            cand_sql = _safe_sql(clone, write)
            if cand_sql and budget.test(cand_sql):
                ast = clone
                node = _node_at_path(ast, path)
                changed = True
                if node is None:
                    break

    return ast, changed


def _pass_joins(
    ast: exp.Expr, write: DialectType, budget: _BudgetedPredicate
) -> tuple[exp.Expr, bool]:
    changed = False
    select_paths = [_node_path(s) for s in ast.find_all(exp.Select) if s.args.get("joins")]

    for path in select_paths:
        if not budget.has_budget():
            break
        sel = _node_at_path(ast, path)
        if not isinstance(sel, exp.Select):
            continue
        joins = list(sel.args.get("joins") or [])
        if not joins:
            continue

        def _test_joins(
            subset: list[exp.Join], p: tuple[tuple[str, int | None], ...] = path
        ) -> bool:
            if not budget.has_budget():
                return False
            clone = ast.copy()
            target = _node_at_path(clone, p)
            if not isinstance(target, exp.Select):
                return False
            target.set("joins", [j.copy() for j in subset])
            cand_sql = _safe_sql(clone, write)
            return bool(cand_sql and budget.test(cand_sql))

        kept = ddmin_list(joins, _test_joins, min_size=0)
        if len(kept) < len(joins):
            clone = ast.copy()
            target = _node_at_path(clone, path)
            if isinstance(target, exp.Select):
                target.set("joins", [j.copy() for j in kept])
                ast = clone
                changed = True

    # Try simplifying derived-table joins to their underlying table or dropping outer side
    join_paths = [_node_path(j) for j in ast.find_all(exp.Join)]
    for path in join_paths:
        if not budget.has_budget():
            break
        join_node = _node_at_path(ast, path)
        if not isinstance(join_node, exp.Join):
            continue

        # Simplify LEFT/RIGHT/FULL -> plain JOIN if still failing
        if join_node.args.get("side"):
            clone = ast.copy()
            j_copy = _node_at_path(clone, path)
            if isinstance(j_copy, exp.Join):
                j_copy.set("side", None)
                cand_sql = _safe_sql(clone, write)
                if cand_sql and budget.test(cand_sql):
                    ast = clone
                    join_node = _node_at_path(ast, path)
                    changed = True
                    if not isinstance(join_node, exp.Join):
                        continue

        # Replace derived-table join with its inner FROM table (keeping alias) if still failing
        if isinstance(join_node.this, exp.Subquery) and isinstance(join_node.this.this, exp.Select):
            inner_from = join_node.this.this.args.get("from_")
            if isinstance(inner_from, exp.From) and isinstance(inner_from.this, exp.Table):
                clone = ast.copy()
                j_copy = _node_at_path(clone, path)
                if isinstance(j_copy, exp.Join) and isinstance(j_copy.this, exp.Subquery):
                    tbl = inner_from.this.copy()
                    sub_alias = j_copy.this.args.get("alias")
                    if sub_alias is not None:
                        tbl.set("alias", sub_alias.copy())
                    j_copy.set("this", tbl)
                    cand_sql = _safe_sql(clone, write)
                    if cand_sql and budget.test(cand_sql):
                        ast = clone
                        changed = True

    return ast, changed


def _pass_projections_and_lists(
    ast: exp.Expr, write: DialectType, budget: _BudgetedPredicate
) -> tuple[exp.Expr, bool]:
    changed = False
    select_paths = [_node_path(s) for s in ast.find_all(exp.Select)]

    for path in select_paths:
        if not budget.has_budget():
            break
        sel = _node_at_path(ast, path)
        if not isinstance(sel, exp.Select):
            continue

        # 4a. ddmin over SELECT projection list (keep >= 1)
        exprs = list(sel.expressions)
        if len(exprs) > 1:

            def _test_projs(
                subset: list[exp.Expr], p: tuple[tuple[str, int | None], ...] = path
            ) -> bool:
                if not budget.has_budget():
                    return False
                clone = ast.copy()
                target = _node_at_path(clone, p)
                if not isinstance(target, exp.Select):
                    return False
                target.set("expressions", [e.copy() for e in subset])
                cand_sql = _safe_sql(clone, write)
                return bool(cand_sql and budget.test(cand_sql))

            kept = ddmin_list(exprs, _test_projs, min_size=1)
            if len(kept) < len(exprs):
                clone = ast.copy()
                target = _node_at_path(clone, path)
                if isinstance(target, exp.Select):
                    target.set("expressions", [e.copy() for e in kept])
                    ast = clone
                    sel = target
                    changed = True

        # 4b. ddmin over GROUP BY expressions (keep >= 1)
        group = sel.args.get("group")
        if isinstance(group, exp.Group) and len(group.expressions) > 1 and budget.has_budget():
            g_exprs = list(group.expressions)

            def _test_group(
                subset: list[exp.Expr], p: tuple[tuple[str, int | None], ...] = path
            ) -> bool:
                if not budget.has_budget():
                    return False
                clone = ast.copy()
                target = _node_at_path(clone, p)
                if not isinstance(target, exp.Select):
                    return False
                g = target.args.get("group")
                if not isinstance(g, exp.Group):
                    return False
                g.set("expressions", [e.copy() for e in subset])
                cand_sql = _safe_sql(clone, write)
                return bool(cand_sql and budget.test(cand_sql))

            kept_g = ddmin_list(g_exprs, _test_group, min_size=1)
            if len(kept_g) < len(g_exprs):
                clone = ast.copy()
                target = _node_at_path(clone, path)
                if isinstance(target, exp.Select) and isinstance(
                    target.args.get("group"), exp.Group
                ):
                    target.args["group"].set("expressions", [e.copy() for e in kept_g])
                    ast = clone
                    sel = target
                    changed = True

        # 4c. ddmin over ORDER BY expressions (keep >= 1)
        order = sel.args.get("order")
        if isinstance(order, exp.Order) and len(order.expressions) > 1 and budget.has_budget():
            o_exprs = list(order.expressions)

            def _test_order(
                subset: list[exp.Expr], p: tuple[tuple[str, int | None], ...] = path
            ) -> bool:
                if not budget.has_budget():
                    return False
                clone = ast.copy()
                target = _node_at_path(clone, p)
                if not isinstance(target, exp.Select):
                    return False
                o = target.args.get("order")
                if not isinstance(o, exp.Order):
                    return False
                o.set("expressions", [e.copy() for e in subset])
                cand_sql = _safe_sql(clone, write)
                return bool(cand_sql and budget.test(cand_sql))

            kept_o = ddmin_list(o_exprs, _test_order, min_size=1)
            if len(kept_o) < len(o_exprs):
                clone = ast.copy()
                target = _node_at_path(clone, path)
                if isinstance(target, exp.Select) and isinstance(
                    target.args.get("order"), exp.Order
                ):
                    target.args["order"].set("expressions", [e.copy() for e in kept_o])
                    ast = clone
                    changed = True

    return ast, changed


def _pass_predicates_and_exprs(
    ast: exp.Expr, write: DialectType, budget: _BudgetedPredicate
) -> tuple[exp.Expr, bool]:
    changed = False

    # 5a. Flatten maximal AND / OR chains and apply ddmin_list
    connector_paths = [
        _node_path(node)
        for node in ast.find_all(exp.And, exp.Or)
        if not isinstance(node.parent, type(node))
    ]
    for path in connector_paths:
        if not budget.has_budget():
            break
        conn = _node_at_path(ast, path)
        if not isinstance(conn, (exp.And, exp.Or)):
            continue
        terms = list(conn.flatten())
        if len(terms) <= 1:
            continue
        is_and = isinstance(conn, exp.And)

        def _test_terms(
            subset: list[exp.Expr],
            p: tuple[tuple[str, int | None], ...] = path,
            and_op: bool = is_and,
        ) -> bool:
            if not budget.has_budget():
                return False
            rebuilt = (
                exp.and_(*(t.copy() for t in subset))
                if and_op
                else exp.or_(*(t.copy() for t in subset))
            )
            clone = _replace_at_path(ast, p, rebuilt)
            cand_sql = _safe_sql(clone, write)
            return bool(cand_sql and budget.test(cand_sql))

        kept = ddmin_list(terms, _test_terms, min_size=1)
        if len(kept) < len(terms):
            rebuilt = (
                exp.and_(*(t.copy() for t in kept))
                if is_and
                else exp.or_(*(t.copy() for t in kept))
            )
            ast = _replace_at_path(ast, path, rebuilt)
            changed = True

    # 5b. Shrink IN (...) value lists via ddmin_list
    in_paths = [_node_path(node) for node in ast.find_all(exp.In) if len(node.expressions) > 1]
    for path in in_paths:
        if not budget.has_budget():
            break
        in_node = _node_at_path(ast, path)
        if not isinstance(in_node, exp.In) or len(in_node.expressions) <= 1:
            continue
        vals = list(in_node.expressions)

        def _test_in(subset: list[exp.Expr], p: tuple[tuple[str, int | None], ...] = path) -> bool:
            if not budget.has_budget():
                return False
            clone = ast.copy()
            target = _node_at_path(clone, p)
            if not isinstance(target, exp.In):
                return False
            target.set("expressions", [v.copy() for v in subset])
            cand_sql = _safe_sql(clone, write)
            return bool(cand_sql and budget.test(cand_sql))

        kept_vals = ddmin_list(vals, _test_in, min_size=1)
        if len(kept_vals) < len(vals):
            clone = ast.copy()
            target = _node_at_path(clone, path)
            if isinstance(target, exp.In):
                target.set("expressions", [v.copy() for v in kept_vals])
                ast = clone
                changed = True

    # 5c. Shrink CASE expressions (ddmin WHEN branches, drop ELSE, or promote a branch)
    case_paths = [_node_path(node) for node in ast.find_all(exp.Case)]
    for path in case_paths:
        if not budget.has_budget():
            break
        case_node = _node_at_path(ast, path)
        if not isinstance(case_node, exp.Case):
            continue

        # Try replacing entire CASE with ELSE or a THEN expression
        promoted_children: list[exp.Expr] = []
        default_expr = case_node.args.get("default")
        if isinstance(default_expr, exp.Expr):
            promoted_children.append(default_expr)
        for if_node in case_node.args.get("ifs") or []:
            if isinstance(if_node, exp.If) and isinstance(if_node.args.get("true"), exp.Expr):
                promoted_children.append(if_node.args["true"])

        replaced_case = False
        for child in promoted_children:
            if not budget.has_budget():
                break
            clone = _replace_at_path(ast, path, child.copy())
            cand_sql = _safe_sql(clone, write)
            if cand_sql and budget.test(cand_sql):
                ast = clone
                changed = True
                replaced_case = True
                break
        if replaced_case:
            continue

        # Try dropping ELSE
        if case_node.args.get("default") is not None and budget.has_budget():
            clone = ast.copy()
            c_copy = _node_at_path(clone, path)
            if isinstance(c_copy, exp.Case):
                c_copy.set("default", None)
                cand_sql = _safe_sql(clone, write)
                if cand_sql and budget.test(cand_sql):
                    ast = clone
                    case_node = c_copy
                    changed = True

        # ddmin over WHEN branches
        ifs = list(case_node.args.get("ifs") or [])
        if len(ifs) > 1 and budget.has_budget():

            def _test_ifs(
                subset: list[exp.Expr], p: tuple[tuple[str, int | None], ...] = path
            ) -> bool:
                if not budget.has_budget():
                    return False
                clone = ast.copy()
                target = _node_at_path(clone, p)
                if not isinstance(target, exp.Case):
                    return False
                target.set("ifs", [x.copy() for x in subset])
                cand_sql = _safe_sql(clone, write)
                return bool(cand_sql and budget.test(cand_sql))

            kept_ifs = ddmin_list(ifs, _test_ifs, min_size=1)
            if len(kept_ifs) < len(ifs):
                clone = ast.copy()
                target = _node_at_path(clone, path)
                if isinstance(target, exp.Case):
                    target.set("ifs", [x.copy() for x in kept_ifs])
                    ast = clone
                    changed = True

    # 5d. General expression child promotion (Paren/Not/Neg/Cast/Binary/Coalesce/Window) & literal shrinking
    expr_paths = [
        _node_path(node)
        for node in ast.find_all(
            exp.Paren,
            exp.Not,
            exp.Neg,
            exp.Cast,
            exp.Coalesce,
            exp.Nullif,
            exp.Window,
            exp.Add,
            exp.Sub,
            exp.Mul,
            exp.Div,
            exp.Literal,
        )
    ]
    for path in expr_paths:
        if not budget.has_budget():
            break
        node = _node_at_path(ast, path)
        if node is None:
            continue

        replacements: list[exp.Expr] = []
        if isinstance(node, (exp.Paren, exp.Not, exp.Neg, exp.Cast, exp.Window)):
            if isinstance(node.this, exp.Expr):
                replacements.append(node.this)
        elif isinstance(node, (exp.Add, exp.Sub, exp.Mul, exp.Div)):
            if isinstance(node.this, exp.Expr):
                replacements.append(node.this)
            if isinstance(node.expression, exp.Expr):
                replacements.append(node.expression)
        elif isinstance(node, (exp.Coalesce, exp.Nullif)):
            if isinstance(node.this, exp.Expr):
                replacements.append(node.this)
            for arg in node.expressions:
                if isinstance(arg, exp.Expr):
                    replacements.append(arg)
        elif isinstance(node, exp.Literal):
            if node.is_string and len(node.name) > 1:
                replacements.append(exp.Literal.string("a"))
            elif node.is_number and node.name not in {"0", "1"}:
                replacements.append(exp.Literal.number(1))
                replacements.append(exp.Literal.number(0))

        cur_sql = _safe_sql(ast, write) or ""
        cur_key = _ast_size_key(ast, cur_sql)
        for repl in replacements:
            if not budget.has_budget():
                break
            clone = _replace_at_path(ast, path, repl.copy())
            cand_sql = _safe_sql(clone, write)
            if cand_sql and _ast_size_key(clone, cand_sql) < cur_key and budget.test(cand_sql):
                ast = clone
                changed = True
                break

    return ast, changed


def _pass_alias_cleanup(
    ast: exp.Expr, write: DialectType, budget: _BudgetedPredicate
) -> tuple[exp.Expr, bool]:
    changed = False
    alias_paths = [_node_path(a) for a in ast.find_all(exp.Alias)]
    for path in alias_paths:
        if not budget.has_budget():
            break
        alias_node = _node_at_path(ast, path)
        if not isinstance(alias_node, exp.Alias) or not isinstance(alias_node.this, exp.Expr):
            continue
        clone = _replace_at_path(ast, path, alias_node.this.copy())
        cand_sql = _safe_sql(clone, write)
        if cand_sql and budget.test(cand_sql):
            ast = clone
            changed = True
    return ast, changed


def _minimize_unparseable_lines(sql: str, budget: _BudgetedPredicate) -> str:
    lines = sql.splitlines()
    if len(lines) <= 1:
        return sql

    def _test_lines(subset: list[str]) -> bool:
        return budget.test("\n".join(subset))

    kept = ddmin_list(lines, _test_lines, min_size=1)
    return "\n".join(kept)


def minimize_sql(
    sql: str,
    predicate: Callable[[str], bool],
    read: DialectType = None,
    write: DialectType = None,
    max_steps: int = 300,
    verify_parse: bool = True,
) -> MinimizeResult:
    """Automatically shrink a failing SQL query to a minimal reproducer via ddmin + AST passes.

    Args:
        sql: Original failing SQL query string.
        predicate: Returns True iff candidate SQL still reproduces the target failure.
        read: Source SQL dialect used for parsing.
        write: Target SQL dialect used for regenerating shrunk ASTs (defaults to ``read``).
        max_steps: Maximum number of uncached ``predicate`` evaluations.
        verify_parse: Reject candidates that fail to parse in ``read`` dialect (prevents
            syntax errors from masquerading as the original bug).
    """
    write_dialect = read if write is None else write
    budget = _BudgetedPredicate(
        predicate=predicate,
        read=read,
        max_steps=max_steps,
        verify_parse=verify_parse,
    )

    try:
        orig_ast: exp.Expr | None = sqlglot.parse_one(sql, read=read, error_level=ErrorLevel.RAISE)
    except Exception:
        orig_ast = None

    orig_nodes = count_ast_nodes(orig_ast) if orig_ast is not None else 0

    if not budget.test(sql):
        return MinimizeResult(
            original_sql=sql,
            minimized_sql=sql,
            original_len=len(sql),
            minimized_len=len(sql),
            original_nodes=orig_nodes,
            minimized_nodes=orig_nodes,
            steps=budget.steps,
            cache_hits=budget.cache_hits,
        )

    if orig_ast is None:
        shrunk = _minimize_unparseable_lines(sql, budget)
        return MinimizeResult(
            original_sql=sql,
            minimized_sql=shrunk,
            original_len=len(sql),
            minimized_len=len(shrunk),
            original_nodes=0,
            minimized_nodes=0,
            steps=budget.steps,
            cache_hits=budget.cache_hits,
        )

    best_sql = sql
    best_ast = orig_ast
    best_key = _ast_size_key(best_ast, best_sql)

    # Check if canonical regenerated SQL already shrinks and still fails
    canon_sql = _safe_sql(orig_ast, write_dialect)
    if canon_sql and canon_sql != sql and budget.test(canon_sql):
        if _ast_size_key(orig_ast, canon_sql) <= best_key:
            best_sql = canon_sql
            best_key = _ast_size_key(best_ast, best_sql)

    cur_ast = best_ast.copy()
    passes = (
        _pass_statement_and_ctes,
        _pass_clauses,
        _pass_joins,
        _pass_projections_and_lists,
        _pass_predicates_and_exprs,
        _pass_alias_cleanup,
    )

    while budget.has_budget():
        round_improved = False
        for pass_fn in passes:
            if not budget.has_budget():
                break
            next_ast, changed = pass_fn(cur_ast, write_dialect, budget)
            if changed:
                next_sql = _safe_sql(next_ast, write_dialect)
                if next_sql:
                    next_key = _ast_size_key(next_ast, next_sql)
                    if next_key < best_key:
                        best_ast = next_ast
                        best_sql = next_sql
                        best_key = next_key
                        cur_ast = next_ast
                        round_improved = True
        if not round_improved:
            break

    return MinimizeResult(
        original_sql=sql,
        minimized_sql=best_sql,
        original_len=len(sql),
        minimized_len=len(best_sql),
        original_nodes=orig_nodes,
        minimized_nodes=count_ast_nodes(best_ast),
        steps=budget.steps,
        cache_hits=budget.cache_hits,
    )
