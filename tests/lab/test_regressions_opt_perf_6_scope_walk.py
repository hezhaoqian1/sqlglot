from __future__ import annotations

import typing as t
import unittest

import sqlglot
from sqlglot import exp
from sqlglot.optimizer import optimize
from sqlglot.optimizer.helpers import (
    SHADOWED_OUTER_META,
    has_unqualified_column,
    projection_has_aggregate,
)
from sqlglot.optimizer.merge_subqueries import merge_subqueries
from sqlglot.optimizer.pushdown_predicates import pushdown_predicates
from sqlglot.optimizer.qualify_columns import qualify_columns
from sqlglot.optimizer.scope import (
    Scope,
    _is_derived_table,
    _is_from_or_join,
    build_scope,
    find_all_in_scope,
    find_in_scope,
    traverse_scope,
    walk_in_scope,
)


def _reference_walk_in_scope(
    expression: exp.Expr,
    prune: t.Callable[[exp.Expr], bool] | None = None,
    include_udtfs: bool = False,
) -> list[exp.Expr]:
    """Reference implementation matching the original walk_in_scope semantics."""
    out: list[exp.Expr] = []
    stack: list[exp.Expr] = [expression]

    while stack:
        node = stack.pop()
        out.append(node)

        if (
            node is not expression
            and isinstance(node, (exp.CTE, exp.Query))
            and (
                isinstance(node, exp.CTE)
                or (_is_from_or_join(node) and _is_derived_table(node))
                or isinstance(node.parent, exp.UDTF)
                or isinstance(node, exp.UNWRAPPED_QUERIES)
            )
        ):
            if isinstance(node, (exp.Subquery, exp.UDTF)):
                for key in ("joins", "laterals", "pivots"):
                    for arg in node.args.get(key) or []:
                        out.extend(_reference_walk_in_scope(arg, include_udtfs=include_udtfs))
            continue

        if (
            not include_udtfs
            and node is not expression
            and isinstance(node, exp.UDTF)
            and (type(node) is exp.Lateral or isinstance(node.parent, (exp.From, exp.Join)))
        ):
            continue

        if prune and prune(node):
            continue

        if node is not expression and isinstance(node, exp.Subquery) and not _is_from_or_join(node):
            if isinstance(node.this, exp.Expr):
                stack.append(node.this)
            continue

        for vs in reversed(node.args.values()):
            if isinstance(vs, list):
                for v in reversed(vs):
                    if isinstance(v, exp.Expr):
                        stack.append(v)
            elif isinstance(vs, exp.Expr):
                stack.append(vs)

    return out


class TestOptPerf6ScopeWalk(unittest.TestCase):
    def _assert_same_node_sequence(
        self, actual: t.Sequence[exp.Expr], expected: t.Sequence[exp.Expr], label: str
    ) -> None:
        self.assertEqual(len(actual), len(expected), label)
        for i, (a, e) in enumerate(zip(actual, expected)):
            self.assertIs(a, e, f"{label}: mismatch at index {i}")

    def test_walk_in_scope_and_find_all_parity_complex_sql(self) -> None:
        queries = [
            """
            WITH c1 AS (SELECT a, b FROM t1 JOIN t2 ON t1.id = t2.id WHERE t1.x > 1),
                 c2 AS (SELECT a, SUM(b) OVER (PARTITION BY a ORDER BY b) AS sb FROM c1)
            SELECT c2.a, c2.sb, (SELECT MAX(z) FROM t3 WHERE t3.a = c2.a) AS mz
            FROM c2
            LEFT JOIN (SELECT k, v FROM t4 WHERE v IN (SELECT v FROM t5)) AS sub ON sub.k = c2.a
            WHERE EXISTS (SELECT 1 FROM t6 WHERE t6.k = c2.a)
            """,
            """
            SELECT a FROM t1
            UNION ALL
            SELECT a FROM t2
            EXCEPT
            SELECT a FROM t3
            ORDER BY a
            LIMIT 10
            """,
            """
            SELECT t.id, u.val, l.x
            FROM t
            CROSS JOIN UNNEST(t.arr) AS u(val)
            JOIN LATERAL (SELECT t.id + 1 AS x) AS l ON TRUE
            """,
            """
            SELECT * FROM ((SELECT a FROM t1) AS s JOIN t2 ON s.a = t2.a)
            """,
            """
            (SELECT a, b FROM t1 JOIN t2 USING (id)) ORDER BY a LIMIT 5
            """,
            """
            UPDATE t1 SET x = t2.y FROM t2 JOIN t3 ON t2.id = t3.id WHERE t1.id = t2.id
            """,
            """
            DELETE FROM t1 USING t2 JOIN t3 ON t2.id = t3.id WHERE t1.id = t2.id
            """,
            """
            SELECT a FROM t1 ASOF JOIN t2 ON t1.k = t2.k AND t1.ts >= t2.ts
            NATURAL JOIN t3
            """,
        ]

        search_type_sets: list[tuple[type[exp.Expr], ...]] = [
            (exp.Column,),
            (exp.Join,),
            (exp.Identifier,),
            (exp.Literal,),
            (exp.Expr,),
            (exp.Column, *exp.UNWRAPPED_QUERIES),
            (exp.Window, exp.AggFunc),
            (),
        ]

        for sql in queries:
            ast = sqlglot.parse_one(sql)
            for scope in traverse_scope(ast):
                root = scope.expression
                for include_udtfs in (False, True):
                    ref = _reference_walk_in_scope(root, include_udtfs=include_udtfs)
                    actual = list(walk_in_scope(root, include_udtfs=include_udtfs))
                    self._assert_same_node_sequence(
                        actual,
                        ref,
                        f"walk_in_scope(include_udtfs={include_udtfs}) on {root.sql()}",
                    )

                    for types in search_type_sets:
                        ref_found = [n for n in ref if isinstance(n, types)]
                        actual_found = list(
                            find_all_in_scope(root, *types, include_udtfs=include_udtfs)
                        )
                        self._assert_same_node_sequence(
                            actual_found,
                            ref_found,
                            f"find_all_in_scope({types}, include_udtfs={include_udtfs})",
                        )
                        if not include_udtfs:
                            expected_first = ref_found[0] if ref_found else None
                            self.assertIs(find_in_scope(root, *types), expected_first)

    def test_walk_in_scope_prune_callback_parity(self) -> None:
        ast = sqlglot.parse_one(
            """
            WITH cte AS (SELECT a FROM t0)
            SELECT a + 1 AS x, (SELECT b FROM t2) AS y
            FROM t1
            JOIN LATERAL (SELECT t1.a) AS l ON TRUE
            WHERE a = 'hello' AND b IN (SELECT c FROM t3)
            """
        )

        for include_udtfs in (False, True):
            for prune_types in (
                (exp.Where,),
                (exp.Subquery,),
                (exp.Add,),
                (exp.Identifier,),
                (exp.Literal,),
            ):
                ref_seen: list[exp.Expr] = []
                act_seen: list[exp.Expr] = []

                def make_prune(log: list[exp.Expr]) -> t.Callable[[exp.Expr], bool]:
                    def _prune(node: exp.Expr) -> bool:
                        log.append(node)
                        return isinstance(node, prune_types)

                    return _prune

                ref_nodes = _reference_walk_in_scope(
                    ast, prune=make_prune(ref_seen), include_udtfs=include_udtfs
                )
                act_nodes = list(
                    walk_in_scope(ast, prune=make_prune(act_seen), include_udtfs=include_udtfs)
                )
                self._assert_same_node_sequence(act_nodes, ref_nodes, f"nodes {prune_types}")
                self._assert_same_node_sequence(act_seen, ref_seen, f"prune calls {prune_types}")

        # Stateful prune returning True on synthetic Identifier(this=Placeholder()) must stop descent
        ph = exp.Placeholder(this="p")
        synth_ident = exp.Identifier(this=ph)
        col = exp.Column(this=synth_ident)
        calls: list[exp.Expr] = []

        def prune_ident(n: exp.Expr) -> bool:
            calls.append(n)
            return n is synth_ident

        walked = list(walk_in_scope(col, prune=prune_ident))
        self._assert_same_node_sequence(walked, [col, synth_ident], "pruned synthetic ident")
        self._assert_same_node_sequence(calls, [col, synth_ident], "prune called once")

    def test_synthetic_primitive_and_column_nested_children_not_skipped(self) -> None:
        class CustomIdent(exp.Identifier):
            pass

        class CustomLiteral(exp.Literal):
            pass

        class CustomJoin(exp.Join):
            pass

        # 1. Identifier / Literal with nested Placeholder or extra Expr / list args
        ph1 = exp.Placeholder(this="p1")
        ph2 = exp.Placeholder(this="p2")
        ph3 = exp.Placeholder(this="p3")
        ph4 = exp.Placeholder(this="p4")
        ph5 = exp.Placeholder(this="p5")
        ph6 = exp.Placeholder(this="p6")
        nested_col = exp.column("x")

        cases: list[tuple[exp.Expr, type[exp.Expr], list[exp.Expr]]] = [
            (exp.Column(this=exp.Identifier(this=ph1)), exp.Placeholder, [ph1]),
            (exp.Column(this=exp.Identifier(this="a", extra=ph2)), exp.Placeholder, [ph2]),
            (
                exp.Tuple(expressions=[exp.Literal(this="1", is_string=False, extra=[nested_col])]),
                exp.Column,
                [nested_col],
            ),
            # 2-key Column dict WITHOUT "table" key must NOT skip "extra"
            (exp.Column(this=exp.Identifier(this="a"), extra=ph3), exp.Placeholder, [ph3]),
            # 2-key Column dict where "table" is a non-Identifier Expr
            (exp.Column(this=exp.Identifier(this="a"), table=ph4), exp.Placeholder, [ph4]),
            # 2-key Column dict where "this" Identifier has extra arg
            (
                exp.Column(
                    this=exp.Identifier(this="a", extra=ph5),
                    table=exp.Identifier(this="t"),
                ),
                exp.Placeholder,
                [ph5],
            ),
            # 2-key Column dict where "table" Identifier has extra arg
            (
                exp.Column(
                    this=exp.Identifier(this="a"),
                    table=exp.Identifier(this="t", extra=ph6),
                ),
                exp.Placeholder,
                [ph6],
            ),
        ]

        for expr, target_cls, expected in cases:
            with self.subTest(expr=repr(expr)):
                self._assert_same_node_sequence(
                    list(walk_in_scope(expr)), _reference_walk_in_scope(expr), "walk"
                )
                self._assert_same_node_sequence(
                    list(find_all_in_scope(expr, target_cls)), expected, "find_all"
                )

        # Verify Scope._collect() also finds nested Column inside synthetic Literal & CustomJoin
        inner_col = exp.column("inner_c")
        custom_join = CustomJoin(this=exp.table_("t2"), on=exp.true())
        sel = exp.Select(
            expressions=[
                exp.Literal(this="1", is_string=False, extra=[inner_col]),
                exp.Column(this=exp.Star()),
            ],
            from_=exp.From(this=exp.table_("t1")),
            joins=[custom_join],
        )
        scope = Scope(sel)
        self.assertIn(inner_col, scope.columns)
        self.assertEqual(scope.joins, [custom_join])
        self.assertTrue(scope.scans_all_subscope_columns)
        self.assertEqual(len(scope.stars), 1)

        # Custom Identifier & Literal subclasses must still be matched by find_all_in_scope
        ci = CustomIdent(this="a", quoted=False)
        cl = CustomLiteral(this="1", is_string=False)
        wrap = exp.Tuple(expressions=[exp.Column(this=ci), cl])
        self._assert_same_node_sequence(
            list(find_all_in_scope(wrap, CustomIdent)), [ci], "CustomIdent"
        )
        self._assert_same_node_sequence(
            list(find_all_in_scope(wrap, CustomLiteral)), [cl], "CustomLiteral"
        )

    def test_scope_joins_parity_and_cache_invalidation(self) -> None:
        queries = [
            "SELECT * FROM a JOIN b ON a.id = b.id LEFT JOIN c ON b.id = c.id",
            "SELECT * FROM (a JOIN b ON a.id = b.id) JOIN c ON a.id = c.id",
            "WITH cte AS (SELECT * FROM x JOIN y ON x.k = y.k) SELECT * FROM cte JOIN z ON cte.k = z.k",
            "SELECT * FROM a ASOF JOIN b ON a.k = b.k AND a.ts >= b.ts",
            "SELECT * FROM a NATURAL JOIN b JOIN c USING (id)",
            "SELECT * FROM (SELECT 1 AS a) AS s JOIN t ON s.a = t.a",
            "UPDATE a SET x = 1 FROM b JOIN c ON b.id = c.id WHERE a.id = b.id",
            "DELETE FROM a USING b JOIN c ON b.id = c.id WHERE a.id = b.id",
        ]
        for sql in queries:
            ast = sqlglot.parse_one(sql)
            for scope in traverse_scope(ast):
                self._assert_same_node_sequence(
                    scope.joins,
                    list(scope.find_all(exp.Join)),
                    f"scope.joins parity on {scope.expression.sql()}",
                )

        # Cache invalidation after mutating joins
        ast = sqlglot.parse_one("SELECT a.x FROM a JOIN b ON a.id = b.id")
        scope = build_scope(ast)
        assert scope is not None
        self.assertEqual(len(scope.joins), 1)
        new_join = exp.Join(this=exp.table_("c"), method="ASOF", on=exp.condition("a.id = c.id"))
        ast.append("joins", new_join)
        scope.clear_cache()
        self.assertEqual(len(scope.joins), 2)
        self.assertIs(scope.joins[1], new_join)

        # Chained CTE merge: inner CTE merged into middle CTE adds ASOF/NATURAL join,
        # clear_cache() must invalidate scope.joins so outer merge sees the new join!
        chained = sqlglot.parse_one(
            """
            WITH c1 AS (SELECT a.id AS id, b.v AS v FROM a ASOF JOIN b ON a.id = b.id),
                 c2 AS (SELECT c1.id AS id, c1.v AS v FROM c1),
                 c3 AS (SELECT c2.id AS id, c2.v AS v FROM c2)
            SELECT c3.id, c3.v FROM c3
            """
        )
        merged = merge_subqueries(chained.copy())
        self.assertIn("ASOF JOIN", merged.sql())

    def test_qualify_columns_clears_stale_shadowed_outer_meta_and_expands_using(self) -> None:
        schema = {"a": {"id": "INT", "x": "INT"}, "b": {"id": "INT", "y": "INT"}}
        expr = sqlglot.parse_one("SELECT id, x, y FROM a JOIN b USING (id)")
        for col in expr.find_all(exp.Column):
            col.meta[SHADOWED_OUTER_META] = True

        qualified = qualify_columns(expr, schema=schema)
        self.assertFalse(
            any(col.meta_get(SHADOWED_OUTER_META) for col in qualified.find_all(exp.Column))
        )
        self.assertIn("ON a.id = b.id", qualified.sql())

    def test_helpers_and_pushdown_predicates_single_pass_parity(self) -> None:
        # projection_has_aggregate parity
        self.assertTrue(projection_has_aggregate(sqlglot.parse_one("SUM(x) + 1")))
        self.assertFalse(
            projection_has_aggregate(sqlglot.parse_one("SUM(x) OVER (PARTITION BY y)"))
        )
        self.assertFalse(
            projection_has_aggregate(sqlglot.parse_one("(SELECT COUNT(*) FROM t) + 1"))
        )
        win_select = sqlglot.parse_one(
            "SELECT SUM(x) OVER w FROM t WINDOW w AS (PARTITION BY MAX(y))"
        )
        self.assertTrue(
            projection_has_aggregate(win_select.expressions[0], win_select.args.get("windows"))
        )

        # has_unqualified_column parity
        self.assertTrue(has_unqualified_column(sqlglot.parse_one("a.x = 1 AND y = 2")))
        self.assertFalse(has_unqualified_column(sqlglot.parse_one("a.x = 1 AND a.y = 2")))
        self.assertTrue(
            has_unqualified_column(
                sqlglot.parse_one("a.x = 1 AND EXISTS (SELECT 1 FROM b WHERE y = 1)")
            )
        )
        self.assertFalse(
            has_unqualified_column(sqlglot.parse_one("TRANSFORM(a.arr, x -> x + 1) = a.arr"))
        )

        # pushdown_predicates parity with ASOF join, GROUP BY, window, and correlated subquery
        schema = {"a": {"k": "INT", "v": "INT"}, "b": {"k": "INT", "v": "INT"}}
        asof_q = sqlglot.parse_one(
            "SELECT sub.k FROM (SELECT a.k AS k FROM a AS a) AS sub ASOF JOIN b AS b ON sub.k = b.k WHERE sub.k > 5"
        )
        self.assertEqual(pushdown_predicates(asof_q.copy()).sql(), asof_q.sql())

        opt_q = optimize(
            sqlglot.parse_one(
                "SELECT t.k, t.v FROM (SELECT a.k, SUM(a.v) AS v FROM a GROUP BY a.k) AS t WHERE t.k = 1"
            ),
            schema=schema,
        )
        self.assertIn("WHERE", opt_q.sql())


if __name__ == "__main__":
    unittest.main()
