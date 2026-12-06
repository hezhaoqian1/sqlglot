from __future__ import annotations

import sqlite3
import unittest
from collections.abc import Iterator

import duckdb

from sqlglot import exp, parse_one
from sqlglot.optimizer import optimize
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.optimizer.simplify import FINAL, Simplifier, simplify


class _CustomList(list):
    pass


class _CustomStr(str):
    pass


class TestOptPerf9CoreAndSimplify(unittest.TestCase):
    def _assert_tree_parent_integrity(self, root: exp.Expr) -> None:
        for node in root.walk():
            for arg_key, arg in node.args.items():
                if isinstance(arg, exp.Expr):
                    self.assertIs(arg.parent, node, f"{arg!r} parent mismatch")
                    self.assertEqual(arg.arg_key, arg_key)
                    self.assertIsNone(arg.index)
                elif isinstance(arg, list):
                    for idx, child in enumerate(arg):
                        if isinstance(child, exp.Expr):
                            self.assertIs(child.parent, node, f"{child!r} list parent mismatch")
                            self.assertEqual(child.arg_key, arg_key)
                            self.assertEqual(child.index, idx)

    def test_expression_traversal_orders_prune_and_synthetic_ast_edge_cases(self) -> None:
        tree = parse_one(
            "WITH cte AS (SELECT a, b FROM t1) "
            "SELECT CASE WHEN a > 1 THEN b ELSE 0 END AS v "
            "FROM cte JOIN t2 ON cte.a = t2.a "
            "WHERE b IN (1, 2) AND (a = 3 OR b = 4)"
        )

        # Exact BFS vs DFS order parity with reference iter_expressions-based traversal
        ref_bfs: list[int] = []
        q = [tree]
        while q:
            cur = q.pop(0)
            ref_bfs.append(id(cur))
            q.extend(cur.iter_expressions())

        ref_dfs: list[int] = []
        st = [tree]
        while st:
            cur = st.pop()
            ref_dfs.append(id(cur))
            st.extend(cur.iter_expressions(reverse=True))

        self.assertEqual([id(n) for n in tree.bfs()], ref_bfs)
        self.assertEqual([id(n) for n in tree.walk(bfs=True)], ref_bfs)
        self.assertEqual([id(n) for n in tree.dfs()], ref_dfs)
        self.assertEqual([id(n) for n in tree.walk(bfs=False)], ref_dfs)

        # find_all BFS & DFS exact match
        self.assertEqual(
            [id(c) for c in tree.find_all(exp.Column, bfs=True)],
            [
                i
                for i in ref_bfs
                if any(id(c) == i for c in tree.bfs() if isinstance(c, exp.Column))
            ],
        )
        self.assertEqual(
            [id(c) for c in tree.find_all(exp.Column, bfs=False)],
            [
                i
                for i in ref_dfs
                if any(id(c) == i for c in tree.dfs() if isinstance(c, exp.Column))
            ],
        )

        # find BFS vs DFS returns distinct first-hit nodes on asymmetric tree
        asym = parse_one("SELECT (SELECT x FROM t1), y FROM t2")
        bfs_col = asym.find(exp.Column, bfs=True)
        dfs_col = asym.find(exp.Column, bfs=False)
        self.assertIsNotNone(bfs_col)
        self.assertIsNotNone(dfs_col)
        self.assertEqual(bfs_col.name, "y")
        self.assertEqual(dfs_col.name, "x")
        self.assertIsNone(asym.find(exp.Pivot, bfs=True))
        self.assertIsNone(asym.find(exp.Pivot, bfs=False))

        # prune stops descending into matched subtrees
        no_where_bfs = list(tree.bfs(prune=lambda n: isinstance(n, exp.Where)))
        no_where_dfs = list(tree.dfs(prune=lambda n: isinstance(n, exp.Where)))
        self.assertFalse(any(isinstance(n, exp.In) for n in no_where_bfs))
        self.assertFalse(any(isinstance(n, exp.In) for n in no_where_dfs))

        # Synthetic AST: Expr nested inside is_primitive Literal + custom list subclass + None/scalars
        ph = exp.Placeholder(this="p1")
        lit_with_child = exp.Literal(this="", is_string=False)
        lit_with_child.set("this", ph)
        synthetic_custom = exp.Select(
            expressions=_CustomList([lit_with_child, None, 42, exp.column("k")]),
            where=None,
        )
        self.assertIs(synthetic_custom.find(exp.Placeholder, bfs=True), ph)
        self.assertIs(synthetic_custom.find(exp.Placeholder, bfs=False), ph)
        self.assertEqual(list(synthetic_custom.find_all(exp.Placeholder, bfs=True)), [ph])
        self.assertEqual(list(synthetic_custom.find_all(exp.Placeholder, bfs=False)), [ph])
        self.assertIn(ph, list(synthetic_custom.bfs()))
        self.assertIn(ph, list(synthetic_custom.dfs()))

        synthetic_plain = exp.Select(
            expressions=[lit_with_child, None, 42, exp.column("k")],
            where=None,
        )
        transformed = synthetic_plain.transform(
            lambda n: exp.Literal.number(7) if isinstance(n, exp.Placeholder) else n,
            copy=True,
        )
        self.assertIsNone(transformed.find(exp.Placeholder))
        # Original untouched under copy=True
        self.assertIs(synthetic_plain.find(exp.Placeholder), ph)

    def test_expression_flatten_transform_and_text_edge_cases(self) -> None:
        # flatten(unnest=True/False) and mid-iteration mutation
        and_expr = parse_one("a AND (b AND c) AND (d OR e)")
        self.assertEqual(
            [n.sql() for n in and_expr.flatten(unnest=True)],
            ["a", "b AND c", "d OR e"],
        )
        self.assertEqual(
            [n.sql() for n in and_expr.flatten(unnest=False)],
            ["a", "(b AND c)", "(d OR e)"],
        )

        # Mid-iteration replacement during flatten matches reference dfs-based flatten identically
        class RefAnd(exp.And):
            def dfs(self, prune=None) -> Iterator[exp.Expr]:
                return super().dfs(prune=prune)

        mut_and = parse_one("a AND b AND c")
        ref_and = RefAnd(
            this=RefAnd(this=exp.column("a"), expression=exp.column("b")),
            expression=exp.column("c"),
        )
        seen_fast: list[str] = []
        for op in mut_and.flatten():
            seen_fast.append(op.sql())
            if isinstance(op, exp.Column) and op.name == "b":
                op.replace(exp.column("b2"))
        seen_ref: list[str] = []
        for op in ref_and.flatten():
            seen_ref.append(op.sql())
            if isinstance(op, exp.Column) and op.name == "b":
                op.replace(exp.column("b2"))
        self.assertEqual(seen_fast, seen_ref)
        self.assertEqual(mut_and.sql(), "a AND b2 AND c")

        # transform: prune replaced node, delete via None, splice via list, in-place mutation
        src = parse_one("SELECT a + 1, b FROM t")
        original_sql = src.sql()
        visited: list[str] = []

        def _xform(node: exp.Expr) -> object:
            visited.append(type(node).__name__)
            if isinstance(node, exp.Add):
                # Replacing Add must prune its children (a, 1)
                return exp.column("sum_ab")
            if isinstance(node, exp.Column) and node.name == "b":
                return [exp.column("b1"), exp.column("b2")]
            return node

        res = src.transform(_xform, copy=True)
        self.assertEqual(res.sql(), "SELECT sum_ab, b1, b2 FROM t")
        self.assertEqual(src.sql(), original_sql)
        self.assertNotIn("Literal", visited)
        self._assert_tree_parent_integrity(res)

        # Delete via returning None
        del_tree = parse_one("SELECT a, b FROM t WHERE a = 1")
        del_res = del_tree.transform(lambda n: None if isinstance(n, exp.Where) else n, copy=False)
        self.assertEqual(del_res.sql(), "SELECT a, b FROM t")
        self._assert_tree_parent_integrity(del_res)

        # text() edge cases across None, str, str subclass, Identifier/Literal/Var, subclass, Star, Null
        class CustomIdent(exp.Identifier):
            @property
            def this(self) -> str:
                return f"override_{super().this}"

        node = exp.Anonymous(
            this="fn",
            empty=None,
            raw="plain",
            sub_str=_CustomStr("sub"),
            ident=exp.to_identifier("col"),
            ident_none=exp.Identifier(this=None),
            custom_ident=CustomIdent(this="x"),
            lit=exp.Literal.string("val"),
            var=exp.Var(this="vname"),
            star=exp.Star(),
            null_val=exp.Null(),
            col=exp.column("c"),
        )
        self.assertEqual(node.text("missing"), "")
        self.assertEqual(node.text("empty"), "")
        self.assertEqual(node.text("raw"), "plain")
        self.assertEqual(node.text("sub_str"), "sub")
        self.assertEqual(node.text("ident"), "col")
        self.assertIsNone(node.text("ident_none"))
        self.assertEqual(node.text("custom_ident"), "override_x")
        self.assertEqual(node.text("lit"), "val")
        self.assertEqual(node.text("var"), "vname")
        self.assertEqual(node.text("star"), "*")
        self.assertEqual(node.text("null_val"), "NULL")
        self.assertEqual(node.text("col"), "")

    def test_custom_expr_subclass_overrides_never_bypassed(self) -> None:
        # 1. Direct iter_expressions override (both as root AND nested inside standard Select)
        iter_calls: list[bool] = []
        extra_col = exp.column("hidden_col")

        class CustomIterExpr(exp.Column):
            def iter_expressions(self, reverse: bool = False) -> Iterator[exp.Expr]:
                iter_calls.append(reverse)
                yield extra_col
                yield from super().iter_expressions(reverse=reverse)

        custom_node = CustomIterExpr(this=exp.to_identifier("visible"))
        self.assertFalse(CustomIterExpr._fast_iter)
        self.assertFalse(CustomIterExpr._fast_walk)

        parent_select = exp.select(custom_node, copy=False).from_("t", copy=False)
        self.assertTrue(exp.Select._fast_iter)
        self.assertTrue(exp.Select._fast_walk)

        iter_calls.clear()
        found_bfs = parent_select.find(exp.Column, bfs=True)
        self.assertIs(found_bfs, custom_node)
        all_bfs = list(parent_select.find_all(exp.Column, bfs=True))
        self.assertIn(extra_col, all_bfs)
        self.assertIn(False, iter_calls)

        iter_calls.clear()
        all_dfs = list(parent_select.find_all(exp.Column, bfs=False))
        self.assertIn(extra_col, all_dfs)
        self.assertIn(True, iter_calls)

        iter_calls.clear()
        self.assertIn(extra_col, list(parent_select.bfs()))
        self.assertIn(extra_col, list(parent_select.dfs()))
        self.assertIn(False, iter_calls)
        self.assertIn(True, iter_calls)

        # Nested inside transform()
        iter_calls.clear()
        seen_names: list[str] = []
        parent_select.transform(
            lambda n: (seen_names.append(n.name) if isinstance(n, exp.Column) else None) or n,
            copy=False,
        )
        self.assertIn("hidden_col", seen_names)

        # 2. Multiple-inheritance mixin overriding iter_expressions
        class IterMixin:
            def iter_expressions(self, reverse: bool = False) -> Iterator[exp.Expr]:
                yield extra_col

        class MixinCol(IterMixin, exp.Column):
            pass

        self.assertFalse(MixinCol._fast_iter)
        self.assertFalse(MixinCol._fast_walk)
        mixin_root = exp.select(MixinCol(this=exp.to_identifier("m"))).from_("t")
        self.assertIn(extra_col, list(mixin_root.find_all(exp.Column)))

        # 3. Subclasses overriding walk / bfs / dfs / find_all
        walk_hits: list[str] = []

        class CustomWalkExpr(exp.Select):
            def walk(self, bfs: bool = True, prune=None) -> Iterator[exp.Expr]:
                walk_hits.append("walk")
                return super().walk(bfs=bfs, prune=prune)

        self.assertFalse(CustomWalkExpr._fast_walk)
        cw = CustomWalkExpr(expressions=[exp.column("a")])
        self.assertEqual(len(list(cw.find_all(exp.Column))), 1)
        self.assertEqual(walk_hits, ["walk"])

        find_all_hits: list[str] = []

        class CustomFindAllExpr(exp.Select):
            def find_all(self, *expression_types, bfs: bool = True):
                find_all_hits.append("find_all")
                return super().find_all(*expression_types, bfs=bfs)

        self.assertFalse(CustomFindAllExpr._fast_walk)
        cfa = CustomFindAllExpr(expressions=[exp.column("a")])
        self.assertIsNotNone(cfa.find(exp.Column))
        self.assertEqual(find_all_hits, ["find_all"])

        dfs_hits: list[str] = []

        class CustomDfsExpr(exp.And):
            def dfs(self, prune=None) -> Iterator[exp.Expr]:
                dfs_hits.append("dfs")
                return super().dfs(prune=prune)

        self.assertFalse(CustomDfsExpr._fast_walk)
        cdfs = CustomDfsExpr(this=exp.column("a"), expression=exp.column("b"))
        self.assertEqual(len(list(cdfs.flatten())), 2)
        self.assertEqual(dfs_hits, ["dfs"])
        dfs_hits.clear()
        cdfs.transform(lambda n: n, copy=False)
        self.assertEqual(dfs_hits, ["dfs"])

        # 4. Custom meta_get override respected by Simplifier (FINAL skips simplification)
        class AlwaysFinalAdd(exp.Add):
            def meta_get(self, key: str, default=None):
                if key == FINAL:
                    return True
                return super().meta_get(key, default)

        self.assertFalse(AlwaysFinalAdd._fast_iter)
        protected = exp.and_(
            exp.EQ(
                this=exp.column("x"),
                expression=AlwaysFinalAdd(
                    this=exp.Literal.number(1), expression=exp.Literal.number(2)
                ),
            ),
            exp.true(),
        )
        simplified_protected = simplify(protected)
        self.assertIsInstance(simplified_protected, exp.EQ)
        self.assertIsInstance(simplified_protected.expression, AlwaysFinalAdd)
        self.assertEqual(simplified_protected.expression.this.sql(), "1")
        self.assertEqual(simplified_protected.expression.expression.sql(), "2")

        # 5. Custom _set_parent override respected by Simplifier post-order pass
        set_parent_calls: list[str] = []

        class TrackedParentAdd(exp.Add):
            def _set_parent(self, arg_key: str, value: object, index: int | None = None) -> None:
                set_parent_calls.append(arg_key)
                super()._set_parent(arg_key, value, index)

        tp_expr = TrackedParentAdd(this=exp.column("a"), expression=exp.Literal.number(1))
        simplify(tp_expr)
        self.assertIn("this", set_parent_calls)
        self.assertIn("expression", set_parent_calls)

    def test_simplifier_fast_dispatch_matches_slow_dispatch_across_all_17_rules(self) -> None:
        class SlowSimplifier(Simplifier):
            """Forces slow_dispatch=True while inheriting exact Simplifier rule implementations."""

        schema = {
            "t": {
                "a": "INT",
                "b": "INT",
                "flag": "BOOLEAN",
                "s": "VARCHAR",
                "d": "DATE",
                "ts": "TIMESTAMP",
            }
        }
        cases = [
            "SELECT * FROM t WHERE a BETWEEN 1 AND 5",
            "SELECT * FROM t WHERE NOT (a BETWEEN 1 AND 5)",
            "SELECT * FROM t WHERE a BETWEEN SYMMETRIC 5 AND 1",
            "SELECT * FROM t WHERE RAND() BETWEEN 1 AND 5",
            "SELECT * FROM t WHERE b = 1 AND a = 2 AND b = 1 AND TRUE",
            "SELECT * FROM t WHERE a = 1 AND (a = 1 OR b = 2)",
            "SELECT * FROM t WHERE (a = 1 AND b = 2) OR (a = 1 AND NOT b = 2)",
            "SELECT * FROM t WHERE a = b AND b = 5",
            "SELECT CONCAT('foo', 'bar', s, 'baz', 'qux') FROM t",
            "SELECT CONCAT_WS('-', 'a', 'b', s, 'c', 'd') FROM t",
            "SELECT 'hello' || ' ' || 'world' || s FROM t",
            "SELECT CASE WHEN TRUE THEN a ELSE b END, CASE WHEN FALSE THEN a ELSE b END FROM t",
            "SELECT IF(1 = 1, a, b), IF(1 = 2, a, b) FROM t",
            "SELECT * FROM t WHERE NOT (a = 1 OR b = 2)",
            "SELECT * FROM t WHERE NOT NOT flag",
            "SELECT * FROM t WHERE NOT NULL",
            "SELECT COALESCE(a), COALESCE(1, a), COALESCE(a, 1) = 2, 2 = COALESCE(a, 1) FROM t",
            "SELECT --(-a), (1 + 2) * 3, a + 1 = 3, 5 - a < 2 FROM t",
            "SELECT * FROM t WHERE DATE_ADD(d, INTERVAL 1 DAY) = CAST('2024-01-02' AS DATE)",
            "SELECT * FROM t WHERE DATE_TRUNC('year', d) >= CAST('2021-01-01' AS DATE)",
            "SELECT * FROM t WHERE DATE_TRUNC('year', d) IN (CAST('2021-01-01' AS DATE), CAST('2022-01-01' AS DATE))",
            "SELECT DATE_TRUNC('month', CAST('2024-03-15' AS DATE)) FROM t",
            "SELECT * FROM t WHERE 10 < a AND b = a AND STARTSWITH('foobar', 'foo')",
            "SELECT /* keep_comment */ (a + 1) + 2 FROM t WHERE ((a = 1))",
        ]

        fast = Simplifier()
        slow = SlowSimplifier()

        for sql in cases:
            base = annotate_types(parse_one(sql), schema=schema)
            for const_prop, coal_simp in ((False, False), (True, True)):
                f_tree = base.copy()
                s_tree = base.copy()
                f_res = fast.simplify(
                    f_tree,
                    constant_propagation=const_prop,
                    coalesce_simplification=coal_simp,
                )
                s_res = slow.simplify(
                    s_tree,
                    constant_propagation=const_prop,
                    coalesce_simplification=coal_simp,
                )
                self.assertEqual(
                    f_res.sql(),
                    s_res.sql(),
                    f"SQL mismatch for {sql!r} (cp={const_prop}, cs={coal_simp})",
                )
                self.assertEqual(
                    repr(f_res),
                    repr(s_res),
                    f"AST mismatch for {sql!r} (cp={const_prop}, cs={coal_simp})",
                )
                self._assert_tree_parent_integrity(f_res)

        # Also verify XOR (MySQL syntax) fast vs slow parity
        xor_base = annotate_types(
            parse_one("SELECT * FROM t WHERE a = 1 XOR a = 1", read="mysql"), schema=schema
        )
        self.assertEqual(
            fast.simplify(xor_base.copy()).sql("mysql"),
            slow.simplify(xor_base.copy()).sql("mysql"),
        )

        # Direct simplify_connectors call on non-Connector returns unchanged
        col = exp.column("x")
        self.assertIs(fast.simplify_connectors(col), col)

        # None arg values are cleaned up during Simplifier post-order pass
        add_with_none = exp.Add(this=exp.column("a"), expression=exp.column("b"), extra=None)
        simplify(add_with_none)
        self.assertNotIn("extra", add_with_none.args)

        # Custom Simplifier subclass overrides MUST be called even on non-matching node types
        rule_hits: list[str] = []

        class TrackingSimplifier(Simplifier):
            def rewrite_between(self, expression: exp.Expr) -> exp.Expr:
                rule_hits.append("rewrite_between")
                return super().rewrite_between(expression)

            def simplify_not(self, expression: exp.Expr) -> exp.Expr:
                rule_hits.append("simplify_not")
                return super().simplify_not(expression)

            def simplify_coalesce(self, expression: exp.Expr) -> exp.Expr:
                rule_hits.append("simplify_coalesce")
                return super().simplify_coalesce(expression)

        TrackingSimplifier().simplify(parse_one("a = 1"), coalesce_simplification=True)
        self.assertIn("rewrite_between", rule_hits)
        self.assertIn("simplify_not", rule_hits)
        self.assertIn("simplify_coalesce", rule_hits)

    def test_live_duckdb_and_sqlite_execution_parity_after_simplify_and_optimize(self) -> None:
        schema = {"t": {"a": "INT", "b": "INT", "s": "VARCHAR"}}
        queries = [
            (
                "SELECT t.a, CASE WHEN 1 = 1 THEN t.b + 1 + 2 ELSE 0 END AS v "
                "FROM t "
                "WHERE (t.a BETWEEN 1 AND 3) AND NOT (t.b = 99 OR t.a = 99) "
                "AND (COALESCE(t.b, 10) = 20 OR t.a + 1 = 2) "
                "ORDER BY t.a"
            ),
            (
                "SELECT t.a, COALESCE(t.a, 0) AS c1, 'p_' || 'q_' || t.s AS tag "
                "FROM t "
                "WHERE (t.a = 1 OR t.a = 2 OR t.a = 1) AND (t.b IS NULL OR t.b > 0) "
                "ORDER BY t.a"
            ),
        ]

        dcon = duckdb.connect()
        scon = sqlite3.connect(":memory:")
        try:
            ddl = (
                "CREATE TABLE t (a INT, b INT, s VARCHAR);"
                "INSERT INTO t VALUES (1, 10, 'x'), (2, 20, 'y'), (3, NULL, 'z'), (4, 20, 'w');"
            )
            dcon.execute(ddl)
            scon.executescript(ddl)

            for sql in queries:
                d_orig = dcon.execute(sql).fetchall()
                d_opt = optimize(
                    parse_one(sql, read="duckdb"), schema=schema, dialect="duckdb"
                ).sql("duckdb")
                d_simp = simplify(
                    annotate_types(parse_one(sql, read="duckdb"), schema=schema, dialect="duckdb"),
                    constant_propagation=True,
                    coalesce_simplification=True,
                    dialect="duckdb",
                ).sql("duckdb")
                self.assertEqual(dcon.execute(d_opt).fetchall(), d_orig, f"DuckDB opt: {d_opt}")
                self.assertEqual(dcon.execute(d_simp).fetchall(), d_orig, f"DuckDB simp: {d_simp}")

                s_orig = scon.execute(sql).fetchall()
                s_opt = optimize(
                    parse_one(sql, read="sqlite"), schema=schema, dialect="sqlite"
                ).sql("sqlite")
                s_simp = simplify(
                    annotate_types(parse_one(sql, read="sqlite"), schema=schema, dialect="sqlite"),
                    constant_propagation=True,
                    coalesce_simplification=True,
                    dialect="sqlite",
                ).sql("sqlite")
                self.assertEqual(scon.execute(s_opt).fetchall(), s_orig, f"SQLite opt: {s_opt}")
                self.assertEqual(scon.execute(s_simp).fetchall(), s_orig, f"SQLite simp: {s_simp}")
        finally:
            dcon.close()
            scon.close()


if __name__ == "__main__":
    unittest.main()
