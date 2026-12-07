import gc
import unittest
import weakref

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.generator import Generator, _DISPATCH_CACHE
from sqlglot.optimizer.pushdown_predicates import pushdown_predicates


class TestAudit16PushdownFilterGeneratorState(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect(":memory:")
        self.duck.execute("CREATE TABLE t (g INT, x DOUBLE, y INT)")
        self.duck.execute(
            "INSERT INTO t VALUES (1, 10.0, 1), (1, 20.0, 1), (2, 10.0, 1), (2, 30.0, 0), (3, 10.0, 0)"
        )

    def tearDown(self) -> None:
        self.duck.close()

    def test_pushdown_predicates_blocks_ambiguous_empty_quoted_alias(self) -> None:
        # Duplicate empty quoted alias "" must NOT silently pick the second projection
        dup = sqlglot.parse_one(
            'SELECT t."" FROM (SELECT t.a AS "", t.b AS "" FROM x AS t) AS t WHERE t."" = 1'
        )
        dup_out = pushdown_predicates(dup).sql()
        self.assertNotIn("WHERE t.b = 1", dup_out)
        self.assertIn('WHERE t."" = 1', dup_out)

        # Empty quoted alias "" combined with * must NOT push down
        star = sqlglot.parse_one(
            'SELECT t."" FROM (SELECT t.a AS "", * FROM x AS t) AS t WHERE t."" = 1'
        )
        star_out = pushdown_predicates(star).sql()
        self.assertNotIn("WHERE t.a = 1", star_out)
        self.assertIn('WHERE t."" = 1', star_out)

        # Unaliased empty quoted column t."" alongside aliased t.b AS "" must NOT push down
        unaliased_dup = sqlglot.parse_one(
            'SELECT t."" FROM (SELECT t."", t.b AS "" FROM x AS t) AS t WHERE t."" = 1'
        )
        unaliased_dup_out = pushdown_predicates(unaliased_dup).sql()
        self.assertNotIn("WHERE t.b = 1", unaliased_dup_out)
        self.assertIn('WHERE t."" = 1', unaliased_dup_out)

        # Single unambiguous empty quoted alias "" without * may still push down safely
        single = sqlglot.parse_one(
            'SELECT t."" FROM (SELECT t.a AS "" FROM x AS t) AS t WHERE t."" = 1'
        )
        single_out = pushdown_predicates(single).sql()
        self.assertIn("WHERE t.a = 1", single_out)

    def test_oracle_variance_stddev_with_filter_and_window_live_duckdb(self) -> None:
        # Scalar FILTER on Oracle VARIANCE/STDDEV must attach FILTER inside CASE, not after END
        q_scalar = (
            "SELECT g, VARIANCE(x) FILTER (WHERE y > 0), STDDEV(x) FILTER (WHERE y > 0) "
            "FROM t GROUP BY g ORDER BY g"
        )
        out_duck = sqlglot.transpile(q_scalar, read="oracle", write="duckdb")[0]
        self.assertNotIn("END FILTER", out_duck)
        self.assertEqual(
            out_duck,
            "SELECT g, "
            "CASE COUNT(x) FILTER(WHERE y > 0) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE VARIANCE(x) FILTER(WHERE y > 0) END, "
            "CASE COUNT(x) FILTER(WHERE y > 0) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE STDDEV(x) FILTER(WHERE y > 0) END "
            "FROM t GROUP BY g ORDER BY g",
        )
        rows = self.duck.execute(out_duck).fetchall()
        self.assertEqual(rows[0][0], 1)
        self.assertAlmostEqual(rows[0][1], 50.0)
        self.assertAlmostEqual(rows[0][2], 50.0**0.5)
        self.assertEqual(rows[1], (2, 0.0, 0.0))
        self.assertEqual(rows[2], (3, None, None))

        for target in ("postgres", "presto"):
            with self.subTest(target=target):
                out = sqlglot.transpile(
                    "SELECT VARIANCE(x) FILTER (WHERE y > 0), STDDEV(x) FILTER (WHERE y > 0) FROM t",
                    read="oracle",
                    write=target,
                )[0]
                self.assertNotIn("END FILTER", out)
                self.assertIn("COUNT(x) FILTER(WHERE y > 0)", out)

        # Windowed FILTER on Oracle VARIANCE/STDDEV
        q_win = (
            "SELECT g, VARIANCE(x) FILTER (WHERE y > 0) OVER (PARTITION BY g), "
            "STDDEV(x) FILTER (WHERE y > 0) OVER (PARTITION BY g) "
            "FROM t ORDER BY g, x, y"
        )
        out_win = sqlglot.transpile(q_win, read="oracle", write="duckdb")[0]
        self.assertNotIn("END FILTER", out_win)
        self.assertEqual(
            out_win,
            "SELECT g, "
            "CASE COUNT(x) FILTER(WHERE y > 0) OVER (PARTITION BY g) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE VARIANCE(x) FILTER(WHERE y > 0) OVER (PARTITION BY g) END, "
            "CASE COUNT(x) FILTER(WHERE y > 0) OVER (PARTITION BY g) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE STDDEV(x) FILTER(WHERE y > 0) OVER (PARTITION BY g) END "
            "FROM t ORDER BY g, x, y",
        )
        win_rows = self.duck.execute(out_win).fetchall()
        self.assertEqual(win_rows[0][0], 1)
        self.assertAlmostEqual(win_rows[0][1], 50.0)
        self.assertAlmostEqual(win_rows[0][2], 50.0**0.5)
        self.assertEqual(win_rows[2], (2, 0.0, 0.0))
        self.assertEqual(win_rows[3], (2, 0.0, 0.0))
        self.assertEqual(win_rows[4], (3, None, None))

        # FILTER wrapped inside IGNORE NULLS OVER () must preserve FILTER (never drop it)
        out_ign_win = sqlglot.transpile(
            "SELECT VARIANCE(x) FILTER (WHERE y > 0) IGNORE NULLS OVER () FROM t",
            read="oracle",
            write="postgres",
        )[0]
        self.assertIn("FILTER(WHERE y > 0)", out_ign_win)
        self.assertNotIn("END FILTER", out_ign_win)

    def test_dispatch_cache_weak_key_no_memory_leak(self) -> None:
        self.assertIsInstance(_DISPATCH_CACHE, weakref.WeakKeyDictionary)

        def _make_and_use() -> weakref.ref:
            class _TempGen(Generator):
                pass

            _TempGen().sql(exp.Literal.number(1))
            self.assertIn(_TempGen, _DISPATCH_CACHE)
            return weakref.ref(_TempGen)

        ref = _make_and_use()
        gc.collect()
        self.assertIsNone(ref())

    def test_generator_copy_false_immutability_and_hash_preservation(self) -> None:
        # 1. _embed_ignore_nulls must not wipe live ancestor _hash under copy=False
        ast_ign = sqlglot.parse_one("SELECT ARRAY_AGG(x ORDER BY y) IGNORE NULLS FROM t")
        _ = hash(ast_ign)
        self.assertIsNotNone(ast_ign._hash)
        ast_ign.sql("bigquery", copy=False)
        self.assertIsNotNone(ast_ign._hash)

        # 2. struct_sql must not mutate PropertyEQ -> Alias in-place under copy=False
        struct_expr = exp.Struct(
            expressions=[
                exp.PropertyEQ(this=exp.to_identifier("a"), expression=exp.Literal.number(1))
            ]
        )
        orig_prop = struct_expr.expressions[0]
        self.assertEqual(struct_expr.sql(copy=False), "STRUCT(1 AS a)")
        self.assertIs(struct_expr.expressions[0], orig_prop)
        self.assertIsInstance(struct_expr.expressions[0], exp.PropertyEQ)

        # 3. arrayany_sql must not reparent children under copy=False
        arr_any = sqlglot.parse_one("SELECT ARRAY_ANY(arr, x -> x > 0) FROM t")
        aa_node = arr_any.find(exp.ArrayAny)
        assert aa_node is not None
        orig_this, orig_expr = aa_node.this, aa_node.expression
        arr_any.sql("clickhouse", copy=False)
        self.assertIs(orig_this.parent, aa_node)
        self.assertIs(orig_expr.parent, aa_node)

        # 4. getextract_sql must not mutate this.type or reparent under copy=False
        ge = exp.GetExtract(this=exp.array(exp.Literal.number(1)), expression=exp.Literal.number(0))
        ge_this, ge_expr = ge.this, ge.expression
        self.assertIsNone(ge_this.type)
        ge.sql("duckdb", copy=False)
        self.assertIsNone(ge_this.type)
        self.assertIs(ge_this.parent, ge)
        self.assertIs(ge_expr.parent, ge)

        # 5. datefromunixdate_sql must not reparent under copy=False
        dfu = exp.DateFromUnixDate(this=exp.column("d"))
        dfu_this = dfu.this
        dfu.sql("duckdb", copy=False)
        self.assertIs(dfu_this.parent, dfu)


if __name__ == "__main__":
    unittest.main()
