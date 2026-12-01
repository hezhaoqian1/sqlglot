from __future__ import annotations

import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.optimizer import optimize
from sqlglot.optimizer.eliminate_subqueries import eliminate_subqueries
from sqlglot.optimizer.normalize import normalize
from sqlglot.optimizer.pushdown_predicates import pushdown_predicates
from sqlglot.optimizer.simplify import simplify


class TestRegressionsOptNondeterministic(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect()
        self.duck.execute("CREATE TABLE big AS SELECT i AS a FROM range(1000) t(i)")
        self.sqlite = sqlite3.connect(":memory:")
        self.sqlite.execute("CREATE TABLE big (a INTEGER)")
        self.sqlite.executemany("INSERT INTO big VALUES (?)", [(i,) for i in range(1000)])

    def tearDown(self) -> None:
        self.duck.close()
        self.sqlite.close()

    def test_opt1_eliminate_subqueries_does_not_dedup_nondeterministic_or_tablesample(self) -> None:
        # 1a. Two independent RANDOM() derived tables must NOT collapse into one shared CTE.
        sql = """
        SELECT SUM(CASE WHEN x.r = y.r THEN 1 ELSE 0 END)
        FROM (SELECT a, RANDOM() AS r FROM big) x
        JOIN (SELECT a, RANDOM() AS r FROM big) y ON x.a = y.a
        """
        opt = optimize(sql, schema={"big": {"a": "INT"}}, dialect="duckdb")
        ctes = list(opt.find_all(exp.CTE))
        self.assertEqual(len(ctes), 2, opt.sql("duckdb"))
        # Live DuckDB proof: independent draws have 0 matches (previously 1000 matches!)
        before = self.duck.execute(sql).fetchone()[0]
        after = self.duck.execute(opt.sql("duckdb")).fetchone()[0]
        self.assertEqual(before, 0)
        self.assertEqual(after, 0)

        # 1b. Pre-existing CTE with RANDOM() must not be reused for a second identical derived table
        cte_sql = """
        WITH x AS (SELECT a, RANDOM() AS r FROM big)
        SELECT SUM(CASE WHEN x.r = y.r THEN 1 ELSE 0 END)
        FROM x
        JOIN (SELECT a, RANDOM() AS r FROM big) y ON x.a = y.a
        """
        opt_cte = eliminate_subqueries(sqlglot.parse_one(cte_sql, read="duckdb"))
        self.assertEqual(len(list(opt_cte.find_all(exp.CTE))), 2, opt_cte.sql("duckdb"))

        # 1c. Two TABLESAMPLE derived tables must NOT collapse into one shared CTE
        sample_sql = """
        SELECT COUNT(*)
        FROM (SELECT a FROM big TABLESAMPLE BERNOULLI (50 PERCENT)) x
        JOIN (SELECT a FROM big TABLESAMPLE BERNOULLI (50 PERCENT)) y ON x.a = y.a
        """
        elim_sample = eliminate_subqueries(sqlglot.parse_one(sample_sql, read="duckdb"))
        self.assertEqual(len(list(elim_sample.find_all(exp.CTE))), 2, elim_sample.sql("duckdb"))
        opt_sample = optimize(sample_sql, schema={"big": {"a": "INT"}}, dialect="duckdb")
        self.assertEqual(
            len(list(opt_sample.find_all(exp.TableSample))), 2, opt_sample.sql("duckdb")
        )

        # Deterministic duplicate derived tables STILL deduplicate normally
        det_sql = """
        SELECT COUNT(*)
        FROM (SELECT a + 1 AS v FROM big) x
        JOIN (SELECT a + 1 AS v FROM big) y ON x.v = y.v
        """
        opt_det = eliminate_subqueries(sqlglot.parse_one(det_sql, read="duckdb"))
        self.assertEqual(len(list(opt_det.find_all(exp.CTE))), 1, opt_det.sql("duckdb"))

    def test_opt2_pushdown_predicates_does_not_push_nondeterministic_predicate(self) -> None:
        # Outer predicate with RANDOM() must NOT be pushed below SELECT DISTINCT
        sql = "SELECT a FROM (SELECT DISTINCT a % 2 AS a FROM big) x WHERE a + RANDOM() > 0.9999"
        opt = optimize(sql, schema={"big": {"a": "INT"}}, dialect="duckdb")
        cte = opt.find(exp.CTE)
        self.assertIsNotNone(cte)
        assert cte is not None
        self.assertIsNone(cte.this.args.get("where"), opt.sql("duckdb"))
        self.assertIsNotNone(opt.args.get("where"), opt.sql("duckdb"))

        # Direct pushdown_predicates call on join / derived table also preserves outer RANDOM()
        join_sql = (
            "SELECT x.a FROM (SELECT DISTINCT a FROM big) AS x WHERE x.a > 0 AND RANDOM() < 0.5"
        )
        pushed = pushdown_predicates(sqlglot.parse_one(join_sql, read="duckdb"))
        inner_select = pushed.find(exp.Subquery).this
        self.assertIsNone(inner_select.find(exp.Rand), pushed.sql("duckdb"))
        # Deterministic conjunct x.a > 0 CAN still be pushed
        self.assertIsNotNone(inner_select.args.get("where"), pushed.sql("duckdb"))

    def test_opt3_simplify_preserves_nondeterministic_between_case_uniq_absorb(self) -> None:
        # 3a. rewrite_between must not duplicate nondeterministic `this`
        between_sql = "SELECT COUNT(*) FROM big WHERE (ABS(RANDOM()) % 10) BETWEEN 8 AND 2"
        opt_between = optimize(between_sql, schema={"big": {"a": "INT"}}, dialect="sqlite")
        self.assertIsNotNone(opt_between.find(exp.Between), opt_between.sql("sqlite"))
        self.assertEqual(len(list(opt_between.find_all(exp.Rand))), 1, opt_between.sql("sqlite"))
        # Live SQLite proof: 0 before, MUST stay 0 after (previously ~65!)
        self.assertEqual(self.sqlite.execute(between_sql).fetchone()[0], 0)
        self.assertEqual(self.sqlite.execute(opt_between.sql("sqlite")).fetchone()[0], 0)

        # SYMMETRIC BETWEEN with nondeterministic bound must not duplicate bound
        sym_expr = simplify(sqlglot.parse_one("a BETWEEN SYMMETRIC RANDOM() AND 10"))
        self.assertIsNotNone(sym_expr.find(exp.Between), sym_expr.sql())
        self.assertEqual(len(list(sym_expr.find_all(exp.Rand))), 1, sym_expr.sql())

        # 3b. simplify_conditionals must not lower simple CASE with nondeterministic `this`
        case_sql = (
            "SELECT COUNT(*) FROM big "
            "WHERE (CASE ABS(RANDOM()) % 2 WHEN 0 THEN 1 WHEN 1 THEN 1 ELSE 0 END) = 0"
        )
        opt_case = optimize(case_sql, schema={"big": {"a": "INT"}}, dialect="sqlite")
        self.assertEqual(len(list(opt_case.find_all(exp.Rand))), 1, opt_case.sql("sqlite"))
        # Live SQLite proof: 0 before, MUST stay 0 after (previously ~250!)
        self.assertEqual(self.sqlite.execute(case_sql).fetchone()[0], 0)
        self.assertEqual(self.sqlite.execute(opt_case.sql("sqlite")).fetchone()[0], 0)

        # 3c. uniq_sort must not deduplicate identical nondeterministic conjuncts/disjuncts
        #     AND must sort safely without TypeError when mixed with other predicates
        dup_rand = simplify(sqlglot.parse_one("RANDOM() > 0 AND RANDOM() > 0"))
        self.assertEqual(len(list(dup_rand.find_all(exp.Rand))), 2, dup_rand.sql())

        mixed_rand = simplify(
            sqlglot.parse_one("RANDOM() > 0 AND a = 1 AND RANDOM() > 0 AND a = 1")
        )
        self.assertEqual(len(list(mixed_rand.find_all(exp.Rand))), 2, mixed_rand.sql())
        self.assertEqual(mixed_rand.sql().count("a = 1"), 1, mixed_rand.sql())

        # 3d. absorb_and_eliminate must not absorb or eliminate nondeterministic operands
        absorb_expr = simplify(
            sqlglot.parse_one("(RANDOM() < 0.5) AND ((RANDOM() < 0.5) OR a = 1)")
        )
        self.assertEqual(len(list(absorb_expr.find_all(exp.Rand))), 2, absorb_expr.sql())

        # 3e. remove_complements must not collapse A AND NOT A / A OR NOT A when A is nondeterministic
        and_comp_sql = (
            "SELECT COUNT(*) FROM big "
            "WHERE (RANDOM() < 0.5) IS TRUE AND NOT ((RANDOM() < 0.5) IS TRUE)"
        )
        opt_and_comp = optimize(and_comp_sql, schema={"big": {"a": "INT"}}, dialect="duckdb")
        self.assertEqual(len(list(opt_and_comp.find_all(exp.Rand))), 2, opt_and_comp.sql("duckdb"))
        # Live DuckDB proof: ~250/1000 rows pass (never collapsed to FALSE = 0 rows)
        self.assertGreater(self.duck.execute(opt_and_comp.sql("duckdb")).fetchone()[0], 100)

        or_comp_sql = (
            "SELECT COUNT(*) FROM big "
            "WHERE (RANDOM() < 0.5) IS TRUE OR NOT ((RANDOM() < 0.5) IS TRUE)"
        )
        opt_or_comp = optimize(or_comp_sql, schema={"big": {"a": "INT"}}, dialect="duckdb")
        self.assertEqual(len(list(opt_or_comp.find_all(exp.Rand))), 2, opt_or_comp.sql("duckdb"))
        # Live DuckDB proof: ~750/1000 rows pass (never collapsed to TRUE = 1000 rows)
        self.assertLess(self.duck.execute(opt_or_comp.sql("duckdb")).fetchone()[0], 900)

    def test_opt4_normalize_does_not_duplicate_nondeterministic_subexpressions(self) -> None:
        # Distributing (a = 1 AND a = 2) OR RANDOM() < 0.5 must NOT duplicate RANDOM()
        sql = "SELECT COUNT(*) FROM big WHERE (a = 1 AND a = 2) OR RANDOM() < 0.5"
        opt = optimize(sql, schema={"big": {"a": "INT"}}, dialect="duckdb")
        self.assertEqual(len(list(opt.find_all(exp.Rand))), 1, opt.sql("duckdb"))

        # Two-sided distribution with nondeterministic operand must also avoid duplication
        two_sided = normalize(sqlglot.parse_one("(a = 1 AND RANDOM() < 0.5) OR (b = 1 AND c = 1)"))
        self.assertEqual(len(list(two_sided.find_all(exp.Rand))), 1, two_sided.sql())

        # Deterministic CNF distribution continues working normally
        det = normalize(sqlglot.parse_one("(a = 1 AND b = 2) OR c = 3"))
        self.assertEqual(det.sql(), "(a = 1 OR c = 3) AND (b = 2 OR c = 3)")


if __name__ == "__main__":
    unittest.main()
