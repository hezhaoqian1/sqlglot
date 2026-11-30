import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.optimizer import optimize
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.optimizer.eliminate_joins import eliminate_joins


class TestRegressionsOptimizerAud51EliminateJoinsUnknownAndPivot(unittest.TestCase):
    def test_duckdb_unknown_and_scalar_subquery_join_keys_do_not_drop_rows(self):
        con = duckdb.connect()
        try:
            con.execute(
                """
                CREATE TABLE a (id INT, i INT);
                INSERT INTO a VALUES (1, 1), (2, 2);
                CREATE TABLE u_int_str (s VARCHAR);
                INSERT INTO u_int_str VALUES ('1'), ('01');
                CREATE TABLE u_int (i INT);
                INSERT INTO u_int VALUES (1), (2);
                CREATE TABLE u_str (s VARCHAR);
                INSERT INTO u_str VALUES ('a'), ('A');
                """
            )
            schema = {
                "a": {"id": "INT", "i": "INT"},
                "u_int_str": {"s": "VARCHAR"},
                "u_int": {"i": "INT"},
                "u_str": {"s": "VARCHAR"},
            }

            cases = [
                (
                    "unannotated builtin BIT_COUNT(a.i) = u.s",
                    "SELECT a.id FROM a LEFT JOIN (SELECT DISTINCT u_int_str.s FROM u_int_str) AS u ON BIT_COUNT(a.i) = u.s ORDER BY a.id",
                ),
                (
                    "unannotated builtin COALESCE(BIT_COUNT(a.i), NULL) = u.s",
                    "SELECT a.id FROM a LEFT JOIN (SELECT DISTINCT u_int_str.s FROM u_int_str) AS u ON COALESCE(BIT_COUNT(a.i), NULL) = u.s ORDER BY a.id",
                ),
                (
                    "scalar subquery (SELECT 1) = u.s",
                    "SELECT a.id FROM a LEFT JOIN (SELECT DISTINCT u_int_str.s FROM u_int_str) AS u ON (SELECT 1) = u.s ORDER BY a.id",
                ),
                (
                    "correlated scalar subquery (SELECT a.i) = u.s",
                    "SELECT a.id FROM a LEFT JOIN (SELECT DISTINCT u_int_str.s FROM u_int_str) AS u ON (SELECT a.i) = u.s ORDER BY a.id",
                ),
                (
                    "scalar subquery reading COLLATE CTE",
                    "WITH c AS (SELECT 'a' COLLATE NOCASE AS s) SELECT a.id FROM a LEFT JOIN (SELECT DISTINCT u_str.s FROM u_str) AS u ON (SELECT c.s FROM c LIMIT 1) = u.s ORDER BY a.id",
                ),
            ]

            for label, sql in cases:
                with self.subTest(label=label):
                    orig = con.execute(sql).fetchall()
                    opt_sql = optimize(sql, schema=schema, dialect="duckdb").sql("duckdb")
                    self.assertEqual(con.execute(opt_sql).fetchall(), orig, f"opt: {opt_sql}")

            # Even without schema, scalar subquery INT vs VARCHAR VALUES must not drop the join
            sql_no_schema = (
                "SELECT a.id FROM a "
                "LEFT JOIN (SELECT DISTINCT t.s FROM (VALUES ('1'), ('01')) AS t(s)) AS u "
                "ON (SELECT 1) = u.s ORDER BY a.id"
            )
            orig_no_schema = con.execute(sql_no_schema).fetchall()
            elim_no_schema = eliminate_joins(
                sqlglot.parse_one(sql_no_schema, read="duckdb"), dialect="duckdb"
            ).sql("duckdb")
            self.assertEqual(con.execute(elim_no_schema).fetchall(), orig_no_schema)
        finally:
            con.close()

    def test_pivot_and_unpivot_over_cte_and_derived_alias_column_lists(self):
        pivot_expr = annotate_types(
            sqlglot.parse_one(
                "WITH c AS (SELECT 1 AS x, 2 AS y) "
                "SELECT p.col1 FROM c AS t(a, b) PIVOT (SUM(b) FOR a IN (1 AS col1)) AS p",
                read="duckdb",
            ),
            dialect="duckdb",
        )
        self.assertTrue(pivot_expr.expressions[0].is_type(exp.DType.BIGINT))

        unpivot_expr = annotate_types(
            sqlglot.parse_one(
                "WITH c AS (SELECT 1 AS x, 2 AS y) "
                "SELECT p.val FROM c AS t(a, b) UNPIVOT (val FOR k IN (a, b)) AS p",
                read="duckdb",
            ),
            dialect="duckdb",
        )
        self.assertTrue(unpivot_expr.expressions[0].is_type(exp.DType.INT))

        derived_unpivot_expr = annotate_types(
            sqlglot.parse_one(
                "SELECT p.val FROM (SELECT 1 AS x, 2 AS y) AS t(a, b) UNPIVOT (val FOR k IN (a, b)) AS p",
                read="duckdb",
            ),
            dialect="duckdb",
        )
        self.assertTrue(derived_unpivot_expr.expressions[0].is_type(exp.DType.INT))

        con = duckdb.connect()
        try:
            con.execute("CREATE TABLE b (s VARCHAR); INSERT INTO b VALUES ('1'), ('01');")
            sql = (
                "WITH c AS (SELECT 1 AS x, 2 AS y) "
                "SELECT p.val FROM c AS t(a, b) UNPIVOT (val FOR k IN (a)) AS p "
                "LEFT JOIN (SELECT DISTINCT b.s FROM b) AS u ON p.val = u.s"
            )
            orig = con.execute(sql).fetchall()
            opt_sql = optimize(sql, schema={"b": {"s": "VARCHAR"}}, dialect="duckdb").sql("duckdb")
            self.assertEqual(con.execute(opt_sql).fetchall(), orig, f"opt: {opt_sql}")
        finally:
            con.close()

    def test_safe_same_type_scalar_subquery_and_schemaless_joins_still_eliminate(self):
        schema = {"a": {"id": "INT", "i": "INT"}, "u_int": {"i": "INT"}}
        opt = optimize(
            "SELECT a.id FROM a LEFT JOIN (SELECT DISTINCT u_int.i FROM u_int) AS u ON (SELECT 1) = u.i",
            schema=schema,
            dialect="duckdb",
        )
        self.assertNotIn("LEFT JOIN", opt.sql("duckdb"))

        schemaless = eliminate_joins(
            sqlglot.parse_one(
                "SELECT x.a FROM x LEFT JOIN (SELECT DISTINCT y.b FROM y) AS y ON x.b = y.b"
            )
        )
        self.assertEqual(schemaless.sql(), "SELECT x.a FROM x")


if __name__ == "__main__":
    unittest.main()
