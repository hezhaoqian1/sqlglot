import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestAud21GroupConcatOrder(unittest.TestCase):
    con: duckdb.DuckDBPyConnection

    @classmethod
    def setUpClass(cls) -> None:
        cls.con = duckdb.connect()
        cls.con.execute(
            "CREATE TABLE t1 (grp INT, name VARCHAR, pos INT);"
            "INSERT INTO t1 VALUES (1, 'WRONG1', 1), (2, 'WRONG2', 2);"
        )
        cls.con.execute(
            "CREATE TABLE t2 (grp INT, name VARCHAR, pos INT);"
            "INSERT INTO t2 VALUES (1, 'b', 2), (1, 'a', 1), (2, 'd', 2), (2, 'c', 1);"
        )
        cls.con.execute("CREATE TABLE t3 (grp INT); INSERT INTO t3 VALUES (1), (2);")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.con.close()

    def test_nested_string_agg_subquery_not_obliterated_live_duckdb(self) -> None:
        sql = (
            "SELECT STRING_AGG("
            "(SELECT STRING_AGG(name, '-' ORDER BY pos) FROM t2 WHERE t2.grp = t1.grp), ',')"
            " FROM t1"
        )
        orig_rows = self.con.execute(sql).fetchall()
        self.assertEqual(orig_rows, [("a-b,c-d",)])

        roundtripped = sqlglot.transpile(sql, read="duckdb", write="duckdb")[0]
        self.assertIn("SELECT LISTAGG(name, '-' ORDER BY pos) FROM t2", roundtripped)
        self.assertEqual(self.con.execute(roundtripped).fetchall(), orig_rows)

        for target in ("snowflake", "oracle", "postgres", "bigquery"):
            with self.subTest(target=target):
                out = sqlglot.transpile(
                    sql, read="duckdb", write=target, unsupported_level=sqlglot.ErrorLevel.IGNORE
                )[0]
                self.assertIn("FROM t2", out)
                self.assertNotIn("LISTAGG(name, ',') WITHIN GROUP (ORDER BY pos)", out)

    def test_scalar_subquery_order_by_not_hoisted_live_duckdb(self) -> None:
        sql = (
            "SELECT STRING_AGG("
            "(SELECT name FROM t2 WHERE t2.grp = t1.grp ORDER BY pos DESC LIMIT 1), ',')"
            " FROM t1"
        )
        orig_rows = self.con.execute(sql).fetchall()
        self.assertEqual(orig_rows, [("b,d",)])

        roundtripped = sqlglot.transpile(sql, read="duckdb", write="duckdb")[0]
        self.assertEqual(
            roundtripped,
            "SELECT LISTAGG((SELECT name FROM t2 WHERE t2.grp = t1.grp ORDER BY pos DESC LIMIT 1), ',') FROM t1",
        )
        self.assertEqual(self.con.execute(roundtripped).fetchall(), orig_rows)

        # Table t3 has no `pos` column; hoisting `ORDER BY pos DESC` caused Binder Error.
        sql_t3 = (
            "SELECT STRING_AGG("
            "(SELECT name FROM t2 WHERE t2.grp = t3.grp ORDER BY pos DESC LIMIT 1), ',')"
            " FROM t3"
        )
        roundtripped_t3 = sqlglot.transpile(sql_t3, read="duckdb", write="duckdb")[0]
        self.assertEqual(self.con.execute(roundtripped_t3).fetchall(), [("b,d",)])

    def test_nested_array_agg_order_and_distinct_not_obliterated(self) -> None:
        sql_order = (
            "SELECT STRING_AGG(ARRAY_TO_STRING(ARRAY_AGG(name ORDER BY pos), '-'), ',') FROM t1"
        )
        self.assertEqual(
            sqlglot.transpile(sql_order, read="duckdb", write="duckdb")[0],
            "SELECT LISTAGG(ARRAY_TO_STRING(ARRAY_AGG(name ORDER BY pos), '-'), ',') FROM t1",
        )

        # DISTINCT wrapping a scalar subquery with ORDER BY must not hoist ORDER BY.
        sql_distinct_subq = (
            "SELECT STRING_AGG(DISTINCT (SELECT name FROM t2 ORDER BY pos LIMIT 1), ',') FROM t1"
        )
        self.assertEqual(
            sqlglot.transpile(sql_distinct_subq, read="duckdb", write="duckdb")[0],
            "SELECT LISTAGG(DISTINCT (SELECT name FROM t2 ORDER BY pos LIMIT 1), ',') FROM t1",
        )

        # T-SQL _string_agg_sql must not descend into nested ARRAY_AGG(DISTINCT ...).
        sql_nested_distinct = (
            "SELECT STRING_AGG(ARRAY_TO_STRING(ARRAY_AGG(DISTINCT name), '-'), ',') FROM t1"
        )
        tsql_out = sqlglot.transpile(sql_nested_distinct, read="duckdb", write="tsql")[0]
        self.assertIn("ARRAY_AGG(DISTINCT name)", tsql_out)

    def test_direct_top_level_order_limit_and_distinct_preserved(self) -> None:
        self.assertEqual(
            sqlglot.transpile(
                "SELECT STRING_AGG(DISTINCT a, ',' ORDER BY b DESC)", read="duckdb", write="duckdb"
            )[0],
            "SELECT LISTAGG(DISTINCT a, ',' ORDER BY b DESC)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT STRING_AGG(DISTINCT a, ',' ORDER BY b LIMIT 5)",
                read="bigquery",
                write="bigquery",
            )[0],
            "SELECT STRING_AGG(DISTINCT a, ',' ORDER BY b LIMIT 5)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT LISTAGG(DISTINCT a, ',') WITHIN GROUP (ORDER BY b DESC)",
                read="snowflake",
                write="tsql",
                unsupported_level=sqlglot.ErrorLevel.IGNORE,
            )[0],
            "SELECT STRING_AGG(a, ',') WITHIN GROUP (ORDER BY CASE WHEN b IS NULL THEN 1 ELSE 0 END DESC, b DESC)",
        )
        # Malformed Order(this=None) under GroupConcat renders cleanly without duplicate ORDER BY.
        malformed = exp.GroupConcat(
            this=exp.Order(expressions=[exp.Ordered(this=exp.column("b"), nulls_first=True)])
        )
        self.assertEqual(malformed.sql("duckdb"), "LISTAGG(',' ORDER BY b NULLS FIRST)")
        self.assertEqual(malformed.sql("tsql"), "STRING_AGG(',') WITHIN GROUP (ORDER BY b)")


if __name__ == "__main__":
    unittest.main()
