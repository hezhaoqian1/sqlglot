import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot.optimizer import optimize
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.optimizer.simplify import simplify


class TestOptSimp2CoalesceUnknownType(unittest.TestCase):
    def setUp(self) -> None:
        self.con = duckdb.connect()
        self.con.execute(
            """
            CREATE TABLE t (id INT, s VARCHAR, n INT, d DOUBLE);
            INSERT INTO t VALUES
                (1, '10', 10, 10.0),
                (2, '2', 2, 2.0),
                (3, NULL, NULL, NULL);
            """
        )
        self.sqlite = sqlite3.connect(":memory:")
        self.sqlite.executescript(
            """
            CREATE TABLE t (id INT, s TEXT, n INT);
            INSERT INTO t VALUES (1, '10', 10), (2, '2', 2), (3, NULL, NULL);
            """
        )
        self.schema = {
            "t": {"id": "INT", "s": "VARCHAR", "n": "INT", "d": "DOUBLE"},
        }

    def tearDown(self) -> None:
        self.con.close()
        self.sqlite.close()

    def _optimize_coalesce(self, sql: str, *, dialect: str = "duckdb") -> str:
        tree = sqlglot.parse_one(sql, read=dialect)
        opt = optimize(tree, schema=self.schema, dialect=dialect)
        opt = simplify(opt, dialect=dialect, coalesce_simplification=True)
        return opt.sql(dialect)

    def _assert_duckdb_matches(self, sql: str) -> str:
        expected = self.con.execute(sql).fetchall()
        opt_sql = self._optimize_coalesce(sql, dialect="duckdb")
        actual = self.con.execute(opt_sql).fetchall()
        self.assertEqual(actual, expected, f"SQL: {sql}\nOPT: {opt_sql}")
        return opt_sql

    def test_nonnull_first_arg_preserves_cross_type_coercion(self) -> None:
        cases = [
            "SELECT COALESCE('10', 2) < '9'",
            "SELECT COALESCE('10', 2) > '9'",
            "SELECT COALESCE('10', 2, '3') < '9'",
            "SELECT COALESCE('10', 2)",
            "SELECT typeof(COALESCE('10', 2))",
            "SELECT typeof(COALESCE('1.5', 2.0))",
            "SELECT COALESCE('2024-01-01', DATE '2024-01-02')",
            "SELECT typeof(COALESCE('2024-01-01', DATE '2024-01-02'))",
            "SELECT COALESCE(DATE '2024-01-01', 'not-a-date')",
            "SELECT COALESCE('1.5', 2) < '9'",
            "SELECT COALESCE('10', n) < '9' FROM t ORDER BY id",
            "SELECT typeof(COALESCE('10', n)) FROM t ORDER BY id",
            "SELECT COALESCE('10', LIST_EXTRACT([n], 1)) < '9' FROM t ORDER BY id",
            "SELECT COALESCE(1, LIST_EXTRACT([d], 1)) < '10.5' FROM t ORDER BY id",
            "SELECT typeof(COALESCE(1, LIST_EXTRACT([d], 1))) FROM t ORDER BY id",
            "SELECT CAST(COALESCE(CAST(1 AS DECIMAL), CAST(2 AS DECIMAL(10, 4))) AS VARCHAR)",
            "SELECT CAST(COALESCE(1.0, CAST(2 AS DECIMAL(10, 4))) AS VARCHAR)",
        ]
        for sql in cases:
            with self.subTest(sql=sql):
                self._assert_duckdb_matches(sql)

        # Runtime conversion errors must not be silently suppressed by dropping integer/decimal/date args.
        for err_sql in (
            "SELECT COALESCE('a', 1)",
            "SELECT COALESCE('1.5', 2.0) < '10'",
            "SELECT COALESCE('not-a-date', DATE '2024-01-01')",
        ):
            with self.subTest(err_sql=err_sql):
                opt_sql = self._optimize_coalesce(err_sql)
                with self.assertRaises(duckdb.ConversionException):
                    self.con.execute(opt_sql).fetchall()

    def test_coalesce_comparison_preserves_cross_type_coercion(self) -> None:
        # Live DuckDB silent wrong result: COALESCE(n, '10') coerces '10' to INT (10 < 9 is FALSE),
        # whereas substituting '10' < '9' compares strings (TRUE) and wrongly includes row 3!
        cases = [
            "SELECT id FROM t WHERE COALESCE(n, '10') < '9' ORDER BY id",
            "SELECT id FROM t WHERE '9' > COALESCE(n, '10') ORDER BY id",
            "SELECT id, COALESCE(n, '10') < '9' FROM t ORDER BY id",
            "SELECT id FROM t WHERE COALESCE(n, NULL, '10') < '9' ORDER BY id",
            "SELECT id FROM t WHERE COALESCE(n, 10, '2') < '9' ORDER BY id",
            "SELECT id FROM t WHERE COALESCE(n, '10', 2) < '9' ORDER BY id",
            "SELECT id FROM t WHERE COALESCE(LIST_EXTRACT([n], 1), '10') < '9' ORDER BY id",
            "SELECT id FROM t WHERE COALESCE(LIST_EXTRACT([d], 1), 10) < '10.5' ORDER BY id",
            "SELECT id FROM t WHERE COALESCE(n, 10, LIST_EXTRACT([d], 1)) < '10.5' ORDER BY id",
        ]
        for sql in cases:
            with self.subTest(sql=sql):
                self._assert_duckdb_matches(sql)

        # Runtime conversion error on incompatible fallback literal must not be suppressed.
        opt_conv = self._optimize_coalesce("SELECT id FROM t WHERE COALESCE(n, 'abc') < '9'")
        with self.assertRaises(duckdb.ConversionException):
            self.con.execute(opt_conv).fetchall()

        # Binder errors from mixed-type COALESCE must not be silently swallowed.
        for binder_sql in (
            "SELECT COALESCE('10', NULL, 2) < '9'",
            "SELECT COALESCE(NULL, '10', 2) < '9'",
            "SELECT id FROM t WHERE COALESCE(s, 2) < '9' ORDER BY id",
            "SELECT id FROM t WHERE COALESCE(s, '5', 2) < '9' ORDER BY id",
            "SELECT id FROM t WHERE COALESCE(s, n, '10') < '9' ORDER BY id",
            "SELECT id FROM t WHERE COALESCE(s, DATE '2024-01-02') > '2024-01-01'",
        ):
            with self.subTest(binder_sql=binder_sql):
                opt_sql = self._optimize_coalesce(binder_sql)
                with self.assertRaises(duckdb.BinderException):
                    self.con.execute(opt_sql).fetchall()

        # Narrower fallback arg (INT inside DOUBLE COALESCE) compared against cross-family string
        # literal must not substitute `10 < '10.5'` (which fails in Postgres).
        pg_opt = self._optimize_coalesce(
            "SELECT id FROM t WHERE COALESCE(d, 10) < '10.5'", dialect="postgres"
        )
        self.assertIn("COALESCE", pg_opt)

        # SQLite flexible-typing parity: must preserve results too.
        for sql in (
            "SELECT COALESCE('10', 2) < '9'",
            "SELECT id FROM t WHERE COALESCE(s, 2) < '9' ORDER BY id",
            "SELECT id FROM t WHERE COALESCE(n, '10') < '9' ORDER BY id",
        ):
            with self.subTest(sqlite_sql=sql):
                expected = self.sqlite.execute(sql).fetchall()
                opt_sql = self._optimize_coalesce(sql, dialect="sqlite")
                self.assertEqual(self.sqlite.execute(opt_sql).fetchall(), expected, opt_sql)

    def test_unannotated_and_standalone_cross_type_coalesce_not_folded(self) -> None:
        for sql in (
            "SELECT COALESCE('10', 2) < '9'",
            "SELECT COALESCE('10', 2)",
            "SELECT COALESCE('10', -2) < '9'",
            "SELECT COALESCE('a', 1)",
            "SELECT COALESCE(1, '2')",
            "SELECT COALESCE(1, 2.5)",
            "SELECT COALESCE('10', x) < '9'",
            "SELECT COALESCE(x, '10') < '9'",
            "SELECT COALESCE(x, 10) < '10.5'",
        ):
            with self.subTest(sql=sql):
                # Without annotate_types
                unannotated = simplify(
                    sqlglot.parse_one(sql, read="duckdb"),
                    dialect="duckdb",
                    coalesce_simplification=True,
                )
                self.assertIn("COALESCE", unannotated.sql("duckdb"))

                # With annotate_types
                annotated = annotate_types(sqlglot.parse_one(sql, read="duckdb"), dialect="duckdb")
                simplified = simplify(annotated, dialect="duckdb", coalesce_simplification=True)
                self.assertIn("COALESCE", simplified.sql("duckdb"))

    def test_compatible_and_null_only_coalesce_still_simplifies(self) -> None:
        opt_same_str = self._assert_duckdb_matches("SELECT COALESCE('10', '20')")
        self.assertNotIn("COALESCE", opt_same_str)

        opt_null_str = self._assert_duckdb_matches("SELECT COALESCE('10', NULL)")
        self.assertNotIn("COALESCE", opt_null_str)

        # Dialects where SUPPORTS_NULL_TYPE=False (BigQuery DEFAULT_NULL_TYPE=INT64) must still
        # treat untyped literal NULL as non-coercing while keeping CAST(NULL AS INT64) typed.
        bq_null = simplify(
            annotate_types(
                sqlglot.parse_one("SELECT COALESCE('10', NULL)", read="bigquery"),
                dialect="bigquery",
            ),
            dialect="bigquery",
            coalesce_simplification=True,
        ).sql("bigquery")
        self.assertEqual(bq_null, "SELECT '10'")

        bq_cast_null = simplify(
            annotate_types(
                sqlglot.parse_one("SELECT COALESCE('10', CAST(NULL AS INT64))", read="bigquery"),
                dialect="bigquery",
            ),
            dialect="bigquery",
            coalesce_simplification=True,
        ).sql("bigquery")
        self.assertIn("COALESCE", bq_cast_null)

        opt_same_int = self._assert_duckdb_matches("SELECT COALESCE(10, 20)")
        self.assertNotIn("COALESCE", opt_same_int)

        opt_col_same = self._assert_duckdb_matches(
            "SELECT id FROM t WHERE COALESCE(n, 2) = 2 ORDER BY id"
        )
        self.assertNotIn("COALESCE", opt_col_same)

        opt_col_str = self._assert_duckdb_matches(
            "SELECT id FROM t WHERE COALESCE(s, '5') = '5' ORDER BY id"
        )
        self.assertNotIn("COALESCE", opt_col_str)

        # Unannotated column with same-family fallback still simplifies (matches simplify.sql).
        self.assertEqual(
            simplify(sqlglot.parse_one("COALESCE(x, 1) = 2"), coalesce_simplification=True).sql(),
            "NOT x IS NULL AND x = 2",
        )
        self.assertEqual(
            simplify(
                sqlglot.parse_one("COALESCE(CAST(CAST('2023-01-01' AS TIMESTAMP) AS DATE), x)"),
                coalesce_simplification=True,
            ).sql(),
            "CAST(CAST('2023-01-01' AS TIMESTAMP) AS DATE)",
        )


if __name__ == "__main__":
    unittest.main()
