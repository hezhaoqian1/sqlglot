from __future__ import annotations

import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot.optimizer import optimize
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.optimizer.canonicalize import canonicalize
from sqlglot.optimizer.simplify import simplify


class TestOptFloat1IEEE754(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect()
        self.addCleanup(self.duck.close)
        self.duck.execute(
            "CREATE TABLE tf (x DOUBLE, y DOUBLE, z DOUBLE); "
            "INSERT INTO tf VALUES "
            "(1.0, 1e20, -1e20), "
            "(0.2, 0.1, 0.3), "
            "(0.0, 0.0, 0.0), "
            "(1e-20, 1.0, 1.0), "
            "(1e16, 1.0, 1.0), "
            "(1e-308, 1e308, 1e10), "
            "(9007199254740992.0, 1.0, 1.0), "
            "(CAST('Infinity' AS DOUBLE), 1.0, 1.0)"
        )
        self.duck.execute("CREATE TABLE ti (n INT); INSERT INTO ti VALUES (0), (1), (2), (3)")
        self.duck.execute("CREATE TABLE td (d DECIMAL(10, 8)); INSERT INTO td VALUES (0.00000002)")
        self.duck_schema: dict[str, dict[str, str]] = {
            "tf": {"x": "DOUBLE", "y": "DOUBLE", "z": "DOUBLE"},
            "ti": {"n": "INT"},
            "td": {"d": "DECIMAL(10, 8)"},
        }

        self.sqlite = sqlite3.connect(":memory:")
        self.addCleanup(self.sqlite.close)
        self.sqlite.executescript(
            """
            CREATE TABLE tf (x REAL, y REAL, z REAL);
            INSERT INTO tf VALUES
                (1.0, 1e20, -1e20),
                (0.2, 0.1, 0.3),
                (0.0, 0.0, 0.0),
                (1e-20, 1.0, 1.0),
                (1e16, 1.0, 1.0),
                (1e-308, 1e308, 1e10),
                (9007199254740992.0, 1.0, 1.0);
            CREATE TABLE ti (n INTEGER);
            INSERT INTO ti VALUES (0), (1), (2), (3);
            CREATE TABLE ti_flex (a INTEGER, b INTEGER, c INTEGER);
            INSERT INTO ti_flex VALUES (1, 1e20, -1e20), (9223372036854775808.0, 0, 0);
            """
        )
        self.sqlite_schema: dict[str, dict[str, str]] = {
            "tf": {"x": "REAL", "y": "REAL", "z": "REAL"},
            "ti": {"n": "INTEGER"},
            "ti_flex": {"a": "INTEGER", "b": "INTEGER", "c": "INTEGER"},
        }

    def _assert_duckdb_equiv(self, sql: str) -> None:
        expected = self.duck.execute(sql).fetchall()
        for schema in (self.duck_schema, None):
            with self.subTest(sql=sql, schema=schema is not None):
                optimized = optimize(
                    sqlglot.parse_one(sql, read="duckdb"), schema=schema, dialect="duckdb"
                ).sql("duckdb")
                actual = self.duck.execute(optimized).fetchall()
                self.assertEqual(actual, expected, f"ORIG: {sql}\nOPT:  {optimized}")

    def _assert_sqlite_equiv(self, sql: str) -> None:
        expected = self.sqlite.execute(sql).fetchall()
        for schema in (self.sqlite_schema, None):
            with self.subTest(sql=sql, schema=schema is not None):
                optimized = optimize(
                    sqlglot.parse_one(sql, read="sqlite"), schema=schema, dialect="sqlite"
                ).sql("sqlite")
                actual = self.sqlite.execute(optimized).fetchall()
                self.assertEqual(actual, expected, f"ORIG: {sql}\nOPT:  {optimized}")

    def test_duckdb_cast_and_literal_folding_live(self) -> None:
        queries = [
            "SELECT CAST(0.1 AS DOUBLE) + CAST(0.2 AS DOUBLE) = CAST(0.3 AS DOUBLE)",
            "SELECT CAST(-0.1 AS DOUBLE) + CAST(-0.2 AS DOUBLE) = CAST(-0.3 AS DOUBLE)",
            "SELECT typeof(CAST(0.1 + 0.2 AS DOUBLE))",
            "SELECT CAST(CAST(0.1 AS DOUBLE) AS DOUBLE) + CAST(0.2 AS DOUBLE) = CAST(0.3 AS DOUBLE)",
            "WITH t AS (SELECT 0.1 AS a, 0.2 AS b, 0.3 AS c) "
            "SELECT CAST(t.a AS DOUBLE) + CAST(t.b AS DOUBLE) = CAST(t.c AS DOUBLE) FROM t",
            "WITH t AS (SELECT 0.1 AS a, 0.2 AS b, 0.3 AS c) "
            "SELECT CAST(x.a AS DOUBLE) + CAST(x.b AS DOUBLE) = CAST(x.c AS DOUBLE) FROM t AS x",
            "SELECT CAST(s.a AS DOUBLE) + CAST(s.b AS DOUBLE) = CAST(s.c AS DOUBLE) "
            "FROM (SELECT 0.1 AS a, 0.2 AS b, 0.3 AS c) AS s",
            "SELECT CAST(v.a AS DOUBLE) + CAST(v.b AS DOUBLE) = CAST(v.c AS DOUBLE) "
            "FROM (VALUES (0.1, 0.2, 0.3)) AS v(a, b, c)",
            "SELECT CAST(u.a AS DOUBLE) + CAST(0.2 AS DOUBLE) = CAST(0.3 AS DOUBLE) "
            "FROM UNNEST([0.1]) AS u(a)",
            "SELECT CAST(l.a AS DOUBLE) + CAST(l.b AS DOUBLE) = CAST(l.c AS DOUBLE) "
            "FROM ti, LATERAL (SELECT 0.1 AS a, 0.2 AS b, 0.3 AS c WHERE ti.n = 1) AS l",
            "SELECT 1e-1 + 2e-1 = 3e-1",
            "SELECT -1e-1 + -2e-1 = -3e-1",
            "SELECT 1e0 / 3e0 * 3e0 = 1e0",
            "SELECT 1.0 / 3.0 * 3.0 = 1.0",
            "SELECT 1e0 / 49e0 * 49e0 = 1e0",
            "SELECT 1e308 * 2 = 1e308 * 3",
            "SELECT 1e-308 / 1e30 = 0.0",
            "SELECT 1e16 + 1e0 = 1e16",
            "SELECT 1e16 + 1 + 1 = 1e16",
            "SELECT CAST(1e16 AS DOUBLE) + 1 = CAST(1e16 AS DOUBLE)",
            "SELECT (1e0 + 1e0) / 3",
            "SELECT typeof(1 / 3.0), 1 / 3.0",
            "SELECT CAST(1.0 / 3.0 AS DOUBLE)",
            "SELECT 1000000000000000000000000000.0 + 0.1 = 1000000000000000000000000000.1",
            "SELECT 1.0000000000000000000000000000000000000001 = 1.0",
            "SELECT 0.0001 * 0.0001 + td.d = 0.00000003 FROM td",
        ]
        for sql in queries:
            self._assert_duckdb_equiv(sql)

    def test_duckdb_equality_comparison_and_reassociation_live(self) -> None:
        queries = [
            "SELECT tf.x FROM tf WHERE tf.x + 1e20 = 1e20 ORDER BY tf.x",
            "SELECT tf.x FROM tf WHERE tf.x + 1e20 <> 1e20 ORDER BY tf.x",
            "SELECT tf.x FROM tf WHERE tf.x + 1e20 > 1e20 ORDER BY tf.x",
            "SELECT tf.x FROM tf WHERE tf.x - 1e20 = -1e20 ORDER BY tf.x",
            "SELECT tf.x FROM tf WHERE 1e20 - tf.x = 1e20 ORDER BY tf.x",
            "SELECT tf.x FROM tf WHERE tf.x + 0.1 = 0.3 ORDER BY tf.x",
            "SELECT tf.x FROM tf WHERE tf.x + 0.1 > 0.3 ORDER BY tf.x",
            "SELECT tf.x FROM tf WHERE tf.x + 0.1 <= 0.3 ORDER BY tf.x",
            "SELECT tf.x FROM tf WHERE NOT (tf.x + 0.1 = 0.3) ORDER BY tf.x",
            "SELECT tf.x FROM tf WHERE 0.3 - tf.x = 0.1 ORDER BY tf.x",
            "SELECT tf.x FROM tf WHERE tf.x + 1 = 1 ORDER BY tf.x",
            "SELECT tf.x FROM tf WHERE 1 - tf.x = 1 ORDER BY tf.x",
            "SELECT ti.n FROM ti WHERE ti.n + 1e20 = 1e20 ORDER BY ti.n",
            "SELECT tf.x FROM tf WHERE tf.x = 1e-325 AND tf.x > 0 ORDER BY tf.x",
            "SELECT tf.x FROM tf WHERE tf.x = 9007199254740993 AND tf.x > 9007199254740992 ORDER BY tf.x",
            "SELECT tf.x, tf.x + 1 + 1 = tf.x FROM tf WHERE tf.x = 1e16",
            "SELECT tf.x FROM tf WHERE tf.x + 1 + 1 = tf.x ORDER BY tf.x",
            "SELECT tf.x + (tf.y + tf.z) FROM tf ORDER BY tf.x",
            "SELECT tf.x FROM tf WHERE tf.x + (tf.y + tf.z) = 1.0 ORDER BY tf.x",
            "SELECT tf.x * (tf.y * tf.z) FROM tf ORDER BY tf.x",
            "SELECT tf.x FROM tf WHERE tf.x * (tf.y * tf.z) = CAST('Infinity' AS DOUBLE) ORDER BY tf.x",
            "SELECT 1.0 + (1e20 + (-1e20))",
            "SELECT 1e-308 * (1e308 * 1e10)",
            "SELECT 0.1 + tf.x + 0.3 FROM tf WHERE tf.x = 0.2",
        ]
        for sql in queries:
            self._assert_duckdb_equiv(sql)

    def test_sqlite_float_folding_equality_and_reassociation_live(self) -> None:
        queries = [
            "SELECT 0.1 + 0.2 = 0.3",
            "SELECT -0.1 + -0.2 = -0.3",
            "SELECT (1e0 + 1e0) / 3",
            "SELECT (0.5 + 0.5) / 3",
            "SELECT 1e-1 + 2e-1 = 3e-1",
            "SELECT 1.0 / 3.0 * 3.0 = 1.0",
            "SELECT 1e0 / 3e0 * 3e0 = 1e0",
            "SELECT 1e0 / 49e0 * 49e0 = 1e0",
            "SELECT 9007199254740993.0 = 9007199254740992.0",
            "SELECT 1e308 * 2 = 1e308 * 3",
            "SELECT 1e-308 / 1e30 = 0.0",
            "SELECT 1e16 + 1e0 = 1e16",
            "SELECT 1e16 + 1 + 1 = 1e16",
            "SELECT 1.0 + (1e20 + (-1e20))",
            "SELECT 1e-308 * (1e308 * 1e10)",
            "SELECT tf.x FROM tf WHERE tf.x + 1e20 = 1e20 ORDER BY tf.x",
            "SELECT tf.x FROM tf WHERE tf.x + 0.1 = 0.3 ORDER BY tf.x",
            "SELECT tf.x FROM tf WHERE tf.x + 0.1 > 0.3 ORDER BY tf.x",
            "SELECT tf.x FROM tf WHERE tf.x + 0.1 <= 0.3 ORDER BY tf.x",
            "SELECT tf.x FROM tf WHERE NOT (tf.x + 0.1 = 0.3) ORDER BY tf.x",
            "SELECT tf.x FROM tf WHERE 0.3 - tf.x = 0.1 ORDER BY tf.x",
            "SELECT tf.x FROM tf WHERE tf.x + 1 = 1 ORDER BY tf.x",
            "SELECT tf.x FROM tf WHERE 1 - tf.x = 1 ORDER BY tf.x",
            "SELECT tf.x FROM tf WHERE tf.x = 1e-325 AND tf.x > 0 ORDER BY tf.x",
            "SELECT tf.x FROM tf WHERE tf.x = 9007199254740993.0 AND tf.x > 9007199254740992.0 ORDER BY tf.x",
            "SELECT tf.x FROM tf WHERE tf.x + 1 + 1 = tf.x ORDER BY tf.x",
            "SELECT tf.x + (tf.y + tf.z) FROM tf ORDER BY tf.x",
            "SELECT tf.x FROM tf WHERE tf.x + (tf.y + tf.z) = 1.0 ORDER BY tf.x",
            "SELECT tf.x * (tf.y * tf.z) FROM tf ORDER BY tf.x",
            "SELECT tf.x, tf.x + 1 + 1 = tf.x FROM tf WHERE tf.x = 1e16",
            "SELECT ti_flex.a + (ti_flex.b + ti_flex.c) FROM ti_flex ORDER BY ti_flex.a",
            "SELECT ti_flex.a + 1024 + 1024 = ti_flex.a FROM ti_flex ORDER BY ti_flex.a",
            "SELECT ti_flex.a FROM ti_flex WHERE ti_flex.a = 9223372036854775809 AND ti_flex.a > 9223372036854775808",
            "SELECT 9223372036854775809 = 9223372036854775808",
            "SELECT typeof(9223372036854775807 + 1), 9223372036854775807 + 1",
            "SELECT typeof(-9223372036854775808 - 1), -9223372036854775808 - 1",
            "SELECT typeof(9223372036854775807 * 2), 9223372036854775807 * 2",
            "SELECT ti.n FROM ti WHERE 1e-325 ORDER BY ti.n",
            "SELECT ti.n FROM ti WHERE 1e-325 AND 1 ORDER BY ti.n",
            "SELECT 1e-325 AND 1",
        ]
        for sql in queries:
            self._assert_sqlite_equiv(sql)

    def test_standalone_canonicalize_unaliased_derived_and_pivot_duckdb_live(self) -> None:
        queries = [
            "SELECT CAST(a AS DOUBLE) + CAST(b AS DOUBLE) = CAST(c AS DOUBLE) "
            "FROM (SELECT 0.1 AS a, 0.2 AS b, 0.3 AS c)",
            "SELECT CAST(col0 AS DOUBLE) + CAST(col1 AS DOUBLE) = CAST(col2 AS DOUBLE) "
            "FROM (VALUES (0.1, 0.2, 0.3))",
            "SELECT CAST(p.a AS DOUBLE) + CAST(p.b AS DOUBLE) = CAST(p.c AS DOUBLE) "
            "FROM (VALUES ('a', 0.1), ('b', 0.2), ('c', 0.3)) AS t(k, v) "
            "PIVOT (SUM(v) FOR k IN ('a', 'b', 'c')) AS p",
        ]
        for sql in queries:
            with self.subTest(sql=sql):
                expected = self.duck.execute(sql).fetchall()
                annotated = annotate_types(sqlglot.parse_one(sql, read="duckdb"), dialect="duckdb")
                canon_sql = canonicalize(annotated, dialect="duckdb").sql("duckdb")
                actual = self.duck.execute(canon_sql).fetchall()
                self.assertEqual(actual, expected, f"ORIG: {sql}\nCANON: {canon_sql}")

    def test_postgres_and_oracle_preserve_scientific_cast_to_double(self) -> None:
        pg_sql = "SELECT CAST(1e-1 AS DOUBLE PRECISION) + CAST(2e-1 AS DOUBLE PRECISION) = CAST(3e-1 AS DOUBLE PRECISION)"
        pg_opt = optimize(sqlglot.parse_one(pg_sql, read="postgres"), dialect="postgres").sql(
            "postgres"
        )
        self.assertIn("CAST(1e-1 AS DOUBLE PRECISION)", pg_opt)
        self.assertIn("CAST(2e-1 AS DOUBLE PRECISION)", pg_opt)
        self.assertIn("CAST(3e-1 AS DOUBLE PRECISION)", pg_opt)

        for ora_sql in (
            "SELECT CAST(1e-1 AS DOUBLE PRECISION) + CAST(2e-1 AS DOUBLE PRECISION) FROM DUAL",
            "SELECT CAST(1e-1 AS BINARY_DOUBLE) + CAST(2e-1 AS BINARY_DOUBLE) FROM DUAL",
        ):
            with self.subTest(sql=ora_sql):
                ora_opt = optimize(sqlglot.parse_one(ora_sql, read="oracle"), dialect="oracle").sql(
                    "oracle"
                )
                self.assertIn("CAST(1e-1 AS DOUBLE PRECISION)", ora_opt)
                self.assertIn("CAST(2e-1 AS DOUBLE PRECISION)", ora_opt)

    def test_positive_controls_and_default_dialect_preserved(self) -> None:
        # Typed integer arithmetic & comparisons still simplify on concrete dialects.
        self.assertEqual(
            optimize(
                "SELECT ti.n FROM ti WHERE ti.n + 1 = 3", schema=self.duck_schema, dialect="duckdb"
            ).sql("duckdb"),
            'SELECT "ti"."n" AS "n" FROM "ti" AS "ti" WHERE "ti"."n" = 2',
        )
        self.assertEqual(
            optimize(
                "SELECT ti.n FROM ti WHERE ti.n = 2 AND ti.n > 1",
                schema=self.duck_schema,
                dialect="duckdb",
            ).sql("duckdb"),
            'SELECT "ti"."n" AS "n" FROM "ti" AS "ti" WHERE "ti"."n" = 2',
        )
        self.assertEqual(
            optimize("SELECT ti.n + 1 + 2 FROM ti", schema=self.duck_schema, dialect="duckdb").sql(
                "duckdb"
            ),
            'SELECT "ti"."n" + 3 AS "_col_0" FROM "ti" AS "ti"',
        )

        # Truly redundant DOUBLE casts still strip in DuckDB.
        self.assertEqual(
            optimize(
                "SELECT CAST(tf.x AS DOUBLE) FROM tf", schema=self.duck_schema, dialect="duckdb"
            ).sql("duckdb"),
            'SELECT "tf"."x" AS "x" FROM "tf" AS "tf"',
        )
        self.assertEqual(
            optimize("SELECT CAST(1e-1 AS DOUBLE)", dialect="duckdb").sql("duckdb"),
            'SELECT 1e-1 AS "1e-1"',
        )
        self.assertEqual(
            optimize("SELECT CAST(CAST(0.1 AS DOUBLE) AS DOUBLE)", dialect="duckdb").sql("duckdb"),
            'SELECT CAST(0.1 AS DOUBLE) AS "0.1"',
        )

        # Default-dialect upstream behavior stays intact.
        expr = annotate_types(sqlglot.parse_one("SELECT CAST(1 + 3.2 AS DOUBLE) AS a FROM w AS w"))
        self.assertEqual(canonicalize(expr).sql(), "SELECT (1 + 3.2) AS a FROM w AS w")
        self.assertEqual(simplify(sqlglot.parse_one("1.2E+1 + 15E-3")).sql(), "12.015")
        self.assertEqual(
            simplify(sqlglot.parse_one("1 / 3.0")).sql(), "0.3333333333333333333333333333"
        )


if __name__ == "__main__":
    unittest.main()
