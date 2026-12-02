import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.generator import Generator
from sqlglot.generators.postgres import PostgresGenerator


class TestMath10bOracleParseAndTSQLNan(unittest.TestCase):
    def test_oracle_parse_is_nan_and_is_infinite(self) -> None:
        ast_nan = sqlglot.parse_one("SELECT * FROM t WHERE x IS NAN", read="oracle")
        where_nan = ast_nan.args["where"].this
        self.assertIsInstance(where_nan, exp.IsNan)
        self.assertEqual(where_nan.this.sql("oracle"), "x")

        ast_not_nan = sqlglot.parse_one("SELECT * FROM t WHERE x IS NOT NAN", read="oracle")
        where_not_nan = ast_not_nan.args["where"].this
        self.assertIsInstance(where_not_nan, exp.Not)
        self.assertIsInstance(where_not_nan.this, exp.IsNan)

        ast_inf = sqlglot.parse_one("SELECT * FROM t WHERE x IS INFINITE", read="oracle")
        where_inf = ast_inf.args["where"].this
        self.assertIsInstance(where_inf, exp.IsInf)
        self.assertEqual(where_inf.this.sql("oracle"), "x")

        ast_not_inf = sqlglot.parse_one("SELECT * FROM t WHERE x is not infinite", read="oracle")
        where_not_inf = ast_not_inf.args["where"].this
        self.assertIsInstance(where_not_inf, exp.Not)
        self.assertIsInstance(where_not_inf.this, exp.IsInf)

        ast_expr = sqlglot.parse_one("SELECT * FROM t WHERE a + b IS NAN", read="oracle")
        self.assertIsInstance(ast_expr.args["where"].this, exp.IsNan)
        self.assertEqual(ast_expr.args["where"].this.this.sql("oracle"), "a + b")

        # Round-trip & cross-dialect transpilation from Oracle
        self.assertEqual(
            sqlglot.transpile("SELECT * FROM t WHERE x IS NAN", read="oracle", write="oracle")[0],
            "SELECT * FROM t WHERE x IS NAN",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT * FROM t WHERE x IS NOT NAN", read="oracle", write="oracle")[
                0
            ],
            "SELECT * FROM t WHERE NOT (x IS NAN)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT * FROM t WHERE x IS INFINITE", read="oracle", write="oracle")[
                0
            ],
            "SELECT * FROM t WHERE x IS INFINITE",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT * FROM t WHERE x IS NOT INFINITE", read="oracle", write="oracle"
            )[0],
            "SELECT * FROM t WHERE NOT (x IS INFINITE)",
        )

        self.assertEqual(
            sqlglot.transpile(
                "SELECT * FROM t WHERE x IS NAN AND y IS NOT INFINITE",
                read="oracle",
                write="duckdb",
            )[0],
            "SELECT * FROM t WHERE ISNAN(x) AND NOT ISINF(y)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT * FROM t WHERE x IS NAN AND y IS NOT INFINITE",
                read="oracle",
                write="bigquery",
            )[0],
            "SELECT * FROM t WHERE IS_NAN(x) AND NOT IS_INF(y)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT * FROM t WHERE x IS NAN AND y IS NOT INFINITE",
                read="oracle",
                write="snowflake",
            )[0],
            "SELECT * FROM t WHERE CAST(x AS DOUBLE) = CAST('NaN' AS DOUBLE) AND NOT (CAST(y AS DOUBLE) IN (CAST('inf' AS DOUBLE), CAST('-inf' AS DOUBLE)))",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT * FROM t WHERE x IS NAN AND y IS NOT INFINITE",
                read="oracle",
                write="spark",
            )[0],
            "SELECT * FROM t WHERE ISNAN(x) AND NOT (CAST(y AS DOUBLE) IN (CAST('Infinity' AS DOUBLE), CAST('-Infinity' AS DOUBLE)))",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT * FROM t WHERE x IS NAN AND y IS NOT INFINITE",
                read="oracle",
                write="clickhouse",
            )[0],
            "SELECT * FROM t WHERE isNaN(x) AND NOT isInfinite(y)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT * FROM t WHERE x IS NAN AND y IS NOT INFINITE",
                read="oracle",
                write="presto",
            )[0],
            "SELECT * FROM t WHERE IS_NAN(x) AND NOT IS_INFINITE(y)",
        )

    def test_oracle_parse_non_regression_guards(self) -> None:
        # Plain identifiers named nan/infinite are untouched.
        self.assertEqual(
            sqlglot.transpile("SELECT nan, infinite FROM t", read="oracle", write="oracle")[0],
            "SELECT nan, infinite FROM t",
        )
        # Standard IS predicates remain untouched.
        self.assertEqual(
            sqlglot.transpile(
                "SELECT * FROM t WHERE x IS NULL AND y IS NOT NULL",
                read="oracle",
                write="oracle",
            )[0],
            "SELECT * FROM t WHERE x IS NULL AND NOT y IS NULL",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT * FROM t WHERE x IS JSON", read="oracle", write="oracle")[0],
            "SELECT * FROM t WHERE x IS JSON",
        )
        # Quoted "NAN" / "INFINITE" are identifiers, not floating-point condition keywords.
        quoted = sqlglot.parse_one('SELECT * FROM t WHERE x IS "NAN"', read="oracle")
        self.assertIsInstance(quoted.args["where"].this, exp.Is)
        self.assertNotIsInstance(quoted.args["where"].this, exp.IsNan)

    def test_oracle_to_duckdb_and_sqlite_live_parity(self) -> None:
        con_d = duckdb.connect()
        try:
            con_d.execute(
                "CREATE TABLE vals (id INT, x DOUBLE); "
                "INSERT INTO vals VALUES "
                "(1, CAST('NaN' AS DOUBLE)), "
                "(2, CAST('Infinity' AS DOUBLE)), "
                "(3, CAST('-Infinity' AS DOUBLE)), "
                "(4, 1.5), "
                "(5, 0.0), "
                "(6, NULL);"
            )
            duck_cases = [
                ("SELECT id FROM vals WHERE x IS NAN ORDER BY id", [(1,)]),
                ("SELECT id FROM vals WHERE x IS NOT NAN ORDER BY id", [(2,), (3,), (4,), (5,)]),
                ("SELECT id FROM vals WHERE x IS INFINITE ORDER BY id", [(2,), (3,)]),
                (
                    "SELECT id FROM vals WHERE x IS NOT INFINITE ORDER BY id",
                    [(1,), (4,), (5,)],
                ),
            ]
            for oracle_sql, expected in duck_cases:
                with self.subTest(engine="duckdb", oracle_sql=oracle_sql):
                    duck_sql = sqlglot.transpile(oracle_sql, read="oracle", write="duckdb")[0]
                    self.assertEqual(con_d.execute(duck_sql).fetchall(), expected)
        finally:
            con_d.close()

        con_s = sqlite3.connect(":memory:")
        try:
            con_s.executescript(
                "CREATE TABLE vals (id INT, x); "
                "INSERT INTO vals VALUES "
                "(1, 1E999), "
                "(2, -1E999), "
                "(3, 1.5), "
                "(4, -9223372036854775808), "
                "(5, NULL);"
            )
            sqlite_cases = [
                ("SELECT id FROM vals WHERE x IS NAN ORDER BY id", []),
                (
                    "SELECT id FROM vals WHERE x IS NOT NAN ORDER BY id",
                    [(1,), (2,), (3,), (4,)],
                ),
                ("SELECT id FROM vals WHERE x IS INFINITE ORDER BY id", [(1,), (2,)]),
                ("SELECT id FROM vals WHERE x IS NOT INFINITE ORDER BY id", [(3,), (4,)]),
            ]
            for oracle_sql, expected in sqlite_cases:
                with self.subTest(engine="sqlite", oracle_sql=oracle_sql):
                    sqlite_sql = sqlglot.transpile(oracle_sql, read="oracle", write="sqlite")[0]
                    self.assertEqual(con_s.execute(sqlite_sql).fetchall(), expected)
        finally:
            con_s.close()

    def test_postgres_inherits_wrap_predicate(self) -> None:
        self.assertIs(PostgresGenerator._wrap_predicate, Generator._wrap_predicate)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT * FROM t WHERE NOT IS_NAN(x) AND NOT IS_INF(y)",
                read="bigquery",
                write="postgres",
            )[0],
            "SELECT * FROM t WHERE NOT (CAST(x AS DOUBLE PRECISION) = CAST('NaN' AS DOUBLE PRECISION)) AND NOT (CAST(y AS DOUBLE PRECISION) IN (CAST('Infinity' AS DOUBLE PRECISION), CAST('-Infinity' AS DOUBLE PRECISION)))",
        )

    def test_tsql_and_fabric_isnan_isinf_nanvl(self) -> None:
        for dialect in ("tsql", "fabric"):
            with self.subTest(dialect=dialect):
                # Scalar value contexts -> BIT CASE expression
                self.assertEqual(
                    sqlglot.transpile("SELECT IS_NAN(x)", read="bigquery", write=dialect)[0],
                    "SELECT CASE WHEN x IS NULL THEN NULL ELSE CAST(0 AS BIT) END",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT IS_INF(x) AS flag", read="bigquery", write=dialect)[
                        0
                    ],
                    "SELECT CASE WHEN x IS NULL THEN NULL ELSE CAST(0 AS BIT) END AS flag",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT COALESCE(IS_NAN(x), 0)", read="bigquery", write=dialect
                    )[0],
                    "SELECT COALESCE(CASE WHEN x IS NULL THEN NULL ELSE CAST(0 AS BIT) END, 0)",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT IS_NAN(x) IS NULL", read="bigquery", write=dialect)[
                        0
                    ],
                    "SELECT CASE WHEN x IS NULL THEN NULL ELSE CAST(0 AS BIT) END IS NULL",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT IS_NAN(x) = TRUE", read="bigquery", write=dialect)[0],
                    "SELECT CASE WHEN x IS NULL THEN NULL ELSE CAST(0 AS BIT) END = 1",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT CASE WHEN y > 0 THEN IS_NAN(x) ELSE IS_INF(x) END",
                        read="bigquery",
                        write=dialect,
                    )[0],
                    "SELECT CASE WHEN y > 0 THEN CASE WHEN x IS NULL THEN NULL ELSE CAST(0 AS BIT) END ELSE CASE WHEN x IS NULL THEN NULL ELSE CAST(0 AS BIT) END END",
                )
                # Simple CASE operand/WHEN value expects scalar BIT, not search condition.
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT CASE flag WHEN IS_NAN(x) THEN 1 ELSE 0 END",
                        read="bigquery",
                        write=dialect,
                    )[0],
                    "SELECT CASE flag WHEN CASE WHEN x IS NULL THEN NULL ELSE CAST(0 AS BIT) END THEN 1 ELSE 0 END",
                )

                # Search-condition (boolean predicate) contexts -> ... = 1
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT * FROM t WHERE IS_NAN(x)", read="bigquery", write=dialect
                    )[0],
                    "SELECT * FROM t WHERE CASE WHEN x IS NULL THEN NULL ELSE CAST(0 AS BIT) END = 1",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT * FROM t WHERE IS_INF(x)", read="bigquery", write=dialect
                    )[0],
                    "SELECT * FROM t WHERE CASE WHEN x IS NULL THEN NULL ELSE CAST(0 AS BIT) END = 1",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT * FROM t WHERE NOT IS_NAN(x)", read="bigquery", write=dialect
                    )[0],
                    "SELECT * FROM t WHERE NOT (CASE WHEN x IS NULL THEN NULL ELSE CAST(0 AS BIT) END = 1)",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT * FROM t WHERE (IS_NAN(x)) AND NOT (IS_INF(y))",
                        read="bigquery",
                        write=dialect,
                    )[0],
                    "SELECT * FROM t WHERE (CASE WHEN x IS NULL THEN NULL ELSE CAST(0 AS BIT) END = 1) AND NOT (CASE WHEN y IS NULL THEN NULL ELSE CAST(0 AS BIT) END = 1)",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT * FROM a JOIN b ON IS_NAN(a.x)", read="bigquery", write=dialect
                    )[0],
                    "SELECT * FROM a JOIN b ON CASE WHEN a.x IS NULL THEN NULL ELSE CAST(0 AS BIT) END = 1",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT CASE WHEN IS_NAN(x) THEN 1 ELSE 0 END",
                        read="bigquery",
                        write=dialect,
                    )[0],
                    "SELECT CASE WHEN CASE WHEN x IS NULL THEN NULL ELSE CAST(0 AS BIT) END = 1 THEN 1 ELSE 0 END",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT IIF(IS_NAN(x), 1, 0)", read="tsql", write=dialect)[0],
                    "SELECT IIF(CASE WHEN x IS NULL THEN NULL ELSE CAST(0 AS BIT) END = 1, 1, 0)",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT a FROM t GROUP BY a HAVING IS_INF(SUM(x))",
                        read="bigquery",
                        write=dialect,
                    )[0],
                    "SELECT a FROM t GROUP BY a HAVING CASE WHEN SUM(x) IS NULL THEN NULL ELSE CAST(0 AS BIT) END = 1",
                )

                # Oracle -> TSQL / Fabric end-to-end
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT * FROM t WHERE x IS NOT NAN AND y IS INFINITE",
                        read="oracle",
                        write=dialect,
                    )[0],
                    "SELECT * FROM t WHERE NOT (CASE WHEN x IS NULL THEN NULL ELSE CAST(0 AS BIT) END = 1) AND CASE WHEN y IS NULL THEN NULL ELSE CAST(0 AS BIT) END = 1",
                )

                # NANVL
                self.assertEqual(
                    sqlglot.transpile("SELECT NANVL(x, 0)", read="oracle", write=dialect)[0],
                    "SELECT CASE WHEN (1 = 0) THEN 0 ELSE x END",
                )

    def test_tsql_malformed_and_copy_false(self) -> None:
        self.assertEqual(exp.IsNan().sql("tsql"), "IS_NAN()")
        self.assertEqual(exp.IsInf().sql("tsql"), "IS_INF()")
        self.assertEqual(exp.Nanvl().sql("tsql"), "NANVL()")

        # Non-mutating under copy=False
        tree = sqlglot.parse_one(
            "SELECT IS_NAN(x), IS_INF(x), NANVL(x, 0) FROM t WHERE IS_NAN(x)",
            read="bigquery",
        )
        before = repr(tree)
        _ = tree.sql("tsql", copy=False)
        self.assertEqual(repr(tree), before)


if __name__ == "__main__":
    unittest.main()
