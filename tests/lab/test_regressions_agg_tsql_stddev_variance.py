import math
import unittest

import duckdb

import sqlglot
from sqlglot import ErrorLevel, exp


class TestTSQLStddevVariance(unittest.TestCase):
    def setUp(self) -> None:
        self.con = duckdb.connect()
        self.con.execute("CREATE TABLE t (g INT, x DOUBLE)")
        self.con.execute(
            """
            INSERT INTO t VALUES
                (0, NULL),
                (1, 10.0),
                (2, 10.0),
                (2, 20.0),
                (3, 5.0),
                (3, 5.0)
            """
        )

    def tearDown(self) -> None:
        self.con.close()

    def test_tsql_stat_functions_live_duckdb_semantics(self) -> None:
        # T-SQL STDEV / VAR are sample (n - 1, single row -> NULL);
        # T-SQL STDEVP / VARP are population (n, single row -> 0).
        query = """
            SELECT
                g,
                STDEV(x) AS s_samp,
                STDEVP(x) AS s_pop,
                VAR(x) AS v_samp,
                VARP(x) AS v_pop,
                STDEV(DISTINCT x) AS s_samp_d,
                STDEVP(DISTINCT x) AS s_pop_d,
                VAR(DISTINCT x) AS v_samp_d,
                VARP(DISTINCT x) AS v_pop_d
            FROM t
            GROUP BY g
            ORDER BY g
        """
        duck_sql = sqlglot.transpile(query, read="tsql", write="duckdb")[0]
        rows = self.con.execute(duck_sql).fetchall()
        by_g = {row[0]: row[1:] for row in rows}

        # g=0: all NULL -> all NULL
        self.assertEqual(by_g[0], (None, None, None, None, None, None, None, None))

        # g=1: single row (10.0) -> sample = NULL, pop = 0.0
        self.assertIsNone(by_g[1][0])
        self.assertEqual(by_g[1][1], 0.0)
        self.assertIsNone(by_g[1][2])
        self.assertEqual(by_g[1][3], 0.0)

        # g=2: [10.0, 20.0] -> STDEV=sqrt(50), STDEVP=5.0, VAR=50.0, VARP=25.0
        self.assertAlmostEqual(by_g[2][0], math.sqrt(50.0), places=9)
        self.assertAlmostEqual(by_g[2][1], 5.0, places=9)
        self.assertAlmostEqual(by_g[2][2], 50.0, places=9)
        self.assertAlmostEqual(by_g[2][3], 25.0, places=9)

        # g=3: [5.0, 5.0] -> DISTINCT collapses to 1 value (sample = NULL, pop = 0.0)
        self.assertEqual(by_g[3][0], 0.0)
        self.assertEqual(by_g[3][1], 0.0)
        self.assertEqual(by_g[3][2], 0.0)
        self.assertEqual(by_g[3][3], 0.0)
        self.assertIsNone(by_g[3][4])
        self.assertEqual(by_g[3][5], 0.0)
        self.assertIsNone(by_g[3][6])
        self.assertEqual(by_g[3][7], 0.0)

        # Window forms
        win_sql = sqlglot.transpile(
            "SELECT g, STDEV(x) OVER (PARTITION BY g), STDEVP(x) OVER (PARTITION BY g), "
            "VAR(x) OVER (PARTITION BY g), VARP(x) OVER (PARTITION BY g) "
            "FROM t WHERE g IN (1, 2) ORDER BY g, x",
            read="tsql",
            write="duckdb",
        )[0]
        win_rows = self.con.execute(win_sql).fetchall()
        self.assertEqual(win_rows[0], (1, None, 0.0, None, 0.0))
        self.assertAlmostEqual(win_rows[1][1], math.sqrt(50.0), places=9)
        self.assertAlmostEqual(win_rows[1][2], 5.0, places=9)
        self.assertAlmostEqual(win_rows[1][3], 50.0, places=9)
        self.assertAlmostEqual(win_rows[1][4], 25.0, places=9)

    def test_tsql_and_fabric_inbound_to_other_dialects(self) -> None:
        # Plain column named var stays a Column (not confused with VAR() function)
        col_ast = sqlglot.parse_one("SELECT var FROM t", read="tsql")
        self.assertIsInstance(col_ast.selects[0], exp.Column)
        self.assertEqual(col_ast.sql("tsql"), "SELECT var FROM t")

        for src in ("tsql", "fabric"):
            self.assertIsInstance(
                sqlglot.parse_one("SELECT STDEV(x) FROM t", read=src).selects[0], exp.Stddev
            )
            self.assertIsInstance(
                sqlglot.parse_one("SELECT STDEVP(x) FROM t", read=src).selects[0], exp.StddevPop
            )
            self.assertIsInstance(
                sqlglot.parse_one("SELECT VAR(x) FROM t", read=src).selects[0], exp.Variance
            )
            self.assertIsInstance(
                sqlglot.parse_one("SELECT VARP(x) FROM t", read=src).selects[0], exp.VariancePop
            )

            # Round-trip on T-SQL & Fabric
            for sql in (
                "SELECT STDEV(x) FROM t",
                "SELECT STDEVP(x) FROM t",
                "SELECT VAR(x) FROM t",
                "SELECT VARP(x) FROM t",
            ):
                self.assertEqual(sqlglot.transpile(sql, read=src, write=src)[0], sql)

            # Inbound -> standard SQL dialects & ClickHouse
            for dst in (
                "duckdb",
                "postgres",
                "snowflake",
                "bigquery",
                "spark",
                "presto",
                "oracle",
                "exasol",
                "mysql",
                "hive",
            ):
                self.assertEqual(
                    sqlglot.transpile("SELECT STDEVP(x) FROM t", read=src, write=dst)[0],
                    "SELECT STDDEV_POP(x) FROM t",
                    msg=f"{src} STDEVP -> {dst}",
                )
            self.assertEqual(
                sqlglot.transpile("SELECT STDEVP(x) FROM t", read=src, write="clickhouse")[0],
                "SELECT stddevPop(x) FROM t",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT STDEV(x) FROM t", read=src, write="clickhouse")[0],
                "SELECT stddevSamp(x) FROM t",
            )
            for dst in ("duckdb", "postgres", "oracle", "exasol", "mysql", "hive"):
                self.assertEqual(
                    sqlglot.transpile("SELECT VARP(x) FROM t", read=src, write=dst)[0],
                    "SELECT VAR_POP(x) FROM t",
                    msg=f"{src} VARP -> {dst}",
                )
            self.assertEqual(
                sqlglot.transpile("SELECT VARP(x) FROM t", read=src, write="clickhouse")[0],
                "SELECT varPop(x) FROM t",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT VAR(x) FROM t", read=src, write="duckdb")[0],
                "SELECT VARIANCE(x) FROM t",
            )
            for dst in ("postgres", "oracle", "exasol", "mysql", "hive"):
                self.assertEqual(
                    sqlglot.transpile("SELECT VAR(x) FROM t", read=src, write=dst)[0],
                    "SELECT VAR_SAMP(x) FROM t",
                    msg=f"{src} VAR -> {dst}",
                )
            self.assertEqual(
                sqlglot.transpile("SELECT VAR(x) FROM t", read=src, write="clickhouse")[0],
                "SELECT varSamp(x) FROM t",
            )

    def test_other_dialects_outbound_to_tsql_and_fabric(self) -> None:
        for dst in ("tsql", "fabric"):
            # Standard sample / pop dialects -> T-SQL / Fabric native names
            for src in ("duckdb", "postgres", "snowflake", "bigquery", "spark", "presto"):
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT STDDEV(x), STDDEV_SAMP(x), STDDEV_POP(x), VARIANCE(x), "
                        "VAR_SAMP(x), VAR_POP(x) FROM t",
                        read=src,
                        write=dst,
                    )[0],
                    "SELECT STDEV(x), STDEV(x), STDEVP(x), VAR(x), VAR(x), VARP(x) FROM t",
                    msg=f"{src} -> {dst}",
                )

            # MySQL & Hive population STD / STDDEV / VARIANCE -> STDEVP / VARP
            for src in ("mysql", "hive"):
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT STD(x), STDDEV(x), VARIANCE(x) FROM t", read=src, write=dst
                    )[0],
                    "SELECT STDEVP(x), STDEVP(x), VARP(x) FROM t",
                )

            # Spark STD is sample -> STDEV
            self.assertEqual(
                sqlglot.transpile("SELECT STD(x) FROM t", read="spark", write=dst)[0],
                "SELECT STDEV(x) FROM t",
            )

            # ClickHouse population STD / stddevPop / varPop & sample STDDEV / stddevSamp / varSamp
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT STD(x), stddevPop(x), STDDEV(x), stddevSamp(x), varPop(x), varSamp(x) FROM t",
                    read="clickhouse",
                    write=dst,
                )[0],
                "SELECT STDEVP(x), STDEVP(x), STDEV(x), STDEV(x), VARP(x), VAR(x) FROM t",
            )

            # Oracle & Exasol single-value-zero -> T-SQL / Fabric CASE guard with VAR / STDEV
            for src in ("oracle", "exasol"):
                self.assertEqual(
                    sqlglot.transpile("SELECT VARIANCE(x), STDDEV(x) FROM t", read=src, write=dst)[
                        0
                    ],
                    "SELECT CASE COUNT(x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE VAR(x) END, "
                    "CASE COUNT(x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE STDEV(x) END FROM t",
                )

            # T-SQL/Fabric ANY_VALUE maps to MAX which natively ignores NULLs -> zero warning
            for src_any, sql_any in (
                ("duckdb", "SELECT ANY_VALUE(x) FROM t"),
                ("duckdb", "SELECT ANY_VALUE(x) IGNORE NULLS FROM t"),
                ("spark", "SELECT ANY_VALUE(x, TRUE) FROM t"),
            ):
                self.assertEqual(
                    sqlglot.transpile(
                        sql_any,
                        read=src_any,
                        write=dst,
                        unsupported_level=ErrorLevel.RAISE,
                    )[0],
                    "SELECT MAX(x) FROM t",
                )


if __name__ == "__main__":
    unittest.main()
