import math
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestClickHouseStddevVariance(unittest.TestCase):
    def setUp(self) -> None:
        self.con = duckdb.connect()
        self.con.execute("CREATE TABLE t (g INT, x DOUBLE, y DOUBLE)")
        self.con.execute(
            """
            INSERT INTO t VALUES
                (0, NULL, NULL),
                (1, 10.0, 1.0),
                (2, 10.0, 1.0),
                (2, 20.0, 6.0)
            """
        )

    def tearDown(self) -> None:
        self.con.close()

    def test_clickhouse_stat_functions_live_duckdb_semantics(self) -> None:
        # ClickHouse STD / stddevPop / STDDEV_POP are population (denominator N);
        # ClickHouse STDDEV / stddevSamp / STDDEV_SAMP are sample (denominator N - 1).
        query = """
            SELECT
                g,
                STD(x) AS std_pop_alias,
                stddevPop(x) AS std_pop,
                STDDEV(x) AS std_samp_alias,
                stddevSamp(x) AS std_samp,
                varPop(x) AS var_pop,
                varSamp(x) AS var_samp,
                covarPop(x, y) AS cov_pop,
                covarSamp(x, y) AS cov_samp
            FROM t
            GROUP BY g
            ORDER BY g
        """
        duck_sql = sqlglot.transpile(query, read="clickhouse", write="duckdb")[0]
        rows = self.con.execute(duck_sql).fetchall()
        by_g = {row[0]: row[1:] for row in rows}

        # g=0: all NULL -> all NULL
        self.assertEqual(by_g[0], (None, None, None, None, None, None, None, None))

        # g=1: single row (10, 1) -> pop = 0.0, samp = NULL
        self.assertEqual(by_g[1][0], 0.0)
        self.assertEqual(by_g[1][1], 0.0)
        self.assertIsNone(by_g[1][2])
        self.assertIsNone(by_g[1][3])
        self.assertEqual(by_g[1][4], 0.0)
        self.assertIsNone(by_g[1][5])
        self.assertEqual(by_g[1][6], 0.0)
        self.assertIsNone(by_g[1][7])

        # g=2: (10, 1), (20, 6) -> std_pop=5.0, std_samp=sqrt(50), var_pop=25.0, var_samp=50.0,
        # cov_pop=12.5, cov_samp=25.0
        self.assertAlmostEqual(by_g[2][0], 5.0, places=9)
        self.assertAlmostEqual(by_g[2][1], 5.0, places=9)
        self.assertAlmostEqual(by_g[2][2], math.sqrt(50.0), places=9)
        self.assertAlmostEqual(by_g[2][3], math.sqrt(50.0), places=9)
        self.assertAlmostEqual(by_g[2][4], 25.0, places=9)
        self.assertAlmostEqual(by_g[2][5], 50.0, places=9)
        self.assertAlmostEqual(by_g[2][6], 12.5, places=9)
        self.assertAlmostEqual(by_g[2][7], 25.0, places=9)

    def test_clickhouse_inbound_to_other_dialects(self) -> None:
        # ClickHouse STD -> population StddevPop (NOT sample Stddev!)
        self.assertIsInstance(
            sqlglot.parse_one("SELECT STD(x) FROM t", read="clickhouse").selects[0],
            exp.StddevPop,
        )
        self.assertIsInstance(
            sqlglot.parse_one("SELECT stddevPop(x) FROM t", read="clickhouse").selects[0],
            exp.StddevPop,
        )
        self.assertIsInstance(
            sqlglot.parse_one("SELECT stddevSamp(x) FROM t", read="clickhouse").selects[0],
            exp.StddevSamp,
        )
        self.assertIsInstance(
            sqlglot.parse_one("SELECT STDDEV(x) FROM t", read="clickhouse").selects[0],
            exp.Stddev,
        )
        self.assertIsInstance(
            sqlglot.parse_one("SELECT varPop(x) FROM t", read="clickhouse").selects[0],
            exp.VariancePop,
        )
        self.assertIsInstance(
            sqlglot.parse_one("SELECT varSamp(x) FROM t", read="clickhouse").selects[0],
            exp.Variance,
        )
        self.assertIsInstance(
            sqlglot.parse_one("SELECT covarPop(x, y) FROM t", read="clickhouse").selects[0],
            exp.CovarPop,
        )
        self.assertIsInstance(
            sqlglot.parse_one("SELECT covarSamp(x, y) FROM t", read="clickhouse").selects[0],
            exp.CovarSamp,
        )

        # ClickHouse STD / stddevPop -> STDDEV_POP across standard SQL dialects
        for src_sql in ("SELECT STD(x) FROM t", "SELECT stddevPop(x) FROM t"):
            self.assertEqual(
                sqlglot.transpile(src_sql, read="clickhouse", write="clickhouse")[0],
                "SELECT stddevPop(x) FROM t",
            )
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
                    sqlglot.transpile(src_sql, read="clickhouse", write=dst)[0],
                    "SELECT STDDEV_POP(x) FROM t",
                    msg=f"{src_sql} -> {dst}",
                )

        # ClickHouse STDDEV / stddevSamp -> sample stddev across dialects
        self.assertEqual(
            sqlglot.transpile("SELECT STDDEV(x) FROM t", read="clickhouse", write="clickhouse")[0],
            "SELECT stddevSamp(x) FROM t",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT STDDEV(x) FROM t", read="clickhouse", write="duckdb")[0],
            "SELECT STDDEV(x) FROM t",
        )
        for dst in ("mysql", "hive", "oracle", "exasol"):
            self.assertEqual(
                sqlglot.transpile("SELECT STDDEV(x) FROM t", read="clickhouse", write=dst)[0],
                "SELECT STDDEV_SAMP(x) FROM t",
            )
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
        ):
            self.assertEqual(
                sqlglot.transpile("SELECT stddevSamp(x) FROM t", read="clickhouse", write=dst)[0],
                "SELECT STDDEV_SAMP(x) FROM t",
                msg=f"stddevSamp -> {dst}",
            )

        # ClickHouse varPop / varSamp / covarPop / covarSamp -> standard SQL dialects
        for dst in ("duckdb", "postgres", "oracle", "exasol", "mysql", "hive"):
            self.assertEqual(
                sqlglot.transpile("SELECT varPop(x) FROM t", read="clickhouse", write=dst)[0],
                "SELECT VAR_POP(x) FROM t",
            )
        self.assertEqual(
            sqlglot.transpile("SELECT varSamp(x) FROM t", read="clickhouse", write="duckdb")[0],
            "SELECT VARIANCE(x) FROM t",
        )
        for dst in ("postgres", "oracle", "exasol", "mysql", "hive"):
            self.assertEqual(
                sqlglot.transpile("SELECT varSamp(x) FROM t", read="clickhouse", write=dst)[0],
                "SELECT VAR_SAMP(x) FROM t",
            )
        for dst in ("duckdb", "postgres", "snowflake", "bigquery", "spark", "presto"):
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT covarPop(x, y), covarSamp(x, y) FROM t",
                    read="clickhouse",
                    write=dst,
                )[0],
                "SELECT COVAR_POP(x, y), COVAR_SAMP(x, y) FROM t",
            )

    def test_other_dialects_outbound_to_clickhouse_and_combinators(self) -> None:
        # Population dialects (MySQL/Hive STD, STDDEV, VARIANCE) -> ClickHouse pop functions
        for src in ("mysql", "hive"):
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT STD(x), STDDEV(x), VARIANCE(x) FROM t", read=src, write="clickhouse"
                )[0],
                "SELECT stddevPop(x), stddevPop(x), varPop(x) FROM t",
            )

        # Spark STD is sample -> ClickHouse stddevSamp (NOT stddevPop!)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT STD(x), STDDEV(x), VARIANCE(x) FROM t", read="spark", write="clickhouse"
            )[0],
            "SELECT stddevSamp(x), stddevSamp(x), varSamp(x) FROM t",
        )

        # Standard dialects -> ClickHouse canonical camelCase functions
        for src in ("duckdb", "postgres", "snowflake", "bigquery", "presto"):
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT STDDEV_POP(x), STDDEV_SAMP(x), STDDEV(x), VAR_POP(x), VAR_SAMP(x), "
                    "VARIANCE(x), COVAR_POP(x, y), COVAR_SAMP(x, y) FROM t",
                    read=src,
                    write="clickhouse",
                )[0],
                "SELECT stddevPop(x), stddevSamp(x), stddevSamp(x), varPop(x), varSamp(x), "
                "varSamp(x), covarPop(x, y), covarSamp(x, y) FROM t",
                msg=f"{src} -> clickhouse",
            )

        # Oracle / Exasol single-value-zero -> ClickHouse preserves CASE guard
        for src in ("oracle", "exasol"):
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT VARIANCE(x), STDDEV(x) FROM t", read=src, write="clickhouse"
                )[0],
                "SELECT CASE COUNT(x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE varSamp(x) END, "
                "CASE COUNT(x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE stddevSamp(x) END FROM t",
            )

        # DISTINCT preservation in both directions
        self.assertEqual(
            sqlglot.transpile("SELECT STD(DISTINCT x) FROM t", read="clickhouse", write="duckdb")[
                0
            ],
            "SELECT STDDEV_POP(DISTINCT x) FROM t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT STDDEV_POP(DISTINCT x) FROM t", read="duckdb", write="clickhouse"
            )[0],
            "SELECT stddevPop(DISTINCT x) FROM t",
        )

        # ClickHouse combinators remain CombinedAggFunc and round-trip cleanly
        for comb_sql in (
            "SELECT stddevPopIf(x, y > 0) FROM t",
            "SELECT stddevSampState(x) FROM t",
            "SELECT varPopMerge(x) FROM t",
            "SELECT varSampDistinct(x) FROM t",
            "SELECT covarPopIf(x, y, y > 0) FROM t",
            "SELECT covarSampState(x, y) FROM t",
        ):
            parsed = sqlglot.parse_one(comb_sql, read="clickhouse")
            self.assertIsInstance(parsed.selects[0], exp.CombinedAggFunc)
            self.assertEqual(parsed.sql("clickhouse"), comb_sql)


if __name__ == "__main__":
    unittest.main()
