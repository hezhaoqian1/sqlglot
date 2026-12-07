import math
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestTeradataStddevVariance(unittest.TestCase):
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

    def test_teradata_stat_functions_live_duckdb_semantics(self) -> None:
        query = """
            SELECT
                g,
                STDDEV_SAMP(x) AS s_samp,
                STDDEV_POP(x) AS s_pop,
                VAR_SAMP(x) AS v_samp,
                VAR_POP(x) AS v_pop,
                STDDEV_SAMP(DISTINCT x) AS s_samp_d,
                STDDEV_POP(DISTINCT x) AS s_pop_d,
                VAR_SAMP(DISTINCT x) AS v_samp_d,
                VAR_POP(DISTINCT x) AS v_pop_d
            FROM t
            GROUP BY g
            ORDER BY g
        """
        duck_sql = sqlglot.transpile(query, read="teradata", write="duckdb")[0]
        rows = self.con.execute(duck_sql).fetchall()
        by_g = {row[0]: row[1:] for row in rows}

        # g=0: all NULL -> all NULL
        self.assertEqual(by_g[0], (None, None, None, None, None, None, None, None))

        # g=1: single row -> sample = NULL, pop = 0.0
        self.assertIsNone(by_g[1][0])
        self.assertEqual(by_g[1][1], 0.0)
        self.assertIsNone(by_g[1][2])
        self.assertEqual(by_g[1][3], 0.0)

        # g=2: [10.0, 20.0] -> sample = sqrt(50) / 50.0, pop = 5.0 / 25.0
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

    def test_teradata_outbound_from_other_dialects(self) -> None:
        # Standard SQL dialects -> Teradata requires STDDEV_SAMP / STDDEV_POP / VAR_SAMP / VAR_POP
        for src in ("duckdb", "postgres", "snowflake", "bigquery", "spark", "presto"):
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT STDDEV(x), STDDEV_SAMP(x), STDDEV_POP(x), VARIANCE(x), "
                    "VAR_SAMP(x), VAR_POP(x) FROM t",
                    read=src,
                    write="teradata",
                )[0],
                "SELECT STDDEV_SAMP(x), STDDEV_SAMP(x), STDDEV_POP(x), VAR_SAMP(x), "
                "VAR_SAMP(x), VAR_POP(x) FROM t",
                msg=f"{src} -> teradata",
            )

        # Population dialects (MySQL & Hive) -> STDDEV_POP / VAR_POP
        for src in ("mysql", "hive"):
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT STD(x), STDDEV(x), VARIANCE(x) FROM t", read=src, write="teradata"
                )[0],
                "SELECT STDDEV_POP(x), STDDEV_POP(x), VAR_POP(x) FROM t",
            )

        # ClickHouse & T-SQL/Fabric -> Teradata
        self.assertEqual(
            sqlglot.transpile(
                "SELECT STD(x), stddevPop(x), STDDEV(x), stddevSamp(x), varPop(x), varSamp(x) FROM t",
                read="clickhouse",
                write="teradata",
            )[0],
            "SELECT STDDEV_POP(x), STDDEV_POP(x), STDDEV_SAMP(x), STDDEV_SAMP(x), VAR_POP(x), VAR_SAMP(x) FROM t",
        )
        for src in ("tsql", "fabric"):
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT STDEV(x), STDEVP(x), VAR(x), VARP(x) FROM t",
                    read=src,
                    write="teradata",
                )[0],
                "SELECT STDDEV_SAMP(x), STDDEV_POP(x), VAR_SAMP(x), VAR_POP(x) FROM t",
            )

        # Oracle & Exasol single-value-zero -> Teradata CASE guard with VAR_SAMP / STDDEV_SAMP
        for src in ("oracle", "exasol"):
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT VARIANCE(x), STDDEV(x) FROM t", read=src, write="teradata"
                )[0],
                "SELECT CASE COUNT(x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE VAR_SAMP(x) END, "
                "CASE COUNT(x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE STDDEV_SAMP(x) END FROM t",
            )

    def test_teradata_inbound_and_roundtrip(self) -> None:
        self.assertIsInstance(
            sqlglot.parse_one("SELECT STDDEV_SAMP(x) FROM t", read="teradata").selects[0],
            exp.StddevSamp,
        )
        self.assertIsInstance(
            sqlglot.parse_one("SELECT STDDEV_POP(x) FROM t", read="teradata").selects[0],
            exp.StddevPop,
        )
        self.assertIsInstance(
            sqlglot.parse_one("SELECT VAR_SAMP(x) FROM t", read="teradata").selects[0],
            exp.Variance,
        )
        self.assertIsInstance(
            sqlglot.parse_one("SELECT VAR_POP(x) FROM t", read="teradata").selects[0],
            exp.VariancePop,
        )

        # Round-trip on Teradata (including DISTINCT and OVER)
        for sql in (
            "SELECT STDDEV_SAMP(x) FROM t",
            "SELECT STDDEV_POP(x) FROM t",
            "SELECT VAR_SAMP(x) FROM t",
            "SELECT VAR_POP(x) FROM t",
            "SELECT STDDEV_SAMP(DISTINCT x), VAR_SAMP(DISTINCT x) FROM t",
            "SELECT STDDEV_SAMP(x) OVER (PARTITION BY g) FROM t",
        ):
            self.assertEqual(sqlglot.transpile(sql, read="teradata", write="teradata")[0], sql)

        # Teradata -> T-SQL & ClickHouse
        self.assertEqual(
            sqlglot.transpile(
                "SELECT STDDEV_SAMP(x), STDDEV_POP(x), VAR_SAMP(x), VAR_POP(x) FROM t",
                read="teradata",
                write="tsql",
            )[0],
            "SELECT STDEV(x), STDEVP(x), VAR(x), VARP(x) FROM t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT STDDEV_SAMP(x), STDDEV_POP(x), VAR_SAMP(x), VAR_POP(x) FROM t",
                read="teradata",
                write="clickhouse",
            )[0],
            "SELECT stddevSamp(x), stddevPop(x), varSamp(x), varPop(x) FROM t",
        )


if __name__ == "__main__":
    unittest.main()
