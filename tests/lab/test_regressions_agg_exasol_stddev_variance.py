import math
import unittest

import duckdb

import sqlglot
from sqlglot import ErrorLevel, exp


class TestExasolStddevVariance(unittest.TestCase):
    def setUp(self) -> None:
        self.con = duckdb.connect()
        self.con.execute("CREATE TABLE t (g INT, x DOUBLE, flag INT)")
        self.con.execute(
            """
            INSERT INTO t VALUES
                (0, NULL, 1),
                (1, 10.0, 1),
                (1, NULL, 1),
                (2, 10.0, 1),
                (2, 20.0, 1),
                (3, 5.0, 1),
                (3, 5.0, 1),
                (4, 10.0, 1),
                (4, 20.0, 0)
            """
        )

    def tearDown(self) -> None:
        self.con.close()

    def test_exasol_variance_and_stddev_single_row_zero_live_duckdb(self) -> None:
        # Exasol VARIANCE / STDDEV return 0 on a single non-NULL value, NULL on 0 values,
        # and sample variance / stddev (n - 1) on >= 2 values.
        # Exasol VAR_SAMP / STDDEV_SAMP return NULL on a single non-NULL value.
        query = """
            SELECT
                g,
                VARIANCE(x) AS v,
                STDDEV(x) AS s,
                VAR_SAMP(x) AS vs,
                STDDEV_SAMP(x) AS ss,
                VARIANCE(DISTINCT x) AS vd,
                STDDEV(DISTINCT x) AS sd,
                VAR_SAMP(DISTINCT x) AS vsd,
                STDDEV_SAMP(DISTINCT x) AS ssd
            FROM t
            GROUP BY g
            ORDER BY g
        """
        duck_sql = sqlglot.transpile(query, read="exasol", write="duckdb")[0]
        rows = self.con.execute(duck_sql).fetchall()
        by_g = {row[0]: row[1:] for row in rows}

        # g=0: 0 non-NULL values -> all NULL
        self.assertEqual(by_g[0], (None, None, None, None, None, None, None, None))

        # g=1: 1 non-NULL value (10.0) -> VARIANCE/STDDEV = 0, VAR_SAMP/STDDEV_SAMP = NULL
        self.assertEqual(by_g[1][0], 0.0)
        self.assertEqual(by_g[1][1], 0.0)
        self.assertIsNone(by_g[1][2])
        self.assertIsNone(by_g[1][3])
        self.assertEqual(by_g[1][4], 0.0)
        self.assertEqual(by_g[1][5], 0.0)
        self.assertIsNone(by_g[1][6])
        self.assertIsNone(by_g[1][7])

        # g=2: [10.0, 20.0] -> sample var = 50.0, sample stddev = sqrt(50.0)
        self.assertAlmostEqual(by_g[2][0], 50.0, places=9)
        self.assertAlmostEqual(by_g[2][1], math.sqrt(50.0), places=9)
        self.assertAlmostEqual(by_g[2][2], 50.0, places=9)
        self.assertAlmostEqual(by_g[2][3], math.sqrt(50.0), places=9)

        # g=3: [5.0, 5.0] -> 2 identical values (var=0), 1 distinct value (VARIANCE(DISTINCT)=0, VAR_SAMP(DISTINCT)=NULL)
        self.assertEqual(by_g[3][0], 0.0)
        self.assertEqual(by_g[3][1], 0.0)
        self.assertEqual(by_g[3][2], 0.0)
        self.assertEqual(by_g[3][3], 0.0)
        self.assertEqual(by_g[3][4], 0.0)
        self.assertEqual(by_g[3][5], 0.0)
        self.assertIsNone(by_g[3][6])
        self.assertIsNone(by_g[3][7])

        # Filtered aggregate: g=4 has only 1 row matching flag = 1 -> VARIANCE/STDDEV = 0
        filt_sql = sqlglot.transpile(
            "SELECT g, VARIANCE(x) FILTER (WHERE flag = 1), STDDEV(x) FILTER (WHERE flag = 1) "
            "FROM t WHERE g = 4 GROUP BY g",
            read="exasol",
            write="duckdb",
        )[0]
        self.assertEqual(self.con.execute(filt_sql).fetchall(), [(4, 0.0, 0.0)])

        # Window form: single non-NULL row in partition returns 0
        win_sql = sqlglot.transpile(
            "SELECT g, VARIANCE(x) OVER (PARTITION BY g), STDDEV(x) OVER (PARTITION BY g) "
            "FROM t WHERE g IN (0, 1, 2) ORDER BY g, x NULLS LAST",
            read="exasol",
            write="duckdb",
        )[0]
        win_rows = self.con.execute(win_sql).fetchall()
        self.assertEqual(win_rows[0], (0, None, None))
        self.assertEqual(win_rows[1], (1, 0.0, 0.0))
        self.assertEqual(win_rows[2], (1, 0.0, 0.0))
        self.assertAlmostEqual(win_rows[3][1], 50.0, places=9)
        self.assertAlmostEqual(win_rows[3][2], math.sqrt(50.0), places=9)

    def test_exasol_bidirectional_transpilation(self) -> None:
        # Inbound Exasol parsing
        var_expr = sqlglot.parse_one("SELECT VARIANCE(x) FROM t", read="exasol").find(exp.Variance)
        assert var_expr is not None
        self.assertTrue(var_expr.args.get("single_value_returns_zero"))

        std_expr = sqlglot.parse_one("SELECT STDDEV(x) FROM t", read="exasol").find(exp.Stddev)
        assert std_expr is not None
        self.assertTrue(std_expr.args.get("single_value_returns_zero"))

        var_samp_expr = sqlglot.parse_one("SELECT VAR_SAMP(x) FROM t", read="exasol").find(
            exp.Variance
        )
        assert var_samp_expr is not None
        self.assertFalse(var_samp_expr.args.get("single_value_returns_zero"))

        # Round-trip on Exasol preserves exact function semantics
        for sql in (
            "SELECT VARIANCE(x) FROM t",
            "SELECT STDDEV(x) FROM t",
            "SELECT VAR_SAMP(x) FROM t",
            "SELECT STDDEV_SAMP(x) FROM t",
            "SELECT VAR_POP(x) FROM t",
            "SELECT STDDEV_POP(x) FROM t",
        ):
            self.assertEqual(sqlglot.transpile(sql, read="exasol", write="exasol")[0], sql)

        # Oracle <-> Exasol share single-value-zero semantics -> no redundant CASE
        for src, dst in (("exasol", "oracle"), ("oracle", "exasol")):
            self.assertEqual(
                sqlglot.transpile("SELECT VARIANCE(x), STDDEV(x) FROM t", read=src, write=dst)[0],
                "SELECT VARIANCE(x), STDDEV(x) FROM t",
            )
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT VARIANCE(x) OVER (PARTITION BY g), STDDEV(x) OVER (PARTITION BY g) FROM t",
                    read=src,
                    write=dst,
                )[0],
                "SELECT VARIANCE(x) OVER (PARTITION BY g), STDDEV(x) OVER (PARTITION BY g) FROM t",
            )

        # Standard sample dialects -> Exasol MUST emit VAR_SAMP / STDDEV_SAMP (single-row NULL)
        for src in ("duckdb", "postgres", "snowflake", "bigquery", "spark", "presto"):
            self.assertEqual(
                sqlglot.transpile("SELECT VARIANCE(x), STDDEV(x) FROM t", read=src, write="exasol")[
                    0
                ],
                "SELECT VAR_SAMP(x), STDDEV_SAMP(x) FROM t",
            )
            # Exasol natively supports DISTINCT in VAR_SAMP / STDDEV_SAMP -> zero warnings
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT VARIANCE(DISTINCT x), STDDEV(DISTINCT x) FROM t",
                    read=src,
                    write="exasol",
                    unsupported_level=ErrorLevel.RAISE,
                )[0],
                "SELECT VAR_SAMP(DISTINCT x), STDDEV_SAMP(DISTINCT x) FROM t",
            )

        # Exasol VARIANCE / STDDEV -> other dialects emits single-value-zero CASE guard
        self.assertEqual(
            sqlglot.transpile(
                "SELECT VARIANCE(x), STDDEV(x) FROM t", read="exasol", write="postgres"
            )[0],
            "SELECT CASE COUNT(x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE VAR_SAMP(x) END, "
            "CASE COUNT(x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE STDDEV(x) END FROM t",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT VARIANCE(x), STDDEV(x) FROM t", read="exasol", write="mysql")[
                0
            ],
            "SELECT CASE COUNT(x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE VAR_SAMP(x) END, "
            "CASE COUNT(x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE STDDEV_SAMP(x) END FROM t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT VARIANCE(x), STDDEV(x) FROM t", read="exasol", write="clickhouse"
            )[0],
            "SELECT CASE COUNT(x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE varSamp(x) END, "
            "CASE COUNT(x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE stddevSamp(x) END FROM t",
        )


if __name__ == "__main__":
    unittest.main()
