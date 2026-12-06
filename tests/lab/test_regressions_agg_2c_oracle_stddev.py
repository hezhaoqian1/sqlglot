import unittest

import duckdb

import sqlglot
from sqlglot import ErrorLevel, exp
from sqlglot.errors import UnsupportedError


class TestAgg2cOracleStddev(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect(":memory:")
        self.duck.execute("CREATE TABLE t (g INT, x DOUBLE)")
        self.duck.execute("INSERT INTO t VALUES (1, 10.0), (1, 20.0), (2, 10.0), (3, NULL)")

    def tearDown(self) -> None:
        self.duck.close()

    def test_oracle_stddev_single_value_returns_zero_live_duckdb(self) -> None:
        # Oracle STDDEV(x) returns 0 on a single non-NULL row (and NULL on 0 non-NULL rows),
        # whereas standard SQL STDDEV / STDDEV_SAMP returns NULL on a single non-NULL row.
        out = sqlglot.transpile(
            "SELECT g, STDDEV(x) FROM t GROUP BY g ORDER BY g",
            read="oracle",
            write="duckdb",
        )[0]
        self.assertEqual(
            out,
            "SELECT g, CASE COUNT(x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE STDDEV(x) END FROM t GROUP BY g ORDER BY g",
        )
        rows = self.duck.execute(out).fetchall()
        self.assertEqual(rows[0][0], 1)
        self.assertAlmostEqual(rows[0][1], 50.0**0.5)
        self.assertEqual(rows[1], (2, 0.0))
        self.assertEqual(rows[2], (3, None))

        # Oracle -> Presto / Trino / Snowflake / BigQuery / Postgres / Spark all preserve 0-on-1
        for target in ("postgres", "presto", "trino", "snowflake", "bigquery", "spark"):
            with self.subTest(target=target):
                self.assertEqual(
                    sqlglot.transpile("SELECT STDDEV(x) FROM t", read="oracle", write=target)[0],
                    "SELECT CASE COUNT(x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE STDDEV(x) END FROM t",
                )

        # Oracle round-trip stays STDDEV(x), including DISTINCT
        self.assertEqual(
            sqlglot.transpile("SELECT STDDEV(x) FROM t", read="oracle", write="oracle")[0],
            "SELECT STDDEV(x) FROM t",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT STDDEV(DISTINCT x) FROM t", read="oracle", write="oracle")[0],
            "SELECT STDDEV(DISTINCT x) FROM t",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT STDDEV(DISTINCT x) FROM t", read="oracle", write="postgres")[
                0
            ],
            "SELECT CASE COUNT(DISTINCT x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE STDDEV(DISTINCT x) END FROM t",
        )

    def test_oracle_stddev_window_live_duckdb(self) -> None:
        # Windowed Oracle STDDEV(x) OVER (PARTITION BY g) returns 0 on 1-row partitions
        out = sqlglot.transpile(
            "SELECT g, STDDEV(x) OVER (PARTITION BY g) FROM t ORDER BY g, x",
            read="oracle",
            write="duckdb",
        )[0]
        self.assertEqual(
            out,
            "SELECT g, CASE COUNT(x) OVER (PARTITION BY g) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE STDDEV(x) OVER (PARTITION BY g) END FROM t ORDER BY g, x",
        )
        rows = self.duck.execute(out).fetchall()
        self.assertEqual(rows[0][0], 1)
        self.assertAlmostEqual(rows[0][1], 50.0**0.5)
        self.assertEqual(rows[1][0], 1)
        self.assertAlmostEqual(rows[1][1], 50.0**0.5)
        self.assertEqual(rows[2], (2, 0.0))
        self.assertEqual(rows[3], (3, None))

        # Oracle round-trip preserves windowed STDDEV(x)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT STDDEV(x) OVER (PARTITION BY g) FROM t", read="oracle", write="oracle"
            )[0],
            "SELECT STDDEV(x) OVER (PARTITION BY g) FROM t",
        )
        # Nested aggregate inside window: SUM(STDDEV(x)) OVER ()
        self.assertEqual(
            sqlglot.transpile(
                "SELECT SUM(STDDEV(x)) OVER () FROM t GROUP BY g",
                read="oracle",
                write="postgres",
            )[0],
            "SELECT SUM(CASE COUNT(x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE STDDEV(x) END) OVER () FROM t GROUP BY g",
        )

    def test_standard_stddev_targeting_oracle_emits_stddev_samp(self) -> None:
        # Standard SQL STDDEV(x) returns NULL on 1 row -> Oracle must emit STDDEV_SAMP(x)
        for read_dialect in ("duckdb", "postgres", "presto", "trino", "snowflake", "bigquery"):
            with self.subTest(read=read_dialect):
                self.assertEqual(
                    sqlglot.transpile("SELECT STDDEV(x) FROM t", read=read_dialect, write="oracle")[
                        0
                    ],
                    "SELECT STDDEV_SAMP(x) FROM t",
                )

        # Oracle STDDEV_SAMP does not support DISTINCT
        for sql in ("SELECT STDDEV(DISTINCT x) FROM t", "SELECT STDDEV_SAMP(DISTINCT x) FROM t"):
            with self.subTest(distinct_sql=sql):
                with self.assertRaises(UnsupportedError):
                    sqlglot.parse_one(sql, read="postgres").sql(
                        "oracle", unsupported_level=ErrorLevel.RAISE
                    )

    def test_oracle_any_value_ignores_nulls_silently_and_copy_false(self) -> None:
        gen = sqlglot.Dialect.get_or_raise("oracle").generator()
        self.assertEqual(
            gen.generate(sqlglot.parse_one("SELECT ANY_VALUE(x) FROM t", read="duckdb")),
            "SELECT ANY_VALUE(x) FROM t",
        )
        self.assertEqual(gen.unsupported_messages, [])

        # copy=False immutability on scalar and windowed Oracle STDDEV
        for sql in (
            "SELECT STDDEV(x) FROM t",
            "SELECT STDDEV(x) OVER (PARTITION BY g) FROM t",
        ):
            tree = sqlglot.parse_one(sql, read="oracle")
            st = tree.find(exp.Stddev)
            assert st is not None
            orig_this = st.this
            self.assertEqual(tree.sql("duckdb", copy=False), tree.sql("duckdb", copy=False))
            self.assertTrue(st.args.get("single_value_returns_zero"))
            self.assertIs(orig_this.parent, st)


if __name__ == "__main__":
    unittest.main()
