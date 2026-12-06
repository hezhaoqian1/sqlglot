import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestAgg2aHiveSparkStddevStrings(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect(":memory:")
        self.duck.execute("CREATE TABLE t (g INT, v DOUBLE)")
        self.duck.execute("INSERT INTO t VALUES (1, 10.0), (1, 20.0), (2, 10.0)")

    def tearDown(self) -> None:
        self.duck.close()

    def test_hive_std_stddev_variance_are_population_live_duckdb(self) -> None:
        # Hive STD, STDDEV, VARIANCE are population (divide by N, 0.0 on single row)
        out = sqlglot.transpile(
            "SELECT g, STD(v), STDDEV(v), VARIANCE(v) FROM t GROUP BY g ORDER BY g",
            read="hive",
            write="duckdb",
        )[0]
        self.assertEqual(
            out,
            "SELECT g, STDDEV_POP(v), STDDEV_POP(v), VAR_POP(v) FROM t GROUP BY g ORDER BY g NULLS FIRST",
        )
        self.assertEqual(
            self.duck.execute(out).fetchall(),
            [(1, 5.0, 5.0, 25.0), (2, 0.0, 0.0, 0.0)],
        )

        # Sample STDDEV / VARIANCE targeting Hive must emit STDDEV_SAMP / VAR_SAMP,
        # and VARIANCE_POP must emit VAR_POP (Hive has no VARIANCE_POP).
        self.assertEqual(
            sqlglot.transpile(
                "SELECT STDDEV(v), VARIANCE(v), VARIANCE_POP(v) FROM t",
                read="duckdb",
                write="hive",
            )[0],
            "SELECT STDDEV_SAMP(v), VAR_SAMP(v), VAR_POP(v) FROM t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT STD(v), STDDEV(v), VARIANCE(v) FROM t", read="hive", write="hive"
            )[0],
            "SELECT STDDEV_POP(v), STDDEV_POP(v), VAR_POP(v) FROM t",
        )

    def test_spark_and_databricks_std_stddev_variance_stay_sample_live_duckdb(self) -> None:
        for dialect in ("spark2", "spark", "databricks"):
            with self.subTest(read=dialect):
                out = sqlglot.transpile(
                    "SELECT g, STD(v), STDDEV(v), VARIANCE(v) FROM t GROUP BY g ORDER BY g",
                    read=dialect,
                    write="duckdb",
                )[0]
                self.assertEqual(
                    out,
                    "SELECT g, STDDEV(v), STDDEV(v), VARIANCE(v) FROM t GROUP BY g ORDER BY g NULLS FIRST",
                )
                rows = self.duck.execute(out).fetchall()
                self.assertAlmostEqual(rows[0][1], 50.0**0.5)
                self.assertAlmostEqual(rows[0][2], 50.0**0.5)
                self.assertAlmostEqual(rows[0][3], 50.0)
                self.assertEqual(rows[1], (2, None, None, None))

            with self.subTest(write=dialect):
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT STDDEV(v), VARIANCE(v), VARIANCE_POP(v) FROM t",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    "SELECT STDDEV(v), VARIANCE(v), VAR_POP(v) FROM t",
                )

    def test_hive_and_spark2_starts_ends_contains_and_spark3_native(self) -> None:
        for target in ("hive", "spark2"):
            with self.subTest(target=target):
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT STARTS_WITH(s, p) FROM t", read="duckdb", write=target
                    )[0],
                    "SELECT SUBSTRING(s, 1, LENGTH(p)) = p FROM t",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT ENDS_WITH(s, suf) FROM t", read="duckdb", write=target
                    )[0],
                    "SELECT LENGTH(s) >= LENGTH(suf) AND SUBSTRING(s, LENGTH(s) - LENGTH(suf) + 1) = suf FROM t",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT CONTAINS(s, sub) FROM t", read="duckdb", write=target
                    )[0],
                    "SELECT LOCATE(sub, s) > 0 FROM t",
                )
                # Precedence under NOT / = / IS NULL
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT NOT STARTS_WITH(s, p), NOT ENDS_WITH(s, suf), NOT CONTAINS(s, sub) FROM t",
                        read="duckdb",
                        write=target,
                    )[0],
                    "SELECT NOT (SUBSTRING(s, 1, LENGTH(p)) = p), NOT (LENGTH(s) >= LENGTH(suf) AND SUBSTRING(s, LENGTH(s) - LENGTH(suf) + 1) = suf), NOT (LOCATE(sub, s) > 0) FROM t",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT CONTAINS(s, sub) IS NULL FROM t", read="duckdb", write=target
                    )[0],
                    "SELECT (LOCATE(sub, s) > 0) IS NULL FROM t",
                )
                # Empty / None-arg guard
                self.assertEqual(exp.StartsWith().sql(target), "STARTS_WITH()")
                self.assertEqual(exp.EndsWith().sql(target), "ENDS_WITH()")
                self.assertEqual(exp.Contains().sql(target), "CONTAINS()")

        # Spark 3+ & Databricks MUST keep native STARTSWITH / ENDSWITH / CONTAINS
        for target in ("spark", "databricks"):
            with self.subTest(native=target):
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT STARTS_WITH(s, p), ENDS_WITH(s, suf), CONTAINS(s, sub) FROM t",
                        read="duckdb",
                        write=target,
                    )[0],
                    "SELECT STARTSWITH(s, p), ENDSWITH(s, suf), CONTAINS(s, sub) FROM t",
                )

    def test_copy_false_immutability(self) -> None:
        for sql in (
            "SELECT STARTS_WITH(s, p) FROM t",
            "SELECT ENDS_WITH(s, suf) FROM t",
            "SELECT CONTAINS(s, sub) FROM t",
        ):
            tree = sqlglot.parse_one(sql, read="duckdb")
            node = tree.find(exp.Func)
            assert node is not None
            orig_this, orig_expr = node.this, node.expression
            for target in ("hive", "spark2", "spark"):
                self.assertEqual(tree.sql(target, copy=False), tree.sql(target, copy=False))
                self.assertIs(orig_this.parent, node)
                self.assertIs(orig_expr.parent, node)


if __name__ == "__main__":
    unittest.main()
