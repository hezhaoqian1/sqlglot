import unittest

import sqlglot
from sqlglot import exp


class TestAgg2bAnyValueIgnoreNulls(unittest.TestCase):
    def test_duckdb_and_spark_any_value_ignore_nulls_stripped_across_dialects(self) -> None:
        # Verified NULL-ignoring targets strip IGNORE NULLS silently (0 unsupported warnings).
        silent_targets = {
            "presto": "SELECT ARBITRARY(x) FROM t",
            "trino": "SELECT ARBITRARY(x) FROM t",
            "athena": "SELECT ARBITRARY(x) FROM t",
            "dune": "SELECT ARBITRARY(x) FROM t",
            "clickhouse": "SELECT any(x) FROM t",
        }
        # Targets whose ANY_VALUE does not skip NULLs (or not opted in yet) strip the illegal
        # IGNORE NULLS syntax so SQL remains valid, while warning via unsupported_messages.
        warned_targets = {
            "snowflake": "SELECT ANY_VALUE(x) FROM t",
            "bigquery": "SELECT ANY_VALUE(x) FROM t",
            "redshift": "SELECT ANY_VALUE(x) FROM t",
            "teradata": "SELECT ANY_VALUE(x) FROM t",
            "dremio": "SELECT ANY_VALUE(x) FROM t",
            "drill": "SELECT ANY_VALUE(x) FROM t",
            "druid": "SELECT ANY_VALUE(x) FROM t",
            "exasol": "SELECT ANY_VALUE(x) FROM t",
        }
        for read_dialect, query in (
            ("duckdb", "SELECT ANY_VALUE(x) FROM t"),
            ("spark", "SELECT ANY_VALUE(x, TRUE) FROM t"),
        ):
            parsed = sqlglot.parse_one(query, read=read_dialect)
            for target, expected in silent_targets.items():
                with self.subTest(read=read_dialect, write=target, kind="silent"):
                    gen = sqlglot.Dialect.get_or_raise(target).generator()
                    self.assertEqual(gen.generate(parsed), expected)
                    self.assertEqual(gen.unsupported_messages, [])

            for target, expected in warned_targets.items():
                with self.subTest(read=read_dialect, write=target, kind="warned"):
                    gen = sqlglot.Dialect.get_or_raise(target).generator()
                    self.assertEqual(gen.generate(parsed), expected)
                    self.assertTrue(gen.unsupported_messages)

    def test_any_value_with_filter_and_window_strips_ignore_nulls(self) -> None:
        # Presto ARBITRARY ignores NULLs natively -> no warning
        presto_gen = sqlglot.Dialect.get_or_raise("presto").generator()
        self.assertEqual(
            presto_gen.generate(
                sqlglot.parse_one("SELECT ANY_VALUE(x) FILTER (WHERE y > 0) FROM t", read="duckdb")
            ),
            "SELECT ARBITRARY(x) FILTER(WHERE y > 0) FROM t",
        )
        self.assertEqual(presto_gen.unsupported_messages, [])

        # Snowflake / BigQuery ANY_VALUE do NOT ignore NULLs -> valid SQL + unsupported warning
        sf_gen = sqlglot.Dialect.get_or_raise("snowflake").generator()
        self.assertEqual(
            sf_gen.generate(
                sqlglot.parse_one("SELECT ANY_VALUE(x) FILTER (WHERE y > 0) FROM t", read="duckdb")
            ),
            "SELECT ANY_VALUE(IFF(y > 0, x, NULL)) FROM t",
        )
        self.assertTrue(sf_gen.unsupported_messages)

        bq_gen = sqlglot.Dialect.get_or_raise("bigquery").generator()
        self.assertEqual(
            bq_gen.generate(
                sqlglot.parse_one("SELECT ANY_VALUE(x) FILTER (WHERE y > 0) FROM t", read="duckdb")
            ),
            "SELECT ANY_VALUE(IF(y > 0, x, NULL)) FROM t",
        )
        self.assertTrue(bq_gen.unsupported_messages)

        # Windowed DuckDB ANY_VALUE(x) OVER (PARTITION BY g)
        sf_win_gen = sqlglot.Dialect.get_or_raise("snowflake").generator()
        self.assertEqual(
            sf_win_gen.generate(
                sqlglot.parse_one("SELECT ANY_VALUE(x) OVER (PARTITION BY g) FROM t", read="duckdb")
            ),
            "SELECT ANY_VALUE(x) OVER (PARTITION BY g) FROM t",
        )
        self.assertTrue(sf_win_gen.unsupported_messages)

    def test_hive_spark2_emit_first_true_and_spark3_base_preserve_ignore_nulls(self) -> None:
        for target in ("hive", "spark2"):
            with self.subTest(target=target):
                for read_dialect, query, expected in (
                    ("duckdb", "SELECT ANY_VALUE(x) FROM t", "SELECT FIRST(x, TRUE) FROM t"),
                    ("spark", "SELECT ANY_VALUE(x, TRUE) FROM t", "SELECT FIRST(x, TRUE) FROM t"),
                    (
                        "duckdb",
                        "SELECT ANY_VALUE(x) FILTER (WHERE y > 0) FROM t",
                        "SELECT FIRST(x, TRUE) FILTER(WHERE y > 0) FROM t",
                    ),
                ):
                    gen = sqlglot.Dialect.get_or_raise(target).generator()
                    self.assertEqual(
                        gen.generate(sqlglot.parse_one(query, read=read_dialect)), expected
                    )
                    self.assertEqual(gen.unsupported_messages, [])

                # Outer IgnoreNulls(Filter(AnyValue(x))) & nested IgnoreNulls(Filter(IgnoreNulls(AnyValue(x))))
                for inner in (
                    exp.AnyValue(this=exp.column("x")),
                    exp.IgnoreNulls(this=exp.AnyValue(this=exp.column("x"))),
                ):
                    outer_ign = exp.IgnoreNulls(
                        this=exp.Filter(
                            this=inner,
                            expression=exp.Where(this=exp.column("y") > 0),
                        )
                    )
                    gen = sqlglot.Dialect.get_or_raise(target).generator()
                    self.assertEqual(gen.generate(outer_ign), "FIRST(x, TRUE) FILTER(WHERE y > 0)")
                    self.assertEqual(gen.unsupported_messages, [])

                self.assertEqual(exp.IgnoreNulls(this=exp.AnyValue()).sql(target), "FIRST()")

        # Spark 3+ & Databricks & base sqlglot dialect MUST preserve IGNORE NULLS with 0 warnings
        for target in ("spark", "databricks", ""):
            with self.subTest(preserve=target):
                gen = sqlglot.Dialect.get_or_raise(target).generator()
                self.assertEqual(
                    gen.generate(sqlglot.parse_one("SELECT ANY_VALUE(x) FROM t", read="duckdb")),
                    "SELECT ANY_VALUE(x) IGNORE NULLS FROM t",
                )
                self.assertEqual(gen.unsupported_messages, [])

    def test_copy_false_immutability(self) -> None:
        tree = sqlglot.parse_one("SELECT ANY_VALUE(x) FILTER (WHERE y > 0) FROM t", read="duckdb")
        for target in ("snowflake", "bigquery", "hive", "spark2", "spark", "presto"):
            self.assertEqual(tree.sql(target, copy=False), tree.sql(target, copy=False))

        outer_ign = exp.IgnoreNulls(
            this=exp.Filter(
                this=exp.AnyValue(this=exp.column("x")),
                expression=exp.Where(this=exp.column("y") > 0),
            )
        )
        orig_filter = outer_ign.this
        orig_any = orig_filter.this
        self.assertEqual(outer_ign.sql("hive", copy=False), outer_ign.sql("hive", copy=False))
        self.assertIs(orig_filter.parent, outer_ign)
        self.assertIs(orig_any.parent, orig_filter)


if __name__ == "__main__":
    unittest.main()
