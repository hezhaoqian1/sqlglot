import unittest

import duckdb

from sqlglot import exp, parse_one, transpile
from sqlglot.optimizer.annotate_types import annotate_types


class TestSparkAtTimeZoneAndPgTimezoneTZ1b(unittest.TestCase):
    """Cross-dialect tests for Spark naive AT TIME ZONE and Postgres/DuckDB TIMEZONE(tz, ts)."""

    def test_spark_attimezone_naive_vs_aware_and_chains(self):
        cases = [
            # Naive TIMESTAMP AT TIME ZONE attaches zone -> TO_UTC_TIMESTAMP in Spark/Databricks
            (
                "postgres",
                "SELECT TIMESTAMP '2024-01-15 12:00:00' AT TIME ZONE 'America/New_York'",
                "spark",
                "SELECT TO_UTC_TIMESTAMP(CAST('2024-01-15 12:00:00' AS TIMESTAMP), 'America/New_York')",
            ),
            (
                "duckdb",
                "SELECT TIMESTAMP '2024-01-15 12:00:00' AT TIME ZONE 'America/New_York'",
                "databricks",
                "SELECT TO_UTC_TIMESTAMP(CAST('2024-01-15 12:00:00' AS TIMESTAMP_NTZ), 'America/New_York')",
            ),
            (
                "postgres",
                "SELECT LOCALTIMESTAMP AT TIME ZONE 'America/New_York'",
                "spark",
                "SELECT TO_UTC_TIMESTAMP(LOCALTIMESTAMP, 'America/New_York')",
            ),
            (
                "postgres",
                "SELECT DATE '2024-01-15' AT TIME ZONE 'America/New_York'",
                "spark",
                "SELECT TO_UTC_TIMESTAMP(CAST('2024-01-15' AS DATE), 'America/New_York')",
            ),
            # Aware TIMESTAMPTZ / CURRENT_TIMESTAMP AT TIME ZONE converts to wall clock -> FROM_UTC_TIMESTAMP
            (
                "postgres",
                "SELECT TIMESTAMPTZ '2024-01-15 12:00:00+00' AT TIME ZONE 'America/New_York'",
                "spark",
                "SELECT FROM_UTC_TIMESTAMP(CAST('2024-01-15 12:00:00+00' AS TIMESTAMP), 'America/New_York')",
            ),
            (
                "postgres",
                "SELECT CURRENT_TIMESTAMP AT TIME ZONE 'America/New_York'",
                "spark",
                "SELECT FROM_UTC_TIMESTAMP(CURRENT_TIMESTAMP(), 'America/New_York')",
            ),
            # Chained naive -> aware -> wall clock in another zone
            (
                "postgres",
                "SELECT TIMESTAMP '2024-01-15 12:00:00' AT TIME ZONE 'America/New_York' AT TIME ZONE 'Asia/Tokyo'",
                "spark",
                "SELECT FROM_UTC_TIMESTAMP(TO_UTC_TIMESTAMP(CAST('2024-01-15 12:00:00' AS TIMESTAMP), 'America/New_York'), 'Asia/Tokyo')",
            ),
            # Spark FROM_UTC_TIMESTAMP round-trip and Presto session_zone=True keep FROM_UTC_TIMESTAMP
            (
                "spark",
                "SELECT FROM_UTC_TIMESTAMP(CAST('2024-01-15 12:00:00' AS TIMESTAMP), 'America/New_York')",
                "spark",
                "SELECT FROM_UTC_TIMESTAMP(CAST('2024-01-15 12:00:00' AS TIMESTAMP), 'America/New_York')",
            ),
            (
                "presto",
                "SELECT TIMESTAMP '2024-01-15 12:00:00' AT TIME ZONE 'America/New_York'",
                "spark",
                "SELECT FROM_UTC_TIMESTAMP(CAST('2024-01-15 12:00:00' AS TIMESTAMP), 'America/New_York')",
            ),
        ]
        for src, sql, tgt, expected in cases:
            with self.subTest(src=src, sql=sql, tgt=tgt):
                self.assertEqual(transpile(sql, read=src, write=tgt)[0], expected)

    def test_annotated_current_timestamp_and_typed_columns(self):
        # Postgres annotate_types marks CURRENT_TIMESTAMP as DType.TIMESTAMP; Spark & BigQuery
        # must still treat it as aware (not naive wall clock).
        pg_now = annotate_types(
            parse_one("SELECT CURRENT_TIMESTAMP AT TIME ZONE 'America/New_York'", read="postgres"),
            dialect="postgres",
        )
        self.assertEqual(
            pg_now.sql("spark"),
            "SELECT FROM_UTC_TIMESTAMP(CURRENT_TIMESTAMP(), 'America/New_York')",
        )
        self.assertEqual(
            pg_now.sql("bigquery"),
            "SELECT TIMESTAMP(DATETIME(CURRENT_TIMESTAMP(), 'America/New_York'))",
        )

        # LOCALTIMESTAMP is naive wall clock in Postgres/DuckDB -> BigQuery TIMESTAMP(expr, tz)
        pg_local = annotate_types(
            parse_one("SELECT LOCALTIMESTAMP AT TIME ZONE 'America/New_York'", read="postgres"),
            dialect="postgres",
        )
        self.assertEqual(
            pg_local.sql("spark"),
            "SELECT TO_UTC_TIMESTAMP(LOCALTIMESTAMP, 'America/New_York')",
        )
        self.assertEqual(
            pg_local.sql("bigquery"),
            "SELECT TIMESTAMP(LOCALTIMESTAMP, 'America/New_York')",
        )

        # DuckDB annotated chain: TIMESTAMPTZ -> naive TIMESTAMP -> TIMESTAMPTZ
        duck_chain = annotate_types(
            parse_one(
                "SELECT TIMESTAMPTZ '2024-01-15 12:00:00+00' AT TIME ZONE 'America/New_York' AT TIME ZONE 'Asia/Tokyo'",
                read="duckdb",
            ),
            dialect="duckdb",
        )
        self.assertEqual(
            duck_chain.sql("spark"),
            "SELECT TO_UTC_TIMESTAMP(FROM_UTC_TIMESTAMP(CAST('2024-01-15 12:00:00+00' AS TIMESTAMP), 'America/New_York'), 'Asia/Tokyo')",
        )
        self.assertEqual(
            duck_chain.sql("bigquery"),
            "SELECT TIMESTAMP(CAST(TIMESTAMP(DATETIME(CAST('2024-01-15 12:00:00+00' AS TIMESTAMP), 'America/New_York')) AS DATETIME), 'Asia/Tokyo')",
        )

        # Typed table columns via annotate_types
        schema = {"t": {"ts_naive": "TIMESTAMP", "ts_aware": "TIMESTAMPTZ"}}
        q_naive = annotate_types(
            parse_one("SELECT t.ts_naive AT TIME ZONE 'America/New_York' FROM t", read="postgres"),
            schema=schema,
            dialect="postgres",
        )
        self.assertEqual(
            q_naive.sql("spark"),
            "SELECT TO_UTC_TIMESTAMP(t.ts_naive, 'America/New_York') FROM t",
        )
        q_aware = annotate_types(
            parse_one("SELECT t.ts_aware AT TIME ZONE 'America/New_York' FROM t", read="postgres"),
            schema=schema,
            dialect="postgres",
        )
        self.assertEqual(
            q_aware.sql("spark"),
            "SELECT FROM_UTC_TIMESTAMP(t.ts_aware, 'America/New_York') FROM t",
        )

    def test_postgres_and_duckdb_timezone_function_live_and_cross_dialect(self):
        con = duckdb.connect(":memory:")
        try:
            live_queries = [
                (
                    "postgres",
                    "SELECT TIMEZONE('America/New_York', TIMESTAMP '2024-01-15 12:00:00')",
                ),
                ("duckdb", "SELECT TIMEZONE('America/New_York', TIMESTAMP '2024-01-15 12:00:00')"),
                (
                    "postgres",
                    "SELECT TIMEZONE('America/New_York', TIMESTAMPTZ '2024-01-15 12:00:00+00')",
                ),
                (
                    "duckdb",
                    "SELECT TIMEZONE('America/New_York', TIMESTAMPTZ '2024-01-15 12:00:00+00')",
                ),
                (
                    "postgres",
                    "SELECT TIMEZONE('Asia/Tokyo', TIMEZONE('America/New_York', TIMESTAMP '2024-01-15 12:00:00'))",
                ),
                (
                    "duckdb",
                    "SELECT TIMEZONE('America/' || 'New_York', TIMESTAMP '2024-01-15 12:00:00')",
                ),
            ]
            for tz in ("UTC", "Asia/Shanghai", "America/Los_Angeles"):
                con.execute(f"SET TimeZone='{tz}'")
                for src, sql in live_queries:
                    with self.subTest(tz=tz, src=src, sql=sql):
                        expected = con.execute(sql).fetchone()[0]
                        transpiled_duck = transpile(sql, read=src, write="duckdb")[0]
                        self.assertNotIn("TIMEZONE(", transpiled_duck)
                        actual = con.execute(transpiled_duck).fetchone()[0]
                        self.assertEqual(actual, expected)
        finally:
            con.close()

        # Cross-dialect transpilation from Postgres/Redshift/DuckDB TIMEZONE(tz, ts)
        cross_cases = [
            (
                "postgres",
                "SELECT TIMEZONE('America/New_York', TIMESTAMP '2024-01-15 12:00:00')",
                "spark",
                "SELECT TO_UTC_TIMESTAMP(CAST('2024-01-15 12:00:00' AS TIMESTAMP), 'America/New_York')",
            ),
            (
                "postgres",
                "SELECT TIMEZONE('America/New_York', TIMESTAMP '2024-01-15 12:00:00')",
                "bigquery",
                "SELECT TIMESTAMP(CAST('2024-01-15 12:00:00' AS DATETIME), 'America/New_York')",
            ),
            (
                "duckdb",
                "SELECT TIMEZONE('America/New_York', TIMESTAMPTZ '2024-01-15 12:00:00+00')",
                "spark",
                "SELECT FROM_UTC_TIMESTAMP(CAST('2024-01-15 12:00:00+00' AS TIMESTAMP), 'America/New_York')",
            ),
            (
                "duckdb",
                "SELECT TIMEZONE('America/New_York', TIMESTAMPTZ '2024-01-15 12:00:00+00')",
                "bigquery",
                "SELECT TIMESTAMP(DATETIME(CAST('2024-01-15 12:00:00+00' AS TIMESTAMP), 'America/New_York'))",
            ),
            (
                "redshift",
                "SELECT TIMEZONE('America/New_York', TIMESTAMP '2024-01-15 12:00:00')",
                "spark",
                "SELECT TO_UTC_TIMESTAMP(CAST('2024-01-15 12:00:00' AS TIMESTAMP), 'America/New_York')",
            ),
            (
                "postgres",
                "SELECT TIMEZONE('Asia/Tokyo', TIMEZONE('America/New_York', TIMESTAMP '2024-01-15 12:00:00'))",
                "spark",
                "SELECT FROM_UTC_TIMESTAMP(TO_UTC_TIMESTAMP(CAST('2024-01-15 12:00:00' AS TIMESTAMP), 'America/New_York'), 'Asia/Tokyo')",
            ),
        ]
        for src, sql, tgt, expected in cross_cases:
            with self.subTest(src=src, sql=sql, tgt=tgt):
                self.assertEqual(transpile(sql, read=src, write=tgt)[0], expected)

        # Arity & named-arg guard: non-2-arg or named (=> / :=) TIMEZONE(...) stays exp.Anonymous
        for src in ("postgres", "duckdb"):
            for bad_sql in (
                "SELECT TIMEZONE('UTC')",
                "SELECT TIMEZONE('UTC', ts, 'extra')",
                "SELECT TIMEZONE(timezone := 'UTC', timestamp := TIMESTAMP '2024-01-15 12:00:00')",
                "SELECT TIMEZONE(timezone => 'UTC', timestamp => TIMESTAMP '2024-01-15 12:00:00')",
            ):
                node = parse_one(bad_sql, read=src).expressions[0]
                self.assertIsInstance(node, exp.Anonymous)

        # Live DuckDB 2.0.1 execution of named := TIMEZONE(...) round-trip
        con = duckdb.connect(":memory:")
        try:
            named_sql = (
                "SELECT TIMEZONE(timezone := 'UTC', timestamp := TIMESTAMP '2024-01-15 12:00:00')"
            )
            rt = transpile(named_sql, read="duckdb", write="duckdb")[0]
            self.assertEqual(con.execute(rt).fetchone()[0], con.execute(named_sql).fetchone()[0])
        finally:
            con.close()

    def test_copy_false_non_mutation_and_malformed(self):
        for sql in (
            "SELECT TIMESTAMP '2024-01-15 12:00:00' AT TIME ZONE 'America/New_York'",
            "SELECT TIMESTAMPTZ '2024-01-15 12:00:00+00' AT TIME ZONE 'America/New_York'",
            "SELECT TIMEZONE('America/New_York', TIMESTAMP '2024-01-15 12:00:00')",
        ):
            for tgt in ("spark", "databricks", "bigquery", "duckdb", "postgres"):
                expr = parse_one(sql, read="postgres")
                before_repr = repr(expr)
                before_parents = [(id(n), id(n.parent)) for n in expr.walk()]
                out1 = expr.sql(dialect=tgt, copy=False)
                out2 = expr.sql(dialect=tgt, copy=False)
                self.assertEqual(out1, out2)
                self.assertEqual(repr(expr), before_repr)
                self.assertEqual([(id(n), id(n.parent)) for n in expr.walk()], before_parents)

        self.assertEqual(exp.AtTimeZone().sql("spark"), "FROM_UTC_TIMESTAMP()")
        self.assertEqual(
            exp.AtTimeZone(this=exp.Paren(), zone=exp.Literal.string("UTC")).sql("spark"),
            "FROM_UTC_TIMESTAMP((), 'UTC')",
        )


if __name__ == "__main__":
    unittest.main()
