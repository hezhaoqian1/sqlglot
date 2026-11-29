import unittest

import duckdb

from sqlglot import parse_one
from sqlglot.optimizer import optimize
from sqlglot.optimizer.simplify import simplify


class TestW37SimplifyZonedTemporal(unittest.TestCase):
    def test_duckdb_live_zoned_temporal_equivalence(self):
        con = duckdb.connect()
        try:
            con.execute(
                "CREATE TABLE t (id INT, ts TIMESTAMP, tstz TIMESTAMPTZ, d DATE, ep DOUBLE, s VARCHAR)"
            )
            con.execute(
                """
                INSERT INTO t VALUES
                    (1, '2024-01-01 00:00:00', '2024-01-01 00:00:00+00:00', '2024-01-01', 1704067200, '2024-01-01 00:00:00+00:00'),
                    (2, '2024-01-01 04:00:00', '2024-01-01 04:00:00+00:00', '2024-01-01', 1704081600, '2024-01-01 04:00:00+00:00'),
                    (3, '2024-01-01 05:00:00', '2024-01-01 05:00:00+00:00', '2024-01-01', 1704085200, '2024-01-01 05:00:00+00:00'),
                    (4, '2024-03-10 00:00:00', '2024-03-10 00:00:00-05:00', '2024-03-10', 1710046800, '2024-03-10 00:00:00-05:00'),
                    (5, '2024-03-10 01:00:00', '2024-03-10 01:00:00-05:00', '2024-03-10', 1710050400, '2024-03-10 01:00:00-05:00'),
                    (6, '2024-03-10 03:00:00', '2024-03-10 03:00:00-04:00', '2024-03-10', 1710054000, '2024-03-10 03:00:00-04:00'),
                    (7, '2024-03-10 03:15:00', '2024-03-10 03:15:00-04:00', '2024-03-10', 1710054900, '2024-03-10 03:15:00-04:00'),
                    (8, '2024-03-10 03:45:00', '2024-03-10 03:45:00-04:00', '2024-03-10', 1710056700, '2024-03-10 03:45:00-04:00'),
                    (9, '2024-11-03 00:00:00', '2024-11-03 00:00:00-04:00', '2024-11-03', 1730606400, '2024-11-03 00:00:00-04:00'),
                    (10, '2024-11-03 01:00:00', '2024-11-03 01:00:00-04:00', '2024-11-03', 1730610000, '2024-11-03 01:00:00-04:00'),
                    (11, '2024-11-03 01:00:00', '2024-11-03 01:00:00-05:00', '2024-11-03', 1730613600, '2024-11-03 01:00:00-05:00')
                """
            )
            schema = {
                "t": {
                    "id": "INT",
                    "ts": "TIMESTAMP",
                    "tstz": "TIMESTAMPTZ",
                    "d": "DATE",
                    "ep": "DOUBLE",
                    "s": "VARCHAR",
                }
            }

            queries = [
                # DATE_TRUNC constant folds with explicit offsets and nested casts
                "SELECT DATE_TRUNC('day', TIMESTAMPTZ '2024-01-01 12:00:00+05:00')",
                "SELECT DATE_TRUNC('hour', TIMESTAMPTZ '2024-01-01 12:30:00+05:30')",
                "SELECT DATE_TRUNC('day', CAST(TIMESTAMPTZ '2024-01-01 01:00:00+05:00' AS DATE))",
                # Interval arithmetic with explicit offsets, nested casts, and DST transitions
                "SELECT TIMESTAMPTZ '2024-03-10 00:00:00-05:00' + INTERVAL 1 DAY",
                "SELECT INTERVAL 1 DAY + TIMESTAMPTZ '2024-03-10 00:00:00-05:00'",
                "SELECT CAST('2024-03-10 01:00:00' AS TIMESTAMPTZ) + INTERVAL 2 HOUR",
                "SELECT CAST('2024-11-03 00:00:00' AS TIMESTAMPTZ) + INTERVAL 2 HOUR",
                "SELECT CAST(TIMESTAMPTZ '2024-01-01 01:00:00+05:00' AS DATE) + INTERVAL 1 DAY",
                # simplify_equality with zoned column or zoned RHS across DST
                "SELECT tstz FROM t WHERE tstz + INTERVAL 1 DAY = TIMESTAMPTZ '2024-03-11 00:00:00-04:00' ORDER BY 1",
                "SELECT tstz FROM t WHERE tstz + INTERVAL 2 HOUR = CAST('2024-03-10 04:00:00' AS TIMESTAMPTZ) ORDER BY 1",
                "SELECT tstz FROM t WHERE tstz + INTERVAL 2 HOUR = TIMESTAMP '2024-03-10 04:00:00' ORDER BY 1",
                "SELECT ts FROM t WHERE ts + INTERVAL 1 DAY = TIMESTAMPTZ '2024-03-11 00:00:00-04:00' ORDER BY 1",
                # simplify_datetrunc binary and IN predicates
                "SELECT tstz FROM t WHERE DATE_TRUNC('day', tstz) = TIMESTAMPTZ '2024-01-01 00:00:00+00:00' ORDER BY 1",
                "SELECT tstz FROM t WHERE DATE_TRUNC('day', tstz) = TIMESTAMPTZ '2024-01-01 00:00:00-05:00' ORDER BY 1",
                "SELECT tstz FROM t WHERE DATE_TRUNC('hour', tstz) = CAST('2024-11-03 01:00:00-04:00' AS TIMESTAMPTZ) ORDER BY 1",
                "SELECT tstz FROM t WHERE DATE_TRUNC('hour', tstz) < TIMESTAMP '2024-03-10 02:30:00' ORDER BY 1",
                "SELECT ts FROM t WHERE DATE_TRUNC('day', ts) = TIMESTAMPTZ '2024-01-01 00:00:00+00:00' ORDER BY 1",
                "SELECT tstz FROM t WHERE DATE_TRUNC('day', tstz) IN (TIMESTAMPTZ '2024-01-01 00:00:00-05:00', TIMESTAMPTZ '2024-03-10 00:00:00-05:00') ORDER BY 1",
                # Non-monotonic TIMESTAMP -> TIMESTAMPTZ promotion across DST spring-forward gap
                "SELECT tstz FROM t WHERE tstz > TIMESTAMP '2024-03-10 02:30:00' AND tstz > TIMESTAMP '2024-03-10 03:00:00' ORDER BY 1",
                # Derived table / CTE / JOIN ON predicate pushdown with zoned columns
                "SELECT q.tstz FROM (SELECT tstz FROM t) AS q WHERE q.tstz + INTERVAL 2 HOUR = TIMESTAMP '2024-03-10 04:00:00' ORDER BY 1",
                "WITH c AS (SELECT tstz FROM t) SELECT c.tstz FROM c WHERE DATE_TRUNC('hour', c.tstz) < TIMESTAMP '2024-03-10 02:30:00' ORDER BY 1",
                "SELECT a.tstz FROM t AS a JOIN t AS b ON a.tstz = b.tstz AND b.tstz + INTERVAL 2 HOUR = TIMESTAMP '2024-03-10 04:00:00' ORDER BY 1",
                # CAST(...) wrappers during lazy overwrite_types=False annotation
                "SELECT id FROM t WHERE CAST(tstz + INTERVAL 2 HOUR = TIMESTAMP '2024-03-10 04:00:00' AS INT) = 1 ORDER BY id",
                "SELECT id FROM t WHERE CAST(DATE_TRUNC('hour', tstz) < TIMESTAMP '2024-03-10 02:30:00' AS INT) = 1 ORDER BY id",
                "SELECT id FROM t WHERE CAST(tstz > TIMESTAMP '2024-03-10 02:30:00' AND tstz > TIMESTAMP '2024-03-10 03:00:00' AS INT) = 1 ORDER BY id",
                # Scalar subquery returning TIMESTAMPTZ (Select and SetOperation)
                "SELECT id FROM t WHERE (SELECT tstz FROM t AS t2 WHERE t2.id = t.id) > TIMESTAMP '2024-03-10 02:30:00' AND (SELECT tstz FROM t AS t2 WHERE t2.id = t.id) > TIMESTAMP '2024-03-10 03:00:00' ORDER BY id",
                "SELECT id FROM t WHERE (SELECT ts FROM t AS t2 WHERE t2.id = -1 UNION ALL SELECT tstz FROM t AS t3 WHERE t3.id = t.id) > TIMESTAMP '2024-03-10 02:30:00' AND (SELECT ts FROM t AS t2 WHERE t2.id = -1 UNION ALL SELECT tstz FROM t AS t3 WHERE t3.id = t.id) > TIMESTAMP '2024-03-10 03:00:00' ORDER BY id",
                "SELECT id FROM t WHERE (SELECT ts FROM t AS t2 WHERE t2.id = -1 UNION ALL SELECT tstz FROM t AS t3 WHERE t3.id = t.id) + INTERVAL 2 HOUR = TIMESTAMP '2024-03-10 04:00:00' ORDER BY id",
                "SELECT id FROM t WHERE DATE_TRUNC('hour', (SELECT ts FROM t AS t2 WHERE t2.id = -1 UNION ALL SELECT tstz FROM t AS t3 WHERE t3.id = t.id)) < TIMESTAMP '2024-03-10 02:30:00' ORDER BY id",
                # Mixed TIMESTAMPNTZ + TIMESTAMPTZ coercion in COALESCE / CASE / GREATEST / UNION ALL
                "SELECT id FROM t WHERE COALESCE(NULLIF(ts, ts), tstz) + INTERVAL 2 HOUR = TIMESTAMP '2024-03-10 04:00:00' ORDER BY id",
                "SELECT id FROM t WHERE (CASE WHEN id = 999 THEN ts ELSE tstz END) > TIMESTAMP '2024-03-10 02:30:00' AND (CASE WHEN id = 999 THEN ts ELSE tstz END) > TIMESTAMP '2024-03-10 03:00:00' ORDER BY id",
                "SELECT id FROM (SELECT id, ts AS z FROM t WHERE id = 999 UNION ALL SELECT id, tstz AS z FROM t) AS q WHERE q.z + INTERVAL 2 HOUR = TIMESTAMP '2024-03-10 04:00:00' ORDER BY id",
                "SELECT id FROM t WHERE GREATEST(ts, tstz) + INTERVAL 2 HOUR = TIMESTAMP '2024-03-10 04:00:00' ORDER BY id",
                # DuckDB TO_TIMESTAMP() returns TIMESTAMPTZ
                "SELECT id FROM t WHERE TO_TIMESTAMP(ep) + INTERVAL 2 HOUR = TIMESTAMP '2024-03-10 04:00:00' ORDER BY id",
                "SELECT id FROM t WHERE DATE_TRUNC('hour', TO_TIMESTAMP(ep)) = TIMESTAMP '2024-11-03 01:00:00' ORDER BY id",
                "SELECT id FROM t WHERE TO_TIMESTAMP(ep) > TIMESTAMP '2024-03-10 02:30:00' AND TO_TIMESTAMP(ep) > TIMESTAMP '2024-03-10 03:00:00' ORDER BY id",
            ]

            for tz in ("UTC", "America/New_York", "Asia/Kolkata"):
                con.execute(f"SET TimeZone = '{tz}'")
                for sql in queries:
                    optimized = optimize(
                        parse_one(sql, read="duckdb"), schema=schema, dialect="duckdb"
                    ).sql("duckdb")
                    with self.subTest(tz=tz, sql=sql):
                        self.assertEqual(
                            con.execute(sql).fetchall(),
                            con.execute(optimized).fetchall(),
                            msg=f"OPT: {optimized}",
                        )

            # Schema-less CTE where zoned type comes solely from inner CAST
            con.execute("SET TimeZone = 'America/New_York'")
            schemaless_sql = (
                "WITH c AS (SELECT CAST(t.tstz AS TIMESTAMPTZ) AS z FROM t) "
                "SELECT c.z FROM c WHERE c.z + INTERVAL 2 HOUR = TIMESTAMP '2024-03-10 04:00:00' ORDER BY 1"
            )
            schemaless_opt = optimize(
                parse_one(schemaless_sql, read="duckdb"), dialect="duckdb"
            ).sql("duckdb")
            self.assertEqual(
                con.execute(schemaless_sql).fetchall(),
                con.execute(schemaless_opt).fetchall(),
                msg=f"OPT: {schemaless_opt}",
            )
        finally:
            con.close()

    def test_standalone_simplify_zoned_guards(self):
        cases = [
            ("duckdb", "DATE_TRUNC('day', CAST(x AS TIMESTAMPTZ)) = DATE '2024-01-01'"),
            ("duckdb", "CAST(x AS TIMESTAMPTZ) + INTERVAL 1 DAY = DATE '2024-03-11'"),
            (
                "duckdb",
                "DATE_TRUNC('day', x AT TIME ZONE 'America/New_York') = DATE '2024-01-01'",
            ),
            (
                "clickhouse",
                "CAST('2024-03-10 01:00:00' AS DateTime64(3, 'America/New_York')) + INTERVAL 2 HOUR",
            ),
            ("snowflake", "CAST('2024-03-10 01:00:00' AS TIMESTAMP_LTZ) + INTERVAL '2 HOUR'"),
            ("duckdb", "CAST('2024-01-01 01:00:00+05:00' AS DATE) = DATE '2024-01-01'"),
            (
                "bigquery",
                "TIMESTAMP_TRUNC(CAST('2024-01-01 12:00:00+05:00' AS TIMESTAMP), DAY)",
            ),
            (
                "bigquery",
                "CAST(CAST('2024-01-01 01:00:00+05:00' AS TIMESTAMP) AS DATE) + INTERVAL 1 DAY",
            ),
            # Compound unannotated wrappers in standalone simplify()
            (
                "duckdb",
                "DATE_TRUNC('hour', CAST(s AS TIMESTAMPTZ) + INTERVAL 1 HOUR) = TIMESTAMP '2024-11-03 01:00:00'",
            ),
            (
                "duckdb",
                "DATE_TRUNC('hour', COALESCE(CAST(s AS TIMESTAMPTZ), TIMESTAMPTZ '2024-11-03 01:00:00-05:00')) = TIMESTAMP '2024-11-03 01:00:00'",
            ),
            (
                "duckdb",
                "COALESCE(CAST(s AS TIMESTAMPTZ), TIMESTAMPTZ '2024-03-10 01:00:00-05:00') + INTERVAL 2 HOUR = TIMESTAMP '2024-03-10 04:00:00'",
            ),
            (
                "duckdb",
                "CASE WHEN id > 0 THEN CAST(s AS TIMESTAMPTZ) END + INTERVAL 2 HOUR = TIMESTAMP '2024-03-10 04:00:00'",
            ),
            (
                "duckdb",
                "CAST(s AS TIMESTAMPTZ) + INTERVAL 1 HOUR > TIMESTAMP '2024-03-10 02:30:00' AND CAST(s AS TIMESTAMPTZ) + INTERVAL 1 HOUR > TIMESTAMP '2024-03-10 03:00:00'",
            ),
            (
                "duckdb",
                "(SELECT ts FROM t UNION ALL SELECT CAST(s AS TIMESTAMPTZ) FROM t) + INTERVAL 2 HOUR = TIMESTAMP '2024-03-10 04:00:00'",
            ),
        ]
        for dialect, sql in cases:
            with self.subTest(dialect=dialect, sql=sql):
                parsed = parse_one(sql, read=dialect)
                before = parsed.sql(dialect)
                after = simplify(parsed, dialect=dialect).sql(dialect)
                self.assertEqual(after, before)

    def test_multi_dialect_timestamp_trunc_zoned_optimize(self):
        schema = {"t": {"id": "INT", "tstz": "TIMESTAMPTZ"}}
        for dialect, sql, forbidden in (
            (
                "postgres",
                "SELECT id FROM t WHERE DATE_TRUNC('hour', tstz) + INTERVAL '2' HOUR = TIMESTAMP '2024-03-10 04:00:00'",
                "2024-03-10 02:00:00",
            ),
            (
                "postgres",
                "SELECT id FROM (SELECT id, DATE_TRUNC('hour', tstz) AS tr FROM t) AS q WHERE q.tr + INTERVAL '2' HOUR = TIMESTAMP '2024-03-10 04:00:00'",
                "2024-03-10 02:00:00",
            ),
            (
                "trino",
                "SELECT id FROM t WHERE DATE_TRUNC('day', DATE_TRUNC('hour', tstz)) = TIMESTAMP '2024-03-10 00:00:00'",
                "2024-03-11",
            ),
            (
                "spark",
                "SELECT id FROM t WHERE DATE_TRUNC('hour', tstz) + INTERVAL 2 HOUR = TIMESTAMP_NTZ '2024-03-10 04:00:00'",
                "2024-03-10 02:00:00",
            ),
        ):
            with self.subTest(dialect=dialect, sql=sql):
                opt = optimize(parse_one(sql, read=dialect), schema=schema, dialect=dialect).sql(
                    dialect
                )
                self.assertNotIn(forbidden, opt)

        # DuckDB CURRENT_TIMESTAMP returns TIMESTAMPTZ, while EPOCH_MS/MAKE_TIMESTAMP return naive TIMESTAMP
        from sqlglot.optimizer.annotate_types import annotate_types

        ct = annotate_types(parse_one("SELECT CURRENT_TIMESTAMP", read="duckdb"), dialect="duckdb")
        self.assertEqual(ct.expressions[0].type.this.value, "TIMESTAMPTZ")
        em = annotate_types(parse_one("SELECT EPOCH_MS(1000)", read="duckdb"), dialect="duckdb")
        self.assertEqual(em.expressions[0].type.this.value, "TIMESTAMP")
        mt = annotate_types(
            parse_one("SELECT MAKE_TIMESTAMP(1000)", read="duckdb"), dialect="duckdb"
        )
        self.assertEqual(mt.expressions[0].type.this.value, "TIMESTAMP")

    def test_positive_controls_naive_and_bigquery_utc_still_fold(self):
        # BigQuery TIMESTAMP is fixed-UTC: naive literals without explicit offset still fold
        self.assertEqual(
            simplify(
                parse_one("CAST('2023-01-01' AS TIMESTAMP) + INTERVAL 1 DAY", read="bigquery"),
                dialect="bigquery",
            ).sql("bigquery"),
            "CAST('2023-01-02 00:00:00' AS TIMESTAMP)",
        )
        self.assertEqual(
            simplify(
                parse_one("DATE_TRUNC(CAST('2023-10-01' AS TIMESTAMP), QUARTER)", read="bigquery"),
                dialect="bigquery",
            ).sql("bigquery"),
            "CAST('2023-10-01 00:00:00' AS TIMESTAMP)",
        )
        self.assertEqual(
            simplify(
                parse_one("DATE_TRUNC(x, YEAR) = CAST('2021-01-01' AS TIMESTAMP)", read="bigquery"),
                dialect="bigquery",
            ).sql("bigquery"),
            "x < CAST('2022-01-01 00:00:00' AS TIMESTAMP) AND x >= CAST('2021-01-01 00:00:00' AS TIMESTAMP)",
        )

        # DuckDB naive civil DATE / TIMESTAMP still fold
        schema = {"t": {"ts": "TIMESTAMP", "d": "DATE"}}
        self.assertEqual(
            simplify(
                parse_one("DATE_TRUNC('day', TIMESTAMP '2024-01-01 12:00:00')", read="duckdb"),
                dialect="duckdb",
            ).sql("duckdb"),
            "CAST('2024-01-01 00:00:00' AS TIMESTAMP)",
        )
        self.assertEqual(
            simplify(
                parse_one("DATE '2024-01-01' + INTERVAL 1 DAY", read="duckdb"),
                dialect="duckdb",
            ).sql("duckdb"),
            "CAST('2024-01-02' AS DATE)",
        )
        opt = optimize(
            parse_one(
                "SELECT ts FROM t WHERE DATE_TRUNC('day', ts) = TIMESTAMP '2024-01-01 00:00:00'",
                read="duckdb",
            ),
            schema=schema,
            dialect="duckdb",
        ).sql("duckdb")
        self.assertIn("CAST('2024-01-02 00:00:00' AS TIMESTAMP)", opt)
        self.assertNotIn("DATE_TRUNC", opt)
