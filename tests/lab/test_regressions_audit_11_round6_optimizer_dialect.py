import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.optimizer.canonicalize import canonicalize


class TestAuditFix11Round6OptimizerDialect(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect(":memory:")
        self.duck.execute("CREATE TABLE t_dates (id INT, s VARCHAR, d DATE, ts TIMESTAMP)")
        self.duck.execute(
            """
            INSERT INTO t_dates VALUES
                (1, '2020-01-01 06:00:00', DATE '2020-01-01', TIMESTAMP '2020-01-01 10:00:00'),
                (2, '2020-01-01 12:30:00', DATE '2020-01-01', TIMESTAMP '2020-01-01 10:00:00'),
                (3, '2020-01-02 00:00:00', DATE '2020-01-01', TIMESTAMP '2020-01-02 12:00:00')
            """
        )
        self.duck.execute("CREATE TABLE t_mb (a VARCHAR, b INT, z INT)")
        self.duck.execute("INSERT INTO t_mb VALUES ('drop', 100, 0), ('keep', 50, 1)")
        self.duck.execute("CREATE TABLE t_null (x INT)")
        self.duck.execute("INSERT INTO t_null VALUES (NULL), (NULL)")
        self.duck.execute("CREATE TABLE t_mix (x INT)")
        self.duck.execute("INSERT INTO t_mix VALUES (1), (2), (-1), (NULL)")

    def tearDown(self) -> None:
        self.duck.close()

    def test_canonicalize_between_unified_temporal_target_no_double_cast(self) -> None:
        schema = {"t_dates": {"id": "INT", "s": "VARCHAR", "d": "DATE", "ts": "TIMESTAMP"}}

        # 1. Text `this` + DATE `low` + DATETIME literal `high` (MySQL promote=True):
        #    must NOT produce CAST(CAST(... AS DATE) AS DATETIME) and must promote `d` to DATETIME too
        expr1 = sqlglot.parse_one(
            "SELECT id FROM t_dates WHERE '2020-01-01' BETWEEN t_dates.d AND '2020-01-02 12:00:00'",
            read="mysql",
        )
        canon1 = canonicalize(
            annotate_types(expr1, schema=schema, dialect="mysql"), dialect="mysql"
        )
        between1 = canon1.find(exp.Between)
        assert between1 is not None
        self.assertEqual(between1.this.sql("mysql"), "CAST('2020-01-01' AS DATETIME)")
        self.assertEqual(between1.args["low"].sql("mysql"), "CAST(t_dates.d AS DATETIME)")
        self.assertEqual(
            between1.args["high"].sql("mysql"), "CAST('2020-01-02 12:00:00' AS DATETIME)"
        )

        # 2. Text column `s` + DATE `d` + TIMESTAMP `ts` (DuckDB promote=False):
        #    must widen to TIMESTAMP, NEVER truncate `s` to DATE!
        orig_sql = (
            "SELECT id FROM t_dates WHERE t_dates.s BETWEEN t_dates.d AND t_dates.ts ORDER BY id"
        )
        expr2 = sqlglot.parse_one(orig_sql, read="duckdb")
        canon2 = canonicalize(
            annotate_types(expr2, schema=schema, dialect="duckdb"), dialect="duckdb"
        )
        between2 = canon2.find(exp.Between)
        assert between2 is not None
        self.assertEqual(between2.this.sql("duckdb"), "CAST(t_dates.s AS TIMESTAMP)")
        self.assertEqual(between2.args["low"].sql("duckdb"), "CAST(t_dates.d AS TIMESTAMP)")
        self.assertEqual(between2.args["high"].sql("duckdb"), "t_dates.ts")

        # Live DuckDB 2.0.1 execution: row 2 ('2020-01-01 12:30:00') MUST NOT match <= 10:00:00!
        expected = self.duck.execute(
            "SELECT id FROM t_dates WHERE CAST(s AS TIMESTAMP) BETWEEN CAST(d AS TIMESTAMP) AND ts ORDER BY id"
        ).fetchall()
        actual = self.duck.execute(canon2.sql("duckdb")).fetchall()
        self.assertEqual(expected, [(1,), (3,)])
        self.assertEqual(actual, expected)

    def test_no_filter_sql_argmax_argmin_wraps_ordering_key(self) -> None:
        # MAX_BY / MIN_BY FILTER must wrap BOTH value (`a`) and ordering key (`b`)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT MAX_BY(a, b) FILTER (WHERE z > 0), MIN_BY(a, b) FILTER (WHERE z > 0) FROM t_mb",
                read="duckdb",
                write="bigquery",
            )[0],
            "SELECT MAX_BY(IF(z > 0, a, NULL), IF(z > 0, b, NULL)), MIN_BY(IF(z > 0, a, NULL), IF(z > 0, b, NULL)) FROM t_mb",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT MAX_BY(a, b) FILTER (WHERE z > 0), MIN_BY(a, b) FILTER (WHERE z > 0) FROM t_mb",
                read="duckdb",
                write="snowflake",
            )[0],
            "SELECT MAX_BY(IFF(z > 0, a, NULL), IFF(z > 0, b, NULL)), MIN_BY(IFF(z > 0, a, NULL), IFF(z > 0, b, NULL)) FROM t_mb",
        )

        # Live DuckDB 2.0.1 proof using ARG_MAX_NULL (exact BigQuery/Snowflake MAX_BY NULL semantics)
        bq_sql = sqlglot.transpile(
            "SELECT MAX_BY(a, b) FILTER (WHERE z > 0) FROM t_mb",
            read="duckdb",
            write="bigquery",
        )[0]
        live_sql = bq_sql.replace("MAX_BY(", "ARG_MAX_NULL(")
        expected = self.duck.execute(
            "SELECT ARG_MAX_NULL(a, b) FILTER (WHERE z > 0) FROM t_mb"
        ).fetchall()
        self.assertEqual(expected, [("keep",)])
        self.assertEqual(self.duck.execute(live_sql).fetchall(), expected)

    def test_bigquery_within_group_array_agg_and_filter(self) -> None:
        # 1. Postgres/DuckDB ARRAY_AGG(...) WITHIN GROUP (ORDER BY ...) FILTER (WHERE ...) -> BigQuery
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ARRAY_AGG(x) WITHIN GROUP (ORDER BY y) FILTER (WHERE z > 0) FROM t",
                read="postgres",
                write="bigquery",
            )[0],
            "SELECT ARRAY_AGG(IF(z > 0, x, NULL) IGNORE NULLS ORDER BY y) FROM t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ARRAY_AGG(DISTINCT x) WITHIN GROUP (ORDER BY y) FILTER (WHERE z > 0) FROM t",
                read="postgres",
                write="bigquery",
            )[0],
            "SELECT ARRAY_AGG(DISTINCT IF(z > 0, x, NULL) IGNORE NULLS ORDER BY y) FROM t",
        )
        # 2. Plain WITHIN GROUP (Snowflake excludes NULLs, Postgres keeps NULLs)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ARRAY_AGG(col) WITHIN GROUP (ORDER BY sort_col) FROM t",
                read="snowflake",
                write="bigquery",
            )[0],
            "SELECT ARRAY_AGG(col IGNORE NULLS ORDER BY sort_col) FROM t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ARRAY_AGG(col) WITHIN GROUP (ORDER BY sort_col) FROM t",
                read="postgres",
                write="bigquery",
            )[0],
            "SELECT ARRAY_AGG(col ORDER BY sort_col) FROM t",
        )
        # 3. IGNORE NULLS outside or inside WITHIN GROUP must not crash or emit WITHIN GROUP
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ARRAY_AGG(x) WITHIN GROUP (ORDER BY y) IGNORE NULLS FROM t",
                read="postgres",
                write="bigquery",
            )[0],
            "SELECT ARRAY_AGG(x IGNORE NULLS ORDER BY y) FROM t",
        )
        # 4. copy=False AST immutability
        for src in (
            "SELECT ARRAY_AGG(x) WITHIN GROUP (ORDER BY y) FILTER (WHERE z > 0) FROM t",
            "SELECT ARRAY_AGG(x) WITHIN GROUP (ORDER BY y) IGNORE NULLS FROM t",
        ):
            parsed = sqlglot.parse_one(src, read="postgres")
            before = repr(parsed)
            first = parsed.sql("bigquery", copy=False)
            second = parsed.sql("bigquery", copy=False)
            self.assertEqual(first, second)
            self.assertEqual(repr(parsed), before)

    def test_duckdb_countif_distinct_zero_on_all_null_and_bracket_immutability(self) -> None:
        # 1. Snowflake COUNT_IF(DISTINCT x > 0) -> DuckDB >= 1.2 must return 0 on all-NULL rows
        duck_sql = sqlglot.transpile(
            "SELECT COUNT_IF(DISTINCT x > 0) FROM t_null",
            read="snowflake",
            write="duckdb",
        )[0]
        self.assertEqual(duck_sql, "SELECT COUNT_IF(DISTINCT (x > 0) IS TRUE) FROM t_null")
        self.assertEqual(self.duck.execute(duck_sql).fetchall(), [(0,)])

        duck_mix = sqlglot.transpile(
            "SELECT COUNT_IF(DISTINCT x > 0) FROM t_mix",
            read="snowflake",
            write="duckdb",
        )[0]
        self.assertEqual(self.duck.execute(duck_mix).fetchall(), [(1,)])

        # 2. DuckDB < 1.2 bracket_sql must not mutate AST under copy=False
        parsed = sqlglot.parse_one("SELECT [1, 2, 3][1]", read="duckdb")
        before = repr(parsed)
        first = parsed.sql("duckdb, version=1.1", copy=False)
        second = parsed.sql("duckdb, version=1.1", copy=False)
        self.assertEqual(first, "SELECT ([1, 2, 3])[1]")
        self.assertEqual(first, second)
        self.assertEqual(repr(parsed), before)


if __name__ == "__main__":
    unittest.main()
