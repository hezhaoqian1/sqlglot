import sqlite3
import unittest

from sqlglot import exp, parse_one
from sqlglot.optimizer import optimize
from sqlglot.optimizer.annotate_types import annotate_types


class TestAUD33NumericFuncTextType(unittest.TestCase):
    def test_sqlite_live_cast_preservation_on_text_numeric_funcs(self):
        con = sqlite3.connect(":memory:")
        try:
            con.execute("CREATE TABLE st (s TEXT, i INT)")
            con.executemany("INSERT INTO st VALUES (?, ?)", [("1", 1), ("-5", -5), ("1.5", 2)])
            schema = {"st": {"s": "TEXT", "i": "INT"}}

            queries = [
                "SELECT typeof(CAST(SUM(s) AS TEXT)), CAST(SUM(s) AS TEXT) = '-2.5' FROM st",
                "SELECT typeof(CAST(SUM(DISTINCT s) AS TEXT)), CAST(SUM(DISTINCT s) AS TEXT) = '-2.5' FROM st",
                "SELECT typeof(CAST(SUM(s) OVER () AS TEXT)), CAST(SUM(s) OVER () AS TEXT) = '-2.5' FROM st",
                "SELECT typeof(CAST(ABS(s) AS TEXT)), CAST(ABS(s) AS TEXT) = '5.0' FROM st",
                "SELECT typeof(CAST(ABS('1.5') AS VARCHAR)), CAST(ABS('1.5') AS VARCHAR) = '1.5'",
                "SELECT typeof(CAST(CEIL(s) AS INT)), CAST(CEIL(s) AS INT) FROM st",
                "SELECT typeof(CAST(FLOOR(s) AS INT)), CAST(FLOOR(s) AS INT) FROM st",
                "SELECT typeof(CAST(CEIL('1.5') AS INT)), CAST(CEIL('1.5') AS INT)",
                "SELECT typeof(CAST(FLOOR('1.5') AS INT)), CAST(FLOOR('1.5') AS INT)",
                # Positive control: unary + in SQLite preserves TEXT
                "SELECT typeof(CAST(+s AS TEXT)), CAST(+s AS TEXT) FROM st",
            ]

            for sql in queries:
                opt = optimize(parse_one(sql, read="sqlite"), schema=schema, dialect="sqlite").sql(
                    "sqlite"
                )
                with self.subTest(sql=sql):
                    self.assertEqual(
                        con.execute(sql).fetchall(),
                        con.execute(opt).fetchall(),
                        msg=f"OPT: {opt}",
                    )
        finally:
            con.close()

    def test_dialect_numeric_func_annotations_on_text_and_numeric(self):
        schema = {"st": {"s": "TEXT", "i": "INT", "d": "DOUBLE"}}

        # Text inputs must not be typed as TEXT (or INT for CEIL/FLOOR)
        for dialect, sql in (
            ("sqlite", "SELECT ABS(st.s) FROM st"),
            ("sqlite", "SELECT SUM(st.s) FROM st"),
            ("sqlite", "SELECT CEIL(st.s) FROM st"),
            ("sqlite", "SELECT FLOOR(st.s) FROM st"),
            ("duckdb", "SELECT BIT_AND(st.s) FROM st"),
            ("duckdb", "SELECT BIT_OR(st.s) FROM st"),
            ("duckdb", "SELECT BIT_XOR(st.s) FROM st"),
            ("postgres", "SELECT BIT_AND(st.s) FROM st"),
            ("postgres", "SELECT BIT_OR(st.s) FROM st"),
            ("postgres", "SELECT BIT_XOR(st.s) FROM st"),
            ("presto", "SELECT ROUND(st.s) FROM st"),
            ("presto", "SELECT SIGN(st.s) FROM st"),
            ("presto", "SELECT MOD(st.s, 2) FROM st"),
            ("presto", "SELECT MOD(2, st.s) FROM st"),
            ("presto", "SELECT RANDOM(st.s) FROM st"),
            ("bigquery", "SELECT SIGN(st.s) FROM st"),
            ("bigquery", "SELECT SAFE_NEGATE(st.s) FROM st"),
            ("bigquery", "SELECT SAFE_ADD(st.s, 1) FROM st"),
            ("bigquery", "SELECT SAFE_ADD(1, st.s) FROM st"),
            ("bigquery", "SELECT SAFE_DIVIDE(st.s, 1) FROM st"),
            ("bigquery", "SELECT SAFE_MULTIPLY(st.s, 1) FROM st"),
            ("bigquery", "SELECT SAFE_SUBTRACT(st.s, 1) FROM st"),
            ("bigquery", "SELECT POW(st.s, 2) FROM st"),
            ("bigquery", "SELECT POW(2, st.s) FROM st"),
            ("bigquery", "SELECT PERCENTILE_CONT(st.s, 0.5) OVER () FROM st"),
            ("spark", "SELECT BIT_AND(st.s) FROM st"),
            ("spark", "SELECT APPROX_PERCENTILE(st.s, 0.5) FROM st"),
            ("spark", "SELECT APPROX_PERCENTILE(st.s, ARRAY(0.5)) FROM st"),
            ("hive", "SELECT NEGATIVE(st.s) FROM st"),
            ("hive", "SELECT PERCENTILE(st.i, st.s) FROM st"),
            ("hive", "SELECT PERCENTILE_APPROX(st.i, st.s) FROM st"),
            ("snowflake", "SELECT ROUND(st.s) FROM st"),
            ("tsql", "SELECT DEGREES(st.s) FROM st"),
            ("tsql", "SELECT RADIANS(st.s) FROM st"),
        ):
            with self.subTest(dialect=dialect, sql=sql):
                annotated = annotate_types(
                    parse_one(sql, read=dialect), schema=schema, dialect=dialect
                )
                self.assertEqual(annotated.expressions[0].type.this, exp.DType.UNKNOWN)

        # Positive controls: numeric & interval inputs keep their types
        for dialect, sql, expected in (
            ("sqlite", "SELECT ABS(st.i) FROM st", exp.DType.INT),
            ("sqlite", "SELECT SUM(st.i) FROM st", exp.DType.BIGINT),
            ("sqlite", "SELECT CEIL(st.d) FROM st", exp.DType.DOUBLE),
            ("duckdb", "SELECT ABS(INTERVAL '1' DAY)", exp.DType.INTERVAL),
            ("duckdb", "SELECT BIT_AND(st.i) FROM st", exp.DType.INT),
            ("postgres", "SELECT BIT_AND(st.i) FROM st", exp.DType.INT),
            ("presto", "SELECT ROUND(st.d) FROM st", exp.DType.DOUBLE),
            ("presto", "SELECT SIGN(st.i) FROM st", exp.DType.INT),
            ("presto", "SELECT MOD(st.i, 2) FROM st", exp.DType.INT),
            ("presto", "SELECT RANDOM(st.i) FROM st", exp.DType.INT),
            ("presto", "SELECT RANDOM()", exp.DType.DOUBLE),
            ("bigquery", "SELECT SIGN(st.i) FROM st", exp.DType.INT),
            ("bigquery", "SELECT SAFE_NEGATE(st.i) FROM st", exp.DType.INT),
            ("bigquery", "SELECT SAFE_ADD(st.i, 2.5) FROM st", exp.DType.DOUBLE),
            ("bigquery", "SELECT SAFE_DIVIDE(st.i, 2) FROM st", exp.DType.DOUBLE),
            ("bigquery", "SELECT POW(st.i, 2) FROM st", exp.DType.DOUBLE),
            ("spark", "SELECT APPROX_PERCENTILE(st.i, 0.5) FROM st", exp.DType.INT),
            ("hive", "SELECT NEGATIVE(st.i) FROM st", exp.DType.INT),
            ("hive", "SELECT PERCENTILE(st.i, 0.5) FROM st", exp.DType.DOUBLE),
            ("snowflake", "SELECT ROUND(st.d) FROM st", exp.DType.DOUBLE),
            ("tsql", "SELECT DEGREES(st.d) FROM st", exp.DType.DOUBLE),
        ):
            with self.subTest(dialect=dialect, sql=sql):
                annotated = annotate_types(
                    parse_one(sql, read=dialect), schema=schema, dialect=dialect
                )
                self.assertEqual(annotated.expressions[0].type.this, expected)

        # Positive control: Spark array-quantile APPROX_PERCENTILE preserves ARRAY<INT>
        spark_arr = annotate_types(
            parse_one("SELECT APPROX_PERCENTILE(st.i, ARRAY(0.5)) FROM st", read="spark"),
            schema=schema,
            dialect="spark",
        )
        self.assertEqual(spark_arr.expressions[0].type.sql("spark"), "ARRAY<INT>")
