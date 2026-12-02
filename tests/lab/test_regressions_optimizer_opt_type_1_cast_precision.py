from __future__ import annotations

import sqlite3
import unittest

import duckdb
import sqlglot
from sqlglot import exp
from sqlglot.optimizer import optimize
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.optimizer.canonicalize import canonicalize, remove_redundant_casts, replace_date_funcs


class TestOptType1CastPrecision(unittest.TestCase):
    duck: duckdb.DuckDBPyConnection
    sqlite: sqlite3.Connection

    DUCK_SCHEMA: dict[str, dict[str, str]] = {
        "td": {
            "id": "INT",
            "a": "DECIMAL(10, 2)",
            "b": "DECIMAL(10, 2)",
            "d3": "DECIMAL(10, 3)",
            "d4": "DECIMAL(10, 4)",
            "i": "INT",
            "d": "DATE",
        }
    }

    SQLITE_SCHEMA: dict[str, dict[str, str]] = {
        "ts": {
            "id": "INT",
            "s": "TEXT",
            "s2": "TEXT",
            "i": "INT",
            "r": "REAL",
        }
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.duck = duckdb.connect(":memory:")
        cls.duck.execute(
            "CREATE TABLE td ("
            "id INT, a DECIMAL(10, 2), b DECIMAL(10, 2), d3 DECIMAL(10, 3), d4 DECIMAL(10, 4), i INT, d DATE)"
        )
        cls.duck.execute(
            "INSERT INTO td VALUES "
            "(1, 1.11, 1.11, 0.004, 0.0004, 1, DATE '2024-01-01'), "
            "(2, 1.00, 2.00, 0.004, 0.0004, 0, DATE '2024-02-01'), "
            "(3, NULL, 2.50, 0.006, 0.0004, 0, DATE '2024-03-01')"
        )

        cls.sqlite = sqlite3.connect(":memory:")
        cls.sqlite.execute("CREATE TABLE ts (id INT, s TEXT, s2 TEXT, i INT, r REAL)")
        cls.sqlite.executemany(
            "INSERT INTO ts VALUES (?, ?, ?, ?, ?)",
            [
                (1, "1.5", "2.5", 1, 1.5),
                (2, "0", "0", 0, 0.0),
                (3, "1.4", "3", 2, 2.5),
                (4, None, "5", 0, 0.0),
            ],
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.duck.close()
        cls.sqlite.close()

    def _assert_duckdb_exact_equiv(self, sql: str) -> str:
        orig_rows = self.duck.execute(sql).fetchall()
        opt_sql = optimize(
            sqlglot.parse_one(sql, read="duckdb"),
            schema=self.DUCK_SCHEMA,
            dialect="duckdb",
        ).sql("duckdb")
        opt_rows = self.duck.execute(opt_sql).fetchall()
        self.assertEqual(
            opt_rows,
            orig_rows,
            f"DuckDB value mismatch!\nORIG: {sql}\nOPT : {opt_sql}",
        )
        # Also verify exact Decimal scale representation (e.g. Decimal('1.11') != Decimal('1.110'))
        self.assertEqual(
            repr(opt_rows),
            repr(orig_rows),
            f"DuckDB Decimal scale/type mismatch!\nORIG: {sql} -> {orig_rows!r}\nOPT : {opt_sql} -> {opt_rows!r}",
        )
        return opt_sql

    def _assert_sqlite_exact_equiv(self, sql: str) -> str:
        orig_rows = self.sqlite.execute(sql).fetchall()
        opt_sql = optimize(
            sqlglot.parse_one(sql, read="sqlite"),
            schema=self.SQLITE_SCHEMA,
            dialect="sqlite",
        ).sql("sqlite")
        opt_rows = self.sqlite.execute(opt_sql).fetchall()
        self.assertEqual(
            opt_rows,
            orig_rows,
            f"SQLite value mismatch!\nORIG: {sql}\nOPT : {opt_sql}",
        )
        for orig_row, opt_row in zip(orig_rows, opt_rows):
            self.assertEqual(
                [type(v) for v in opt_row],
                [type(v) for v in orig_row],
                f"SQLite runtime storage-class mismatch!\nORIG: {sql} -> {orig_rows!r}\nOPT : {opt_sql} -> {opt_rows!r}",
            )
        return opt_sql

    def test_duckdb_decimal_arithmetic_and_mixed_precision_casts_live(self) -> None:
        load_bearing_queries = [
            "SELECT CAST(a * b AS DECIMAL(10, 2)) FROM td ORDER BY id",
            "SELECT CAST(a / b AS DECIMAL(10, 2)) FROM td ORDER BY id",
            "SELECT CAST(a + b AS DECIMAL(10, 2)) FROM td ORDER BY id",
            "SELECT CAST(a - b AS DECIMAL(10, 2)) FROM td ORDER BY id",
            "SELECT CAST(a + d3 AS DECIMAL(10, 2)) FROM td ORDER BY id",
            "SELECT CAST(a - d3 AS DECIMAL(10, 2)) FROM td ORDER BY id",
            "SELECT CAST(a * 1.111 AS DECIMAL(10, 2)) FROM td ORDER BY id",
            "SELECT CAST(a % d3 AS DECIMAL(10, 2)) FROM td ORDER BY id",
            "SELECT CAST(SUM(a) AS DECIMAL(10, 2)) FROM td",
            "SELECT CAST(CASE WHEN i > 0 THEN a ELSE d3 END AS DECIMAL(10, 2)) FROM td ORDER BY id",
            "SELECT CAST(COALESCE(a, d3) AS DECIMAL(10, 2)) FROM td ORDER BY id",
            "SELECT CAST(GREATEST(a, d3) AS DECIMAL(10, 2)) FROM td ORDER BY id",
            "SELECT CAST(LEAST(a, d3) AS DECIMAL(10, 2)) FROM td ORDER BY id",
            "SELECT CAST(IF(i > 0, a, d3) AS DECIMAL(10, 2)) FROM td ORDER BY id",
            "SELECT CAST(u.x AS DECIMAL(10, 2)) FROM (SELECT id, a AS x FROM td UNION ALL SELECT id + 10, d3 AS x FROM td) AS u ORDER BY u.id",
            "SELECT CAST(MAX(u.x) AS DECIMAL(10, 2)) FROM (SELECT a AS x FROM td UNION ALL SELECT d3 AS x FROM td) AS u",
            "SELECT CAST(MIN(u.x) AS DECIMAL(10, 2)) FROM (SELECT a AS x FROM td UNION ALL SELECT d3 AS x FROM td) AS u",
            "SELECT CAST(u.x AS DECIMAL(10, 2)) FROM (SELECT a AS x FROM td INTERSECT SELECT d3 AS x FROM td) AS u",
            "SELECT CAST(u.x AS DECIMAL(10, 2)) FROM (SELECT a AS x FROM td EXCEPT SELECT d3 AS x FROM td) AS u ORDER BY u.x",
            "SELECT CAST(v.x AS DECIMAL(10, 2)) FROM (VALUES (1, CAST(1.11 AS DECIMAL(10, 2))), (2, CAST(0.004 AS DECIMAL(10, 3)))) AS v(k, x) ORDER BY v.k",
        ]
        for sql in load_bearing_queries:
            with self.subTest(sql=sql):
                opt_sql = self._assert_duckdb_exact_equiv(sql)
                self.assertIn("DECIMAL(10, 2)", opt_sql)

        # Bare unparameterized DECIMAL casts impose DuckDB's default DECIMAL(18, 3) precision/scale
        for sql in (
            "SELECT CAST(a * b AS DECIMAL) FROM td ORDER BY id",
            "SELECT CAST(COALESCE(a, d4) AS DECIMAL) FROM td ORDER BY id",
        ):
            with self.subTest(bare_decimal=sql):
                opt_sql = self._assert_duckdb_exact_equiv(sql)
                self.assertIn("CAST(", opt_sql)

        # Nested identical bare DECIMAL casts still collapse to a single CAST
        nested_bare = self._assert_duckdb_exact_equiv(
            "SELECT CAST(CAST(a * b AS DECIMAL) AS DECIMAL) FROM td ORDER BY id"
        )
        self.assertEqual(nested_bare.count("CAST("), 1)

    def test_duckdb_truly_redundant_casts_still_strip(self) -> None:
        redundant_queries = [
            "SELECT CAST(a AS DECIMAL(10, 2)) FROM td ORDER BY id",
            "SELECT CAST(COALESCE(a, b) AS DECIMAL(10, 2)) FROM td ORDER BY id",
            "SELECT CAST(CASE WHEN i > 0 THEN a ELSE b END AS DECIMAL(10, 2)) FROM td ORDER BY id",
            "SELECT CAST(u.x AS DECIMAL(10, 2)) FROM (SELECT id, a AS x FROM td UNION ALL SELECT id + 10, b AS x FROM td) AS u ORDER BY u.id",
            "SELECT CAST(i AS INT) FROM td ORDER BY id",
        ]
        for sql in redundant_queries:
            with self.subTest(sql=sql):
                opt_sql = self._assert_duckdb_exact_equiv(sql)
                self.assertNotIn("CAST(", opt_sql)

        # Nested identical CAST collapses outer redundant layer while preserving inner precision cast
        nested_opt = self._assert_duckdb_exact_equiv(
            "SELECT CAST(CAST(a * b AS DECIMAL(10, 2)) AS DECIMAL(10, 2)) FROM td ORDER BY id"
        )
        self.assertEqual(nested_opt.count("CAST("), 1)

    def test_parameterized_string_and_binary_casts_preserved_across_dialects(self) -> None:
        schema = {
            "t": {
                "i": "INT",
                "a": "DECIMAL(10, 2)",
                "b": "DECIMAL(10, 2)",
                "s3": "VARCHAR(3)",
                "s3b": "VARCHAR(3)",
                "s10": "VARCHAR(10)",
                "su": "VARCHAR",
                "c3": "CHAR(3)",
                "c3b": "CHAR(3)",
                "c10": "CHAR(10)",
                "b4": "BINARY(4)",
                "b8": "BINARY(8)",
            }
        }
        for dialect in ("postgres", "snowflake", "mysql", "tsql"):
            with self.subTest(dialect=dialect):
                # Mixed lengths, length-increasing ops, and bare default-parameterized types MUST keep CAST
                for sql in (
                    "SELECT CAST(CASE WHEN i > 0 THEN s3 ELSE s10 END AS VARCHAR(3)) FROM t",
                    "SELECT CAST(CASE WHEN i > 0 THEN s3 ELSE su END AS VARCHAR(3)) FROM t",
                    "SELECT CAST(COALESCE(s3, s10) AS VARCHAR(3)) FROM t",
                    "SELECT CAST(CONCAT(s3, s3b) AS VARCHAR(3)) FROM t",
                    "SELECT CAST(CONCAT(c3, c3b) AS CHAR) FROM t",
                    "SELECT CAST(a * b AS DECIMAL) FROM t",
                    "SELECT CAST(CASE WHEN i > 0 THEN c3 ELSE c10 END AS CHAR(3)) FROM t",
                    "SELECT CAST(CASE WHEN i > 0 THEN b4 ELSE b8 END AS BINARY(4)) FROM t",
                ):
                    opt_ast = optimize(
                        sqlglot.parse_one(sql, read=dialect), schema=schema, dialect=dialect
                    )
                    self.assertIsNotNone(
                        opt_ast.find(exp.Cast), msg=f"{dialect}: {opt_ast.sql(dialect)}"
                    )

                # Identical length across all branches STILL strips
                redundant = optimize(
                    sqlglot.parse_one(
                        "SELECT CAST(COALESCE(s3, s3b) AS VARCHAR(3)) FROM t", read=dialect
                    ),
                    schema=schema,
                    dialect=dialect,
                )
                self.assertIsNone(
                    redundant.find(exp.Cast), msg=f"{dialect}: {redundant.sql(dialect)}"
                )

        # Functions that alter length/scale/precision must not preserve stale scalar parameters
        for dialect, sql in (
            ("snowflake", "SELECT CAST(INSERT(s3, 2, 0, 'abcdef') AS VARCHAR(3)) FROM t"),
            ("snowflake", "SELECT CAST(LEFT(c10, 3) AS CHAR(10)) FROM t"),
            ("mysql", "SELECT CAST(LEFT(c10, 3) AS CHAR(10)) FROM t"),
            ("postgres", "SELECT CAST(FLOOR(a) AS DECIMAL(10, 2)) FROM t"),
            ("postgres", "SELECT CAST(CEIL(a) AS DECIMAL(10, 2)) FROM t"),
            ("postgres", "SELECT CAST(ROUND(a, 0) AS DECIMAL(10, 2)) FROM t"),
            ("postgres", "SELECT CAST(TRUNC(a, 0) AS DECIMAL(10, 2)) FROM t"),
            ("snowflake", "SELECT CAST(FLOOR(a) AS DECIMAL(10, 2)) FROM t"),
            ("snowflake", "SELECT CAST(CEIL(a) AS DECIMAL(10, 2)) FROM t"),
            ("snowflake", "SELECT CAST(ROUND(a, 0) AS DECIMAL(10, 2)) FROM t"),
            ("snowflake", "SELECT CAST(TRUNC(a, 0) AS DECIMAL(10, 2)) FROM t"),
            ("mysql", "SELECT CAST(FLOOR(a) AS DECIMAL(10, 2)) FROM t"),
            ("mysql", "SELECT CAST(CEIL(a) AS DECIMAL(10, 2)) FROM t"),
            ("mysql", "SELECT CAST(ROUND(a, 0) AS DECIMAL(10, 2)) FROM t"),
            ("mysql", "SELECT CAST(TRUNCATE(a, 0) AS DECIMAL(10, 2)) FROM t"),
        ):
            with self.subTest(func_cast=(dialect, sql)):
                opt_ast = optimize(
                    sqlglot.parse_one(sql, read=dialect), schema=schema, dialect=dialect
                )
                self.assertIsNotNone(
                    opt_ast.find(exp.Cast), msg=f"{dialect}: {opt_ast.sql(dialect)}"
                )

        # T-SQL string `+` on VARCHAR(3) + VARCHAR(3) widens length and must not strip CAST(... AS VARCHAR(3))
        tsql_plus = optimize(
            sqlglot.parse_one("SELECT CAST(s3 + s3b AS VARCHAR(3)) FROM t", read="tsql"),
            schema=schema,
            dialect="tsql",
        )
        self.assertIsNotNone(tsql_plus.find(exp.Cast))

        # Snowflake CONCAT_WS and Spark LPAD/CONCAT drop stale scalar length parameters
        sf_cws = annotate_types(
            sqlglot.parse_one("SELECT CONCAT_WS(',', t.s3, t.s3b) FROM t", read="snowflake"),
            schema=schema,
            dialect="snowflake",
        )
        self.assertEqual(sf_cws.expressions[0].type, exp.DataType.build("VARCHAR"))

        spark_pad = annotate_types(
            sqlglot.parse_one("SELECT LPAD(t.b4, 10, X'00') FROM t", read="spark"),
            schema=schema,
            dialect="spark",
        )
        self.assertEqual(spark_pad.expressions[0].type, exp.DataType.build("BINARY"))

    def test_sqlite_flexible_typing_casts_preserved_live(self) -> None:
        load_bearing_queries = [
            "SELECT CAST(s + 1 AS INT) FROM ts ORDER BY id",
            "SELECT CAST(s - 1 AS INT) FROM ts ORDER BY id",
            "SELECT CAST(s * 2 AS INT) FROM ts ORDER BY id",
            "SELECT CAST(1 + s AS INT) FROM ts ORDER BY id",
            "SELECT CAST(2 / s AS REAL) FROM ts ORDER BY id",
            "SELECT CAST(IIF(i > 0, s, i) AS TEXT) = '0' FROM ts ORDER BY id",
            "SELECT CAST(CASE WHEN i > 0 THEN s ELSE i END AS TEXT) = '0' FROM ts ORDER BY id",
            "SELECT CAST(COALESCE(s, i) AS TEXT) = '0' FROM ts ORDER BY id",
            "SELECT CAST(u.x AS TEXT) = '0' FROM (SELECT id, s AS x FROM ts UNION ALL SELECT id + 10, i AS x FROM ts) AS u ORDER BY u.id",
            "SELECT CAST(CAST(IIF(i > 0, i, r) AS REAL) AS TEXT) FROM ts ORDER BY id",
            "SELECT CAST(CAST(COALESCE(r, i) AS REAL) AS TEXT) FROM ts ORDER BY id",
            "SELECT CAST(CAST(u.x AS REAL) AS TEXT) FROM (SELECT id, i AS x FROM ts UNION ALL SELECT id + 10, r AS x FROM ts) AS u ORDER BY u.id",
            "SELECT CAST(MAX(s, i) AS TEXT) = '0' FROM ts ORDER BY id",
            "SELECT CAST(MIN(s, i) AS TEXT) = '0' FROM ts ORDER BY id",
            # SQLite bitwise ops coerce REAL operands to 64-bit INTEGER; `%` can yield INTEGER or REAL
            "SELECT CAST(r % 2 AS INT) FROM ts ORDER BY id",
            "SELECT CAST(r % 2 AS BIGINT) FROM ts ORDER BY id",
            "SELECT CAST(s % 2 AS INT) FROM ts ORDER BY id",
            "SELECT CAST(s % 2 AS BIGINT) FROM ts ORDER BY id",
            "SELECT CAST(CAST(i % 2 AS REAL) AS TEXT) FROM ts ORDER BY id",
            "SELECT CAST(CAST(r & 3 AS REAL) AS TEXT) FROM ts ORDER BY id",
            "SELECT CAST(CAST(r | 3 AS REAL) AS TEXT) FROM ts ORDER BY id",
            "SELECT CAST(CAST(r << 1 AS REAL) AS TEXT) FROM ts ORDER BY id",
            "SELECT CAST(CAST(r >> 1 AS REAL) AS TEXT) FROM ts ORDER BY id",
            "SELECT CAST(CAST(~r AS REAL) AS TEXT) FROM ts ORDER BY id",
            # SQLite mixed TEMPORAL_TYPES (DATE vs TIME) must not strip outer DATE(...)
            "SELECT DATE(COALESCE(DATE(NULL), TIME('12:34:56')))",
            "SELECT DATE(IIF(i > 0, DATE('2024-01-01'), TIME('12:34:56'))) FROM ts ORDER BY id",
            "SELECT DATE(u.x) FROM (SELECT id, DATE(NULL) AS x FROM ts UNION ALL SELECT id + 10, TIME('12:34:56') AS x FROM ts) AS u ORDER BY u.id",
        ]
        for sql in load_bearing_queries:
            with self.subTest(sql=sql):
                self._assert_sqlite_exact_equiv(sql)

        # Optimizer must also preserve inner CAST(r % 2 AS REAL) (not strip it)
        mod_real_opt = optimize(
            sqlglot.parse_one(
                "SELECT CAST(CAST(r % 2 AS REAL) AS TEXT) FROM ts ORDER BY id", read="sqlite"
            ),
            schema=self.SQLITE_SCHEMA,
            dialect="sqlite",
        )
        self.assertEqual(len(list(mod_real_opt.find_all(exp.Cast))), 2)

        # Positive controls in SQLite: same-storage-class casts still strip cleanly
        for sql in (
            "SELECT CAST(s AS TEXT) = '0' FROM ts ORDER BY id",
            "SELECT CAST(COALESCE(s, s2) AS TEXT) = '0' FROM ts ORDER BY id",
            "SELECT CAST(i AS INT) FROM ts ORDER BY id",
            "SELECT CAST(i + 1 AS INT) FROM ts ORDER BY id",
            "SELECT CAST(CAST(s + 1 AS INT) AS INT) FROM ts ORDER BY id",
        ):
            with self.subTest(positive=sql):
                opt_sql = self._assert_sqlite_exact_equiv(sql)
                if "CAST(CAST(" in sql:
                    self.assertEqual(opt_sql.count("CAST("), 1)
                else:
                    self.assertNotIn("CAST(", opt_sql)

    def test_date_ts_or_ds_to_date_and_timestamp_canonicalize_safety(self) -> None:
        # 0-arg DATE() must not crash in SQLite optimize() or canonicalize()
        opt_date_0 = self._assert_sqlite_exact_equiv("SELECT DATE()")
        self.assertIn("DATE()", opt_date_0)

        # SQLite DATE with modifiers preserved live
        opt_date_mod = self._assert_sqlite_exact_equiv("SELECT DATE('2024-01-01', '+1 day')")
        self.assertIn("'+1 day'", opt_date_mod)

        # SQLite DATE(COALESCE(DATE(NULL), '2024-01-01 12:34:56')) must NOT strip outer DATE()
        opt_date_coalesce = self._assert_sqlite_exact_equiv(
            "SELECT DATE(COALESCE(DATE(NULL), '2024-01-01 12:34:56'))"
        )
        self.assertIn("DATE(COALESCE(", opt_date_coalesce)

        # 0-arg TIMESTAMP() must not produce invalid CAST( AS TIMESTAMP)
        ts_empty = exp.Timestamp()
        self.assertIs(replace_date_funcs(ts_empty, dialect=None), ts_empty)
        self.assertEqual(canonicalize(exp.Timestamp()).sql(), "TIMESTAMP()")

        # DATE(d, zone) where d is DATE must NOT strip zone in BigQuery or direct remove_redundant_casts
        bq_date_zone = optimize(
            sqlglot.parse_one("SELECT DATE(d, 'America/New_York') FROM t", read="bigquery"),
            schema={"t": {"d": "DATE"}},
            dialect="bigquery",
        )
        self.assertEqual(
            bq_date_zone.sql("bigquery"),
            "SELECT DATE(`t`.`d`, 'America/New_York') AS `_col_0` FROM `t` AS `t`",
        )

        # Programmatic exp.Date(this=d, expressions=['+1 day']) where d: DATE must NOT strip modifiers
        d_col = exp.column("d", table="t")
        d_col.type = exp.DataType.build("DATE")
        date_with_mods = exp.Date(this=d_col, expressions=[exp.Literal.string("+1 day")])
        self.assertIs(remove_redundant_casts(date_with_mods), date_with_mods)

        # TsOrDsToDate with format / safe / default_date must NOT be stripped or rewritten to plain CAST
        for kwargs in (
            {"format": exp.Literal.string("%Y-%d-%m")},
            {"safe": True},
            {"default_date": exp.Literal.string("1970-01-01")},
        ):
            lit_ts = exp.TsOrDsToDate(this=exp.Literal.string("2024-01-02"), **kwargs)
            self.assertIs(replace_date_funcs(lit_ts, dialect=None), lit_ts)

            col_ts = exp.TsOrDsToDate(this=d_col.copy(), **kwargs)
            col_ts.this.type = exp.DataType.build("DATE")
            self.assertIs(remove_redundant_casts(col_ts), col_ts)

        # CAST with format / default / action must NOT be stripped even when types match
        s_col = exp.column("s", table="t")
        s_col.type = exp.DataType.build("VARCHAR")
        cast_fmt = exp.Cast(
            this=s_col, to=exp.DataType.build("VARCHAR"), format=exp.Literal.string("FM999")
        )
        self.assertIs(remove_redundant_casts(cast_fmt), cast_fmt)

        # Positive control: plain DATE(d) on DuckDB where d is DATE STILL strips cleanly
        duck_plain_date = self._assert_duckdb_exact_equiv("SELECT DATE(d) FROM td ORDER BY id")
        self.assertNotIn("DATE(", duck_plain_date)


if __name__ == "__main__":
    unittest.main()
