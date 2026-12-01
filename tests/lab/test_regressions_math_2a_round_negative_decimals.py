from __future__ import annotations

import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import ErrorLevel, exp
from sqlglot.errors import UnsupportedError


class TestRegressionsMath2aRoundNegativeDecimals(unittest.TestCase):
    def test_negative_decimals_round_to_sqlite_live_parity(self) -> None:
        dcon = duckdb.connect(":memory:")
        scon = sqlite3.connect(":memory:")
        try:
            # 1. Literal negative, zero, positive, parenthesized, and expression-embedded scales
            #    from Postgres/DuckDB/MySQL/Snowflake/BigQuery/Oracle/T-SQL/Spark -> SQLite
            literal_queries = (
                "SELECT ROUND(123.45, -1)",
                "SELECT ROUND(125.0, -1)",
                "SELECT ROUND(125, -1)",
                "SELECT ROUND(125.45, -1)",
                "SELECT ROUND(-125.0, -1)",
                "SELECT ROUND(-123.45, -1)",
                "SELECT ROUND(123.45, -2)",
                "SELECT ROUND(150.0, -2)",
                "SELECT ROUND(123.45, -308)",
                "SELECT ROUND(123.45, -309)",
                "SELECT ROUND(123.45, -400)",
                "SELECT ROUND(NULL, -400)",
                "SELECT ROUND(123.45, (-1))",
                "SELECT ROUND(123.45, 0)",
                "SELECT ROUND(123.45, 1)",
                "SELECT ROUND(123.45, 2)",
                "SELECT ROUND(NULL, -1)",
                "SELECT ROUND(123.45e0, NULL)",
                "SELECT ROUND(100 + 25, -1)",
                "SELECT 100.0 / ROUND(125, -1)",
                "SELECT -ROUND(125, -1)",
            )
            for src in ("duckdb", "postgres", "mysql", "snowflake", "bigquery", "tsql", "spark"):
                for q in literal_queries:
                    q_duck = sqlglot.transpile(q, read=src, write="duckdb")[0]
                    q_sqlite = sqlglot.transpile(
                        q, read=src, write="sqlite", unsupported_level=ErrorLevel.RAISE
                    )[0]
                    d_val = dcon.execute(q_duck).fetchone()
                    s_val = scon.execute(q_sqlite).fetchone()
                    assert d_val is not None and s_val is not None
                    if d_val[0] is None:
                        self.assertIsNone(s_val[0], f"{src}->sqlite: {q} -> {q_sqlite}")
                    else:
                        self.assertIsNotNone(s_val[0], f"{src}->sqlite: {q} -> {q_sqlite}")
                        self.assertAlmostEqual(
                            float(s_val[0]),
                            float(d_val[0]),
                            places=9,
                            msg=f"{src}->sqlite: {q} -> {q_sqlite}",
                        )

            # 2. Precedence with SQLite || (higher precedence than * in SQLite!)
            q_concat = sqlglot.transpile(
                "SELECT CAST(ROUND(125, -1) AS TEXT) || 'x'",
                read="postgres",
                write="sqlite",
                unsupported_level=ErrorLevel.RAISE,
            )[0]
            self.assertEqual(scon.execute(q_concat).fetchone(), ("130.0x",), q_concat)
            q_concat_raw = sqlglot.transpile(
                "SELECT ROUND(125, -1) || 'x'",
                read="postgres",
                write="sqlite",
                unsupported_level=ErrorLevel.RAISE,
            )[0]
            self.assertEqual(scon.execute(q_concat_raw).fetchone(), ("130.0x",), q_concat_raw)

            # 3. Dynamic scale column n, binary (n - 1), and unary (-n) across DuckDB vs SQLite
            for ddl in (
                "CREATE TABLE t (x DOUBLE, n INT)",
                "INSERT INTO t VALUES "
                "(123.45, -1), (125.0, -1), (-125.0, -1), (123.45, -2), "
                "(123.45, -308), (123.45, -309), (123.45, -400), (0.0, -400), "
                "(123.45, 0), (123.45, 1), (NULL, -1), (NULL, -400), (123.45, NULL)",
            ):
                dcon.execute(ddl)
                scon.execute(ddl)

            for dyn_q in (
                "SELECT x, n, ROUND(x, n) FROM t ORDER BY x, n",
                "SELECT x, n, ROUND(x, n - 1) FROM t ORDER BY x, n",
                "SELECT x, n, ROUND(x, -n) FROM t ORDER BY x, n",
            ):
                q_duck = sqlglot.transpile(dyn_q, read="postgres", write="duckdb")[0]
                q_sqlite = sqlglot.transpile(
                    dyn_q, read="postgres", write="sqlite", unsupported_level=ErrorLevel.RAISE
                )[0]
                # Ensure no SQL comment `--n` is generated for -(-n)
                self.assertNotIn("--", q_sqlite, q_sqlite)
                d_rows = dcon.execute(q_duck).fetchall()
                s_rows = scon.execute(q_sqlite).fetchall()
                self.assertEqual(len(d_rows), len(s_rows), q_sqlite)
                for dr, sr in zip(d_rows, s_rows):
                    if dr[2] is None:
                        self.assertIsNone(sr[2], f"{dyn_q}: {dr} vs {sr}")
                    else:
                        self.assertAlmostEqual(
                            float(sr[2]), float(dr[2]), places=9, msg=f"{dyn_q}: {dr} vs {sr}"
                        )

            # 4. Reverse direction: SQLite negative_decimals_are_zero -> all other dialects
            for target, expected in (
                ("duckdb", "SELECT ROUND(123.45, 0)"),
                ("postgres", "SELECT ROUND(CAST(123.45 AS DECIMAL), 0)"),
                ("mysql", "SELECT ROUND(123.45, 0)"),
                ("snowflake", "SELECT ROUND(123.45, 0)"),
                ("bigquery", "SELECT ROUND(123.45, 0)"),
                ("tsql", "SELECT ROUND(123.45, 0)"),
                ("oracle", "SELECT ROUND(123.45, 0)"),
                ("spark", "SELECT ROUND(123.45, 0)"),
                ("redshift", "SELECT ROUND(123.45, 0)"),
                ("sqlite", "SELECT ROUND(123.45, -1)"),
            ):
                actual = sqlglot.transpile(
                    "SELECT ROUND(123.45, -1)",
                    read="sqlite",
                    write=target,
                    unsupported_level=ErrorLevel.RAISE,
                )[0]
                self.assertEqual(actual, expected, f"sqlite->{target}")

            # Parenthesized (-1) from SQLite -> DuckDB & Postgres folds cleanly to 0
            self.assertEqual(
                sqlglot.transpile("SELECT ROUND(123.45, (-1))", read="sqlite", write="duckdb")[0],
                "SELECT ROUND(123.45, 0)",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT ROUND(123.45, (-1))", read="sqlite", write="postgres")[0],
                "SELECT ROUND(CAST(123.45 AS DECIMAL), 0)",
            )
            # Dynamic SQLite ROUND(x, n) -> Postgres / MySQL / Snowflake / BigQuery / Redshift preserves NULL scale
            for target, expected in (
                ("postgres", "SELECT ROUND(x, CASE WHEN n < 0 THEN 0 ELSE n END)"),
                ("redshift", "SELECT ROUND(x, CASE WHEN n < 0 THEN 0 ELSE n END)"),
                ("mysql", "SELECT ROUND(x, IF(n < 0, 0, n))"),
                ("bigquery", "SELECT ROUND(x, IF(n < 0, 0, n))"),
                ("snowflake", "SELECT ROUND(x, IFF(n < 0, 0, n))"),
            ):
                actual = sqlglot.transpile("SELECT ROUND(x, n)", read="sqlite", write=target)[0]
                self.assertEqual(actual, expected, f"sqlite->{target}")

            # Live parity: SQLite ROUND(123.45, -1) -> MySQL -> DuckDB still equals 123.0
            s_native = scon.execute("SELECT ROUND(123.45, -1)").fetchone()
            rt_via_mysql = sqlglot.transpile(
                sqlglot.transpile("SELECT ROUND(123.45, -1)", read="sqlite", write="mysql")[0],
                read="mysql",
                write="duckdb",
            )[0]
            d_rt = dcon.execute(rt_via_mysql).fetchone()
            assert s_native is not None and d_rt is not None
            self.assertAlmostEqual(float(s_native[0]), float(d_rt[0]), places=9)
        finally:
            dcon.close()
            scon.close()

    def test_round_truncate_mode_copy_false_and_malformed(self) -> None:
        # Default half-away-from-zero modes drop cleanly in SQLite & Postgres with 0 warnings
        for src, sql in (
            ("bigquery", "SELECT ROUND(2.5, 0, 'ROUND_HALF_AWAY_FROM_ZERO')"),
            ("snowflake", "SELECT ROUND(2.5, 0, 'HALF_AWAY_FROM_ZERO')"),
            ("tsql", "SELECT ROUND(2.5, 0, 0)"),
        ):
            self.assertEqual(
                sqlglot.transpile(
                    sql, read=src, write="sqlite", unsupported_level=ErrorLevel.RAISE
                )[0],
                "SELECT ROUND(2.5, 0)",
                f"{src}->sqlite",
            )
            self.assertEqual(
                sqlglot.transpile(
                    sql, read=src, write="postgres", unsupported_level=ErrorLevel.RAISE
                )[0],
                "SELECT ROUND(CAST(2.5 AS DECIMAL), 0)",
                f"{src}->postgres",
            )

        # Custom rounding / truncation modes warn cleanly (never emit crashing 3-arg SQLite ROUND)
        for src, sql in (
            ("bigquery", "SELECT ROUND(2.5, 0, 'ROUND_HALF_EVEN')"),
            ("snowflake", "SELECT ROUND(2.5, 0, 'HALF_TO_EVEN')"),
            ("tsql", "SELECT ROUND(3.7, 0, flag_col)"),
        ):
            for target in ("sqlite", "postgres"):
                with self.assertRaises(UnsupportedError, msg=f"{src}->{target}: {sql}"):
                    sqlglot.transpile(
                        sql, read=src, write=target, unsupported_level=ErrorLevel.RAISE
                    )
            # Under IGNORE, SQLite must still emit valid 2-arg ROUND
            q_sqlite = sqlglot.transpile(
                sql, read=src, write="sqlite", unsupported_level=ErrorLevel.IGNORE
            )[0]
            self.assertNotIn("HALF", q_sqlite)
            self.assertEqual(q_sqlite.count(","), 1, q_sqlite)

        # copy=False non-mutation & .parent preservation
        for src, sql in (
            ("postgres", "SELECT 100 / ROUND(x, -1), ROUND(x, n - 1) FROM t"),
            ("sqlite", "SELECT ROUND(x, -1), ROUND(x, n - 1) FROM t"),
            ("bigquery", "SELECT ROUND(x, 0, 'ROUND_HALF_EVEN') FROM t"),
            ("snowflake", "SELECT ROUND(x, 0, 'HALF_TO_EVEN') FROM t"),
            ("tsql", "SELECT ROUND(x, 0, 0), ROUND(x, 0, flag_col) FROM t"),
        ):
            tree = sqlglot.parse_one(sql, read=src)
            before = repr(tree)
            children = [(node, node.parent) for node in tree.walk() if node is not tree]
            for target in (
                "sqlite",
                "duckdb",
                "postgres",
                "mysql",
                "snowflake",
                "bigquery",
                "tsql",
                "fabric",
            ):
                first = tree.sql(dialect=target, copy=False, unsupported_level=ErrorLevel.IGNORE)
                second = tree.sql(dialect=target, copy=False, unsupported_level=ErrorLevel.IGNORE)
                self.assertEqual(first, second, f"{src}->{target}")
                self.assertEqual(repr(tree), before, f"{src}->{target} mutated repr")
                for node, parent in children:
                    self.assertIs(
                        node.parent, parent, f"{src}->{target} mutated parent of {node!r}"
                    )

        # Malformed ASTs do not crash
        for malformed in (
            exp.Round(),
            exp.Round(decimals=exp.Literal.number(-1)),
            exp.Round(decimals=exp.column("n"), negative_decimals_are_zero=True),
        ):
            for target in (
                "sqlite",
                "duckdb",
                "postgres",
                "mysql",
                "bigquery",
                "snowflake",
                "tsql",
            ):
                self.assertIsInstance(malformed.sql(target), str)

    def test_round_modes_tsql_bigquery_snowflake_and_duckdb(self) -> None:
        con = duckdb.connect(":memory:")
        try:
            # 1. T-SQL ROUND(x, n, non_zero_int) parses as exp.Trunc -> live DuckDB 2.0.1 parity
            for tsql_sql, exp_duck, exp_val in (
                ("SELECT ROUND(3.7, 0, 1)", "SELECT TRUNC(3.7, 0)", 3.0),
                ("SELECT ROUND(3.78, 1, 1)", "SELECT TRUNC(3.78, 1)", 3.7),
                ("SELECT ROUND(-3.7, 0, -1)", "SELECT TRUNC(-3.7, 0)", -3.0),
                ("SELECT ROUND(3.7, 0, (2))", "SELECT TRUNC(3.7, 0)", 3.0),
            ):
                q_duck = sqlglot.transpile(
                    tsql_sql, read="tsql", write="duckdb", unsupported_level=ErrorLevel.RAISE
                )[0]
                self.assertEqual(q_duck, exp_duck, tsql_sql)
                row = con.execute(q_duck).fetchone()
                assert row is not None
                self.assertAlmostEqual(float(row[0]), exp_val, places=9, msg=tsql_sql)

            # T-SQL ROUND(3.7, 0, 1) -> Postgres/MySQL/Snowflake/BigQuery/Oracle/Presto/ClickHouse/T-SQL
            for dst, expected in (
                ("tsql", "SELECT ROUND(3.7, 0, 1)"),
                ("postgres", "SELECT TRUNC(3.7, 0)"),
                ("mysql", "SELECT TRUNCATE(3.7, 0)"),
                ("snowflake", "SELECT TRUNC(3.7, 0)"),
                ("bigquery", "SELECT TRUNC(3.7, 0)"),
                ("oracle", "SELECT TRUNC(3.7, 0)"),
                ("presto", "SELECT TRUNCATE(3.7, 0)"),
                ("clickhouse", "SELECT trunc(3.7, 0)"),
            ):
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT ROUND(3.7, 0, 1)",
                        read="tsql",
                        write=dst,
                        unsupported_level=ErrorLevel.RAISE,
                    )[0],
                    expected,
                    f"tsql->{dst}",
                )

            # 2. Live DuckDB 2.0.1: ROUND_HALF_EVEN (2.5 -> 2) vs ROUND_HALF_AWAY_FROM_ZERO / T-SQL 0 (2.5 -> 3)
            for src, sql_in, exp_duck, exp_val in (
                (
                    "bigquery",
                    "SELECT ROUND(2.5, 0, 'ROUND_HALF_EVEN')",
                    "SELECT ROUND_EVEN(2.5, 0)",
                    2.0,
                ),
                (
                    "snowflake",
                    "SELECT ROUND(2.5, 0, 'HALF_TO_EVEN')",
                    "SELECT ROUND_EVEN(2.5, 0)",
                    2.0,
                ),
                (
                    "snowflake",
                    "SELECT ROUND(2.5, 0, ('half_to_even'))",
                    "SELECT ROUND_EVEN(2.5, 0)",
                    2.0,
                ),
                (
                    "bigquery",
                    "SELECT ROUND(2.5, 0, 'ROUND_HALF_AWAY_FROM_ZERO')",
                    "SELECT ROUND(2.5, 0)",
                    3.0,
                ),
                (
                    "snowflake",
                    "SELECT ROUND(2.5, 0, 'HALF_AWAY_FROM_ZERO')",
                    "SELECT ROUND(2.5, 0)",
                    3.0,
                ),
                ("tsql", "SELECT ROUND(2.5, 0, 0)", "SELECT ROUND(2.5, 0)", 3.0),
                ("tsql", "SELECT ROUND(2.5, 0, (-0))", "SELECT ROUND(2.5, 0)", 3.0),
                (
                    "snowflake",
                    "SELECT ROUND(EXPR => 2.5, ROUNDING_MODE => 'HALF_TO_EVEN')",
                    "SELECT ROUND_EVEN(2.5, 0)",
                    2.0,
                ),
            ):
                q_duck = sqlglot.transpile(
                    sql_in, read=src, write="duckdb", unsupported_level=ErrorLevel.RAISE
                )[0]
                self.assertEqual(q_duck, exp_duck, f"{src}->duckdb: {sql_in}")
                row = con.execute(q_duck).fetchone()
                assert row is not None
                self.assertAlmostEqual(float(row[0]), exp_val, places=9, msg=sql_in)
        finally:
            con.close()

        # 3. BigQuery <-> Snowflake rounding mode translation & T-SQL 0 / 1-arg handling
        for src, sql_in, dst, expected in (
            (
                "snowflake",
                "SELECT ROUND(2.5, 0, 'HALF_TO_EVEN')",
                "bigquery",
                "SELECT ROUND(2.5, 0, 'ROUND_HALF_EVEN')",
            ),
            (
                "snowflake",
                "SELECT ROUND(2.5, 0, 'HALF_AWAY_FROM_ZERO')",
                "bigquery",
                "SELECT ROUND(2.5, 0, 'ROUND_HALF_AWAY_FROM_ZERO')",
            ),
            (
                "bigquery",
                "SELECT ROUND(2.5, 0, 'ROUND_HALF_EVEN')",
                "snowflake",
                "SELECT ROUND(2.5, 0, 'HALF_TO_EVEN')",
            ),
            (
                "bigquery",
                "SELECT ROUND(2.5, 0, 'ROUND_HALF_AWAY_FROM_ZERO')",
                "snowflake",
                "SELECT ROUND(2.5, 0, 'HALF_AWAY_FROM_ZERO')",
            ),
            ("tsql", "SELECT ROUND(2.5, 0, 0)", "bigquery", "SELECT ROUND(2.5, 0)"),
            ("tsql", "SELECT ROUND(2.5, 0, 0)", "snowflake", "SELECT ROUND(2.5, 0)"),
            ("postgres", "SELECT ROUND(3.14)", "tsql", "SELECT ROUND(3.14, 0)"),
            ("postgres", "SELECT ROUND(3.14)", "fabric", "SELECT ROUND(3.14, 0)"),
            ("tsql", "SELECT ROUND(x, 1, 0)", "tsql", "SELECT ROUND(x, 1, 0)"),
            (
                "bigquery",
                "SELECT ROUND(2.5, 0, 'ROUND_HALF_AWAY_FROM_ZERO')",
                "tsql",
                "SELECT ROUND(2.5, 0)",
            ),
            (
                "snowflake",
                "SELECT ROUND(2.5, 0, 'HALF_AWAY_FROM_ZERO')",
                "tsql",
                "SELECT ROUND(2.5, 0)",
            ),
        ):
            self.assertEqual(
                sqlglot.transpile(sql_in, read=src, write=dst, unsupported_level=ErrorLevel.RAISE)[
                    0
                ],
                expected,
                f"{src}->{dst}: {sql_in}",
            )

        # Missing decimals padded to 0 when BigQuery/Snowflake/DuckDB emit a mode / ROUND_EVEN
        mode_no_dec = exp.Round(
            this=exp.Literal.number("2.5"),
            truncate=exp.Literal.string("HALF_TO_EVEN"),
        )
        self.assertEqual(
            mode_no_dec.sql("bigquery", unsupported_level=ErrorLevel.RAISE),
            "ROUND(2.5, 0, 'ROUND_HALF_EVEN')",
        )
        self.assertEqual(
            mode_no_dec.sql("snowflake", unsupported_level=ErrorLevel.RAISE),
            "ROUND(2.5, 0, 'HALF_TO_EVEN')",
        )
        self.assertEqual(
            mode_no_dec.sql("duckdb", unsupported_level=ErrorLevel.RAISE),
            "ROUND_EVEN(2.5, 0)",
        )

        # Unsupported modes warn cleanly (never emit crashing 3-arg SQL)
        for src, sql_in, dst in (
            ("tsql", "SELECT ROUND(x, 0, flag_col)", "duckdb"),
            ("tsql", "SELECT ROUND(x, 0, flag_col)", "bigquery"),
            ("tsql", "SELECT ROUND(x, 0, flag_col)", "snowflake"),
            ("bigquery", "SELECT ROUND(2.5, 0, 'ROUND_HALF_EVEN')", "tsql"),
            ("snowflake", "SELECT ROUND(2.5, 0, 'HALF_TO_EVEN')", "tsql"),
            ("bigquery", "SELECT ROUND(2.5, 0, 'UNKNOWN_MODE')", "duckdb"),
            ("bigquery", "SELECT ROUND(2.5, 0, 'UNKNOWN_MODE')", "snowflake"),
            ("snowflake", "SELECT ROUND(2.5, 0, 'UNKNOWN_MODE')", "bigquery"),
        ):
            with self.assertRaises(UnsupportedError, msg=f"{src}->{dst}: {sql_in}"):
                sqlglot.transpile(sql_in, read=src, write=dst, unsupported_level=ErrorLevel.RAISE)

        # T-SQL >3-arg over-arity falls back to exp.Anonymous without dropping args
        over_arity = sqlglot.parse_one("SELECT ROUND(x, 1, 0, 99)", read="tsql")
        self.assertIsInstance(over_arity.expressions[0], exp.Anonymous)
        self.assertEqual(over_arity.sql("tsql"), "SELECT ROUND(x, 1, 0, 99)")


if __name__ == "__main__":
    unittest.main()
