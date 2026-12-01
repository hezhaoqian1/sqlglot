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
            ("tsql", "SELECT ROUND(3.7, 0, 1)"),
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
        ):
            tree = sqlglot.parse_one(sql, read=src)
            before = repr(tree)
            children = [(node, node.parent) for node in tree.walk() if node is not tree]
            for target in ("sqlite", "duckdb", "postgres", "mysql", "snowflake", "bigquery"):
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
            for target in ("sqlite", "duckdb", "postgres", "mysql"):
                self.assertIsInstance(malformed.sql(target), str)


if __name__ == "__main__":
    unittest.main()
