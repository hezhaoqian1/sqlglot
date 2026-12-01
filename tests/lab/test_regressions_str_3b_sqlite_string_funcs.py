from __future__ import annotations

import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestRegressionsStr3bSQLiteStringFuncs(unittest.TestCase):
    def test_live_sqlite_vs_duckdb_left_and_right(self) -> None:
        cases: list[tuple[str | None, int | None]] = [
            ("abcdef", 2),
            ("abcdef", 0),
            ("abcdef", 6),
            ("abcdef", 10),
            ("abcdef", -2),
            ("abcdef", -6),
            ("abcdef", -10),
            ("", 2),
            ("", 0),
            ("", -2),
            ("你好世界", 2),
            ("你好世界", -1),
            ("🎉ab", 1),
            ("🎉ab", -1),
            (None, 2),
            (None, 0),
            (None, -2),
            ("abcdef", None),
            (None, None),
        ]

        con_s = sqlite3.connect(":memory:")
        con_d = duckdb.connect(":memory:")
        try:
            ddl = "CREATE TABLE t (id INT, grp INT, s VARCHAR, n INT)"
            con_s.execute(ddl)
            con_d.execute(ddl)
            rows_in = [(i, i % 3, s, n) for i, (s, n) in enumerate(cases)]
            con_s.executemany("INSERT INTO t VALUES (?, ?, ?, ?)", rows_in)
            con_d.executemany("INSERT INTO t VALUES (?, ?, ?, ?)", rows_in)

            # 1. Dynamic columns: Postgres/DuckDB semantics (negative n drops from opposite end)
            for src in ("postgres", "duckdb"):
                for fn in ("LEFT", "RIGHT"):
                    sql_in = f"SELECT id, {fn}(s, n) FROM t ORDER BY id"
                    q_s = sqlglot.transpile(sql_in, read=src, write="sqlite")[0]
                    q_d = sqlglot.transpile(sql_in, read=src, write="duckdb")[0]
                    self.assertEqual(
                        con_s.execute(q_s).fetchall(),
                        con_d.execute(q_d).fetchall(),
                        f"{src} {fn} dynamic mismatch: sqlite={q_s}",
                    )

            # 2. Dynamic columns: MySQL/Snowflake/Spark semantics (negative n returns '')
            for src in ("mysql", "snowflake", "spark"):
                for fn in ("LEFT", "RIGHT"):
                    sql_in = f"SELECT id, {fn}(s, n) FROM t ORDER BY id"
                    q_s = sqlglot.transpile(sql_in, read=src, write="sqlite")[0]
                    q_d = sqlglot.transpile(sql_in, read=src, write="duckdb")[0]
                    self.assertEqual(
                        con_s.execute(q_s).fetchall(),
                        con_d.execute(q_d).fetchall(),
                        f"{src} {fn} dynamic mismatch: sqlite={q_s}",
                    )

            # 3. Literal length fast paths (positive, 0, negative, parenthesized)
            for src in ("postgres", "mysql"):
                for fn in ("LEFT", "RIGHT"):
                    for n_lit in ("2", "0", "10", "-2", "(-2)", "-(2)", "-10"):
                        sql_in = f"SELECT id, {fn}(s, {n_lit}) FROM t ORDER BY id"
                        q_s = sqlglot.transpile(sql_in, read=src, write="sqlite")[0]
                        q_d = sqlglot.transpile(sql_in, read=src, write="duckdb")[0]
                        self.assertEqual(
                            con_s.execute(q_s).fetchall(),
                            con_d.execute(q_d).fetchall(),
                            f"{src} {fn} literal n={n_lit}: sqlite={q_s}",
                        )

            # 4. Compound expressions (operator precedence for -n and 1 - n) + GROUP BY scalar MAX
            for src in ("postgres", "mysql"):
                for sql_in in (
                    "SELECT id, LEFT(s, n + 1), RIGHT(s, n + 1), RIGHT(s, -n) FROM t ORDER BY id",
                    "SELECT grp, MAX(LEFT(s, -2)), MIN(RIGHT(s, 2)) FROM t GROUP BY grp ORDER BY grp",
                ):
                    q_s = sqlglot.transpile(sql_in, read=src, write="sqlite")[0]
                    q_d = sqlglot.transpile(sql_in, read=src, write="duckdb")[0]
                    self.assertEqual(
                        con_s.execute(q_s).fetchall(),
                        con_d.execute(q_d).fetchall(),
                        f"{src} compound/agg: sqlite={q_s}",
                    )
        finally:
            con_s.close()
            con_d.close()

    def test_live_sqlite_vs_duckdb_repeat_and_space(self) -> None:
        cases: list[tuple[str | None, int | None]] = [
            ("ab", 3),
            ("ab", 1),
            ("ab", 0),
            ("ab", -2),
            ("", 3),
            ("", 0),
            ("0", 3),
            ("00", 3),
            ("000", 2),
            ("a'b", 2),
            ("你好", 3),
            ("🎉", 2),
            (None, 3),
            (None, 0),
            (None, -2),
            ("ab", None),
            (None, None),
        ]

        con_s = sqlite3.connect(":memory:")
        con_d = duckdb.connect(":memory:")
        try:
            ddl = "CREATE TABLE t (id INT, s VARCHAR, n INT)"
            con_s.execute(ddl)
            con_d.execute(ddl)
            rows_in = [(i, s, n) for i, (s, n) in enumerate(cases)]
            con_s.executemany("INSERT INTO t VALUES (?, ?, ?)", rows_in)
            con_d.executemany("INSERT INTO t VALUES (?, ?, ?)", rows_in)

            # 1. Dynamic REPEAT / T-SQL REPLICATE / SPACE
            for src, expr_sql in (
                ("postgres", "REPEAT(s, n)"),
                ("mysql", "REPEAT(s, n)"),
                ("tsql", "REPLICATE(s, n)"),
                ("mysql", "SPACE(n)"),
                ("tsql", "SPACE(n)"),
                ("spark", "SPACE(n)"),
            ):
                sql_in = f"SELECT id, {expr_sql} FROM t ORDER BY id"
                q_s = sqlglot.transpile(sql_in, read=src, write="sqlite")[0]
                q_d = sqlglot.transpile(sql_in, read=src, write="duckdb")[0]
                self.assertEqual(
                    con_s.execute(q_s).fetchall(),
                    con_d.execute(q_d).fetchall(),
                    f"{src} {expr_sql}: sqlite={q_s}",
                )

            # 2. Literal counts (positive, 0, negative, parenthesized)
            for n_lit in ("3", "0", "-2", "(-2)", "-(2)"):
                for sql_in in (
                    f"SELECT id, REPEAT(s, {n_lit}) FROM t ORDER BY id",
                    f"SELECT REPEAT('ab', {n_lit})",
                    f"SELECT SPACE({n_lit})",
                ):
                    q_s = sqlglot.transpile(sql_in, read="mysql", write="sqlite")[0]
                    q_d = sqlglot.transpile(sql_in, read="mysql", write="duckdb")[0]
                    self.assertEqual(
                        con_s.execute(q_s).fetchall(),
                        con_d.execute(q_d).fetchall(),
                        f"literal {sql_in}: sqlite={q_s}",
                    )
        finally:
            con_s.close()
            con_d.close()

    def test_live_sqlite_vs_duckdb_lpad_and_rpad(self) -> None:
        # Rows with non-empty fill (DuckDB raises on empty fill; empty fill is verified separately)
        cases: list[tuple[str | None, int | None, str | None]] = [
            ("42", 5, "0"),
            ("42", 5, " "),
            ("42", 5, "ab"),
            ("42", 6, "xyz"),
            ("42", 2, "0"),
            ("12345", 3, "0"),
            ("12345", 3, "ab"),
            ("12345", 0, "0"),
            ("12345", -2, "0"),
            ("", 3, "ab"),
            ("", 3, "0"),
            ("", 0, "ab"),
            ("42", 5, "00"),
            ("42", 5, "'"),
            ("你好", 4, "啊"),
            ("你好", 5, "啊哈"),
            ("🎉", 3, "🎉"),
            (None, 5, "0"),
            ("42", None, "0"),
            ("42", 5, None),
            (None, 0, "0"),
            ("42", 0, None),
            (None, None, None),
        ]

        con_s = sqlite3.connect(":memory:")
        con_d = duckdb.connect(":memory:")
        try:
            ddl = "CREATE TABLE t (id INT, s VARCHAR, n INT, p VARCHAR)"
            con_s.execute(ddl)
            con_d.execute(ddl)
            rows_in = [(i, s, n, p) for i, (s, n, p) in enumerate(cases)]
            con_s.executemany("INSERT INTO t VALUES (?, ?, ?, ?)", rows_in)
            con_d.executemany("INSERT INTO t VALUES (?, ?, ?, ?)", rows_in)

            # 1. Fully dynamic LPAD / RPAD + 2-arg default space fill
            for src in ("postgres", "snowflake", "spark"):
                for fn in ("LPAD", "RPAD"):
                    for expr_sql in (
                        f"{fn}(s, n, p)",
                        f"{fn}(s, n)",
                        f"{fn}(s, 5, '0')",
                        f"{fn}(s, 5, 'ab')",
                        f"{fn}(s, 5)",
                        f"{fn}(s, 0, '0')",
                        f"{fn}(s, -2, '0')",
                        f"{fn}(s, 0, p)",
                    ):
                        sql_in = f"SELECT id, {expr_sql} FROM t ORDER BY id"
                        q_s = sqlglot.transpile(sql_in, read=src, write="sqlite")[0]
                        q_d = sqlglot.transpile(sql_in, read=src, write="duckdb")[0]
                        self.assertEqual(
                            con_s.execute(q_s).fetchall(),
                            con_d.execute(q_d).fetchall(),
                            f"{src} {expr_sql}: sqlite={q_s}",
                        )

            # 2. Empty fill_pattern='' (Postgres/Snowflake/Spark semantics: truncate if len<=LENGTH, else return s)
            con_s.execute("CREATE TABLE t_empty (id INT, s VARCHAR, n INT, p VARCHAR)")
            con_s.executemany(
                "INSERT INTO t_empty VALUES (?, ?, ?, ?)",
                [
                    (0, "42", 5, ""),
                    (1, "12345", 3, ""),
                    (2, "12345", 0, ""),
                    (3, "", 3, ""),
                    (4, None, 5, ""),
                ],
            )
            for fn in ("LPAD", "RPAD"):
                for expr_sql in (f"{fn}(s, n, p)", f"{fn}(s, 5, '')"):
                    q_s = sqlglot.transpile(
                        f"SELECT id, {expr_sql} FROM t_empty ORDER BY id",
                        read="postgres",
                        write="sqlite",
                    )[0]
                    rows = con_s.execute(q_s).fetchall()
                    if expr_sql.endswith("p)"):
                        self.assertEqual(rows, [(0, "42"), (1, "123"), (2, ""), (3, ""), (4, None)])
                    else:
                        self.assertEqual(
                            rows, [(0, "42"), (1, "12345"), (2, "12345"), (3, ""), (4, None)]
                        )

            # 3. Binary arithmetic operand inside || must stay parenthesized (in SQLite || binds tighter than +)
            con_s.execute("CREATE TABLE t_num (a INT, b INT)")
            con_s.execute("INSERT INTO t_num VALUES (1, 2), (40, 2)")
            for fn, expected in (
                ("LPAD", [("00003",), ("00042",)]),
                ("RPAD", [("30000",), ("42000",)]),
            ):
                q_num = sqlglot.transpile(
                    f"SELECT {fn}(a + b, 5, '0') FROM t_num", read="mysql", write="sqlite"
                )[0]
                self.assertIn("(a + b)", q_num)
                self.assertEqual(con_s.execute(q_num).fetchall(), expected)
        finally:
            con_s.close()
            con_d.close()

    def test_copy_false_non_mutation_and_malformed_ast(self) -> None:
        queries = (
            (
                "postgres",
                "SELECT LEFT(s, n), RIGHT(s, n), REPEAT(s, n), SPACE(n), LPAD(s, n, p), RPAD(s, n) FROM t",
            ),
            ("mysql", "SELECT LEFT(s, n), RIGHT(s, n), LEFT(s, -2), RIGHT(s, -2) FROM t"),
        )
        for src, sql in queries:
            tree = sqlglot.parse_one(sql, read=src)
            before = repr(tree)
            children = [(node, node.parent) for node in tree.walk() if node is not tree]
            for target in ("sqlite", "duckdb", "postgres"):
                first = tree.sql(dialect=target, copy=False)
                second = tree.sql(dialect=target, copy=False)
                self.assertEqual(first, second, f"{src}->{target}")
                self.assertEqual(repr(tree), before, f"{src}->{target} mutated repr")
                for node, parent in children:
                    self.assertIs(
                        node.parent, parent, f"{src}->{target} mutated parent of {node!r}"
                    )

        # DuckDB binary LEFT/RIGHT under copy=False
        bin_tree = sqlglot.parse_one(
            "SELECT LEFT(CAST(x AS BLOB), n), RIGHT(CAST(x AS BLOB), n) FROM t", read="mysql"
        )
        bin_before = repr(bin_tree)
        bin_children = [(node, node.parent) for node in bin_tree.walk() if node is not bin_tree]
        self.assertEqual(bin_tree.sql("duckdb", copy=False), bin_tree.sql("duckdb", copy=False))
        self.assertEqual(repr(bin_tree), bin_before)
        for node, parent in bin_children:
            self.assertIs(node.parent, parent)

        # Malformed ASTs do not crash
        for malformed, expected_sqlite in (
            (exp.Left(this=exp.column("s"), negative_length_returns_empty=True), "LEFT(s)"),
            (exp.Right(this=exp.column("s"), negative_length_returns_empty=True), "RIGHT(s)"),
            (exp.Repeat(this=exp.column("s")), "REPEAT(s)"),
            (exp.Space(), "SPACE()"),
            (exp.Pad(this=exp.column("s"), is_left=True), "PAD(s)"),
        ):
            self.assertEqual(malformed.sql("sqlite"), expected_sqlite)
        self.assertEqual(
            exp.Left(this=exp.column("s"), negative_length_returns_empty=True).sql("duckdb"),
            "LEFT(s)",
        )
        self.assertEqual(
            exp.Left(this=exp.column("s"), negative_length_returns_empty=True).sql("postgres"),
            "LEFT(s)",
        )


if __name__ == "__main__":
    unittest.main()
