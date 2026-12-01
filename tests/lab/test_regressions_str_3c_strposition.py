from __future__ import annotations

import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import ErrorLevel, exp
from sqlglot.errors import UnsupportedError
from sqlglot.optimizer.annotate_types import annotate_types


def _oracle_charindex(needle: str | None, haystack: str | None, pos: int | None) -> int | None:
    if needle is None or haystack is None or pos is None:
        return None
    start = max(1, pos)
    if needle == "":
        return 0 if start > len(haystack) + 1 else start
    idx = haystack.find(needle, start - 1)
    return 0 if idx < 0 else idx + 1


class TestRegressionsStr3cStrPosition(unittest.TestCase):
    def test_live_duckdb_and_sqlite_charindex_clamp_position(self) -> None:
        cases: list[tuple[str | None, str | None, int | None]] = [
            ("a", "banana", -5),
            ("a", "banana", -1),
            ("a", "banana", 0),
            ("a", "banana", 1),
            ("a", "banana", 2),
            ("a", "banana", 3),
            ("a", "banana", 6),
            ("a", "banana", 10),
            ("z", "banana", -5),
            ("z", "banana", 0),
            ("z", "banana", 3),
            ("na", "banana", -2),
            ("na", "banana", 0),
            ("na", "banana", 4),
            ("a", None, -5),
            (None, "banana", -5),
            ("a", "banana", None),
            (None, None, None),
        ]

        con_d = duckdb.connect(":memory:")
        con_s = sqlite3.connect(":memory:")
        try:
            ddl = "CREATE TABLE t (id INT, needle VARCHAR, haystack VARCHAR, pos INT)"
            con_d.execute(ddl)
            con_s.execute(ddl)
            rows = [(i, n, h, p) for i, (n, h, p) in enumerate(cases)]
            con_d.executemany("INSERT INTO t VALUES (?, ?, ?, ?)", rows)
            con_s.executemany("INSERT INTO t VALUES (?, ?, ?, ?)", rows)

            # 1. Dynamic columns from T-SQL CHARINDEX and Snowflake CHARINDEX / POSITION
            for src, expr_sql in (
                ("tsql", "CHARINDEX(needle, haystack, pos)"),
                ("snowflake", "CHARINDEX(needle, haystack, pos)"),
                ("snowflake", "POSITION(needle, haystack, pos)"),
            ):
                sql_in = f"SELECT id, {expr_sql} FROM t ORDER BY id"
                for target, con in (("duckdb", con_d), ("sqlite", con_s)):
                    q = sqlglot.transpile(sql_in, read=src, write=target)[0]
                    got_rows = con.execute(q).fetchall()
                    for (i, got), (n, h, p) in zip(got_rows, cases):
                        self.assertEqual(
                            got,
                            _oracle_charindex(n, h, p),
                            f"{src}->{target} dynamic case #{i} ({n!r},{h!r},{p}): {q}",
                        )

            # 2. Literal positions (negative, parenthesized negative, zero, positive)
            for src in ("tsql", "snowflake"):
                for pos_sql, pos_val in (
                    ("-5", -5),
                    ("(-5)", -5),
                    ("-(5)", -5),
                    ("0", 0),
                    ("1", 1),
                    ("3", 3),
                    ("10", 10),
                ):
                    sql_in = f"SELECT CHARINDEX('a', 'banana', {pos_sql})"
                    expected = _oracle_charindex("a", "banana", pos_val)
                    for target, con in (("duckdb", con_d), ("sqlite", con_s)):
                        q = sqlglot.transpile(sql_in, read=src, write=target)[0]
                        self.assertEqual(
                            con.execute(q).fetchone(),
                            (expected,),
                            f"{src}->{target} literal pos={pos_sql}: {q}",
                        )
        finally:
            con_d.close()
            con_s.close()

    def test_cross_dialect_clamp_position_and_position_occurrence_warning(self) -> None:
        # 1. Postgres / Redshift / Materialize / RisingWave POSITION must warn on occurrence!
        for src, sql_in in (
            ("oracle", "SELECT INSTR('ababa', 'a', 1, 2)"),
            ("bigquery", "SELECT INSTR('ababa', 'a', 1, 2)"),
            ("presto", "SELECT STRPOS('ababa', 'a', 2)"),
            ("trino", "SELECT STRPOS('ababa', 'a', 2)"),
        ):
            for target in ("postgres", "redshift", "materialize", "risingwave"):
                with self.assertRaises(UnsupportedError, msg=f"{src}->{target}: {sql_in}"):
                    sqlglot.transpile(
                        sql_in, read=src, write=target, unsupported_level=ErrorLevel.RAISE
                    )

        # 2. T-SQL / Snowflake CHARINDEX with pos <= 0 or dynamic pos clamps in non-clamping targets,
        #    stays clean in snowflake/tsql, and skips clamping for positive int literals (> 0).
        for src in ("tsql", "snowflake"):
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT CHARINDEX('a', 'banana', -5)", read=src, write="postgres"
                )[0],
                "SELECT CASE WHEN POSITION('a' IN SUBSTRING('banana' FROM CASE WHEN -5 <= 0 THEN 1 ELSE -5 END)) = 0 THEN 0 ELSE POSITION('a' IN SUBSTRING('banana' FROM CASE WHEN -5 <= 0 THEN 1 ELSE -5 END)) + CASE WHEN -5 <= 0 THEN 1 ELSE -5 END - 1 END",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT CHARINDEX('a', 'banana', p)", read=src, write="mysql")[0],
                "SELECT LOCATE('a', 'banana', IF(p <= 0, 1, p))",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT CHARINDEX('a', 'banana', -5)", read=src, write="oracle")[
                    0
                ],
                "SELECT INSTR('banana', 'a', CASE WHEN -5 <= 0 THEN 1 ELSE -5 END)",
            )
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT CHARINDEX('a', 'banana', -5)", read=src, write="bigquery"
                )[0],
                "SELECT INSTR('banana', 'a', IF(-5 <= 0, 1, -5))",
            )
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT CHARINDEX('a', 'banana', -5)", read=src, write="snowflake"
                )[0],
                "SELECT CHARINDEX('a', 'banana', -5)",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT CHARINDEX('a', 'banana', -5)", read=src, write="tsql")[0],
                "SELECT CHARINDEX('a', 'banana', -5)",
            )
            # Positive int literal skips clamping
            self.assertEqual(
                sqlglot.transpile("SELECT CHARINDEX('a', 'banana', 3)", read=src, write="spark")[0],
                "SELECT LOCATE('a', 'banana', 3)",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT CHARINDEX('a', 'banana', (3))", read=src, write="mysql")[
                    0
                ],
                "SELECT LOCATE('a', 'banana', (3))",
            )

        # 3. Non-positive literal position without clamp_position warns on transpile_position targets
        for src, sql_in in (
            ("oracle", "SELECT INSTR('banana', 'a', -1)"),
            ("bigquery", "SELECT INSTR('banana', 'a', -1)"),
            ("mysql", "SELECT LOCATE('a', 'banana', 0)"),
        ):
            for target in ("duckdb", "sqlite", "postgres", "presto"):
                with self.assertRaises(UnsupportedError, msg=f"{src}->{target}: {sql_in}"):
                    sqlglot.transpile(
                        sql_in, read=src, write=target, unsupported_level=ErrorLevel.RAISE
                    )
        # Native reverse-INSTR dialects stay warning-free
        for target in ("oracle", "bigquery", "exasol", "teradata"):
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT INSTR('banana', 'a', -1)",
                    read="oracle",
                    write=target,
                    unsupported_level=ErrorLevel.RAISE,
                )[0],
                "SELECT INSTR('banana', 'a', -1)",
            )

        # 4. DuckDB binary STRPOS warns on occurrence and on non-positive position without clamp_position
        bin_schema = {"t": {"haystack": "BINARY", "needle": "BINARY"}}
        for src, sql_in in (
            ("oracle", "SELECT INSTR(t.haystack, t.needle, 1, 2) FROM t"),
            ("oracle", "SELECT INSTR(t.haystack, t.needle, -1) FROM t"),
            ("bigquery", "SELECT INSTR(t.haystack, t.needle, -1) FROM t"),
            ("mysql", "SELECT LOCATE(t.needle, t.haystack, 0) FROM t"),
        ):
            bin_expr = annotate_types(
                sqlglot.parse_one(sql_in, read=src),
                schema=bin_schema,
                dialect=src,
            )
            with self.assertRaises(UnsupportedError, msg=f"{src} binary: {sql_in}"):
                bin_expr.sql("duckdb", unsupported_level=ErrorLevel.RAISE)

        # Binary CHARINDEX with clamp_position clamps -1 and skips redundant clamp on positive literal 3
        con_bin = duckdb.connect(":memory:")
        try:
            con_bin.execute("CREATE TABLE t (haystack BLOB, needle BLOB)")
            con_bin.execute(r"INSERT INTO t VALUES ('\x01\x02\x03\x02'::BLOB, '\x02'::BLOB)")
            for src in ("tsql", "snowflake"):
                for pos_lit, expected in (("-1", 2), ("0", 2), ("3", 4)):
                    e = annotate_types(
                        sqlglot.parse_one(
                            f"SELECT CHARINDEX(t.needle, t.haystack, {pos_lit}) FROM t", read=src
                        ),
                        schema=bin_schema,
                        dialect=src,
                    )
                    q = e.sql("duckdb", unsupported_level=ErrorLevel.RAISE)
                    if pos_lit == "3":
                        self.assertNotIn("<= 0", q)
                    self.assertEqual(con_bin.execute(q).fetchone(), (expected,), f"{src} {pos_lit}")
        finally:
            con_bin.close()

    def test_copy_false_non_mutation_and_malformed_ast(self) -> None:
        cases = (
            ("tsql", "SELECT CHARINDEX(needle, haystack, pos) FROM t"),
            ("snowflake", "SELECT CHARINDEX(needle, haystack, -1) FROM t"),
            ("oracle", "SELECT INSTR(haystack, needle, pos, occ) FROM t"),
            ("presto", "SELECT STRPOS(haystack, needle, occ) FROM t"),
        )
        for src, sql in cases:
            tree = sqlglot.parse_one(sql, read=src)
            before = repr(tree)
            children = [(node, node.parent) for node in tree.walk() if node is not tree]
            for target in (
                "duckdb",
                "sqlite",
                "postgres",
                "presto",
                "snowflake",
                "tsql",
                "mysql",
                "bigquery",
                "oracle",
            ):
                first = tree.sql(dialect=target, copy=False, unsupported_level=ErrorLevel.IGNORE)
                second = tree.sql(dialect=target, copy=False, unsupported_level=ErrorLevel.IGNORE)
                self.assertEqual(first, second, f"{src}->{target}")
                self.assertEqual(repr(tree), before, f"{src}->{target} mutated repr")
                for node, parent in children:
                    self.assertIs(
                        node.parent, parent, f"{src}->{target} mutated parent of {node!r}"
                    )

        # DuckDB binary StrPosition copy=False non-mutation
        bin_tree = annotate_types(
            sqlglot.parse_one(
                "SELECT CHARINDEX(t.needle, t.haystack, t.start_pos) FROM t", read="snowflake"
            ),
            schema={"t": {"needle": "BINARY", "haystack": "BINARY", "start_pos": "BIGINT"}},
            dialect="snowflake",
        )
        bin_before = repr(bin_tree)
        bin_children = [(node, node.parent) for node in bin_tree.walk() if node is not bin_tree]
        self.assertEqual(bin_tree.sql("duckdb", copy=False), bin_tree.sql("duckdb", copy=False))
        self.assertEqual(repr(bin_tree), bin_before)
        for node, parent in bin_children:
            self.assertIs(node.parent, parent)

        # Malformed StrPosition (missing substr or this) does not crash
        malformed = exp.StrPosition(this=exp.column("s"))
        for target in ("duckdb", "sqlite", "postgres", "snowflake", "tsql", "mysql", "oracle"):
            self.assertEqual(malformed.sql(target), "STR_POSITION(s)")


if __name__ == "__main__":
    unittest.main()
