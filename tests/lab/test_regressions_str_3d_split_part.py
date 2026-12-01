from __future__ import annotations

import unittest

import duckdb

import sqlglot
from sqlglot import ErrorLevel, exp
from sqlglot.errors import UnsupportedError


def _oracle_snowflake_split_part(s: str | None, delim: str | None, idx: int | None) -> str | None:
    if s is None or delim is None or idx is None:
        return None
    if idx == 0:
        idx = 1
    if delim == "":
        return s if idx in (1, -1) else ""
    parts = s.split(delim)
    if idx > 0:
        return parts[idx - 1] if idx <= len(parts) else ""
    pos = len(parts) + idx
    return parts[pos] if pos >= 0 else ""


class TestRegressionsStr3dSplitPart(unittest.TestCase):
    def test_live_duckdb_snowflake_split_part_null_and_empty_delim(self) -> None:
        cases: list[tuple[str | None, str | None, int | None]] = [
            ("a.b.c", ".", 1),
            ("a.b.c", ".", 2),
            ("a.b.c", ".", 3),
            ("a.b.c", ".", 4),
            ("a.b.c", ".", 0),
            ("a.b.c", ".", -1),
            ("a.b.c", ".", -2),
            ("a.b.c", ".", -3),
            ("a.b.c", ".", -4),
            ("abc", ".", 1),
            ("abc", ".", 2),
            ("abc", ".", -1),
            ("abc", "", 1),
            ("abc", "", 0),
            ("abc", "", -1),
            ("abc", "", 2),
            ("abc", "", -2),
            ("", ".", 1),
            ("", "", 1),
            ("", "", 2),
            (None, ".", 1),
            (None, "", 1),
            (None, "", 2),
            ("abc", None, 1),
            ("abc", ".", None),
            ("abc", "", None),
            (None, None, None),
        ]

        con = duckdb.connect(":memory:")
        try:
            con.execute("CREATE TABLE t (id INT, s VARCHAR, d VARCHAR, n INT)")
            con.executemany(
                "INSERT INTO t VALUES (?, ?, ?, ?)",
                [(i, s, d, n) for i, (s, d, n) in enumerate(cases)],
            )

            # 1. Fully dynamic Snowflake SPLIT_PART -> DuckDB
            q_dyn = sqlglot.transpile(
                "SELECT id, SPLIT_PART(s, d, n) FROM t ORDER BY id",
                read="snowflake",
                write="duckdb",
            )[0]
            rows = con.execute(q_dyn).fetchall()
            for (i, got), (s, d, n) in zip(rows, cases):
                self.assertEqual(
                    got,
                    _oracle_snowflake_split_part(s, d, n),
                    f"dynamic case #{i} ({s!r}, {d!r}, {n}): {q_dyn}",
                )

            # 2. Literal NULL + empty delimiter (previously returned '' instead of NULL!)
            for sql_in, expected in (
                ("SELECT SPLIT_PART(NULL, '', 2)", None),
                ("SELECT SPLIT_PART('abc', '', NULL)", None),
                ("SELECT SPLIT_PART(NULL, '', 1)", None),
                ("SELECT SPLIT_PART(NULL, '', 0)", None),
                ("SELECT SPLIT_PART('abc', '', 0)", "abc"),
                ("SELECT SPLIT_PART('abc', '', -1)", "abc"),
                ("SELECT SPLIT_PART('abc', '', 2)", ""),
                ("SELECT SPLIT_PART('a.b.c', '.', 0)", "a"),
            ):
                q = sqlglot.transpile(sql_in, read="snowflake", write="duckdb")[0]
                self.assertEqual(con.execute(q).fetchone(), (expected,), f"{sql_in} -> {q}")
        finally:
            con.close()

    def test_postgres_redshift_and_bigquery_split_part(self) -> None:
        # 1. Postgres: Snowflake part_index_zero_as_one maps 0 -> 1, keeps non-zero literals clean
        self.assertEqual(
            sqlglot.transpile("SELECT SPLIT_PART(s, '.', 0)", read="snowflake", write="postgres")[
                0
            ],
            "SELECT SPLIT_PART(s, '.', 1)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT SPLIT_PART(s, '.', n)", read="snowflake", write="postgres")[
                0
            ],
            "SELECT SPLIT_PART(s, '.', CASE WHEN n = 0 THEN 1 ELSE n END)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT SPLIT_PART(s, '.', 2)", read="snowflake", write="postgres")[
                0
            ],
            "SELECT SPLIT_PART(s, '.', 2)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT SPLIT_PART(s, '.', -1)", read="snowflake", write="postgres")[
                0
            ],
            "SELECT SPLIT_PART(s, '.', -1)",
        )
        # DuckDB SPLIT_PART(..., 0) returns '' (avoiding Postgres 'field position must not be zero' crash)
        self.assertEqual(
            sqlglot.transpile("SELECT SPLIT_PART(s, '.', 0)", read="duckdb", write="postgres")[0],
            "SELECT CASE WHEN s IS NULL THEN NULL ELSE '' END",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT SPLIT_PART('a.b', '.', 0)", read="duckdb", write="postgres")[
                0
            ],
            "SELECT ''",
        )
        # Native Postgres round-trip stays clean
        self.assertEqual(
            sqlglot.transpile("SELECT SPLIT_PART(s, '.', n)", read="postgres", write="postgres")[0],
            "SELECT SPLIT_PART(s, '.', n)",
        )

        # 2. Redshift: warns on literal negative part_index; maps Snowflake 0 -> 1; guards DuckDB 0
        with self.assertRaises(UnsupportedError):
            sqlglot.transpile(
                "SELECT SPLIT_PART(s, '.', -1)",
                read="postgres",
                write="redshift",
                unsupported_level=ErrorLevel.RAISE,
            )
        with self.assertRaises(UnsupportedError):
            sqlglot.transpile(
                "SELECT SPLIT_PART(s, '.', (-2))",
                read="snowflake",
                write="redshift",
                unsupported_level=ErrorLevel.RAISE,
            )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT SPLIT_PART(s, '.', 0)",
                read="snowflake",
                write="redshift",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT SPLIT_PART(s, '.', 1)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT SPLIT_PART(s, '.', 0)",
                read="duckdb",
                write="redshift",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT CASE WHEN s IS NULL THEN NULL ELSE '' END",
        )

        # 3. BigQuery: SPLIT + SAFE_OFFSET + ARRAY_REVERSE + COALESCE + NULL / empty-delim guards
        self.assertEqual(
            sqlglot.transpile(
                "SELECT SPLIT_PART('a.b.c', '.', 2)", read="postgres", write="bigquery"
            )[0],
            "SELECT COALESCE(SPLIT('a.b.c', '.')[SAFE_OFFSET(1)], '')",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT SPLIT_PART(s, '.', 2)", read="postgres", write="bigquery")[0],
            "SELECT CASE WHEN s IS NULL THEN NULL ELSE COALESCE(SPLIT(s, '.')[SAFE_OFFSET(1)], '') END",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT SPLIT_PART(s, '.', -1)", read="postgres", write="bigquery")[
                0
            ],
            "SELECT CASE WHEN s IS NULL THEN NULL ELSE COALESCE(ARRAY_REVERSE(SPLIT(s, '.'))[SAFE_OFFSET(0)], '') END",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT SPLIT_PART(s, '.', 0)", read="duckdb", write="bigquery")[0],
            "SELECT CASE WHEN s IS NULL THEN NULL ELSE '' END",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT SPLIT_PART(s, '.', 0)", read="snowflake", write="bigquery")[
                0
            ],
            "SELECT CASE WHEN s IS NULL THEN NULL ELSE COALESCE(SPLIT(s, '.')[SAFE_OFFSET(0)], '') END",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT SPLIT_PART('abc', '', 0)", read="snowflake", write="bigquery"
            )[0],
            "SELECT 'abc'",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT SPLIT_PART('abc', '', 2)", read="snowflake", write="bigquery"
            )[0],
            "SELECT ''",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT SPLIT_PART(NULL, '', 2)", read="snowflake", write="bigquery")[
                0
            ],
            "SELECT CASE WHEN NULL IS NULL THEN NULL ELSE '' END",
        )
        # Dynamic index + compound arithmetic negation precedence
        self.assertEqual(
            sqlglot.transpile(
                "SELECT SPLIT_PART(s, '.', a + b)", read="postgres", write="bigquery"
            )[0],
            "SELECT CASE WHEN s IS NULL OR (a + b) IS NULL THEN NULL WHEN (a + b) = 0 THEN '' WHEN (a + b) > 0 THEN COALESCE(SPLIT(s, '.')[SAFE_OFFSET((a + b) - 1)], '') ELSE COALESCE(ARRAY_REVERSE(SPLIT(s, '.'))[SAFE_OFFSET(-(a + b) - 1)], '') END",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT SPLIT_PART(s, d, n)", read="snowflake", write="bigquery")[0],
            "SELECT CASE WHEN s IS NULL OR d IS NULL OR n IS NULL THEN NULL WHEN d = '' THEN CASE WHEN IF(n = 0, 1, n) = 1 OR IF(n = 0, 1, n) = -1 THEN s ELSE '' END WHEN IF(n = 0, 1, n) > 0 THEN COALESCE(SPLIT(s, d)[SAFE_OFFSET(IF(n = 0, 1, n) - 1)], '') ELSE COALESCE(ARRAY_REVERSE(SPLIT(s, d))[SAFE_OFFSET(-IF(n = 0, 1, n) - 1)], '') END",
        )

    def test_copy_false_non_mutation_and_malformed_ast(self) -> None:
        queries = (
            ("snowflake", "SELECT SPLIT_PART(s, d, n), SPLIT_PART(s) FROM t"),
            (
                "postgres",
                "SELECT SPLIT_PART(s, '.', 2), SPLIT_PART(s, '.', -1), SPLIT_PART(s, d, n) FROM t",
            ),
        )
        for src, sql in queries:
            tree = sqlglot.parse_one(sql, read=src)
            before = repr(tree)
            children = [(node, node.parent) for node in tree.walk() if node is not tree]
            for target in ("duckdb", "snowflake", "postgres", "redshift", "bigquery"):
                first = tree.sql(dialect=target, copy=False, unsupported_level=ErrorLevel.IGNORE)
                second = tree.sql(dialect=target, copy=False, unsupported_level=ErrorLevel.IGNORE)
                self.assertEqual(first, second, f"{src}->{target}")
                self.assertEqual(repr(tree), before, f"{src}->{target} mutated repr")
                for node, parent in children:
                    self.assertIs(
                        node.parent, parent, f"{src}->{target} mutated parent of {node!r}"
                    )

        # Malformed SplitPart (missing args or this=None) does not crash
        for malformed in (exp.SplitPart(), exp.SplitPart(this=exp.column("s"))):
            for target in ("duckdb", "snowflake", "postgres", "redshift", "bigquery"):
                self.assertIsInstance(malformed.sql(target), str)


if __name__ == "__main__":
    unittest.main()
