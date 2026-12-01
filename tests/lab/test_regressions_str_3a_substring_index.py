import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel, UnsupportedError


def _oracle_substring_index(s: str | None, d: str | None, c: int | None) -> str | None:
    if s is None or d is None or c is None:
        return None
    if c == 0 or d == "":
        return ""
    parts = s.split(d)
    return d.join(parts[:c]) if c > 0 else d.join(parts[c:])


class TestRegressionsStr3aSubstringIndex(unittest.TestCase):
    def test_duckdb_substring_index_live_parity(self) -> None:
        con = duckdb.connect()
        try:
            con.execute("CREATE TABLE t (id INT, s VARCHAR, d VARCHAR, c INT)")
            cases: list[tuple[str | None, str | None, int | None]] = [
                ("a.b.c.d", ".", 2),
                ("a.b.c.d", ".", 1),
                ("a.b.c.d", ".", 10),
                ("a.b.c.d", ".", 0),
                ("a.b.c.d", ".", -1),
                ("a.b.c.d", ".", -2),
                ("a.b.c.d", ".", -10),
                ("abc", ".", 1),
                ("abc", ".", -1),
                ("a..b", ".", 2),
                ("a..b", ".", -2),
                (".a.b", ".", 1),
                ("a.b.", ".", -1),
                ("", ".", 1),
                ("", ".", -1),
                ("a.b", "", 1),
                ("a.b", "", -1),
                ("a--b--c--d", "--", 2),
                ("a--b--c--d", "--", -2),
                (None, ".", 1),
                ("a.b", None, 1),
                ("a.b", ".", None),
            ]
            for i, (s, d, c) in enumerate(cases, 1):
                con.execute("INSERT INTO t VALUES (?, ?, ?, ?)", [i, s, d, c])

            # 1. Fully dynamic columns (tests LIST_REDUCE avoiding DuckDB ARRAY_TO_STRING constant-arg Binder Error!)
            for src in ("mysql", "spark", "hive", "clickhouse"):
                q_dyn = sqlglot.transpile(
                    "SELECT id, SUBSTRING_INDEX(s, d, c) FROM t ORDER BY id",
                    read=src,
                    write="duckdb",
                )[0]
                rows = con.execute(q_dyn).fetchall()
                for (i, got), (s, d, c) in zip(rows, cases):
                    self.assertEqual(got, _oracle_substring_index(s, d, c), f"src={src} case #{i}")

            # 2. Lambda variable capture collision: case-insensitive DuckDB lookup (_a, _A, "_A", _B)
            con.execute('CREATE TABLE t_col (s VARCHAR, "_A" VARCHAR, "_B" VARCHAR, c INT)')
            con.execute(
                "INSERT INTO t_col VALUES ('x-y-z', '-', '+', 2), ('x-y-z', '-', '+', -2), ('x-+y-+z', '-', '+', 2)"
            )
            for q_src in (
                "SELECT SUBSTRING_INDEX(s, _A, c) FROM t_col",
                "SELECT SUBSTRING_INDEX(s, `_A`, c) FROM t_col",
            ):
                q_col = sqlglot.transpile(q_src, read="mysql", write="duckdb")[0]
                self.assertEqual(con.execute(q_col).fetchall(), [("x-y",), ("y-z",), ("x-+y",)])
            q_col_b = sqlglot.transpile(
                "SELECT SUBSTRING_INDEX(s, _B, c) FROM t_col", read="mysql", write="duckdb"
            )[0]
            self.assertEqual(con.execute(q_col_b).fetchall(), [("x-y-z",), ("x-y-z",), ("x-+y-",)])

            # Lower-precedence binary delimiter inside DPipe stays parenthesized
            bin_expr = exp.SubstringIndex(
                this=exp.column("s"),
                delimiter=exp.or_(exp.column("a"), exp.column("b")),
                count=exp.Literal.number(2),
            )
            self.assertIn("_a || (a OR b) || _b", bin_expr.sql("duckdb"))

            # Subquery delimiter warns unsupported in DuckDB (lambda subqueries are disallowed)
            with self.assertRaises(UnsupportedError):
                sqlglot.transpile(
                    "SELECT SUBSTRING_INDEX('a.b.c', (SELECT '.'), 2)",
                    read="mysql",
                    write="duckdb",
                    unsupported_level=ErrorLevel.RAISE,
                )

            # 3. Literal delimiter + literal count (fast clean ARRAY_TO_STRING paths)
            for s, d, c in cases:
                if s is None or d is None or c is None:
                    continue
                q_lit = sqlglot.transpile(
                    f"SELECT SUBSTRING_INDEX('{s}', '{d}', {c})",
                    read="mysql",
                    write="duckdb",
                )[0]
                self.assertEqual(
                    con.execute(q_lit).fetchone(),
                    (_oracle_substring_index(s, d, c),),
                    f"literal ({s!r}, {d!r}, {c})",
                )

            # 4. Literal delimiter + NULL input / literal count=0 / empty delimiter
            for sql, expected in (
                ("SELECT SUBSTRING_INDEX(NULL, '.', 2)", None),
                ("SELECT SUBSTRING_INDEX(NULL, '.', -2)", None),
                ("SELECT SUBSTRING_INDEX(NULL, '.', 0)", None),
                ("SELECT SUBSTRING_INDEX('a.b', NULL, 0)", None),
                ("SELECT SUBSTRING_INDEX('a.b', '', NULL)", None),
                ("SELECT SUBSTRING_INDEX('a.b', '.', (2))", "a.b"),
                ("SELECT SUBSTRING_INDEX('a.b.c', ('.'), (-2))", "b.c"),
            ):
                duck_sql = sqlglot.transpile(sql, read="mysql", write="duckdb")[0]
                self.assertEqual(con.execute(duck_sql).fetchone(), (expected,), sql)
        finally:
            con.close()

    def test_postgres_presto_snowflake_and_redshift_substring_index(self) -> None:
        # Postgres: parenthesized (STRING_TO_ARRAY(...))[...] + CARDINALITY + GREATEST
        self.assertEqual(
            sqlglot.transpile("SELECT SUBSTRING_INDEX(s, '.', 2)", read="mysql", write="postgres")[
                0
            ],
            "SELECT ARRAY_TO_STRING((STRING_TO_ARRAY(s, '.'))[1:2], '.')",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT SUBSTRING_INDEX(s, '.', -1)", read="mysql", write="postgres")[
                0
            ],
            "SELECT ARRAY_TO_STRING((STRING_TO_ARRAY(s, '.'))[GREATEST(1, CARDINALITY(STRING_TO_ARRAY(s, '.'))):], '.')",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT SUBSTRING_INDEX(s, '.', -2)", read="mysql", write="postgres")[
                0
            ],
            "SELECT ARRAY_TO_STRING((STRING_TO_ARRAY(s, '.'))[GREATEST(1, CARDINALITY(STRING_TO_ARRAY(s, '.')) - 1):], '.')",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT SUBSTRING_INDEX(s, '.', 0)", read="mysql", write="postgres")[
                0
            ],
            "SELECT CASE WHEN s IS NULL THEN NULL ELSE '' END",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT SUBSTRING_INDEX(s, d, c)", read="mysql", write="postgres")[0],
            "SELECT CASE WHEN s IS NULL OR d IS NULL OR c IS NULL THEN NULL WHEN c = 0 OR d = '' THEN '' WHEN c > 0 THEN ARRAY_TO_STRING((STRING_TO_ARRAY(s, d))[1:c], d) ELSE ARRAY_TO_STRING((STRING_TO_ARRAY(s, d))[GREATEST(1, CARDINALITY(STRING_TO_ARRAY(s, d)) + c + 1):], d) END",
        )

        # Redshift MUST NOT inherit Postgres STRING_TO_ARRAY — warns unsupported & falls back
        with self.assertRaises(UnsupportedError):
            sqlglot.transpile(
                "SELECT SUBSTRING_INDEX(s, '.', 2)",
                read="mysql",
                write="redshift",
                unsupported_level=ErrorLevel.RAISE,
            )

        # Presto / Trino / Athena: SLICE + SPLIT + CARDINALITY + ARRAY_JOIN
        for target in ("presto", "trino", "athena"):
            self.assertEqual(
                sqlglot.transpile("SELECT SUBSTRING_INDEX(s, '.', 2)", read="mysql", write=target)[
                    0
                ],
                "SELECT ARRAY_JOIN(SLICE(SPLIT(s, '.'), 1, 2), '.')",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SUBSTRING_INDEX(s, '.', -2)", read="mysql", write=target)[
                    0
                ],
                "SELECT ARRAY_JOIN(SLICE(SPLIT(s, '.'), GREATEST(1, CARDINALITY(SPLIT(s, '.')) - 1), 2), '.')",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SUBSTRING_INDEX(s, d, c)", read="mysql", write=target)[0],
                "SELECT CASE WHEN s IS NULL OR d IS NULL OR c IS NULL THEN NULL WHEN c = 0 OR d = '' THEN '' WHEN c > 0 THEN ARRAY_JOIN(SLICE(SPLIT(s, d), 1, c), d) ELSE ARRAY_JOIN(SLICE(SPLIT(s, d), GREATEST(1, CARDINALITY(SPLIT(s, d)) + c + 1), ABS(c)), d) END",
            )

        # Snowflake: 0-based ARRAY_SLICE + SPLIT + ARRAY_SIZE + ARRAY_TO_STRING
        self.assertEqual(
            sqlglot.transpile("SELECT SUBSTRING_INDEX(s, '.', 2)", read="mysql", write="snowflake")[
                0
            ],
            "SELECT ARRAY_TO_STRING(ARRAY_SLICE(SPLIT(s, '.'), 0, 2), '.')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT SUBSTRING_INDEX(s, '.', -2)", read="mysql", write="snowflake"
            )[0],
            "SELECT ARRAY_TO_STRING(ARRAY_SLICE(SPLIT(s, '.'), GREATEST(0, ARRAY_SIZE(SPLIT(s, '.')) - 2), ARRAY_SIZE(SPLIT(s, '.'))), '.')",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT SUBSTRING_INDEX(s, d, c)", read="mysql", write="snowflake")[
                0
            ],
            "SELECT CASE WHEN s IS NULL OR d IS NULL OR c IS NULL THEN NULL WHEN c = 0 OR d = '' THEN '' WHEN c > 0 THEN ARRAY_TO_STRING(ARRAY_SLICE(SPLIT(s, d), 0, c), d) ELSE ARRAY_TO_STRING(ARRAY_SLICE(SPLIT(s, d), GREATEST(0, ARRAY_SIZE(SPLIT(s, d)) + c), ARRAY_SIZE(SPLIT(s, d))), d) END",
        )

        # Native MySQL / Spark / Hive / ClickHouse / Doris / StarRocks round-trip untouched
        for native in ("mysql", "spark", "hive", "doris", "starrocks"):
            self.assertEqual(
                sqlglot.transpile("SELECT SUBSTRING_INDEX(s, '.', 2)", read=native, write=native)[
                    0
                ],
                "SELECT SUBSTRING_INDEX(s, '.', 2)",
            )

    def test_copy_false_non_mutation_and_malformed_ast(self) -> None:
        tree = sqlglot.parse_one("SELECT SUBSTRING_INDEX(s, d, c) FROM t", read="mysql")
        node = tree.find(exp.SubstringIndex)
        assert node is not None
        before = repr(tree)
        this_node = node.this
        delim_node = node.args["delimiter"]
        count_node = node.args["count"]

        for target in ("duckdb", "postgres", "presto", "trino", "snowflake"):
            first = tree.sql(dialect=target, copy=False)
            second = tree.sql(dialect=target, copy=False)
            self.assertEqual(first, second)
            self.assertEqual(repr(tree), before)
            self.assertIs(this_node.parent, node)
            self.assertIs(delim_node.parent, node)
            self.assertIs(count_node.parent, node)

        malformed = exp.SubstringIndex(this=exp.column("s"))
        for target in ("duckdb", "postgres", "presto", "snowflake"):
            self.assertEqual(malformed.sql(target), "SUBSTRING_INDEX(s)")


if __name__ == "__main__":
    unittest.main()
