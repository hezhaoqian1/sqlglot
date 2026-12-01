from __future__ import annotations

import unittest

import duckdb

import sqlglot
from sqlglot import ErrorLevel, exp


def _oracle_split_part(
    s: str | None,
    delim: str | None,
    idx: int | None,
    *,
    zero_as_one: bool = False,
    empty_whole: bool = False,
) -> str | None:
    if s is None or delim is None or idx is None:
        return None
    if idx == 0:
        if not zero_as_one:
            return ""
        idx = 1
    if delim == "":
        if empty_whole:
            return s if idx in (1, -1) else ""
        if idx > 0:
            return s[idx - 1 : idx]
        pos = len(s) + idx
        return s[pos : pos + 1] if pos >= 0 else ""
    parts = s.split(delim)
    if idx > 0:
        return parts[idx - 1] if idx <= len(parts) else ""
    pos = len(parts) + idx
    return parts[pos] if pos >= 0 else ""


class TestRegressionsStr3eSplitPartPrestoMySQL(unittest.TestCase):
    def test_live_duckdb_postgres_empty_delim_and_mysql_lowering_parity(self) -> None:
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
            ("a--b--c", "--", 1),
            ("a--b--c", "--", 2),
            ("a--b--c", "--", -2),
            ("a--b--c", "--", 4),
            ("abc", ".", 1),
            ("abc", ".", 2),
            ("abc", ".", -1),
            ("abc", "", 1),
            ("abc", "", 0),
            ("abc", "", -1),
            ("abc", "", 2),
            ("abc", "", -2),
            ("abc", "", -4),
            ("你好.世界.啊", ".", 2),
            ("你好.世界.啊", ".", -1),
            ("", ".", 1),
            ("", "", 1),
            ("", "", -1),
            (None, ".", 1),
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

            # 1. Postgres & Redshift SPLIT_PART -> DuckDB now preserves empty_delimiter_returns_whole=True
            for src in ("postgres", "redshift"):
                q_duck = sqlglot.transpile(
                    "SELECT id, SPLIT_PART(s, d, n) FROM t ORDER BY id",
                    read=src,
                    write="duckdb",
                )[0]
                rows = con.execute(q_duck).fetchall()
                for (i, got), (s, d, n) in zip(rows, cases):
                    self.assertEqual(
                        got,
                        _oracle_split_part(s, d, n, zero_as_one=False, empty_whole=True),
                        f"{src}->duckdb case #{i} ({s!r},{d!r},{n}): {q_duck}",
                    )

            # 2. Live-execute MySQL SPLIT_PART lowering via mysql->duckdb across all 3 source semantics!
            for src, zero_as_one, empty_whole in (
                ("snowflake", True, True),
                ("postgres", False, True),
                ("duckdb", False, False),
            ):
                q_mysql = sqlglot.transpile(
                    "SELECT id, SPLIT_PART(s, d, n) FROM t ORDER BY id",
                    read=src,
                    write="mysql",
                )[0]
                self.assertNotIn("SPLIT_PART", q_mysql)
                q_via_duck = sqlglot.transpile(q_mysql, read="mysql", write="duckdb")[0]
                rows = con.execute(q_via_duck).fetchall()
                for (i, got), (s, d, n) in zip(rows, cases):
                    self.assertEqual(
                        got,
                        _oracle_split_part(
                            s, d, n, zero_as_one=zero_as_one, empty_whole=empty_whole
                        ),
                        f"{src}->mysql->duckdb dynamic case #{i} ({s!r},{d!r},{n}): {q_mysql}",
                    )

                # Literal delimiter & literal index variants (1, -1, 2, -2, 0, multi-char '--', empty '')
                for d_lit, n_lit, n_val in (
                    (".", "1", 1),
                    (".", "-1", -1),
                    (".", "2", 2),
                    (".", "-2", -2),
                    (".", "0", 0),
                    ("--", "2", 2),
                    ("--", "-2", -2),
                    ("", "1", 1),
                    ("", "-1", -1),
                    ("", "2", 2),
                    ("", "-2", -2),
                    ("", "0", 0),
                ):
                    q_m = sqlglot.transpile(
                        f"SELECT id, SPLIT_PART(s, '{d_lit}', {n_lit}) FROM t ORDER BY id",
                        read=src,
                        write="mysql",
                    )[0]
                    q_d = sqlglot.transpile(q_m, read="mysql", write="duckdb")[0]
                    rows = con.execute(q_d).fetchall()
                    for (i, got), (s, _, _) in zip(rows, cases):
                        self.assertEqual(
                            got,
                            _oracle_split_part(
                                s,
                                d_lit,
                                n_val,
                                zero_as_one=zero_as_one,
                                empty_whole=empty_whole,
                            ),
                            f"{src}->mysql->duckdb lit ({d_lit!r},{n_lit}) case #{i} s={s!r}: {q_m}",
                        )
        finally:
            con.close()

    def test_presto_trino_athena_mysql_doris_and_starrocks_sql(self) -> None:
        # 1. Presto / Trino / Athena:
        #    - Native Presto/Trino/Athena positive & dynamic SPLIT_PART round-trips cleanly (preserving NULL-on-OOB)
        #    - Postgres/Snowflake consistently coalesce OOB -> '' (both literal & dynamic delimiter)
        #    - DuckDB '' delimiter lowers via SUBSTR/LENGTH instead of crashing Presto SPLIT/SPLIT_PART
        for target in ("presto", "trino", "athena"):
            # Native round-trip identity
            self.assertEqual(
                sqlglot.transpile("SELECT SPLIT_PART(s, '.', 2)", read=target, write=target)[0],
                "SELECT SPLIT_PART(s, '.', 2)",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SPLIT_PART(s, '.', n)", read=target, write=target)[0],
                "SELECT SPLIT_PART(s, '.', n)",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SPLIT_PART(s, d, n)", read=target, write=target)[0],
                "SELECT SPLIT_PART(s, d, n)",
            )
            # Postgres / Snowflake -> Presto consistently returns '' on OOB while preserving NULL
            self.assertEqual(
                sqlglot.transpile("SELECT SPLIT_PART(s, '.', 2)", read="postgres", write=target)[0],
                "SELECT CASE WHEN s IS NULL THEN NULL ELSE COALESCE(SPLIT_PART(s, '.', 2), '') END",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SPLIT_PART(s, d, 2)", read="postgres", write=target)[0],
                "SELECT CASE WHEN s IS NULL OR d IS NULL THEN NULL WHEN d = '' THEN '' ELSE COALESCE(SPLIT_PART(s, d, 2), '') END",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SPLIT_PART(s, '.', 0)", read="snowflake", write=target)[
                    0
                ],
                "SELECT CASE WHEN s IS NULL THEN NULL ELSE COALESCE(SPLIT_PART(s, '.', 1), '') END",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SPLIT_PART(s, '.', -1)", read="postgres", write=target)[
                    0
                ],
                "SELECT CASE WHEN s IS NULL THEN NULL ELSE COALESCE(ELEMENT_AT(SPLIT(s, '.'), -1), '') END",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SPLIT_PART(s, '.', 0)", read="duckdb", write=target)[0],
                "SELECT CASE WHEN s IS NULL THEN NULL ELSE '' END",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SPLIT_PART('abc', '', 1)", read="postgres", write=target)[
                    0
                ],
                "SELECT 'abc'",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SPLIT_PART('abc', '', 2)", read="postgres", write=target)[
                    0
                ],
                "SELECT ''",
            )
            # DuckDB empty delimiter never emits crashing SPLIT(..., '') or SPLIT_PART(..., '', ...)
            self.assertEqual(
                sqlglot.transpile("SELECT SPLIT_PART('abc', '', 2)", read="duckdb", write=target)[
                    0
                ],
                "SELECT SUBSTR('abc', 2, 1)",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SPLIT_PART('abc', '', -1)", read="duckdb", write=target)[
                    0
                ],
                "SELECT CASE WHEN LENGTH('abc') >= 1 THEN SUBSTR('abc', LENGTH('abc'), 1) ELSE '' END",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SPLIT_PART(s, '', n)", read="duckdb", write=target)[0],
                "SELECT CASE WHEN s IS NULL OR n IS NULL THEN NULL ELSE CASE WHEN n > 0 THEN SUBSTR(s, n, 1) WHEN n < 0 AND LENGTH(s) >= ABS(n) THEN SUBSTR(s, LENGTH(s) + n + 1, 1) ELSE '' END END",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SPLIT_PART(s, d, -1)", read="duckdb", write=target)[0],
                "SELECT CASE WHEN s IS NULL OR d IS NULL THEN NULL WHEN d = '' THEN CASE WHEN LENGTH(s) >= 1 THEN SUBSTR(s, LENGTH(s), 1) ELSE '' END ELSE COALESCE(ELEMENT_AT(SPLIT(s, d), -1), '') END",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SPLIT_PART(s, d, n)", read="snowflake", write=target)[0],
                "SELECT CASE WHEN s IS NULL OR d IS NULL OR n IS NULL THEN NULL WHEN d = '' THEN CASE WHEN IF(n = 0, 1, n) = 1 OR IF(n = 0, 1, n) = -1 THEN s ELSE '' END ELSE COALESCE(ELEMENT_AT(SPLIT(s, d), IF(n = 0, 1, n)), '') END",
            )

        # 2. MySQL & SingleStore: fast paths for 1/-1 and SUBSTRING_INDEX lowering for other indices
        for target in ("mysql", "singlestore"):
            self.assertEqual(
                sqlglot.transpile("SELECT SPLIT_PART(s, '.', 1)", read="postgres", write=target)[0],
                "SELECT SUBSTRING_INDEX(s, '.', 1)",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SPLIT_PART(s, '.', -1)", read="postgres", write=target)[
                    0
                ],
                "SELECT SUBSTRING_INDEX(s, '.', -1)",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SPLIT_PART(s, '.', 0)", read="snowflake", write=target)[
                    0
                ],
                "SELECT SUBSTRING_INDEX(s, '.', 1)",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SPLIT_PART(s, '.', 2)", read="postgres", write=target)[0],
                "SELECT CASE WHEN s IS NULL THEN NULL WHEN ((CHAR_LENGTH(s) - CHAR_LENGTH(REPLACE(s, '.', ''))) + 1) < 2 THEN '' ELSE SUBSTRING_INDEX(SUBSTRING_INDEX(s, '.', 2), '.', -1) END",
            )

        # 3. Doris & StarRocks MUST NOT inherit MySQL SUBSTRING_INDEX lowering — preserve native SPLIT_PART
        for target in ("doris", "starrocks"):
            self.assertEqual(
                sqlglot.transpile("SELECT SPLIT_PART(s, '.', 2)", read="postgres", write=target)[0],
                "SELECT SPLIT_PART(s, '.', 2)",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SPLIT_PART(s, '.', -1)", read="postgres", write=target)[
                    0
                ],
                "SELECT SPLIT_PART(s, '.', -1)",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SPLIT_PART(s, '.', 0)", read="snowflake", write=target)[
                    0
                ],
                "SELECT SPLIT_PART(s, '.', 1)",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SPLIT_PART(s, '.', n)", read="snowflake", write=target)[
                    0
                ],
                "SELECT SPLIT_PART(s, '.', IF(n = 0, 1, n))",
            )

    def test_copy_false_non_mutation_and_malformed_ast(self) -> None:
        queries = (
            (
                "snowflake",
                "SELECT SPLIT_PART(s, d, n), SPLIT_PART(s, '.', 2), SPLIT_PART(s, '', -1) FROM t",
            ),
            ("postgres", "SELECT SPLIT_PART(s, '.', -1), SPLIT_PART(s, d, n) FROM t"),
            ("duckdb", "SELECT SPLIT_PART(s, '', n), SPLIT_PART(s, '.', 0) FROM t"),
        )
        for src, sql in queries:
            tree = sqlglot.parse_one(sql, read=src)
            before = repr(tree)
            children = [(node, node.parent) for node in tree.walk() if node is not tree]
            for target in (
                "presto",
                "trino",
                "athena",
                "mysql",
                "singlestore",
                "doris",
                "starrocks",
            ):
                first = tree.sql(dialect=target, copy=False, unsupported_level=ErrorLevel.IGNORE)
                second = tree.sql(dialect=target, copy=False, unsupported_level=ErrorLevel.IGNORE)
                self.assertEqual(first, second, f"{src}->{target}")
                self.assertEqual(repr(tree), before, f"{src}->{target} mutated repr")
                for node, parent in children:
                    self.assertIs(
                        node.parent, parent, f"{src}->{target} mutated parent of {node!r}"
                    )

        for malformed in (exp.SplitPart(), exp.SplitPart(this=exp.column("s"))):
            for target in ("presto", "mysql", "doris", "starrocks"):
                self.assertIsInstance(malformed.sql(target), str)


if __name__ == "__main__":
    unittest.main()
