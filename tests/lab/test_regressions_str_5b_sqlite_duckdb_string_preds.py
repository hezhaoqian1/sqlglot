import unittest

import duckdb
import sqlite3

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.annotate_types import annotate_types


class TestStr5bSqliteDuckdbStringPreds(unittest.TestCase):
    def test_sqlite_starts_ends_contains_live_parity_with_duckdb(self) -> None:
        cases = [
            (1, "hello", "he"),
            (2, "hello", "lo"),
            (3, "hello", "ell"),
            (4, "hello", "He"),
            (5, "hello", "LO"),
            (6, "hello", "ELL"),
            (7, "hello", ""),
            (8, "", ""),
            (9, "", "a"),
            (10, "a", "ab"),
            (11, "a", "a "),
            (12, "a ", "a "),
            (13, "axb", "a%"),
            (14, "a%b", "a%"),
            (15, "axb", "a_"),
            (16, "a_b", "a_"),
            (17, "a\\b", "a\\"),
            (18, "αβγ", "αβ"),
            (19, "αβγ", "βγ"),
            (20, "αβγ", "β"),
            (21, "hello", None),
            (22, None, "he"),
            (23, None, ""),
            (24, "", None),
            (25, None, None),
        ]

        src = (
            "SELECT id, "
            "STARTS_WITH(s, p), NOT STARTS_WITH(s, p), STARTS_WITH(s, p) = TRUE, "
            "ENDS_WITH(s, p), NOT ENDS_WITH(s, p), ENDS_WITH(s, p) = TRUE, "
            "CONTAINS(s, p), NOT CONTAINS(s, p), CONTAINS(s, p) = TRUE, "
            "PREFIX(s, p), SUFFIX(s, p) "
            "FROM t ORDER BY id"
        )
        sqlite_sql = sqlglot.transpile(src, read="duckdb", write="sqlite")[0]

        with duckdb.connect() as dcon, sqlite3.connect(":memory:") as scon:
            dcon.execute("CREATE TABLE t (id INT, s VARCHAR, p VARCHAR)")
            dcon.executemany("INSERT INTO t VALUES (?, ?, ?)", cases)
            scon.execute("CREATE TABLE t (id INT, s TEXT, p TEXT)")
            scon.executemany("INSERT INTO t VALUES (?, ?, ?)", cases)

            d_rows = dcon.execute(src).fetchall()
            s_rows = scon.execute(sqlite_sql).fetchall()

        norm_d = [tuple(int(v) if isinstance(v, bool) else v for v in row) for row in d_rows]
        self.assertEqual(s_rows, norm_d)

        # Verify PREFIX / SUFFIX parse as StartsWith / EndsWith in DuckDB
        self.assertIsInstance(sqlglot.parse_one("PREFIX(a, b)", read="duckdb"), exp.StartsWith)
        self.assertIsInstance(sqlglot.parse_one("SUFFIX(a, b)", read="duckdb"), exp.EndsWith)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT PREFIX(a, b), SUFFIX(a, b)", read="duckdb", write="snowflake"
            )[0],
            "SELECT STARTSWITH(a, b), ENDSWITH(a, b)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT CONTAINS(s, sub)", read="duckdb", write="sqlite")[0],
            "SELECT INSTR(s, sub) > 0",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT STARTS_WITH(s, p)", read="duckdb", write="sqlite")[0],
            "SELECT SUBSTRING(s, 1, LENGTH(p)) = p",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT ENDS_WITH(s, p)", read="duckdb", write="sqlite")[0],
            "SELECT LENGTH(s) >= LENGTH(p) AND SUBSTRING(s, LENGTH(s) - LENGTH(p) + 1) = p",
        )
        with self.assertLogs("sqlglot", level="WARNING") as cm:
            out = sqlglot.transpile(
                "CONTAINS_SUBSTR(a, b, json_scope => 'JSON_VALUES')",
                read="bigquery",
                write="sqlite",
            )[0]
        self.assertEqual(out, "INSTR(LOWER(a), LOWER(b)) > 0")
        self.assertTrue(any("json_scope" in msg for msg in cm.output))

    def test_sqlite_bit_length_octet_length_and_ascii_live_parity(self) -> None:
        cases = [
            (1, "A"),
            (2, "a"),
            (3, "hello"),
            (4, ""),
            (5, "α"),
            (6, "αβ"),
            (7, "€"),
            (8, "😀"),
            (9, None),
        ]

        src = (
            "SELECT id, "
            "BIT_LENGTH(s), 64 / BIT_LENGTH(CASE WHEN s = '' THEN 'a' ELSE s END), "
            "-BIT_LENGTH(s), "
            "ASCII(s) "
            "FROM t ORDER BY id"
        )
        sqlite_sql = sqlglot.transpile(src, read="duckdb", write="sqlite")[0]
        self.assertIn("CAST(64 AS REAL) / (OCTET_LENGTH(", sqlite_sql)
        self.assertIn("-(OCTET_LENGTH(s) * 8)", sqlite_sql)

        with duckdb.connect() as dcon, sqlite3.connect(":memory:") as scon:
            dcon.execute("CREATE TABLE t (id INT, s VARCHAR)")
            dcon.executemany("INSERT INTO t VALUES (?, ?)", cases)
            scon.execute("CREATE TABLE t (id INT, s TEXT)")
            scon.executemany("INSERT INTO t VALUES (?, ?)", cases)

            d_rows = dcon.execute(src).fetchall()
            s_rows = scon.execute(sqlite_sql).fetchall()

            self.assertEqual(s_rows, d_rows)

            # BigQuery BYTE_LENGTH -> SQLite OCTET_LENGTH live
            bq_to_sqlite = sqlglot.transpile(
                "SELECT BYTE_LENGTH('αβ'), BYTE_LENGTH(''), BYTE_LENGTH(NULL)",
                read="bigquery",
                write="sqlite",
            )[0]
            self.assertEqual(
                bq_to_sqlite,
                "SELECT OCTET_LENGTH('αβ'), OCTET_LENGTH(''), OCTET_LENGTH(NULL)",
            )
            self.assertEqual(scon.execute(bq_to_sqlite).fetchall(), [(4, 0, None)])

            # SQLite OCTET_LENGTH parses as exp.ByteLength
            self.assertIsInstance(
                sqlglot.parse_one("OCTET_LENGTH('αβ')", read="sqlite"), exp.ByteLength
            )
            self.assertEqual(
                sqlglot.transpile("SELECT OCTET_LENGTH('αβ')", read="sqlite", write="bigquery")[0],
                "SELECT BYTE_LENGTH('αβ')",
            )

    def test_duckdb_octet_length_bit_length_contains_and_ends_with_live(self) -> None:
        with duckdb.connect() as dcon, sqlite3.connect(":memory:") as scon:
            # 1. OCTET_LENGTH on string literals, CAST AS TEXT, NULL, and BLOB (live DuckDB vs SQLite)
            for q in (
                "SELECT OCTET_LENGTH('αβ')",
                "SELECT OCTET_LENGTH('')",
                "SELECT OCTET_LENGTH(CAST('αβ' AS TEXT))",
                "SELECT OCTET_LENGTH(NULL)",
                "SELECT OCTET_LENGTH(X'010203')",
            ):
                expected = scon.execute(q).fetchall()
                dsql = sqlglot.transpile(q, read="sqlite", write="duckdb")[0]
                self.assertEqual(dcon.execute(dsql).fetchall(), expected, msg=f"{q} -> {dsql}")

            # Annotated VARCHAR column in DuckDB OCTET_LENGTH (live DuckDB execution)
            annotated = annotate_types(
                sqlglot.parse_one("SELECT OCTET_LENGTH(t.s) FROM t", read="sqlite"),
                schema={"t": {"s": "TEXT"}},
                dialect="sqlite",
            )
            annotated_sql = annotated.sql("duckdb")
            self.assertEqual(annotated_sql, "SELECT OCTET_LENGTH(ENCODE(t.s)) FROM t")
            dcon.execute("CREATE TABLE t (s VARCHAR)")
            dcon.execute("INSERT INTO t VALUES ('αβ'), (''), (NULL)")
            self.assertEqual(dcon.execute(annotated_sql).fetchall(), [(4,), (0,), (None,)])

            # 2. BIT_LENGTH on binary literals & CAST AS BLOB + precedence in DuckDB
            for src_d, q, expected in (
                ("snowflake", "SELECT BIT_LENGTH(X'010203')", [(24,)]),
                ("bigquery", "SELECT BIT_LENGTH(b'foo')", [(24,)]),
                ("duckdb", "SELECT BIT_LENGTH(CAST('ab' AS BLOB))", [(16,)]),
                ("snowflake", "SELECT 64 / BIT_LENGTH(X'01')", [(8.0,)]),
            ):
                dsql = sqlglot.transpile(q, read=src_d, write="duckdb")[0]
                self.assertEqual(dcon.execute(dsql).fetchall(), expected, msg=f"{q} -> {dsql}")

            # 3. CONTAINS with untyped NULL & BigQuery BYTES/BLOB (live DuckDB)
            for src_d, q, expected in (
                ("duckdb", "SELECT CONTAINS('hello', NULL)", [(None,)]),
                ("duckdb", "SELECT CONTAINS(NULL, NULL)", [(None,)]),
                ("duckdb", "SELECT CONTAINS(NULL, 'a')", [(None,)]),
                ("duckdb", "SELECT CONTAINS('hello', 'ell')", [(True,)]),
                (
                    "bigquery",
                    "SELECT CONTAINS(CAST('foo' AS BYTES), CAST('o' AS BYTES))",
                    [(True,)],
                ),
                (
                    "bigquery",
                    "SELECT ENDS_WITH(CAST('foo' AS BYTES), CAST('o' AS BYTES))",
                    [(True,)],
                ),
                (
                    "bigquery",
                    "SELECT STARTS_WITH(CAST('foo' AS BYTES), CAST('f' AS BYTES))",
                    [(True,)],
                ),
                ("bigquery", "SELECT ENDS_WITH(CAST('foo' AS BYTES), b'o')", [(True,)]),
            ):
                dsql = sqlglot.transpile(q, read=src_d, write="duckdb")[0]
                self.assertEqual(dcon.execute(dsql).fetchall(), expected, msg=f"{q} -> {dsql}")

            with self.assertLogs("sqlglot", level="WARNING") as cm:
                out = sqlglot.transpile(
                    "CONTAINS_SUBSTR(a, b, json_scope => 'JSON_VALUES')",
                    read="bigquery",
                    write="duckdb",
                )[0]
            self.assertEqual(out, "CONTAINS(LOWER(a), LOWER(b))")
            self.assertTrue(any("json_scope" in msg for msg in cm.output))

            # 4. DuckDB collection CONTAINS, E'...' escape strings, and integer HexString safety
            for sql, expected in (
                ("SELECT CONTAINS([12, 3], 2)", [(False,)]),
                ("SELECT CONTAINS([1, 2, 3], NULL)", [(None,)]),
                ("SELECT CONTAINS(MAP {'a': 1}, 'a')", [(True,)]),
                ("SELECT CONTAINS(ROW(12, 3), 2)", [(False,)]),
                (r"SELECT BIT_LENGTH(E'foo\\bar')", [(56,)]),
                ("SELECT OCTET_LENGTH(E'αβ')", [(4,)]),
                ("SELECT STARTS_WITH(E'hello', E'he')", [(True,)]),
            ):
                parsed = sqlglot.parse_one(sql, read="duckdb")
                raw_out = parsed.sql("duckdb")
                ann_out = annotate_types(parsed.copy(), dialect="duckdb").sql("duckdb")
                self.assertEqual(dcon.execute(raw_out).fetchall(), expected, msg=f"raw: {raw_out}")
                self.assertEqual(dcon.execute(ann_out).fetchall(), expected, msg=f"ann: {ann_out}")

            self.assertEqual(
                sqlglot.transpile("SELECT CONTAINS({'a': 1}, 'a')", read="duckdb", write="duckdb")[
                    0
                ],
                "SELECT CONTAINS({'a': 1}, 'a')",
            )
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT STARTS_WITH(E'hello', E'he')", read="duckdb", write="duckdb"
                )[0],
                "SELECT STARTS_WITH(e'hello', e'he')",
            )
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT CONTAINS([1, 2, 3], NULL)", read="duckdb", write="duckdb"
                )[0],
                "SELECT CONTAINS([1, 2, 3], NULL)",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT CONTAINS(t.arr, NULL)", read="duckdb", write="duckdb")[0],
                "SELECT CONTAINS(t.arr, NULL)",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT BIT_LENGTH(0xFF)", read="bigquery", write="duckdb")[0],
                "SELECT BIT_LENGTH(255)",
            )
            self.assertEqual(
                sqlglot.transpile(r"SELECT BIT_LENGTH(E'foo\\bar')", read="duckdb", write="duckdb")[
                    0
                ],
                r"SELECT BIT_LENGTH(e'foo\\bar')",
            )

    def test_copy_false_ast_immutability(self) -> None:
        cases = [
            (
                "duckdb",
                "sqlite",
                "SELECT STARTS_WITH(a, b), ENDS_WITH(a, b), CONTAINS(a, b), BIT_LENGTH(a), ASCII(a) FROM t",
            ),
            (
                "duckdb",
                "sqlite",
                "SELECT NOT STARTS_WITH(a, b), NOT ENDS_WITH(a, b), 64 / BIT_LENGTH(a) FROM t",
            ),
            ("sqlite", "duckdb", "SELECT OCTET_LENGTH('αβ'), OCTET_LENGTH(NULL) FROM t"),
            (
                "duckdb",
                "duckdb",
                "SELECT CONTAINS('hello', NULL), ENDS_WITH(CAST('foo' AS BLOB), CAST('o' AS BLOB)), 64 / BIT_LENGTH(CAST('a' AS BLOB))",
            ),
        ]
        for read_d, write_d, sql in cases:
            tree = sqlglot.parse_one(sql, read=read_d)
            before = repr(tree)
            out1 = tree.sql(dialect=write_d, copy=False)
            self.assertEqual(repr(tree), before, f"AST mutated for {read_d}->{write_d}: {sql}")
            self.assertEqual(tree.sql(dialect=write_d, copy=False), out1)


if __name__ == "__main__":
    unittest.main()
