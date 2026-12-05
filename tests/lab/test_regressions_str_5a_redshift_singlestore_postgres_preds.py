import unittest

import duckdb
import sqlite3

import sqlglot
from sqlglot import exp


class TestStr5aRedshiftSingleStorePostgresPreds(unittest.TestCase):
    def test_redshift_starts_with_wildcards_dynamic_and_precedence(self) -> None:
        # Plain literal without LIKE wildcards preserves fast LIKE path
        self.assertEqual(
            sqlglot.transpile("STARTS_WITH(x, 'abc')", read="duckdb", write="redshift")[0],
            "x LIKE 'abc' || '%'",
        )
        # Precedence on plain literal path
        self.assertEqual(
            sqlglot.transpile("STARTS_WITH(x, 'abc') = TRUE", read="duckdb", write="redshift")[0],
            "(x LIKE 'abc' || '%') = TRUE",
        )
        self.assertEqual(
            sqlglot.transpile("NOT STARTS_WITH(x, 'abc')", read="duckdb", write="redshift")[0],
            "NOT (x LIKE 'abc' || '%')",
        )
        # Wildcard literals (%, _, \) and dynamic expressions must NOT use LIKE
        for prefix, expected_prefix in (
            ("'a%'", "'a%'"),
            ("'a_'", "'a_'"),
            (r"'a\'", r"'a\\'"),
            ("('a%')", "('a%')"),
            ("prefix_col", "prefix_col"),
        ):
            out = sqlglot.transpile(f"STARTS_WITH(col, {prefix})", read="duckdb", write="redshift")[
                0
            ]
            self.assertNotIn("LIKE", out)
            self.assertEqual(
                out,
                f"LENGTH(col) >= LENGTH({expected_prefix}) AND SUBSTRING(col FROM 1 FOR LENGTH({expected_prefix})) = {expected_prefix}",
            )
        # Precedence on non-LIKE lowering
        self.assertEqual(
            sqlglot.transpile("NOT STARTS_WITH(col, prefix_col)", read="duckdb", write="redshift")[
                0
            ],
            "NOT (LENGTH(col) >= LENGTH(prefix_col) AND SUBSTRING(col FROM 1 FOR LENGTH(prefix_col)) = prefix_col)",
        )
        self.assertEqual(
            sqlglot.transpile("STARTS_WITH(col, 'a%') = TRUE", read="duckdb", write="redshift")[0],
            "(LENGTH(col) >= LENGTH('a%') AND SUBSTRING(col FROM 1 FOR LENGTH('a%')) = 'a%') = TRUE",
        )
        self.assertEqual(
            sqlglot.transpile("STARTS_WITH(col, 'a%') AND y", read="duckdb", write="redshift")[0],
            "LENGTH(col) >= LENGTH('a%') AND SUBSTRING(col FROM 1 FOR LENGTH('a%')) = 'a%' AND y",
        )
        self.assertEqual(
            sqlglot.transpile("STARTS_WITH(col, 'a%') OR y", read="duckdb", write="redshift")[0],
            "LENGTH(col) >= LENGTH('a%') AND SUBSTRING(col FROM 1 FOR LENGTH('a%')) = 'a%' OR y",
        )

    def test_postgres_and_redshift_ends_with_and_contains(self) -> None:
        for dialect in ("postgres", "redshift", "materialize", "risingwave"):
            self.assertEqual(
                sqlglot.transpile("ENDS_WITH(s, p)", read="duckdb", write=dialect)[0],
                "LENGTH(s) >= LENGTH(p) AND SUBSTRING(s FROM LENGTH(s) - LENGTH(p) + 1 FOR LENGTH(p)) = p",
            )
            self.assertEqual(
                sqlglot.transpile("NOT ENDS_WITH(s, p)", read="duckdb", write=dialect)[0],
                "NOT (LENGTH(s) >= LENGTH(p) AND SUBSTRING(s FROM LENGTH(s) - LENGTH(p) + 1 FOR LENGTH(p)) = p)",
            )
            self.assertEqual(
                sqlglot.transpile("ENDS_WITH(s, p) = TRUE", read="duckdb", write=dialect)[0],
                "(LENGTH(s) >= LENGTH(p) AND SUBSTRING(s FROM LENGTH(s) - LENGTH(p) + 1 FOR LENGTH(p)) = p) = TRUE",
            )
            self.assertEqual(
                sqlglot.transpile("CONTAINS(s, sub)", read="duckdb", write=dialect)[0],
                "POSITION(sub IN s) > 0",
            )
            self.assertEqual(
                sqlglot.transpile("NOT CONTAINS(s, sub)", read="duckdb", write=dialect)[0],
                "NOT (POSITION(sub IN s) > 0)",
            )
            self.assertEqual(
                sqlglot.transpile("CONTAINS(s, sub) = TRUE", read="duckdb", write=dialect)[0],
                "(POSITION(sub IN s) > 0) = TRUE",
            )
            self.assertEqual(
                sqlglot.transpile("CONTAINS(s, sub) AND flag", read="duckdb", write=dialect)[0],
                "POSITION(sub IN s) > 0 AND flag",
            )

        with self.assertLogs("sqlglot", level="WARNING") as cm:
            out = sqlglot.transpile(
                "CONTAINS_SUBSTR(a, b, json_scope => 'JSON_VALUES')",
                read="bigquery",
                write="postgres",
            )[0]
        self.assertEqual(out, "POSITION(LOWER(b) IN LOWER(a)) > 0")
        self.assertTrue(any("json_scope" in msg for msg in cm.output))

    def test_singlestore_instr_contains_starts_with_and_ends_with(self) -> None:
        # SingleStore INSTR parses as StrPosition (returns 1-based int, NOT boolean Contains)
        parsed = sqlglot.parse_one("SELECT INSTR('ohai', 'i')", read="singlestore")
        self.assertIsInstance(parsed.expressions[0], exp.StrPosition)
        self.assertEqual(parsed.sql("singlestore"), "SELECT LOCATE('i', 'ohai')")
        self.assertEqual(parsed.sql("duckdb"), "SELECT STRPOS('ohai', 'i')")
        self.assertEqual(parsed.sql("postgres"), "SELECT POSITION('i' IN 'ohai')")
        self.assertEqual(parsed.sql("sqlite"), "SELECT INSTR('ohai', 'i')")

        # Live DuckDB + SQLite verification that SingleStore INSTR returns 4, not TRUE
        with duckdb.connect() as con:
            self.assertEqual(con.execute(parsed.sql("duckdb")).fetchall(), [(4,)])
        with sqlite3.connect(":memory:") as scon:
            self.assertEqual(scon.execute(parsed.sql("sqlite")).fetchone(), (4,))

        # CONTAINS in SingleStore returns boolean (0/1/NULL), not integer position
        self.assertEqual(
            sqlglot.transpile("SELECT CONTAINS('ohai', 'i')", read="duckdb", write="singlestore")[
                0
            ],
            "SELECT LOCATE('i', 'ohai') > 0",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT CONTAINS('ohai', 'i') = TRUE", read="duckdb", write="singlestore"
            )[0],
            "SELECT (LOCATE('i', 'ohai') > 0) = TRUE",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT CONTAINS('ohai', 'i') = CONTAINS('ohai', 'o')",
                read="duckdb",
                write="singlestore",
            )[0],
            "SELECT (LOCATE('i', 'ohai') > 0) = (LOCATE('o', 'ohai') > 0)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT NOT CONTAINS(s, sub)", read="duckdb", write="singlestore")[0],
            "SELECT NOT (LOCATE(sub, s) > 0)",
        )
        with self.assertLogs("sqlglot", level="WARNING") as cm:
            out = sqlglot.transpile(
                "CONTAINS_SUBSTR(a, b, json_scope => 'JSON_VALUES')",
                read="bigquery",
                write="singlestore",
            )[0]
        self.assertEqual(out, "LOCATE(LOWER(b), LOWER(a)) > 0")
        self.assertTrue(any("json_scope" in msg for msg in cm.output))

        # STARTS_WITH preserves REGEXP_INSTR for non-empty regex-metachar-free literals
        self.assertEqual(
            sqlglot.transpile(
                "SELECT STARTS_WITH('abcd', 'ab')", read="duckdb", write="singlestore"
            )[0],
            "SELECT REGEXP_INSTR('abcd', CONCAT('^', 'ab'))",
        )
        # STARTS_WITH avoids REGEXP_INSTR for regex metacharacters, empty literal, and dynamic args
        for prefix, expected_prefix in (
            ("'a.'", "'a.'"),
            ("'a*'", "'a*'"),
            ("'a+'", "'a+'"),
            ("'a['", "'a['"),
            ("'a|b'", "'a|b'"),
            (r"'a\'", r"'a\\'"),
            ("''", "''"),
            ("prefix_col", "prefix_col"),
        ):
            out = sqlglot.transpile(
                f"STARTS_WITH(col, {prefix})", read="duckdb", write="singlestore"
            )[0]
            self.assertNotIn("REGEXP_INSTR", out)
            self.assertEqual(
                out,
                f"CHAR_LENGTH(col) >= CHAR_LENGTH({expected_prefix}) AND LEFT(col, CHAR_LENGTH({expected_prefix})) = {expected_prefix}",
            )
        self.assertEqual(
            sqlglot.transpile("NOT STARTS_WITH(col, 'a.')", read="duckdb", write="singlestore")[0],
            "NOT (CHAR_LENGTH(col) >= CHAR_LENGTH('a.') AND LEFT(col, CHAR_LENGTH('a.')) = 'a.')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "STARTS_WITH(col, prefix_col) = TRUE", read="duckdb", write="singlestore"
            )[0],
            "(CHAR_LENGTH(col) >= CHAR_LENGTH(prefix_col) AND LEFT(col, CHAR_LENGTH(prefix_col)) = prefix_col) = TRUE",
        )

        # ENDS_WITH in SingleStore lowers to CHAR_LENGTH + RIGHT
        self.assertEqual(
            sqlglot.transpile("ENDS_WITH(col, suffix_col)", read="duckdb", write="singlestore")[0],
            "CHAR_LENGTH(col) >= CHAR_LENGTH(suffix_col) AND RIGHT(col, CHAR_LENGTH(suffix_col)) = suffix_col",
        )
        self.assertEqual(
            sqlglot.transpile("NOT ENDS_WITH(col, suffix_col)", read="duckdb", write="singlestore")[
                0
            ],
            "NOT (CHAR_LENGTH(col) >= CHAR_LENGTH(suffix_col) AND RIGHT(col, CHAR_LENGTH(suffix_col)) = suffix_col)",
        )
        self.assertEqual(
            sqlglot.transpile("ENDS_WITH(col, 'cd') = TRUE", read="duckdb", write="singlestore")[0],
            "(CHAR_LENGTH(col) >= CHAR_LENGTH('cd') AND RIGHT(col, CHAR_LENGTH('cd')) = 'cd') = TRUE",
        )

    def test_live_duckdb_parity_for_postgres_redshift_lowerings(self) -> None:
        with duckdb.connect() as con:
            con.execute("CREATE TABLE t (id INT, s VARCHAR, p VARCHAR)")
            cases = [
                (1, "hello", "he"),
                (2, "hello", "lo"),
                (3, "hello", "ell"),
                (4, "hello", "He"),
                (5, "hello", ""),
                (6, "", ""),
                (7, "", "a"),
                (8, "a", "ab"),
                (9, "a", "a "),
                (10, "a ", "a "),
                (11, "axb", "a%"),
                (12, "a%b", "a%"),
                (13, "axb", "a_"),
                (14, "a_b", "a_"),
                (15, "a\\b", "a\\"),
                (16, "axb", "%b"),
                (17, "a%b", "%b"),
                (18, "αβγ", "αβ"),
                (19, "αβγ", "βγ"),
                (20, "αβγ", "β"),
                (21, "hello", None),
                (22, None, "he"),
                (23, None, ""),
                (24, "", None),
                (25, None, None),
            ]
            con.executemany("INSERT INTO t VALUES (?, ?, ?)", cases)

            src = (
                "SELECT id, "
                "STARTS_WITH(s, p), NOT STARTS_WITH(s, p), STARTS_WITH(s, p) = TRUE, "
                "ENDS_WITH(s, p), NOT ENDS_WITH(s, p), ENDS_WITH(s, p) = TRUE, "
                "CONTAINS(s, p), NOT CONTAINS(s, p), CONTAINS(s, p) = TRUE "
                "FROM t ORDER BY id"
            )
            expected = con.execute(src).fetchall()

            # Execute the generated Redshift SQL directly in DuckDB (DuckDB supports
            # LENGTH, SUBSTRING(... FROM ... FOR ...), and POSITION(... IN ...))
            redshift_sql = sqlglot.transpile(src, read="duckdb", write="redshift")[0]
            actual = con.execute(redshift_sql).fetchall()
            self.assertEqual(actual, expected)

    def test_copy_false_ast_immutability(self) -> None:
        queries = [
            "SELECT STARTS_WITH(a, 'x%'), STARTS_WITH(a, 'abc'), ENDS_WITH(a, b), CONTAINS(a, b) FROM t",
            "SELECT NOT STARTS_WITH(a, b), ENDS_WITH(a, b) = TRUE, NOT CONTAINS(a, b) FROM t",
        ]
        for sql in queries:
            for dialect in ("postgres", "redshift", "singlestore"):
                tree = sqlglot.parse_one(sql, read="duckdb")
                before = repr(tree)
                out1 = tree.sql(dialect=dialect, copy=False)
                self.assertEqual(repr(tree), before, f"AST mutated for {dialect}: {sql}")
                out2 = tree.sql(dialect=dialect, copy=False)
                self.assertEqual(out1, out2)


if __name__ == "__main__":
    unittest.main()
