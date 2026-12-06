import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp, parse_one


class TestAuditFix5GeneratorUnicodeAndImmutability(unittest.TestCase):
    def setUp(self) -> None:
        self.dcon = duckdb.connect()
        self.scon = sqlite3.connect(":memory:")

    def tearDown(self) -> None:
        self.dcon.close()
        self.scon.close()

    def test_bug1_unicodestring_regex_meta_escape_and_hex_decoding(self) -> None:
        # 1. Regex metacharacter UESCAPE must NOT crash with re.error on round-trip
        for sql in (
            "SELECT U&'d*0061ta' UESCAPE '*'",
            r"SELECT U&'a\0061b' UESCAPE '\'",
            "SELECT U&'a(0061)b' UESCAPE '('",
            "SELECT U&'a[0061]b' UESCAPE '['",
            "SELECT U&'a?0061b' UESCAPE '?'",
            "SELECT U&'a.0061b' UESCAPE '.'",
        ):
            with self.subTest(roundtrip=sql):
                self.assertEqual(sqlglot.transpile(sql, read="postgres", write="postgres")[0], sql)
                self.assertEqual(sqlglot.transpile(sql, read="presto", write="presto")[0], sql)

        # 2. Unescaped `.` wildcard must NOT corrupt literal digits before `.0061`
        dot_sql = "SELECT U&'a1234.0061' UESCAPE '.'"
        self.assertEqual(
            sqlglot.transpile(dot_sql, read="postgres", write="mysql")[0],
            r"SELECT 'a1234\u0061'",
        )
        self.assertEqual(
            sqlglot.transpile(dot_sql, read="postgres", write="snowflake")[0],
            r"SELECT 'a1234\u0061'",
        )
        self.assertEqual(
            sqlglot.transpile(dot_sql, read="postgres", write="oracle")[0],
            r"SELECT U'a1234\0061'",
        )
        self.assertEqual(
            sqlglot.transpile(dot_sql, read="postgres", write="singlestore")[0],
            "SELECT 'a1234a'",
        )
        duck_dot = sqlglot.transpile(dot_sql, read="postgres", write="duckdb")[0]
        self.assertEqual(self.dcon.execute(duck_dot).fetchall(), [("a1234a",)])

        # 3. Hex escapes (\XXXX, \+XXXXXX), trailing digits, doubled escape, surrogate pairs,
        # and literal backslashes with custom UESCAPE
        self.assertEqual(
            sqlglot.transpile(r"SELECT U&'\00E4\ABCD'", read="postgres", write="singlestore")[0],
            "SELECT 'ä\uabcd'",
        )
        self.assertEqual(
            sqlglot.transpile(r"SELECT U&'\00E4\ABCD'", read="postgres", write="snowflake")[0],
            r"SELECT '\u00E4\uABCD'",
        )
        self.assertEqual(
            sqlglot.transpile(r"SELECT U&'\00E4\ABCD'", read="postgres", write="oracle")[0],
            r"SELECT U'\00E4\ABCD'",
        )
        self.assertEqual(
            self.dcon.execute(
                sqlglot.transpile(r"SELECT U&'\00E4\ABCD'", read="postgres", write="duckdb")[0]
            ).fetchall(),
            [("ä\uabcd",)],
        )

        # Trailing digits after 4-hex-digit escape must NOT be greedily swallowed or crash chr()
        self.assertEqual(
            sqlglot.transpile(r"SELECT U&'\00615'", read="postgres", write="singlestore")[0],
            "SELECT 'a5'",
        )
        self.assertEqual(
            sqlglot.transpile(r"SELECT U&'\00619999'", read="postgres", write="singlestore")[0],
            "SELECT 'a9999'",
        )
        self.assertEqual(
            self.dcon.execute(
                sqlglot.transpile(r"SELECT U&'\00619999'", read="postgres", write="duckdb")[0]
            ).fetchall(),
            [("a9999",)],
        )

        # Doubled escape `\\0061` represents literal `\0061`, NOT `\` + `a`
        self.assertEqual(
            sqlglot.transpile(r"SELECT U&'a\\0061'", read="postgres", write="singlestore")[0],
            r"SELECT 'a\\0061'",
        )
        self.assertEqual(
            sqlglot.transpile(r"SELECT U&'a\\0061'", read="postgres", write="snowflake")[0],
            r"SELECT 'a\\0061'",
        )
        self.assertEqual(
            sqlglot.transpile(r"SELECT U&'a\\0061'", read="postgres", write="oracle")[0],
            r"SELECT U'a\\0061'",
        )
        sqlite_bs = sqlglot.transpile(r"SELECT U&'a\\0061'", read="postgres", write="sqlite")[0]
        self.assertEqual(sqlite_bs, r"SELECT 'a\0061'")
        self.assertEqual(self.scon.execute(sqlite_bs).fetchall(), [(r"a\0061",)])
        self.assertEqual(
            self.dcon.execute(
                sqlglot.transpile(r"SELECT U&'a\\0061'", read="postgres", write="duckdb")[0]
            ).fetchall(),
            [(r"a\0061",)],
        )

        # 6-digit \+XXXXXX escape, UTF-16 surrogate pair, and literal backslash with custom UESCAPE
        self.assertEqual(
            sqlglot.transpile(
                "SELECT U&'d!+000061ta' UESCAPE '!'", read="postgres", write="singlestore"
            )[0],
            "SELECT 'data'",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT U&'d!+000061ta' UESCAPE '!'", read="postgres", write="oracle"
            )[0],
            r"SELECT U'd\+000061ta'",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT U&'d!+000061ta' UESCAPE '!'", read="postgres", write="snowflake"
            )[0],
            r"SELECT 'd\U00000061ta'",
        )
        self.assertEqual(
            sqlglot.transpile(r"SELECT U&'\D83D\DE00'", read="postgres", write="singlestore")[0],
            "SELECT '\U0001f600'",
        )
        self.assertEqual(
            sqlglot.transpile(
                r"SELECT U&'a\b#0061##' UESCAPE '#'", read="postgres", write="singlestore"
            )[0],
            r"SELECT 'a\\ba#'",
        )
        self.assertEqual(
            sqlglot.transpile(
                r"SELECT U&'a\b#0061##' UESCAPE '#'", read="postgres", write="oracle"
            )[0],
            r"SELECT U'a\\b\0061#'",
        )
        self.assertEqual(
            sqlglot.transpile(
                r"SELECT U&'a\b#0061##' UESCAPE '#'", read="postgres", write="snowflake"
            )[0],
            r"SELECT 'a\\b\u0061#'",
        )
        self.assertEqual(
            sqlglot.transpile(
                r"SELECT U&'a\b#0061##' UESCAPE '#'", read="postgres", write="sqlite"
            )[0],
            r"SELECT 'a\b\u0061#'",
        )
        self.assertEqual(
            self.dcon.execute(
                sqlglot.transpile(
                    r"SELECT U&'a\b#0061##' UESCAPE '#'", read="postgres", write="duckdb"
                )[0]
            ).fetchall(),
            [(r"a\ba#",)],
        )

    def test_bug6_copy_false_ast_immutability_redshift_and_clickhouse(self) -> None:
        # 6a: RedshiftGenerator.datatype_sql must NOT mutate TEXT -> VARCHAR(MAX) in-place
        for sql, expected_rs in (
            ("SELECT CAST(x AS TEXT)", "SELECT CAST(x AS VARCHAR(MAX))"),
            ("SELECT CAST(x AS TEXT(10))", "SELECT CAST(x AS VARCHAR(10))"),
        ):
            with self.subTest(redshift_sql=sql):
                tree = parse_one(sql)
                before_repr = repr(tree)
                self.assertEqual(tree.sql("redshift", copy=False), expected_rs)
                self.assertEqual(repr(tree), before_repr)
                self.assertEqual(tree.sql("postgres"), sql)

        # 6b: ClickHouseGenerator.create_sql must NOT pop SchemaCommentProperty or wrap query
        ctas = parse_one("CREATE TABLE t COMMENT='keep' AS SELECT 1")
        ctas_before = repr(ctas)
        self.assertEqual(
            ctas.sql("clickhouse", copy=False),
            "CREATE TABLE t AS (SELECT 1) COMMENT 'keep'",
        )
        self.assertEqual(repr(ctas), ctas_before)
        self.assertIn("COMMENT='keep'", ctas.sql("mysql"))

        # 6c: ClickHouseGenerator.not_sql must NOT mutate Not.this into Paren(In) in-place
        not_in = parse_one("SELECT NOT a IN (1, 2)")
        not_in_before = repr(not_in)
        self.assertEqual(not_in.sql("clickhouse", copy=False), "SELECT NOT (a IN (1, 2))")
        self.assertEqual(repr(not_in), not_in_before)
        self.assertEqual(not_in.sql(), "SELECT NOT a IN (1, 2)")

        # 6d: ClickHouseGenerator.select_sql must NOT replace Fetch with Limit in-place
        for fetch_sql, expected_ch in (
            ("SELECT x FROM t FETCH FIRST 5 ROWS ONLY", "SELECT x FROM t LIMIT 5"),
            ("SELECT x FROM t FETCH FIRST ROW ONLY", "SELECT x FROM t LIMIT 1"),
        ):
            with self.subTest(clickhouse_fetch=fetch_sql):
                tree = parse_one(fetch_sql)
                before = repr(tree)
                self.assertEqual(tree.sql("clickhouse", copy=False), expected_ch)
                self.assertEqual(repr(tree), before)
                self.assertIsInstance(tree.args.get("limit"), exp.Fetch)

        # 6e: ClickHouseGenerator.trycast_sql must NOT mutate DataType.args['nullable'] in-place
        trycast = parse_one("SELECT TRY_CAST(x AS INT)")
        trycast_before = repr(trycast)
        self.assertEqual(
            trycast.sql("clickhouse", copy=False),
            "SELECT CAST(x AS Nullable(Int32))",
        )
        self.assertEqual(repr(trycast), trycast_before)
        self.assertIsNone(trycast.find(exp.DataType).args.get("nullable"))
        self.assertEqual(trycast.sql("duckdb"), "SELECT TRY_CAST(x AS INT)")


if __name__ == "__main__":
    unittest.main()
