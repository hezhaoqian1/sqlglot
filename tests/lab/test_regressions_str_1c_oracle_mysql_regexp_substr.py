import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel, ParseError, UnsupportedError
from sqlglot.optimizer.annotate_types import annotate_types


class TestRegressionsStr1cOracleMysqlRegexpSubstr(unittest.TestCase):
    def test_oracle_regexp_substr_parse_roundtrip_and_live_duckdb(self) -> None:
        con = duckdb.connect()
        try:
            # 1. Basic 2-arg Oracle REGEXP_SUBSTR -> DuckDB (NULL on no match, NOT '')
            q_basic = "SELECT REGEXP_SUBSTR('abc123xyz', '[0-9]+')"
            tree = sqlglot.parse_one(q_basic, read="oracle")
            self.assertIsInstance(tree.expressions[0], exp.RegexpExtract)
            self.assertEqual(tree.sql("oracle"), q_basic)
            self.assertEqual(tree.sql("mysql"), q_basic)
            self.assertEqual(tree.sql("postgres"), "SELECT SUBSTRING('abc123xyz' FROM '[0-9]+')")
            self.assertEqual(tree.sql("snowflake"), q_basic)
            # Hive/Spark default group is 1, so Oracle whole-match must emit explicit 0
            self.assertEqual(tree.sql("hive"), "SELECT REGEXP_EXTRACT('abc123xyz', '[0-9]+', 0)")
            self.assertEqual(tree.sql("spark"), "SELECT REGEXP_EXTRACT('abc123xyz', '[0-9]+', 0)")
            duck_sql = tree.sql("duckdb")
            self.assertEqual(
                duck_sql,
                "SELECT ARRAY_EXTRACT(REGEXP_EXTRACT_ALL('abc123xyz', '[0-9]+'), 1)",
            )
            self.assertEqual(con.execute(duck_sql).fetchone(), ("123",))

            # No match returns NULL in Oracle (must return None in DuckDB, not '')
            duck_nomatch = sqlglot.transpile(
                "SELECT REGEXP_SUBSTR('No numbers here', '[0-9]+')",
                read="oracle",
                write="duckdb",
            )[0]
            self.assertEqual(con.execute(duck_nomatch).fetchone(), (None,))

            # 2. Idiomatic 6-arg Oracle with NULL match_param + capture group subexpr
            q_subexpr = (
                "SELECT REGEXP_SUBSTR('The date is 2026-06-06.', "
                "'([0-9]{4})-([0-9]{2})-([0-9]{2})', 1, 1, NULL, 2)"
            )
            tree_sub = sqlglot.parse_one(q_subexpr, read="oracle")
            self.assertEqual(tree_sub.sql("oracle"), q_subexpr)
            # Postgres & Snowflake are STRICT on NULL flags; must emit '' / 'c' instead of NULL
            self.assertEqual(
                tree_sub.sql("postgres"),
                "SELECT REGEXP_SUBSTR('The date is 2026-06-06.', "
                "'([0-9]{4})-([0-9]{2})-([0-9]{2})', 1, 1, '', 2)",
            )
            self.assertEqual(
                tree_sub.sql("snowflake"),
                "SELECT REGEXP_SUBSTR('The date is 2026-06-06.', "
                "'([0-9]{4})-([0-9]{2})-([0-9]{2})', 1, 1, 'c', 2)",
            )
            duck_sub = tree_sub.sql("duckdb", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(
                duck_sub,
                "SELECT ARRAY_EXTRACT(REGEXP_EXTRACT_ALL('The date is 2026-06-06.', "
                "'([0-9]{4})-([0-9]{2})-([0-9]{2})', 2), 1)",
            )
            self.assertEqual(con.execute(duck_sub).fetchone(), ("06",))

            # Non-participating optional capture group returns NULL in Oracle (not '')
            duck_opt = sqlglot.transpile(
                "SELECT REGEXP_SUBSTR('abb', '(a)?b', 1, 2, NULL, 1)",
                read="oracle",
                write="duckdb",
                unsupported_level=ErrorLevel.RAISE,
            )[0]
            self.assertEqual(con.execute(duck_opt).fetchone(), (None,))

            # 3. Oracle 'n' flag means dot-matches-newline (canonical 's' in DuckDB/PG/Snowflake!)
            q_dotall = "SELECT REGEXP_SUBSTR('a\nb', 'a.b', 1, 1, 'n')"
            tree_dot = sqlglot.parse_one(q_dotall, read="oracle")
            self.assertEqual(tree_dot.sql("oracle"), q_dotall)
            self.assertEqual(
                tree_dot.sql("mysql"), r"SELECT REGEXP_SUBSTR('a\nb', 'a.b', 1, 1, 'n')"
            )
            self.assertEqual(
                tree_dot.sql("snowflake"), r"SELECT REGEXP_SUBSTR('a\nb', 'a.b', 1, 1, 's')"
            )
            self.assertEqual(
                tree_dot.sql("postgres"), "SELECT REGEXP_SUBSTR('a\nb', 'a.b', 1, 1, 's')"
            )
            duck_dot = tree_dot.sql("duckdb", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(
                duck_dot, "SELECT ARRAY_EXTRACT(REGEXP_EXTRACT_ALL('a\nb', 'a.b', 0, 's'), 1)"
            )
            self.assertEqual(con.execute(duck_dot).fetchone(), ("a\nb",))

            # Combined 'in' flags (case-insensitive + dotall)
            duck_in = sqlglot.transpile(
                "SELECT REGEXP_SUBSTR('A\nB', 'a.b', 1, 1, 'in')",
                read="oracle",
                write="duckdb",
                unsupported_level=ErrorLevel.RAISE,
            )[0]
            self.assertEqual(con.execute(duck_in).fetchone(), ("A\nB",))

            # Position + occurrence + case-insensitive flag
            duck_pos_occ = sqlglot.transpile(
                "SELECT REGEXP_SUBSTR('Order ID: AB-12 and ab-34', 'ab-[0-9]+', 10, 2, 'i')",
                read="oracle",
                write="duckdb",
                unsupported_level=ErrorLevel.RAISE,
            )[0]
            self.assertEqual(con.execute(duck_pos_occ).fetchone(), ("ab-34",))

            # Explicit group 0 and dynamic match_param / subexpr round-trip in Oracle
            for sql in (
                "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, 'i', 0)",
                "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, 'x')",
                "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, 'mn')",
                "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, 'ci')",
                "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, flags_col, sub_col)",
                "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, 'i', NULL)",
            ):
                self.assertEqual(sqlglot.transpile(sql, read="oracle", write="oracle")[0], sql)
        finally:
            con.close()

    def test_mysql_regexp_substr_parse_roundtrip_typing_and_live_duckdb(self) -> None:
        con = duckdb.connect()
        try:
            # 1. MySQL REGEXP_SUBSTR with position, occurrence, and flags
            q_pos_occ = "SELECT REGEXP_SUBSTR('item-10 and item-20 and item-30', '[0-9]+', 5, 2)"
            tree = sqlglot.parse_one(q_pos_occ, read="mysql")
            self.assertIsInstance(tree.expressions[0], exp.RegexpExtract)
            self.assertEqual(tree.sql("mysql"), q_pos_occ)
            self.assertEqual(tree.sql("oracle"), q_pos_occ)
            self.assertEqual(tree.sql("postgres"), q_pos_occ)
            self.assertEqual(tree.sql("snowflake"), q_pos_occ)
            duck_sql = tree.sql("duckdb", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(con.execute(duck_sql).fetchone(), ("20",))

            # 2. MySQL 'n' (dotall) -> DuckDB/Snowflake/Postgres 's', Oracle/MySQL 'n'
            q_dot = r"SELECT REGEXP_SUBSTR('a\nb', 'a.b', 1, 1, 'n')"
            tree_dot = sqlglot.parse_one(q_dot, read="mysql")
            self.assertEqual(tree_dot.sql("mysql"), q_dot)
            self.assertEqual(
                tree_dot.sql("oracle"), "SELECT REGEXP_SUBSTR('a\nb', 'a.b', 1, 1, 'n')"
            )
            self.assertEqual(
                tree_dot.sql("snowflake"), r"SELECT REGEXP_SUBSTR('a\nb', 'a.b', 1, 1, 's')"
            )
            duck_dot = tree_dot.sql("duckdb", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(con.execute(duck_dot).fetchone(), ("a\nb",))

            # 3. MySQL whole-match must emit explicit group=0 for Hive/Spark (default group 1)
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT REGEXP_SUBSTR('abc', 'a(b)c')", read="mysql", write="hive"
                )[0],
                "SELECT REGEXP_EXTRACT('abc', 'a(b)c', 0)",
            )

            # 4. MySQL preserves NULL match_type (MySQL returns NULL, unlike Oracle) & 'u' flag
            for sql in (
                "SELECT REGEXP_SUBSTR('abc', 'a', 1, 1, NULL)",
                "SELECT REGEXP_SUBSTR('abc', 'a', 1, 1, 'u')",
                "SELECT REGEXP_SUBSTR(s, p, 2)",
                "SELECT REGEXP_SUBSTR(s, p, 1, 1, 'in')",
            ):
                self.assertEqual(sqlglot.transpile(sql, read="mysql", write="mysql")[0], sql)

            # 5. Type annotation in MySQL preserves VARCHAR for exp.RegexpExtract
            annotated = annotate_types(
                sqlglot.parse_one("SELECT REGEXP_SUBSTR('abc', 'a')", read="mysql"),
                dialect="mysql",
            )
            self.assertEqual(annotated.expressions[0].type, exp.DataType.build("VARCHAR"))
        finally:
            con.close()

    def test_cross_dialect_to_oracle_and_mysql_generation_and_inheritance(self) -> None:
        # DuckDB -> Oracle & MySQL (padding pos/occ, 's' -> 'n', group handling)
        self.assertEqual(
            sqlglot.transpile("SELECT REGEXP_EXTRACT(s, 'a[0-9]')", read="duckdb", write="oracle")[
                0
            ],
            "SELECT REGEXP_SUBSTR(s, 'a[0-9]')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_EXTRACT(s, 'a[0-9]')",
                read="duckdb",
                write="mysql",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_SUBSTR(s, 'a[0-9]')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_EXTRACT(s, 'a(b)c', 1)", read="duckdb", write="oracle"
            )[0],
            "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, NULL, 1)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_EXTRACT(s, 'a(b)c', 1, 'is')", read="duckdb", write="oracle"
            )[0],
            "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, 'in', 1)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_EXTRACT(s, 'a.b', 0, 'is')",
                read="duckdb",
                write="mysql",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_SUBSTR(s, 'a.b', 1, 1, 'in')",
        )

        # Postgres 'n' (newline-sensitive) MUST NOT become Oracle/MySQL 'n' (dotall)! Maps to 'm'.
        for target, expected in (
            ("oracle", "SELECT REGEXP_SUBSTR('a\nb', '^b', 1, 1, 'm')"),
            ("mysql", r"SELECT REGEXP_SUBSTR('a\nb', '^b', 1, 1, 'm')"),
        ):
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT REGEXP_SUBSTR('a\nb', '^b', 1, 1, 'n')",
                    read="postgres",
                    write=target,
                    unsupported_level=ErrorLevel.RAISE,
                )[0],
                expected,
            )

        # Snowflake & Redshift 'e' flag -> Oracle extracts group 1; MySQL warns on non-zero group
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, 'e')",
                read="snowflake",
                write="oracle",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, NULL, 1)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, 'e')",
                read="redshift",
                write="oracle",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, NULL, 1)",
        )
        # 'e' flag with 0 capture groups -> group=0 (no warning in MySQL!)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_SUBSTR(s, 'a[0-9]', 1, 1, 'e')",
                read="snowflake",
                write="mysql",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_SUBSTR(s, 'a[0-9]', 1, 1)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_SUBSTR(s, 'a[0-9]', 1, 1, 'e')",
                read="redshift",
                write="mysql",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_SUBSTR(s, 'a[0-9]', 1, 1)",
        )

        # Non-zero capture group targeting MySQL MUST warn/raise under RAISE
        for src, sql in (
            ("duckdb", "SELECT REGEXP_EXTRACT(s, 'a(b)c', 1)"),
            ("oracle", "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, 'i', 1)"),
            ("snowflake", "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, 'e')"),
            ("redshift", "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, 'e')"),
            ("bigquery", "SELECT REGEXP_EXTRACT(s, 'a(b)c')"),
        ):
            with self.assertRaises(UnsupportedError):
                sqlglot.transpile(sql, read=src, write="mysql", unsupported_level=ErrorLevel.RAISE)

        # Unsupported dialect-specific flags warn ('x' -> MySQL, 'u' -> Oracle)
        with self.assertRaises(UnsupportedError):
            sqlglot.transpile(
                "SELECT REGEXP_SUBSTR(s, 'a b', 1, 1, 'x')",
                read="oracle",
                write="mysql",
                unsupported_level=ErrorLevel.RAISE,
            )
        with self.assertRaises(UnsupportedError):
            sqlglot.transpile(
                "SELECT REGEXP_SUBSTR(s, 'a', 1, 1, 'u')",
                read="mysql",
                write="oracle",
                unsupported_level=ErrorLevel.RAISE,
            )

        # Programmatic occurrence without position pads position=1
        prog = exp.RegexpExtract(
            this=exp.column("s"),
            expression=exp.Literal.string("[0-9]+"),
            occurrence=exp.Literal.number(2),
        )
        for target in ("oracle", "mysql"):
            before = repr(prog)
            self.assertEqual(
                prog.sql(dialect=target, copy=False),
                "REGEXP_SUBSTR(s, '[0-9]+', 1, 2)",
            )
            self.assertEqual(repr(prog), before)

        # Doris and StarRocks MUST still emit REGEXP_EXTRACT (NOT inherit MySQL REGEXP_SUBSTR!)
        for child in ("doris", "starrocks"):
            self.assertEqual(
                sqlglot.transpile("SELECT REGEXP_SUBSTR(s, 'a[0-9]')", read="oracle", write=child)[
                    0
                ],
                "SELECT REGEXP_EXTRACT(s, 'a[0-9]', 0)",
            )

        # Parenthesized patterns / groups / flags must not misclassify 0-group or group=0
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_SUBSTR(s, ('a[0-9]'), 1, 1, 'e')",
                read="redshift",
                write="oracle",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_SUBSTR(s, ('a[0-9]'), 1, 1)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_SUBSTR(s, ('a[0-9]'), 1, 1, 'e')",
                read="redshift",
                write="mysql",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_SUBSTR(s, ('a[0-9]'), 1, 1)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_EXTRACT(s, 'a[0-9]', (0))",
                read="duckdb",
                write="mysql",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_SUBSTR(s, 'a[0-9]')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_EXTRACT(s, 'a[0-9]', (0))",
                read="duckdb",
                write="oracle",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_SUBSTR(s, 'a[0-9]')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_EXTRACT(s, 'a.b', 0, ('s'))",
                read="duckdb",
                write="oracle",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_SUBSTR(s, 'a.b', 1, 1, 'n')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_SUBSTR(s, 'a.b', 1, 1, ('n'))",
                read="oracle",
                write="duckdb",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT ARRAY_EXTRACT(REGEXP_EXTRACT_ALL(s, 'a.b', 0, 's'), 1)",
        )

        # Over-arity calls (>5 in MySQL, >6 in Oracle) preserve all arguments via Anonymous
        mysql_over = sqlglot.parse_one(
            "SELECT REGEXP_SUBSTR('abc', 'a(b)c', 1, 1, 'i', 1)",
            read="mysql",
            error_level=ErrorLevel.RAISE,
        )
        self.assertIsInstance(mysql_over.expressions[0], exp.Anonymous)
        self.assertEqual(
            mysql_over.sql("mysql"),
            "SELECT REGEXP_SUBSTR('abc', 'a(b)c', 1, 1, 'i', 1)",
        )
        oracle_over = sqlglot.parse_one(
            "SELECT REGEXP_SUBSTR('abc', 'a(b)c', 1, 1, 'i', 1, 'extra')",
            read="oracle",
            error_level=ErrorLevel.RAISE,
        )
        self.assertIsInstance(oracle_over.expressions[0], exp.Anonymous)
        self.assertEqual(
            oracle_over.sql("oracle"),
            "SELECT REGEXP_SUBSTR('abc', 'a(b)c', 1, 1, 'i', 1, 'extra')",
        )

        # Malformed 0/1-arg REGEXP_SUBSTR under RAISE vs IGNORE
        for dialect in ("oracle", "mysql"):
            with self.assertRaises(ParseError):
                sqlglot.parse_one(
                    "SELECT REGEXP_SUBSTR()", read=dialect, error_level=ErrorLevel.RAISE
                )
            with self.assertRaises(ParseError):
                sqlglot.parse_one(
                    "SELECT REGEXP_SUBSTR(s)", read=dialect, error_level=ErrorLevel.RAISE
                )
            self.assertEqual(
                sqlglot.parse_one(
                    "SELECT REGEXP_SUBSTR()", read=dialect, error_level=ErrorLevel.IGNORE
                ).sql(dialect),
                "SELECT REGEXP_SUBSTR()",
            )
            self.assertEqual(
                sqlglot.parse_one(
                    "SELECT REGEXP_SUBSTR(s)", read=dialect, error_level=ErrorLevel.IGNORE
                ).sql(dialect),
                "SELECT REGEXP_SUBSTR(s)",
            )


if __name__ == "__main__":
    unittest.main()
