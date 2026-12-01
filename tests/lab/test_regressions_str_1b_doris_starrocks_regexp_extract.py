import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel, ParseError, UnsupportedError


class TestRegressionsStr1bDorisStarRocksRegexpExtract(unittest.TestCase):
    def test_doris_and_starrocks_regexp_extract_group_vs_position(self) -> None:
        con = duckdb.connect()
        try:
            for dialect in ("doris", "starrocks"):
                # 3rd argument in Doris/StarRocks REGEXP_EXTRACT is capture group, NOT start position
                tree = sqlglot.parse_one(
                    "SELECT REGEXP_EXTRACT('order-123', 'order-([0-9]+)', 1)",
                    read=dialect,
                )
                node = tree.find(exp.RegexpExtract)
                self.assertIsNotNone(node)
                assert node is not None
                self.assertIsNone(node.args.get("position"))
                self.assertEqual(node.args.get("group"), exp.Literal.number(1))

                # Round-trip identity preserves mandatory 3rd argument
                self.assertEqual(
                    tree.sql(dialect),
                    "SELECT REGEXP_EXTRACT('order-123', 'order-([0-9]+)', 1)",
                )

                # Live DuckDB 2.0.1 parity: previously returned 'order-123' (group=1 treated as position=1)
                duck_sql = tree.sql("duckdb")
                self.assertEqual(
                    duck_sql,
                    "SELECT REGEXP_EXTRACT('order-123', 'order-([0-9]+)', 1)",
                )
                self.assertEqual(con.execute(duck_sql).fetchone(), ("123",))

                # Group 2: previously turned into SUBSTRING('a1b2', 2) returning 'b2' instead of '1'
                tree_g2 = sqlglot.parse_one(
                    "SELECT REGEXP_EXTRACT('a1b2', '([a-z])([0-9])', 2)",
                    read=dialect,
                )
                duck_g2 = tree_g2.sql("duckdb")
                self.assertEqual(
                    duck_g2,
                    "SELECT REGEXP_EXTRACT('a1b2', '([a-z])([0-9])', 2)",
                )
                self.assertEqual(con.execute(duck_g2).fetchone(), ("1",))

                # Cross-dialect transpilation targets
                self.assertEqual(
                    tree_g2.sql("postgres"),
                    "SELECT REGEXP_SUBSTR('a1b2', '([a-z])([0-9])', 1, 1, '', 2)",
                )
                self.assertEqual(
                    tree_g2.sql("snowflake"),
                    "SELECT REGEXP_SUBSTR('a1b2', '([a-z])([0-9])', 1, 1, 'c', 2)",
                )
                self.assertEqual(
                    tree_g2.sql("hive"),
                    "SELECT REGEXP_EXTRACT('a1b2', '([a-z])([0-9])', 2)",
                )
                self.assertEqual(
                    tree_g2.sql("presto"),
                    "SELECT REGEXP_EXTRACT('a1b2', '([a-z])([0-9])', 2)",
                )

                # Group 0 (whole match) must NOT become Hive's default group 1
                tree_g0 = sqlglot.parse_one(
                    "SELECT REGEXP_EXTRACT('abc', 'a(b)c', 0)",
                    read=dialect,
                )
                self.assertEqual(
                    tree_g0.sql("hive"),
                    "SELECT REGEXP_EXTRACT('abc', 'a(b)c', 0)",
                )
                self.assertEqual(
                    tree_g0.sql("spark"),
                    "SELECT REGEXP_EXTRACT('abc', 'a(b)c', 0)",
                )
                duck_g0 = tree_g0.sql("duckdb")
                self.assertEqual(duck_g0, "SELECT REGEXP_EXTRACT('abc', 'a(b)c')")
                self.assertEqual(con.execute(duck_g0).fetchone(), ("abc",))

                # No match returns '' in both Doris/StarRocks and DuckDB REGEXP_EXTRACT
                duck_nomatch = sqlglot.transpile(
                    "SELECT REGEXP_EXTRACT('xyz', 'order-([0-9]+)', 1)",
                    read=dialect,
                    write="duckdb",
                )[0]
                self.assertEqual(con.execute(duck_nomatch).fetchone(), ("",))
        finally:
            con.close()

    def test_generate_doris_and_starrocks_mandatory_group_and_warnings(self) -> None:
        for dialect in ("doris", "starrocks"):
            # 2-arg DuckDB/BigQuery/Snowflake REGEXP_EXTRACT -> mandatory 3rd arg group=0
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT REGEXP_EXTRACT(s, 'a[0-9]')", read="duckdb", write=dialect
                )[0],
                "SELECT REGEXP_EXTRACT(s, 'a[0-9]', 0)",
            )
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT REGEXP_EXTRACT(s, 'a[0-9]')", read="bigquery", write=dialect
                )[0],
                "SELECT REGEXP_EXTRACT(s, 'a[0-9]', 0)",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT REGEXP_EXTRACT(s, 'a(b)c')", read="hive", write=dialect)[
                    0
                ],
                "SELECT REGEXP_EXTRACT(s, 'a(b)c', 1)",
            )

            # Unsupported position/occurrence/parameters must warn and not emit extra invalid args
            with self.assertRaises(UnsupportedError):
                sqlglot.transpile(
                    "SELECT REGEXP_SUBSTR(s, 'a(b)c', 2, 3, 'i', 1)",
                    read="snowflake",
                    write=dialect,
                    unsupported_level=ErrorLevel.RAISE,
                )
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT REGEXP_SUBSTR(s, 'a(b)c', 2, 3, 'i', 1)",
                    read="snowflake",
                    write=dialect,
                    unsupported_level=ErrorLevel.IGNORE,
                )[0],
                "SELECT REGEXP_EXTRACT(s, 'a(b)c', 1)",
            )
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT REGEXP_EXTRACT(s, 'a(b)c', 1, 'i')",
                    read="duckdb",
                    write=dialect,
                    unsupported_level=ErrorLevel.IGNORE,
                )[0],
                "SELECT REGEXP_EXTRACT(s, 'a(b)c', 1)",
            )

            # Non-mutating under copy=False
            expr = sqlglot.parse_one("SELECT REGEXP_EXTRACT(s, 'a[0-9]')", read="bigquery")
            before = repr(expr)
            self.assertEqual(
                expr.sql(dialect=dialect, copy=False),
                "SELECT REGEXP_EXTRACT(s, 'a[0-9]', 0)",
            )
            self.assertEqual(repr(expr), before)

            # Malformed 0/1-arg parsing under RAISE vs IGNORE
            with self.assertRaises(ParseError):
                sqlglot.parse_one(
                    "SELECT REGEXP_EXTRACT()", read=dialect, error_level=ErrorLevel.RAISE
                )
            with self.assertRaises(ParseError):
                sqlglot.parse_one(
                    "SELECT REGEXP_EXTRACT(s)", read=dialect, error_level=ErrorLevel.RAISE
                )
            self.assertEqual(
                sqlglot.parse_one(
                    "SELECT REGEXP_EXTRACT()", read=dialect, error_level=ErrorLevel.IGNORE
                ).sql(dialect),
                "SELECT REGEXP_EXTRACT()",
            )
            self.assertEqual(
                sqlglot.parse_one(
                    "SELECT REGEXP_EXTRACT(s)", read=dialect, error_level=ErrorLevel.IGNORE
                ).sql(dialect),
                "SELECT REGEXP_EXTRACT(s)",
            )

    def test_starrocks_regexp_extract_all(self) -> None:
        con = duckdb.connect()
        try:
            tree = sqlglot.parse_one(
                "SELECT REGEXP_EXTRACT_ALL('a1 b2 c3', '([a-z])([0-9])', 2)",
                read="starrocks",
            )
            self.assertEqual(
                tree.sql("starrocks"),
                "SELECT REGEXP_EXTRACT_ALL('a1 b2 c3', '([a-z])([0-9])', 2)",
            )
            duck_sql = tree.sql("duckdb")
            self.assertEqual(
                duck_sql,
                "SELECT REGEXP_EXTRACT_ALL('a1 b2 c3', '([a-z])([0-9])', 2)",
            )
            self.assertEqual(con.execute(duck_sql).fetchone(), (["1", "2", "3"],))

            # Transpiling from Snowflake/BigQuery/DuckDB to StarRocks keeps mandatory 3rd arg
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT REGEXP_EXTRACT_ALL('a1 a2', 'a[0-9]')",
                    read="duckdb",
                    write="starrocks",
                )[0],
                "SELECT REGEXP_EXTRACT_ALL('a1 a2', 'a[0-9]', 0)",
            )
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT REGEXP_EXTRACT_ALL('a1 a2', '(a)[0-9]')",
                    read="bigquery",
                    write="starrocks",
                )[0],
                "SELECT REGEXP_EXTRACT_ALL('a1 a2', '(a)[0-9]', 1)",
            )
            with self.assertRaises(UnsupportedError):
                sqlglot.transpile(
                    "SELECT REGEXP_SUBSTR_ALL(s, 'a(b)c', 2, 3, 'i', 1)",
                    read="snowflake",
                    write="starrocks",
                    unsupported_level=ErrorLevel.RAISE,
                )
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT REGEXP_SUBSTR_ALL(s, 'a(b)c', 2, 3, 'i', 1)",
                    read="snowflake",
                    write="starrocks",
                    unsupported_level=ErrorLevel.IGNORE,
                )[0],
                "SELECT REGEXP_EXTRACT_ALL(s, 'a(b)c', 1)",
            )
            # Malformed 0/1-arg under IGNORE does not fabricate group=0
            self.assertEqual(
                sqlglot.parse_one(
                    "SELECT REGEXP_EXTRACT_ALL()", read="starrocks", error_level=ErrorLevel.IGNORE
                ).sql("starrocks"),
                "SELECT REGEXP_EXTRACT_ALL()",
            )
        finally:
            con.close()


if __name__ == "__main__":
    unittest.main()
