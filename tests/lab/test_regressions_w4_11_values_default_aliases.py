import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import ErrorLevel, exp
from sqlglot.dialects.dialect import Dialect
from sqlglot.helper import logger as helper_logger
from sqlglot.optimizer import optimize
from sqlglot.optimizer.qualify import qualify


class TestW411ValuesDefaultAliases(unittest.TestCase):
    def test_duckdb_values_default_aliases_and_live_parity(self) -> None:
        con = duckdb.connect()
        try:
            cases = [
                ("SELECT * FROM (VALUES (1, 2))", ["col0", "col1"], [(1, 2)]),
                ("SELECT col0, col1 FROM (VALUES (1, 2))", ["col0", "col1"], [(1, 2)]),
                (
                    "SELECT v.col0, v.col1 FROM (VALUES (1, 2), (3, 4)) AS v ORDER BY v.col0",
                    ["col0", "col1"],
                    [(1, 2), (3, 4)],
                ),
                (
                    "SELECT col0 FROM (VALUES (42)) AS v",
                    ["col0"],
                    [(42,)],
                ),
                (
                    "SELECT a, b FROM (VALUES (1, 2), (3, 4)) AS v(a, b) ORDER BY a",
                    ["a", "b"],
                    [(1, 2), (3, 4)],
                ),
                (
                    "SELECT * FROM (VALUES (1, 'a'), (2, 'b')) AS v WHERE col0 > 1",
                    ["col0", "col1"],
                    [(2, "b")],
                ),
            ]
            for query, expected_cols, expected_rows in cases:
                with self.subTest(query=query):
                    orig_cur = con.execute(query)
                    orig_cols = [d[0] for d in orig_cur.description]
                    orig_rows = orig_cur.fetchall()
                    self.assertEqual(orig_cols, expected_cols)
                    self.assertEqual(orig_rows, expected_rows)

                    opt_sql = optimize(query, dialect="duckdb").sql(
                        "duckdb", unsupported_level=ErrorLevel.RAISE
                    )
                    opt_cur = con.execute(opt_sql)
                    opt_cols = [d[0] for d in opt_cur.description]
                    opt_rows = opt_cur.fetchall()
                    self.assertEqual(opt_cols, orig_cols)
                    self.assertEqual(opt_rows, orig_rows)
        finally:
            con.close()

        self.assertEqual(
            qualify(
                sqlglot.parse_one("SELECT * FROM (VALUES (1, 2))", read="duckdb"),
                dialect="duckdb",
            ).sql("duckdb"),
            'SELECT "_0"."col0" AS "col0", "_0"."col1" AS "col1" FROM (VALUES (1, 2)) AS "_0"("col0", "col1")',
        )

    def test_sqlite_values_default_aliases_and_live_parity(self) -> None:
        con = sqlite3.connect(":memory:")
        try:
            cases = [
                ("SELECT * FROM (VALUES (1, 2))", ["column1", "column2"], [(1, 2)]),
                ("SELECT column1, column2 FROM (VALUES (1, 2))", ["column1", "column2"], [(1, 2)]),
                (
                    "SELECT v.column1, v.column2 FROM (VALUES (1, 2), (3, 4)) AS v ORDER BY v.column1",
                    ["column1", "column2"],
                    [(1, 2), (3, 4)],
                ),
                (
                    "SELECT column1 FROM (VALUES (42)) AS v",
                    ["column1"],
                    [(42,)],
                ),
                (
                    "SELECT * FROM (VALUES (1, 'a'), (2, 'b')) AS v WHERE column1 > 1",
                    ["column1", "column2"],
                    [(2, "b")],
                ),
                (
                    "WITH t(a, b) AS (VALUES (1, 2), (3, 4)) SELECT a, b FROM t ORDER BY a",
                    ["a", "b"],
                    [(1, 2), (3, 4)],
                ),
            ]
            for query, expected_cols, expected_rows in cases:
                with self.subTest(query=query):
                    orig_cur = con.execute(query)
                    orig_cols = [d[0] for d in orig_cur.description]
                    orig_rows = orig_cur.fetchall()
                    self.assertEqual(orig_cols, expected_cols)
                    self.assertEqual(orig_rows, expected_rows)

                    opt_sql = optimize(query, dialect="sqlite").sql(
                        "sqlite", unsupported_level=ErrorLevel.RAISE
                    )
                    opt_cur = con.execute(opt_sql)
                    opt_cols = [d[0] for d in opt_cur.description]
                    opt_rows = opt_cur.fetchall()
                    self.assertEqual(opt_cols, orig_cols)
                    self.assertEqual(opt_rows, orig_rows)
        finally:
            con.close()

        self.assertEqual(
            qualify(
                sqlglot.parse_one("SELECT * FROM (VALUES (1, 2))", read="sqlite"),
                dialect="sqlite",
            ).sql("sqlite", unsupported_level=ErrorLevel.RAISE),
            'SELECT "_0"."column1" AS "column1", "_0"."column2" AS "column2" FROM (VALUES (1, 2)) AS "_0"',
        )

    def test_sqlite_non_default_values_column_alias_still_warns(self) -> None:
        with self.assertLogs(helper_logger) as cm:
            sql = sqlglot.parse_one(
                "SELECT * FROM (VALUES (1, 2)) AS v(a, b)", read="postgres"
            ).sql("sqlite")
        self.assertEqual(sql, "SELECT * FROM (VALUES (1, 2)) AS v")
        self.assertTrue(
            any("Named columns are not supported in table alias." in msg for msg in cm.output)
        )

        # Case-mismatching explicit uppercase aliases also still warn in SQLite.
        with self.assertLogs(helper_logger) as cm_case:
            sql_case = sqlglot.parse_one(
                'SELECT * FROM (VALUES (1, 2)) AS v("COLUMN1", "COLUMN2")', read="postgres"
            ).sql("sqlite")
        self.assertEqual(sql_case, "SELECT * FROM (VALUES (1, 2)) AS v")
        self.assertTrue(
            any("Named columns are not supported in table alias." in msg for msg in cm_case.output)
        )

    def test_postgres_and_subclasses_values_default_aliases(self) -> None:
        for dialect in ("postgres", "risingwave", "materialize"):
            with self.subTest(dialect=dialect):
                self.assertEqual(
                    qualify(
                        sqlglot.parse_one("SELECT * FROM (VALUES (1, 2))", read=dialect),
                        dialect=dialect,
                    ).sql(dialect),
                    'SELECT "_0"."column1" AS "column1", "_0"."column2" AS "column2" FROM (VALUES (1, 2)) AS "_0"("column1", "column2")',
                )
                self.assertEqual(
                    optimize(
                        "SELECT v.column1, v.column2 FROM (VALUES (1, 2), (3, 4)) AS v",
                        dialect=dialect,
                    ).sql(dialect),
                    'SELECT "v"."column1" AS "column1", "v"."column2" AS "column2" FROM (VALUES (1, 2), (3, 4)) AS "v"("column1", "column2")',
                )
                # Explicit column aliases remain respected.
                self.assertEqual(
                    optimize(
                        "SELECT v.a, v.b FROM (VALUES (1, 2)) AS v(a, b)",
                        dialect=dialect,
                    ).sql(dialect),
                    'SELECT "v"."a" AS "a", "v"."b" AS "b" FROM (VALUES (1, 2)) AS "v"("a", "b")',
                )

    def test_base_dialect_and_empty_values_edge_cases(self) -> None:
        # Base dialect preserves _col_0, _col_1 convention.
        self.assertEqual(
            qualify(sqlglot.parse_one("SELECT * FROM (VALUES (1, 2))")).sql(),
            'SELECT "_0"."_col_0" AS "_col_0", "_0"."_col_1" AS "_col_1" FROM (VALUES (1, 2)) AS "_0"("_col_0", "_col_1")',
        )

        # Empty malformed VALUES node returns [] cleanly on updated dialects.
        empty_values = exp.Values(expressions=[])
        for dialect in ("duckdb", "sqlite", "postgres"):
            with self.subTest(dialect=dialect):
                self.assertEqual(
                    Dialect.get_or_raise(dialect).generate_values_aliases(empty_values), []
                )


if __name__ == "__main__":
    unittest.main()
