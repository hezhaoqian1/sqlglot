from __future__ import annotations

import datetime
from decimal import Decimal
import typing as t
import unittest

import duckdb
import numpy as np

import sqlglot
from sqlglot import planner
from sqlglot.errors import ExecuteError
from sqlglot.executor import execute
from sqlglot.executor.env import ENV, array_all, array_any, datediff, sql_between
from sqlglot.executor.python import PythonExecutor
from sqlglot.executor.table import ensure_tables


def _normalize_rows(rows: t.Sequence[tuple[t.Any, ...]]) -> list[tuple[t.Any, ...]]:
    return [tuple(float(v) if isinstance(v, Decimal) else v for v in row) for row in rows]


class TestOptExec2EnvAndPythonGen(unittest.TestCase):
    maxDiff = None

    SCHEMA: dict[str, dict[str, str]] = {
        "t": {"a": "INT", "b": "INT", "s": "VARCHAR"},
        "u": {"k": "INT", "v": "INT"},
    }

    TABLES: dict[str, list[dict[str, t.Any]]] = {
        "t": [
            {"a": 1, "b": 10, "s": "abc"},
            {"a": 2, "b": 20, "s": "def"},
            {"a": 1, "b": 30, "s": None},
            {"a": None, "b": 5, "s": "xyz"},
        ],
        "u": [
            {"k": 1, "v": 100},
            {"k": 2, "v": None},
        ],
    }

    def setUp(self) -> None:
        self.con = duckdb.connect()
        self.con.execute(
            "CREATE TABLE t (a INT, b INT, s VARCHAR); "
            "INSERT INTO t VALUES (1, 10, 'abc'), (2, 20, 'def'), (1, 30, NULL), (NULL, 5, 'xyz');"
        )
        self.con.execute("CREATE TABLE u (k INT, v INT); INSERT INTO u VALUES (1, 100), (2, NULL);")

    def tearDown(self) -> None:
        self.con.close()

    def _assert_matches_duckdb(self, sql: str, *, ordered: bool = True) -> None:
        expected = _normalize_rows(self.con.execute(sql).fetchall())
        actual = _normalize_rows(
            execute(sql, schema=self.SCHEMA, tables=self.TABLES, dialect="duckdb").rows
        )
        if ordered:
            self.assertEqual(actual, expected, f"DuckDB mismatch for: {sql}")
        else:
            self.assertCountEqual(actual, expected, f"DuckDB mismatch for: {sql}")

    def _direct_execute(
        self, sql: str, *, env: dict[str, t.Any] | None = None, dialect: str | None = None
    ) -> list[tuple[t.Any, ...]]:
        plan = planner.Plan(sqlglot.parse_one(sql, read=dialect))
        return PythonExecutor(env=env, tables=ensure_tables(self.TABLES)).execute(plan).rows

    def test_simple_case_semantics_and_short_circuit(self) -> None:
        for sql in (
            (
                "SELECT a, CASE a WHEN 1 THEN 'one' WHEN 2 THEN 'two' ELSE 'other' END AS r "
                "FROM t ORDER BY a, b"
            ),
            (
                "SELECT CASE a WHEN 1 THEN 'one' WHEN 2 THEN 'two' ELSE 'other' END AS r "
                "FROM t GROUP BY CASE a WHEN 1 THEN 'one' WHEN 2 THEN 'two' ELSE 'other' END "
                "ORDER BY r"
            ),
            "SELECT CASE NULL WHEN NULL THEN 1 ELSE 2 END AS r",
            "SELECT CASE 1 WHEN NULL THEN 1 WHEN 1 THEN 2 ELSE 3 END AS r",
            "SELECT CASE a WHEN 1 THEN 'one' END AS r FROM t ORDER BY a, b",
        ):
            with self.subTest(sql=sql):
                self._assert_matches_duckdb(sql)

        # Direct non-optimized Plan hits _case_sql directly (without simplify rewriting simple CASE).
        self.assertEqual(
            self._direct_execute(
                "SELECT CASE t.a WHEN 1 THEN 'one' WHEN 2 THEN 'two' ELSE 'other' END FROM t"
            ),
            [("one",), ("two",), ("one",), ("other",)],
        )
        self.assertEqual(
            self._direct_execute("SELECT CASE NULL WHEN NULL THEN 1 ELSE 2 END"),
            [(2,)],
        )
        # Short-circuiting: unreached WHEN / ELSE division by zero is not evaluated.
        self.assertEqual(
            self._direct_execute("SELECT CASE 0 WHEN 0 THEN 42 ELSE 1 / 0 END"),
            [(42,)],
        )
        self.assertEqual(
            self._direct_execute("SELECT CASE 1 WHEN 1 THEN 'ok' WHEN 1 / 0 THEN 'boom' END"),
            [("ok",)],
        )
        # Simple CASE evaluates `this` once even with multiple WHEN branches.
        calls: list[int] = []

        def tick() -> int:
            calls.append(1)
            return 2

        self.assertEqual(
            self._direct_execute(
                "SELECT CASE TICK() WHEN 1 THEN 'a' WHEN 2 THEN 'b' WHEN 3 THEN 'c' END",
                env={"TICK": tick},
            ),
            [("b",)],
        )
        self.assertEqual(len(calls), 1)
        # Lambda parameter named `_case_this` is never shadowed by simple CASE codegen.
        self.assertEqual(
            self._direct_execute(
                "SELECT ARRAY_ANY([1, 2], _case_this -> CASE 1 WHEN 1 THEN _case_this = 2 ELSE FALSE END)"
            ),
            [(True,)],
        )

    def test_parameterized_cast_and_null_unary_ops(self) -> None:
        for sql in (
            "SELECT CAST('hello' AS VARCHAR(3)) AS r",
            "SELECT CAST(123 AS VARCHAR(10)) AS r",
            "SELECT CAST('12.34' AS DECIMAL(10, 2)) AS r",
            "SELECT CAST(1.5 AS DECIMAL(10, 2)) AS r",
            "SELECT CAST(1.9 AS DECIMAL) AS r",
            "SELECT CAST(NULL AS DECIMAL(10, 2)) AS r",
            "SELECT CAST('2022-01-02 05:30:00' AS TIMESTAMP) AS r",
            "SELECT CAST('2022-01-02 05:30:00' AS DATE) AS r",
            "SELECT -a AS neg_a, +a AS pos_a FROM t ORDER BY t.a, t.b",
            "SELECT ~a AS inv_a FROM t ORDER BY t.a, t.b",
        ):
            with self.subTest(sql=sql):
                self._assert_matches_duckdb(sql)

        with self.assertRaises(ExecuteError) as ctx:
            execute("SELECT CAST('foo' AS regclass)", dialect="postgres")
        self.assertIsInstance(ctx.exception.__cause__, NotImplementedError)

    def test_numpy_scalar_three_valued_logic(self) -> None:
        self.assertIs(sql_between(np.int64(1), np.int64(5), np.int64(10)), False)
        self.assertIs(sql_between(np.int64(1), np.int64(5), None), False)
        self.assertIs(sql_between(np.int64(10), None, np.int64(5)), False)
        self.assertIsNone(sql_between(np.int64(5), np.int64(1), None))
        self.assertIs(sql_between(np.int64(3), np.int64(5), np.int64(1), True), True)
        self.assertIsNone(sql_between(np.int64(1), np.int64(5), None, True))

        self.assertIsNone(
            array_any([np.int64(1), None], lambda x: None if x is None else x == np.int64(2))
        )
        self.assertIs(
            array_any([np.int64(1), None], lambda x: None if x is None else x == np.int64(1)),
            True,
        )
        self.assertIsNone(
            array_all([np.int64(1), None], lambda x: None if x is None else x == np.int64(1))
        )
        self.assertIs(
            array_all([np.int64(1), None], lambda x: None if x is None else x == np.int64(2)),
            False,
        )
        self.assertIsNone(array_any([np.int64(1), None], lambda x: ENV["EQ"](x, np.int64(2))))
        self.assertIsNone(array_all([np.int64(1), None], lambda x: ENV["EQ"](x, np.int64(1))))

        np_tables: dict[str, list[dict[str, t.Any]]] = {
            "n": [{"x": np.int64(1)}, {"x": np.int64(5)}, {"x": np.int64(10)}, {"x": None}]
        }
        plan = planner.Plan(sqlglot.parse_one("SELECT n.x BETWEEN 5 AND NULL FROM n"))
        rows = PythonExecutor(tables=ensure_tables(np_tables)).execute(plan).rows
        self.assertEqual(rows, [(False,), (None,), (None,), (None,)])

    def test_left_and_right_bounds_vs_duckdb(self) -> None:
        for sql in (
            "SELECT RIGHT('abc', 0) AS r",
            "SELECT RIGHT('abc', 2) AS r",
            "SELECT RIGHT('abc', 10) AS r",
            "SELECT RIGHT('abc', -1) AS r",
            "SELECT RIGHT('abc', -3) AS r",
            "SELECT RIGHT('abc', -5) AS r",
            "SELECT RIGHT(NULL, 2) AS r",
            "SELECT RIGHT('abc', NULL) AS r",
            "SELECT LEFT('abc', 0) AS r",
            "SELECT LEFT('abc', 2) AS r",
            "SELECT LEFT('abc', 10) AS r",
            "SELECT LEFT('abc', -1) AS r",
            "SELECT LEFT('abc', -3) AS r",
            "SELECT LEFT('abc', -5) AS r",
            "SELECT LEFT(NULL, 2) AS r",
            "SELECT LEFT('abc', NULL) AS r",
        ):
            with self.subTest(sql=sql):
                self._assert_matches_duckdb(sql)

    def test_concat_ws_null_skipping_vs_duckdb(self) -> None:
        for sql in (
            "SELECT CONCAT_WS(',', 'a', NULL, 'b') AS r",
            "SELECT CONCAT_WS(',', NULL, NULL) AS r",
            "SELECT CONCAT_WS(NULL, 'a', 'b') AS r",
            "SELECT CONCAT_WS('-', 'a', 1, NULL, 'b') AS r",
            "SELECT CONCAT_WS(',', 'only') AS r",
        ):
            with self.subTest(sql=sql):
                self._assert_matches_duckdb(sql)

    def test_array_any_and_array_all_three_valued_logic(self) -> None:
        cases = (
            ("SELECT ARRAY_ANY([1, NULL], x -> x = 2)", [(None,)]),
            ("SELECT ARRAY_ANY([1, NULL], x -> x = 1)", [(True,)]),
            ("SELECT ARRAY_ANY([1, 3], x -> x = 2)", [(False,)]),
            ("SELECT ARRAY_ANY([NULL], x -> x = 1)", [(None,)]),
            ("SELECT ARRAY_ANY([], x -> x = 1)", [(False,)]),
            ("SELECT ARRAY_ANY(NULL, x -> x = 1)", [(None,)]),
            ("SELECT ARRAY_ALL([1, NULL], x -> x = 1)", [(None,)]),
            ("SELECT ARRAY_ALL([1, NULL], x -> x = 2)", [(False,)]),
            ("SELECT ARRAY_ALL([1, 1], x -> x = 1)", [(True,)]),
            ("SELECT ARRAY_ALL([NULL], x -> x = 1)", [(None,)]),
            ("SELECT ARRAY_ALL([], x -> x = 1)", [(True,)]),
            ("SELECT ARRAY_ALL(NULL, x -> x = 1)", [(None,)]),
            # Short-circuiting avoids division by zero on later elements.
            ("SELECT ARRAY_ANY([1, 0], x -> 10 / x = 10)", [(True,)]),
            ("SELECT ARRAY_ALL([2, 0], x -> 10 / x = 10)", [(False,)]),
        )
        for sql, expected in cases:
            with self.subTest(sql=sql):
                self.assertEqual(execute(sql).rows, expected)

    def test_between_and_between_symmetric_three_valued_logic(self) -> None:
        for sql in (
            "SELECT 1 BETWEEN 5 AND NULL AS r",
            "SELECT NOT (1 BETWEEN 5 AND NULL) AS r",
            "SELECT 10 BETWEEN NULL AND 5 AS r",
            "SELECT NOT (10 BETWEEN NULL AND 5) AS r",
            "SELECT 5 BETWEEN 1 AND NULL AS r",
            "SELECT 5 BETWEEN NULL AND 10 AS r",
            "SELECT NULL BETWEEN 1 AND 5 AS r",
            "SELECT 3 BETWEEN 1 AND 5 AS r",
            "SELECT 3 BETWEEN 5 AND 1 AS r",
        ):
            with self.subTest(sql=sql):
                self._assert_matches_duckdb(sql)

        # Direct non-optimized execution hits ENV["BETWEEN"] directly (including SYMMETRIC).
        direct_cases = (
            ("SELECT 1 BETWEEN 5 AND NULL", [(False,)]),
            ("SELECT NOT (1 BETWEEN 5 AND NULL)", [(True,)]),
            ("SELECT 10 BETWEEN NULL AND 5", [(False,)]),
            ("SELECT NOT (10 BETWEEN NULL AND 5)", [(True,)]),
            ("SELECT 5 BETWEEN 1 AND NULL", [(None,)]),
            ("SELECT 5 BETWEEN NULL AND 10", [(None,)]),
            ("SELECT NULL BETWEEN 1 AND 5", [(None,)]),
            ("SELECT 3 BETWEEN SYMMETRIC 5 AND 1", [(True,)]),
            ("SELECT 3 BETWEEN SYMMETRIC 1 AND 5", [(True,)]),
            ("SELECT 0 BETWEEN SYMMETRIC 5 AND 1", [(False,)]),
            ("SELECT 1 BETWEEN SYMMETRIC 5 AND NULL", [(None,)]),
            ("SELECT 10 BETWEEN SYMMETRIC NULL AND 5", [(None,)]),
            ("SELECT NULL BETWEEN SYMMETRIC 1 AND 5", [(None,)]),
        )
        for sql, expected in direct_cases:
            with self.subTest(sql=sql):
                self.assertEqual(self._direct_execute(sql), expected)

    def test_datediff_units_and_boundary_semantics_vs_duckdb(self) -> None:
        for sql in (
            "SELECT DATEDIFF('day', DATE '2022-01-01', DATE '2022-01-03') AS r",
            "SELECT DATEDIFF('day', DATE '2022-01-03', DATE '2022-01-01') AS r",
            "SELECT DATEDIFF('day', TIMESTAMP '2022-01-01 23:59:59', TIMESTAMP '2022-01-02 00:00:01') AS r",
            "SELECT DATEDIFF('hour', TIMESTAMP '2022-01-01 00:00:00', TIMESTAMP '2022-01-02 05:30:00') AS r",
            "SELECT DATEDIFF('hour', TIMESTAMP '2022-01-01 00:59:59', TIMESTAMP '2022-01-01 01:00:00') AS r",
            "SELECT DATEDIFF('hour', TIMESTAMP '2022-01-02 05:30:00', TIMESTAMP '2022-01-01 00:00:00') AS r",
            "SELECT DATEDIFF('hour', DATE '2022-01-01', TIMESTAMP '2022-01-01 05:00:00') AS r",
            "SELECT DATEDIFF('minute', TIMESTAMP '2022-01-01 00:00:00', TIMESTAMP '2022-01-01 02:30:00') AS r",
            "SELECT DATEDIFF('minute', TIMESTAMP '2022-01-01 00:00:59', TIMESTAMP '2022-01-01 00:01:00') AS r",
            "SELECT DATEDIFF('second', TIMESTAMP '2022-01-01 00:00:00', TIMESTAMP '2022-01-01 00:01:30') AS r",
            "SELECT DATEDIFF('second', TIMESTAMP '2022-01-01 00:00:00.999', TIMESTAMP '2022-01-01 00:00:01.000') AS r",
            "SELECT DATEDIFF('millisecond', TIMESTAMP '2022-01-01 00:00:00.000', TIMESTAMP '2022-01-01 00:00:01.250') AS r",
            "SELECT DATEDIFF('millisecond', TIMESTAMP '2022-01-01 00:00:00.000999', TIMESTAMP '2022-01-01 00:00:00.001000') AS r",
            "SELECT DATEDIFF('microsecond', TIMESTAMP '2022-01-01 00:00:00.000000', TIMESTAMP '2022-01-01 00:00:00.001500') AS r",
            "SELECT DATEDIFF('month', DATE '2022-01-31', DATE '2022-02-01') AS r",
            "SELECT DATEDIFF('month', DATE '2021-11-15', DATE '2023-02-01') AS r",
            "SELECT DATEDIFF('month', DATE '2022-03-01', DATE '2022-01-31') AS r",
            "SELECT DATEDIFF('quarter', DATE '2022-03-31', DATE '2022-04-01') AS r",
            "SELECT DATEDIFF('quarter', DATE '2021-10-01', DATE '2023-01-01') AS r",
            "SELECT DATEDIFF('year', DATE '2022-12-31', DATE '2023-01-01') AS r",
            "SELECT DATEDIFF('year', DATE '2025-01-01', DATE '2022-12-31') AS r",
            "SELECT DATEDIFF('week', DATE '2022-01-01', DATE '2022-01-07') AS r",
            "SELECT DATEDIFF('week', DATE '2022-01-01', DATE '2022-01-08') AS r",
            "SELECT DATEDIFF('week', DATE '2022-01-10', DATE '2022-01-03') AS r",
            "SELECT DATEDIFF('week', DATE '2022-01-09', DATE '2022-01-03') AS r",
            "SELECT DATEDIFF('w', DATE '2022-01-01', DATE '2022-01-08') AS r",
            "SELECT DATEDIFF('week', TIMESTAMP '2022-01-01 23:59:59', TIMESTAMP '2022-01-08 00:00:01') AS r",
            "SELECT DATEDIFF('week', TIMESTAMP '2022-01-02 23:59:59', TIMESTAMP '2022-01-03 00:00:01') AS r",
            "SELECT DATEDIFF('day', NULL, DATE '2022-01-03') AS r",
        ):
            with self.subTest(sql=sql):
                self._assert_matches_duckdb(sql)

        # Cross-dialect WeekStart (BigQuery/TSQL), boundary WEEK (Snowflake), and elapsed (Presto).
        for dialect, sql, expected in (
            ("bigquery", "SELECT DATE_DIFF(DATE '2022-01-02', DATE '2022-01-01', WEEK)", [(1,)]),
            ("bigquery", "SELECT DATE_DIFF(DATE '2022-01-03', DATE '2022-01-01', WEEK)", [(1,)]),
            (
                "bigquery",
                "SELECT DATE_DIFF(DATE '2022-01-02', DATE '2022-01-01', WEEK(MONDAY))",
                [(0,)],
            ),
            (
                "bigquery",
                "SELECT DATE_DIFF(DATE '2022-01-03', DATE '2022-01-01', WEEK(MONDAY))",
                [(1,)],
            ),
            (
                "tsql",
                "SELECT DATEDIFF(WEEK, CAST('2022-01-01' AS DATE), CAST('2022-01-02' AS DATE))",
                [(1,)],
            ),
            (
                "tsql",
                "SELECT DATEDIFF(WEEK, CAST('2022-01-02' AS DATE), CAST('2022-01-03' AS DATE))",
                [(0,)],
            ),
            ("snowflake", "SELECT DATEDIFF('week', DATE '2022-01-01', DATE '2022-01-02')", [(0,)]),
            ("snowflake", "SELECT DATEDIFF('week', DATE '2022-01-01', DATE '2022-01-03')", [(1,)]),
            (
                "presto",
                "SELECT DATE_DIFF('day', TIMESTAMP '2022-01-01 23:59:59', TIMESTAMP '2022-01-02 00:00:01')",
                [(0,)],
            ),
            (
                "presto",
                "SELECT DATE_DIFF('day', TIMESTAMP '2022-01-01 00:00:00', TIMESTAMP '2022-01-02 00:00:00')",
                [(1,)],
            ),
            (
                "presto",
                "SELECT DATE_DIFF('week', TIMESTAMP '2022-01-01 23:59:59', TIMESTAMP '2022-01-08 00:00:01')",
                [(0,)],
            ),
            (
                "presto",
                "SELECT DATE_DIFF('week', TIMESTAMP '2022-01-01 00:00:00', TIMESTAMP '2022-01-08 00:00:00')",
                [(1,)],
            ),
        ):
            with self.subTest(dialect=dialect, sql=sql):
                self.assertEqual(execute(sql, dialect=dialect).rows, expected)

        # Elapsed (date_part_boundary=False) unit semantics and NULL unit handling.
        self.assertEqual(
            datediff(
                datetime.datetime(2022, 1, 1, 1, 0, 0),
                datetime.datetime(2022, 1, 1, 0, 59, 59),
                "HOUR",
                False,
            ),
            0,
        )
        self.assertEqual(
            datediff(datetime.date(2022, 2, 1), datetime.date(2022, 1, 31), "MONTH", False),
            0,
        )
        self.assertEqual(
            datediff(datetime.date(2023, 1, 1), datetime.date(2022, 12, 31), "YEAR", False),
            0,
        )
        self.assertIsNone(
            datediff(datetime.date(2022, 1, 3), datetime.date(2022, 1, 1), None, True)
        )

    def test_struct_preserves_null_values_and_drops_null_keys(self) -> None:
        self._assert_matches_duckdb("SELECT {'a': 1, 'b': NULL} AS r")
        self.assertEqual(
            execute("SELECT STRUCT('a', 1, 'b', NULL) AS r").rows,
            [({"a": 1, "b": None},)],
        )
        self.assertEqual(
            execute("SELECT STRUCT('foo', 'bar', NULL, NULL) AS r").rows,
            [({"foo": "bar"},)],
        )
        self.assertEqual(
            execute("SELECT STRUCT(1 AS a, NULL AS b) AS r", dialect="bigquery").rows,
            [({"a": 1, "b": None},)],
        )

    def test_aggregate_distinct_and_sort_alias_collisions_vs_duckdb(self) -> None:
        for sql, ordered in (
            ("SELECT a, SUM(b) AS a FROM t GROUP BY a ORDER BY a", True),
            ("SELECT a, SUM(b) AS a FROM t GROUP BY a ORDER BY t.a", True),
            ("SELECT SUM(b) AS a FROM t GROUP BY a ORDER BY a", True),
            ("SELECT a, SUM(b) AS _g0 FROM t GROUP BY a ORDER BY a", True),
            ("SELECT a, SUM(b) AS s, MAX(b) AS s FROM t GROUP BY a ORDER BY a", True),
            ("SELECT a, SUM(b) AS _h_0 FROM t GROUP BY a HAVING COUNT(*) > 0 ORDER BY a", True),
            (
                "SELECT a, SUM(b) AS _o_0_0 FROM t GROUP BY a ORDER BY COUNT(*) DESC, a",
                True,
            ),
            ("SELECT DISTINCT 1 AS x, 2 AS x", True),
            ("SELECT DISTINCT a AS x, b AS x FROM t ORDER BY a, b", True),
            ("SELECT DISTINCT a AS x, b AS x FROM t ORDER BY x", True),
            ("SELECT DISTINCT a AS x, b AS x FROM t ORDER BY -x", True),
            ("SELECT DISTINCT a AS x, b AS x FROM t ORDER BY x + 1", True),
            ("SELECT DISTINCT a AS x, b AS x, b AS _d0 FROM t ORDER BY -_d0", True),
            (
                "SELECT DISTINCT a AS x, b AS x FROM t "
                "ORDER BY (SELECT MAX(x) FROM (SELECT 1 AS x)), a, b",
                True,
            ),
            ("SELECT DISTINCT a, a FROM t ORDER BY a", True),
            ("SELECT DISTINCT a + 1 AS x, b AS x FROM t ORDER BY a + 1, b", True),
            ("SELECT DISTINCT a, SUM(b) AS a FROM t GROUP BY a ORDER BY a", True),
            ("SELECT DISTINCT a AS _o_0 FROM t ORDER BY b", False),
            ("SELECT DISTINCT a AS b, b AS a FROM t ORDER BY t.a, t.b", True),
            ("SELECT DISTINCT a AS b, b AS a FROM t ORDER BY a, b", True),
            ("SELECT a AS b, b AS a FROM t ORDER BY t.a, t.b", True),
            ("SELECT a AS b, b AS a FROM t ORDER BY a, b", True),
            ("SELECT -a AS a, b FROM t ORDER BY t.a, t.b", True),
            ("SELECT t.a AS k, u.k AS a FROM t JOIN u ON t.a = u.k ORDER BY t.a, t.b", True),
        ):
            with self.subTest(sql=sql):
                self._assert_matches_duckdb(sql, ordered=ordered)


if __name__ == "__main__":
    unittest.main()
