from __future__ import annotations

import math
import typing as t
import unittest

import duckdb
import numpy as np

import sqlglot
from sqlglot import planner
from sqlglot.errors import ExecuteError
from sqlglot.executor import execute
from sqlglot.executor.env import ENV, null_safe_eq
from sqlglot.executor.python import PythonExecutor
from sqlglot.executor.table import Table


def _normalize_value(val: t.Any) -> t.Any:
    if isinstance(val, float) and math.isnan(val):
        return ("__NAN__",)
    if isinstance(val, list):
        return [_normalize_value(v) for v in val]
    if isinstance(val, dict):
        return {k: _normalize_value(v) for k, v in val.items()}
    if isinstance(val, tuple):
        return tuple(_normalize_value(v) for v in val)
    return val


def _normalize_rows(rows: list[tuple[t.Any, ...]]) -> list[tuple[t.Any, ...]]:
    return [tuple(_normalize_value(v) for v in row) for row in rows]


class TestOptExec8EnvGenPlanner(unittest.TestCase):
    def setUp(self) -> None:
        self.dcon = duckdb.connect()
        self.dcon.execute(
            """
            CREATE TABLE t (id INT, a INT, b INT, s VARCHAR, d DOUBLE);
            INSERT INTO t VALUES
              (1, 1, 1, 'a_b', 1.0),
              (2, 1, NULL, 'a%b', 2.0),
              (3, NULL, 1, 'axb', NULL),
              (4, NULL, NULL, 'a\\b', CAST('NaN' AS DOUBLE)),
              (5, 0, 2, 'false', 3.0);

            CREATE TABLE ta (id INT, arr INT[], st STRUCT(k INT));
            INSERT INTO ta VALUES
              (1, [1, 2], {'k': 1}),
              (2, [1, 2], {'k': 1}),
              (3, [1, 3], {'k': 2}),
              (4, NULL, NULL);

            CREATE TABLE b (
              id INT,
              flag BOOLEAN,
              n INT,
              d DOUBLE,
              st STRUCT(k INT),
              arr INT[]
            );
            INSERT INTO b VALUES
              (1, TRUE, 1, CAST('NaN' AS DOUBLE), {'k': 2}, [1, NULL]),
              (2, FALSE, 0, 1.0, {'k': 1}, [1, NULL]),
              (3, NULL, NULL, CAST('NaN' AS DOUBLE), {'k': 3}, [2, 3]),
              (4, TRUE, 2, 5.0, NULL, NULL);
            """
        )

        self.tables: dict[str, list[dict[str, t.Any]]] = {
            "t": [
                {"id": 1, "a": 1, "b": 1, "s": "a_b", "d": 1.0},
                {"id": 2, "a": 1, "b": None, "s": "a%b", "d": 2.0},
                {"id": 3, "a": None, "b": 1, "s": "axb", "d": None},
                {"id": 4, "a": None, "b": None, "s": "a\\b", "d": float("nan")},
                {"id": 5, "a": 0, "b": 2, "s": "false", "d": 3.0},
            ],
            "ta": [
                {"id": 1, "arr": [1, 2], "st": {"k": 1}},
                {"id": 2, "arr": [1, 2], "st": {"k": 1}},
                {"id": 3, "arr": [1, 3], "st": {"k": 2}},
                {"id": 4, "arr": None, "st": None},
            ],
            "b": [
                {
                    "id": 1,
                    "flag": True,
                    "n": 1,
                    "d": float("nan"),
                    "st": {"k": 2},
                    "arr": [1, None],
                },
                {
                    "id": 2,
                    "flag": False,
                    "n": 0,
                    "d": 1.0,
                    "st": {"k": 1},
                    "arr": [1, None],
                },
                {
                    "id": 3,
                    "flag": None,
                    "n": None,
                    "d": float("nan"),
                    "st": {"k": 3},
                    "arr": [2, 3],
                },
                {
                    "id": 4,
                    "flag": True,
                    "n": 2,
                    "d": 5.0,
                    "st": None,
                    "arr": None,
                },
            ],
        }
        self.schema: dict[str, dict[str, str]] = {
            "t": {"id": "INT", "a": "INT", "b": "INT", "s": "VARCHAR", "d": "DOUBLE"},
            "ta": {"id": "INT", "arr": "ARRAY<INT>", "st": "STRUCT<k INT>"},
            "b": {
                "id": "INT",
                "flag": "BOOLEAN",
                "n": "INT",
                "d": "DOUBLE",
                "st": "STRUCT<k INT>",
                "arr": "ARRAY<INT>",
            },
        }

    def tearDown(self) -> None:
        self.dcon.close()

    def _assert_matches_duckdb(
        self,
        sql: str,
        *,
        expected_override: list[tuple[t.Any, ...]] | None = None,
        dialect: str | None = None,
    ) -> None:
        duck_rows = (
            expected_override
            if expected_override is not None
            else self.dcon.execute(sql).fetchall()
        )
        exec_rows = execute(sql, schema=self.schema, tables=self.tables, dialect=dialect).rows
        self.assertEqual(
            _normalize_rows(exec_rows),
            _normalize_rows(duck_rows),
            f"Mismatch for SQL: {sql}",
        )

    def test_1_null_safe_eq_and_neq(self) -> None:
        for sql in (
            "SELECT id, a IS NOT DISTINCT FROM b AS r FROM t ORDER BY id",
            "SELECT id, a IS DISTINCT FROM b AS r FROM t ORDER BY id",
            "SELECT id FROM t WHERE a IS NOT DISTINCT FROM b ORDER BY id",
            "SELECT id FROM t WHERE a IS DISTINCT FROM b ORDER BY id",
            "SELECT CAST('NaN' AS DOUBLE) IS NOT DISTINCT FROM CAST('NaN' AS DOUBLE) AS r1, "
            "[1, NULL] IS NOT DISTINCT FROM [1, NULL] AS r2, "
            "[1, NULL] IS DISTINCT FROM [1, 2] AS r3",
        ):
            with self.subTest(sql=sql):
                self._assert_matches_duckdb(sql)

        # MySQL/Spark `<=>` operator parses to NullSafeEQ
        expected = self.dcon.execute(
            "SELECT id, a IS NOT DISTINCT FROM b AS r FROM t ORDER BY id"
        ).fetchall()
        exec_rows = execute(
            "SELECT id, a <=> b AS r FROM t ORDER BY id",
            schema=self.schema,
            tables=self.tables,
            dialect="mysql",
        ).rows
        self.assertEqual(exec_rows, expected)

        # Nested NaN inside list/dict, key-order-independent struct, and JOIN ON IS NOT DISTINCT FROM
        for sql in (
            "SELECT [1, CAST('NaN' AS DOUBLE)] IS NOT DISTINCT FROM [1, CAST('NaN' AS DOUBLE)] AS r1, "
            "{'k': CAST('NaN' AS DOUBLE)} IS NOT DISTINCT FROM {'k': CAST('NaN' AS DOUBLE)} AS r2, "
            "{'k': NULL} IS NOT DISTINCT FROM {'k': NULL} AS r3, "
            "{'k': NULL} IS DISTINCT FROM {'k': 1} AS r4",
            "SELECT MAP([CAST('NaN' AS DOUBLE)], [1]) IS NOT DISTINCT FROM "
            "MAP([CAST('NaN' AS DOUBLE)], [1]) AS r1, "
            "MAP([CAST('NaN' AS DOUBLE)], [1]) IS DISTINCT FROM "
            "MAP([CAST('NaN' AS DOUBLE)], [1]) AS r2, "
            "MAP([CAST('NaN' AS DOUBLE)], [[1, CAST('NaN' AS DOUBLE)]]) IS NOT DISTINCT FROM "
            "MAP([CAST('NaN' AS DOUBLE)], [[1, CAST('NaN' AS DOUBLE)]]) AS r3, "
            "MAP([CAST('NaN' AS DOUBLE)], [1]) IS NOT DISTINCT FROM "
            "MAP([CAST('NaN' AS DOUBLE)], [2]) AS r4",
            "SELECT t1.id, t2.id AS id2 FROM t AS t1 JOIN t AS t2 "
            "ON t1.a IS NOT DISTINCT FROM t2.b ORDER BY t1.id, id2",
        ):
            with self.subTest(extra_sql=sql):
                self._assert_matches_duckdb(sql)

        self.assertTrue(
            null_safe_eq({(1, float("nan")): [float("nan")]}, {(1, float("nan")): [float("nan")]})
        )
        self.assertFalse(
            null_safe_eq({float("nan"): 1, float("nan"): 2}, {float("nan"): 1, float("nan"): 1})
        )

    def test_2_like_and_ilike_with_escape(self) -> None:
        for sql in (
            r"SELECT id FROM t WHERE s LIKE 'a!_b' ESCAPE '!' ORDER BY id",
            r"SELECT id FROM t WHERE s LIKE 'a!%b' ESCAPE '!' ORDER BY id",
            r"SELECT id FROM t WHERE s ILIKE 'A!_B' ESCAPE '!' ORDER BY id",
            r"SELECT id FROM t WHERE s LIKE 'a\\%b' ESCAPE '\' ORDER BY id",
            r"SELECT id FROM t WHERE s NOT LIKE 'a!_b' ESCAPE '!' ORDER BY id",
            r"SELECT 'a!b' LIKE 'a!!b' ESCAPE '!' AS r1, 'a.b' LIKE 'a.b' ESCAPE '!' AS r2, "
            r"'axb' LIKE 'a.b' ESCAPE '!' AS r3, NULL LIKE 'a!_b' ESCAPE '!' AS r4, "
            r"'a_b' LIKE NULL ESCAPE '!' AS r5",
            r"SELECT id FROM t WHERE s NOT ILIKE 'A!_B' ESCAPE '!' ORDER BY id",
            r"SELECT 'a_b' LIKE 'a!_b' ESCAPE NULL AS r1, 'a_b' NOT LIKE 'a!_b' ESCAPE NULL AS r2, "
            r"'a_b' LIKE 'a_b' ESCAPE '' AS r3, 'a[0]+b' LIKE 'a[0]+b' ESCAPE '!' AS r4",
        ):
            with self.subTest(sql=sql):
                self._assert_matches_duckdb(sql)

        for bad_sql in (
            "SELECT 'a_b' LIKE 'a!_b' ESCAPE '!!'",
            "SELECT 'a!' LIKE 'a!' ESCAPE '!'",
        ):
            with self.subTest(bad_sql=bad_sql):
                with self.assertRaises(ExecuteError) as ctx:
                    execute(bad_sql)
                self.assertIsInstance(ctx.exception.__cause__, ValueError)

    def test_3_is_non_null_rhs_including_numpy_bool(self) -> None:
        for sql in (
            "SELECT id, flag IS TRUE AS r1, flag IS FALSE AS r2, "
            "flag IS NOT TRUE AS r3, flag IS NOT FALSE AS r4 FROM b ORDER BY id",
            "SELECT id, flag IS UNKNOWN AS r1, flag IS NOT UNKNOWN AS r2 FROM b ORDER BY id",
        ):
            with self.subTest(sql=sql):
                self._assert_matches_duckdb(sql)

        # numpy.bool_ values in Python tables must match `IS TRUE` / `IS FALSE` (not `is True`)
        np_tables = {
            "nb": [
                {"id": 1, "flag": np.bool_(True)},
                {"id": 2, "flag": np.bool_(False)},
                {"id": 3, "flag": None},
            ]
        }
        np_schema = {"nb": {"id": "INT", "flag": "BOOLEAN"}}
        rows = execute(
            "SELECT id, flag IS TRUE AS t1, flag IS FALSE AS f1, "
            "flag IS NOT TRUE AS nt1, flag IS NOT FALSE AS nf1 FROM nb ORDER BY id",
            schema=np_schema,
            tables=np_tables,
        ).rows
        self.assertEqual(
            rows,
            [
                (1, True, False, False, True),
                (2, False, True, True, False),
                (3, False, False, True, True),
            ],
        )

        # Literal NULL IS TRUE/FALSE/NOT TRUE/NOT FALSE and numpy.bool_ IS UNKNOWN/IS NOT UNKNOWN
        self._assert_matches_duckdb(
            "SELECT NULL IS TRUE AS t1, NULL IS FALSE AS f1, "
            "NULL IS NOT TRUE AS nt1, NULL IS NOT FALSE AS nf1"
        )
        unk_rows = execute(
            "SELECT id, flag IS UNKNOWN AS u1, flag IS NOT UNKNOWN AS nu1 FROM nb ORDER BY id",
            schema=np_schema,
            tables=np_tables,
        ).rows
        self.assertEqual(unk_rows, [(1, False, True), (2, False, True), (3, True, False)])

    def test_4_cast_string_and_numeric_to_boolean(self) -> None:
        for sql in (
            "SELECT CAST('false' AS BOOLEAN) AS f1, CAST('0' AS BOOLEAN) AS f2, "
            "CAST('f' AS BOOLEAN) AS f3, CAST('no' AS BOOLEAN) AS f4, "
            "CAST('FALSE' AS BOOLEAN) AS f5, CAST('true' AS BOOLEAN) AS t1, "
            "CAST('1' AS BOOLEAN) AS t2, CAST('t' AS BOOLEAN) AS t3, "
            "CAST('yes' AS BOOLEAN) AS t4, CAST(0 AS BOOLEAN) AS z0, "
            "CAST(1 AS BOOLEAN) AS z1, CAST(NULL AS BOOLEAN) AS n1",
            "SELECT id, CAST(s AS BOOLEAN) AS r FROM t WHERE id = 5",
        ):
            with self.subTest(sql=sql):
                self._assert_matches_duckdb(sql)

        # Trimmed & extra Postgres-style boolean literals ('on'/'off'/'y'/'n') and invalid string error
        extra_bools = execute(
            "SELECT CAST('  FALSE  ' AS BOOLEAN), CAST('on' AS BOOLEAN), "
            "CAST('off' AS BOOLEAN), CAST('y' AS BOOLEAN), CAST('n' AS BOOLEAN)"
        ).rows
        self.assertEqual(extra_bools, [(False, True, False, True, False)])
        with self.assertRaises(ExecuteError) as ctx:
            execute("SELECT CAST('not_a_bool' AS BOOLEAN)")
        self.assertIsInstance(ctx.exception.__cause__, ValueError)

    def test_5_lazy_coalesce_short_circuit(self) -> None:
        # Must not evaluate later arguments once an earlier argument is non-NULL
        self._assert_matches_duckdb("SELECT COALESCE(NULL, 1, 1 / 0) AS r")
        self._assert_matches_duckdb(
            "SELECT id, COALESCE(n, 10 / 0) AS r FROM b WHERE id IN (1, 2, 4) ORDER BY id"
        )
        # Positive control: all-NULL COALESCE returns NULL; non-NULL fallback evaluates normally
        self._assert_matches_duckdb("SELECT COALESCE(NULL, NULL) AS r")
        self._assert_matches_duckdb("SELECT id, COALESCE(a, b, -1) AS r FROM t ORDER BY id")
        # Falsy non-NULL values (0, FALSE, '') must short-circuit without evaluating later args
        self._assert_matches_duckdb(
            "SELECT COALESCE(0, 1 / 0) AS r1, COALESCE(FALSE, 1 / 0 = 1) AS r2, "
            "COALESCE('', CAST(1 / 0 AS VARCHAR)) AS r3, IF(TRUE, 1, 1 / 0) AS r4"
        )
        # COALESCE wrapping an aggregate also short-circuits
        self._assert_matches_duckdb("SELECT COALESCE(SUM(n), 1 / 0) AS r FROM b")
        # Each COALESCE argument is evaluated at most once (no double evaluation)
        calls: list[str] = []

        def tick(tag: str, val: t.Any) -> t.Any:
            calls.append(tag)
            return val

        plan = planner.Plan(
            sqlglot.parse_one("SELECT COALESCE(TICK('a', NULL), TICK('b', 42), TICK('c', 99))")
        )
        res = PythonExecutor(env={"TICK": tick}).execute(plan).rows
        self.assertEqual(res, [(42,)])
        self.assertEqual(calls, ["a", "b"])

    def test_6_aggregate_filter_where(self) -> None:
        for sql in (
            "SELECT COUNT(*) FILTER (WHERE a = 1) AS c, SUM(b) FILTER (WHERE id <= 3) AS s FROM t",
            "SELECT a, COUNT(*) FILTER (WHERE b IS NOT NULL) AS c FROM t GROUP BY a ORDER BY a NULLS LAST",
            "SELECT COUNT(DISTINCT a) FILTER (WHERE id <= 4) AS c FROM t",
            "SELECT COUNT(*) FILTER (WHERE id > 99) AS c, "
            "COUNT(n) FILTER (WHERE id > 99) AS cn, "
            "SUM(n) FILTER (WHERE id > 99) AS s, "
            "MIN(n) FILTER (WHERE id > 99) AS mn, "
            "AVG(n) FILTER (WHERE id > 99) AS av FROM b",
            "SELECT COUNT(*) FILTER (WHERE flag) AS c, SUM(id) FILTER (WHERE flag) AS s FROM b",
            "SELECT COUNT(*) FILTER (WHERE a = 1) + 1 AS c1, "
            "SUM(b) FILTER (WHERE a = 1) + SUM(b) FILTER (WHERE a = 0) AS s_sum FROM t",
            "SELECT a, COUNT(*) FILTER (WHERE b IS NOT NULL) AS c FROM t "
            "GROUP BY a HAVING COUNT(*) FILTER (WHERE b IS NOT NULL) > 0 "
            "ORDER BY COUNT(*) FILTER (WHERE b IS NOT NULL) DESC, a NULLS LAST",
            "SELECT COUNT(*) FILTER (WHERE FALSE) AS cf, SUM(b) FILTER (WHERE FALSE) AS sf, "
            "COUNT(*) FILTER (WHERE NULL) AS cn, SUM(b) FILTER (WHERE NULL) AS sn FROM t",
            "SELECT a, COUNT() FILTER (WHERE b IS NOT NULL) AS c FROM t GROUP BY a ORDER BY a NULLS LAST",
            "SELECT t.a, SUM(b.n) FILTER (WHERE b.flag) AS s, COUNT(*) FILTER (WHERE b.flag) AS c "
            "FROM t JOIN b ON t.id = b.id GROUP BY t.a ORDER BY t.a NULLS LAST",
            "SELECT SUM(10 / n) FILTER (WHERE n != 0) AS s1, "
            "SUM(10 / n) FILTER (WHERE flag) AS s2, "
            "COUNT(DISTINCT 10 / n) FILTER (WHERE n != 0) AS cd, "
            "ARRAY_AGG(10 / n) FILTER (WHERE n != 0) AS arr FROM b",
        ):
            with self.subTest(sql=sql):
                self._assert_matches_duckdb(sql)

        # SQL:2003 / PostgreSQL semantics: FILTER skips evaluating operand on filtered-out rows
        self.assertEqual(
            execute(
                "SELECT COUNT(CAST(s AS INT)) FILTER (WHERE FALSE) AS c FROM t",
                schema=self.schema,
                tables=self.tables,
            ).rows,
            [(0,)],
        )

        # Empty table with FILTER (WHERE ...) returns COUNT -> 0, SUM/MIN/MAX/AVG -> None
        empty_filter = execute(
            "SELECT COUNT(*) FILTER (WHERE a = 1) AS c, SUM(a) FILTER (WHERE a = 1) AS s FROM empty_t",
            tables={"empty_t": Table(["id", "a"], [])},
        ).rows
        self.assertEqual(empty_filter, [(0, None)])

    def test_7_min_max_count_distinct_nan_and_unhashable(self) -> None:
        for sql in (
            "SELECT COUNT(DISTINCT arr) AS c FROM ta",
            "SELECT COUNT(DISTINCT st) AS c FROM ta",
            "SELECT COUNT(DISTINCT arr) AS cd FROM b",
            "SELECT MIN(d) AS mn, MAX(d) AS mx, COUNT(DISTINCT d) AS cd FROM t",
            "SELECT MIN(d) AS mn, MAX(d) AS mx, COUNT(DISTINCT d) AS cd FROM b",
            "SELECT MIN(arr) AS mn, MAX(arr) AS mx FROM ta",
            "SELECT MIN(st) AS mn, MAX(st) AS mx FROM b",
            "SELECT MIN(arr) AS mn, MAX(arr) AS mx FROM b",
            "SELECT SUM(DISTINCT a) AS sd, AVG(DISTINCT a) AS ad FROM t",
            "SELECT MIN(x) AS mn, MAX(x) AS mx, COUNT(DISTINCT x) AS cd "
            "FROM (SELECT CAST('NaN' AS DOUBLE) AS x UNION ALL SELECT CAST('NaN' AS DOUBLE) AS x) AS q",
            "SELECT MIN(x) AS mn, MAX(x) AS mx "
            "FROM (SELECT CAST('inf' AS DOUBLE) AS x UNION ALL SELECT CAST('NaN' AS DOUBLE) AS x) AS q",
        ):
            with self.subTest(sql=sql):
                self._assert_matches_duckdb(sql)

        # Hashable tuples (including nested) containing NaN must also deduplicate in ARRAY_UNIQUE_AGG
        unique_tuples = ENV["ARRAYUNIQUEAGG"]([(1, float("nan")), (1, float("nan")), (2, 1.0)])
        self.assertEqual(_normalize_value(unique_tuples), [(1, ("__NAN__",)), (2, 1.0)])
        nested_tuples = ENV["ARRAYUNIQUEAGG"](
            [(1, (2, float("nan"))), (1, (2, float("nan"))), (3, (4, 5.0))]
        )
        self.assertEqual(_normalize_value(nested_tuples), [(1, (2, ("__NAN__",))), (3, (4, 5.0))])
        # Non-NaN hashable inputs preserve list(set(...)) order expected by TestExecutor.test_group_by
        self.assertEqual(ENV["ARRAYUNIQUEAGG"]([10, 40, 10]), list({10, 40}))

    def test_8_empty_table_schema_inference(self) -> None:
        # Empty Table instance with column metadata and NO explicit schema must not raise IndexError
        res = execute(
            "SELECT id, a FROM empty_t",
            tables={"empty_t": Table(["id", "a"], [])},
        )
        self.assertEqual(res.columns, ("id", "a"))
        self.assertEqual(res.rows, [])

        # Empty Table with aggregation (COUNT(*) -> 0) and no explicit schema
        agg_res = execute(
            "SELECT COUNT(*) AS cnt FROM empty_t",
            tables={"empty_t": Table(["id", "a"], [])},
        )
        self.assertEqual(agg_res.rows, [(0,)])

        # LEFT JOIN against an empty Table with no explicit schema
        join_res = execute(
            "SELECT t.id, empty_t.a FROM t LEFT JOIN empty_t ON t.id = empty_t.id ORDER BY t.id",
            tables={
                "t": [{"id": 1}, {"id": 2}],
                "empty_t": Table(["id", "a"], []),
            },
        )
        self.assertEqual(join_res.rows, [(1, None), (2, None)])


if __name__ == "__main__":
    unittest.main()
