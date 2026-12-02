from __future__ import annotations

import math
import typing as t
import unittest

import duckdb

import sqlglot
from sqlglot import exp, planner
from sqlglot.errors import ExecuteError
from sqlglot.executor import execute
from sqlglot.executor.python import PythonExecutor
from sqlglot.executor.table import Table
from sqlglot.optimizer import optimize


def _norm_val(v: t.Any) -> t.Any:
    if v is None:
        return (1,)
    if isinstance(v, float) and math.isnan(v):
        return (0, 1)
    if isinstance(v, list):
        return (0, 0, tuple(_norm_val(x) for x in v))
    if isinstance(v, dict):
        return (0, 0, tuple(sorted((_norm_val(k), _norm_val(val)) for k, val in v.items())))
    return (0, 0, v)


def _norm_rows(rows: t.Sequence[tuple[t.Any, ...]], ordered: bool = False) -> list[t.Any]:
    normalized = [tuple(_norm_val(v) for v in row) for row in rows]
    return normalized if ordered else sorted(normalized)


class TestOptExec1To4PlannerAndExecutor(unittest.TestCase):
    conn: duckdb.DuckDBPyConnection
    tables: dict[str, list[dict[str, t.Any]]]
    schema: dict[str, dict[str, str]]

    @classmethod
    def setUpClass(cls) -> None:
        cls.conn = duckdb.connect()
        cls.conn.execute(
            """
            CREATE TABLE t (id INT, x INT);
            INSERT INTO t VALUES (1, 10), (2, 20), (3, 30), (2, 25);

            CREATE TABLE empty_t (id INT, x INT);

            CREATE TABLE a (id INT, v INT);
            INSERT INTO a VALUES (1, 10), (2, 20), (3, 30), (NULL, 40);

            CREATE TABLE empty_a (id INT, v INT);

            CREATE TABLE b (id INT, v INT);
            INSERT INTO b VALUES (1, 100), (1, 200), (2, 5), (NULL, 300);

            CREATE TABLE empty_b (id INT, v INT);

            CREATE TABLE c (id INT, w INT);
            INSERT INTO c VALUES (1, 1000), (2, 2000), (3, 3000);

            CREATE TABLE n (k INT, v INT, flag BOOLEAN, s VARCHAR);
            INSERT INTO n VALUES
                (NULL, 1, TRUE, 's'),
                (NULL, 2, FALSE, 's'),
                (1, 10, TRUE, 'other'),
                (2, 20, FALSE, 'other');

            CREATE TABLE tf (x DOUBLE);
            INSERT INTO tf VALUES
                ('NaN'::DOUBLE),
                (1.0),
                ('NaN'::DOUBLE),
                (NULL),
                ('inf'::DOUBLE),
                ('-inf'::DOUBLE);

            CREATE TABLE ta (arr INT[]);
            INSERT INTO ta VALUES
                ([1, NULL]),
                ([1, 2]),
                (NULL),
                ([1, NULL]);
            """
        )

        cls.tables = {
            "t": [
                {"id": 1, "x": 10},
                {"id": 2, "x": 20},
                {"id": 3, "x": 30},
                {"id": 2, "x": 25},
            ],
            "empty_t": [],
            "a": [
                {"id": 1, "v": 10},
                {"id": 2, "v": 20},
                {"id": 3, "v": 30},
                {"id": None, "v": 40},
            ],
            "empty_a": [],
            "b": [
                {"id": 1, "v": 100},
                {"id": 1, "v": 200},
                {"id": 2, "v": 5},
                {"id": None, "v": 300},
            ],
            "empty_b": [],
            "c": [
                {"id": 1, "w": 1000},
                {"id": 2, "w": 2000},
                {"id": 3, "w": 3000},
            ],
            "n": [
                {"k": None, "v": 1, "flag": True, "s": "s"},
                {"k": None, "v": 2, "flag": False, "s": "s"},
                {"k": 1, "v": 10, "flag": True, "s": "other"},
                {"k": 2, "v": 20, "flag": False, "s": "other"},
            ],
            "tf": [
                {"x": float("nan")},
                {"x": 1.0},
                {"x": float("nan")},
                {"x": None},
                {"x": float("inf")},
                {"x": float("-inf")},
            ],
            "ta": [
                {"arr": [1, None]},
                {"arr": [1, 2]},
                {"arr": None},
                {"arr": [1, None]},
            ],
        }
        cls.schema = {
            "t": {"id": "INT", "x": "INT"},
            "empty_t": {"id": "INT", "x": "INT"},
            "a": {"id": "INT", "v": "INT"},
            "empty_a": {"id": "INT", "v": "INT"},
            "b": {"id": "INT", "v": "INT"},
            "empty_b": {"id": "INT", "v": "INT"},
            "c": {"id": "INT", "w": "INT"},
            "n": {"k": "INT", "v": "INT", "flag": "BOOLEAN", "s": "VARCHAR"},
            "tf": {"x": "DOUBLE"},
            "ta": {"arr": "ARRAY<INT>"},
        }

    @classmethod
    def tearDownClass(cls) -> None:
        cls.conn.close()

    def _assert_matches_duckdb(
        self,
        sql: str,
        *,
        duck_sql: str | None = None,
        ordered: bool = False,
        dialect: str = "duckdb",
    ) -> None:
        expected = self.conn.execute(duck_sql or sql).fetchall()
        actual = execute(sql, schema=self.schema, tables=self.tables, dialect=dialect).rows
        self.assertEqual(
            _norm_rows(actual, ordered=ordered),
            _norm_rows(expected, ordered=ordered),
            f"Mismatch on SQL:\n  {sql}\n  DuckDB  : {expected}\n  Executor: {actual}",
        )

    def test_exec_1_same_table_set_operations_vs_duckdb(self) -> None:
        cases = [
            ("SELECT id FROM t WHERE id = 1 UNION ALL SELECT id FROM t WHERE id = 2", False),
            ("SELECT id FROM t WHERE id <= 2 UNION SELECT id FROM t WHERE id >= 2", False),
            (
                "SELECT id FROM t WHERE id = 1 UNION ALL SELECT id FROM t WHERE id = 2 UNION ALL SELECT id FROM t WHERE id = 3",
                False,
            ),
            (
                "SELECT id FROM t WHERE id = 1 UNION ALL SELECT id FROM t WHERE id = 2 ORDER BY id DESC",
                True,
            ),
            ("SELECT id FROM t WHERE id <= 2 INTERSECT SELECT id FROM t WHERE id >= 2", False),
            ("SELECT id FROM t WHERE id <= 2 INTERSECT ALL SELECT id FROM t WHERE id >= 2", False),
            ("SELECT id FROM t WHERE id <= 2 EXCEPT SELECT id FROM t WHERE id = 2", False),
            ("SELECT id FROM t WHERE id <= 2 EXCEPT ALL SELECT id FROM t WHERE id = 2", False),
            (
                "(SELECT id FROM t WHERE id = 1 UNION ALL SELECT id FROM t WHERE id = 2) "
                "EXCEPT "
                "(SELECT id FROM t WHERE id = 2 UNION ALL SELECT id FROM t WHERE id = 3)",
                False,
            ),
            (
                "WITH q AS (SELECT id FROM t) "
                "SELECT id FROM q WHERE id = 1 UNION ALL SELECT id FROM q WHERE id = 3",
                False,
            ),
            (
                "SELECT t1.id, t2.id FROM t AS t1 JOIN t AS t2 ON t1.id = t2.id",
                False,
            ),
        ]
        for sql, ordered in cases:
            with self.subTest(sql=sql):
                self._assert_matches_duckdb(sql, ordered=ordered)

        # Direct backward-compatible call to set_operation without left_step/right_step
        executor = PythonExecutor()
        step = planner.SetOperation(op=exp.Union, left="l", right="r", distinct=False)
        step.name = "out"
        ctx = executor.context(
            {"l": Table(columns=("id",), rows=[(1,)]), "r": Table(columns=("id",), rows=[(2,)])}
        )
        res = executor.set_operation(step, ctx)
        self.assertEqual(res.tables["out"].rows, [(1,), (2,)])

    def test_exec_2_having_without_group_by_and_mixed_agg_group_vs_duckdb(self) -> None:
        cases = [
            ("SELECT 1 AS c FROM t HAVING COUNT(*) > 10", False),
            ("SELECT 1 AS c FROM t HAVING SUM(x) > 0", False),
            ("SELECT COUNT(*) AS c FROM t HAVING COUNT(*) > 10", False),
            ("SELECT COUNT(*) AS c FROM t HAVING COUNT(*) = 4", False),
            ("SELECT 1 AS c FROM t HAVING TRUE", False),
            ("SELECT 1 AS c FROM t HAVING FALSE", False),
            ("SELECT 1 AS c FROM empty_t HAVING COUNT(*) = 0", False),
            ("SELECT 1 AS c FROM empty_t HAVING SUM(x) > 0", False),
            ("SELECT 1 AS c FROM empty_t HAVING SUM(x) IS NULL", False),
            ("SELECT 1 AS c FROM empty_t HAVING TRUE", False),
            ("SELECT 1 AS c FROM empty_t HAVING FALSE", False),
            # Mixed aggregate + group-by column in HAVING / SELECT / ORDER BY
            ("SELECT k, SUM(v) AS s FROM n GROUP BY k HAVING SUM(v) > 0 AND k = 1", False),
            ("SELECT k, SUM(v) AS s FROM n GROUP BY k HAVING SUM(v) > 0 AND k IS NULL", False),
            ("SELECT k + SUM(v) AS s FROM n GROUP BY k", False),
            ("SELECT k, SUM(v) AS s FROM n GROUP BY k ORDER BY k + SUM(v)", True),
            # Bare boolean HAVING column, literal matching column name, correlated & shadowed subqueries
            ("SELECT flag FROM n GROUP BY flag HAVING flag", False),
            ("SELECT s, COUNT(*) AS c FROM n GROUP BY s HAVING s = 's'", False),
            (
                "SELECT k, COUNT(*) AS c FROM n GROUP BY k "
                "HAVING EXISTS (SELECT 1 FROM c WHERE c.id = n.k)",
                False,
            ),
            (
                "SELECT k, COUNT(*) AS c FROM n GROUP BY k "
                "HAVING EXISTS (SELECT 1 FROM n WHERE n.k = 2)",
                False,
            ),
            (
                "SELECT k, (SELECT COUNT(*) FROM n WHERE n.k = 2) AS c2 FROM n GROUP BY k",
                False,
            ),
        ]
        for sql, ordered in cases:
            with self.subTest(sql=sql):
                self._assert_matches_duckdb(sql, ordered=ordered)

    def test_exec_3_semi_and_anti_joins_vs_duckdb(self) -> None:
        cases = [
            (
                "SELECT a.id FROM a LEFT SEMI JOIN b ON a.id = b.id",
                "SELECT a.id FROM a SEMI JOIN b ON a.id = b.id",
            ),
            ("SELECT a.id FROM a SEMI JOIN b ON a.id = b.id", None),
            (
                "SELECT a.id FROM a LEFT ANTI JOIN b ON a.id = b.id",
                "SELECT a.id FROM a ANTI JOIN b ON a.id = b.id",
            ),
            ("SELECT a.id FROM a ANTI JOIN b ON a.id = b.id", None),
            (
                "SELECT * FROM a LEFT SEMI JOIN b ON a.id = b.id",
                "SELECT * FROM a SEMI JOIN b ON a.id = b.id",
            ),
            (
                "SELECT * FROM a LEFT ANTI JOIN b ON a.id = b.id",
                "SELECT * FROM a ANTI JOIN b ON a.id = b.id",
            ),
            (
                "SELECT a.id FROM a LEFT SEMI JOIN b ON a.id = b.id AND b.v > 10",
                "SELECT a.id FROM a SEMI JOIN b ON a.id = b.id AND b.v > 10",
            ),
            (
                "SELECT a.id FROM a LEFT ANTI JOIN b ON a.id = b.id AND b.v > 10",
                "SELECT a.id FROM a ANTI JOIN b ON a.id = b.id AND b.v > 10",
            ),
            (
                "SELECT a.id FROM a LEFT SEMI JOIN b ON a.v < b.v",
                "SELECT a.id FROM a SEMI JOIN b ON a.v < b.v",
            ),
            (
                "SELECT a.id FROM a LEFT ANTI JOIN b ON a.v < b.v",
                "SELECT a.id FROM a ANTI JOIN b ON a.v < b.v",
            ),
            (
                "SELECT a.id FROM a LEFT SEMI JOIN b ON TRUE",
                "SELECT a.id FROM a SEMI JOIN b ON TRUE",
            ),
            (
                "SELECT a.id FROM a LEFT ANTI JOIN b ON TRUE",
                "SELECT a.id FROM a ANTI JOIN b ON TRUE",
            ),
            (
                "SELECT a.id FROM a LEFT SEMI JOIN b ON FALSE",
                "SELECT a.id FROM a SEMI JOIN b ON FALSE",
            ),
            (
                "SELECT a.id FROM a LEFT ANTI JOIN b ON FALSE",
                "SELECT a.id FROM a ANTI JOIN b ON FALSE",
            ),
            (
                "SELECT a.id FROM a LEFT SEMI JOIN empty_b ON a.id = empty_b.id",
                "SELECT a.id FROM a SEMI JOIN empty_b ON a.id = empty_b.id",
            ),
            (
                "SELECT a.id FROM a LEFT ANTI JOIN empty_b ON a.id = empty_b.id",
                "SELECT a.id FROM a ANTI JOIN empty_b ON a.id = empty_b.id",
            ),
            (
                "SELECT empty_a.id FROM empty_a LEFT SEMI JOIN b ON empty_a.id = b.id",
                "SELECT empty_a.id FROM empty_a SEMI JOIN b ON empty_a.id = b.id",
            ),
            (
                "SELECT empty_a.id FROM empty_a LEFT ANTI JOIN b ON empty_a.id = b.id",
                "SELECT empty_a.id FROM empty_a ANTI JOIN b ON empty_a.id = b.id",
            ),
            (
                "SELECT a.id, c.w FROM a LEFT SEMI JOIN b ON a.id = b.id JOIN c ON a.id = c.id",
                "SELECT a.id, c.w FROM a SEMI JOIN b ON a.id = b.id JOIN c ON a.id = c.id",
            ),
            (
                "SELECT a.id, c.w FROM a JOIN c ON a.id = c.id LEFT ANTI JOIN b ON a.id = b.id AND b.v > 10",
                "SELECT a.id, c.w FROM a JOIN c ON a.id = c.id ANTI JOIN b ON a.id = b.id AND b.v > 10",
            ),
            (
                "SELECT a.id FROM a LEFT SEMI JOIN b ON a.id = b.id WHERE a.v > 10",
                "SELECT a.id FROM a SEMI JOIN b ON a.id = b.id WHERE a.v > 10",
            ),
            ("SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.id = a.id)", None),
            ("SELECT a.id FROM a WHERE NOT EXISTS (SELECT 1 FROM b WHERE b.id = a.id)", None),
            (
                "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.id = a.id AND b.v > 10)",
                None,
            ),
            (
                "SELECT a.id FROM a WHERE NOT EXISTS (SELECT 1 FROM b WHERE b.id = a.id AND b.v > 10)",
                None,
            ),
        ]
        for sql, duck_sql in cases:
            with self.subTest(sql=sql):
                self._assert_matches_duckdb(sql, duck_sql=duck_sql)

        # Verify SELECT * on SEMI/ANTI does not leak RHS columns
        semi_res = execute(
            "SELECT * FROM a LEFT SEMI JOIN b ON a.id = b.id",
            schema=self.schema,
            tables=self.tables,
            dialect="duckdb",
        )
        self.assertEqual(semi_res.columns, ("id", "v"))

        # Verify unsupported RIGHT SEMI / RIGHT ANTI raises ExecuteError rather than wrong results
        for bad_sql in (
            "SELECT a.id FROM a RIGHT SEMI JOIN b ON a.id = b.id",
            "SELECT a.id FROM a RIGHT ANTI JOIN b ON a.id = b.id",
        ):
            with self.subTest(bad_sql=bad_sql):
                with self.assertRaises(ExecuteError):
                    execute(bad_sql, schema=self.schema, tables=self.tables, dialect="duckdb")

        # Plan.__repr__ renders SEMI / ANTI join kind
        plan = planner.Plan(
            exp.select("a.id").from_("a").join("b", on="a.id = b.id", join_type="LEFT SEMI")
        )
        self.assertIn("LEFT SEMI", repr(plan))

    def test_exec_4_null_array_map_nan_grouping_distinct_sorting_vs_duckdb(self) -> None:
        cases = [
            ("SELECT k, COUNT(*) AS c FROM n GROUP BY k", False),
            ("SELECT k, flag, COUNT(*) AS c FROM n GROUP BY k, flag", False),
            ("SELECT DISTINCT k FROM n", False),
            ("SELECT DISTINCT k, s FROM n", False),
            ("SELECT k FROM n ORDER BY k ASC", True),
            ("SELECT k FROM n ORDER BY k DESC", True),
            ("SELECT k FROM n ORDER BY k ASC NULLS FIRST", True),
            ("SELECT k FROM n ORDER BY k ASC NULLS LAST", True),
            ("SELECT k FROM n ORDER BY k DESC NULLS FIRST", True),
            ("SELECT k FROM n ORDER BY k DESC NULLS LAST", True),
            # NaN grouping, distinct, and ordering
            ("SELECT x, COUNT(*) AS c FROM tf GROUP BY x ORDER BY x", True),
            ("SELECT DISTINCT x FROM tf ORDER BY x", True),
            ("SELECT x FROM tf ORDER BY x ASC", True),
            ("SELECT x FROM tf ORDER BY x DESC", True),
            ("SELECT x FROM tf ORDER BY x ASC NULLS FIRST", True),
            ("SELECT x FROM tf ORDER BY x DESC NULLS FIRST", True),
            # ARRAY containing NULLs
            ("SELECT arr, COUNT(*) AS c FROM ta GROUP BY arr ORDER BY arr", True),
            ("SELECT DISTINCT arr FROM ta ORDER BY arr", True),
            ("SELECT arr FROM ta ORDER BY arr ASC", True),
            ("SELECT arr FROM ta ORDER BY arr DESC", True),
        ]
        for sql, ordered in cases:
            with self.subTest(sql=sql):
                self._assert_matches_duckdb(sql, ordered=ordered)

        # Postgres & MySQL dialect NULL ordering defaults still honored with >= 2 NULLs
        pg_asc = execute(
            "SELECT k FROM n ORDER BY k ASC",
            schema=self.schema,
            tables=self.tables,
            dialect="postgres",
        )
        pg_desc = execute(
            "SELECT k FROM n ORDER BY k DESC",
            schema=self.schema,
            tables=self.tables,
            dialect="postgres",
        )
        self.assertEqual([r[0] for r in pg_asc.rows], [1, 2, None, None])
        self.assertEqual([r[0] for r in pg_desc.rows], [None, None, 2, 1])

        # MAP / STRUCT dict values in GROUP BY & SELECT DISTINCT must not crash with TypeError
        dict_tables = {
            "tm": [
                {"m": {"a": 1, "b": None}},
                {"m": {"a": 2, "b": 3}},
                {"m": None},
                {"m": {"a": 1, "b": None}},
                {"m": None},
            ]
        }
        dict_schema = {"tm": {"m": "MAP<VARCHAR, INT>"}}
        grouped = execute(
            "SELECT m, COUNT(*) AS c FROM tm GROUP BY m",
            schema=dict_schema,
            tables=dict_tables,
            dialect="duckdb",
        )
        self.assertEqual(
            _norm_rows(grouped.rows),
            _norm_rows([({"a": 1, "b": None}, 2), ({"a": 2, "b": 3}, 1), (None, 2)]),
        )
        distinct = execute(
            "SELECT DISTINCT m FROM tm",
            schema=dict_schema,
            tables=dict_tables,
            dialect="duckdb",
        )
        self.assertEqual(
            _norm_rows(distinct.rows),
            _norm_rows([({"a": 1, "b": None},), ({"a": 2, "b": 3},), (None,)]),
        )

    def test_planner_window_and_aggregate_wrappers(self) -> None:
        # Non-aggregate window functions must remain Scan, not Aggregate
        for sql in (
            "SELECT k, SUM(v) OVER (PARTITION BY k) AS w FROM n",
            "SELECT SUM(v) FILTER (WHERE v > 1) OVER (PARTITION BY k) AS w FROM n",
        ):
            with self.subTest(window_sql=sql):
                plan = planner.Plan(sqlglot.parse_one(sql))
                self.assertIsInstance(plan.root, planner.Scan)
                self.assertTrue(any(p.find(exp.Window) for p in plan.root.projections))

        # Genuine query-level aggregate inside OVER (ORDER BY SUM(v)) still creates Aggregate
        win_agg_plan = planner.Plan(
            sqlglot.parse_one("SELECT RANK() OVER (ORDER BY SUM(v)) AS w FROM n")
        )
        self.assertIsInstance(win_agg_plan.root, planner.Aggregate)
        assert isinstance(win_agg_plan.root, planner.Aggregate)
        self.assertEqual(len(win_agg_plan.root.aggregations), 1)
        self.assertIsInstance(win_agg_plan.root.aggregations[0].unalias(), exp.Sum)

        # FILTER and WITHIN GROUP wrappers must stay intact inside Aggregate.aggregations
        for sql, wrapper_cls in (
            ("SELECT COUNT(*) FILTER (WHERE v > 1) AS c FROM n", exp.Filter),
            ("SELECT 1 AS c FROM n HAVING COUNT(*) FILTER (WHERE v > 1) > 0", exp.Filter),
            ("SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY v) AS p FROM n", exp.WithinGroup),
        ):
            with self.subTest(wrapper_sql=sql):
                plan = planner.Plan(sqlglot.parse_one(sql))
                self.assertIsInstance(plan.root, planner.Aggregate)
                assert isinstance(plan.root, planner.Aggregate)
                self.assertTrue(
                    any(isinstance(a.unalias(), wrapper_cls) for a in plan.root.aggregations)
                )

        # Join._to_s with side=None and kind="SEMI" must not render "None SEMI"
        join_step = planner.Join()
        join_step.source_name = "a"
        join_step.joins["b"] = {"side": "", "kind": "SEMI"}
        join_step.joins["c"] = {"side": None, "kind": "ANTI"}
        rendered = join_step.to_s()
        self.assertIn("b: SEMI", rendered)
        self.assertIn("c: ANTI", rendered)
        self.assertNotIn("None ANTI", rendered)

    def test_planner_group_refs_constants_literals_and_bare_name_collision(self) -> None:
        # Live DuckDB parity on constant GROUP BY + HAVING / CAST
        for sql in (
            "SELECT 1 AS a, COUNT(*) AS c FROM t GROUP BY 1 HAVING 1 IS TRUE",
            "SELECT 'foo' AS s, COUNT(*) AS c FROM t GROUP BY 1 HAVING COUNT(*) > 1",
            "SELECT k, CAST(k AS VARCHAR(1)) AS s FROM n GROUP BY k, 1 + 0",
        ):
            with self.subTest(sql=sql):
                self._assert_matches_duckdb(sql)

        # Plan must NOT rewrite literal 1 into _g0 / _g1 in HAVING or CAST(k AS VARCHAR(1))
        const_having_plan = planner.Plan(
            optimize(
                "SELECT 'foo' AS s, COUNT(*) AS c FROM t GROUP BY 1 HAVING COUNT(*) > 1",
                schema=self.schema,
                dialect="duckdb",
            )
        )
        assert isinstance(const_having_plan.root, planner.Aggregate)
        assert const_having_plan.root.condition is not None
        self.assertNotIn("_g0", const_having_plan.root.condition.sql())

        cast_plan = planner.Plan(
            optimize(
                "SELECT k, CAST(k AS VARCHAR(1)) AS s FROM n GROUP BY k, 1 + 0",
                schema=self.schema,
                dialect="postgres",
            )
        )
        assert isinstance(cast_plan.root, planner.Aggregate)
        self.assertIn("VARCHAR(1)", cast_plan.root.projections[1].sql())
        self.assertNotIn("_g1", cast_plan.root.projections[1].sql())

        # Joined GROUP BY a.id, b.id: bare "id" is ambiguous and must NOT silently bind to _g1,
        # while qualified a.id and b.id still bind to _g0 and _g1 respectively
        bare_plan = planner.Plan(
            sqlglot.parse_one(
                "SELECT a.id, b.id FROM a JOIN b ON a.id = b.id GROUP BY a.id, b.id HAVING id > 0"
            )
        )
        assert isinstance(bare_plan.root, planner.Aggregate)
        assert bare_plan.root.condition is not None
        self.assertEqual(bare_plan.root.condition.sql(), "id > 0")
        self.assertIn("_g0", bare_plan.root.projections[0].sql())
        self.assertIn("_g1", bare_plan.root.projections[1].sql())

    def test_set_operations_on_array_map_and_nan_vs_duckdb(self) -> None:
        duck_cases = [
            "SELECT arr FROM ta UNION SELECT arr FROM ta",
            "SELECT arr FROM ta INTERSECT SELECT arr FROM ta",
            "SELECT arr FROM ta INTERSECT ALL SELECT arr FROM ta",
            "SELECT arr FROM ta EXCEPT SELECT arr FROM ta",
            "SELECT arr FROM ta EXCEPT ALL SELECT arr FROM ta",
            "SELECT x FROM tf UNION SELECT x FROM tf",
            "SELECT x FROM tf INTERSECT SELECT x FROM tf",
            "SELECT x FROM tf INTERSECT ALL SELECT x FROM tf",
            "SELECT x FROM tf EXCEPT SELECT x FROM tf",
            "SELECT CAST('NaN' AS DOUBLE) AS x INTERSECT SELECT CAST('NaN' AS DOUBLE) AS x",
            "SELECT CAST('NaN' AS DOUBLE) AS x EXCEPT SELECT CAST('NaN' AS DOUBLE) AS x",
        ]
        for sql in duck_cases:
            with self.subTest(sql=sql):
                self._assert_matches_duckdb(sql)

        # Unhashable MAP / STRUCT dicts in UNION / INTERSECT [ALL] / EXCEPT [ALL]
        map_tables = {
            "tm": [
                {"m": {"a": 1, "b": None}},
                {"m": {"a": 2, "b": 3}},
                {"m": None},
                {"m": {"a": 1, "b": None}},
            ],
            "tm2": [
                {"m": {"a": 1, "b": None}},
                {"m": None},
            ],
        }
        map_schema = {
            "tm": {"m": "MAP<VARCHAR, INT>"},
            "tm2": {"m": "MAP<VARCHAR, INT>"},
        }
        for sql, expected in (
            (
                "SELECT m FROM tm UNION SELECT m FROM tm2",
                [({"a": 1, "b": None},), ({"a": 2, "b": 3},), (None,)],
            ),
            (
                "SELECT m FROM tm INTERSECT SELECT m FROM tm2",
                [({"a": 1, "b": None},), (None,)],
            ),
            (
                "SELECT m FROM tm INTERSECT ALL SELECT m FROM tm2",
                [({"a": 1, "b": None},), (None,)],
            ),
            (
                "SELECT m FROM tm EXCEPT SELECT m FROM tm2",
                [({"a": 2, "b": 3},)],
            ),
            (
                "SELECT m FROM tm EXCEPT ALL SELECT m FROM tm2",
                [({"a": 1, "b": None},), ({"a": 2, "b": 3},)],
            ),
        ):
            with self.subTest(map_sql=sql):
                res = execute(sql, schema=map_schema, tables=map_tables, dialect="duckdb")
                self.assertEqual(_norm_rows(res.rows), _norm_rows(expected))


if __name__ == "__main__":
    unittest.main()
