from __future__ import annotations

from decimal import Decimal
import typing as t
import unittest

import duckdb
import numpy as np

import sqlglot
from sqlglot import exp, planner
from sqlglot.executor import execute
from sqlglot.executor.python import PythonExecutor
from sqlglot.executor.table import Table, ensure_tables
from sqlglot.optimizer.eliminate_joins import join_condition
from sqlglot.optimizer.qualify import qualify


def _normalize_rows(rows: t.Sequence[tuple[t.Any, ...]]) -> list[tuple[t.Any, ...]]:
    return [tuple(float(v) if isinstance(v, Decimal) else v for v in row) for row in rows]


class TestOptExec7TableAndJoins(unittest.TestCase):
    maxDiff = None

    def setUp(self) -> None:
        self.con = duckdb.connect()
        self.con.execute(
            """
            CREATE TABLE a (id INT, x INT);
            INSERT INTO a VALUES (1, 10), (2, 20), (3, 30);

            CREATE TABLE b (id INT, v INT);
            INSERT INTO b VALUES (1, 100);

            CREATE TABLE c (id INT, w INT);
            INSERT INTO c VALUES (1, 5), (2, 6);

            CREATE TABLE col_clash (_a_0 INT, x INT);
            INSERT INTO col_clash VALUES (10, 1), (20, 2);

            CREATE TABLE jx (a INT, b INT);
            INSERT INTO jx VALUES (1, 2), (4, 6), (7, 8), (NULL, 5);

            CREATE TABLE jy (a INT, b INT);
            INSERT INTO jy VALUES (9, 8), (6, 4), (4, 4), (3, 2), (NULL, 5);

            CREATE TABLE jz (a INT, b INT);
            INSERT INTO jz VALUES (14, 1), (11, 2), (8, 3), (10, 4);

            CREATE TABLE s (v VARCHAR);
            INSERT INTO s VALUES ('apple'), ('banana'), ('Apricot'), ('cherry'), (NULL);

            CREATE TABLE p (pat VARCHAR);
            INSERT INTO p VALUES ('a%'), ('b%');

            CREATE TABLE p_null (pat VARCHAR);
            INSERT INTO p_null VALUES ('a%'), (NULL);

            CREATE TABLE p_empty (pat VARCHAR);
            """
        )

        self.schema: dict[str, dict[str, str]] = {
            "a": {"id": "INT", "x": "INT"},
            "b": {"id": "INT", "v": "INT"},
            "c": {"id": "INT", "w": "INT"},
            "col_clash": {"_a_0": "INT", "x": "INT"},
            "jx": {"a": "INT", "b": "INT"},
            "jy": {"a": "INT", "b": "INT"},
            "jz": {"a": "INT", "b": "INT"},
            "s": {"v": "VARCHAR"},
            "p": {"pat": "VARCHAR"},
            "p_null": {"pat": "VARCHAR"},
            "p_empty": {"pat": "VARCHAR"},
        }
        self.tables: dict[str, list[dict[str, t.Any]]] = {
            "a": [{"id": 1, "x": 10}, {"id": 2, "x": 20}, {"id": 3, "x": 30}],
            "b": [{"id": 1, "v": 100}],
            "c": [{"id": 1, "w": 5}, {"id": 2, "w": 6}],
            "col_clash": [{"_a_0": 10, "x": 1}, {"_a_0": 20, "x": 2}],
            "jx": [
                {"a": 1, "b": 2},
                {"a": 4, "b": 6},
                {"a": 7, "b": 8},
                {"a": None, "b": 5},
            ],
            "jy": [
                {"a": 9, "b": 8},
                {"a": 6, "b": 4},
                {"a": 4, "b": 4},
                {"a": 3, "b": 2},
                {"a": None, "b": 5},
            ],
            "jz": [
                {"a": 14, "b": 1},
                {"a": 11, "b": 2},
                {"a": 8, "b": 3},
                {"a": 10, "b": 4},
            ],
            "s": [
                {"v": "apple"},
                {"v": "banana"},
                {"v": "Apricot"},
                {"v": "cherry"},
                {"v": None},
            ],
            "p": [{"pat": "a%"}, {"pat": "b%"}],
            "p_null": [{"pat": "a%"}, {"pat": None}],
            "p_empty": [],
        }

    def tearDown(self) -> None:
        self.con.close()

    def _assert_matches_duckdb(
        self,
        sql: str,
        *,
        duckdb_sql: str | None = None,
        ordered: bool = True,
        dialect: str = "duckdb",
    ) -> None:
        expected = _normalize_rows(self.con.execute(duckdb_sql or sql).fetchall())
        actual = _normalize_rows(
            execute(sql, schema=self.schema, tables=self.tables, dialect=dialect).rows
        )
        if ordered:
            self.assertEqual(actual, expected, f"DuckDB mismatch for: {sql}")
        else:
            self.assertCountEqual(actual, expected, f"DuckDB mismatch for: {sql}")

    # ------------------------------------------------------------------
    # Bug 1a: Table.add_columns column_range corruption & aggregate operands
    # ------------------------------------------------------------------
    def test_bug1a_left_join_aggregate_operand_column_range_and_table_add_columns(self) -> None:
        for sql in (
            (
                "SELECT a.id, SUM(b.v + 1) AS s "
                "FROM a LEFT JOIN b ON a.id = b.id "
                "GROUP BY a.id ORDER BY a.id"
            ),
            (
                "SELECT a.id, b.id AS bid, SUM(c.w + 1) AS s "
                "FROM a LEFT JOIN b ON a.id = b.id LEFT JOIN c ON a.id = c.id "
                "GROUP BY a.id, b.id ORDER BY a.id, bid"
            ),
            (
                "SELECT a.id, SUM(b.v + 1) AS s1, COUNT(c.w + 2) AS c1 "
                "FROM a LEFT JOIN b ON a.id = b.id LEFT JOIN c ON a.id = c.id "
                "GROUP BY a.id ORDER BY a.id"
            ),
            # Single-table column literally named `_a_0` must not be shadowed by aggregate operand.
            "SELECT _a_0, SUM(x + 1) AS s FROM col_clash GROUP BY _a_0 ORDER BY _a_0",
        ):
            with self.subTest(sql=sql):
                self._assert_matches_duckdb(sql)

        # Direct Table.add_columns contract checks:
        # 1. Sliced table (column_range set) keeps its own slice intact when wide row grows.
        sliced = Table(
            columns=("id", "x", "id", "v"),
            rows=[(2, 20, None, None)],
            column_range=range(0, 2),
        )
        sliced.add_columns("_a_0")
        self.assertEqual(sliced.column_range, range(0, 2))
        self.assertEqual(sliced.reader.columns, {"id": 0, "x": 1})

        # 2. Standalone table (column_range is None) exposes newly added columns.
        standalone = Table(columns=("id", "x"), rows=[(1, 10)])
        standalone.add_columns("extra")
        self.assertIsNone(standalone.column_range)
        self.assertEqual(standalone.reader.columns, {"id": 0, "x": 1, "extra": 2})

        # 3. Empty slice range(0, 0) exposes zero columns instead of falling through to all columns.
        empty_slice = Table(columns=("id", "x"), rows=[(1, 10)], column_range=range(0, 0))
        self.assertEqual(empty_slice.reader.columns, {})

    # ------------------------------------------------------------------
    # Bug 1b: Shared CTE in-place mutation across scan/aggregate/offset & scan limit
    # ------------------------------------------------------------------
    def test_bug1b_shared_cte_no_inplace_mutation_and_scan_limit(self) -> None:
        # CTE ordered DESC, consumed both by GROUP BY + operand (sorts ASC internally) and LIMIT 1.
        sql_with_operand = (
            "WITH cte AS MATERIALIZED (SELECT a.id AS id, a.x AS x FROM a ORDER BY a.id DESC) "
            "SELECT c1.id, c1.s, c2.id AS first_id "
            "FROM (SELECT cte.id, SUM(cte.x + 1) AS s FROM cte GROUP BY cte.id) AS c1 "
            "JOIN (SELECT cte.id FROM cte LIMIT 1) AS c2 ON TRUE "
            "ORDER BY c1.id"
        )
        self._assert_matches_duckdb(sql_with_operand)

        # Same shared-CTE sort mutation without operands (GROUP BY only).
        sql_group_only = (
            "WITH cte AS MATERIALIZED (SELECT a.id AS id, a.x AS x FROM a ORDER BY a.id DESC) "
            "SELECT c1.id, c1.s, c2.id AS first_id "
            "FROM (SELECT cte.id, SUM(cte.x) AS s FROM cte GROUP BY cte.id) AS c1 "
            "JOIN (SELECT cte.id FROM cte LIMIT 1) AS c2 ON TRUE "
            "ORDER BY c1.id"
        )
        self._assert_matches_duckdb(sql_group_only)

        # Shared CTE consumed by OFFSET 2 in one branch and full COUNT(*) in another branch.
        sql_offset_shared = (
            "WITH cte AS MATERIALIZED (SELECT a.id AS id FROM a ORDER BY a.id ASC) "
            "SELECT c1.id, c2.cnt "
            "FROM (SELECT cte.id FROM cte OFFSET 2) AS c1 "
            "JOIN (SELECT COUNT(*) AS cnt FROM cte) AS c2 ON TRUE"
        )
        self._assert_matches_duckdb(sql_offset_shared)

        # Deterministic direct checks: scan() and aggregate() must NEVER mutate a shared CTE Table.
        executor = PythonExecutor(tables=ensure_tables(self.tables))
        shared_cte = Table(columns=("id", "x"), rows=[(3, 30), (2, 20), (1, 10)])
        original_rows = list(shared_cte.rows)
        original_cols = shared_cte.columns

        # 1. scan() on an in-context table without projections/condition returns an isolated Table.
        scan_step = planner.Scan()
        scan_step.name = "c"
        scan_step.source = exp.to_table("cte")
        scan_ctx = executor.scan(scan_step, executor.context({"cte": shared_cte}))
        self.assertIsNot(scan_ctx.tables["c"], shared_cte)
        self.assertIsNot(scan_ctx.tables["c"].rows, shared_cte.rows)

        # 2. aggregate() with operands + group_by must not mutate shared_cte.rows or columns.
        agg_plan = planner.Plan(
            sqlglot.parse_one(
                "SELECT cte.id AS id, SUM(cte.x + 1) AS s FROM cte AS cte GROUP BY cte.id"
            )
        )
        assert isinstance(agg_plan.root, planner.Aggregate)
        executor.aggregate(agg_plan.root, executor.context({"cte": shared_cte}))
        self.assertEqual(shared_cte.columns, original_cols)
        self.assertEqual(shared_cte.rows, original_rows)

        # 3. aggregate() with group_by only must not reorder shared_cte.rows in-place.
        agg_plan_no_op = planner.Plan(
            sqlglot.parse_one(
                "SELECT cte.id AS id, SUM(cte.x) AS s FROM cte AS cte GROUP BY cte.id"
            )
        )
        assert isinstance(agg_plan_no_op.root, planner.Aggregate)
        executor.aggregate(agg_plan_no_op.root, executor.context({"cte": shared_cte}))
        self.assertEqual(shared_cte.rows, original_rows)

        # Direct Plan: Scan with source in context, empty projections/condition, and finite LIMIT.
        direct_plan = planner.Plan(
            sqlglot.parse_one(
                "WITH cte AS (SELECT a.id AS id FROM a AS a) SELECT * FROM cte AS cte LIMIT 1"
            )
        )
        direct_res = PythonExecutor(tables=ensure_tables(self.tables)).execute(direct_plan)
        self.assertEqual(direct_res.rows, [(1,)])

    # ------------------------------------------------------------------
    # Bug 2: _join_matches `is True` rejects truthy values (`1`, `np.bool_(True)`)
    # ------------------------------------------------------------------
    def test_bug2_join_matches_truthiness_and_3vl(self) -> None:
        executor = PythonExecutor()
        ctx = executor.context({"t": Table(columns=("flag",), rows=[])})
        cond = executor.generate(sqlglot.parse_one("t.flag"))

        for truthy_val in (True, 1, np.bool_(True)):
            with self.subTest(truthy_val=repr(truthy_val)):
                self.assertTrue(PythonExecutor._join_matches((truthy_val,), cond, ctx))

        for falsy_val in (False, 0, None, np.bool_(False)):
            with self.subTest(falsy_val=repr(falsy_val)):
                self.assertFalse(PythonExecutor._join_matches((falsy_val,), cond, ctx))

        # Live execute(): 8-way DNF CASE exceeds normalize max_distance so ON stays bare CASE.
        flag_tables = {
            "a": [{"id": 1}, {"id": 2}, {"id": 3}],
            "b": [
                {"id": 1, "flag": np.bool_(True)},
                {"id": 2, "flag": np.bool_(False)},
                {"id": 3, "flag": None},
            ],
        }
        flag_schema = {"a": {"id": "INT"}, "b": {"id": "INT", "flag": "BOOLEAN"}}
        disjuncts = " OR ".join(f"(a.id = {i} AND b.id = {i})" for i in range(1, 9))
        sql_np_bool = (
            f"SELECT a.id, b.id AS bid FROM a JOIN b "
            f"ON CASE WHEN {disjuncts} THEN b.flag ELSE FALSE END "
            f"ORDER BY a.id"
        )
        self.assertEqual(
            execute(sql_np_bool, schema=flag_schema, tables=flag_tables).rows,
            [(1, 1)],
        )

        # Direct Plan: integer truthiness (1 matches; 0 and NULL do NOT match).
        int_tables = ensure_tables(
            {"a": [{"id": 1}, {"id": 2}, {"id": 3}], "b": [{"id": 1}, {"id": 2}, {"id": 3}]}
        )
        plan_int_on = planner.Plan(
            sqlglot.parse_one(
                "SELECT a.id, b.id AS bid FROM a AS a JOIN b AS b "
                "ON CASE WHEN a.id = 1 AND b.id = 1 THEN 1 "
                "WHEN a.id = 2 AND b.id = 2 THEN 0 "
                "ELSE NULL END"
            )
        )
        self.assertEqual(
            PythonExecutor(tables=int_tables).execute(plan_int_on).rows,
            [(1, 1)],
        )

    # ------------------------------------------------------------------
    # Bug 3: _compile_quantified drops negate=True on NOT LIKE / NOT ILIKE ANY/ALL
    # ------------------------------------------------------------------
    def test_bug3_quantified_not_like_and_not_ilike_any_all_3vl(self) -> None:
        # Compare executor's quantified NOT LIKE/ILIKE ANY/ALL against equivalent DuckDB aggregates.
        pairs = [
            (
                "SELECT v FROM s WHERE v NOT LIKE ANY (SELECT pat FROM p) ORDER BY v",
                "SELECT v FROM s WHERE (SELECT BOOL_OR(NOT (s.v LIKE p.pat)) FROM p) ORDER BY v",
            ),
            (
                "SELECT v FROM s WHERE v NOT LIKE ALL (SELECT pat FROM p) ORDER BY v",
                "SELECT v FROM s WHERE (SELECT BOOL_AND(NOT (s.v LIKE p.pat)) FROM p) ORDER BY v",
            ),
            (
                "SELECT v FROM s WHERE v NOT ILIKE ANY (SELECT pat FROM p) ORDER BY v",
                "SELECT v FROM s WHERE (SELECT BOOL_OR(NOT (s.v ILIKE p.pat)) FROM p) ORDER BY v",
            ),
            (
                "SELECT v FROM s WHERE v NOT ILIKE ALL (SELECT pat FROM p) ORDER BY v",
                "SELECT v FROM s WHERE (SELECT BOOL_AND(NOT (s.v ILIKE p.pat)) FROM p) ORDER BY v",
            ),
            # Positive control: NOT (v LIKE ANY (...)) negates the quantifier, NOT the element op.
            (
                "SELECT v FROM s WHERE NOT (v LIKE ANY (SELECT pat FROM p)) ORDER BY v",
                "SELECT v FROM s WHERE NOT (SELECT BOOL_OR(s.v LIKE p.pat) FROM p) ORDER BY v",
            ),
            # Positive control: non-negated LIKE ANY / LIKE ALL.
            (
                "SELECT v FROM s WHERE v LIKE ANY (SELECT pat FROM p) ORDER BY v",
                "SELECT v FROM s WHERE (SELECT BOOL_OR(s.v LIKE p.pat) FROM p) ORDER BY v",
            ),
            (
                "SELECT v FROM s WHERE v LIKE ALL (SELECT pat FROM p) ORDER BY v",
                "SELECT v FROM s WHERE (SELECT BOOL_AND(s.v LIKE p.pat) FROM p) ORDER BY v",
            ),
        ]
        for sql, duck_sql in pairs:
            with self.subTest(sql=sql):
                self._assert_matches_duckdb(sql, duckdb_sql=duck_sql, dialect="postgres")

        # Full 3VL projection check with NULL in subquery and NULL in outer column.
        sql_3vl = (
            "SELECT "
            "  v, "
            "  v NOT LIKE ANY (SELECT pat FROM p_null) AS nla, "
            "  v NOT LIKE ALL (SELECT pat FROM p_null) AS nlall, "
            "  v NOT ILIKE ANY (SELECT pat FROM p_null) AS nila, "
            "  v NOT ILIKE ALL (SELECT pat FROM p_null) AS nilall, "
            "  v NOT LIKE ANY (SELECT pat FROM p_empty) AS empty_any, "
            "  v NOT LIKE ALL (SELECT pat FROM p_empty) AS empty_all "
            "FROM s ORDER BY v NULLS LAST"
        )
        duck_3vl = (
            "SELECT "
            "  v, "
            "  (SELECT CASE WHEN BOOL_OR(NOT (s.v LIKE p_null.pat)) THEN TRUE "
            "               WHEN BOOL_OR(s.v IS NULL OR p_null.pat IS NULL) THEN NULL "
            "               ELSE FALSE END FROM p_null) AS nla, "
            "  (SELECT CASE WHEN BOOL_OR(s.v LIKE p_null.pat) THEN FALSE "
            "               WHEN BOOL_OR(s.v IS NULL OR p_null.pat IS NULL) THEN NULL "
            "               ELSE TRUE END FROM p_null) AS nlall, "
            "  (SELECT CASE WHEN BOOL_OR(NOT (s.v ILIKE p_null.pat)) THEN TRUE "
            "               WHEN BOOL_OR(s.v IS NULL OR p_null.pat IS NULL) THEN NULL "
            "               ELSE FALSE END FROM p_null) AS nila, "
            "  (SELECT CASE WHEN BOOL_OR(s.v ILIKE p_null.pat) THEN FALSE "
            "               WHEN BOOL_OR(s.v IS NULL OR p_null.pat IS NULL) THEN NULL "
            "               ELSE TRUE END FROM p_null) AS nilall, "
            "  FALSE AS empty_any, "
            "  TRUE AS empty_all "
            "FROM s ORDER BY v NULLS LAST"
        )
        self._assert_matches_duckdb(sql_3vl, duckdb_sql=duck_3vl, dialect="postgres")

    # ------------------------------------------------------------------
    # Bug 4: join_condition multi-table ON expression (`x.a + y.a = 10`) KeyError
    # ------------------------------------------------------------------
    def test_bug4_join_condition_multi_table_expression_no_keyerror(self) -> None:
        for sql in (
            "SELECT jx.a, jy.a AS ya FROM jx JOIN jy ON jx.a + jy.a = 10 ORDER BY jx.a, ya",
            "SELECT jx.a, jy.a AS ya FROM jx LEFT JOIN jy ON jx.a + jy.a = 10 ORDER BY jx.a, ya",
            "SELECT jx.a, jy.a AS ya FROM jx RIGHT JOIN jy ON jx.a + jy.a = 10 ORDER BY jx.a, ya",
            "SELECT jx.a, jy.a AS ya FROM jx FULL JOIN jy ON jx.a + jy.a = 10 ORDER BY jx.a, ya",
            "SELECT jx.a FROM jx SEMI JOIN jy ON jx.a + jy.a = 10 ORDER BY jx.a",
            "SELECT jx.a FROM jx ANTI JOIN jy ON jx.a + jy.a = 10 ORDER BY jx.a",
            # Equi-join key combined with multi-table arithmetic equality.
            (
                "SELECT jx.a, jx.b, jy.b AS yb FROM jx JOIN jy "
                "ON jx.a = jy.a AND jx.b + jy.b = 10 ORDER BY jx.a, jx.b, yb"
            ),
            # 3-table join with multi-table expression on 3rd join.
            (
                "SELECT jx.a, jy.a AS ya, jz.a AS za "
                "FROM jx JOIN jy ON jx.a = jy.a "
                "JOIN jz ON jx.a + jz.a = 15 "
                "ORDER BY jx.a, ya, za"
            ),
            (
                "SELECT jx.a, jy.a AS ya, jz.a AS za "
                "FROM jx JOIN jy ON jx.a + jy.a = 10 "
                "JOIN jz ON jx.a + jy.a = jz.a "
                "ORDER BY jx.a, ya, za"
            ),
            # DNF form with common multi-table equality across disjuncts.
            (
                "SELECT jx.a, jy.a AS ya FROM jx JOIN jy "
                "ON (jx.a + jy.a = 10 AND jx.b = 2) OR (jx.a + jy.a = 10 AND jx.b = 6) "
                "ORDER BY jx.a, ya"
            ),
        ):
            with self.subTest(sql=sql):
                self._assert_matches_duckdb(sql)

        # Direct join_condition() unit checks:
        multi_join = sqlglot.parse_one("SELECT * FROM x JOIN y ON x.a + y.a = 10").find(exp.Join)
        assert multi_join is not None
        src_keys, join_keys, _ = join_condition(multi_join)
        self.assertEqual(src_keys, [])
        self.assertEqual(join_keys, [])

        three_tbl_join = sqlglot.parse_one(
            "SELECT * FROM x JOIN z ON TRUE JOIN y ON x.a + y.a = z.a"
        ).args["joins"][1]
        src_keys3, join_keys3, _ = join_condition(three_tbl_join)
        self.assertEqual(src_keys3, [])
        self.assertEqual(join_keys3, [])

        # Positive control: single-table arithmetic key STILL extracts as hash-join key.
        single_join = sqlglot.parse_one("SELECT * FROM x JOIN y ON y.a + 1 = x.a").find(exp.Join)
        assert single_join is not None
        pos_src, pos_join, _ = join_condition(single_join)
        self.assertEqual([k.sql() for k in pos_src], ["x.a"])
        self.assertEqual([k.sql() for k in pos_join], ["y.a + 1"])

    # ------------------------------------------------------------------
    # Bug 5: hash_join unhashable (list/dict) keys & NaN object-identity matching
    # ------------------------------------------------------------------
    def test_bug5_hash_join_unhashable_keys_and_nan_semantics(self) -> None:
        # 5a. ARRAY (list) keys including nested NULLs across all join types vs DuckDB.
        arr_schema = {
            "la": {"id": "INT", "k": "INT[]"},
            "lb": {"id": "INT", "k": "INT[]"},
        }
        arr_tables = {
            "la": [
                {"id": 1, "k": [1, 2]},
                {"id": 2, "k": [1, None]},
                {"id": 3, "k": [3, 4]},
                {"id": 4, "k": None},
            ],
            "lb": [
                {"id": 10, "k": [1, 2]},
                {"id": 20, "k": [1, None]},
                {"id": 30, "k": [5, 6]},
                {"id": 40, "k": None},
            ],
        }
        self.con.execute(
            """
            CREATE TABLE la (id INT, k INT[]);
            INSERT INTO la VALUES (1, [1, 2]), (2, [1, NULL]), (3, [3, 4]), (4, NULL);
            CREATE TABLE lb (id INT, k INT[]);
            INSERT INTO lb VALUES (10, [1, 2]), (20, [1, NULL]), (30, [5, 6]), (40, NULL);
            """
        )
        for sql in (
            "SELECT la.id, lb.id AS bid FROM la JOIN lb ON la.k = lb.k ORDER BY la.id, bid",
            "SELECT la.id, lb.id AS bid FROM la LEFT JOIN lb ON la.k = lb.k ORDER BY la.id, bid",
            "SELECT la.id, lb.id AS bid FROM la RIGHT JOIN lb ON la.k = lb.k ORDER BY la.id, bid",
            "SELECT la.id, lb.id AS bid FROM la FULL JOIN lb ON la.k = lb.k ORDER BY la.id, bid",
            "SELECT la.id FROM la SEMI JOIN lb ON la.k = lb.k ORDER BY la.id",
            "SELECT la.id FROM la ANTI JOIN lb ON la.k = lb.k ORDER BY la.id",
        ):
            with self.subTest(sql=sql):
                expected = self.con.execute(sql).fetchall()
                actual = execute(sql, schema=arr_schema, tables=arr_tables, dialect="duckdb").rows
                self.assertEqual(actual, expected)

        # 5b. STRUCT / dict keys with differing key insertion order and nested lists/dicts.
        struct_schema = {
            "da": {"id": "INT", "k": "STRUCT(a INT, b INT)"},
            "db": {"id": "INT", "k": "STRUCT(a INT, b INT)"},
        }
        struct_tables = {
            "da": [
                {"id": 1, "k": {"a": 1, "b": 2}},
                {"id": 2, "k": {"a": 3, "b": None}},
                {"id": 3, "k": None},
            ],
            "db": [
                {"id": 10, "k": {"b": 2, "a": 1}},
                {"id": 20, "k": {"b": None, "a": 3}},
                {"id": 30, "k": {"a": 9, "b": 9}},
            ],
        }
        self.con.execute(
            """
            CREATE TABLE da (id INT, k STRUCT(a INT, b INT));
            INSERT INTO da VALUES (1, {'a': 1, 'b': 2}), (2, {'a': 3, 'b': NULL}), (3, NULL);
            CREATE TABLE db (id INT, k STRUCT(a INT, b INT));
            INSERT INTO db VALUES (10, {'a': 1, 'b': 2}), (20, {'a': 3, 'b': NULL}), (30, {'a': 9, 'b': 9});
            """
        )
        for sql in (
            "SELECT da.id, db.id AS bid FROM da JOIN db ON da.k = db.k ORDER BY da.id, bid",
            "SELECT da.id, db.id AS bid FROM da LEFT JOIN db ON da.k = db.k ORDER BY da.id, bid",
            "SELECT da.id FROM da SEMI JOIN db ON da.k = db.k ORDER BY da.id",
            "SELECT da.id FROM da ANTI JOIN db ON da.k = db.k ORDER BY da.id",
        ):
            with self.subTest(sql=sql):
                expected = self.con.execute(sql).fetchall()
                actual = execute(
                    sql, schema=struct_schema, tables=struct_tables, dialect="duckdb"
                ).rows
                self.assertEqual(actual, expected)

        # 5c. NaN equality consistency: hash_join must match nested_loop_join & ENV["EQ"] (NaN != NaN),
        # even when both sides reference the exact same NaN object (self-join or shared constant),
        # Decimal('NaN'), np.float32('nan'), or NaN nested inside list/dict.
        shared_nan = float("nan")
        shared_dec_nan = Decimal("NaN")
        shared_np_nan = np.float32("nan")
        nan_schema = {
            "fx": {"id": "INT", "f": "DOUBLE"},
            "fy": {"id": "INT", "f": "DOUBLE"},
        }
        nan_tables_same = {
            "fx": [
                {"id": 1, "f": shared_nan},
                {"id": 2, "f": 1.0},
                {"id": 3, "f": float("inf")},
                {"id": 4, "f": -0.0},
            ],
            "fy": [
                {"id": 10, "f": shared_nan},
                {"id": 20, "f": 1},  # int 1 == float 1.0 positive control
                {"id": 30, "f": float("inf")},
                {"id": 40, "f": 0.0},  # -0.0 == 0.0 positive control
            ],
        }
        self.assertEqual(
            execute(
                "SELECT fx.id, fy.id AS yid FROM fx JOIN fy ON fx.f = fy.f ORDER BY fx.id",
                schema=nan_schema,
                tables=nan_tables_same,
            ).rows,
            [(2, 20), (3, 30), (4, 40)],
        )
        # Self-join on table containing float('nan'): NaN must not match itself.
        self.assertEqual(
            execute(
                "SELECT a.id, b.id AS bid FROM fx AS a JOIN fx AS b ON a.f = b.f ORDER BY a.id",
                schema=nan_schema,
                tables=nan_tables_same,
            ).rows,
            [(2, 2), (3, 3), (4, 4)],
        )
        # LEFT JOIN / ANTI JOIN preserve NaN row as unmatched.
        self.assertEqual(
            execute(
                "SELECT fx.id, fy.id AS yid FROM fx LEFT JOIN fy ON fx.f = fy.f ORDER BY fx.id",
                schema=nan_schema,
                tables=nan_tables_same,
            ).rows,
            [(1, None), (2, 20), (3, 30), (4, 40)],
        )
        self.assertEqual(
            execute(
                "SELECT fx.id FROM fx ANTI JOIN fy ON fx.f = fy.f ORDER BY fx.id",
                schema=nan_schema,
                tables=nan_tables_same,
            ).rows,
            [(1,)],
        )
        # Decimal('NaN'), np.float32('nan'), and nested [1, NaN] / {'a': NaN}.
        for label, bad_val, good_val in (
            ("decimal_nan", shared_dec_nan, Decimal("2.5")),
            ("np_float32_nan", shared_np_nan, np.float32(2.5)),
            ("list_with_nan", [1, shared_nan], [1, 2]),
            ("dict_with_nan", {"k": shared_nan}, {"k": 2}),
        ):
            with self.subTest(label=label):
                t_tables = {
                    "t1": [{"id": 1, "k": bad_val}, {"id": 2, "k": good_val}],
                    "t2": [{"id": 10, "k": bad_val}, {"id": 20, "k": good_val}],
                }
                t_schema = {
                    "t1": {"id": "INT", "k": "UNKNOWN"},
                    "t2": {"id": "INT", "k": "UNKNOWN"},
                }
                self.assertEqual(
                    execute(
                        "SELECT t1.id, t2.id AS id2 FROM t1 JOIN t2 ON t1.k = t2.k ORDER BY t1.id",
                        schema=t_schema,
                        tables=t_tables,
                    ).rows,
                    [(2, 20)],
                )

    # ------------------------------------------------------------------
    # Bug 6: _register_subquery drops outer CTEs when subquery has its own WITH
    # ------------------------------------------------------------------
    def test_bug6_subquery_local_with_inherits_outer_ctes(self) -> None:
        for sql in (
            # Correlated scalar subquery with local MATERIALIZED WITH referencing outer CTE.
            (
                "WITH outer_cte AS MATERIALIZED (SELECT id, x FROM a) "
                "SELECT o.id, ("
                "  WITH inner_cte AS MATERIALIZED ("
                "    SELECT x FROM outer_cte WHERE id >= o.id ORDER BY x DESC"
                "  ) SELECT x FROM inner_cte LIMIT 1"
                ") AS mx "
                "FROM outer_cte AS o ORDER BY o.id"
            ),
            # EXISTS subquery with local WITH referencing outer CTE.
            (
                "WITH outer_cte AS MATERIALIZED (SELECT id, x FROM a) "
                "SELECT o.id FROM outer_cte AS o "
                "WHERE EXISTS ("
                "  WITH inner_cte AS MATERIALIZED (SELECT id FROM outer_cte WHERE x > 15) "
                "  SELECT 1 FROM inner_cte WHERE id = o.id"
                ") ORDER BY o.id"
            ),
            # IN subquery with local WITH referencing outer CTE.
            (
                "WITH outer_cte AS MATERIALIZED (SELECT id, x FROM a) "
                "SELECT o.id FROM outer_cte AS o "
                "WHERE o.id IN ("
                "  WITH inner_cte AS MATERIALIZED (SELECT id FROM outer_cte WHERE x >= 20) "
                "  SELECT id FROM inner_cte"
                ") ORDER BY o.id"
            ),
            # Local CTE shadowing outer CTE of the same name while referencing the outer CTE.
            (
                "WITH c AS MATERIALIZED (SELECT id, x FROM a) "
                "SELECT o.id, ("
                "  WITH c AS MATERIALIZED (SELECT id, x + 5 AS x FROM c) "
                "  SELECT x FROM c WHERE id = o.id LIMIT 1"
                ") AS shifted "
                "FROM c AS o ORDER BY o.id"
            ),
            # Two-level nested subqueries each with local WITH inheriting all enclosing CTEs.
            (
                "WITH c1 AS MATERIALIZED (SELECT id, x FROM a) "
                "SELECT o.id, ("
                "  WITH c2 AS MATERIALIZED (SELECT id, x + 1 AS x FROM c1) "
                "  SELECT ("
                "    WITH c3 AS MATERIALIZED (SELECT x + 2 AS x FROM c2 WHERE id = o.id) "
                "    SELECT x FROM c3 LIMIT 1"
                "  ) FROM c2 WHERE id = o.id LIMIT 1"
                ") AS deep_val "
                "FROM c1 AS o ORDER BY o.id"
            ),
            # Indirect correlation through an inherited CTE (c2 references o.id, c3 does not directly).
            (
                "WITH c1 AS MATERIALIZED (SELECT id, x FROM a) "
                "SELECT o.id, ("
                "  WITH c2 AS MATERIALIZED (SELECT id, x + o.id AS x FROM c1) "
                "  SELECT ("
                "    WITH c3 AS MATERIALIZED (SELECT SUM(x) AS sx FROM c2) "
                "    SELECT sx FROM c3"
                "  ) FROM c2 LIMIT 1"
                ") AS sum_val "
                "FROM c1 AS o ORDER BY o.id"
            ),
            # Correlated subquery with a derived table referencing outer column (must not poison cache).
            (
                "SELECT a.id, ("
                "  SELECT d.val FROM (SELECT b.v + a.x AS val FROM b) AS d LIMIT 1"
                ") AS r "
                "FROM a ORDER BY a.id"
            ),
            # Reviewer Repro 1A: unused correlated outer CTE `c2` must not leak `o.x` into inner subquery
            # where `o` is shadowed by `c AS o` (also tests self-table `a` scan RowReader isolation!).
            (
                "SELECT o.id, ("
                "  WITH c2 AS MATERIALIZED (SELECT id, x + o.x AS x FROM a) "
                "  SELECT c2.x + ("
                "    SELECT b.v FROM b WHERE b.id = o.id LIMIT 1"
                "  ) "
                "  FROM c2 "
                "  JOIN c AS o ON c2.id = o.id "
                "  WHERE o.id = 1 "
                "  LIMIT 1"
                ") AS val "
                "FROM a AS o "
                "ORDER BY o.id"
            ),
            # Reviewer Repro 1B (correlated inner CTE): same-name local CTE `tmp` completely
            # shadowing outer correlated `tmp` (correlated so eliminate_subqueries keeps it local).
            (
                "SELECT o.id, ("
                "  WITH tmp AS MATERIALIZED (SELECT id, x + o.x AS x FROM a) "
                "  SELECT tmp.x + ("
                "    WITH tmp AS MATERIALIZED (SELECT id, v AS x FROM b WHERE id = o.id) "
                "    SELECT tmp.x FROM tmp LIMIT 1"
                "  ) "
                "  FROM tmp "
                "  JOIN c AS o ON tmp.id = o.id "
                "  WHERE o.id = 1 "
                "  LIMIT 1"
                ") AS val "
                "FROM a AS o "
                "ORDER BY o.id"
            ),
            # Reviewer Repro 2: enclosing correlated CTE `c2` must evaluate in its defining lexical
            # outer_scope (`c1 AS o`), NOT under the middle query's shadowed `b AS o`.
            (
                "WITH c1 AS MATERIALIZED (SELECT id, x FROM a) "
                "SELECT o.id, ("
                "  WITH c2 AS MATERIALIZED (SELECT id, x + o.id AS x FROM c1) "
                "  SELECT o.id * 0 + ("
                "    WITH c3 AS MATERIALIZED (SELECT SUM(x) AS sx FROM c2) "
                "    SELECT sx FROM c3"
                "  ) "
                "  FROM b AS o "
                "  LIMIT 1"
                ") AS sum_val "
                "FROM c1 AS o "
                "ORDER BY o.id"
            ),
            # 3-level nested subquery referencing enclosing correlated CTE `c2` through an
            # intermediate subquery without its own WITH (tests transitive free-table cache key).
            (
                "WITH c1 AS MATERIALIZED (SELECT id, x FROM a) "
                "SELECT o.id, ("
                "  WITH c2 AS MATERIALIZED (SELECT id, x + o.id AS x FROM c1) "
                "  SELECT o.id * 0 + ("
                "    SELECT (SELECT SUM(x) FROM c2)"
                "  ) "
                "  FROM b AS o "
                "  LIMIT 1"
                ") AS deep_sum "
                "FROM c1 AS o "
                "ORDER BY o.id"
            ),
            # Subquery inside a shadowing local CTE `c` sees outer `c`, not local `c`.
            (
                "WITH c AS MATERIALIZED (SELECT id, x FROM a) "
                "SELECT o.id, ("
                "  WITH c AS MATERIALIZED ("
                "    SELECT id, x + (SELECT MAX(x) FROM c) AS x FROM a"
                "  ) "
                "  SELECT x FROM c WHERE id = o.id LIMIT 1"
                ") AS boosted "
                "FROM c AS o ORDER BY o.id"
            ),
            # Outer CTE shadowing a base table of the same name (`a`) inside inner subquery.
            (
                "WITH a AS MATERIALIZED (SELECT id, x + 100 AS x FROM a) "
                "SELECT o.id, ("
                "  WITH inner_cte AS MATERIALIZED (SELECT id, x FROM a) "
                "  SELECT x FROM inner_cte WHERE id = o.id LIMIT 1"
                ") AS ax "
                "FROM a AS o ORDER BY o.id"
            ),
            # Outer WITH RECURSIVE does not leak RECURSIVE flag into local non-recursive WITH UNION.
            (
                "WITH RECURSIVE r AS MATERIALIZED (SELECT id, x FROM a) "
                "SELECT o.id, ("
                "  WITH u AS MATERIALIZED ("
                "    SELECT id, x FROM r WHERE id = o.id "
                "    UNION ALL "
                "    SELECT id, x + 1 AS x FROM r WHERE id = o.id"
                "  ) "
                "  SELECT SUM(x) FROM u"
                ") AS total "
                "FROM r AS o ORDER BY o.id"
            ),
        ):
            with self.subTest(sql=sql):
                self._assert_matches_duckdb(sql)

        # Exact Reviewer Repro 1B executed directly on PythonExecutor (via qualify + Plan so
        # pre-existing eliminate_subqueries CTE-hoisting does not drop the inner non-correlated CTE).
        repro_1b_sql = (
            "SELECT o.id, ("
            "  WITH tmp AS MATERIALIZED (SELECT id, x + o.x AS x FROM a) "
            "  SELECT tmp.x + ("
            "    WITH tmp AS MATERIALIZED (SELECT id, v AS x FROM b) "
            "    SELECT tmp.x FROM tmp WHERE tmp.id = o.id LIMIT 1"
            "  ) "
            "  FROM tmp "
            "  JOIN c AS o ON tmp.id = o.id "
            "  WHERE o.id = 1 "
            "  LIMIT 1"
            ") AS val "
            "FROM a AS o "
            "ORDER BY o.id"
        )
        repro_1b_expected = _normalize_rows(self.con.execute(repro_1b_sql).fetchall())
        repro_1b_plan = planner.Plan(
            qualify(sqlglot.parse_one(repro_1b_sql, read="duckdb"), schema=self.schema)
        )
        self.assertEqual(
            _normalize_rows(
                PythonExecutor(tables=ensure_tables(self.tables)).execute(repro_1b_plan).rows
            ),
            repro_1b_expected,
        )

        # Direct Plan execution (without optimizer CTE inlining) for EXISTS with local WITH & aliased CTE.
        direct_sql = (
            "WITH outer_cte AS (SELECT a.id AS id, a.x AS x FROM a AS a) "
            "SELECT o.id AS id FROM outer_cte AS o "
            "WHERE EXISTS ("
            "  WITH inner_cte AS (SELECT oc.id AS id FROM outer_cte AS oc WHERE oc.x > 15) "
            "  SELECT 1 FROM inner_cte AS inner_cte WHERE inner_cte.id = o.id"
            ") ORDER BY o.id"
        )
        direct_plan = planner.Plan(sqlglot.parse_one(direct_sql))
        self.assertEqual(
            PythonExecutor(tables=ensure_tables(self.tables)).execute(direct_plan).rows,
            [(2,), (3,)],
        )

        # Ensure outer plan.ctes AST is not mutated (parent stays None) across subquery registration.
        self.assertIsNotNone(direct_plan.ctes)
        assert direct_plan.ctes is not None
        self.assertIsNone(direct_plan.ctes.parent)


if __name__ == "__main__":
    unittest.main()
