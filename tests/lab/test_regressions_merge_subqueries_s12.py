from __future__ import annotations

import importlib.util
import sqlite3
import unittest

import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel
from sqlglot.optimizer import RULES, optimize
from sqlglot.optimizer.eliminate_subqueries import eliminate_subqueries
from sqlglot.optimizer.merge_subqueries import merge_subqueries
from sqlglot.optimizer.qualify import qualify

_HAS_DUCKDB = importlib.util.find_spec("duckdb") is not None

SCHEMA: dict[str, object] = {
    "t1": {"id": "INT", "grp": "INT", "val": "INT"},
    "t": {"a": "INT", "b": "INT"},
}

SPARK_SCHEMA: dict[str, object] = {
    "t1": {"id": "INT", "arr": "ARRAY<INT>"},
}

DUCKDB_SETUP_SQL = """
CREATE TABLE t1 (id INT, grp INT, val INT);
INSERT INTO t1 VALUES (1, 1, 10), (2, 1, 20), (3, 2, 30), (4, 2, 40), (5, 3, 50);
CREATE TABLE t (a INT, b INT);
INSERT INTO t VALUES (1, 10), (1, 20), (2, 30);
"""

SQLITE_SETUP_SQL = """
CREATE TABLE t (a INT, b INT);
INSERT INTO t VALUES (1, 10), (1, 20), (2, 30);
"""


def _sort_rows(rows: list[tuple[object, ...]]) -> list[tuple[object, ...]]:
    return sorted(
        rows,
        key=lambda r: tuple((v is None, str(v) if v is not None else "") for v in r),
    )


def _run_duckdb(sql: str) -> list[tuple[object, ...]]:
    import duckdb

    con = duckdb.connect(":memory:")
    try:
        for stmt in DUCKDB_SETUP_SQL.strip().split(";"):
            if stmt.strip():
                con.execute(stmt)
        return _sort_rows(con.execute(sql).fetchall())
    finally:
        con.close()


def _run_sqlite(sql: str) -> list[tuple[object, ...]]:
    con = sqlite3.connect(":memory:")
    try:
        con.executescript(SQLITE_SETUP_SQL)
        return _sort_rows(con.execute(sql).fetchall())
    finally:
        con.close()


class TestMergeSubqueriesS12(unittest.TestCase):
    """Tier 1 regressions for merge_subqueries S12 (windowed derived tables & TABLESAMPLE)."""

    def _assert_duckdb_equiv(
        self,
        sql: str,
        expected_rows: list[tuple[object, ...]] | None = None,
        check_standalone: bool = True,
    ) -> tuple[exp.Expr, exp.Expr]:
        orig_ast = sqlglot.parse_one(sql, read="duckdb", error_level=ErrorLevel.RAISE)
        opt_ast = optimize(orig_ast.copy(), schema=SCHEMA, dialect="duckdb")
        merged_ast = merge_subqueries(qualify(orig_ast.copy(), schema=SCHEMA, dialect="duckdb"))

        if _HAS_DUCKDB:
            orig_rows = _run_duckdb(sql)
            opt_rows = _run_duckdb(opt_ast.sql("duckdb"))
            if expected_rows is not None:
                self.assertEqual(orig_rows, _sort_rows(expected_rows))
            self.assertEqual(
                opt_rows,
                orig_rows,
                msg=(
                    f"Full optimize diverged on DuckDB!\n"
                    f"ORIG: {sql}\n"
                    f"OPT : {opt_ast.sql('duckdb')}\n"
                    f"ORIG_ROWS: {orig_rows}\n"
                    f"OPT_ROWS : {opt_rows}"
                ),
            )
            if check_standalone:
                merged_rows = _run_duckdb(merged_ast.sql("duckdb"))
                self.assertEqual(
                    merged_rows,
                    orig_rows,
                    msg=(
                        f"Standalone merge_subqueries diverged on DuckDB!\n"
                        f"ORIG  : {sql}\n"
                        f"MERGED: {merged_ast.sql('duckdb')}\n"
                        f"ORIG_ROWS  : {orig_rows}\n"
                        f"MERGED_ROWS: {merged_rows}"
                    ),
                )

        return opt_ast, merged_ast

    def test_s12a_correlated_scalar_subquery_window_column(self) -> None:
        # Inlining ROW_NUMBER() inside correlated scalar `(SELECT s.rn)` made every row return 1!
        sql = (
            "SELECT s.id, (SELECT s.rn) AS rn "
            "FROM (SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM t1) AS s"
        )
        opt_ast, merged_ast = self._assert_duckdb_equiv(
            sql,
            expected_rows=[(1, 1), (2, 2), (3, 3), (4, 4), (5, 5)],
        )
        for tree in (opt_ast, merged_ast):
            select_node = tree.find(exp.Select)
            self.assertIsNotNone(select_node)
            if select_node is not None:
                for proj in select_node.selects:
                    subq = proj.find(exp.Subquery)
                    if subq is not None:
                        self.assertIsNone(subq.find(exp.Window))

    def test_s12b_using_sample_on_windowed_derived_table(self) -> None:
        # Merging pushed USING SAMPLE before ROW_NUMBER(), turning [(3,)] into [(1,)]!
        sql = (
            "SELECT s.rn "
            "FROM (SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM t1) AS s "
            "USING SAMPLE RESERVOIR (1 ROWS) REPEATABLE (1)"
        )
        self._assert_duckdb_equiv(sql, expected_rows=[(3,)])

        sql_two = (
            "SELECT s.rn "
            "FROM (SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM t1) AS s "
            "USING SAMPLE RESERVOIR (2 ROWS) REPEATABLE (1)"
        )
        self._assert_duckdb_equiv(sql_two, expected_rows=[(2,), (3,)])

    def test_s12c_derived_table_tablesample_not_erased(self) -> None:
        # 1. Standalone merge_subqueries(qualify(...)) AND full optimize() without
        # eliminate_subqueries on plain AND windowed derived-table TABLESAMPLE
        # (eliminate_subqueries.py's own `sample` preservation is tracked separately).
        rules_without_elim = tuple(r for r in RULES if r is not eliminate_subqueries)
        for derived_sql in (
            "SELECT s.id FROM (SELECT id FROM t1) AS s TABLESAMPLE RESERVOIR (1 ROWS) REPEATABLE (1)",
            "SELECT s.rn FROM (SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM t1) AS s "
            "TABLESAMPLE RESERVOIR (1 ROWS) REPEATABLE (1)",
        ):
            with self.subTest(derived_tablesample=derived_sql):
                orig_ast = sqlglot.parse_one(
                    derived_sql, read="duckdb", error_level=ErrorLevel.RAISE
                )
                merged_ast = merge_subqueries(
                    qualify(orig_ast.copy(), schema=SCHEMA, dialect="duckdb")
                )
                opt_no_elim = optimize(
                    orig_ast.copy(), schema=SCHEMA, dialect="duckdb", rules=rules_without_elim
                )
                self.assertIsNotNone(merged_ast.find(exp.TableSample))
                self.assertIsNotNone(opt_no_elim.find(exp.TableSample))
                if _HAS_DUCKDB:
                    orig_rows = _run_duckdb(derived_sql)
                    self.assertEqual(orig_rows, [(3,)])
                    self.assertEqual(_run_duckdb(merged_ast.sql("duckdb")), orig_rows)
                    self.assertEqual(_run_duckdb(opt_no_elim.sql("duckdb")), orig_rows)

        # 2. Full optimize() on plain AND windowed CTE TABLESAMPLE: merge_ctes must NOT merge
        # sampled CTE references!
        for cte_sql in (
            "WITH s AS (SELECT id FROM t1) "
            "SELECT s.id FROM s AS s TABLESAMPLE RESERVOIR (1 ROWS) REPEATABLE (1)",
            "WITH s AS (SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM t1) "
            "SELECT s.rn FROM s AS s TABLESAMPLE RESERVOIR (1 ROWS) REPEATABLE (1)",
        ):
            with self.subTest(cte_tablesample=cte_sql):
                opt_cte, merged_cte = self._assert_duckdb_equiv(cte_sql, expected_rows=[(3,)])
                self.assertIsNotNone(opt_cte.find(exp.TableSample))
                self.assertIsNotNone(merged_cte.find(exp.TableSample))

    def test_s12d_outer_group_by_and_having_with_windowed_derived_table(self) -> None:
        # DuckDB GROUP BY + aggregate on window column, and outer HAVING.
        group_max_sql = (
            "SELECT s.a, MAX(s.rn) AS mrn "
            "FROM (SELECT a, ROW_NUMBER() OVER (ORDER BY a, b) AS rn FROM t) AS s "
            "GROUP BY s.a"
        )
        self._assert_duckdb_equiv(group_max_sql, expected_rows=[(1, 2), (2, 3)])

        having_sql = (
            "SELECT COUNT(*) AS c "
            "FROM (SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM t1) AS s "
            "HAVING COUNT(*) > 0"
        )
        self._assert_duckdb_equiv(having_sql, expected_rows=[(5,)])

        # SQLite allows selecting bare non-grouped `s.rn` under `GROUP BY s.a`; merging collapsed
        # groups before computing ROW_NUMBER(), shifting `(2, 3)` to `(2, 2)`!
        for sq_sql in (
            "SELECT s.a, s.rn "
            "FROM (SELECT a, ROW_NUMBER() OVER (ORDER BY a, b) AS rn FROM t) AS s "
            "GROUP BY s.a",
            "SELECT s.a, s.rn "
            "FROM (SELECT a, ROW_NUMBER() OVER (ORDER BY a, b) AS rn FROM t) AS s "
            "GROUP BY s.a HAVING COUNT(*) > 0",
        ):
            with self.subTest(sqlite_sql=sq_sql):
                orig_ast = sqlglot.parse_one(sq_sql, read="sqlite", error_level=ErrorLevel.RAISE)
                opt_ast = optimize(orig_ast.copy(), schema=SCHEMA, dialect="sqlite")
                merged_ast = merge_subqueries(
                    qualify(orig_ast.copy(), schema=SCHEMA, dialect="sqlite")
                )
                orig_rows = _run_sqlite(sq_sql)
                self.assertEqual(orig_rows, [(1, 1), (2, 3)])
                self.assertEqual(_run_sqlite(opt_ast.sql("sqlite")), orig_rows)
                self.assertEqual(_run_sqlite(merged_ast.sql("sqlite")), orig_rows)

    def test_s12e_srf_nested_window_distinct_on_qualify_lambda_lateral_view_prewhere(
        self,
    ) -> None:
        # 1. Outer SRF UNNEST([1, 2]) multiplies rows; merging runs ROW_NUMBER() after expansion.
        unnest_sql = (
            "SELECT s.id, s.rn, UNNEST([1, 2]) AS u "
            "FROM (SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM t1) AS s"
        )
        self._assert_duckdb_equiv(
            unnest_sql,
            expected_rows=[
                (1, 1, 1),
                (1, 1, 2),
                (2, 2, 1),
                (2, 2, 2),
                (3, 3, 1),
                (3, 3, 2),
                (4, 4, 1),
                (4, 4, 2),
                (5, 5, 1),
                (5, 5, 2),
            ],
        )

        # 2. Nested exp.Window: ROW_NUMBER() OVER (PARTITION BY s.rn)
        nested_win_sql = (
            "SELECT s.id, ROW_NUMBER() OVER (PARTITION BY s.rn ORDER BY s.id) AS rn2 "
            "FROM (SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM t1) AS s"
        )
        opt_nw, merged_nw = self._assert_duckdb_equiv(
            nested_win_sql,
            expected_rows=[(1, 1), (2, 1), (3, 1), (4, 1), (5, 1)],
        )
        for tree in (opt_nw, merged_nw):
            for win in tree.find_all(exp.Window):
                self.assertEqual(len(list(win.find_all(exp.Window))), 1)

        # 3. Named WINDOW clause referencing inner window column: WINDOW w AS (PARTITION BY s.rn)
        named_win_sql = (
            "SELECT s.id, ROW_NUMBER() OVER w AS rn2 "
            "FROM (SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM t1) AS s "
            "WINDOW w AS (PARTITION BY s.rn ORDER BY s.id)"
        )
        opt_named, merged_named = self._assert_duckdb_equiv(
            named_win_sql,
            expected_rows=[(1, 1), (2, 1), (3, 1), (4, 1), (5, 1)],
        )
        for tree in (opt_named, merged_named):
            for win in tree.find_all(exp.Window):
                self.assertEqual(len(list(win.find_all(exp.Window))), 1)

        # 4. DISTINCT ON (s.rn) must not inline ROW_NUMBER() into DISTINCT ON!
        distinct_on_sql = (
            "SELECT DISTINCT ON (s.rn) s.id, s.rn "
            "FROM (SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM t1) AS s "
            "ORDER BY s.rn, s.id"
        )
        opt_do, merged_do = self._assert_duckdb_equiv(
            distinct_on_sql,
            expected_rows=[(1, 1), (2, 2), (3, 3), (4, 4), (5, 5)],
        )
        for tree in (opt_do, merged_do):
            distinct = tree.find(exp.Distinct)
            if distinct is not None:
                self.assertIsNone(distinct.find(exp.Window))

        # 5. QUALIFY referencing s.rn (live DuckDB + Snowflake QUALIFY s.rn = 1)
        qualify_duck_sql = (
            "SELECT s.id, s.rn "
            "FROM (SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM t1) AS s "
            "QUALIFY COUNT(*) OVER (PARTITION BY s.rn) = 1 AND s.rn = 1"
        )
        opt_qd, merged_qd = self._assert_duckdb_equiv(qualify_duck_sql, expected_rows=[(1, 1)])
        for tree in (opt_qd, merged_qd):
            for win in tree.find_all(exp.Window):
                self.assertEqual(len(list(win.find_all(exp.Window))), 1)

        qualify_sf_sql = (
            "SELECT s.id, s.rn "
            "FROM (SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM t1) AS s "
            "QUALIFY s.rn = 1"
        )
        sf_merged = merge_subqueries(
            qualify(
                sqlglot.parse_one(qualify_sf_sql, read="snowflake", error_level=ErrorLevel.RAISE),
                schema=SCHEMA,
                dialect="snowflake",
            )
        )
        sf_qualify = sf_merged.find(exp.Qualify)
        self.assertIsNotNone(sf_qualify)
        if sf_qualify is not None:
            self.assertIsNone(sf_qualify.find(exp.Window))

        # 6. exp.Lambda referencing inner window column: must not inline Window inside Lambda.
        lambda_sql = (
            "SELECT s.id, LIST_TRANSFORM([1, 2], LAMBDA x : x + s.rn) AS xs "
            "FROM (SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM t1) AS s"
        )
        opt_lam, merged_lam = self._assert_duckdb_equiv(
            lambda_sql,
            expected_rows=[
                (1, [2, 3]),
                (2, [3, 4]),
                (3, [4, 5]),
                (4, [5, 6]),
                (5, [6, 7]),
            ],
        )
        for tree in (opt_lam, merged_lam):
            for lam in tree.find_all(exp.Lambda):
                self.assertIsNone(lam.find(exp.Window))

        # 7. Spark LATERAL VIEW EXPLODE multiplies rows -> must not merge windowed derived table.
        spark_sql = (
            "SELECT s.id, s.rn, e.x "
            "FROM (SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS rn, arr FROM t1) AS s "
            "LATERAL VIEW EXPLODE(s.arr) e AS x"
        )
        spark_merged = merge_subqueries(
            qualify(
                sqlglot.parse_one(spark_sql, read="spark", error_level=ErrorLevel.RAISE),
                schema=SPARK_SCHEMA,
                dialect="spark",
            )
        )
        self.assertIsNotNone(spark_merged.find(exp.Subquery))

        # 8. ClickHouse PREWHERE filters rows before SELECT -> must not merge windowed derived table.
        ch_sql = (
            "SELECT s.id, s.rn "
            "FROM (SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM t1) AS s "
            "PREWHERE s.id > 1"
        )
        ch_merged = merge_subqueries(
            qualify(
                sqlglot.parse_one(ch_sql, read="clickhouse", error_level=ErrorLevel.RAISE),
                schema=SCHEMA,
                dialect="clickhouse",
            )
        )
        self.assertIsNotNone(ch_merged.find(exp.Subquery))

    def test_s12f_positive_control_plain_limit_still_merges(self) -> None:
        # Plain outer LIMIT without filtering/grouping/sampling/SRF/nested-window still merges!
        sql = (
            "SELECT s.id, s.rn "
            "FROM (SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM t1) AS s "
            "LIMIT 2"
        )
        opt_ast, merged_ast = self._assert_duckdb_equiv(sql, expected_rows=[(1, 1), (2, 2)])
        self.assertEqual(list(opt_ast.find_all(exp.Subquery)), [])
        self.assertEqual(list(opt_ast.find_all(exp.CTE)), [])
        self.assertEqual(list(merged_ast.find_all(exp.Subquery)), [])


if __name__ == "__main__":
    unittest.main()
