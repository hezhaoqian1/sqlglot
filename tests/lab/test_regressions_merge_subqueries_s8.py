from __future__ import annotations

import importlib.util
import sqlite3
import unittest

import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel
from sqlglot.optimizer import RULES, optimize
from sqlglot.optimizer.merge_subqueries import merge_subqueries
from sqlglot.optimizer.optimize_joins import optimize_joins
from sqlglot.optimizer.qualify import qualify

_HAS_DUCKDB = importlib.util.find_spec("duckdb") is not None

SCHEMA: dict[str, object] = {
    "t0": {"id": "INT"},
    "t1": {"id": "INT", "val": "INT"},
    "t2": {"id": "INT", "val": "INT"},
    "t3": {"id": "INT", "val": "INT"},
    "t4": {"id": "INT", "val": "INT"},
}

HIVE_SCHEMA: dict[str, object] = {
    "t1": {"id": "INT", "val": "INT", "arr": "ARRAY<INT>"},
    "t2": {"id": "INT", "val": "INT", "arr": "ARRAY<INT>"},
}

SETUP_SQL = """
CREATE TABLE t0 (id INT);
CREATE TABLE t1 (id INT, val INT);
INSERT INTO t1 VALUES (1, 10), (2, 20), (3, 30);
CREATE TABLE t2 (id INT, val INT);
INSERT INTO t2 VALUES (1, 100), (2, 200), (4, 400);
CREATE TABLE t3 (id INT, val INT);
INSERT INTO t3 VALUES (1, 1000), (2, 2000), (5, 5000);
CREATE TABLE t4 (id INT, val INT);
INSERT INTO t4 VALUES (1, 999);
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
        for stmt in SETUP_SQL.strip().split(";"):
            if stmt.strip():
                con.execute(stmt)
        return _sort_rows(con.execute(sql).fetchall())
    finally:
        con.close()


def _run_sqlite(sql: str) -> list[tuple[object, ...]]:
    con = sqlite3.connect(":memory:")
    try:
        con.executescript(SETUP_SQL)
        return _sort_rows(con.execute(sql).fetchall())
    finally:
        con.close()


def _assert_no_query_in_join_on(test_case: unittest.TestCase, tree: exp.Expr) -> None:
    for join in tree.find_all(exp.Join):
        on = join.args.get("on")
        if on is not None:
            test_case.assertIsNone(
                on.find(exp.Query),
                msg=f"Unexpected subquery inside JOIN ON clause: {tree.sql()}",
            )


class TestMergeSubqueriesS8(unittest.TestCase):
    """Tier 1 regressions for merge_subqueries BUG-1/S8 and join-associativity/scope guards."""

    def _assert_duckdb_equiv(
        self,
        sql: str,
        expected_rows: list[tuple[object, ...]] | None = None,
        check_standalone: bool = True,
    ) -> tuple[exp.Expr, exp.Expr]:
        orig_ast = sqlglot.parse_one(sql, read="duckdb", error_level=ErrorLevel.RAISE)
        opt_ast = optimize(orig_ast.copy(), schema=SCHEMA, dialect="duckdb")
        merged_ast = merge_subqueries(qualify(orig_ast.copy(), schema=SCHEMA, dialect="duckdb"))

        _assert_no_query_in_join_on(self, opt_ast)
        _assert_no_query_in_join_on(self, merged_ast)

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

    def test_s8_joined_derived_subquery_where_before_right_and_full_join(self) -> None:
        # S8a: RIGHT JOIN + derived-table EXISTS WHERE (previously silently lost 67% of rows!)
        s8a_sql = (
            "SELECT t1.id, s.id AS sid, t3.id AS t3_id "
            "FROM t1 "
            "JOIN (SELECT id FROM t2 WHERE EXISTS ("
            "SELECT 1 FROM t4 WHERE t4.id = t2.id OR t4.val = 0"
            ")) AS s ON t1.id = s.id "
            "RIGHT JOIN t3 ON t1.id = t3.id"
        )
        self._assert_duckdb_equiv(
            s8a_sql,
            expected_rows=[(1, 1, 1), (None, None, 2), (None, None, 5)],
        )

        # S8b: FULL OUTER JOIN + derived-table IN (SELECT ... LIMIT 1) WHERE
        s8b_sql = (
            "SELECT t1.id, s.id AS sid, t3.id AS t3_id "
            "FROM t1 "
            "JOIN (SELECT id FROM t2 WHERE id IN ("
            "SELECT id FROM t4 ORDER BY id LIMIT 1"
            ")) AS s ON t1.id = s.id "
            "FULL OUTER JOIN t3 ON t1.id = t3.id"
        )
        self._assert_duckdb_equiv(
            s8b_sql,
            expected_rows=[(1, 1, 1), (None, None, 2), (None, None, 5)],
        )

    def test_comma_join_associativity_before_right_and_full_join(self) -> None:
        # Comma join binds looser than explicit RIGHT/FULL JOIN:
        # `FROM t0, (SELECT ...) AS s RIGHT JOIN t3` means `t0 CROSS JOIN (s RIGHT JOIN t3)`.
        # `merge_subqueries` must NOT attach `WHERE` onto `, s` (turning `,` into `JOIN ... ON`),
        # which would silently flip associativity to `(t0 JOIN t2 ON ...) RIGHT JOIN t3`.
        # (Note: `optimize_joins` independently has bug OJ-1 rewriting `,` -> `CROSS JOIN` before
        # RIGHT/FULL JOIN, so here we verify both standalone `merge_subqueries` AND the full
        # optimizer pipeline excluding `optimize_joins`.)
        rules_without_oj = tuple(r for r in RULES if r is not optimize_joins)

        cases: tuple[tuple[str, list[tuple[object, ...]]], ...] = (
            (
                "SELECT t0.id, s.id AS sid, t3.id AS t3_id "
                "FROM t0, (SELECT id FROM t2 WHERE val = 100) AS s "
                "RIGHT JOIN t3 ON s.id = t3.id",
                [],
            ),
            (
                "SELECT t1.id, s.id AS sid, t3.id AS t3_id "
                "FROM t1, (SELECT id FROM t2 WHERE val = 100) AS s "
                "FULL OUTER JOIN t3 ON s.id = t3.id",
                [
                    (1, 1, 1),
                    (1, None, 2),
                    (1, None, 5),
                    (2, 1, 1),
                    (2, None, 2),
                    (2, None, 5),
                    (3, 1, 1),
                    (3, None, 2),
                    (3, None, 5),
                ],
            ),
        )
        for sql, expected in cases:
            with self.subTest(sql=sql):
                orig_ast = sqlglot.parse_one(sql, read="duckdb", error_level=ErrorLevel.RAISE)
                merged_ast = merge_subqueries(
                    qualify(orig_ast.copy(), schema=SCHEMA, dialect="duckdb")
                )
                opt_no_oj = optimize(
                    orig_ast.copy(), schema=SCHEMA, dialect="duckdb", rules=rules_without_oj
                )
                _assert_no_query_in_join_on(self, merged_ast)
                _assert_no_query_in_join_on(self, opt_no_oj)

                # Comma join must remain unmerged and free of an ON clause.
                first_join = merged_ast.args["joins"][0]
                self.assertIsNone(first_join.args.get("on"))
                self.assertIsNone(merged_ast.args.get("where"))

                if _HAS_DUCKDB:
                    orig_rows = _run_duckdb(sql)
                    self.assertEqual(orig_rows, _sort_rows(expected))
                    self.assertEqual(_run_duckdb(merged_ast.sql("duckdb")), orig_rows)
                    self.assertEqual(_run_duckdb(opt_no_oj.sql("duckdb")), orig_rows)

    def test_comma_join_scope_isolation(self) -> None:
        # In `FROM t1, t2 JOIN s ON ...`, `t1` is separated by a comma join and is NOT in scope
        # of `t2 JOIN s`'s ON clause.
        plain_sql = (
            "SELECT t1.id, t2.id AS t2_id, s.id AS sid "
            "FROM t1, t2 JOIN (SELECT id, val FROM t3 WHERE val = 1000) AS s ON t2.id = s.id"
        )
        opt_ast, _ = self._assert_duckdb_equiv(
            plain_sql,
            expected_rows=[(1, 1, 1), (2, 1, 1), (3, 1, 1)],
        )
        for join in opt_ast.find_all(exp.Join):
            on = join.args.get("on")
            if on is not None:
                self.assertNotIn("t1", exp.column_table_names(on))

        # Verify SQLite equivalence as well.
        sq_opt = optimize(
            sqlglot.parse_one(plain_sql, read="sqlite", error_level=ErrorLevel.RAISE),
            schema=SCHEMA,
            dialect="sqlite",
        )
        self.assertEqual(_run_sqlite(sq_opt.sql("sqlite")), _run_sqlite(plain_sql))

        # Correlated LATERAL referencing comma-joined `t1`: `t1.id` must NEVER be hoisted into
        # `t2 JOIN t3 ON ...` where `t1` is out of scope!
        lateral_sql = (
            "SELECT t1.id, t2.id AS t2_id, s.id AS sid "
            "FROM t1, t2 JOIN LATERAL (SELECT id FROM t3 WHERE id = t1.id) AS s ON t2.id = s.id"
        )
        lat_opt, _ = self._assert_duckdb_equiv(
            lateral_sql,
            expected_rows=[(1, 1, 1), (2, 2, 2)],
        )
        for join in lat_opt.find_all(exp.Join):
            on = join.args.get("on")
            if on is not None:
                self.assertNotIn("t1", exp.column_table_names(on))

    def test_non_on_capable_joins_and_outer_wrappers(self) -> None:
        # DuckDB-executable non-ON-capable & semi/anti/asof/parenthesized joins:
        duckdb_cases: tuple[tuple[str, list[tuple[object, ...]]], ...] = (
            (
                "SELECT t1.id FROM t1 ANTI JOIN (SELECT id FROM t2 WHERE val = 100) AS s "
                "ON t1.id = s.id",
                [(2,), (3,)],
            ),
            (
                "SELECT t1.id FROM t1 SEMI JOIN (SELECT id FROM t2 WHERE val = 100) AS s "
                "ON t1.id = s.id",
                [(1,)],
            ),
            (
                "SELECT t1.id FROM t1 NATURAL JOIN (SELECT id FROM t2 WHERE val = 100) AS s",
                [(1,)],
            ),
            (
                "SELECT t1.id, s.val FROM t1 JOIN (SELECT id, val FROM t2 WHERE val = 100) AS s "
                "USING (id)",
                [(1, 100)],
            ),
            (
                "SELECT t1.id, s.val FROM t1 ASOF JOIN "
                "(SELECT id, val FROM t2 WHERE val >= 100) AS s ON t1.id >= s.id",
                [(1, 100), (2, 200), (3, 200)],
            ),
            (
                "SELECT t1.id, s.id AS sid, t3.id AS t3_id "
                "FROM (t1 JOIN (SELECT id FROM t2 WHERE EXISTS ("
                "SELECT 1 FROM t4 WHERE t4.id = t2.id OR t4.val = 0"
                ")) AS s ON t1.id = s.id) "
                "RIGHT JOIN t3 ON t1.id = t3.id",
                [(1, 1, 1), (None, None, 2), (None, None, 5)],
            ),
        )
        for sql, expected in duckdb_cases:
            with self.subTest(duckdb_case=sql):
                opt_ast, merged_ast = self._assert_duckdb_equiv(sql, expected_rows=expected)
                for tree in (opt_ast, merged_ast):
                    for join in tree.find_all(exp.Join):
                        if join.method == "NATURAL":
                            self.assertIsNone(join.args.get("on"))
                        if join.args.get("using"):
                            self.assertIsNone(join.args.get("on"))

        # NATURAL JOIN and USING on SQLite as well.
        for sql in (
            "SELECT t1.id FROM t1 NATURAL JOIN (SELECT id FROM t2 WHERE val = 100) AS s",
            "SELECT t1.id, s.val FROM t1 JOIN (SELECT id, val FROM t2 WHERE val = 100) AS s "
            "USING (id)",
        ):
            with self.subTest(sqlite_case=sql):
                sq_opt = optimize(
                    sqlglot.parse_one(sql, read="sqlite", error_level=ErrorLevel.RAISE),
                    schema=SCHEMA,
                    dialect="sqlite",
                )
                self.assertEqual(_run_sqlite(sq_opt.sql("sqlite")), _run_sqlite(sql))

        # Spark LEFT ANTI JOIN: must not move inner WHERE to outer WHERE or corrupt ANTI JOIN.
        spark_anti = (
            "SELECT t1.id FROM t1 LEFT ANTI JOIN "
            "(SELECT id FROM t2 WHERE EXISTS (SELECT 1 FROM t4 WHERE t4.id = t2.id OR t4.val = 0)) "
            "AS s ON t1.id = s.id"
        )
        spark_merged = merge_subqueries(
            qualify(
                sqlglot.parse_one(spark_anti, read="spark", error_level=ErrorLevel.RAISE),
                schema=SCHEMA,
                dialect="spark",
            )
        )
        self.assertIsNone(spark_merged.args.get("where"))
        _assert_no_query_in_join_on(self, spark_merged)

        # TSQL OUTER APPLY: cannot accept ON and must not hoist inner WHERE to outer WHERE.
        tsql_apply = (
            "SELECT t1.id, s.id AS sid FROM t1 OUTER APPLY "
            "(SELECT id FROM t2 WHERE t2.val = 100) AS s"
        )
        tsql_merged = merge_subqueries(
            qualify(
                sqlglot.parse_one(tsql_apply, read="tsql", error_level=ErrorLevel.RAISE),
                schema=SCHEMA,
                dialect="tsql",
            )
        )
        self.assertIsNone(tsql_merged.args.get("where"))
        for join in tsql_merged.find_all(exp.Join):
            if join.kind == "APPLY":
                self.assertIsNone(join.args.get("on"))

        # Hive LATERAL VIEW OUTER: derived table with WHERE must not leak across LATERAL VIEW OUTER.
        hive_sql = (
            "SELECT t1.id, s.id AS sid, e.x "
            "FROM t1 JOIN (SELECT id, arr FROM t2 WHERE val = 100) AS s ON t1.id = s.id "
            "LATERAL VIEW OUTER EXPLODE(s.arr) e AS x"
        )
        hive_merged = merge_subqueries(
            qualify(
                sqlglot.parse_one(hive_sql, read="hive", error_level=ErrorLevel.RAISE),
                schema=HIVE_SCHEMA,
                dialect="hive",
            )
        )
        sqlglot.parse_one(hive_merged.sql("hive"), read="hive", error_level=ErrorLevel.RAISE)
        _assert_no_query_in_join_on(self, hive_merged)

        # Standalone merge_subqueries() WITHOUT qualify() and unqualified column in inner WHERE
        # before RIGHT JOIN: must NOT hoist unqualified `val = 100` into outer WHERE!
        unqualified_sql = (
            "SELECT t1.id, s.id AS sid, t3.id AS t3_id "
            "FROM t1 JOIN (SELECT id FROM t2 WHERE val = 100) AS s ON t1.id = s.id "
            "RIGHT JOIN t3 ON t1.id = t3.id"
        )
        unqual_merged = merge_subqueries(
            sqlglot.parse_one(unqualified_sql, read="duckdb", error_level=ErrorLevel.RAISE)
        )
        self.assertIsNone(unqual_merged.args.get("where"))
        if _HAS_DUCKDB:
            self.assertEqual(_run_duckdb(unqual_merged.sql("duckdb")), _run_duckdb(unqualified_sql))

    def test_case_preserving_quoted_aliases(self) -> None:
        # Quoted `"A"` vs `"a"` are distinct identifiers in case-sensitive/quoted contexts.
        sql = (
            'SELECT "A".id, s.id AS sid, t3.id AS t3_id '
            'FROM t1 AS "A" '
            'JOIN (SELECT id FROM t2 AS "a" WHERE "a".val = 100) AS s ON "A".id = s.id '
            'RIGHT JOIN t3 ON "A".id = t3.id'
        )
        self._assert_duckdb_equiv(
            sql,
            expected_rows=[(1, 1, 1), (None, None, 2), (None, None, 5)],
        )

    def test_positive_controls_safe_merges_preserved(self) -> None:
        # 1. Plain column filter in JOIN before RIGHT JOIN still merges cleanly into ON clause.
        safe_right_sql = (
            "SELECT t1.id, s.id AS sid, t3.id AS t3_id "
            "FROM t1 JOIN (SELECT id, val FROM t2 WHERE val = 100) AS s ON t1.id = s.id "
            "RIGHT JOIN t3 ON t1.id = t3.id"
        )
        opt_safe, merged_safe = self._assert_duckdb_equiv(
            safe_right_sql,
            expected_rows=[(1, 1, 1), (None, None, 2), (None, None, 5)],
        )
        self.assertEqual(list(opt_safe.find_all(exp.Subquery)), [])
        self.assertEqual(list(merged_safe.find_all(exp.Subquery)), [])
        self.assertIsNone(opt_safe.args.get("where"))

        # 2. Constant `WHERE FALSE` inside JOIN before RIGHT JOIN merges into ON, NOT outer WHERE.
        where_false_sql = (
            "SELECT t1.id, s.id AS sid, t3.id AS t3_id "
            "FROM t1 JOIN (SELECT id FROM t2 WHERE FALSE) AS s ON t1.id = s.id "
            "RIGHT JOIN t3 ON t1.id = t3.id"
        )
        opt_false, merged_false = self._assert_duckdb_equiv(
            where_false_sql,
            expected_rows=[(None, None, 1), (None, None, 2), (None, None, 5)],
        )
        self.assertEqual(list(opt_false.find_all(exp.Subquery)), [])
        self.assertEqual(list(merged_false.find_all(exp.Subquery)), [])
        self.assertIsNone(opt_false.args.get("where"))

        # 3. Non-null-extended JOIN with EXISTS (no later RIGHT/FULL JOIN) still merges by
        # hoisting EXISTS to outer WHERE (never into JOIN ... ON!).
        non_null_ext_sql = (
            "SELECT t1.id, s.id AS sid "
            "FROM t1 JOIN (SELECT id FROM t2 WHERE EXISTS ("
            "SELECT 1 FROM t4 WHERE t4.id = t2.id OR t4.val = 0"
            ")) AS s ON t1.id = s.id"
        )
        opt_hoist, merged_hoist = self._assert_duckdb_equiv(
            non_null_ext_sql,
            expected_rows=[(1, 1)],
        )
        self.assertEqual(list(opt_hoist.find_all(exp.CTE)), [])
        self.assertIsNotNone(opt_hoist.args.get("where"))
        self.assertIsNotNone(merged_hoist.args.get("where"))


if __name__ == "__main__":
    unittest.main()
