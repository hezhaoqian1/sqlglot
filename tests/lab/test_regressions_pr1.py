from __future__ import annotations

import collections
import importlib.util
import sqlite3
import unittest
from collections.abc import Sequence
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.optimizer import optimize
from sqlglot.optimizer.eliminate_joins import eliminate_joins

SCHEMA: dict[str, object] = {
    "x": {"a": "INT", "b": "INT", "c": "INT"},
    "y": {"b": "INT", "c": "INT"},
    "z": {"b": "INT", "c": "INT"},
}

DUCKDB_SCHEMA: dict[str, object] = {
    **SCHEMA,
    "y_arr": {"b": "INT", "arr": "ARRAY<INT>"},
}

X_ROWS: tuple[tuple[int | None, ...], ...] = (
    (1, 1, 1),
    (2, 1, 2),
    (3, 2, 3),
    (4, 3, 1),
    (5, None, 2),
)

Y_ROWS: tuple[tuple[int | None, ...], ...] = (
    (1, 10),
    (1, 20),
    (2, 10),
    (2, 30),
    (None, 40),
)

Z_ROWS: tuple[tuple[int | None, ...], ...] = (
    (1, 100),
    (2, 200),
    (None, 300),
)

Y_ARR_ROWS: tuple[tuple[Any, ...], ...] = (
    (1, [1, 2]),
    (2, [3]),
    (None, []),
)


def _has_duckdb() -> bool:
    return importlib.util.find_spec("duckdb") is not None


def _canon(rows: Sequence[Sequence[Any]]) -> collections.Counter[tuple[tuple[int, str], ...]]:
    return collections.Counter(
        tuple((0, "") if v is None else (1, repr(v)) for v in row) for row in rows
    )


class TestPR1EliminateJoinsRegressions(unittest.TestCase):
    sqlite_conn: sqlite3.Connection
    duck_conn: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.sqlite_conn = sqlite3.connect(":memory:")
        cls.sqlite_conn.execute("CREATE TABLE x (a INT, b INT, c INT)")
        cls.sqlite_conn.execute("CREATE TABLE y (b INT, c INT)")
        cls.sqlite_conn.execute("CREATE TABLE z (b INT, c INT)")
        cls.sqlite_conn.executemany("INSERT INTO x VALUES (?, ?, ?)", X_ROWS)
        cls.sqlite_conn.executemany("INSERT INTO y VALUES (?, ?)", Y_ROWS)
        cls.sqlite_conn.executemany("INSERT INTO z VALUES (?, ?)", Z_ROWS)
        cls.sqlite_conn.commit()

        if _has_duckdb():
            import duckdb

            cls.duck_conn = duckdb.connect(":memory:")
            cls.duck_conn.execute("CREATE TABLE x (a INT, b INT, c INT)")
            cls.duck_conn.execute("CREATE TABLE y (b INT, c INT)")
            cls.duck_conn.execute("CREATE TABLE z (b INT, c INT)")
            cls.duck_conn.execute("CREATE TABLE y_arr (b INT, arr INT[])")
            cls.duck_conn.executemany("INSERT INTO x VALUES (?, ?, ?)", X_ROWS)
            cls.duck_conn.executemany("INSERT INTO y VALUES (?, ?)", Y_ROWS)
            cls.duck_conn.executemany("INSERT INTO z VALUES (?, ?)", Z_ROWS)
            cls.duck_conn.executemany("INSERT INTO y_arr VALUES (?, ?)", Y_ARR_ROWS)
        else:
            cls.duck_conn = None

    @classmethod
    def tearDownClass(cls) -> None:
        cls.sqlite_conn.close()
        if cls.duck_conn is not None:
            cls.duck_conn.close()

    def _assert_join_preserved(self, sql: str, dialect: str = "") -> exp.Expr:
        expr = sqlglot.parse_one(sql, read=dialect)
        out = eliminate_joins(expr.copy())
        self.assertGreater(
            len(list(out.find_all(exp.Join))),
            0,
            msg=f"Join was wrongly eliminated for ({dialect or 'base'}): {sql}\nGot: {out.sql(dialect)}",
        )
        return out

    def _assert_join_eliminated(self, sql: str, dialect: str = "") -> exp.Expr:
        expr = sqlglot.parse_one(sql, read=dialect)
        out = eliminate_joins(expr.copy())
        self.assertEqual(
            len(list(out.find_all(exp.Join))),
            0,
            msg=f"Expected join elimination for ({dialect or 'base'}): {sql}\nGot: {out.sql(dialect)}",
        )
        return out

    def _assert_duckdb_equiv(self, sql: str) -> None:
        if self.duck_conn is None:
            return
        orig_rows = self.duck_conn.execute(sql).fetchall()
        opt_sql = optimize(sql, schema=DUCKDB_SCHEMA, dialect="duckdb").sql(dialect="duckdb")
        opt_rows = self.duck_conn.execute(opt_sql).fetchall()
        self.assertEqual(
            _canon(orig_rows),
            _canon(opt_rows),
            msg=(
                f"DuckDB semantic mismatch!\n"
                f"ORIG: {sql}\n"
                f"OPT : {opt_sql}\n"
                f"ORIG RES ({len(orig_rows)}): {orig_rows}\n"
                f"OPT  RES ({len(opt_rows)}): {opt_rows}"
            ),
        )

    def _assert_duckdb_eliminate_joins_equiv(self, sql: str) -> None:
        if self.duck_conn is None:
            return
        orig_rows = self.duck_conn.execute(sql).fetchall()
        ej_sql = eliminate_joins(sqlglot.parse_one(sql, read="duckdb")).sql(dialect="duckdb")
        ej_rows = self.duck_conn.execute(ej_sql).fetchall()
        self.assertEqual(
            _canon(orig_rows),
            _canon(ej_rows),
            msg=(
                f"DuckDB eliminate_joins semantic mismatch!\n"
                f"ORIG: {sql}\n"
                f"EJ  : {ej_sql}\n"
                f"ORIG RES ({len(orig_rows)}): {orig_rows}\n"
                f"EJ   RES ({len(ej_rows)}): {ej_rows}"
            ),
        )

    def _assert_sqlite_equiv(self, sql: str) -> None:
        orig_rows = self.sqlite_conn.execute(sql).fetchall()
        opt_sql = optimize(sql, schema=SCHEMA, dialect="sqlite").sql(dialect="sqlite")
        opt_rows = self.sqlite_conn.execute(opt_sql).fetchall()
        self.assertEqual(
            _canon(orig_rows),
            _canon(opt_rows),
            msg=(
                f"SQLite semantic mismatch!\n"
                f"ORIG: {sql}\n"
                f"OPT : {opt_sql}\n"
                f"ORIG RES ({len(orig_rows)}): {orig_rows}\n"
                f"OPT  RES ({len(opt_rows)}): {opt_rows}"
            ),
        )

    def test_non_plain_group_by_not_eliminated(self) -> None:
        ast_only_cases: tuple[tuple[str, str], ...] = (
            (
                "mysql",
                "SELECT x.a FROM x LEFT JOIN (SELECT y.b FROM y GROUP BY y.b WITH ROLLUP) AS v ON x.b = v.b",
            ),
            (
                "clickhouse",
                "SELECT x.a FROM x LEFT JOIN (SELECT y.b FROM y GROUP BY y.b WITH TOTALS) AS v ON x.b = v.b",
            ),
            (
                "",
                "SELECT x.a FROM x LEFT JOIN (SELECT 1 AS one, y.b FROM y GROUP BY 1) AS v ON x.b = v.b",
            ),
            (
                "",
                "SELECT x.a FROM x LEFT JOIN (SELECT y.b AS k, y.c AS k FROM y GROUP BY y.b, y.c) AS v ON x.b = v.k",
            ),
            (
                "duckdb",
                "SELECT x.a FROM x LEFT JOIN (SELECT y.b, y.c FROM y GROUP BY ALL) AS v ON x.b = v.b",
            ),
        )
        for dialect, sql in ast_only_cases:
            with self.subTest(dialect=dialect or "base", sql=sql):
                self._assert_join_preserved(sql, dialect=dialect)

        duckdb_exec_cases: tuple[str, ...] = (
            "SELECT x.a FROM x LEFT JOIN (SELECT y.b FROM y GROUP BY y.b, ROLLUP(y.c)) AS v ON x.b = v.b",
            "SELECT x.a FROM x LEFT JOIN (SELECT y.b FROM y GROUP BY y.b, CUBE(y.c)) AS v ON x.b = v.b",
            "SELECT x.a FROM x LEFT JOIN (SELECT y.b FROM y GROUP BY y.b, GROUPING SETS ((y.c), ())) AS v ON x.b = v.b",
            "SELECT x.a FROM x LEFT JOIN (SELECT y.b, y.c FROM y GROUP BY ALL) AS v ON x.b = v.b",
            "SELECT x.a FROM x LEFT JOIN (SELECT 1 AS one, y.b FROM y GROUP BY 1, y.b) AS v ON x.b = v.b",
        )
        for sql in duckdb_exec_cases:
            with self.subTest(engine="duckdb", sql=sql):
                self._assert_join_preserved(sql, dialect="duckdb")
                self._assert_duckdb_equiv(sql)

    def test_group_by_with_srf_fanout_not_eliminated(self) -> None:
        cases = (
            "SELECT x.a FROM x LEFT JOIN (SELECT y.b, UNNEST([1, 2]) AS u FROM y GROUP BY y.b) AS v ON x.b = v.b",
            "SELECT x.a FROM x CROSS JOIN (SELECT UNNEST([1, 2]) AS u) AS v",
        )
        for sql in cases:
            with self.subTest(sql=sql):
                self._assert_join_preserved(sql, dialect="duckdb")
                self._assert_duckdb_equiv(sql)

    def test_distinct_and_union_edge_cases_not_eliminated(self) -> None:
        # Unnamed expression in DISTINCT / UNION
        sql_unnamed = (
            "SELECT x.a FROM x LEFT JOIN (SELECT DISTINCT y.b, y.c + 1 FROM y) AS v ON x.b = v.b"
        )
        self._assert_join_preserved(sql_unnamed, dialect="duckdb")
        self._assert_duckdb_equiv(sql_unnamed)
        self._assert_sqlite_equiv(sql_unnamed)

        # Star in DISTINCT
        sql_star = "SELECT x.a FROM x LEFT JOIN (SELECT DISTINCT * FROM y) AS v ON x.b = v.b"
        self._assert_join_preserved(sql_star, dialect="duckdb")
        self._assert_duckdb_equiv(sql_star)
        self._assert_sqlite_equiv(sql_star)

        # Duplicate output names in DISTINCT
        sql_dup = (
            "SELECT x.a FROM x LEFT JOIN (SELECT DISTINCT y.b AS b, y.c AS b FROM y) AS v "
            "ON x.b = v.b"
        )
        self._assert_join_preserved(sql_dup, dialect="duckdb")

        # alias_column_names: v(s, b) only joined on v.b, missing v.s!
        sql_alias_cols = (
            "SELECT x.a FROM x LEFT JOIN (SELECT DISTINCT y.c, y.b FROM y) AS v(s, b) ON x.b = v.b"
        )
        self._assert_join_preserved(sql_alias_cols, dialect="duckdb")
        self._assert_duckdb_equiv(sql_alias_cols)

        # UNION with unnamed extra column
        sql_union_unnamed = (
            "SELECT x.a FROM x LEFT JOIN ("
            "SELECT y.b, y.c + 1 FROM y UNION SELECT y.b, y.c + 2 FROM y"
            ") AS v ON x.b = v.b"
        )
        self._assert_join_preserved(sql_union_unnamed, dialect="duckdb")
        self._assert_duckdb_equiv(sql_union_unnamed)
        self._assert_sqlite_equiv(sql_union_unnamed)

    def test_limit_variants_not_eliminated(self) -> None:
        ast_cases: tuple[tuple[str, str], ...] = (
            (
                "duckdb",
                "SELECT x.a FROM x LEFT JOIN (SELECT y.b FROM y LIMIT 50 PERCENT) AS v ON x.b = v.b",
            ),
            (
                "postgres",
                "SELECT x.a FROM x LEFT JOIN (SELECT y.b FROM y ORDER BY y.b FETCH FIRST 1 ROW WITH TIES) AS v ON x.b = v.b",
            ),
            (
                "clickhouse",
                "SELECT x.a FROM x LEFT JOIN (SELECT y.b FROM y LIMIT 1 BY y.c) AS v ON x.b = v.b",
            ),
            (
                "",
                "SELECT x.a FROM x LEFT JOIN (SELECT y.b FROM y LIMIT 2) AS v ON x.b = v.b",
            ),
            (
                "",
                "SELECT x.a FROM x LEFT JOIN (SELECT y.b FROM y LIMIT 1.5) AS v ON x.b = v.b",
            ),
        )
        for dialect, sql in ast_cases:
            with self.subTest(dialect=dialect or "base", sql=sql):
                self._assert_join_preserved(sql, dialect=dialect)

        # Live DuckDB execution for LIMIT 50 PERCENT (produces >1 rows -> fan-out!)
        sql_pct = (
            "SELECT x.a FROM x LEFT JOIN (SELECT y.b FROM y LIMIT 50 PERCENT) AS v ON x.b = v.b"
        )
        self._assert_duckdb_equiv(sql_pct)

        # Live DuckDB & SQLite for LIMIT 2
        sql_lim2 = "SELECT x.a FROM x LEFT JOIN (SELECT y.b FROM y ORDER BY y.b, y.c LIMIT 2) AS v ON x.b = v.b"
        self._assert_duckdb_equiv(sql_lim2)
        self._assert_sqlite_equiv(sql_lim2)

    def test_dnf_join_condition_reset_bug_not_eliminated(self) -> None:
        sql = (
            "SELECT x.a FROM x "
            "LEFT JOIN (SELECT DISTINCT y.b FROM y) AS v "
            "ON (x.b = v.b AND x.c = 1) OR (x.a = 2 AND x.c = 2) OR (x.b = v.b AND x.c = 3)"
        )
        self._assert_join_preserved(sql, dialect="duckdb")
        self._assert_duckdb_equiv(sql)
        self._assert_sqlite_equiv(sql)

    def test_s9_join_used_in_child_scopes_and_whole_row(self) -> None:
        # Correlated child EXISTS referencing v.b
        sql_exists = (
            "SELECT x.a FROM x "
            "LEFT JOIN (SELECT DISTINCT y.b FROM y) AS v ON x.b = v.b "
            "WHERE EXISTS (SELECT 1 FROM z WHERE z.b = v.b)"
        )
        self._assert_join_preserved(sql_exists, dialect="duckdb")
        self._assert_duckdb_equiv(sql_exists)
        self._assert_sqlite_equiv(sql_exists)

        # Correlated child scalar subquery referencing v.b
        sql_scalar = (
            "SELECT x.a, (SELECT MAX(z.c) FROM z WHERE z.b = v.b) AS m "
            "FROM x LEFT JOIN (SELECT DISTINCT y.b FROM y) AS v ON x.b = v.b"
        )
        self._assert_join_preserved(sql_scalar, dialect="duckdb")
        self._assert_duckdb_equiv(sql_scalar)
        self._assert_sqlite_equiv(sql_scalar)

        # Correlated LATERAL subquery referencing v.b
        sql_lateral = (
            "SELECT x.a, lat.val FROM x "
            "LEFT JOIN (SELECT DISTINCT y.b FROM y) AS v ON x.b = v.b "
            "LEFT JOIN LATERAL (SELECT v.b + 10 AS val) AS lat ON TRUE"
        )
        self._assert_join_preserved(sql_lateral, dialect="duckdb")
        self._assert_duckdb_equiv(sql_lateral)

        # Whole-row TableColumn references (SELECT x.a, v / TO_JSON(v))
        sql_whole_row = (
            "SELECT x.a, v FROM x LEFT JOIN (SELECT DISTINCT y.b FROM y) AS v ON x.b = v.b"
        )
        self._assert_join_preserved(sql_whole_row, dialect="duckdb")
        self._assert_duckdb_equiv(sql_whole_row)

        sql_to_json = (
            "SELECT x.a, TO_JSON(v) AS j FROM x "
            "LEFT JOIN (SELECT DISTINCT y.b FROM y) AS v ON x.b = v.b"
        )
        self._assert_join_preserved(sql_to_json, dialect="duckdb")
        self._assert_duckdb_equiv(sql_to_json)

    def test_positive_controls_valid_eliminations_still_happen(self) -> None:
        portable_cases: tuple[str, ...] = (
            # Simple DISTINCT join
            "SELECT x.a FROM x LEFT JOIN (SELECT DISTINCT y.b FROM y) AS v ON x.b = v.b",
            # Plain GROUP BY join
            "SELECT x.a FROM x LEFT JOIN (SELECT y.b FROM y GROUP BY y.b) AS v ON x.b = v.b",
            # Plain LIMIT 1 join
            "SELECT x.a FROM x LEFT JOIN (SELECT y.b FROM y LIMIT 1) AS v ON x.b = v.b",
            # Single-row aggregate CROSS JOIN
            "SELECT x.a FROM x CROSS JOIN (SELECT COUNT(*) AS cnt FROM y) AS v",
            # DNF where ALL disjuncts share the unique join key
            (
                "SELECT x.a FROM x LEFT JOIN (SELECT DISTINCT y.b FROM y) AS v "
                "ON (x.b = v.b AND x.c = 1) OR (x.b = v.b AND x.c = 2)"
            ),
            # Chained unused joins
            (
                "SELECT x.a FROM x "
                "LEFT JOIN (SELECT DISTINCT y.b FROM y) AS v1 ON x.b = v1.b "
                "LEFT JOIN (SELECT DISTINCT z.b FROM z) AS v2 ON v1.b = v2.b"
            ),
        )
        for sql in portable_cases:
            with self.subTest(sql=sql):
                self._assert_join_eliminated(sql, dialect="duckdb")
                self._assert_duckdb_equiv(sql)
                self._assert_sqlite_equiv(sql)

        # alias_column_names when ALL aliased unique columns are joined on
        sql_alias_all = (
            "SELECT x.a FROM x "
            "LEFT JOIN (SELECT DISTINCT y.b, y.c FROM y) AS v(s, t) "
            "ON x.b = v.s AND x.c = v.t"
        )
        self._assert_join_eliminated(sql_alias_all, dialect="duckdb")
        self._assert_duckdb_equiv(sql_alias_all)

    def test_red_team_pr1_counterexamples(self) -> None:
        # 1. DNF with NOT / IS NULL wrappers around equality (SQLite + DuckDB)
        sql_dnf_not = (
            "SELECT x.a FROM x "
            "LEFT JOIN (SELECT DISTINCT y.b FROM y) AS v "
            "ON NOT (x.b = v.b) OR (x.b = v.b AND x.a = 1)"
        )
        self._assert_join_preserved(sql_dnf_not, dialect="duckdb")
        self._assert_duckdb_equiv(sql_dnf_not)
        self._assert_sqlite_equiv(sql_dnf_not)

        sql_dnf_is_null = (
            "SELECT x.a FROM x "
            "LEFT JOIN (SELECT DISTINCT y.b FROM y) AS v "
            "ON (x.b = v.b) IS NULL OR (x.b = v.b AND x.a = 1)"
        )
        self._assert_join_preserved(sql_dnf_is_null, dialect="duckdb")
        self._assert_duckdb_equiv(sql_dnf_is_null)
        self._assert_sqlite_equiv(sql_dnf_is_null)

        # 2. Self-shadowing LATERAL & UNNEST inside EXISTS (DuckDB)
        # (Full optimize() currently hits separate qualify_columns BUG-13 on self-shadowing
        # LATERAL/UNNEST; test standalone eliminate_joins AST + live DuckDB equivalence here.)
        sql_self_shadow_lateral = (
            "SELECT x.a FROM x "
            "LEFT JOIN (SELECT DISTINCT y.b FROM y) AS v ON x.b = v.b "
            "WHERE EXISTS (SELECT 1 FROM LATERAL (SELECT v.b AS v) AS v WHERE v.v = 1)"
        )
        self._assert_join_preserved(sql_self_shadow_lateral, dialect="duckdb")
        self._assert_duckdb_eliminate_joins_equiv(sql_self_shadow_lateral)

        sql_self_shadow_unnest = (
            "SELECT x.a FROM x "
            "LEFT JOIN (SELECT y_arr.b, ANY_VALUE(y_arr.arr) AS arr FROM y_arr GROUP BY y_arr.b) AS v "
            "ON x.b = v.b "
            "WHERE EXISTS (SELECT 1 FROM UNNEST(v.arr) AS v(val) WHERE v.val = 2)"
        )
        self._assert_join_preserved(sql_self_shadow_unnest, dialect="duckdb")
        self._assert_duckdb_eliminate_joins_equiv(sql_self_shadow_unnest)

        # 3. Correlated CTE inside EXISTS (DuckDB)
        # (Full optimize() currently hits separate eliminate_subqueries BUG-14 hoisting
        # correlated CTE out of EXISTS; test standalone eliminate_joins AST + live DuckDB here.)
        sql_corr_cte_exists = (
            "SELECT x.a FROM x "
            "LEFT JOIN (SELECT y.b, MAX(y.c) AS c FROM y GROUP BY y.b) AS v ON x.b = v.b "
            "WHERE EXISTS (WITH c AS (SELECT v.c AS c) SELECT 1 FROM c WHERE c.c = 20)"
        )
        self._assert_join_preserved(sql_corr_cte_exists, dialect="duckdb")
        self._assert_duckdb_eliminate_joins_equiv(sql_corr_cte_exists)

        # 4. DuckDB USING SAMPLE 0 ROWS on CROSS JOIN (produces 0 rows -> must NOT eliminate!)
        sql_sample = "SELECT x.a FROM x CROSS JOIN (SELECT 1 AS b USING SAMPLE 0 ROWS) AS v"
        self._assert_join_preserved(sql_sample, dialect="duckdb")
        self._assert_duckdb_equiv(sql_sample)

        # 5. ClickHouse ORDER BY ... WITH FILL on CROSS JOIN (AST preservation)
        sql_with_fill = (
            "SELECT x.a FROM x CROSS JOIN (SELECT 1 AS b ORDER BY b WITH FILL FROM 1 TO 5) AS v"
        )
        self._assert_join_preserved(sql_with_fill, dialect="clickhouse")

        # 6. Case-insensitive GROUP BY alias shadowing (standalone eliminate_joins AST check)
        sql_ci_shadow = (
            "SELECT x.a FROM x LEFT JOIN (SELECT y.c AS B, b FROM y GROUP BY b) AS y ON x.a = y.b"
        )
        self._assert_join_preserved(sql_ci_shadow, dialect="")

        # 7. Risk #5a: Case-insensitive table alias reference (Y.b referencing AS y)
        sql_ci_alias_ref = (
            "SELECT x.a, Y.b FROM x LEFT JOIN (SELECT DISTINCT y.b FROM y) AS y ON x.b = y.b"
        )
        self._assert_join_preserved(sql_ci_alias_ref, dialect="")
        self._assert_duckdb_equiv(sql_ci_alias_ref)
        self._assert_sqlite_equiv(sql_ci_alias_ref)


if __name__ == "__main__":
    unittest.main()
