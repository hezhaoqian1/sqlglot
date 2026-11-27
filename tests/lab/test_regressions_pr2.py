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
from sqlglot.optimizer.optimize_joins import optimize_joins
from sqlglot.optimizer.pushdown_predicates import pushdown_predicates

SCHEMA: dict[str, object] = {
    "x": {"a": "INT", "b": "INT", "c": "INT"},
    "y": {"b": "INT", "c": "INT"},
    "z": {"b": "INT", "c": "INT"},
    "t": {"id": "INT", "b": "INT"},
    "t1": {"id": "INT", "val": "INT"},
    "t2": {"id": "INT", "score": "INT"},
    "t3": {"id": "INT", "ref_id": "INT", "weight": "INT"},
}

DUCKDB_SCHEMA: dict[str, object] = {
    **SCHEMA,
    "ya": {"b": "INT", "arr": "ARRAY<INT>"},
    "w": {"b": "INT", "c": "INT"},
}

X_ROWS: tuple[tuple[int | None, ...], ...] = (
    (1, 1, 10),
    (2, 1, 20),
    (3, 2, 30),
    (4, 3, 40),
    (None, 2, 50),
    (5, None, 60),
)

Y_ROWS: tuple[tuple[int | None, ...], ...] = (
    (1, 10),
    (2, 20),
    (4, 40),
    (None, 50),
)

Z_ROWS: tuple[tuple[int | None, ...], ...] = (
    (1, 10),
    (2, 20),
    (3, 30),
    (None, 40),
)

T_ROWS: tuple[tuple[int | None, ...], ...] = (
    (1, 10),
    (2, 20),
    (10, 1),
    (20, 2),
)

T1_ROWS: tuple[tuple[int | None, ...], ...] = (
    (1, 10),
    (2, 20),
    (3, None),
    (None, 40),
)

T2_ROWS: tuple[tuple[int | None, ...], ...] = (
    (1, 50),
    (1, 200),
    (2, 150),
    (4, 300),
    (None, 250),
)

T3_ROWS: tuple[tuple[int | None, ...], ...] = (
    (1, 1, 5),
    (2, 2, -2),
    (3, 4, 10),
    (4, None, 0),
)


def _has_duckdb() -> bool:
    return importlib.util.find_spec("duckdb") is not None


def _canon(rows: Sequence[Sequence[Any]]) -> collections.Counter[tuple[tuple[int, str], ...]]:
    return collections.Counter(
        tuple((0, "") if v is None else (1, repr(v)) for v in row) for row in rows
    )


class TestPR2SpotCheckRegressions(unittest.TestCase):
    sqlite_conn: sqlite3.Connection
    duck_conn: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.sqlite_conn = sqlite3.connect(":memory:")
        cls._load_tables(cls.sqlite_conn)
        cls.sqlite_conn.commit()

        if _has_duckdb():
            import duckdb

            cls.duck_conn = duckdb.connect(":memory:")
            cls._load_tables(cls.duck_conn)
            cls.duck_conn.execute("CREATE TABLE ya (b INT, arr INT[])")
            cls.duck_conn.execute("CREATE TABLE w (b INT, c INT)")
            cls.duck_conn.executemany(
                "INSERT INTO ya VALUES (?, ?)", [(1, [10, 20]), (2, [20, 30]), (None, [])]
            )
            cls.duck_conn.executemany("INSERT INTO w VALUES (?, ?)", [(1, 10), (2, 20), (1, 20)])
        else:
            cls.duck_conn = None

    @staticmethod
    def _load_tables(conn: Any) -> None:
        conn.execute("CREATE TABLE x (a INT, b INT, c INT)")
        conn.execute("CREATE TABLE y (b INT, c INT)")
        conn.execute("CREATE TABLE z (b INT, c INT)")
        conn.execute("CREATE TABLE t (id INT, b INT)")
        conn.execute("CREATE TABLE t1 (id INT, val INT)")
        conn.execute("CREATE TABLE t2 (id INT, score INT)")
        conn.execute("CREATE TABLE t3 (id INT, ref_id INT, weight INT)")
        conn.executemany("INSERT INTO x VALUES (?, ?, ?)", X_ROWS)
        conn.executemany("INSERT INTO y VALUES (?, ?)", Y_ROWS)
        conn.executemany("INSERT INTO z VALUES (?, ?)", Z_ROWS)
        conn.executemany("INSERT INTO t VALUES (?, ?)", T_ROWS)
        conn.executemany("INSERT INTO t1 VALUES (?, ?)", T1_ROWS)
        conn.executemany("INSERT INTO t2 VALUES (?, ?)", T2_ROWS)
        conn.executemany("INSERT INTO t3 VALUES (?, ?, ?)", T3_ROWS)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.sqlite_conn.close()
        if cls.duck_conn is not None:
            cls.duck_conn.close()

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

    def _assert_duckdb_rule_equiv(self, sql: str, rule_fn: Any) -> None:
        if self.duck_conn is None:
            return
        orig_rows = self.duck_conn.execute(sql).fetchall()
        rewritten = rule_fn(sqlglot.parse_one(sql, read="duckdb")).sql(dialect="duckdb")
        rewritten_rows = self.duck_conn.execute(rewritten).fetchall()
        self.assertEqual(
            _canon(orig_rows),
            _canon(rewritten_rows),
            msg=(
                f"DuckDB standalone rule semantic mismatch!\n"
                f"ORIG: {sql}\n"
                f"RULE: {rewritten}\n"
                f"ORIG RES ({len(orig_rows)}): {orig_rows}\n"
                f"RULE RES ({len(rewritten_rows)}): {rewritten_rows}"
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

    def _assert_sqlite_rule_equiv(self, sql: str, rule_fn: Any) -> None:
        orig_rows = self.sqlite_conn.execute(sql).fetchall()
        rewritten = rule_fn(sqlglot.parse_one(sql, read="sqlite")).sql(dialect="sqlite")
        rewritten_rows = self.sqlite_conn.execute(rewritten).fetchall()
        self.assertEqual(
            _canon(orig_rows),
            _canon(rewritten_rows),
            msg=(
                f"SQLite standalone rule semantic mismatch!\n"
                f"ORIG: {sql}\n"
                f"RULE: {rewritten}\n"
                f"ORIG RES ({len(orig_rows)}): {orig_rows}\n"
                f"RULE RES ({len(rewritten_rows)}): {rewritten_rows}"
            ),
        )

    def test_risk1_parenthesized_right_and_full_join_null_3vl(self) -> None:
        cases = (
            "SELECT x.a, y.b FROM ((SELECT a, b FROM x) AS x RIGHT JOIN y ON x.b = y.b) WHERE x.a IS NULL",
            "SELECT x.a, y.b FROM ((SELECT a, b FROM x) AS x FULL JOIN y ON x.b = y.b) WHERE x.a = 1",
            "SELECT x.a, y.b FROM ((SELECT a, b FROM x) AS x FULL JOIN y ON x.b = y.b) WHERE x.a IS NULL",
        )
        for sql in cases:
            with self.subTest(sql=sql):
                self._assert_duckdb_rule_equiv(
                    sql, lambda e: pushdown_predicates(e, dialect="duckdb")
                )
                self._assert_duckdb_equiv(sql)

    def test_risk2_left_join_on_nested_subquery_wrappers(self) -> None:
        # Nested outer Subquery with LIMIT 1 on outer wrapper: standalone pushdown_predicates
        # must NOT push s.score > 100 before LIMIT 1 (t2's first row by ORDER BY id, score has
        # score=50 and second has 200; pushing before LIMIT 1 wrongly yields (1, 200) vs (1, None)).
        # (Full optimize() hits separate PR #5 eliminate_subqueries double-wrapper bug.)
        sql_nested_limit = (
            "SELECT t1.id, s.score FROM t1 "
            "LEFT JOIN ((SELECT id, score FROM t2 ORDER BY id, score) LIMIT 1) AS s "
            "ON t1.id = s.id AND s.score > 100"
        )
        out_nested = pushdown_predicates(
            sqlglot.parse_one(sql_nested_limit, read="duckdb"), dialect="duckdb"
        )
        inner_selects = [s for s in out_nested.find_all(exp.Select) if s is not out_nested]
        self.assertEqual(len(inner_selects), 1)
        self.assertIsNone(
            inner_selects[0].args.get("where"),
            msg=f"s.score > 100 wrongly pushed before outer LIMIT 1!\nGot: {out_nested.sql('duckdb')}",
        )
        self._assert_duckdb_rule_equiv(
            sql_nested_limit, lambda e: pushdown_predicates(e, dialect="duckdb")
        )

        # Single-wrapped LIMIT 1 in LEFT JOIN ON (SQLite + DuckDB, standalone + full optimize)
        sql_limit = (
            "SELECT t1.id, s.score FROM t1 "
            "LEFT JOIN (SELECT id, score FROM t2 ORDER BY id, score LIMIT 1) AS s "
            "ON t1.id = s.id AND s.score > 100"
        )
        self._assert_sqlite_rule_equiv(
            sql_limit, lambda e: pushdown_predicates(e, dialect="sqlite")
        )
        self._assert_sqlite_equiv(sql_limit)
        self._assert_duckdb_rule_equiv(
            sql_limit, lambda e: pushdown_predicates(e, dialect="duckdb")
        )
        self._assert_duckdb_equiv(sql_limit)

        # Nested outer Subquery with alias column list s(k, v) (standalone pushdown_predicates)
        sql_alias_cols = (
            "SELECT t1.id, s.v FROM t1 "
            "LEFT JOIN ((SELECT id, score FROM t2)) AS s(k, v) "
            "ON t1.id = s.k AND s.v > 100"
        )
        out_alias = pushdown_predicates(
            sqlglot.parse_one(sql_alias_cols, read="duckdb"), dialect="duckdb"
        )
        inner_alias = [s for s in out_alias.find_all(exp.Select) if s is not out_alias]
        self.assertEqual(len(inner_alias), 1)
        self.assertIsNone(
            inner_alias[0].args.get("where"),
            msg=f"Predicate pushed across outer alias column list s(k, v)!\nGot: {out_alias.sql('duckdb')}",
        )
        self._assert_duckdb_rule_equiv(
            sql_alias_cols, lambda e: pushdown_predicates(e, dialect="duckdb")
        )

    def test_risk3b_optimize_joins_exists_cycle_and_special_joins(self) -> None:
        # EXISTS cycle must NOT raise ValueError in tsort (SQLite + DuckDB)
        sql_exists_cycle = (
            "SELECT x.a, y.b, z.c FROM x "
            "JOIN y ON EXISTS (SELECT 1 FROM t AS z WHERE z.id = y.b) "
            "JOIN z ON x.a = z.b AND EXISTS (SELECT 1 FROM t AS y WHERE y.id = z.c)"
        )
        self._assert_sqlite_rule_equiv(sql_exists_cycle, optimize_joins)
        self._assert_sqlite_equiv(sql_exists_cycle)
        self._assert_duckdb_rule_equiv(sql_exists_cycle, optimize_joins)
        self._assert_duckdb_equiv(sql_exists_cycle)

        # SEMI JOIN & ANTI JOIN with CROSS JOIN (DuckDB)
        sql_semi = (
            "SELECT t1.id, t2.score FROM t1 CROSS JOIN t2 "
            "SEMI JOIN t3 ON t1.id = t3.ref_id AND t2.id = t3.ref_id"
        )
        self._assert_duckdb_rule_equiv(sql_semi, optimize_joins)
        self._assert_duckdb_equiv(sql_semi)

        sql_anti = (
            "SELECT t1.id, t2.score FROM t1 CROSS JOIN t2 "
            "ANTI JOIN t3 ON t1.id = t3.ref_id AND t2.id = t3.ref_id"
        )
        self._assert_duckdb_rule_equiv(sql_anti, optimize_joins)
        self._assert_duckdb_equiv(sql_anti)

        # JOIN USING (b) with CROSS JOIN (SQLite + DuckDB; only y & z have column b)
        sql_using = "SELECT t1.id, y.c, z.c FROM t1 CROSS JOIN y JOIN z USING (b)"
        self._assert_sqlite_rule_equiv(sql_using, optimize_joins)
        self._assert_sqlite_equiv(sql_using)
        self._assert_duckdb_rule_equiv(sql_using, optimize_joins)
        self._assert_duckdb_equiv(sql_using)

        # JOIN LATERAL (DuckDB)
        sql_lateral = (
            "SELECT t1.id, lat.s FROM t1 "
            "CROSS JOIN LATERAL (SELECT MAX(t2.score) AS s FROM t2 WHERE t2.id = t1.id) AS lat"
        )
        self._assert_duckdb_rule_equiv(sql_lateral, optimize_joins)
        self._assert_duckdb_equiv(sql_lateral)

        # T-SQL CROSS APPLY / OUTER APPLY AST preservation under optimize_joins
        for apply_kw in ("CROSS APPLY", "OUTER APPLY"):
            sql_apply = (
                f"SELECT t1.id, a.score FROM t1 CROSS JOIN t2 "
                f"{apply_kw} (SELECT t3.weight AS score FROM t3 WHERE t3.ref_id = t1.id AND t3.id = t2.id) AS a"
            )
            with self.subTest(apply=apply_kw):
                orig = sqlglot.parse_one(sql_apply, read="tsql")
                out = optimize_joins(orig.copy())
                joins = list(out.find_all(exp.Join))
                self.assertEqual(len(joins), 2)
                self.assertEqual(joins[-1].alias_or_name, "a")

    def test_risk4_pushdown_predicates_case_star_rebinding_and_volatile(self) -> None:
        # Case mismatch: outer s.A vs inner AS a (SQLite + DuckDB)
        sql_case = "SELECT s.A FROM (SELECT t1.id AS a FROM t1) AS s WHERE s.A = 1"
        self._assert_sqlite_rule_equiv(sql_case, lambda e: pushdown_predicates(e, dialect="sqlite"))
        self._assert_sqlite_equiv(sql_case)
        self._assert_duckdb_rule_equiv(sql_case, lambda e: pushdown_predicates(e, dialect="duckdb"))
        self._assert_duckdb_equiv(sql_case)

        # SELECT * derived table (SQLite + DuckDB)
        sql_star = "SELECT s.id FROM (SELECT * FROM t1) AS s WHERE s.id = 1"
        self._assert_sqlite_rule_equiv(sql_star, lambda e: pushdown_predicates(e, dialect="sqlite"))
        self._assert_sqlite_equiv(sql_star)
        self._assert_duckdb_rule_equiv(sql_star, lambda e: pushdown_predicates(e, dialect="duckdb"))
        self._assert_duckdb_equiv(sql_star)

        # Silent rebinding: outer alias s shadows inner JOIN t2 AS s (SQLite + DuckDB)
        sql_rebind = (
            "SELECT s.A FROM (SELECT t1.id AS a FROM t1 JOIN t2 AS s ON t1.id = s.id) AS s "
            "WHERE s.A = 1"
        )
        self._assert_sqlite_rule_equiv(
            sql_rebind, lambda e: pushdown_predicates(e, dialect="sqlite")
        )
        self._assert_sqlite_equiv(sql_rebind)
        self._assert_duckdb_rule_equiv(
            sql_rebind, lambda e: pushdown_predicates(e, dialect="duckdb")
        )
        self._assert_duckdb_equiv(sql_rebind)

        # Case-insensitive volatile RAND() must NOT be pushed down into inner WHERE
        sql_rand = "SELECT s.R FROM (SELECT RAND() AS r FROM t1) AS s WHERE s.R < 0.5"
        out_rand = pushdown_predicates(sqlglot.parse_one(sql_rand))
        inner_select = out_rand.find(exp.Subquery)
        self.assertIsNotNone(inner_select)
        assert inner_select is not None
        inner_where = inner_select.this.args.get("where")
        self.assertIsNone(
            inner_where,
            msg=f"Volatile RAND() predicate was wrongly pushed down!\nGot: {out_rand.sql()}",
        )

    def test_risk6_clickhouse_with_fill_and_array_join(self) -> None:
        # ClickHouse ORDER BY ... WITH FILL generates rows; outer WHERE must NOT push before fill
        sql_fill = (
            "SELECT s.b FROM (SELECT b FROM y ORDER BY b WITH FILL FROM 1 TO 5) AS s WHERE s.b = 3"
        )
        out_fill = pushdown_predicates(
            sqlglot.parse_one(sql_fill, read="clickhouse"), dialect="clickhouse"
        )
        inner_sub = out_fill.find(exp.Subquery)
        self.assertIsNotNone(inner_sub)
        assert inner_sub is not None
        self.assertIsNone(
            inner_sub.this.args.get("where"),
            msg=f"Predicate pushed before ClickHouse WITH FILL!\nGot: {out_fill.sql('clickhouse')}",
        )

        # ClickHouse ARRAY JOIN & LEFT ARRAY JOIN: must NOT receive an illegal ON clause
        # from pushdown_predicates, and must NOT be reordered or given ON TRUE by optimize_joins
        for join_kw in ("ARRAY JOIN", "LEFT ARRAY JOIN"):
            sql_array_push = f"SELECT y.b, e.x FROM y {join_kw} arr AS e WHERE e.x = 1"
            with self.subTest(array_join=join_kw):
                out_aj_push = pushdown_predicates(
                    sqlglot.parse_one(sql_array_push, read="clickhouse"), dialect="clickhouse"
                )
                aj_join = out_aj_push.find(exp.Join)
                self.assertIsNotNone(aj_join)
                assert aj_join is not None
                self.assertIsNone(
                    aj_join.args.get("on"),
                    msg=f"Predicate pushed into ClickHouse {join_kw} ON!\nGot: {out_aj_push.sql('clickhouse')}",
                )

        sql_array_opt = (
            "SELECT x.a, z.c FROM x CROSS JOIN y ARRAY JOIN y.arr AS e "
            "JOIN z ON x.a = z.a AND y.b = z.b"
        )
        out_aj_opt = optimize_joins(sqlglot.parse_one(sql_array_opt, read="clickhouse"))
        opt_joins = list(out_aj_opt.find_all(exp.Join))
        self.assertEqual([j.alias_or_name for j in opt_joins], ["y", "e", "z"])
        self.assertIsNone(opt_joins[1].args.get("on"))

    def test_s1_scope_blind_subquery_shadowing_and_s14_sample_match_recognize(self) -> None:
        # S1: EXISTS child scope shadows outer derived table alias s (SQLite + DuckDB)
        sql_s1_exists = (
            "SELECT s.id FROM (SELECT t1.id AS id FROM t1) AS s "
            "WHERE EXISTS (SELECT 1 FROM t2 AS s WHERE s.id = 1) AND s.id = 2"
        )
        self._assert_sqlite_rule_equiv(
            sql_s1_exists, lambda e: pushdown_predicates(e, dialect="sqlite")
        )
        self._assert_sqlite_equiv(sql_s1_exists)
        self._assert_duckdb_rule_equiv(
            sql_s1_exists, lambda e: pushdown_predicates(e, dialect="duckdb")
        )
        self._assert_duckdb_equiv(sql_s1_exists)

        # S1: Scalar subquery shadows outer derived table alias s (SQLite + DuckDB)
        sql_s1_scalar = (
            "SELECT s.id FROM (SELECT t1.id AS id FROM t1) AS s "
            "WHERE (SELECT MAX(s.score) FROM t2 AS s WHERE s.id = 1) > 50 AND s.id = 2"
        )
        self._assert_sqlite_rule_equiv(
            sql_s1_scalar, lambda e: pushdown_predicates(e, dialect="sqlite")
        )
        self._assert_sqlite_equiv(sql_s1_scalar)
        self._assert_duckdb_rule_equiv(
            sql_s1_scalar, lambda e: pushdown_predicates(e, dialect="duckdb")
        )
        self._assert_duckdb_equiv(sql_s1_scalar)

        # S14: DuckDB USING SAMPLE must NOT push outer WHERE into sampled subquery
        sql_sample = "SELECT s.id FROM (SELECT id FROM t1 USING SAMPLE 0 ROWS) AS s WHERE s.id = 1"
        out_sample = pushdown_predicates(
            sqlglot.parse_one(sql_sample, read="duckdb"), dialect="duckdb"
        )
        inner_sample = out_sample.find(exp.Subquery)
        self.assertIsNotNone(inner_sample)
        assert inner_sample is not None
        self.assertIsNone(
            inner_sample.this.args.get("where"),
            msg=f"Predicate pushed into USING SAMPLE subquery!\nGot: {out_sample.sql('duckdb')}",
        )
        self._assert_duckdb_equiv(sql_sample)

        # S14: MATCH_RECOGNIZE must NOT push outer WHERE into matched subquery (AST check)
        sql_match = (
            "SELECT s.id FROM ("
            "SELECT id FROM t1 MATCH_RECOGNIZE ("
            "ORDER BY id MEASURES id AS id PATTERN (A) DEFINE A AS id > 0"
            ")) AS s WHERE s.id = 1"
        )
        out_match = pushdown_predicates(
            sqlglot.parse_one(sql_match, read="snowflake"), dialect="snowflake"
        )
        inner_match = out_match.find(exp.Subquery)
        self.assertIsNotNone(inner_match)
        assert inner_match is not None
        self.assertIsNone(
            inner_match.this.args.get("where"),
            msg=f"Predicate pushed into MATCH_RECOGNIZE subquery!\nGot: {out_match.sql('snowflake')}",
        )

    def test_pr2_red_team_unnest_join_chain_and_star_replace_rename(self) -> None:
        # 1. Correlated UNNEST(ya.arr) join chain: optimize_joins must NOT reorder UNNEST before ya
        sql_unnest_chain = (
            "SELECT x.a, ya.b, u.v, z.c, w.c "
            "FROM x CROSS JOIN ya CROSS JOIN UNNEST(ya.arr) AS u(v) "
            "JOIN z ON x.a = z.b AND u.v = z.c "
            "JOIN w ON z.c = w.c AND ya.b = w.b"
        )
        out_unnest = optimize_joins(sqlglot.parse_one(sql_unnest_chain, read="duckdb"))
        join_names = [j.alias_or_name for j in out_unnest.find_all(exp.Join)]
        self.assertLess(
            join_names.index("ya"),
            join_names.index("u"),
            msg=f"UNNEST(ya.arr) was reordered before ya!\nGot: {out_unnest.sql('duckdb')}",
        )
        self._assert_duckdb_rule_equiv(sql_unnest_chain, optimize_joins)
        self._assert_duckdb_equiv(sql_unnest_chain)

        # 2a. SELECT * REPLACE (x.b + 1 AS b): pushdown_predicates must NOT push x.b = 2 before REPLACE
        sql_replace = "SELECT x.b FROM (SELECT * REPLACE (x.b + 1 AS b) FROM x) AS x WHERE x.b = 2"
        out_replace = pushdown_predicates(
            sqlglot.parse_one(sql_replace, read="duckdb"), dialect="duckdb"
        )
        inner_rep = out_replace.find(exp.Subquery)
        self.assertIsNotNone(inner_rep)
        assert inner_rep is not None
        self.assertIsNone(
            inner_rep.this.args.get("where"),
            msg=f"Predicate pushed into SELECT * REPLACE!\nGot: {out_replace.sql('duckdb')}",
        )
        self._assert_duckdb_rule_equiv(
            sql_replace, lambda e: pushdown_predicates(e, dialect="duckdb")
        )
        self._assert_duckdb_equiv(sql_replace)

        # 2b. SELECT * RENAME (id AS b): pushdown_predicates must NOT push t1.b = 1 before RENAME
        sql_rename = "SELECT t1.b FROM (SELECT * RENAME (id AS b) FROM t1) AS t1 WHERE t1.b = 1"
        out_rename = pushdown_predicates(
            sqlglot.parse_one(sql_rename, read="duckdb"), dialect="duckdb"
        )
        inner_ren = out_rename.find(exp.Subquery)
        self.assertIsNotNone(inner_ren)
        assert inner_ren is not None
        self.assertIsNone(
            inner_ren.this.args.get("where"),
            msg=f"Predicate pushed into SELECT * RENAME!\nGot: {out_rename.sql('duckdb')}",
        )
        self._assert_duckdb_rule_equiv(
            sql_rename, lambda e: pushdown_predicates(e, dialect="duckdb")
        )
        self._assert_duckdb_equiv(sql_rename)


if __name__ == "__main__":
    unittest.main()
