from __future__ import annotations

from collections.abc import Sequence
import importlib.util
import sqlite3
import unittest

import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel
from sqlglot.optimizer import optimize
from sqlglot.optimizer.optimize_joins import optimize_joins

_HAS_DUCKDB = importlib.util.find_spec("duckdb") is not None

SCHEMA: dict[str, object] = {
    "t0": {"id": "INT"},
    "t1": {"id": "INT", "val": "INT"},
    "t2": {"id": "INT", "val": "INT"},
    "t3": {"id": "INT", "val": "INT"},
    "p1": {"id": "INT"},
    "a": {"id": "INT", "x": "INT"},
    "b": {"id": "INT", "y": "INT"},
    "c": {"id": "INT", "x": "INT", "z": "INT"},
}

DUCKDB_SETUP_SQL = """
CREATE TABLE t0 (id INT);
CREATE TABLE t1 (id INT, val INT);
INSERT INTO t1 VALUES (1, 10), (2, 20), (3, 30);
CREATE TABLE t2 (id INT, val INT);
INSERT INTO t2 VALUES (1, 100), (2, 200), (4, 400);
CREATE TABLE t3 (id INT, val INT);
INSERT INTO t3 VALUES (1, 1000), (2, 2000), (5, 5000);
CREATE TABLE p1 (id INT);
INSERT INTO p1 VALUES (1), (2);
CREATE TABLE a (id INT, x INT);
INSERT INTO a VALUES (1, 100), (2, 200);
CREATE TABLE b (id INT, y INT);
INSERT INTO b VALUES (1, 10), (2, 20);
CREATE TABLE c (id INT, x INT, z INT);
INSERT INTO c VALUES (1, 999, 1000), (2, 200, 2000);
"""

SQLITE_SETUP_SQL = """
CREATE TABLE a (id INT, x INT);
INSERT INTO a VALUES (1, 100), (2, 200);
CREATE TABLE b (id INT, y INT);
INSERT INTO b VALUES (1, 10), (2, 20);
CREATE TABLE c (id INT, x INT, z INT);
INSERT INTO c VALUES (1, 999, 1000), (2, 200, 2000);
"""


def _sort_rows(rows: Sequence[tuple[object, ...]]) -> list[tuple[object, ...]]:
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


class TestOptimizeJoinsOJ1(unittest.TestCase):
    """Tier 1 regressions for optimize_joins OJ-1 (comma-join associativity & scope precedence)."""

    def _assert_duckdb_equiv(
        self,
        sql: str,
        expected_rows: Sequence[tuple[object, ...]] | None = None,
        check_full_optimize: bool = True,
    ) -> tuple[exp.Expr, exp.Expr | None]:
        orig_ast = sqlglot.parse_one(sql, read="duckdb", error_level=ErrorLevel.RAISE)
        oj_ast = optimize_joins(orig_ast.copy())
        opt_ast = (
            optimize(orig_ast.copy(), schema=SCHEMA, dialect="duckdb")
            if check_full_optimize
            else None
        )

        if _HAS_DUCKDB:
            orig_rows = _run_duckdb(sql)
            if expected_rows is not None:
                self.assertEqual(orig_rows, _sort_rows(expected_rows))

            oj_rows = _run_duckdb(oj_ast.sql("duckdb"))
            self.assertEqual(
                oj_rows,
                orig_rows,
                msg=(
                    f"optimize_joins diverged on DuckDB!\n"
                    f"ORIG: {sql}\n"
                    f"OJ  : {oj_ast.sql('duckdb')}\n"
                    f"ORIG_ROWS: {orig_rows}\n"
                    f"OJ_ROWS  : {oj_rows}"
                ),
            )
            if opt_ast is not None:
                opt_rows = _run_duckdb(opt_ast.sql("duckdb"))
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

        return oj_ast, opt_ast

    def test_oj1_empty_comma_before_right_join(self) -> None:
        # Before OJ-1, `FROM t0, t2 RIGHT JOIN t3` became `FROM t0 CROSS JOIN t2 RIGHT JOIN t3`,
        # producing 3 phantom rows instead of []!
        sql = (
            "SELECT t0.id, t2.id AS t2_id, t3.id AS t3_id "
            "FROM t0, t2 RIGHT JOIN t3 ON t2.id = t3.id"
        )
        oj_ast, _ = self._assert_duckdb_equiv(sql, expected_rows=[])
        first_join = oj_ast.args["joins"][0]
        self.assertEqual(first_join.kind, "")

    def test_oj1_populated_comma_before_full_outer_join(self) -> None:
        # Before OJ-1, 12 rows were silently corrupted to 10 rows with NULLed t1.id!
        sql = (
            "SELECT t1.id, t2.id AS t2_id, t3.id AS t3_id "
            "FROM t1, t2 FULL OUTER JOIN t3 ON t2.id = t3.id"
        )
        expected = [
            (1, 1, 1),
            (1, 2, 2),
            (1, 4, None),
            (1, None, 5),
            (2, 1, 1),
            (2, 2, 2),
            (2, 4, None),
            (2, None, 5),
            (3, 1, 1),
            (3, 2, 2),
            (3, 4, None),
            (3, None, 5),
        ]
        oj_ast, _ = self._assert_duckdb_equiv(sql, expected_rows=expected)
        self.assertEqual(oj_ast.args["joins"][0].kind, "")

    def test_oj1_intervening_joins_and_parenthesized_from(self) -> None:
        # Intervening INNER / LEFT joins between comma and RIGHT JOIN still require preserving `,`.
        for sql in (
            "SELECT t0.id, t1.id AS t1_id, t2.id AS t2_id, t3.id AS t3_id "
            "FROM t0, t1 INNER JOIN t2 ON t1.id = t2.id RIGHT JOIN t3 ON t2.id = t3.id",
            "SELECT t0.id, t1.id AS t1_id, t2.id AS t2_id, t3.id AS t3_id "
            "FROM t0, t1 LEFT JOIN t2 ON t1.id = t2.id RIGHT JOIN t3 ON t2.id = t3.id",
            "SELECT t0.id, t2.id AS t2_id, t3.id AS t3_id "
            "FROM (t0 JOIN t1 ON t0.id = t1.id), t2 RIGHT JOIN t3 ON t2.id = t3.id",
        ):
            with self.subTest(sql=sql):
                oj_ast, _ = self._assert_duckdb_equiv(sql, expected_rows=[])
                self.assertEqual(oj_ast.args["joins"][0].kind, "")

        # Parenthesized `FROM (t0, t2 RIGHT JOIN t3 ON t2.id = t3.id)` AST preservation.
        paren_sql = "SELECT t0.id, t2.id, t3.id FROM (t0, t2 RIGHT JOIN t3 ON t2.id = t3.id)"
        paren_oj = optimize_joins(sqlglot.parse_one(paren_sql, error_level=ErrorLevel.RAISE))
        from_clause = paren_oj.args["from_"]
        inner_joins = from_clause.this.this.args.get("joins") or []
        self.assertEqual(len(inner_joins), 2)
        self.assertEqual(inner_joins[0].kind, "")

    def test_oj1_natural_and_using_after_comma_join(self) -> None:
        # `FROM a, b NATURAL JOIN c`: turning `,` into `CROSS JOIN` would leak `a.x` into NATURAL
        # JOIN (matching `a.x = c.x` and dropping half the rows in DuckDB!).
        # Note: upstream fixture `tests/fixtures/optimizer/optimize_joins.sql:28-29` explicitly pins
        # `NATURAL JOIN c -> NATURAL JOIN c ON TRUE`, so we assert directly on the `optimize_joins()`
        # AST that the comma join `, b` itself is preserved (not rewritten to `CROSS JOIN b` and
        # given no `ON` clause), while also checking live DuckDB's comma vs CROSS JOIN divergence.
        natural_sql = "SELECT a.id, a.x, b.y, c.z FROM a, b NATURAL JOIN c"
        nat_oj = optimize_joins(
            sqlglot.parse_one(natural_sql, read="duckdb", error_level=ErrorLevel.RAISE)
        )
        self.assertEqual(nat_oj.args["joins"][0].kind, "")
        self.assertIsNone(nat_oj.args["joins"][0].args.get("on"))
        self.assertIn("FROM a, b NATURAL JOIN c", nat_oj.sql("duckdb"))
        if _HAS_DUCKDB:
            self.assertEqual(
                _run_duckdb(natural_sql),
                [
                    (1, 100, 10, 1000),
                    (1, 100, 20, 2000),
                    (2, 200, 10, 1000),
                    (2, 200, 20, 2000),
                ],
            )

        # `FROM a, b JOIN c USING (id)`: turning `,` into `CROSS JOIN` made `id` ambiguous in DuckDB!
        using_sql = "SELECT a.id AS aid, b.y, c.z FROM a, b JOIN c USING (id)"
        using_oj, _ = self._assert_duckdb_equiv(
            using_sql,
            expected_rows=[
                (1, 10, 1000),
                (1, 20, 2000),
                (2, 10, 1000),
                (2, 20, 2000),
            ],
            check_full_optimize=False,
        )
        self.assertEqual(using_oj.args["joins"][0].kind, "")
        using_sq_oj = optimize_joins(
            sqlglot.parse_one(using_sql, read="sqlite", error_level=ErrorLevel.RAISE)
        )
        self.assertEqual(_run_sqlite(using_sq_oj.sql("sqlite")), _run_sqlite(using_sql))

    def test_oj1_positional_and_asof_after_comma_join(self) -> None:
        # `p1(2 rows), t2(3 rows) POSITIONAL JOIN t3(3 rows)`:
        # Must produce 6 matched rows with ZERO NULL padding (previously 3 NULL-padded t3_id rows!).
        pos_sql = "SELECT p1.id, t2.id AS t2_id, t3.id AS t3_id FROM p1, t2 POSITIONAL JOIN t3"
        pos_oj, _ = self._assert_duckdb_equiv(
            pos_sql,
            expected_rows=[
                (1, 1, 1),
                (1, 2, 2),
                (1, 4, 5),
                (2, 1, 1),
                (2, 2, 2),
                (2, 4, 5),
            ],
        )
        self.assertEqual(pos_oj.args["joins"][0].kind, "")

        # `ASOF JOIN` after comma join preserved cleanly.
        asof_sql = (
            "SELECT t0.id, t2.id AS t2_id, t3.id AS t3_id "
            "FROM t0, t2 ASOF JOIN t3 ON t2.id >= t3.id"
        )
        asof_oj, _ = self._assert_duckdb_equiv(asof_sql, expected_rows=[])
        self.assertEqual(asof_oj.args["joins"][0].kind, "")

    def test_oj1_combined_merge_subqueries_and_optimize_joins(self) -> None:
        # Full optimize() combining BOTH Commit #12 (merge_subqueries) AND Commit #15 (optimize_joins)!
        empty_subq_right = (
            "SELECT t0.id, s.id AS sid, t3.id AS t3_id "
            "FROM t0, (SELECT id FROM t2 WHERE val = 100) AS s "
            "RIGHT JOIN t3 ON s.id = t3.id"
        )
        self._assert_duckdb_equiv(empty_subq_right, expected_rows=[])

        pop_subq_full = (
            "SELECT t1.id, s.id AS sid, t3.id AS t3_id "
            "FROM t1, (SELECT id FROM t2 WHERE val = 100) AS s "
            "FULL OUTER JOIN t3 ON s.id = t3.id"
        )
        self._assert_duckdb_equiv(
            pop_subq_full,
            expected_rows=[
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
        )

    def test_oj1_positive_controls_safe_comma_normalization_preserved(self) -> None:
        # 1. Plain `FROM t1, t2` still normalizes to CROSS JOIN.
        plain_sql = "SELECT t1.id, t2.id AS t2_id FROM t1, t2"
        plain_oj, plain_opt = self._assert_duckdb_equiv(plain_sql)
        self.assertEqual(plain_oj.args["joins"][0].kind, "CROSS")
        self.assertIsNotNone(plain_opt)
        if plain_opt is not None:
            self.assertEqual(plain_opt.args["joins"][0].kind, "CROSS")

        # 2. `FROM t1, t2 LEFT JOIN t3 ON t2.id = t3.id` (no RIGHT/FULL/USING/NATURAL/POS/ASOF)
        # still normalizes `,` to CROSS JOIN.
        left_sql = (
            "SELECT t1.id, t2.id AS t2_id, t3.id AS t3_id FROM t1, t2 LEFT JOIN t3 ON t2.id = t3.id"
        )
        left_oj, left_opt = self._assert_duckdb_equiv(left_sql)
        self.assertEqual(left_oj.args["joins"][0].kind, "CROSS")
        self.assertIsNotNone(left_opt)
        if left_opt is not None:
            self.assertEqual(left_opt.args["joins"][0].kind, "CROSS")

        # 3. `FROM t0, t1, t2 RIGHT JOIN t3 ON t2.id = t3.id`:
        # First comma (t1) converts to CROSS JOIN; second comma (t2 before RIGHT JOIN) stays `,`!
        double_comma_sql = (
            "SELECT t0.id, t1.id AS t1_id, t2.id AS t2_id, t3.id AS t3_id "
            "FROM t0, t1, t2 RIGHT JOIN t3 ON t2.id = t3.id"
        )
        dc_oj, _ = self._assert_duckdb_equiv(double_comma_sql, expected_rows=[])
        self.assertEqual(dc_oj.args["joins"][0].kind, "CROSS")
        self.assertEqual(dc_oj.args["joins"][1].kind, "")


if __name__ == "__main__":
    unittest.main()
