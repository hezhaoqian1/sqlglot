import datetime
import sqlite3
import unittest

import duckdb
import sqlglot
from sqlglot import exp
from sqlglot.optimizer import optimize
from sqlglot.optimizer.annotate_types import annotate_types


class TestAuditR1SQLiteRoundAndDateComments(unittest.TestCase):
    """TDD regressions for AUDIT-1 (SQLite negative-scale ROUND precedence) & AUDIT-4 (DATE +/- int comments)."""

    def test_audit1_sqlite_negative_scale_round_wraps_binary_operand_live(self):
        ddb = duckdb.connect()
        sq = sqlite3.connect(":memory:")

        # Literal negative scale with annotated binary operand (Add / Sub / Mul / Div / dynamic scale)
        cases = [
            "SELECT ROUND(100.0 + 25.0, -1)",
            "SELECT ROUND(100.0 - 25.0, -1)",
            "SELECT ROUND(100.0 + 25.0, -2)",
            "SELECT ROUND(100.0 + 25.0, -16)",
        ]
        for q in cases:
            with self.subTest(q=q):
                ann = annotate_types(sqlglot.parse_one(q, read="duckdb"), dialect="duckdb")
                sqlite_sql = ann.sql("sqlite")
                self.assertEqual(
                    float(sq.execute(sqlite_sql).fetchone()[0]),
                    float(ddb.execute(q).fetchone()[0]),
                )

        # Dynamic negative scale (CASE WHEN n < 0 ...) with binary operand under schema + optimize
        schema = {"t": {"a": "DOUBLE", "b": "DOUBLE", "n": "INT"}}
        ddb.execute("CREATE TABLE t (a DOUBLE, b DOUBLE, n INT)")
        ddb.execute("INSERT INTO t VALUES (100.0, 25.0, -1), (100.0, 25.0, -2), (100.0, 25.0, 1)")
        sq.execute("CREATE TABLE t (a REAL, b REAL, n INTEGER)")
        sq.execute("INSERT INTO t VALUES (100.0, 25.0, -1), (100.0, 25.0, -2), (100.0, 25.0, 1)")

        dyn_q = "SELECT ROUND(t.a + t.b, t.n) FROM t ORDER BY t.n"
        dyn_sqlite = optimize(
            sqlglot.parse_one(dyn_q, read="duckdb"), schema=schema, dialect="duckdb"
        ).sql("sqlite")
        self.assertEqual(
            [float(r[0]) for r in sq.execute(dyn_sqlite).fetchall()],
            [float(r[0]) for r in ddb.execute(dyn_q).fetchall()],
        )

    def test_audit4_sqlite_date_delta_comments_do_not_corrupt_modifier_live(self):
        ddb = duckdb.connect()
        sq = sqlite3.connect(":memory:")

        cases = [
            ("SELECT DATE '2024-01-01' + 5 -- add 5 days", "2024-01-06"),
            ("SELECT DATE '2024-01-01' + 5 /* c */", "2024-01-06"),
            ("SELECT DATE '2024-01-01' - 5 /* c */", "2023-12-27"),
            ("SELECT DATE '2024-01-01' + (-5 /* c */)", "2023-12-27"),
            ("SELECT DATE '2024-01-01' - (-5 /* c */)", "2024-01-06"),
            ("SELECT DATE '2024-01-01' + (5 /* outer */)", "2024-01-06"),
        ]
        for q, expected in cases:
            with self.subTest(q=q):
                sqlite_sql = sqlglot.transpile(q, read="duckdb", write="sqlite")[0]
                sq_res = sq.execute(sqlite_sql).fetchone()[0]
                ddb_res = ddb.execute(q).fetchone()[0]
                self.assertEqual(sq_res, expected)
                self.assertEqual(ddb_res, datetime.date.fromisoformat(expected))
                # Comment must stay outside the SQLite modifier string literal
                self.assertNotIn("/* ", sqlite_sql.split("'")[1::2][1])

        # Direct double-negation AST must evaluate to +5 days, never flip sign to '-5 DAY'
        dbl_neg = exp.select(
            exp.DateAdd(
                this=exp.cast(exp.Literal.string("2024-01-01"), "DATE"),
                expression=exp.Neg(this=exp.Neg(this=exp.Literal.number(5))),
                unit=exp.var("DAY"),
            )
        ).sql("sqlite")
        self.assertEqual(sq.execute(dbl_neg).fetchone()[0], "2024-01-06")

        # Non-mutation under copy=False for dynamic expression modifier in _build_date_delta
        ast = sqlglot.parse_one("SELECT DATE '2024-01-01' + x", read="duckdb")
        before_parents = [(id(n), id(n.parent)) for n in ast.walk()]
        out1 = ast.sql("sqlite", copy=False)
        out2 = ast.sql("sqlite", copy=False)
        self.assertEqual(out1, out2)
        self.assertEqual([(id(n), id(n.parent)) for n in ast.walk()], before_parents)

        # Malformed empty Paren modifier must not crash
        malformed = exp.DateAdd(
            this=exp.cast(exp.Literal.string("2024-01-01"), "DATE"),
            expression=exp.Paren(this=None),
            unit=exp.var("DAY"),
        )
        self.assertIsInstance(malformed.sql("sqlite"), str)


if __name__ == "__main__":
    unittest.main()
