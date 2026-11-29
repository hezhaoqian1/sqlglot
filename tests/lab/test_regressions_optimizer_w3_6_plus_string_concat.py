import sqlite3
import unittest

import sqlglot
from sqlglot import exp
from sqlglot.optimizer import optimize
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.optimizer.canonicalize import canonicalize


class TestW36PlusStringConcatLiveSQLite(unittest.TestCase):
    con: sqlite3.Connection

    SCHEMA = {
        "t": {"id": "INT", "s": "TEXT", "s2": "TEXT"},
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.con = sqlite3.connect(":memory:")
        cls.con.executescript(
            "CREATE TABLE t (id INT, s TEXT, s2 TEXT);"
            "INSERT INTO t VALUES (1, '10', '2'), (2, '20', '3'), (3, 'a', 'b'), (4, NULL, '5');"
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.con.close()

    def _assert_sqlite_exact_equiv(self, sql: str, expected_rows: list[tuple[object, ...]]) -> str:
        orig_rows = self.con.execute(sql).fetchall()
        self.assertEqual(orig_rows, expected_rows)
        opt_sql = optimize(
            sqlglot.parse_one(sql, read="sqlite"), schema=self.SCHEMA, dialect="sqlite"
        ).sql("sqlite")
        opt_rows = self.con.execute(opt_sql).fetchall()
        self.assertEqual(
            opt_rows,
            orig_rows,
            f"SQLite optimize() value mismatch!\nORIG: {sql}\nOPT : {opt_sql}",
        )
        # Also verify exact SQLite runtime types (int/float/str/None), catching stripped CASTs!
        for orig_row, opt_row in zip(orig_rows, opt_rows):
            self.assertEqual(
                [type(v) for v in opt_row],
                [type(v) for v in orig_row],
                f"SQLite optimize() type mismatch!\nORIG: {sql} -> {orig_rows}\nOPT : {opt_sql} -> {opt_rows}",
            )
        return opt_sql

    def test_sqlite_text_arithmetic_and_casts_live_sqlite(self) -> None:
        self._assert_sqlite_exact_equiv("SELECT '1' + '2'", [(3,)])
        self._assert_sqlite_exact_equiv("SELECT '1.5' + '2.5'", [(4.0,)])
        self._assert_sqlite_exact_equiv("SELECT ('1' + '2') = 3", [(1,)])
        self._assert_sqlite_exact_equiv("SELECT CAST('1' + '2' AS TEXT)", [("3",)])
        self._assert_sqlite_exact_equiv("SELECT CAST('1' + '2' AS VARCHAR)", [("3",)])
        self._assert_sqlite_exact_equiv("SELECT CAST('5' - '2' AS VARCHAR)", [("3",)])
        self._assert_sqlite_exact_equiv("SELECT CAST('2' * '3' AS VARCHAR)", [("6",)])
        self._assert_sqlite_exact_equiv(
            "SELECT t.s + '5' FROM t ORDER BY t.id",
            [(15,), (25,), (5,), (None,)],
        )
        self._assert_sqlite_exact_equiv(
            "SELECT t.s + t.s2 FROM t ORDER BY t.id",
            [(12,), (23,), (0,), (None,)],
        )
        self._assert_sqlite_exact_equiv(
            "SELECT CAST(t.s + t.s AS TEXT) FROM t ORDER BY t.id",
            [("20",), ("40",), ("0",), (None,)],
        )
        self._assert_sqlite_exact_equiv(
            "SELECT CAST(t.s - t.s AS TEXT) FROM t ORDER BY t.id",
            [("0",), ("0",), ("0",), (None,)],
        )
        self._assert_sqlite_exact_equiv(
            "SELECT CAST(t.s / t.s2 AS TEXT) FROM t ORDER BY t.id",
            [("5",), ("6",), (None,), (None,)],
        )
        self._assert_sqlite_exact_equiv(
            "SELECT CAST(t.s & t.s2 AS TEXT) FROM t ORDER BY t.id",
            [("2",), ("0",), ("0",), (None,)],
        )
        self._assert_sqlite_exact_equiv(
            "SELECT CAST(t.s | t.s2 AS TEXT) FROM t ORDER BY t.id",
            [("10",), ("23",), ("0",), (None,)],
        )
        self._assert_sqlite_exact_equiv(
            "SELECT CAST(t.s << t.s2 AS TEXT) FROM t ORDER BY t.id",
            [("40",), ("160",), ("0",), (None,)],
        )
        self._assert_sqlite_exact_equiv(
            "SELECT CAST(t.s >> t.s2 AS TEXT) FROM t ORDER BY t.id",
            [("2",), ("2",), ("0",), (None,)],
        )
        self._assert_sqlite_exact_equiv("SELECT CAST(-'5' AS VARCHAR)", [("-5",)])
        self._assert_sqlite_exact_equiv(
            "SELECT CAST(-t.s AS TEXT) FROM t ORDER BY t.id",
            [("-10",), ("-20",), ("0",), (None,)],
        )
        self._assert_sqlite_exact_equiv(
            "SELECT CAST(~t.s AS TEXT) FROM t ORDER BY t.id",
            [("-11",), ("-21",), ("-1",), (None,)],
        )
        self._assert_sqlite_exact_equiv(
            "SELECT t.s + NULL FROM t ORDER BY t.id",
            [(None,), (None,), (None,), (None,)],
        )

    def test_plus_is_string_concat_dialect_scoping(self) -> None:
        # Dialects where + on strings is NOT concatenation must keep exp.Add (not CONCAT / ||)
        for dialect in ("sqlite", "mysql", "spark", "hive", "duckdb", "postgres", "snowflake"):
            with self.subTest(dialect=dialect):
                opt = optimize(
                    sqlglot.parse_one("SELECT t.s + t.s2 FROM t", read=dialect),
                    schema=self.SCHEMA,
                    dialect=dialect,
                )
                self.assertIsNotNone(opt.find(exp.Add))
                self.assertIsNone(opt.find(exp.Concat))
                self.assertIsNone(opt.find(exp.DPipe))

                lit_opt = optimize(
                    sqlglot.parse_one("SELECT '1' + '2'", read=dialect),
                    dialect=dialect,
                )
                self.assertNotIn("'12'", lit_opt.sql(dialect))

                # Direct canonicalize() also respects PLUS_IS_STRING_CONCAT even if pre-typed VARCHAR
                pre_typed = sqlglot.parse_one("SELECT '1' + '2'", read=dialect)
                add_node = pre_typed.find(exp.Add)
                assert add_node is not None
                add_node.type = exp.DataType.build("VARCHAR")
                canon = canonicalize(pre_typed, dialect=dialect)
                self.assertIsNotNone(canon.find(exp.Add))
                self.assertIsNone(canon.find(exp.Concat))

        # Dialects where + IS string concatenation (plus base superset dialect) keep CONCAT conversion
        for dialect in (None, "", "tsql", "fabric", "redshift", "tableau"):
            with self.subTest(dialect=dialect):
                annotated = annotate_types(
                    sqlglot.parse_one("SELECT t.s + t.s2 FROM t", read=dialect),
                    schema=self.SCHEMA,
                    dialect=dialect,
                )
                add_node = annotated.find(exp.Add)
                assert add_node is not None
                self.assertTrue(add_node.is_type(*exp.DataType.TEXT_TYPES))

                canon = canonicalize(annotated, dialect=dialect)
                self.assertIsNotNone(canon.find(exp.Concat))
                self.assertIsNone(canon.find(exp.Add))


if __name__ == "__main__":
    unittest.main()
