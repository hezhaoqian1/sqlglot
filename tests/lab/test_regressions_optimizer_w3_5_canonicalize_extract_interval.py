import unittest

import duckdb

import sqlglot
from sqlglot.optimizer import optimize
from sqlglot.optimizer.canonicalize import canonicalize


class TestW35CanonicalizeExtractIntervalLiveDuckDB(unittest.TestCase):
    con: duckdb.DuckDBPyConnection

    SCHEMA = {
        "t": {
            "id": "INT",
            "iv": "INTERVAL",
            "ts1": "TIMESTAMP",
            "ts2": "TIMESTAMP",
            "s": "VARCHAR",
        },
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.con = duckdb.connect()
        cls.con.execute(
            "CREATE TABLE t (id INT, iv INTERVAL, ts1 TIMESTAMP, ts2 TIMESTAMP, s VARCHAR);"
            "INSERT INTO t VALUES ("
            "1, INTERVAL 5 DAY, TIMESTAMP '2024-01-10 05:00:00', "
            "TIMESTAMP '2024-01-01 00:00:00', '2024-01-05'"
            "), ("
            "2, NULL, TIMESTAMP '2024-01-02 00:00:00', TIMESTAMP '2024-01-01 00:00:00', '2024-02-07'"
            ");"
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.con.close()

    def _assert_duckdb_equiv(self, sql: str, expected_rows: list[tuple[object, ...]]) -> str:
        orig_rows = self.con.execute(sql).fetchall()
        self.assertEqual(orig_rows, expected_rows)
        opt_sql = optimize(
            sqlglot.parse_one(sql, read="duckdb"), schema=self.SCHEMA, dialect="duckdb"
        ).sql("duckdb")
        opt_rows = self.con.execute(opt_sql).fetchall()
        self.assertEqual(
            opt_rows,
            orig_rows,
            f"optimize() mismatch!\nORIG: {sql}\nOPT : {opt_sql}",
        )
        return opt_sql

    def test_extract_from_intervals_and_unknown_interval_funcs_live_duckdb(self) -> None:
        # Interval literals, parenthesized intervals, arithmetic, and negation
        self._assert_duckdb_equiv("SELECT EXTRACT(DAY FROM INTERVAL 5 DAY)", [(5,)])
        self._assert_duckdb_equiv("SELECT EXTRACT(MONTH FROM INTERVAL 14 MONTH)", [(2,)])
        self._assert_duckdb_equiv("SELECT EXTRACT(EPOCH FROM INTERVAL 1 HOUR)", [(3600.0,)])
        self._assert_duckdb_equiv("SELECT EXTRACT(DAY FROM (INTERVAL 5 DAY))", [(5,)])
        self._assert_duckdb_equiv(
            "SELECT EXTRACT(DAY FROM INTERVAL 5 DAY + INTERVAL 2 DAY)", [(7,)]
        )
        self._assert_duckdb_equiv("SELECT EXTRACT(DAY FROM -INTERVAL 5 DAY)", [(-5,)])

        # Interval columns, COALESCE, and unknown-return-type interval functions (AGE, TO_DAYS)
        self._assert_duckdb_equiv(
            "SELECT EXTRACT(DAY FROM t.iv) FROM t ORDER BY t.id", [(5,), (None,)]
        )
        self._assert_duckdb_equiv(
            "SELECT EXTRACT(DAY FROM COALESCE(t.iv, INTERVAL 1 DAY)) FROM t ORDER BY t.id",
            [(5,), (1,)],
        )
        self._assert_duckdb_equiv(
            "SELECT EXTRACT(DAY FROM AGE(t.ts1, t.ts2)) FROM t ORDER BY t.id",
            [(9,), (1,)],
        )
        self._assert_duckdb_equiv("SELECT EXTRACT(DAY FROM TO_DAYS(5))", [(5,)])

    def test_extract_from_text_still_coerces_to_datetime(self) -> None:
        # String literal under direct canonicalize() and full optimize() still coerces to DATETIME/TIMESTAMP
        direct = canonicalize(sqlglot.parse_one("SELECT EXTRACT(DAY FROM '2024-01-05')")).sql()
        self.assertEqual(direct, "SELECT EXTRACT(DAY FROM CAST('2024-01-05' AS DATETIME))")

        opt_col = optimize(
            sqlglot.parse_one("SELECT EXTRACT(DAY FROM t.s) FROM t ORDER BY t.id", read="duckdb"),
            schema=self.SCHEMA,
            dialect="duckdb",
        ).sql("duckdb")
        self.assertIn('CAST("t"."s" AS TIMESTAMP)', opt_col)
        self.assertEqual(self.con.execute(opt_col).fetchall(), [(5,), (7,)])

        # Direct canonicalize() on unannotated INTERVAL literal does not wrap in CAST(... AS DATETIME)
        direct_iv = canonicalize(
            sqlglot.parse_one("SELECT EXTRACT(DAY FROM INTERVAL '5' DAY)")
        ).sql()
        self.assertEqual(direct_iv, "SELECT EXTRACT(DAY FROM INTERVAL '5' DAY)")


if __name__ == "__main__":
    unittest.main()
