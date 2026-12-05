import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import ErrorLevel, exp


def _oracle_substring_index(s: str | None, d: str | None, c: int | None) -> str | None:
    if s is None or d is None or c is None:
        return None
    if c == 0 or d == "":
        return ""
    parts = s.split(d)
    return d.join(parts[:c]) if c > 0 else d.join(parts[c:])


def _oracle_split_part(
    s: str | None,
    d: str | None,
    n: int | None,
    *,
    zero_as_one: bool = False,
    empty_whole: bool = False,
) -> str | None:
    if s is None or d is None or n is None:
        return None
    if zero_as_one and n == 0:
        n = 1
    if n == 0:
        return ""
    if d == "":
        if empty_whole:
            return s if n in (1, -1) else ""
        if n > 0:
            return s[n - 1] if n <= len(s) else ""
        return s[len(s) + n] if len(s) + n >= 0 else ""
    parts = s.split(d)
    if n > 0:
        return parts[n - 1] if n <= len(parts) else ""
    idx = len(parts) + n
    return parts[idx] if 0 <= idx < len(parts) else ""


class TestRegressionsStr3fSQLiteSplitPartSubstringIndex(unittest.TestCase):
    def test_sqlite_split_part_live_parity_against_duckdb_and_dialects(self) -> None:
        cases: list[tuple[str | None, str | None, int | None]] = [
            ("a,b,c", ",", 1),
            ("a,b,c", ",", 2),
            ("a,b,c", ",", 3),
            ("a,b,c", ",", 4),
            ("a,b,c", ",", -1),
            ("a,b,c", ",", -2),
            ("a,b,c", ",", -3),
            ("a,b,c", ",", -4),
            ("a,b,c", ",", 0),
            ("a,,c", ",", 2),
            ("a,b,", ",", 3),
            ("a,b,", ",", -1),
            (",a,b", ",", 1),
            ("a::b::c", "::", 2),
            ("a::b::c", "::", -2),
            ("aaa", "aa", 1),
            ("aaa", "aa", 2),
            ("aaa", "aa", -1),
            ("aaa", "aa", -2),
            ("α,β,γ", ",", 2),
            ("", ",", 1),
            ("", ",", -1),
            (",", ",", 1),
            (",", ",", 2),
            ("abc", "", 1),
            ("abc", "", 2),
            ("abc", "", 4),
            ("abc", "", -1),
            ("abc", "", -3),
            ("abc", "", -4),
            ("", "", 1),
            ("", "", -1),
            (None, ",", 1),
            ("a,b", None, 1),
            ("a,b", ",", None),
            ("abc", "", -9223372036854775808),
        ]

        con_s = sqlite3.connect(":memory:")
        con_d = duckdb.connect()
        try:
            con_s.execute("CREATE TABLE sp (id INT, s TEXT, d TEXT, n INT)")
            con_d.execute("CREATE TABLE sp (id INT, s VARCHAR, d VARCHAR, n BIGINT)")
            for i, (s, d, n) in enumerate(cases, 1):
                con_s.execute("INSERT INTO sp VALUES (?, ?, ?, ?)", (i, s, d, n))
                con_d.execute("INSERT INTO sp VALUES (?, ?, ?, ?)", (i, s, d, n))

            # 1. DuckDB -> SQLite: exact live parity against DuckDB 2.0.1!
            duck_sql = sqlglot.transpile(
                "SELECT id, SPLIT_PART(s, d, n) FROM sp ORDER BY id",
                read="duckdb",
                write="sqlite",
                unsupported_level=ErrorLevel.RAISE,
            )[0]
            s_rows = con_s.execute(duck_sql).fetchall()
            d_rows = con_d.execute("SELECT id, SPLIT_PART(s, d, n) FROM sp ORDER BY id").fetchall()
            for (i, got), (_, exp_d), case in zip(s_rows, d_rows, cases):
                self.assertEqual(got, exp_d, msg=f"duckdb->sqlite case #{i} {case}")

            # 2. Snowflake -> SQLite (part_index_zero_as_one=True, empty_delimiter_returns_whole=True)
            sf_sql = sqlglot.transpile(
                "SELECT id, SPLIT_PART(s, d, n) FROM sp ORDER BY id",
                read="snowflake",
                write="sqlite",
                unsupported_level=ErrorLevel.RAISE,
            )[0]
            for (i, got), (s, d, n) in zip(con_s.execute(sf_sql).fetchall(), cases):
                self.assertEqual(
                    got,
                    _oracle_split_part(s, d, n, zero_as_one=True, empty_whole=True),
                    msg=f"snowflake->sqlite case #{i} {(s, d, n)}",
                )

            # 3. Postgres -> SQLite (part_index_zero_as_one=False, empty_delimiter_returns_whole=True)
            pg_sql = sqlglot.transpile(
                "SELECT id, SPLIT_PART(s, d, n) FROM sp ORDER BY id",
                read="postgres",
                write="sqlite",
                unsupported_level=ErrorLevel.RAISE,
            )[0]
            for (i, got), (s, d, n) in zip(con_s.execute(pg_sql).fetchall(), cases):
                self.assertEqual(
                    got,
                    _oracle_split_part(s, d, n, zero_as_one=False, empty_whole=True),
                    msg=f"postgres->sqlite case #{i} {(s, d, n)}",
                )

            # 4. Nested SPLIT_PART, WHERE/ORDER BY/GROUP BY aggregate, and literal cases
            con_s.execute("CREATE TABLE grp (k INT, s TEXT)")
            con_s.executemany(
                "INSERT INTO grp VALUES (?, ?)",
                [(1, "a:1,b:2"), (1, "x:10,y:20"), (2, "p:3,q:4")],
            )
            agg_sql = sqlglot.transpile(
                "SELECT k, SPLIT_PART(SPLIT_PART(MAX(s), ',', 2), ':', 2) FROM grp GROUP BY k ORDER BY k",
                read="duckdb",
                write="sqlite",
            )[0]
            self.assertEqual(con_s.execute(agg_sql).fetchall(), [(1, "20"), (2, "4")])

            where_sql = sqlglot.transpile(
                "SELECT id FROM sp WHERE SPLIT_PART(s, d, n) = 'b' ORDER BY id",
                read="duckdb",
                write="sqlite",
            )[0]
            self.assertEqual(con_s.execute(where_sql).fetchall(), [(2,), (6,), (14,), (15,), (26,)])
        finally:
            con_s.close()
            con_d.close()

    def test_sqlite_substring_index_live_parity(self) -> None:
        cases: list[tuple[str | None, str | None, int | None]] = [
            ("a.b.c.d", ".", 2),
            ("a.b.c.d", ".", 1),
            ("a.b.c.d", ".", 10),
            ("a.b.c.d", ".", 0),
            ("a.b.c.d", ".", -1),
            ("a.b.c.d", ".", -2),
            ("a.b.c.d", ".", -10),
            ("abc", ".", 1),
            ("abc", ".", -1),
            ("a..b", ".", 2),
            ("a..b", ".", -2),
            (".a.b", ".", 1),
            ("a.b.", ".", -1),
            ("", ".", 1),
            ("", ".", -1),
            ("a.b", "", 1),
            ("a.b", "", -1),
            ("a--b--c--d", "--", 2),
            ("a--b--c--d", "--", -2),
            ("aaa", "aa", 1),
            ("aaa", "aa", -1),
            ("α--β--γ", "--", 2),
            ("α--β--γ", "--", -2),
            (None, ".", 1),
            ("a.b", None, 1),
            ("a.b", ".", None),
        ]

        con_s = sqlite3.connect(":memory:")
        try:
            con_s.execute("CREATE TABLE si (id INT, s TEXT, d TEXT, c INT)")
            for i, (s, d, c) in enumerate(cases, 1):
                con_s.execute("INSERT INTO si VALUES (?, ?, ?, ?)", (i, s, d, c))

            for src in ("mysql", "spark", "hive", "clickhouse"):
                with self.subTest(src=src):
                    q_sql = sqlglot.transpile(
                        "SELECT id, SUBSTRING_INDEX(s, d, c) FROM si ORDER BY id",
                        read=src,
                        write="sqlite",
                        unsupported_level=ErrorLevel.RAISE,
                    )[0]
                    for (i, got), (s, d, c) in zip(con_s.execute(q_sql).fetchall(), cases):
                        self.assertEqual(
                            got,
                            _oracle_substring_index(s, d, c),
                            msg=f"{src}->sqlite case #{i} {(s, d, c)}",
                        )

            # Nested SUBSTRING_INDEX + GROUP BY aggregate
            con_s.execute("CREATE TABLE grp (k INT, s TEXT)")
            con_s.executemany(
                "INSERT INTO grp VALUES (?, ?)",
                [(1, "a.b.c"), (1, "x.y.z"), (2, "p.q.r")],
            )
            agg_sql = sqlglot.transpile(
                "SELECT k, SUBSTRING_INDEX(SUBSTRING_INDEX(MAX(s), '.', 2), '.', -1) FROM grp GROUP BY k ORDER BY k",
                read="mysql",
                write="sqlite",
            )[0]
            self.assertEqual(con_s.execute(agg_sql).fetchall(), [(1, "y"), (2, "q")])
        finally:
            con_s.close()

    def test_cte_and_column_name_collision_safety(self) -> None:
        con_s = sqlite3.connect(":memory:")
        try:
            # Outer tables named _sp / _sp_in / _si / _si_in AND columns named _s/_d/_n/_c/_idx/_part/_rest
            con_s.execute("CREATE TABLE _sp (_s TEXT, _d TEXT, _n INT, _idx INT, _part TEXT)")
            con_s.execute("INSERT INTO _sp VALUES ('a,b,c', ',', 2, 99, 'wrong')")
            con_s.execute("CREATE TABLE _sp_in (_s TEXT, _d TEXT, _n INT)")
            con_s.execute("INSERT INTO _sp_in VALUES ('x:y:z', ':', -1)")

            q1 = sqlglot.transpile(
                "SELECT SPLIT_PART(_s, _d, _n) FROM _sp", read="duckdb", write="sqlite"
            )[0]
            self.assertEqual(con_s.execute(q1).fetchall(), [("b",)])

            q2 = sqlglot.transpile(
                "SELECT SPLIT_PART(_sp_in._s, _sp_in._d, _sp_in._n) FROM _sp_in",
                read="duckdb",
                write="sqlite",
            )[0]
            self.assertEqual(con_s.execute(q2).fetchall(), [("z",)])

            con_s.execute("CREATE TABLE _si (_s TEXT, _d TEXT, _c INT, _k INT, _pos INT)")
            con_s.execute("INSERT INTO _si VALUES ('a.b.c.d', '.', 2, 99, 1)")
            con_s.execute("CREATE TABLE _si_in (_s TEXT, _d TEXT, _c INT)")
            con_s.execute("INSERT INTO _si_in VALUES ('a.b.c.d', '.', -2)")

            q3 = sqlglot.transpile(
                "SELECT SUBSTRING_INDEX(_s, _d, _c) FROM _si", read="mysql", write="sqlite"
            )[0]
            self.assertEqual(con_s.execute(q3).fetchall(), [("a.b",)])

            q4 = sqlglot.transpile(
                "SELECT SUBSTRING_INDEX(_si_in._s, _si_in._d, _si_in._c) FROM _si_in",
                read="mysql",
                write="sqlite",
            )[0]
            self.assertEqual(con_s.execute(q4).fetchall(), [("c.d",)])

            # Aliased colliding table names inside scalar subqueries must not cause circular CTE refs.
            q5 = sqlglot.transpile(
                "SELECT SPLIT_PART((SELECT t._s FROM _sp_in AS t), ':', 2)",
                read="duckdb",
                write="sqlite",
            )[0]
            self.assertEqual(con_s.execute(q5).fetchall(), [("y",)])

            q6 = sqlglot.transpile(
                "SELECT SUBSTRING_INDEX((SELECT t._s FROM _si_in AS t), '.', 2)",
                read="mysql",
                write="sqlite",
            )[0]
            self.assertEqual(con_s.execute(q6).fetchall(), [("a.b",)])
        finally:
            con_s.close()

    def test_malformed_and_copy_false_non_mutating(self) -> None:
        self.assertEqual(exp.SplitPart(this=exp.column("x")).sql("sqlite"), "SPLIT_PART(x)")
        self.assertEqual(
            exp.SubstringIndex(this=exp.column("x")).sql("sqlite"), "SUBSTRING_INDEX(x)"
        )

        for src, sql in (
            ("duckdb", "SELECT SPLIT_PART(s, ',', 2) FROM t"),
            ("snowflake", "SELECT SPLIT_PART(s, ',', 0) FROM t"),
            ("mysql", "SELECT SUBSTRING_INDEX(s, '.', -2) FROM t"),
        ):
            with self.subTest(src=src, sql=sql):
                tree = sqlglot.parse_one(sql, read=src)
                before = repr(tree)
                _ = tree.sql("sqlite", copy=False)
                self.assertEqual(repr(tree), before)


if __name__ == "__main__":
    unittest.main()
