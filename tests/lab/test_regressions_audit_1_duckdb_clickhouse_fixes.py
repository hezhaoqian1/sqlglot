import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.annotate_types import annotate_types


class TestAuditFix1DuckdbClickhouseFixes(unittest.TestCase):
    def test_audit2_duckdb_binary_ends_with_and_contains_no_escape_collisions(self) -> None:
        with duckdb.connect() as con:
            # Previously: BLOB -> TEXT escaped non-ASCII/control bytes as \xHH,
            # causing false-positive TRUE on disjoint byte sequences!
            cases = [
                ("bigquery", r"SELECT ENDS_WITH(b'\xc3\xa9', b'A9')", [(False,)]),
                ("bigquery", r"SELECT ENDS_WITH(b'\xc3\xa9', b'\xa9')", [(True,)]),
                ("bigquery", r"SELECT CONTAINS(b'\x01', b'01')", [(False,)]),
                ("bigquery", r"SELECT CONTAINS(b'\x01\x02', b'\x10')", [(False,)]),
                ("bigquery", r"SELECT CONTAINS(b'\x01\x02\x03', b'\x02')", [(True,)]),
                ("bigquery", r"SELECT CONTAINS(b'\xc3\xa9', b'C3')", [(False,)]),
                ("bigquery", r"SELECT STARTS_WITH(b'\xc3\xa9', b'C3')", [(False,)]),
                ("bigquery", r"SELECT STARTS_WITH(b'\xc3\xa9', b'\xc3')", [(True,)]),
                ("bigquery", r"SELECT STARTS_WITH(b'\x01', b'01')", [(False,)]),
                ("bigquery", r"SELECT STARTS_WITH(b'\x01', b'\x01')", [(True,)]),
                (
                    "duckdb",
                    "SELECT ENDS_WITH(CAST(UNHEX('C3A9') AS BLOB), CAST('A9' AS BLOB))",
                    [(False,)],
                ),
                (
                    "duckdb",
                    "SELECT ENDS_WITH(CAST(UNHEX('C3A9') AS BLOB), CAST(UNHEX('A9') AS BLOB))",
                    [(True,)],
                ),
                (
                    "duckdb",
                    "SELECT CONTAINS(CAST(UNHEX('01') AS BLOB), CAST('01' AS BLOB))",
                    [(False,)],
                ),
                (
                    "duckdb",
                    "SELECT CONTAINS(CAST(UNHEX('0102') AS BLOB), CAST(UNHEX('10') AS BLOB))",
                    [(False,)],
                ),
                (
                    "duckdb",
                    "SELECT CONTAINS(CAST(UNHEX('010203') AS BLOB), CAST(UNHEX('02') AS BLOB))",
                    [(True,)],
                ),
                (
                    "duckdb",
                    "SELECT ENDS_WITH(CAST(UNHEX('0102') AS BLOB), CAST(UNHEX('') AS BLOB))",
                    [(True,)],
                ),
                (
                    "duckdb",
                    "SELECT CONTAINS(CAST(UNHEX('0102') AS BLOB), CAST(UNHEX('') AS BLOB))",
                    [(True,)],
                ),
                (
                    "duckdb",
                    "SELECT ENDS_WITH(CAST(UNHEX('01') AS BLOB), CAST(NULL AS BLOB))",
                    [(None,)],
                ),
                (
                    "duckdb",
                    "SELECT CONTAINS(CAST(UNHEX('01') AS BLOB), CAST(NULL AS BLOB))",
                    [(None,)],
                ),
                (
                    "duckdb",
                    "SELECT ENDS_WITH(CAST(UNHEX('01') AS BLOB), NULL)",
                    [(None,)],
                ),
                (
                    "duckdb",
                    "SELECT CONTAINS(CAST(UNHEX('01') AS BLOB), NULL)",
                    [(None,)],
                ),
            ]
            for read_d, sql, expected in cases:
                tree = sqlglot.parse_one(sql, read=read_d)
                raw_sql = tree.sql("duckdb")
                ann_sql = annotate_types(tree.copy(), dialect=read_d).sql("duckdb")
                self.assertEqual(con.execute(raw_sql).fetchall(), expected, msg=f"raw: {raw_sql}")
                self.assertEqual(con.execute(ann_sql).fetchall(), expected, msg=f"ann: {ann_sql}")

            # Annotated BLOB columns from table schema
            con.execute("CREATE TABLE b (id INT, x BLOB, y BLOB)")
            con.execute(
                "INSERT INTO b VALUES "
                "(1, UNHEX('C3A9'), CAST('A9' AS BLOB)), "
                "(2, UNHEX('C3A9'), UNHEX('A9')), "
                "(3, UNHEX('0102'), UNHEX('10')), "
                "(4, UNHEX('010203'), UNHEX('02')), "
                "(5, UNHEX('01'), NULL)"
            )
            q = annotate_types(
                sqlglot.parse_one(
                    "SELECT b.id, ENDS_WITH(b.x, b.y), CONTAINS(b.x, b.y) FROM b ORDER BY b.id",
                    read="bigquery",
                ),
                schema={"b": {"id": "INT", "x": "BYTES", "y": "BYTES"}},
                dialect="bigquery",
            ).sql("duckdb")
            self.assertEqual(
                con.execute(q).fetchall(),
                [
                    (1, False, False),
                    (2, True, True),
                    (3, False, False),
                    (4, False, True),
                    (5, None, None),
                ],
            )

    def test_audit4_duckdb_boolnot_precedence_live(self) -> None:
        q = (
            "SELECT BOOLNOT(1) IS NULL, BOOLNOT(NULL) IS NULL, "
            "BOOLNOT(2) = TRUE, BOOLNOT(0) = TRUE, NOT BOOLNOT(1)"
        )
        duck_sql = sqlglot.transpile(q, read="snowflake", write="duckdb")[0]
        self.assertEqual(
            duck_sql,
            "SELECT (NOT (ROUND(1, 0))) IS NULL, (NOT (ROUND(NULL, 0))) IS NULL, "
            "(NOT (ROUND(2, 0))) = TRUE, (NOT (ROUND(0, 0))) = TRUE, NOT (NOT (ROUND(1, 0)))",
        )
        with duckdb.connect() as con:
            self.assertEqual(
                con.execute(duck_sql).fetchall(),
                [(False, True, False, True, True)],
            )

        # Standalone / AND / OR remain clean without redundant parens
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOLNOT(x) FROM t WHERE BOOLNOT(x) AND y", read="snowflake", write="duckdb"
            )[0],
            "SELECT NOT (ROUND(x, 0)) FROM t WHERE NOT (ROUND(x, 0)) AND y",
        )
        # Missing argument fallback does not crash
        self.assertEqual(exp.Boolnot().sql("duckdb"), "BOOLNOT()")

    def test_audit5_clickhouse_and_duckdb_copy_false_ast_immutability(self) -> None:
        # 1. ClickHouse contains_sql must not re-parent children or change arg_key
        t_ch = sqlglot.parse_one("SELECT CONTAINS(a, b) FROM t", read="duckdb")
        node = t_ch.find(exp.Contains)
        assert node is not None
        before_ch = repr(t_ch)
        out_ch = t_ch.sql("clickhouse", copy=False)
        self.assertEqual(out_ch, "SELECT POSITION(a, b) > 0 FROM t")
        self.assertEqual(repr(t_ch), before_ch)
        self.assertIs(node.this.parent, node)
        self.assertIs(node.expression.parent, node)
        self.assertEqual(node.expression.arg_key, "expression")

        # 2. DuckDB _duckdb_date_delta_sql must not mutate float interval expression in-place
        t_da = annotate_types(
            sqlglot.parse_one("SELECT DATEADD(DAY, 1.6, d) FROM t", read="snowflake"),
            schema={"t": {"d": "DATE"}},
            dialect="snowflake",
        )
        before_da = repr(t_da)
        duck_da = t_da.sql("duckdb", copy=False)
        self.assertIn("ROUND(1.6)", duck_da)
        self.assertEqual(repr(t_da), before_da)
        self.assertEqual(t_da.sql("snowflake", copy=False), "SELECT DATEADD(DAY, 1.6, d) FROM t")

        # 3. DuckDB datatype_sql must not erase TIME/TIMESTAMPTZ precision modifiers in-place
        for type_sql in ("TIME(3)", "TIMETZ(6)", "TIMESTAMPTZ(6)"):
            t_dt = sqlglot.parse_one(f"SELECT CAST(x AS {type_sql})", read="postgres")
            before_dt = repr(t_dt)
            t_dt.sql("duckdb", copy=False)
            self.assertEqual(repr(t_dt), before_dt, msg=f"AST mutated for {type_sql}")
            self.assertEqual(
                t_dt.sql("postgres", copy=False),
                f"SELECT CAST(x AS {type_sql})",
            )

        # 4. DuckDB _boolnot_sql & binary ENDS_WITH/CONTAINS copy=False immutability
        for read_d, sql in (
            ("snowflake", "SELECT BOOLNOT(x) IS NULL FROM t"),
            ("bigquery", r"SELECT ENDS_WITH(b'\xc3\xa9', b'A9'), CONTAINS(b'\x01', b'01')"),
        ):
            tree = sqlglot.parse_one(sql, read=read_d)
            before = repr(tree)
            out1 = tree.sql("duckdb", copy=False)
            self.assertEqual(repr(tree), before)
            self.assertEqual(tree.sql("duckdb", copy=False), out1)


if __name__ == "__main__":
    unittest.main()
