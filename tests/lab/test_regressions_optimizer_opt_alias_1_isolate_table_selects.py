import unittest

import duckdb

import sqlglot
from sqlglot.optimizer import optimize, qualify
from sqlglot.optimizer.isolate_table_selects import isolate_table_selects


class TestOptAlias1IsolateTableSelects(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect()
        self.duck.execute("CREATE TABLE a (id INT, val INT)")
        self.duck.execute("INSERT INTO a VALUES (1, 10), (2, 20)")
        self.duck.execute("CREATE TABLE b (k INT, v INT, st STRUCT(f INT))")
        self.duck.execute("INSERT INTO b VALUES (1, 100, {'f': 7}), (2, 200, {'f': 9})")
        self.schema = {
            "a": {"id": "INT", "val": "INT"},
            "b": {"k": "INT", "v": "INT", "st": "STRUCT<f INT>"},
        }

    def tearDown(self) -> None:
        self.duck.close()

    def _assert_duckdb_equiv(self, sql: str) -> None:
        orig = self.duck.execute(sql).fetchall()
        qualified = qualify.qualify(
            sqlglot.parse_one(sql, read="duckdb"),
            schema=self.schema,
            dialect="duckdb",
        )
        self.assertEqual(
            self.duck.execute(qualified.sql("duckdb")).fetchall(),
            orig,
            f"qualify mismatch for: {sql}\nqualified: {qualified.sql('duckdb')}",
        )
        optimized = optimize(
            sqlglot.parse_one(sql, read="duckdb"),
            schema=self.schema,
            dialect="duckdb",
        )
        self.assertEqual(
            self.duck.execute(optimized.sql("duckdb")).fetchall(),
            orig,
            f"optimize mismatch for: {sql}\noptimized: {optimized.sql('duckdb')}",
        )

    def test_duckdb_base_table_column_aliases_under_optimize(self) -> None:
        queries = [
            (
                "full_alias_list",
                "SELECT a.id, ds.x, ds.y FROM a JOIN b AS ds(x, y, z) ON a.id = ds.x ORDER BY a.id",
            ),
            (
                "partial_alias_list",
                "SELECT a.id, ds.x, ds.v FROM a JOIN b AS ds(x) ON a.id = ds.x ORDER BY a.id",
            ),
            (
                "swapped_alias_names_no_silent_row_loss",
                "SELECT a.id, ds.k, ds.v FROM a JOIN b AS ds(v, k, st) ON a.id = ds.v ORDER BY a.id",
            ),
            (
                "struct_column_alias",
                "SELECT a.id, ds.s.f FROM a JOIN b AS ds(x, y, s) ON a.id = ds.x ORDER BY a.id",
            ),
            (
                "select_star_with_col_aliases",
                "SELECT * FROM a JOIN b AS ds(x, y, s) ON a.id = ds.x ORDER BY a.id",
            ),
            (
                "self_join_col_aliases",
                "SELECT a1.x, a2.y FROM a AS a1(x, w) JOIN a AS a2(p, y) ON a1.x = a2.p ORDER BY a1.x",
            ),
            (
                "join_using_on_aliased_col",
                "SELECT id, ds.y FROM a JOIN b AS ds(id, y, s) USING (id) ORDER BY id",
            ),
            (
                "quoted_col_aliases",
                'SELECT a.id, "DS"."X" FROM a JOIN b AS "DS"("X", "Y", "Z") ON a.id = "DS"."X" ORDER BY a.id',
            ),
            (
                "comma_join_col_aliases",
                "SELECT a.id, ds.x, ds.s.f FROM a, b AS ds(x, y, s) WHERE a.id = ds.x ORDER BY a.id",
            ),
            (
                "tablesample_with_col_aliases",
                "SELECT a.id, ds.x FROM a JOIN b AS ds(x, y, s) TABLESAMPLE SYSTEM (100 PERCENT) ON a.id = ds.x ORDER BY a.id",
            ),
        ]

        for name, sql in queries:
            with self.subTest(case=name):
                self._assert_duckdb_equiv(sql)

    def test_standalone_isolate_table_selects_preserves_alias_columns_and_quoting(self) -> None:
        expr = sqlglot.parse_one(
            'SELECT a.id, "DS"."X" FROM a AS a JOIN b AS "DS"("X", "Y", "Z") ON a.id = "DS"."X"'
        )
        isolated = isolate_table_selects(expr, schema=self.schema)
        self.assertEqual(
            isolated.sql(),
            'SELECT a.id, "DS"."X" FROM (SELECT * FROM a AS a) AS a JOIN (SELECT * FROM b AS "DS") AS "DS"("X", "Y", "Z") ON a.id = "DS"."X"',
        )

    def test_multi_table_pivot_and_unpivot_keep_pivot_alias(self) -> None:
        pivot_sql = (
            'SELECT a.id, p."1" FROM a JOIN b PIVOT (SUM(v) FOR k IN (1, 2)) AS p ON a.id = p."1"'
        )
        opt_pivot = optimize(
            sqlglot.parse_one(pivot_sql, read="snowflake"),
            schema=self.schema,
            dialect="snowflake",
        )
        self.assertIn("PIVOT", opt_pivot.sql("snowflake"))
        self.assertIn('"P"."1"', opt_pivot.sql("snowflake"))

        unpivot_sql = (
            "SELECT a.id, u.val FROM a JOIN b UNPIVOT (val FOR col IN (k, v)) AS u ON a.id = u.val"
        )
        opt_unpivot = optimize(
            sqlglot.parse_one(unpivot_sql, read="snowflake"),
            schema=self.schema,
            dialect="snowflake",
        )
        self.assertIn("UNPIVOT", opt_unpivot.sql("snowflake"))
        self.assertIn('"U"."VAL"', opt_unpivot.sql("snowflake"))


if __name__ == "__main__":
    unittest.main()
