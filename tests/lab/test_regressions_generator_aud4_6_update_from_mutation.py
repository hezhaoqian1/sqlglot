import unittest
from unittest import mock

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.dialects.dialect import Dialect


class TestRegressionsGeneratorAud46UpdateFromMutation(unittest.TestCase):
    def test_copy_false_does_not_mutate_ast_or_break_duckdb(self):
        expr = sqlglot.parse_one(
            "UPDATE t SET a = 1, b = 2 FROM s WHERE t.id = s.id",
            read="postgres",
        )
        before_repr = repr(expr)

        mysql_sql = expr.sql(dialect="mysql", copy=False)
        singlestore_sql = expr.sql(dialect="singlestore", copy=False)
        self.assertEqual(
            mysql_sql,
            "UPDATE t JOIN s ON TRUE SET t.a = 1, t.b = 2 WHERE t.id = s.id",
        )
        self.assertEqual(
            singlestore_sql,
            "UPDATE t JOIN s ON TRUE SET t.a = 1, t.b = 2 WHERE t.id = s.id",
        )

        # Caller AST must remain completely unmutated
        self.assertEqual(repr(expr), before_repr)
        for eq in expr.expressions:
            self.assertEqual(eq.this.table, "")
            self.assertNotIn("table", eq.this.args)

        # Subsequent DuckDB / Postgres generation under copy=False must stay valid and execute live
        duck_sql = expr.sql(dialect="duckdb", copy=False)
        self.assertEqual(duck_sql, "UPDATE t SET a = 1, b = 2 FROM s WHERE t.id = s.id")

        con = duckdb.connect()
        try:
            con.execute("CREATE TABLE t (id INT, a INT, b INT); INSERT INTO t VALUES (1, 0, 0);")
            con.execute("CREATE TABLE s (id INT); INSERT INTO s VALUES (1);")
            con.execute(duck_sql)
            self.assertEqual(con.execute("SELECT id, a, b FROM t").fetchall(), [(1, 1, 2)])
        finally:
            con.close()

    def test_each_set_column_gets_distinct_table_identifier_and_owner(self):
        expr = sqlglot.parse_one(
            "UPDATE t SET a = 1, b = 2, c = 3 FROM s WHERE t.id = s.id",
            read="postgres",
        )
        lhs_cols = [eq.this for eq in expr.expressions]
        observed: list[tuple[exp.Column, exp.Expr | None, exp.Expr | None]] = []

        gen = Dialect.get_or_raise("mysql").generator()
        orig_column_parts = gen.column_parts

        def spy_column_parts(col: exp.Column) -> str:
            if col in lhs_cols:
                tbl = col.args.get("table")
                observed.append((col, tbl, tbl.parent if tbl is not None else None))
            return orig_column_parts(col)

        with mock.patch.object(gen, "column_parts", side_effect=spy_column_parts):
            sql = gen.generate(expr, copy=False)
        self.assertEqual(
            sql,
            "UPDATE t JOIN s ON TRUE SET t.a = 1, t.b = 2, t.c = 3 WHERE t.id = s.id",
        )
        self.assertEqual(len(observed), 3)
        table_ids = [id(tbl) for _, tbl, _ in observed]
        self.assertEqual(len(set(table_ids)), 3)
        for col, tbl, parent in observed:
            self.assertIsNotNone(tbl)
            self.assertIs(parent, col)

        # Still clean after generation
        for col in lhs_cols:
            self.assertNotIn("table", col.args)

    def test_exception_during_set_generation_restores_ast(self):
        expr = sqlglot.parse_one(
            "UPDATE t SET a = 1, b = 2 FROM s WHERE t.id = s.id",
            read="postgres",
        )
        gen = Dialect.get_or_raise("mysql").generator()
        with (
            mock.patch.object(gen, "column_parts", side_effect=RuntimeError("boom")),
            self.assertRaises(RuntimeError),
        ):
            gen.generate(expr, copy=False)

        for eq in expr.expressions:
            self.assertEqual(eq.this.table, "")
            self.assertNotIn("table", eq.this.args)

    def test_preserves_quoted_target_table_and_alias(self):
        table_expr = sqlglot.parse_one(
            'UPDATE "MyTable" SET a = 1, b = 2 FROM s WHERE "MyTable".id = s.id',
            read="postgres",
        )
        self.assertEqual(
            table_expr.sql(dialect="mysql", copy=False),
            "UPDATE `MyTable` JOIN s ON TRUE SET `MyTable`.a = 1, `MyTable`.b = 2 WHERE `MyTable`.id = s.id",
        )
        self.assertEqual(table_expr.expressions[0].this.table, "")

        alias_expr = sqlglot.parse_one(
            'UPDATE t AS "MyAlias" SET a = 1, b = 2 FROM s WHERE "MyAlias".id = s.id',
            read="postgres",
        )
        self.assertEqual(
            alias_expr.sql(dialect="mysql", copy=False),
            "UPDATE t AS `MyAlias` JOIN s ON TRUE SET `MyAlias`.a = 1, `MyAlias`.b = 2 WHERE `MyAlias`.id = s.id",
        )
        self.assertEqual(alias_expr.expressions[0].this.table, "")

    def test_mixed_qualified_and_empty_target_table(self):
        mixed = sqlglot.parse_one(
            "UPDATE t SET t.a = 1, b = 2 FROM s WHERE t.id = s.id",
            read="postgres",
        )
        self.assertEqual(
            mixed.sql(dialect="mysql", copy=False),
            "UPDATE t JOIN s ON TRUE SET t.a = 1, t.b = 2 WHERE t.id = s.id",
        )
        self.assertEqual(mixed.expressions[0].this.table, "t")
        self.assertEqual(mixed.expressions[1].this.table, "")
        self.assertNotIn("table", mixed.expressions[1].this.args)

        empty_target = exp.Update(
            this=exp.Table(),
            expressions=[exp.EQ(this=exp.column("a"), expression=exp.Literal.number(1))],
            from_=exp.From(this=exp.to_table("s")),
        )
        self.assertEqual(
            empty_target.sql(dialect="mysql", copy=False),
            "UPDATE  JOIN s ON TRUE SET a = 1",
        )
        self.assertIsNone(empty_target.expressions[0].this.args.get("table"))


if __name__ == "__main__":
    unittest.main()
