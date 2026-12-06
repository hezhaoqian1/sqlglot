import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.executor import execute
from sqlglot.generators.python import PythonGenerator


class TestAudit15ExecImmutabilityComments(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect(":memory:")

    def tearDown(self) -> None:
        self.duck.close()

    def test_executor_filter_with_ignore_and_respect_nulls(self) -> None:
        tables = {
            "t": [
                {"g": 1, "x": None, "y": 1},
                {"g": 1, "x": 10, "y": 1},
                {"g": 1, "x": 20, "y": 0},
                {"g": 1, "x": 10, "y": 1},
                {"g": 2, "x": None, "y": 1},
                {"g": 3, "x": 5, "y": 0},
            ]
        }

        # Outer IgnoreNulls inside Filter: (SUM(x) IGNORE NULLS) FILTER (WHERE y > 0)
        q_outer = (
            exp.select(
                "g",
                exp.Filter(
                    this=exp.IgnoreNulls(this=exp.Sum(this=exp.column("x"))),
                    expression=exp.Where(this=exp.column("y") > 0),
                ).as_("s"),
            )
            .from_("t")
            .group_by("g")
            .order_by("g")
        )
        res_outer = execute(q_outer, tables=tables)
        self.assertEqual(res_outer.rows, [(1, 20), (2, None), (3, None)])

        # Inner IgnoreNulls inside Filter: SUM(x IGNORE NULLS) FILTER (WHERE y > 0)
        res_inner = execute(
            "SELECT g, SUM(x IGNORE NULLS) FILTER (WHERE y > 0) AS s FROM t GROUP BY g ORDER BY g",
            tables=tables,
            dialect="duckdb",
        )
        self.assertEqual(res_inner.rows, [(1, 20), (2, None), (3, None)])

        # Trailing IgnoreNulls outside Filter: SUM(x) FILTER (WHERE y > 0) IGNORE NULLS
        res_trailing = execute(
            "SELECT g, SUM(x) FILTER (WHERE y > 0) IGNORE NULLS AS s FROM t GROUP BY g ORDER BY g",
            tables=tables,
            dialect="snowflake",
        )
        self.assertEqual(res_trailing.rows, [(1, 20), (2, None), (3, None)])

        # ARRAY_AGG & FIRST do NOT filter None by default -> IGNORE NULLS MUST drop None!
        # Direct PythonGenerator covers inner IgnoreNulls before planner operand extraction
        # (planner.py operand hoisting for inner IgnoreNulls under Filter is coordinated with EXEC-9a).
        py_gen = PythonGenerator()
        self.assertEqual(
            py_gen.generate(
                sqlglot.parse_one("ARRAY_AGG(x IGNORE NULLS) FILTER (WHERE y > 0)", read="duckdb")
            ),
            "ARRAYAGG((_v for _v in FILTERAGG(scope[None][x], GT(scope[None][y], 0))"
            " if _v is not None))",
        )
        self.assertEqual(
            py_gen.generate(
                sqlglot.parse_one(
                    "ARRAY_AGG(DISTINCT x IGNORE NULLS) FILTER (WHERE y > 0)", read="duckdb"
                )
            ),
            "ARRAYAGG(DISTINCT((_v for _v in FILTERAGG(scope[None][x], GT(scope[None][y], 0))"
            " if _v is not None)))",
        )

        # Filter(IgnoreNulls(ArrayAgg(x))) drops None in live execute()
        q_arr_ign = (
            exp.select(
                "g",
                exp.Filter(
                    this=exp.IgnoreNulls(this=exp.ArrayAgg(this=exp.column("x"))),
                    expression=exp.Where(this=exp.column("y") > 0),
                ).as_("a"),
            )
            .from_("t")
            .group_by("g")
            .order_by("g")
        )
        self.assertEqual(execute(q_arr_ign, tables=tables).rows, [(1, [10, 10]), (2, []), (3, [])])

        res_arr_distinct_trailing = execute(
            "SELECT g, ARRAY_AGG(DISTINCT x) FILTER (WHERE y > 0) IGNORE NULLS AS a"
            " FROM t GROUP BY g ORDER BY g",
            tables=tables,
            dialect="snowflake",
        )
        self.assertEqual(res_arr_distinct_trailing.rows, [(1, [10]), (2, []), (3, [])])

        res_arr_respect = execute(
            "SELECT g, ARRAY_AGG(x RESPECT NULLS) FILTER (WHERE y > 0) AS a"
            " FROM t GROUP BY g ORDER BY g",
            tables=tables,
            dialect="duckdb",
        )
        self.assertEqual(res_arr_respect.rows, [(1, [None, 10, 10]), (2, [None]), (3, [])])

        # Outer IgnoreNulls around ARRAY_AGG(x) FILTER (...)
        res_arr_trailing = execute(
            "SELECT g, ARRAY_AGG(x) FILTER (WHERE y > 0) IGNORE NULLS AS a"
            " FROM t GROUP BY g ORDER BY g",
            tables=tables,
            dialect="snowflake",
        )
        self.assertEqual(res_arr_trailing.rows, [(1, [10, 10]), (2, []), (3, [])])

        # Outer RESPECT NULLS overrides inner IGNORE NULLS
        q_rsp_over_ign = (
            exp.select(
                "g",
                exp.RespectNulls(
                    this=exp.Filter(
                        this=exp.IgnoreNulls(this=exp.ArrayAgg(this=exp.column("x"))),
                        expression=exp.Where(this=exp.column("y") > 0),
                    )
                ).as_("a"),
            )
            .from_("t")
            .group_by("g")
            .order_by("g")
        )
        self.assertEqual(
            execute(q_rsp_over_ign, tables=tables).rows,
            [(1, [None, 10, 10]), (2, [None]), (3, [])],
        )

        # COUNT(*) FILTER (...) IGNORE NULLS must not wrap Star int in generator expression
        res_cnt_star = execute(
            "SELECT g, COUNT(*) FILTER (WHERE y > 0) IGNORE NULLS AS c"
            " FROM t GROUP BY g ORDER BY g",
            tables=tables,
            dialect="snowflake",
        )
        self.assertEqual(res_cnt_star.rows, [(1, 3), (2, 1), (3, 0)])

        # FIRST(x) IGNORE NULLS skips leading None; FIRST(x) RESPECT NULLS preserves None
        q_first_ign = (
            exp.select(
                "g",
                exp.Filter(
                    this=exp.IgnoreNulls(this=exp.First(this=exp.column("x"))),
                    expression=exp.Where(this=exp.column("y") > 0),
                ).as_("f"),
            )
            .from_("t")
            .group_by("g")
            .order_by("g")
        )
        self.assertEqual(execute(q_first_ign, tables=tables).rows, [(1, 10), (2, None), (3, None)])

        q_first_rsp = (
            exp.select(
                "g",
                exp.Filter(
                    this=exp.RespectNulls(this=exp.First(this=exp.column("x"))),
                    expression=exp.Where(this=exp.column("y") > 0),
                ).as_("f"),
            )
            .from_("t")
            .group_by("g")
            .order_by("g")
        )
        self.assertEqual(
            execute(q_first_rsp, tables=tables).rows, [(1, None), (2, None), (3, None)]
        )

        # Unfiltered ARRAY_AGG(x IGNORE NULLS) & outer RESPECT overrides inner IGNORE
        res_unfiltered = execute(
            "SELECT g, ARRAY_AGG(x IGNORE NULLS) AS a FROM t GROUP BY g ORDER BY g",
            tables=tables,
            dialect="duckdb",
        )
        self.assertEqual(res_unfiltered.rows, [(1, [10, 20, 10]), (2, []), (3, [5])])

        # Multi-arg DISTINCT with IgnoreNulls must NOT filter inside one column (misaligns zip!)
        multi_distinct_filter = exp.Filter(
            this=exp.Count(
                this=exp.Distinct(
                    expressions=[exp.IgnoreNulls(this=exp.column("x")), exp.column("y")]
                )
            ),
            expression=exp.Where(this=exp.column("c")),
        )
        self.assertEqual(
            py_gen.generate(multi_distinct_filter),
            "COUNT(DISTINCT(ZIPNOTNULL(FILTERAGG(scope[None][x], scope[None][c]),"
            " FILTERAGG(scope[None][y], scope[None][c]))))",
        )
        multi_distinct_plain = exp.Count(
            this=exp.Distinct(expressions=[exp.IgnoreNulls(this=exp.column("x")), exp.column("y")])
        )
        self.assertEqual(
            py_gen.generate(multi_distinct_plain),
            "COUNT(DISTINCT(ZIPNOTNULL(scope[None][x], scope[None][y])))",
        )

        # Outer RespectNulls overrides inner IgnoreNulls inside single-arg Distinct
        rsp_distinct_ign = exp.RespectNulls(
            this=exp.ArrayAgg(
                this=exp.Distinct(expressions=[exp.IgnoreNulls(this=exp.column("x"))])
            )
        )
        self.assertEqual(py_gen.generate(rsp_distinct_ign), "ARRAYAGG(DISTINCT(scope[None][x]))")
        # Outer IgnoreNulls over inner IgnoreNulls inside Distinct must NOT double-wrap
        ign_distinct_ign = exp.IgnoreNulls(
            this=exp.ArrayAgg(
                this=exp.Distinct(expressions=[exp.IgnoreNulls(this=exp.column("x"))])
            )
        )
        self.assertEqual(
            py_gen.generate(ign_distinct_ign),
            "ARRAYAGG(DISTINCT((_v for _v in scope[None][x] if _v is not None)))",
        )

        # Guard malformed / nested empty Filter & IgnoreNulls (must compile as valid Python)
        self.assertEqual(py_gen.generate(exp.Filter()), "FILTER()")
        self.assertEqual(py_gen.generate(exp.IgnoreNulls()), "None")
        self.assertEqual(py_gen.generate(exp.IgnoreNulls(this=exp.IgnoreNulls())), "None")
        self.assertEqual(
            py_gen.generate(exp.IgnoreNulls(this=exp.Sum(this=exp.IgnoreNulls()))), "SUM()"
        )
        empty_dist_filter = exp.Filter(
            this=exp.Sum(this=exp.Distinct(expressions=[exp.IgnoreNulls()])),
            expression=exp.Where(this=exp.column("y") > 0),
        )
        self.assertEqual(
            py_gen.generate(empty_dist_filter),
            "SUM(DISTINCT(FILTERAGG(None, GT(scope[None][y], 0))))",
        )

    def test_duckdb_bitwise_agg_none_distinct_and_copy_false(self) -> None:
        # Empty BitwiseAndAgg/OrAgg/XorAgg must not raise AttributeError
        self.assertEqual(exp.BitwiseAndAgg().sql("duckdb"), "BIT_AND()")
        self.assertEqual(exp.BitwiseOrAgg().sql("duckdb"), "BIT_OR()")
        self.assertEqual(exp.BitwiseXorAgg().sql("duckdb"), "BIT_XOR()")

        # DISTINCT float/decimal/text must coerce INSIDE DISTINCT and execute in DuckDB 2.0.1
        self.duck.execute("CREATE TABLE bt (f FLOAT, d DECIMAL(5, 1), s VARCHAR)")
        self.duck.executemany(
            "INSERT INTO bt VALUES (?, ?, ?)",
            [(1.2, 1.0, "1"), (1.2, 1.0, "1"), (2.8, 4.0, "4")],
        )
        for sql, expected_out, expected_val in (
            (
                "SELECT BIT_OR(DISTINCT CAST(f AS FLOAT)) FROM bt",
                "SELECT BIT_OR(DISTINCT CAST(ROUND(CAST(f AS REAL)) AS INT)) FROM bt",
                [(3,)],
            ),
            (
                "SELECT BIT_OR(DISTINCT 1.5)",
                "SELECT BIT_OR(DISTINCT CAST(ROUND(1.5) AS INT))",
                [(2,)],
            ),
            (
                "SELECT BIT_OR(DISTINCT CAST(s AS VARCHAR)) FROM bt",
                "SELECT BIT_OR(DISTINCT CAST(CAST(s AS TEXT) AS INT)) FROM bt",
                [(5,)],
            ),
        ):
            out = sqlglot.transpile(sql, read="duckdb", write="duckdb")[0]
            with self.subTest(sql=sql, out=out):
                self.assertEqual(out, expected_out)
                self.assertEqual(self.duck.execute(out).fetchall(), expected_val)

        # copy=False must NOT attach _type onto live AST node
        expr = sqlglot.parse_one("SELECT BIT_OR(1.5)", read="duckdb")
        agg = expr.find(exp.BitwiseOrAgg)
        assert agg is not None
        lit = agg.this
        self.assertIsNone(lit.type)
        s1 = expr.sql("duckdb", copy=False)
        s2 = expr.sql("duckdb", copy=False)
        self.assertEqual(s1, s2)
        self.assertIsNone(lit.type)
        self.assertIs(lit.parent, agg)

    def test_dialect_six_copy_false_mutators(self) -> None:
        # 1. arrow_json_extract_sql (both JSON cast and wrapped path paren)
        je = exp.JSONExtract(
            this=exp.Literal.string('{"a": 1}'),
            expression=exp.Add(this=exp.column("a"), expression=exp.column("b")),
        )
        j = exp.select(je)
        j_this, j_expr = je.this, je.expression
        self.assertEqual(j.sql("postgres", copy=False), j.sql("postgres", copy=False))
        self.assertIs(je.this, j_this)
        self.assertIs(j_this.parent, je)
        self.assertIs(je.expression, j_expr)
        self.assertIs(j_expr.parent, je)

        # 2. no_ilike_sql
        il = sqlglot.parse_one("SELECT a ILIKE 'foo%' FROM t", read="postgres")
        il_node = il.find(exp.ILike)
        assert il_node is not None
        il_this, il_expr = il_node.this, il_node.expression
        self.assertEqual(il.sql("sqlite", copy=False), il.sql("sqlite", copy=False))
        self.assertIs(il_this.parent, il_node)
        self.assertIs(il_expr.parent, il_node)

        # 3. no_recursive_cte_sql
        rec = sqlglot.parse_one("WITH RECURSIVE c AS (SELECT 1) SELECT * FROM c", read="postgres")
        with_node = rec.find(exp.With)
        assert with_node is not None
        s1 = rec.sql("hive", copy=False)
        s2 = rec.sql("hive", copy=False)
        self.assertEqual(s1, s2)
        self.assertTrue(with_node.args.get("recursive"))

        # 4. ts_or_ds_add_cast (must NOT stack CAST on repeated copy=False calls!)
        ts = exp.TsOrDsAdd(
            this=exp.Literal.string("2024-01-01"),
            expression=exp.Literal.number(1),
            unit=exp.var("DAY"),
            return_type=exp.DataType.build("DATE"),
        )
        ts_this = ts.this
        ts_s1 = ts.sql("postgres", copy=False)
        ts_s2 = ts.sql("postgres", copy=False)
        self.assertEqual(ts_s1, ts_s2)
        self.assertIs(ts.this, ts_this)
        self.assertIs(ts_this.parent, ts)

        # 5. remove_ts_or_ds_to_date
        rm = exp.Day(this=exp.TsOrDsToDate(this=exp.column("ds")))
        rm_arg = rm.this
        rm_inner = rm_arg.this
        self.assertEqual(rm.sql("mysql", copy=False), rm.sql("mysql", copy=False))
        self.assertIs(rm.this, rm_arg)
        self.assertIs(rm_arg.parent, rm)
        self.assertIs(rm_inner.parent, rm_arg)

        # 6. merge_without_target_sql (both identifier normalization and qualifier stripping)
        mg = sqlglot.parse_one(
            "MERGE INTO MyTarget AS T USING src AS S ON T.id = S.id"
            " WHEN MATCHED THEN UPDATE SET T.val = S.val"
            " WHEN NOT MATCHED THEN INSERT (T.id, T.val) VALUES (S.id, S.val)",
            read="postgres",
        )
        upd = mg.find(exp.Update)
        assert upd is not None
        upd_eq = upd.find(exp.EQ)
        assert upd_eq is not None
        orig_lhs = upd_eq.this
        orig_target_name = mg.this.this.name
        m1 = mg.sql("postgres", copy=False)
        m2 = mg.sql("postgres", copy=False)
        self.assertEqual(m1, m2)
        self.assertEqual(mg.this.this.name, orig_target_name)
        self.assertEqual(orig_lhs.table, "T")
        self.assertIs(upd_eq.this, orig_lhs)

    def test_parser_bitwise_and_dpipe_newline_comments(self) -> None:
        cases = [
            ("SELECT a\n/* c_or */ | b FROM t", "postgres", "c_or"),
            ("SELECT a\n/* c_and */ & b FROM t", "postgres", "c_and"),
            ("SELECT a\n/* c_xor */ ^ b FROM t", "bigquery", "c_xor"),
            ("SELECT a\n/* c_xor_mysql */ ^ b FROM t", "mysql", "c_xor_mysql"),
            ("SELECT a\n/* c_hash */ # b FROM t", "postgres", "c_hash"),
            ("SELECT a\n/* c_cat */ || b FROM t", "postgres", "c_cat"),
            ("SELECT a /* inline_cat */ || b FROM t", "postgres", "inline_cat"),
            ("SELECT a /* inline_and */ & b FROM t", "postgres", "inline_and"),
        ]
        for sql, dialect, marker in cases:
            with self.subTest(sql=sql, dialect=dialect):
                out = sqlglot.parse_one(sql, read=dialect).sql(dialect)
                self.assertIn(marker, out)


if __name__ == "__main__":
    unittest.main()
