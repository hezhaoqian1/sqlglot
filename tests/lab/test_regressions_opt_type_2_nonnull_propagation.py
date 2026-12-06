import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.optimizer import optimize
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.simplify import simplify
from sqlglot.schema import MappingSchema


def _nonnull_type(sql: str, dialect: str | None = None) -> exp.DataType:
    dtype = exp.DataType.build(sql, dialect=dialect)
    dtype.set("nullable", False)
    return dtype


class TestOptType2NonnullPropagation(unittest.TestCase):
    def setUp(self) -> None:
        self.con = duckdb.connect()
        self.con.execute(
            """
            CREATE TABLE t1 (
                id INT NOT NULL,
                k INT NOT NULL,
                v VARCHAR(10) NOT NULL,
                a INT[] NOT NULL
            );
            INSERT INTO t1 VALUES
                (1, 1, 'a', [10]),
                (2, 2, 'b', [20]);
            CREATE TABLE t2 (
                k INT NOT NULL,
                w INT NOT NULL
            );
            INSERT INTO t2 VALUES (1, 10);
            CREATE TABLE t3 (
                k INT NOT NULL,
                z INT NOT NULL
            );
            INSERT INTO t3 VALUES (1, 100);
            """
        )
        nn_int = _nonnull_type("INT")
        nn_arr = exp.DataType(this=exp.DType.ARRAY, expressions=[nn_int.copy()], nested=True)
        nn_arr.set("nullable", False)
        self.schema = MappingSchema(
            {
                "t1": {
                    "id": nn_int.copy(),
                    "k": nn_int.copy(),
                    "v": _nonnull_type("VARCHAR(10)"),
                    "a": nn_arr,
                },
                "t2": {"k": nn_int.copy(), "w": nn_int.copy()},
                "t3": {"k": nn_int.copy(), "z": nn_int.copy()},
            },
            dialect="duckdb",
        )

    def tearDown(self) -> None:
        self.con.close()

    def _assert_duckdb_matches(self, sql: str, *, constant_propagation: bool = False) -> str:
        expected = self.con.execute(sql).fetchall()
        tree = sqlglot.parse_one(sql, read="duckdb")
        if constant_propagation:
            optimized = optimize(tree, schema=self.schema, dialect="duckdb")
            optimized = simplify(optimized, dialect="duckdb", constant_propagation=True)
        else:
            optimized = optimize(tree, schema=self.schema, dialect="duckdb")
        opt_sql = optimized.sql("duckdb")
        actual = self.con.execute(opt_sql).fetchall()
        self.assertEqual(actual, expected, f"SQL: {sql}\nOPT: {opt_sql}")
        return opt_sql

    def test_outer_joins_do_not_propagate_nonnull(self) -> None:
        cases = [
            "SELECT t1.id, t2.w = 1 AND t2.w > 2 FROM t1 LEFT JOIN t2 ON t1.k = t2.k ORDER BY t1.id",
            "WITH v AS (SELECT t1.id, t2.w FROM t1 LEFT JOIN t2 ON t1.k = t2.k) SELECT id, w = 1 AND w > 2 FROM v ORDER BY id",
            "WITH v AS MATERIALIZED (SELECT t1.id, t2.w FROM t1 LEFT JOIN t2 ON t1.k = t2.k) SELECT id, w = 1 AND w > 2 FROM v ORDER BY id",
            "WITH c AS MATERIALIZED (SELECT 1 AS one) SELECT t1.id, c.one = 1 AND c.one > 2 FROM t1 LEFT JOIN c ON FALSE ORDER BY t1.id",
            "SELECT t1.id, t2.w = 1 AND t2.w > 2 FROM t2 RIGHT JOIN t1 ON t1.k = t2.k ORDER BY t1.id",
            "SELECT t1.id, t2.w = 1 AND t2.w > 2, t1.k = 1 AND t1.k > 2 FROM t1 FULL JOIN t2 ON t1.k = t2.k ORDER BY t1.id NULLS LAST",
            "SELECT t1.id, t2.w = 1 AND t2.w > 2 FROM t1 POSITIONAL JOIN t2 ORDER BY t1.id",
            "SELECT t1.id, t2.w = 1 AND t2.w > 2 FROM t1 ASOF LEFT JOIN t2 ON t1.k <= t2.k ORDER BY t1.id",
            "SELECT t1.id, t2.w = 1 AND t2.w > 2, t3.z = 1 AND t3.z > 2 FROM t1 LEFT JOIN (t2 INNER JOIN t3 ON t2.k = t3.k) ON t1.k = t2.k ORDER BY t1.id",
            "SELECT t1.id, t2.w = 1 AND t2.w > 2 FROM (t1 LEFT JOIN t2 ON t1.k = t2.k) INNER JOIN t1 AS t1b ON t1.id = t1b.id ORDER BY t1.id",
            "SELECT t1.id, (t2.w = 1) AND NOT (t2.w = 1) FROM t1 LEFT JOIN t2 ON t1.k = t2.k ORDER BY t1.id",
            "SELECT t1.id, d.flag FROM t1 LEFT JOIN t2 ON t1.k = t2.k CROSS JOIN LATERAL (SELECT t2.w = 1 AND t2.w > 2 AS flag) AS d ORDER BY t1.id",
            "SELECT t1.id, d.w = 1 AND d.w > 2 FROM t1 LEFT JOIN LATERAL (SELECT t2.w FROM t2 WHERE t2.k = t1.k) AS d ON TRUE ORDER BY t1.id",
            "SELECT t1.id, t2.w = 1 AND t2.w > 2 FROM t1 LEFT JOIN UNNEST([1]) AS m(z) INNER JOIN t2 ON m.z = t2.k ON t1.k = m.z ORDER BY t1.id",
            "SELECT t1.id, (SELECT t2.w = 1 AND t2.w > 2) FROM t1 LEFT JOIN t2 ON t1.k = t2.k ORDER BY t1.id",
            "SELECT t1.id, t2.w = 1 AND t2.w > 2 FROM UNNEST([1, 2]) AS m(z) INNER JOIN t1 ON m.z = t1.k LEFT JOIN t2 ON t1.k = t2.k ORDER BY t1.id",
            "SELECT t1.id, t2.w = 1 AND t2.w > 2 FROM ((t2 INNER JOIN t3 ON t2.k = t3.k) RIGHT JOIN t1 ON t1.k = t2.k) ORDER BY t1.id",
            "SELECT t1.id, t2.w = 1 AND t2.w > 2 FROM t1 LEFT JOIN ((t2 INNER JOIN t3 ON t2.k = t3.k)) ON t1.k = t2.k ORDER BY t1.id",
            "SELECT t1.id, d.flag FROM t1 LEFT JOIN t2 ON t1.k = t2.k CROSS JOIN (SELECT d2.flag FROM (SELECT t2.w = 1 AND t2.w > 2 AS flag) AS d2 CROSS JOIN t2 LIMIT 10) AS d ORDER BY t1.id",
            "SELECT t1.id, (SELECT t2.k = 1 AND t2.k > 2 FROM t1 SEMI JOIN t3 AS t2 ON t1.k = t2.k LIMIT 1) FROM t1 LEFT JOIN t2 ON t1.k = t2.k ORDER BY t1.id",
            "SELECT t1.id, (SELECT (SELECT t2.k = 1 AND t2.k > 2) FROM t1 ANTI JOIN t3 AS t2 ON t1.k = t2.k LIMIT 1) FROM t1 LEFT JOIN t2 ON t1.k = t2.k ORDER BY t1.id",
        ]
        for sql in cases:
            with self.subTest(sql=sql):
                self._assert_duckdb_matches(sql)

        # SEMI / ANTI JOIN in an inner scope must not shadow an outer nullable LEFT JOIN table
        # for columns outside that join's ON clause (even without eliminate_subqueries renaming).
        for sql in (
            "SELECT t1.id, (SELECT t2.k = 1 AND t2.k > 2 FROM t1 SEMI JOIN t3 AS t2 ON t1.k = t2.k LIMIT 1) FROM t1 LEFT JOIN t2 ON t1.k = t2.k ORDER BY t1.id",
            "SELECT t1.id, (SELECT (SELECT t2.k = 1 AND t2.k > 2) FROM t1 ANTI JOIN t3 AS t2 ON t1.k = t2.k LIMIT 1) FROM t1 LEFT JOIN t2 ON t1.k = t2.k ORDER BY t1.id",
        ):
            with self.subTest(semi_anti_pipeline=sql):
                expected = self.con.execute(sql).fetchall()
                q = qualify(
                    sqlglot.parse_one(sql, read="duckdb"), schema=self.schema, dialect="duckdb"
                )
                ann = annotate_types(q, schema=self.schema, dialect="duckdb")
                simp_sql = simplify(ann, dialect="duckdb").sql("duckdb")
                self.assertEqual(self.con.execute(simp_sql).fetchall(), expected, simp_sql)

    def test_outer_join_constant_propagation_preserves_null(self) -> None:
        cases = [
            "SELECT t1.id, t2.w = 1 AND t2.w = 2 FROM t1 LEFT JOIN t2 ON t1.k = t2.k ORDER BY t1.id",
            "SELECT t1.id, t2.w = 1 AND t2.w + 1 = 0 FROM t1 LEFT JOIN t2 ON t1.k = t2.k ORDER BY t1.id",
        ]
        for sql in cases:
            with self.subTest(sql=sql):
                self._assert_duckdb_matches(sql, constant_propagation=True)

    def test_grouping_sets_rollup_cube_do_not_propagate_nonnull(self) -> None:
        cases = [
            "SELECT k, k = 1 AND k > 2 FROM t1 GROUP BY ROLLUP (k) ORDER BY k NULLS LAST",
            "WITH v AS (SELECT k FROM t1 GROUP BY ROLLUP (k)) SELECT k, k = 1 AND k > 2 FROM v ORDER BY k NULLS LAST",
            "SELECT k, k = 1 AND k > 2 FROM t1 GROUP BY CUBE (k) ORDER BY k NULLS LAST",
            "SELECT k, k = 1 AND k > 2 FROM t1 GROUP BY GROUPING SETS ((k), ()) ORDER BY k NULLS LAST",
            "SELECT id, k, k = 1 AND k > 2 FROM t1 GROUP BY id, ROLLUP (k) ORDER BY id, k NULLS LAST",
        ]
        for sql in cases:
            with self.subTest(sql=sql):
                self._assert_duckdb_matches(sql)

    def test_derived_nullable_outputs_do_not_leak_nonnull(self) -> None:
        cases = [
            "WITH v AS (SELECT k FROM t1 UNION ALL SELECT NULL AS k) SELECT k, k = 1 AND k > 2 FROM v ORDER BY k NULLS LAST",
            "WITH v AS (SELECT (SELECT k FROM t1 WHERE FALSE) AS s) SELECT s = 1 AND s > 2 FROM v",
            "WITH v AS MATERIALIZED (SELECT MAX(v) AS m FROM t1 WHERE FALSE) SELECT m = 'a' AND m > 'b' FROM v",
            "WITH v AS MATERIALIZED (SELECT id, CASE WHEN id = 1 THEN v END AS c FROM t1) SELECT id, c = 'a' AND c > 'b' FROM v ORDER BY id",
            "WITH v AS MATERIALIZED (SELECT id, a[99] AS elem FROM t1) SELECT id, elem = 1 AND elem > 2 FROM v ORDER BY id",
            "WITH v AS (SELECT PERCENTILE_DISC(0.5) WITHIN GROUP (ORDER BY id) AS m FROM t1 WHERE FALSE) SELECT m = 1 AND m > 2 FROM v",
            "WITH v AS (SELECT id, UNNEST(CASE WHEN id = 1 THEN a ELSE [NULL] END) AS u FROM t1) SELECT id, u = 1 AND u > 2 FROM v ORDER BY id",
            "WITH v AS (SELECT id, k FROM t1 UNION ALL BY NAME SELECT k, w FROM t2) SELECT id, w = 1 AND w > 2 FROM v ORDER BY id NULLS LAST",
            "WITH RECURSIVE r AS (SELECT 1 AS n, k FROM t1 WHERE id = 1 UNION ALL SELECT n + 1, NULL FROM r WHERE n < 2) SELECT n, k = 1 AND k > 2 FROM r ORDER BY n",
        ]
        for sql in cases:
            with self.subTest(sql=sql):
                self._assert_duckdb_matches(sql)

    def test_div_mod_and_partial_binary_ops_not_nonnull(self) -> None:
        for sql in (
            "SELECT (1 // 0 = 1) AND (1 // 0 > 2)",
            "SELECT (1 % 0 = 1) AND (1 % 0 > 2)",
        ):
            with self.subTest(sql=sql):
                opt_sql = optimize(sqlglot.parse_one(sql, read="duckdb"), dialect="duckdb").sql(
                    "duckdb"
                )
                with self.assertRaises(duckdb.InvalidInputException):
                    self.con.execute(opt_sql).fetchall()

        for sql, read in (
            ("SELECT 1 // 2", "duckdb"),
            ("SELECT 1 % 2", None),
            ("SELECT 1 / 2", None),
            ("SELECT CORR(1, 1)", None),
            ("""SELECT '{"a": 1}' ->> '$.missing'""", None),
            ("SELECT ARRAY_POSITION([1, 2], 99)", None),
            ("SELECT 'a' LIKE 'a%' ESCAPE '\\\\'", None),
            ("SELECT REGEXP_MATCHES('abc', 'a', NULL)", "duckdb"),
            ("SELECT REGEXP_FULL_MATCH('abc', 'a', NULL)", "duckdb"),
        ):
            with self.subTest(expr=sql):
                annotated = annotate_types(sqlglot.parse_one(sql, read=read), dialect=read)
                self.assertIsNone(annotated.selects[0].meta_get("nonnull"))

        for sql in (
            "SELECT REGEXP_MATCHES('abc', 'a', NULL) AND NOT REGEXP_MATCHES('abc', 'a', NULL)",
            "SELECT REGEXP_FULL_MATCH('abc', 'a', NULL) AND NOT REGEXP_FULL_MATCH('abc', 'a', NULL)",
        ):
            with self.subTest(duckdb_regexp=sql):
                opt_sql = optimize(sqlglot.parse_one(sql, read="duckdb"), dialect="duckdb").sql(
                    "duckdb"
                )
                with self.assertRaises(duckdb.InvalidInputException):
                    self.con.execute(opt_sql).fetchall()

        # Also verify nullable column flag from LEFT JOIN is not folded to FALSE.
        opt_flag = optimize(
            sqlglot.parse_one(
                "SELECT t1.id, REGEXP_MATCHES('abc', 'a', CAST(t2.w AS VARCHAR)) "
                "AND NOT REGEXP_MATCHES('abc', 'a', CAST(t2.w AS VARCHAR)) "
                "FROM t1 LEFT JOIN t2 ON t1.k = t2.k",
                read="duckdb",
            ),
            schema=self.schema,
            dialect="duckdb",
        ).sql("duckdb")
        self.assertNotIn("FALSE AS", opt_flag)

    def test_outer_apply_paste_join_lateral_view_outer_with_totals(self) -> None:
        tsql_schema = MappingSchema(
            {"t1": {"k": _nonnull_type("INT")}},
            dialect="tsql",
        )
        q_outer = qualify(
            sqlglot.parse_one(
                "SELECT d.k FROM t1 OUTER APPLY (SELECT t1.k AS k) AS d", read="tsql"
            ),
            schema=tsql_schema,
            dialect="tsql",
        )
        self.assertIsNone(
            annotate_types(q_outer, schema=tsql_schema, dialect="tsql")
            .selects[0]
            .meta_get("nonnull")
        )

        ch_schema = MappingSchema(
            {"t1": {"k": "Int32"}, "t2": {"w": "Int32"}},
            dialect="clickhouse",
        )
        q_paste = qualify(
            sqlglot.parse_one("SELECT t1.k, t2.w FROM t1 PASTE JOIN t2", read="clickhouse"),
            schema=ch_schema,
            dialect="clickhouse",
        )
        ann_paste = annotate_types(q_paste, schema=ch_schema, dialect="clickhouse")
        self.assertIsNone(ann_paste.selects[0].meta_get("nonnull"))
        self.assertIsNone(ann_paste.selects[1].meta_get("nonnull"))
        # ClickHouse DataType output remains Int32 (nullable=False not stripped from dtype itself).
        self.assertEqual(ann_paste.selects[0].type.sql("clickhouse"), "Int32")

        q_totals = qualify(
            sqlglot.parse_one("SELECT t1.k FROM t1 GROUP BY t1.k WITH TOTALS", read="clickhouse"),
            schema=ch_schema,
            dialect="clickhouse",
        )
        self.assertIsNone(
            annotate_types(q_totals, schema=ch_schema, dialect="clickhouse")
            .selects[0]
            .meta_get("nonnull")
        )

        q_plain = qualify(
            sqlglot.parse_one("SELECT t1.k FROM t1 LEFT JOIN t2 ON t1.k = t2.w", read="clickhouse"),
            schema=ch_schema,
            dialect="clickhouse",
        )
        ann_plain = annotate_types(q_plain, schema=ch_schema, dialect="clickhouse")
        self.assertIs(ann_plain.selects[0].meta_get("nonnull"), True)

        q_final = qualify(
            sqlglot.parse_one(
                "SELECT t2.w FROM t1 LEFT JOIN t2 AS t2 FINAL ON t1.k = t2.w", read="clickhouse"
            ),
            schema=ch_schema,
            dialect="clickhouse",
        )
        self.assertIsNone(
            annotate_types(q_final, schema=ch_schema, dialect="clickhouse")
            .selects[0]
            .meta_get("nonnull")
        )

        q_fill_wrap = qualify(
            sqlglot.parse_one(
                "SELECT s.k FROM ((SELECT t1.k FROM t1) ORDER BY k WITH FILL) AS s",
                read="clickhouse",
            ),
            schema=ch_schema,
            dialect="clickhouse",
        )
        self.assertIsNone(
            annotate_types(q_fill_wrap, schema=ch_schema, dialect="clickhouse")
            .selects[0]
            .meta_get("nonnull")
        )

        sf_schema = MappingSchema(
            {
                "t1": {"k": _nonnull_type("INT"), "arr": _nonnull_type("ARRAY")},
                "t2": {"k": _nonnull_type("INT"), "w": _nonnull_type("INT")},
            },
            dialect="snowflake",
        )
        q_asof = qualify(
            sqlglot.parse_one(
                "SELECT t2.w FROM t1 ASOF JOIN t2 MATCH_CONDITION (t1.k >= t2.k)",
                read="snowflake",
            ),
            schema=sf_schema,
            dialect="snowflake",
        )
        self.assertIsNone(
            annotate_types(q_asof, schema=sf_schema, dialect="snowflake")
            .selects[0]
            .meta_get("nonnull")
        )
        q_sf_arr = qualify(
            sqlglot.parse_one("SELECT t1.arr = t1.arr FROM t1", read="snowflake"),
            schema=sf_schema,
            dialect="snowflake",
        )
        self.assertIsNone(
            annotate_types(q_sf_arr, schema=sf_schema, dialect="snowflake")
            .selects[0]
            .meta_get("nonnull")
        )

        # Semi-structured / composite / unknown types may yield NULL on comparison even when NOT NULL.
        semi_cases = [
            (
                "snowflake",
                _nonnull_type("VARIANT", "snowflake"),
                "SELECT t1.c = 1 AND t1.c > 2 FROM t1",
            ),
            (
                "redshift",
                _nonnull_type("SUPER", "redshift"),
                "SELECT t1.c = 1 AND t1.c > 2 FROM t1",
            ),
            (
                "clickhouse",
                exp.DataType.build("Dynamic", dialect="clickhouse"),
                "SELECT t1.c = 1 AND t1.c > 2 FROM t1",
            ),
            (
                "postgres",
                exp.DataType(
                    this=exp.DType.USERDEFINED, expressions=[exp.Var(this="pair")], nullable=False
                ),
                "SELECT t1.c = t1.c FROM t1",
            ),
            ("duckdb", _nonnull_type("UNKNOWN"), "SELECT t1.c = 1 FROM t1"),
        ]
        for dialect_name, col_type, sql in semi_cases:
            with self.subTest(semi_type=dialect_name):
                semi_schema = MappingSchema({"t1": {"c": col_type}}, dialect=dialect_name)
                q_semi = qualify(
                    sqlglot.parse_one(sql, read=dialect_name),
                    schema=semi_schema,
                    dialect=dialect_name,
                )
                self.assertIsNone(
                    annotate_types(q_semi, schema=semi_schema, dialect=dialect_name)
                    .selects[0]
                    .meta_get("nonnull")
                )

        # Case-folded duplicate output names must not propagate nonnull if another match is nullable.
        q_ci_dup = sqlglot.parse_one("SELECT c.x FROM (SELECT NULL AS X, 1 AS x) AS c")
        self.assertIsNone(annotate_types(q_ci_dup).selects[0].meta_get("nonnull"))

        spark_schema = MappingSchema(
            {
                "t1": {
                    "a": exp.DataType(
                        this=exp.DType.ARRAY,
                        expressions=[_nonnull_type("INT")],
                        nested=True,
                    )
                }
            },
            dialect="spark",
        )
        q_lv = sqlglot.parse_one(
            "SELECT lv.x FROM t1 LATERAL VIEW OUTER EXPLODE(t1.a) lv AS x", read="spark"
        )
        self.assertIsNone(
            annotate_types(q_lv, schema=spark_schema, dialect="spark")
            .selects[0]
            .meta_get("nonnull")
        )

    def test_safe_nonnull_preserved_and_stale_nonnull_cleared(self) -> None:
        # Preserved for non-nullable inner/LHS base columns and passthrough CTEs.
        opt_lhs = self._assert_duckdb_matches(
            "SELECT t1.id = 1 AND t1.id > 2 FROM t1 LEFT JOIN t2 ON t1.k = t2.k ORDER BY t1.id"
        )
        self.assertIn("FALSE", opt_lhs)

        opt_cte = self._assert_duckdb_matches(
            "WITH v AS MATERIALIZED (SELECT id FROM t1) SELECT id = 1 AND id > 2 FROM v ORDER BY id"
        )
        self.assertIn("FALSE", opt_cte)

        # Nested composite type comparisons must not be tagged nonnull (elements may be NULL).
        q_arr = qualify(
            sqlglot.parse_one("SELECT t1.a = t1.a FROM t1", read="duckdb"),
            schema=self.schema,
            dialect="duckdb",
        )
        self.assertIsNone(
            annotate_types(q_arr, schema=self.schema, dialect="duckdb")
            .selects[0]
            .meta_get("nonnull")
        )

        # Stale meta["nonnull"] = True on re-annotation after moving a table to LEFT JOIN RHS.
        q_re = qualify(
            sqlglot.parse_one(
                "SELECT t2.w, t2.w = 1 FROM t1 LEFT JOIN t2 ON t1.k = t2.k", read="duckdb"
            ),
            schema=self.schema,
            dialect="duckdb",
        )
        for node in q_re.find_all(exp.Column, exp.EQ, exp.Alias):
            node.meta["nonnull"] = True
        re_ann = annotate_types(q_re, schema=self.schema, dialect="duckdb")
        self.assertIsNone(re_ann.selects[0].meta_get("nonnull"))
        self.assertIsNone(re_ann.selects[1].meta_get("nonnull"))


if __name__ == "__main__":
    unittest.main()
