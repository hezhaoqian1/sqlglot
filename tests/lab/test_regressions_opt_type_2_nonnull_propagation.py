import sqlite3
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

    def test_retrospective_audit_r3_nonnull_soundness_and_meta_perf(self) -> None:
        # 1.2: NULL IS JSON returns NULL in Postgres 16+ / SQL:2016, never guaranteed non-NULL.
        for sql in (
            "SELECT (NULL IS JSON) OR NOT (NULL IS JSON)",
            "SELECT (NULL IS JSON) AND NOT (NULL IS JSON)",
        ):
            with self.subTest(is_json=sql):
                opt_sql = optimize(sqlglot.parse_one(sql, read="postgres"), dialect="postgres").sql(
                    "postgres"
                )
                self.assertIn("IS JSON", opt_sql)
        nonnull_json = annotate_types(
            sqlglot.parse_one("SELECT '{\"a\":1}' IS JSON", read="postgres"), dialect="postgres"
        )
        self.assertTrue(nonnull_json.selects[0].meta_get("nonnull"))

        # 1.4a: Semi-structured VARIANT / SUPER / DYNAMIC / JSON / JSONB must not propagate nonnull
        # through LIKE, logical connectors, arithmetic, unary ops, or absorb/eliminate (JSON null
        # behaves as SQL NULL, and ClickHouse Dynamic is inherently nullable).
        sf_schema = MappingSchema(
            {
                "t": {
                    "v": _nonnull_type("VARIANT", dialect="snowflake"),
                    "b": _nonnull_type("BOOLEAN", dialect="snowflake"),
                }
            },
            dialect="snowflake",
        )
        with self.subTest(sf_variant="base_column"):
            sf_ann = annotate_types(
                qualify(
                    sqlglot.parse_one("SELECT t.v FROM t", read="snowflake"),
                    schema=sf_schema,
                    dialect="snowflake",
                ),
                schema=sf_schema,
                dialect="snowflake",
            )
            self.assertIsNone(sf_ann.selects[0].meta_get("nonnull"))
        for sql in (
            "SELECT (t.v LIKE 'a%') OR NOT (t.v LIKE 'a%') FROM t",
            "SELECT t.v AND NOT t.v FROM t",
            "SELECT (-t.v = 1) OR NOT (-t.v = 1) FROM t",
        ):
            with self.subTest(sf_variant=sql):
                opt_sql = optimize(
                    sqlglot.parse_one(sql, read="snowflake"), schema=sf_schema, dialect="snowflake"
                ).sql("snowflake")
                self.assertNotIn("SELECT TRUE", opt_sql)
                self.assertNotIn("SELECT FALSE", opt_sql)
        for sql in (
            "SELECT (t.b AND t.v) OR (t.b AND NOT t.v) FROM t",
            "SELECT t.v AND (NOT t.v OR t.b) FROM t",
        ):
            with self.subTest(sf_variant_absorb_elim=sql):
                opt_sql = optimize(
                    sqlglot.parse_one(sql, read="snowflake"), schema=sf_schema, dialect="snowflake"
                ).sql("snowflake")
                self.assertIn("NOT", opt_sql)
                q_sf = qualify(
                    sqlglot.parse_one(sql, read="snowflake"), schema=sf_schema, dialect="snowflake"
                )
                simp_sf = simplify(
                    annotate_types(q_sf, schema=sf_schema, dialect="snowflake"), dialect="snowflake"
                ).sql("snowflake")
                self.assertIn("NOT", simp_sf)

        for semi_dialect, semi_type, bool_type in (
            ("redshift", "SUPER", "BOOLEAN"),
            ("clickhouse", "Dynamic", "Bool"),
        ):
            semi_schema = MappingSchema(
                {
                    "t": {
                        "v": _nonnull_type(semi_type, dialect=semi_dialect),
                        "b": _nonnull_type(bool_type, dialect=semi_dialect),
                    }
                },
                dialect=semi_dialect,
            )
            with self.subTest(semi_structured=semi_dialect):
                semi_ann = annotate_types(
                    qualify(
                        sqlglot.parse_one("SELECT t.v FROM t", read=semi_dialect),
                        schema=semi_schema,
                        dialect=semi_dialect,
                    ),
                    schema=semi_schema,
                    dialect=semi_dialect,
                )
                self.assertIsNone(semi_ann.selects[0].meta_get("nonnull"))
                semi_q = qualify(
                    sqlglot.parse_one(
                        "SELECT (t.b AND t.v) OR (t.b AND NOT t.v) FROM t", read=semi_dialect
                    ),
                    schema=semi_schema,
                    dialect=semi_dialect,
                )
                semi_simp = simplify(
                    annotate_types(semi_q, schema=semi_schema, dialect=semi_dialect),
                    dialect=semi_dialect,
                ).sql(semi_dialect)
                self.assertIn("NOT", semi_simp)

        pg_json_schema = MappingSchema(
            {
                "t": {
                    "j": _nonnull_type("JSON", dialect="postgres"),
                    "jb": _nonnull_type("JSONB", dialect="postgres"),
                }
            },
            dialect="postgres",
        )
        for col in ("j", "jb"):
            with self.subTest(pg_json=col):
                q = qualify(
                    sqlglot.parse_one(f"SELECT t.{col} = t.{col} FROM t", read="postgres"),
                    schema=pg_json_schema,
                    dialect="postgres",
                )
                ann = annotate_types(q, schema=pg_json_schema, dialect="postgres")
                self.assertIsNone(ann.selects[0].meta_get("nonnull"))

        # 1.4b: Spark / Hive default non-ANSI mode returns NULL on invalid text coercion
        # (numeric, temporal, boolean, logical ops) and DECIMAL overflow.
        for dialect in ("spark", "hive"):
            str_schema = MappingSchema(
                {
                    "t": {
                        "s": _nonnull_type("STRING", dialect=dialect),
                        "dec": _nonnull_type("DECIMAL(38, 0)", dialect=dialect),
                        "d": _nonnull_type("DATE", dialect=dialect),
                        "ts": _nonnull_type("TIMESTAMP", dialect=dialect),
                        "a": _nonnull_type("BOOLEAN", dialect=dialect),
                        "b": _nonnull_type("BOOLEAN", dialect=dialect),
                    }
                },
                dialect=dialect,
            )
            for sql in (
                "SELECT 'abc' = 1",
                "SELECT 'abc' + 1",
                "SELECT -'abc'",
                "SELECT NOT 'abc'",
                "SELECT 'abc' AND 'def'",
                "SELECT 'abc' OR 'def'",
                "SELECT t.s = 1 FROM t",
                "SELECT t.s = t.d FROM t",
                "SELECT t.s = t.ts FROM t",
                "SELECT t.s = t.b FROM t",
                "SELECT NOT t.s FROM t",
                "SELECT t.dec + t.dec FROM t",
            ):
                with self.subTest(non_ansi=dialect, sql=sql):
                    q = qualify(
                        sqlglot.parse_one(sql, read=dialect), schema=str_schema, dialect=dialect
                    )
                    ann = annotate_types(q, schema=str_schema, dialect=dialect)
                    self.assertIsNone(ann.selects[0].meta_get("nonnull"))
            with self.subTest(non_ansi=dialect, sql="XOR(STRING, STRING)"):
                xor_ann = annotate_types(
                    exp.select(exp.xor(exp.Literal.string("abc"), exp.Literal.string("def"))),
                    dialect=dialect,
                )
                self.assertIsNone(xor_ann.selects[0].meta_get("nonnull"))
            for sql in (
                "SELECT 'abc' AND NOT 'abc'",
                "SELECT 'abc' OR NOT 'abc'",
            ):
                with self.subTest(non_ansi_complement=dialect, sql=sql):
                    opt_sql = optimize(
                        sqlglot.parse_one(sql, read=dialect), schema=str_schema, dialect=dialect
                    ).sql(dialect)
                    self.assertIn("NOT", opt_sql)
            for sql in (
                "SELECT (t.s = t.d) OR NOT (t.s = t.d) FROM t",
                "SELECT (t.s = t.ts) OR NOT (t.s = t.ts) FROM t",
                "SELECT (t.s = t.b) OR NOT (t.s = t.b) FROM t",
                "SELECT (t.s = DATE '2024-01-01') AND (t.s = DATE '2024-01-02') FROM t",
            ):
                with self.subTest(non_ansi_cross_family=dialect, sql=sql):
                    opt_sql = optimize(
                        sqlglot.parse_one(sql, read=dialect), schema=str_schema, dialect=dialect
                    ).sql(dialect)
                    self.assertNotIn("TRUE", opt_sql)
                    self.assertNotIn("FALSE", opt_sql)
            for sql in (
                "SELECT (t.b AND 'abc') OR (t.b AND NOT 'abc') FROM t",
                "SELECT (t.b AND t.s) OR (t.b AND NOT t.s) FROM t",
                "SELECT t.s AND (NOT t.s OR t.b) FROM t",
            ):
                with self.subTest(non_ansi_absorb_elim=dialect, sql=sql):
                    opt_sql = optimize(
                        sqlglot.parse_one(sql, read=dialect), schema=str_schema, dialect=dialect
                    ).sql(dialect)
                    self.assertIn("NOT", opt_sql)
            with self.subTest(non_ansi_contradiction=dialect):
                q_c = qualify(
                    sqlglot.parse_one("SELECT (t.s = 1) AND (t.s = 2) FROM t", read=dialect),
                    schema=str_schema,
                    dialect=dialect,
                )
                ann_c = annotate_types(q_c, schema=str_schema, dialect=dialect)
                self.assertNotIn("FALSE", simplify(ann_c, dialect=dialect).sql(dialect))
            # Controls: same-family TEXT=TEXT and pure BOOLEAN remain nonnull-optimizable.
            with self.subTest(non_ansi_controls=dialect):
                opt_same_txt = optimize(
                    sqlglot.parse_one(
                        "SELECT (t.s LIKE 'ok') OR NOT (t.s LIKE 'ok') FROM t", read=dialect
                    ),
                    schema=str_schema,
                    dialect=dialect,
                ).sql(dialect)
                self.assertIn("TRUE", opt_same_txt)
                opt_txt_contra = optimize(
                    sqlglot.parse_one("SELECT (t.s = 'ok') AND (t.s <> 'ok') FROM t", read=dialect),
                    schema=str_schema,
                    dialect=dialect,
                ).sql(dialect)
                self.assertIn("FALSE", opt_txt_contra)
                opt_bool_elim = optimize(
                    sqlglot.parse_one(
                        "SELECT (t.a AND t.b) OR (t.a AND NOT t.b) FROM t", read=dialect
                    ),
                    schema=str_schema,
                    dialect=dialect,
                ).sql(dialect)
                self.assertNotIn("NOT", opt_bool_elim)

        # 1.5: Oracle empty string '' is NULL, never nonnull.
        ora_schema = MappingSchema(
            {"t": {"s": _nonnull_type("VARCHAR2(10)", dialect="oracle")}}, dialect="oracle"
        )
        with self.subTest(oracle="empty_string"):
            ora_empty = annotate_types(
                sqlglot.parse_one("SELECT '' FROM DUAL", read="oracle"), dialect="oracle"
            )
            self.assertIsNone(ora_empty.selects[0].meta_get("nonnull"))
            ora_like = optimize(
                sqlglot.parse_one(
                    "SELECT t.s FROM t WHERE (t.s LIKE '') OR NOT (t.s LIKE '')", read="oracle"
                ),
                schema=ora_schema,
                dialect="oracle",
            ).sql("oracle")
            self.assertIn("LIKE ''", ora_like)

        # 1.6a: Ungrouped aggregate on empty table emits NULL for non-aggregated NOT NULL columns
        # (live SQLite 3.53.1 verification).
        scon = sqlite3.connect(":memory:")
        try:
            scon.execute("CREATE TABLE t (a INT NOT NULL)")
            sq_schema = MappingSchema(
                {"t": {"a": _nonnull_type("INT", dialect="sqlite")}}, dialect="sqlite"
            )
            for sql in (
                "SELECT COUNT(*) AS cnt, (t.a = 1) AND (t.a = 2) AS res FROM t",
                "SELECT COUNT(*) AS cnt, (t.a = 1) OR NOT (t.a = 1) AS res FROM t",
                "SELECT COUNT(*) AS cnt, t.a IS NULL AS is_n FROM t",
                "SELECT COUNT(*) AS cnt FROM t HAVING (t.a = 1) AND (t.a = 2)",
            ):
                with self.subTest(sqlite_ungrouped_agg=sql):
                    expected = scon.execute(sql).fetchall()
                    q_sq = qualify(
                        sqlglot.parse_one(sql, read="sqlite"), schema=sq_schema, dialect="sqlite"
                    )
                    ann_sq = annotate_types(q_sq, schema=sq_schema, dialect="sqlite")
                    if len(ann_sq.selects) > 1:
                        self.assertIsNone(ann_sq.selects[1].find(exp.Column).meta_get("nonnull"))
                    opt_sql = optimize(
                        sqlglot.parse_one(sql, read="sqlite"), schema=sq_schema, dialect="sqlite"
                    ).sql("sqlite")
                    self.assertEqual(scon.execute(opt_sql).fetchall(), expected, opt_sql)
            # Column inside AggFunc remains nonnull-safe.
            with self.subTest(sqlite_inside_agg="SUM(t.a + 1)"):
                agg_inner = annotate_types(
                    qualify(
                        sqlglot.parse_one("SELECT SUM(t.a + 1) FROM t", read="sqlite"),
                        schema=sq_schema,
                        dialect="sqlite",
                    ),
                    schema=sq_schema,
                    dialect="sqlite",
                )
                add_node = agg_inner.find(exp.Add)
                assert add_node is not None
                self.assertTrue(add_node.meta_get("nonnull"))
        finally:
            scon.close()

        # 1.6b: Oracle (+) outer join marks make the marked table nullable.
        ora_join_schema = MappingSchema(
            {
                "t1": {"id": _nonnull_type("INT", dialect="oracle")},
                "t2": {
                    "id": _nonnull_type("INT", dialect="oracle"),
                    "b": _nonnull_type("INT", dialect="oracle"),
                },
            },
            dialect="oracle",
        )
        with self.subTest(oracle="join_mark_plus"):
            ora_plus = qualify(
                sqlglot.parse_one(
                    "SELECT (t2.b = 1) AND (t2.b = 2) FROM t1, t2 WHERE t1.id = t2.id(+)",
                    read="oracle",
                ),
                schema=ora_join_schema,
                dialect="oracle",
            )
            ora_plus_ann = annotate_types(ora_plus, schema=ora_join_schema, dialect="oracle")
            self.assertIsNone(ora_plus_ann.selects[0].meta_get("nonnull"))
            self.assertNotIn("FALSE", simplify(ora_plus_ann, dialect="oracle").sql("oracle"))
        with self.subTest(oracle="join_mark_plus_unqualified"):
            ora_unqual = annotate_types(
                sqlglot.parse_one(
                    "SELECT t1.id, t2.b FROM t1, t2 WHERE t1.id = b(+)",
                    read="oracle",
                ),
                schema=ora_join_schema,
                dialect="oracle",
            )
            self.assertIsNone(ora_unqual.selects[0].meta_get("nonnull"))
            self.assertIsNone(ora_unqual.selects[1].meta_get("nonnull"))

        # 2.1: Nullable columns/binary/unary nodes must NOT eagerly allocate empty `_meta = {}`.
        with self.subTest(perf="no_empty_meta_alloc"):
            nullable_schema = MappingSchema({"t": {"x": "INT", "y": "INT"}}, dialect="duckdb")
            q_meta = sqlglot.parse_one("SELECT t.x + t.y AS s, -t.x AS nx FROM t", read="duckdb")
            annotate_types(q_meta, schema=nullable_schema, dialect="duckdb")
            for col in q_meta.find_all(exp.Column):
                self.assertIsNone(col._meta)
            add_meta = q_meta.find(exp.Add)
            neg_meta = q_meta.find(exp.Neg)
            assert add_meta is not None and neg_meta is not None
            self.assertIsNone(add_meta._meta)
            self.assertIsNone(neg_meta._meta)


if __name__ == "__main__":
    unittest.main()
