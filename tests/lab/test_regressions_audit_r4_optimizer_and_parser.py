import unittest

import duckdb
import sqlglot
from sqlglot import exp
from sqlglot.dialects.bigquery import BigQuery
from sqlglot.optimizer import optimize
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.parser import Parser


class TestAuditR4OptimizerAndParser(unittest.TestCase):
    """TDD regressions for AUDIT-6 (T-SQL/Fabric default VARCHAR(30)), AUDIT-7 (DuckDB COALESCE DECIMAL+0), and AUDIT-8 (_FAST_LITERAL_BYPASSED_METHODS)."""

    def test_audit6_tsql_and_fabric_preserve_unparameterized_var_length_casts(self):
        long_str = "abcdefghijklmnopqrstuvwxyz1234567890"
        schema = {"t": {"v": "VARCHAR", "n": "NVARCHAR", "b": "VARBINARY"}}
        for dialect in ("tsql", "fabric"):
            for q, dtype in (
                (f"SELECT CAST('{long_str}' AS VARCHAR)", "VARCHAR"),
                ("SELECT CAST(t.v AS VARCHAR) FROM t", "VARCHAR"),
                ("SELECT CAST(t.n AS NVARCHAR) FROM t", "NVARCHAR"),
                ("SELECT CAST(t.b AS VARBINARY) FROM t", "VARBINARY"),
            ):
                with self.subTest(dialect=dialect, dtype=dtype, q=q):
                    opt = optimize(
                        sqlglot.parse_one(q, read=dialect), schema=schema, dialect=dialect
                    )
                    casts = list(opt.find_all(exp.Cast))
                    self.assertTrue(
                        any(c.to.this.name == dtype and not c.to.expressions for c in casts),
                        opt.sql(dialect),
                    )

            # Identical nested unparameterized CAST(... AS VARCHAR) still collapses to a single CAST
            nested = optimize(
                sqlglot.parse_one(
                    f"SELECT CAST(CAST('{long_str}' AS VARCHAR) AS VARCHAR)", read=dialect
                ),
                dialect=dialect,
            )
            self.assertEqual(len(list(nested.find_all(exp.Cast))), 1, nested.sql(dialect))

        # Non-T-SQL dialects still strip truly redundant unparameterized VARCHAR casts
        for dialect in ("postgres", "snowflake"):
            with self.subTest(control_dialect=dialect):
                opt = optimize(
                    sqlglot.parse_one("SELECT CAST('abc' AS VARCHAR)", read=dialect),
                    dialect=dialect,
                )
                self.assertEqual(len(list(opt.find_all(exp.Cast))), 0, opt.sql(dialect))

    def test_audit7_duckdb_coalesce_decimal_and_zero_preserves_narrowing_cast_live(self):
        con = duckdb.connect()
        for q in (
            "SELECT typeof(CAST(COALESCE(CAST(1.23 AS DECIMAL(4, 2)), 0) AS DECIMAL(4, 2)))",
            "SELECT typeof(CAST(CASE WHEN 1 = 0 THEN 0 ELSE CAST(1.23 AS DECIMAL(4, 2)) END AS DECIMAL(4, 2)))",
            "SELECT typeof(CAST(IF(1 = 0, 0, CAST(1.23 AS DECIMAL(4, 2))) AS DECIMAL(4, 2)))",
        ):
            with self.subTest(q=q):
                opt_sql = optimize(sqlglot.parse_one(q, read="duckdb"), dialect="duckdb").sql(
                    "duckdb"
                )
                self.assertEqual(con.execute(opt_sql).fetchall(), con.execute(q).fetchall())
                self.assertEqual(con.execute(opt_sql).fetchall(), [("DECIMAL(4,2)",)])

        # Snowflake ZEROIFNULL(x::DECIMAL(10, 2)) still retains DECIMAL(10, 2)
        sf = annotate_types(
            sqlglot.parse_one("SELECT ZEROIFNULL(t.x) FROM t", read="snowflake"),
            schema={"t": {"x": "DECIMAL(10, 2)"}},
            dialect="snowflake",
        )
        self.assertEqual(sf.expressions[0].type, exp.DataType.build("DECIMAL(10, 2)"))

    def test_audit8_fast_literal_bypassed_methods_cover_full_descent_chain(self):
        # All 4 previously-omitted bypassed descent methods must disable _ALLOW_FAST_LITERAL
        q = "SELECT 1, 2, 3 FROM t WHERE x IN (4, 5, 6)"
        toks = sqlglot.tokenize(q)
        for method_name in (
            "_parse_alias",
            "_parse_equality",
            "_parse_range",
            "_parse_type",
        ):
            with self.subTest(method=method_name):
                hits = 0

                def _make_override(name: str):
                    def _override(self, *args, **kwargs):
                        nonlocal hits
                        hits += 1
                        return getattr(Parser, name)(self, *args, **kwargs)

                    return _override

                sub_cls = type(
                    f"Custom_{method_name}_Parser",
                    (Parser,),
                    {method_name: _make_override(method_name)},
                )
                self.assertFalse(sub_cls._ALLOW_FAST_LITERAL)

                sub_cls().parse(toks, q)
                actual_hits = hits

                # Verify that fast-literal would indeed have skipped this override if enabled
                hits = 0
                sub_cls._ALLOW_FAST_LITERAL = True
                sub_cls._ALLOW_FAST_EXPR_CSV = True
                sub_cls._ALLOW_FAST_IN_CSV = True
                sub_cls().parse(toks, q)
                self.assertGreater(actual_hits, hits)

        # BigQuery only overrides _parse_column / _parse_column_ops (not bypassed on bare literals),
        # so BigQueryParser keeps _ALLOW_FAST_LITERAL=True.
        self.assertTrue(BigQuery.parser_class._ALLOW_FAST_LITERAL)


if __name__ == "__main__":
    unittest.main()
