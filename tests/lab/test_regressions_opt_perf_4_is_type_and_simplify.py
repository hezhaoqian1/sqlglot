from __future__ import annotations

import typing as t
import unittest

import sqlglot
from sqlglot import Dialect, exp
from sqlglot.expressions.datatypes import (
    DType,
    DataType,
    IntervalSpan,
    ObjectIdentifier,
    PseudoType,
)
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.optimizer.simplify import Gen, Simplifier, _comparable_datetimes, gen, simplify


def _reference_is_type(
    self: DataType, *dtypes: exp.DATA_TYPE, check_nullable: bool = False
) -> bool:
    self_is_nullable: bool | None = self.args.get("nullable")
    for dtype in dtypes:
        other_type = DataType.build(dtype, copy=False, udt=True)
        other_is_nullable: bool | None = other_type.args.get("nullable")
        if (
            other_type.expressions
            or (check_nullable and (self_is_nullable or other_is_nullable))
            or self.this == DType.USERDEFINED
            or other_type.this == DType.USERDEFINED
        ):
            matches = self == other_type
        else:
            matches = self.this == other_type.this
        if matches:
            return True
    return False


class TestOptPerf4IsTypeAndSimplify(unittest.TestCase):
    def test_datatype_is_type_exhaustive_parity(self) -> None:
        left_types: list[DataType] = [
            DataType(this=DType.INT),
            DataType(this=DType.INT, nullable=True),
            DataType(this=DType.INT, nullable=False),
            DataType(this=DType.BIGINT),
            DataType.build("DECIMAL(10, 2)"),
            DataType.build("DECIMAL(10, 3)"),
            DataType.build("ARRAY<INT>"),
            DataType.build("ARRAY<FLOAT>"),
            DataType.build("VARCHAR(50)"),
            DataType(this=DType.DATE),
            DataType(this=DType.TIMESTAMP),
            DataType(this=DType.USERDEFINED),
            DataType(this=DType.USERDEFINED, kind="my_udt"),
            DataType(this=DType.USERDEFINED, kind="other_udt"),
            PseudoType(this="anyelement"),
            PseudoType(this=DType.INT),
            PseudoType(this=DType.INT, nullable=True),
            PseudoType(this=DType.USERDEFINED),
            ObjectIdentifier(this="regclass"),
            IntervalSpan(this=exp.Var(this="YEAR"), expression=exp.Var(this="MONTH")),
            DataType(
                this=exp.Interval(
                    unit=IntervalSpan(this=exp.Var(this="YEAR"), expression=exp.Var(this="MONTH"))
                )
            ),
        ]

        right_candidates: list[exp.DATA_TYPE] = [
            DType.INT,
            DType.BIGINT,
            DType.DECIMAL,
            DType.ARRAY,
            DType.VARCHAR,
            DType.DATE,
            DType.TIMESTAMP,
            DType.USERDEFINED,
            DType.UNKNOWN,
            DataType(this=DType.INT),
            DataType(this=DType.INT, nullable=True),
            DataType(this=DType.INT, nullable=False),
            DataType.build("DECIMAL(10, 2)"),
            DataType.build("ARRAY<INT>"),
            DataType(this=DType.USERDEFINED),
            DataType(this=DType.USERDEFINED, kind="my_udt"),
            PseudoType(this="anyelement"),
            PseudoType(this=DType.INT),
            ObjectIdentifier(this="regclass"),
            IntervalSpan(this=exp.Var(this="YEAR"), expression=exp.Var(this="MONTH")),
            "INT",
            "INTEGER",
            "DECIMAL(10, 2)",
            "ARRAY<INT>",
            "VARCHAR",
            "UNKNOWN",
            "my_udt",
            exp.to_identifier("my_udt"),
        ]

        for left in left_types:
            for check_nullable in (False, True):
                for right in right_candidates:
                    with self.subTest(left=repr(left), right=repr(right), cn=check_nullable):
                        self.assertEqual(
                            left.is_type(right, check_nullable=check_nullable),
                            _reference_is_type(left, right, check_nullable=check_nullable),
                        )

                # Multi-arg group checks
                for group in (
                    tuple(DataType.TEMPORAL_TYPES),
                    tuple(DataType.INTEGER_TYPES),
                    tuple(DataType.FLOAT_TYPES),
                    tuple(DataType.TEXT_TYPES),
                    (DType.USERDEFINED, DType.INT),
                ):
                    with self.subTest(left=repr(left), group_len=len(group), cn=check_nullable):
                        self.assertEqual(
                            left.is_type(*group, check_nullable=check_nullable),
                            _reference_is_type(left, *group, check_nullable=check_nullable),
                        )

        # Explicit sanity assertions on key semantics
        self.assertTrue(DataType(this=DType.USERDEFINED).is_type(DType.USERDEFINED))
        self.assertFalse(DataType(this=DType.USERDEFINED, kind="my_udt").is_type(DType.USERDEFINED))
        self.assertTrue(DataType(this=DType.USERDEFINED, kind="my_udt").is_type("my_udt"))
        self.assertFalse(
            DataType(this=DType.INT, nullable=True).is_type(DType.INT, check_nullable=True)
        )
        self.assertTrue(
            DataType(this=DType.INT, nullable=True).is_type(DType.INT, check_nullable=False)
        )
        self.assertTrue(
            DataType(this=DType.INT, nullable=False).is_type(DType.INT, check_nullable=True)
        )
        self.assertTrue(DataType.build("DECIMAL(10, 2)").is_type(DType.DECIMAL))
        self.assertFalse(DataType.build("DECIMAL(10, 2)").is_type("DECIMAL(10, 3)"))

        # Short-circuit & invalid-arg error ordering parity
        int_dt = DataType(this=DType.INT)
        self.assertTrue(int_dt.is_type(DType.INT, t.cast(t.Any, 123)))
        with self.assertRaises(ValueError):
            int_dt.is_type(t.cast(t.Any, 123), DType.INT)

    def test_nondeterministic_preserved_in_simplify_and_direct_calls(self) -> None:
        # Built-in NONDETERMINISTIC_FUNCTIONS preserved through full simplify()
        self.assertEqual(
            simplify(sqlglot.parse_one("RAND() = 1 AND RAND() = 1")).sql(),
            "RAND() = 1 AND RAND() = 1",
        )
        self.assertEqual(
            simplify(sqlglot.parse_one("RANDN() = 1 AND RANDN() = 1")).sql(),
            "RANDN() = 1 AND RANDN() = 1",
        )
        self.assertEqual(
            simplify(sqlglot.parse_one("UUID() = x AND UUID() = x")).sql(),
            "x = UUID() AND x = UUID()",
        )

        # Custom Simplifier subclass extending NONDETERMINISTIC with CurrentTimestamp
        class CustomNondetSimplifier(Simplifier):
            NONDETERMINISTIC = (*Simplifier.NONDETERMINISTIC, exp.CurrentTimestamp)

        custom = CustomNondetSimplifier()
        self.assertEqual(
            custom.simplify(
                sqlglot.parse_one("CURRENT_TIMESTAMP = x AND CURRENT_TIMESTAMP = x")
            ).sql(),
            "x = CURRENT_TIMESTAMP() AND x = CURRENT_TIMESTAMP()",
        )
        self.assertEqual(
            custom.uniq_sort(
                sqlglot.parse_one("CURRENT_TIMESTAMP = x AND CURRENT_TIMESTAMP = x")
            ).sql(),
            "CURRENT_TIMESTAMP() = x AND CURRENT_TIMESTAMP() = x",
        )

        # Direct calls outside simplify() must keep _has_nondet=True and preserve nondet nodes
        direct = Simplifier()
        self.assertTrue(direct._has_nondet)

        self.assertEqual(
            direct.uniq_sort(sqlglot.parse_one("RAND() = 1 AND RAND() = 1")).sql(),
            "RAND() = 1 AND RAND() = 1",
        )

        absorb_expr = sqlglot.parse_one("RAND() = 1 AND (RAND() = 1 OR b = 2)")
        self.assertEqual(
            direct.absorb_and_eliminate(absorb_expr).sql(),
            "RAND() = 1 AND (RAND() = 1 OR b = 2)",
        )

        comp_expr = sqlglot.parse_one("RAND() = 1 AND NOT RAND() = 1")
        comp_expr.meta["nonnull"] = True
        self.assertEqual(
            direct.remove_complements(comp_expr).sql(),
            "RAND() = 1 AND NOT RAND() = 1",
        )

        between_expr = sqlglot.parse_one("RAND() BETWEEN 1 AND 2")
        self.assertEqual(direct.rewrite_between(between_expr).sql(), "RAND() BETWEEN 1 AND 2")

        # Mixed nondet + det collision with identical gen() text in uniq_sort
        rand_node = exp.Rand()
        anon1 = exp.Anonymous(this="RAND")
        anon2 = exp.Anonymous(this="RAND")
        self.assertEqual(gen(rand_node), gen(anon1))

        # (Rand, Anon1, Anon2) -> keeps Rand and deduplicates Anon1/Anon2 to [Rand, Anon2]
        mixed1 = exp.and_(rand_node.copy(), anon1.copy(), anon2.copy(), copy=False)
        res1 = direct.uniq_sort(mixed1)
        self.assertEqual(len(list(res1.flatten())), 2)
        self.assertIsNotNone(res1.find(exp.Rand))
        self.assertIsNotNone(res1.find(exp.Anonymous))

        # (Anon1, Rand, Anon2) -> deduplicates Anon1/Anon2 and keeps Rand
        mixed2 = exp.and_(anon1.copy(), rand_node.copy(), anon2.copy(), copy=False)
        res2 = direct.uniq_sort(mixed2)
        self.assertEqual(len(list(res2.flatten())), 2)
        self.assertIsNotNone(res2.find(exp.Rand))
        self.assertIsNotNone(res2.find(exp.Anonymous))

        # (Rand1, Rand2, Anon1) -> keeps both Rands AND Anon1
        mixed3 = exp.and_(rand_node.copy(), rand_node.copy(), anon1.copy(), copy=False)
        res3 = direct.uniq_sort(mixed3)
        self.assertEqual(len(list(res3.flatten())), 3)

    def test_nested_subquery_reentrant_and_exception_recovery_in_simplifier(self) -> None:
        # Outer has RAND(), inner subquery does not: inner still simplifies while outer keeps RAND()
        q = sqlglot.parse_one(
            "SELECT * FROM (SELECT a FROM t WHERE a = 1 AND a = 1) AS sub "
            "WHERE RAND() = 1 AND RAND() = 1"
        )
        simplifier = Simplifier()
        out = simplifier.simplify(q)
        self.assertTrue(simplifier._has_nondet)
        self.assertEqual(
            out.sql(),
            "SELECT * FROM (SELECT a FROM t WHERE a = 1) AS sub WHERE RAND() = 1 AND RAND() = 1",
        )

        # Re-entrant simplify() on an unrelated expression containing RAND() from inside a
        # deterministic simplify() must scan the re-entrant input and restore state afterward.
        reentrant_results: list[str] = []

        class ReentrantSimplifier(Simplifier):
            def simplify_conditionals(self, expression: exp.Expr) -> exp.Expr:
                if not reentrant_results:
                    reentrant_results.append("entered")
                    nested = self.simplify(sqlglot.parse_one("RAND() = 1 AND RAND() = 1"))
                    reentrant_results[0] = nested.sql()
                return super().simplify_conditionals(expression)

        re_simp = ReentrantSimplifier()
        outer_res = re_simp.simplify(sqlglot.parse_one("a = 1 AND a = 1"))
        self.assertEqual(outer_res.sql(), "a = 1")
        self.assertEqual(reentrant_results, ["RAND() = 1 AND RAND() = 1"])
        self.assertTrue(re_simp._has_nondet)

        # Exception inside simplify() still restores _has_nondet via finally
        class RaisingSimplifier(Simplifier):
            def simplify_conditionals(self, expression: exp.Expr) -> exp.Expr:
                raise RuntimeError("boom")

        raising = RaisingSimplifier()
        with self.assertRaises(RuntimeError):
            raising.simplify(sqlglot.parse_one("a = 1 AND a = 1"))
        self.assertTrue(raising._has_nondet)

        # Subclass overriding simplify() is still invoked on nested exp.Query nodes
        calls: list[str] = []

        class TrackingSimplifier(Simplifier):
            def simplify(
                self,
                expression: exp.Expr,
                constant_propagation: bool = False,
                coalesce_simplification: bool = False,
            ) -> exp.Expr:
                calls.append(expression.key)
                return super().simplify(expression, constant_propagation, coalesce_simplification)

        tracker = TrackingSimplifier()
        tracker.simplify(sqlglot.parse_one("SELECT 1 WHERE EXISTS (SELECT 1 FROM t WHERE a = 1)"))
        self.assertGreaterEqual(len(calls), 2)

    def test_comparable_datetimes_zoned_unzoned_and_non_dates(self) -> None:
        default_dialect = Dialect.get_or_raise(None)
        pg_dialect = Dialect.get_or_raise("postgres")

        # Non-date numeric expressions immediately return None
        self.assertIsNone(
            _comparable_datetimes(
                sqlglot.parse_one("a + 1"), sqlglot.parse_one("b + 2"), default_dialect
            )
        )

        # Valid civil DATE comparison folds
        d1 = annotate_types(sqlglot.parse_one("CAST('2024-01-01' AS DATE)"))
        d2 = annotate_types(sqlglot.parse_one("CAST('2024-01-02' AS DATE)"))
        pair = _comparable_datetimes(d1, d2, default_dialect)
        self.assertIsNotNone(pair)
        assert pair is not None
        self.assertLess(pair[0], pair[1])

        # Zoned TIMESTAMPTZ is rejected on postgres (TIMESTAMPTZ_IS_UTC=False)
        tz1 = annotate_types(
            sqlglot.parse_one("CAST('2024-01-01 00:00:00' AS TIMESTAMPTZ)", read="postgres"),
            dialect="postgres",
        )
        tz2 = annotate_types(
            sqlglot.parse_one("CAST('2024-01-02 00:00:00' AS TIMESTAMPTZ)", read="postgres"),
            dialect="postgres",
        )
        self.assertIsNone(_comparable_datetimes(tz1, tz2, pg_dialect))

        # Cast of zoned literal with explicit offset is rejected
        off1 = annotate_types(sqlglot.parse_one("CAST('2024-01-01 00:00:00+02:00' AS TIMESTAMP)"))
        off2 = annotate_types(sqlglot.parse_one("CAST('2024-01-02 00:00:00+02:00' AS TIMESTAMP)"))
        self.assertIsNone(_comparable_datetimes(off1, off2, default_dialect))

        # TsOrDsToDate wrapping a zoned CAST is rejected
        zoned_ts = exp.TsOrDsToDate(this=tz1)
        zoned_ts.type = exp.DataType.build("DATE")
        self.assertIsNone(_comparable_datetimes(zoned_ts, d2, pg_dialect))

        # Unzoned TsOrDsToDate folds
        plain_ts = exp.TsOrDsToDate(this=exp.Literal.string("2024-01-01"))
        plain_ts.type = exp.DataType.build("DATE")
        ts_pair = _comparable_datetimes(plain_ts, d2, default_dialect)
        self.assertIsNotNone(ts_pair)

        # Range comparison on date column with non-date vs date bounds
        self.assertEqual(
            simplify(
                annotate_types(
                    sqlglot.parse_one(
                        "x > CAST('2024-01-01' AS DATE) AND x > CAST('2024-01-05' AS DATE)"
                    ),
                    schema={"t": {"x": "DATE"}},
                )
            ).sql(),
            "x > CAST('2024-01-05' AS DATE)",
        )

    def test_gen_reuse_edge_cases_comments_and_exception_recovery(self) -> None:
        reused = Gen()

        cases = [
            sqlglot.parse_one("a = 1 AND b + c * 2 > 3 OR NOT d IS NULL"),
            sqlglot.parse_one("t.a = 1 AND d.t.b <> 'it''s' AND c.d.t.\"x\"\"y\" >= -5"),
            sqlglot.parse_one("a IN (1, 2, 3) AND b BETWEEN 1 AND 10 AND c LIKE '%x%'"),
            sqlglot.parse_one("SELECT t.* FROM t WHERE (a = TRUE OR b = FALSE)"),
            exp.Column(this=exp.to_identifier("a"), table=""),
            exp.Column(table=exp.to_identifier("t")),
            exp.Column(),
            exp.Literal(this=123, is_string=False),
            exp.Literal(this=123, is_string=True),
            exp.Identifier(this='a"b', quoted=True),
            exp.Var(this="plain_var"),
        ]

        # Compare reused Gen instance against fresh Gen() across all cases
        for expr in cases:
            for include_comments in (False, True):
                with self.subTest(expr=repr(expr), comments=include_comments):
                    self.assertEqual(
                        reused.gen(expr, comments=include_comments),
                        Gen().gen(expr, comments=include_comments),
                    )

        # Column with comments on table and identifier parts
        tbl = exp.to_identifier("t")
        tbl.add_comments(["tc"])
        col_id = exp.to_identifier("a")
        col_id.add_comments(["cc"])
        col_with_comments = exp.Column(this=col_id, table=tbl)
        self.assertEqual(reused.gen(col_with_comments, comments=False), "t.a")
        self.assertEqual(reused.gen(col_with_comments, comments=True), "t /*tc*/.a /*cc*/")

        # Paren and unary with comments
        p = exp.Paren(this=exp.column("x"))
        p.add_comments(["pc"])
        self.assertEqual(reused.gen(p, comments=True), "(x) /*pc*/")

        n = exp.Not(this=exp.column("x"))
        n.add_comments(["nc"])
        self.assertEqual(reused.gen(n, comments=True), "NOT x /*nc*/")

        # Exception recovery: failed gen() must not poison subsequent calls on the same Gen instance
        bad = exp.Anonymous(this=t.cast(t.Any, 123))
        with self.assertRaises(ValueError):
            reused.gen(bad)

        self.assertEqual(reused.gen(sqlglot.parse_one("a = 1 AND b = 2")), "a = 1 AND b = 2")


if __name__ == "__main__":
    unittest.main()
