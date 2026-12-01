from __future__ import annotations

import unittest

import sqlglot
from sqlglot import exp
from sqlglot.dialects.dialect import build_dayofweek_iso_zero_based


class TestRegressionsDT12WeekdayDowBatches(unittest.TestCase):
    def test_b1_core_dayofweekiso_zero_based_and_extract_hooks(self) -> None:
        iso1 = exp.DayOfWeekIso(this=exp.column("d"))
        iso0 = build_dayofweek_iso_zero_based([exp.column("d")])
        self.assertIsInstance(iso0, exp.DayOfWeekIso)
        self.assertTrue(iso0.args.get("zero_based"))
        self.assertEqual(iso1.sql(), "DAYOFWEEK_ISO(d)")
        self.assertEqual(iso0.sql(), "(DAYOFWEEK_ISO(d) - 1)")

        # copy=False AST immutability
        before = repr(iso0)
        iso0.sql(copy=False)
        self.assertEqual(repr(iso0), before)

        # Malformed ASTs do not crash base Generator
        for node in (
            exp.DayOfWeekIso(),
            exp.DayOfWeekIso(zero_based=True),
            exp.Extract(this=exp.var("DOW"), zero_based_dow=True),
        ):
            self.assertIsInstance(node.sql(), str)

        # Base dialect preserves EXTRACT(DOW / ISODOW FROM d)
        self.assertEqual(
            sqlglot.transpile("SELECT EXTRACT(DOW FROM d)", read="postgres", write="")[0],
            "SELECT EXTRACT(DOW FROM d)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT EXTRACT(ISODOW FROM d)", read="postgres", write="")[0],
            "SELECT EXTRACT(ISODOW FROM d)",
        )


if __name__ == "__main__":
    unittest.main()
