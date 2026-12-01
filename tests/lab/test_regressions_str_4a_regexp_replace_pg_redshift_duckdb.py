from __future__ import annotations

import unittest

import duckdb

import sqlglot
from sqlglot import ErrorLevel, exp
from sqlglot.errors import UnsupportedError


class TestRegressionsStr4aRegexpReplacePgRedshiftDuckDB(unittest.TestCase):
    def test_live_duckdb_redshift_global_and_postgres_6arg_occurrence_zero(self) -> None:
        con = duckdb.connect(":memory:")
        try:
            # 1. Redshift REGEXP_REPLACE is ALWAYS global (previously inherited Postgres single_replace=True!)
            for sql_in, expected in (
                ("SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X')", "aXbXcX"),
                ("SELECT REGEXP_REPLACE('a1b2c3', '[0-9]')", "abc"),
                ("SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X', 3)", "a1bXcX"),
                ("SELECT REGEXP_REPLACE('aAbBcC', '[a-c]', 'X', 1, 'i')", "XXXXXX"),
                ("SELECT REGEXP_REPLACE('aAbBcC', '[a-c]', 'X', 3, 'i')", "aAXXXX"),
                ("SELECT REGEXP_REPLACE(NULL, '[0-9]', 'X', 3)", None),
            ):
                q_duck = sqlglot.transpile(sql_in, read="redshift", write="duckdb")[0]
                self.assertEqual(
                    con.execute(q_duck).fetchone(),
                    (expected,),
                    f"redshift->duckdb: {sql_in} -> {q_duck}",
                )

            # 2. Postgres 15+ 6-arg REGEXP_REPLACE with N=0 replaces ALL occurrences (not single!)
            for sql_in, expected in (
                ("SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X', 1, 0)", "aXbXcX"),
                ("SELECT REGEXP_REPLACE('aAbBcC', '[a-c]', 'X', 1, 0, 'i')", "XXXXXX"),
                ("SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X', 3, 0)", "a1bXcX"),
                ("SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X', 1, 1)", "aXb2c3"),
                ("SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X', 1, 1, 'gi')", "aXb2c3"),
                ("SELECT REGEXP_REPLACE('aAbBcC', '[a-c]', 'X', 1, 1, 'gi')", "XAbBcC"),
                ("SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X')", "aXb2c3"),
                ("SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X', 'g')", "aXbXcX"),
            ):
                q_duck = sqlglot.transpile(sql_in, read="postgres", write="duckdb")[0]
                self.assertEqual(
                    con.execute(q_duck).fetchone(),
                    (expected,),
                    f"postgres->duckdb: {sql_in} -> {q_duck}",
                )

            # 3. Parenthesized literals in DuckDB (occurrence=(0), position=(3), modifiers=('i'))
            q_paren = sqlglot.transpile(
                "SELECT REGEXP_REPLACE('aAbBcC', '[a-c]', 'X', (3), (0), ('i'))",
                read="snowflake",
                write="duckdb",
            )[0]
            self.assertEqual(con.execute(q_paren).fetchone(), ("aAXXXX",))

            # 4. DuckDB warns on negative occurrence and non-positive position
            for bad_sql in (
                "SELECT REGEXP_REPLACE('a1b2', '[0-9]', 'X', 1, -1)",
                "SELECT REGEXP_REPLACE('a1b2', '[0-9]', 'X', 0, 0)",
                "SELECT REGEXP_REPLACE('a1b2', '[0-9]', 'X', -2, 0)",
            ):
                with self.assertRaises(UnsupportedError, msg=bad_sql):
                    sqlglot.transpile(
                        bad_sql,
                        read="snowflake",
                        write="duckdb",
                        unsupported_level=ErrorLevel.RAISE,
                    )
        finally:
            con.close()

    def test_redshift_and_postgres_regexp_replace_transpilation(self) -> None:
        # 1. Redshift parser -> Postgres uses valid Postgres 15+ overloads (never 5-arg (..., pos, flags)!)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X')",
                read="redshift",
                write="postgres",
            )[0],
            "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X', 'g')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X', 2)",
                read="redshift",
                write="postgres",
            )[0],
            "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X', 2, 0)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X', 2, 'i')",
                read="redshift",
                write="postgres",
            )[0],
            "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X', 2, 0, 'i')",
        )
        # Programmatic occurrence without position pads position=1 (does not shift occurrence into start!)
        occ_only = exp.RegexpReplace(
            this=exp.column("s"),
            expression=exp.Literal.string("[0-9]"),
            replacement=exp.Literal.string("X"),
            occurrence=exp.Literal.number(2),
        )
        self.assertEqual(occ_only.sql("postgres"), "REGEXP_REPLACE(s, '[0-9]', 'X', 1, 2)")
        # Position + modifiers without occurrence pads N=1 (single_replace) or N=0 (global 'g')
        pos_mod_single = exp.RegexpReplace(
            this=exp.column("s"),
            expression=exp.Literal.string("[0-9]"),
            replacement=exp.Literal.string("X"),
            position=exp.Literal.number(2),
            modifiers=exp.Literal.string("i"),
            single_replace=True,
        )
        self.assertEqual(
            pos_mod_single.sql("postgres"), "REGEXP_REPLACE(s, '[0-9]', 'X', 2, 1, 'i')"
        )
        pos_mod_global = exp.RegexpReplace(
            this=exp.column("s"),
            expression=exp.Literal.string("[0-9]"),
            replacement=exp.Literal.string("X"),
            position=exp.Literal.number(2),
            modifiers=exp.Literal.string("gi"),
            single_replace=True,
        )
        self.assertEqual(
            pos_mod_global.sql("postgres"), "REGEXP_REPLACE(s, '[0-9]', 'X', 2, 0, 'i')"
        )
        # Postgres native 4-arg (start only) round-trips cleanly
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 2)",
                read="postgres",
                write="postgres",
            )[0],
            "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 2)",
        )
        # Redshift over-arity (>5 args) preserved as Anonymous instead of dropping trailing args
        over = sqlglot.parse_one("SELECT REGEXP_REPLACE(s, p, r, 1, 'i', 'extra')", read="redshift")
        self.assertIsInstance(over.expressions[0], exp.Anonymous)

        # 2. Postgres / DuckDB 'g' & 'gi' -> Redshift strips 'g' and pads position=1 (no 4th-arg 'g' crash!)
        for src in ("postgres", "duckdb"):
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 'g')",
                    read=src,
                    write="redshift",
                    unsupported_level=ErrorLevel.RAISE,
                )[0],
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X')",
            )
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 'gi')",
                    read=src,
                    write="redshift",
                    unsupported_level=ErrorLevel.RAISE,
                )[0],
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 'i')",
            )
            # Single-replace (without 'g') warns unsupported in Redshift
            with self.assertRaises(UnsupportedError):
                sqlglot.transpile(
                    "SELECT REGEXP_REPLACE(s, '[0-9]', 'X')",
                    read=src,
                    write="redshift",
                    unsupported_level=ErrorLevel.RAISE,
                )
            with self.assertRaises(UnsupportedError):
                sqlglot.transpile(
                    "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 'i')",
                    read=src,
                    write="redshift",
                    unsupported_level=ErrorLevel.RAISE,
                )

        # 3. Oracle / Snowflake / Postgres 6-arg -> Redshift: occurrence=0 stripped cleanly, occurrence!=0 warns, never 6 args!
        for src in ("oracle", "snowflake", "postgres"):
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 0, 'i')",
                    read=src,
                    write="redshift",
                    unsupported_level=ErrorLevel.RAISE,
                )[0],
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 'i')",
            )
            with self.assertRaises(UnsupportedError):
                sqlglot.transpile(
                    "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 2, 'i')",
                    read=src,
                    write="redshift",
                    unsupported_level=ErrorLevel.RAISE,
                )

        # Unsupported Redshift flags ('m', 's', 'n') warn while keeping valid flags ('i')
        with self.assertRaises(UnsupportedError):
            sqlglot.transpile(
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 0, 'im')",
                read="snowflake",
                write="redshift",
                unsupported_level=ErrorLevel.RAISE,
            )

        # 4. Postgres never emits duplicate 'gg' when modifiers already contains 'g'
        already_g = exp.RegexpReplace(
            this=exp.column("s"),
            expression=exp.Literal.string("[0-9]"),
            replacement=exp.Literal.string("X"),
            modifiers=exp.Literal.string("gi"),
        )
        self.assertEqual(already_g.sql("postgres"), "REGEXP_REPLACE(s, '[0-9]', 'X', 'gi')")

    def test_copy_false_non_mutation_and_malformed_ast(self) -> None:
        queries = (
            ("snowflake", "SELECT REGEXP_REPLACE(s, pat, repl, 3, 0, 'i') FROM t"),
            ("postgres", "SELECT REGEXP_REPLACE(s, pat, repl, 'gi') FROM t"),
            ("redshift", "SELECT REGEXP_REPLACE(s, pat, repl, 2, 'p') FROM t"),
        )
        for src, sql in queries:
            tree = sqlglot.parse_one(sql, read=src)
            before = repr(tree)
            children = [(node, node.parent) for node in tree.walk() if node is not tree]
            for target in ("duckdb", "postgres", "redshift"):
                first = tree.sql(dialect=target, copy=False, unsupported_level=ErrorLevel.IGNORE)
                second = tree.sql(dialect=target, copy=False, unsupported_level=ErrorLevel.IGNORE)
                self.assertEqual(first, second, f"{src}->{target}")
                self.assertEqual(repr(tree), before, f"{src}->{target} mutated repr")
                for node, parent in children:
                    self.assertIs(
                        node.parent, parent, f"{src}->{target} mutated parent of {node!r}"
                    )

        for malformed in (exp.RegexpReplace(), exp.RegexpReplace(this=exp.column("s"))):
            for target in ("duckdb", "postgres", "redshift"):
                self.assertIsInstance(malformed.sql(target), str)


if __name__ == "__main__":
    unittest.main()
