from __future__ import annotations

import gc
import subprocess
import sys
import unittest
import weakref

from sqlglot import parse_one
from sqlglot.tokens import Tokenizer


class TestTokenizerCoreTablesCacheImmutability(unittest.TestCase):
    def test_cold_process_back_to_back_dialects_zero_class_state_mutation(self) -> None:
        # Run in TWO isolated cold Python subprocesses with reversed dialect orders so
        # first-time JSONPathTokenizer / Tokenizer parses exercise cache population from
        # an empty state regardless of dialect ordering.
        base_cases = [
            ("bigquery", "SELECT JSON_EXTRACT(j, '$.a.b[0]'), JSON_QUERY(j, '$.c') FROM t"),
            ("snowflake", "SELECT JSON_EXTRACT(j, '$.a.b[0]'), PARSE_JSON(j):a:b FROM t"),
            ("databricks", "SELECT JSON_EXTRACT(j, '$.a.b[0]') FROM t"),
            ("hive", "SELECT GET_JSON_OBJECT(j, '$.a.b[0]') FROM t"),
            ("duckdb", "SELECT a + 1, j->>'$.a' FROM t WHERE a > 1"),
            ("postgres", "SELECT a + 1, j->'a'->>'b' FROM t WHERE a > 1"),
        ]
        for order_name, cases in (
            ("forward", base_cases),
            ("reversed", list(reversed(base_cases))),
        ):
            script = f"""
import sqlglot
from sqlglot.dialects.bigquery import BigQuery
from sqlglot.dialects.databricks import Databricks
from sqlglot.dialects.dialect import JSONPathTokenizer
from sqlglot.dialects.duckdb import DuckDB
from sqlglot.dialects.hive import Hive
from sqlglot.dialects.postgres import Postgres
from sqlglot.dialects.snowflake import Snowflake
from sqlglot.tokens import Tokenizer

classes = [
    Tokenizer,
    JSONPathTokenizer,
    BigQuery.Tokenizer,
    BigQuery.JSONPathTokenizer,
    Snowflake.Tokenizer,
    Snowflake.JSONPathTokenizer,
    Databricks.Tokenizer,
    Databricks.JSONPathTokenizer,
    Hive.Tokenizer,
    Hive.JSONPathTokenizer,
    DuckDB.Tokenizer,
    Postgres.Tokenizer,
]

def snap(cls):
    return {{k: repr(v) for k, v in cls.__dict__.items()}}

before = {{cls.__qualname__: snap(cls) for cls in classes}}
for cls in classes:
    assert "_CORE_TABLES_CACHE" not in cls.__dict__, f"Found class cache on {{cls.__qualname__}}"

for dialect, sql in {cases!r}:
    sqlglot.parse_one(sql, read=dialect)

after = {{cls.__qualname__: snap(cls) for cls in classes}}
assert before == after, f"Class state mutated: {{{{k: (before[k], after[k]) for k in before if before[k] != after[k]}}}}"
"""
            with self.subTest(order=order_name):
                proc = subprocess.run(
                    [sys.executable, "-c", script],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"Cold-process ({order_name}) class-state immutability failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
                )

    def test_cache_isolation_across_dialects_mutations_and_gc(self) -> None:
        self.assertNotIn("_CORE_TABLES_CACHE", Tokenizer.__dict__)

        class _TempTokenizer(Tokenizer):
            KEYWORDS = {**Tokenizer.KEYWORDS, "CUSTOM_TEMP_KW": Tokenizer.KEYWORDS["SELECT"]}

        before_dict = dict(_TempTokenizer.__dict__)
        tok1 = _TempTokenizer()
        self.assertEqual(
            tok1.tokenize("CUSTOM_TEMP_KW 1")[0].token_type, Tokenizer.KEYWORDS["SELECT"]
        )
        self.assertEqual(_TempTokenizer.__dict__, before_dict)
        self.assertNotIn("_CORE_TABLES_CACHE", _TempTokenizer.__dict__)

        # Base dialect must NOT see CUSTOM_TEMP_KW from _TempTokenizer.
        base_tokens = parse_one("SELECT custom_temp_kw FROM t").sql()
        self.assertEqual(base_tokens, "SELECT custom_temp_kw FROM t")

        # Mutating tracked KEYWORDS on subclass invalidates the cached tables cleanly without
        # leaking into other dialects or mutating __dict__ keys.
        _TempTokenizer.KEYWORDS["ANOTHER_TEMP_KW"] = Tokenizer.KEYWORDS["FROM"]
        tok2 = _TempTokenizer()
        self.assertEqual(tok2.tokenize("ANOTHER_TEMP_KW")[0].token_type, Tokenizer.KEYWORDS["FROM"])

        # WeakKeyDictionary must allow dynamically created Tokenizer subclasses to be GC'd.
        ref = weakref.ref(_TempTokenizer)
        del _TempTokenizer, tok1, tok2, before_dict
        gc.collect()
        self.assertIsNone(ref())


if __name__ == "__main__":
    unittest.main()
