from __future__ import annotations

import argparse
import importlib
import json
import logging
import pkgutil
import subprocess
import sys
import unittest
from typing import Any

import sqlglot
import sqlglot.generators as sg_generators
from sqlglot import Dialect, exp
from sqlglot.dialects.dialect import Dialects
from sqlglot.errors import ErrorLevel
from sqlglot.generator import Generator
from sqlglot.optimizer import optimize
from sqlglot.optimizer.annotate_types import TypeAnnotator, annotate_types
from sqlglot.optimizer.simplify import Simplifier
from sqlglot.parser import Parser
from sqlglot.schema import MappingSchema
from sqlglot.tokens import Tokenizer

ALL_DIALECTS: tuple[str, ...] = tuple(d.value for d in Dialects)

CORE_DIALECTS: tuple[str, ...] = (
    "",
    "postgres",
    "duckdb",
    "mysql",
    "sqlite",
    "snowflake",
    "bigquery",
    "clickhouse",
    "spark",
    "trino",
    "tsql",
    "oracle",
)

G1_AFFECTED_DIALECTS: tuple[str, ...] = (
    "",
    "postgres",
    "snowflake",
    "presto",
    "trino",
    "sqlite",
    "oracle",
    "clickhouse",
    "mysql",
    "tsql",
)

SKIP_LAZY_CACHE_ATTRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("Dialect", "classes"),
        ("Dialect", "_INSTANCES"),
        ("Dialect", "_DIALECT_CLASSES"),
    }
)

VALID_RUNTIME_CORPUS: tuple[str, ...] = (
    "SELECT a, b + 1 AS c FROM t WHERE a > 1 AND b IS NOT NULL ORDER BY a DESC NULLS LAST LIMIT 5",
    "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 4) SELECT n FROM r",
    "SELECT * FROM t START WITH a = 1 CONNECT BY PRIOR a = (SELECT x FROM u CONNECT BY PRIOR y = z)",
    "SELECT a, SUM(b) OVER (PARTITION BY c ORDER BY a ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) FROM t",
    "SELECT a, COUNT(*) FILTER (WHERE b > 0) FROM t GROUP BY GROUPING SETS ((a), ())",
    "SELECT JSON_QUERY(j, '$.a'), JSON_EXTRACT(j, '$.b'), CAST(a AS VARCHAR(20)), TRY_CAST(s AS INT) FROM t",
    "SELECT COALESCE(CAST(a AS VARCHAR), CAST(dt AS DATE)), CASE WHEN a = 1 THEN 'x' ELSE 'y' END FROM t",
    "SELECT * FROM t PIVOT (SUM(b) FOR a IN (1, 2))",
    "SELECT * FROM t MATCH_RECOGNIZE (PARTITION BY a ORDER BY b MEASURES FIRST(b) AS f PATTERN (A B+) DEFINE A AS b > 0)",
    "SELECT a FROM t1 AS a LEFT JOIN LATERAL (SELECT b FROM t2 WHERE t2.id = a.id LIMIT 1) AS l ON TRUE",
    "SELECT a, x FROM t CROSS JOIN UNNEST(arr) AS u(x)",
    "SELECT * EXCLUDE (b) REPLACE (a + 1 AS a) FROM t QUALIFY ROW_NUMBER() OVER (PARTITION BY a ORDER BY b) = 1",
    "SELECT ARRAY_ANY(arr, x -> x > 1), ARRAY_ALL(arr, x -> x > 0), STRUCT(1 AS a, 'x' AS b) FROM t",
    "MERGE INTO t1 USING t2 ON t1.id = t2.id WHEN MATCHED THEN UPDATE SET a = t2.a WHEN NOT MATCHED THEN INSERT (id, a) VALUES (t2.id, t2.a)",
    "CREATE TABLE t_new (id INT PRIMARY KEY, name VARCHAR(50) DEFAULT 'x'); ALTER TABLE t ADD COLUMN z INT; DELETE FROM users WHERE id = 42",
)

MALFORMED_RUNTIME_CORPUS: tuple[str, ...] = (
    "SELECT * FROM t CONNECT BY PRIOR a = (1 +",
    "SELECT * FROM t CONNECT BY PRIOR",
    "SELECT * FROM t CONNECT BY PRIOR a = (SELECT x FROM u CONNECT BY PRIOR",
    "SELECT * FROM t START WITH a = (",
    "SELECT * FROM t PIVOT (SUM(b) FOR",
    "SELECT * FROM t MATCH_RECOGNIZE (PARTITION BY",
    "SELECT JSON_EXTRACT(j, '$..a[')",
    "SELECT JSON_OBJECT('a':",
    "CREATE TABLE t (a INT, b VARCHAR(",
    "ALTER TABLE t ADD COLUMN",
    "MERGE INTO t1 USING t2 ON",
    "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL",
    "SELECT CASE WHEN a = 1 THEN",
    "SELECT CAST(a AS",
    "SELECT ARRAY_ANY(arr, x ->",
    "SELECT SUM(a) OVER (PARTITION BY b ORDER BY a ROWS BETWEEN",
    "SELECT a FROM t WINDOW w AS (",
    "SELECT 1 /* unclosed /* nested",
    "SELECT 'unclosed string",
    "SELECT $tag$unclosed dollar",
    "SELECT (((((((a",
    "DELETE FROM WHERE",
    "SELECT a, , , FROM t GROUP BY GROUPING SETS ((",
    "SELECT a FROM t QUALIFY",
    "SELECT ) ) ) FROM (",
)

RUNTIME_SCHEMA: dict[str, object] = {
    "t": {
        "a": "INT",
        "b": "INT",
        "c": "INT",
        "s": "VARCHAR",
        "dt": "DATE",
        "j": "VARCHAR",
        "arr": "ARRAY<INT>",
        "id": "INT",
    },
    "t1": {"id": "INT", "a": "INT", "b": "INT"},
    "t2": {"id": "INT", "a": "INT", "b": "INT"},
    "u": {"x": "INT", "y": "INT", "z": "INT"},
    "users": {"id": "INT", "name": "VARCHAR"},
}


def _walk_subclasses(roots: tuple[type[Any], ...]) -> list[type[Any]]:
    seen: set[type[Any]] = set()
    stack: list[type[Any]] = list(roots)
    result: list[type[Any]] = []
    while stack:
        cls = stack.pop()
        if cls in seen:
            continue
        seen.add(cls)
        result.append(cls)
        stack.extend(cls.__subclasses__())
    return result


def _freeze_value(obj: Any, depth: int = 0) -> Any:
    if depth > 5:
        return ("DEEP", type(obj).__name__, repr(obj)[:100])
    if isinstance(obj, exp.Expr):
        return (
            "EXPR",
            type(obj).__name__,
            repr(obj),
            obj.parent is not None,
            obj.arg_key,
            tuple(sorted((str(k), repr(v)) for k, v in obj._meta.items())) if obj._meta else (),
            tuple(obj.comments) if obj.comments else (),
        )
    if isinstance(obj, dict):
        items = [(_freeze_value(k, depth + 1), _freeze_value(v, depth + 1)) for k, v in obj.items()]
        items.sort(key=lambda kv: repr(kv[0]))
        return ("DICT", tuple(items))
    if isinstance(obj, (set, frozenset)):
        items = [_freeze_value(x, depth + 1) for x in obj]
        items.sort(key=repr)
        return ("SET" if isinstance(obj, set) else "FSET", tuple(items))
    if isinstance(obj, list):
        return ("LIST", tuple(_freeze_value(x, depth + 1) for x in obj))
    if isinstance(obj, tuple):
        return ("TUPLE", tuple(_freeze_value(x, depth + 1) for x in obj))
    if isinstance(obj, bytearray):
        return ("BYTEARRAY", bytes(obj))
    if callable(obj):
        return ("CALL", getattr(obj, "__qualname__", repr(obj)), id(obj))
    if isinstance(obj, (str, int, float, bool, bytes, type(None), type)):
        return obj
    return ("OBJ", type(obj).__name__, id(obj), repr(obj)[:80])


def _snapshot_classes(classes: list[type[Any]]) -> dict[tuple[str, str], Any]:
    snap: dict[tuple[str, str], Any] = {}
    for cls in classes:
        for attr, val in cls.__dict__.items():
            if (cls.__name__, attr) in SKIP_LAZY_CACHE_ATTRS:
                continue
            if attr.startswith("__") and attr.endswith("__"):
                continue
            if isinstance(val, (dict, set, list, bytearray, exp.Expr)):
                snap[(f"{cls.__module__}.{cls.__qualname__}", attr)] = _freeze_value(val)
    return snap


def _snapshot_generator_expr_templates() -> dict[tuple[str, str], Any]:
    snap: dict[tuple[str, str], Any] = {}
    for mod_info in pkgutil.iter_modules(sg_generators.__path__, sg_generators.__name__ + "."):
        mod = importlib.import_module(mod_info.name)
        for attr, val in mod.__dict__.items():
            if isinstance(val, exp.Expr):
                snap[(mod.__name__, attr)] = _freeze_value(val)
    return snap


def _diff_snapshots(
    before: dict[tuple[str, str], Any],
    after: dict[tuple[str, str], Any],
) -> list[str]:
    diffs: list[str] = []
    for key in sorted(set(before) | set(after)):
        b_val = before.get(key)
        a_val = after.get(key)
        if b_val != a_val:
            owner, attr = key
            diffs.append(
                f"{owner}.{attr} mutated!\n"
                f"  BEFORE: {repr(b_val)[:240]}\n"
                f"  AFTER : {repr(a_val)[:240]}"
            )
    return diffs


def run_runtime_immutability_sweep(heavy: bool = False) -> list[str]:
    for dialect_name in ALL_DIALECTS:
        dialect = Dialect.get_or_raise(dialect_name)
        dialect.tokenizer()
        dialect.parser()
        dialect.generator()

    all_classes = _walk_subclasses(
        (Dialect, Parser, Tokenizer, Generator, TypeAnnotator, MappingSchema, Simplifier)
    )
    snap_before = _snapshot_classes(all_classes)
    snap_before.update(_snapshot_generator_expr_templates())

    sqlglot_logger = logging.getLogger("sqlglot")
    prev_level = sqlglot_logger.level
    sqlglot_logger.setLevel(logging.CRITICAL)
    try:
        # 1. Valid SQL across all 34 dialects (parse, annotate_types, transpile, optimize)
        for d_idx, dialect_name in enumerate(ALL_DIALECTS):
            target_a = CORE_DIALECTS[(d_idx + 1) % len(CORE_DIALECTS)]
            target_b = CORE_DIALECTS[(d_idx + 5) % len(CORE_DIALECTS)]
            targets = CORE_DIALECTS if heavy else (target_a, target_b)
            do_optimize = heavy or (dialect_name in CORE_DIALECTS)

            for sql in VALID_RUNTIME_CORPUS:
                try:
                    ast = sqlglot.parse_one(sql, read=dialect_name, error_level=ErrorLevel.RAISE)
                except Exception:
                    continue

                try:
                    annotate_types(ast.copy(), schema=RUNTIME_SCHEMA, dialect=dialect_name)
                except Exception:
                    pass

                if do_optimize:
                    try:
                        optimize(ast.copy(), schema=RUNTIME_SCHEMA, dialect=dialect_name)
                    except Exception:
                        pass

                for tgt in targets:
                    try:
                        ast.sql(dialect=tgt)
                    except Exception:
                        pass

        # 2. Malformed / error-triggering SQL across all 34 dialects & all 4 ErrorLevels
        for dialect_name in ALL_DIALECTS:
            for bad_sql in MALFORMED_RUNTIME_CORPUS:
                for level in (
                    ErrorLevel.IMMEDIATE,
                    ErrorLevel.RAISE,
                    ErrorLevel.IGNORE,
                    ErrorLevel.WARN,
                ):
                    try:
                        parsed = sqlglot.parse_one(bad_sql, read=dialect_name, error_level=level)
                        if parsed is not None:
                            try:
                                parsed.sql(dialect=dialect_name)
                            except Exception:
                                pass
                    except Exception:
                        pass
    finally:
        sqlglot_logger.setLevel(prev_level)

    snap_after = _snapshot_classes(all_classes)
    snap_after.update(_snapshot_generator_expr_templates())
    return _diff_snapshots(snap_before, snap_after)


_WINDOW_A_SUBPROCESS_CODE = r"""
import importlib
import json
import pkgutil
from typing import Any

from sqlglot import Dialect, exp
from sqlglot.dialects.dialect import Dialects
from sqlglot.generator import Generator
from sqlglot.optimizer.annotate_types import TypeAnnotator
from sqlglot.optimizer.simplify import Simplifier
from sqlglot.parser import Parser
from sqlglot.schema import MappingSchema
from sqlglot.tokens import Tokenizer
import sqlglot.typing as sg_typing

SKIP = {
    ("Dialect", "classes"),
    ("Dialect", "_INSTANCES"),
    ("Dialect", "_DIALECT_CLASSES"),
}

def freeze(obj: Any, depth: int = 0) -> Any:
    if depth > 5:
        return ("DEEP", type(obj).__name__, repr(obj)[:100])
    if isinstance(obj, exp.Expr):
        return (
            "EXPR",
            type(obj).__name__,
            repr(obj),
            obj.parent is not None,
            obj.arg_key,
            tuple(sorted((str(k), repr(v)) for k, v in obj._meta.items())) if obj._meta else (),
            tuple(obj.comments) if obj.comments else (),
        )
    if isinstance(obj, dict):
        items = [(freeze(k, depth + 1), freeze(v, depth + 1)) for k, v in obj.items()]
        items.sort(key=lambda kv: repr(kv[0]))
        return ("DICT", tuple(items))
    if isinstance(obj, (set, frozenset)):
        items = [freeze(x, depth + 1) for x in obj]
        items.sort(key=repr)
        return ("SET" if isinstance(obj, set) else "FSET", tuple(items))
    if isinstance(obj, list):
        return ("LIST", tuple(freeze(x, depth + 1) for x in obj))
    if isinstance(obj, tuple):
        return ("TUPLE", tuple(freeze(x, depth + 1) for x in obj))
    if isinstance(obj, bytearray):
        return ("BYTEARRAY", bytes(obj))
    if callable(obj):
        return ("CALL", getattr(obj, "__qualname__", repr(obj)), id(obj))
    if isinstance(obj, (str, int, float, bool, bytes, type(None), type)):
        return obj
    return ("OBJ", type(obj).__name__, id(obj), repr(obj)[:80])

BASE_CLASSES = (Dialect, Parser, Tokenizer, Generator, TypeAnnotator, MappingSchema, Simplifier)

def snap_base():
    out = {}
    for cls in BASE_CLASSES:
        for attr, val in cls.__dict__.items():
            if (cls.__name__, attr) in SKIP:
                continue
            if attr.startswith("__") and attr.endswith("__"):
                continue
            if isinstance(val, (dict, set, list, bytearray, exp.Expr)):
                out[f"{cls.__module__}.{cls.__qualname__}.{attr}"] = freeze(val)
    return out

typing_mods = [sg_typing]
for m in pkgutil.iter_modules(sg_typing.__path__, sg_typing.__name__ + "."):
    typing_mods.append(importlib.import_module(m.name))

def snap_typing():
    out = {}
    for mod in typing_mods:
        for attr, val in mod.__dict__.items():
            if attr.startswith("__"):
                continue
            if isinstance(val, (dict, set, list, bytearray, exp.Expr)):
                out[f"{mod.__name__}.{attr}"] = freeze(val)
    return out

prev_base = snap_base()
prev_typing = snap_typing()
mutations = []

for d in [d.value for d in Dialects]:
    Dialect.get_or_raise(d)
    cur_base = snap_base()
    cur_typing = snap_typing()
    for k in sorted(set(prev_base) | set(cur_base)):
        if prev_base.get(k) != cur_base.get(k):
            mutations.append({
                "dialect": d or "sqlglot",
                "target": k,
                "before": repr(prev_base.get(k))[:240],
                "after": repr(cur_base.get(k))[:240],
            })
    for k in sorted(set(prev_typing) | set(cur_typing)):
        if prev_typing.get(k) != cur_typing.get(k):
            mutations.append({
                "dialect": d or "sqlglot",
                "target": k,
                "before": repr(prev_typing.get(k))[:240],
                "after": repr(cur_typing.get(k))[:240],
            })
    prev_base = cur_base
    prev_typing = cur_typing

bq = Dialect.get_or_raise("bigquery")
aliased_bq_keys = [
    k.name
    for k in (exp.DType.DECIMAL, exp.DType.BIGINT, exp.DType.VARCHAR)
    if bq.COERCES_TO.get(k) is TypeAnnotator.COERCES_TO.get(k)
]
varchar_temporal_leaks = sorted(
    t.name
    for t in (
        exp.DType.DATE,
        exp.DType.DATETIME,
        exp.DType.TIME,
        exp.DType.TIMESTAMP,
        exp.DType.TIMESTAMPTZ,
    )
    if t in TypeAnnotator.COERCES_TO.get(exp.DType.VARCHAR, set())
)

print(json.dumps({
    "mutations": mutations,
    "aliased_bq_keys": aliased_bq_keys,
    "varchar_temporal_leaks": varchar_temporal_leaks,
}))
"""

_G1_CROSS_DIALECT_SUBPROCESS_CODE = r"""
import json
import sqlglot
from sqlglot import Dialect
from sqlglot.optimizer.annotate_types import annotate_types

DIALECTS = ("", "postgres", "snowflake", "presto", "trino", "sqlite", "oracle", "clickhouse", "mysql", "tsql")
Q_DATE = "SELECT COALESCE(CAST(x AS VARCHAR), CAST(y AS DATE))"
Q_TS = "SELECT CASE WHEN a THEN CAST(x AS VARCHAR) ELSE CAST(y AS TIMESTAMP) END"

def eval_all():
    out = {}
    for d in DIALECTS:
        t_date = annotate_types(sqlglot.parse_one(Q_DATE, read=d), dialect=d).expressions[0].type
        t_ts = annotate_types(sqlglot.parse_one(Q_TS, read=d), dialect=d).expressions[0].type
        out[d or "sqlglot"] = [t_date.sql() if t_date else None, t_ts.sql() if t_ts else None]
    return out

before = eval_all()
Dialect.get_or_raise("bigquery")
after = eval_all()

bq_date = annotate_types(
    sqlglot.parse_one("SELECT COALESCE('2024-01-01', CAST(y AS DATE))", read="bigquery"),
    dialect="bigquery",
).expressions[0].type
bq_ts = annotate_types(
    sqlglot.parse_one("SELECT COALESCE('2024-01-01', CAST(y AS TIMESTAMP))", read="bigquery"),
    dialect="bigquery",
).expressions[0].type
bq_varchar_date = annotate_types(
    sqlglot.parse_one("SELECT COALESCE(CAST(x AS VARCHAR), CAST(y AS DATE))", read="bigquery"),
    dialect="bigquery",
).expressions[0].type

print(json.dumps({
    "before": before,
    "after": after,
    "bq_controls": [
        bq_date.sql() if bq_date else None,
        bq_ts.sql() if bq_ts else None,
        bq_varchar_date.sql() if bq_varchar_date else None,
    ],
}))
"""


class TestClassStateImmutability(unittest.TestCase):
    def test_dialect_import_does_not_mutate_base_class_state(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-c", _WINDOW_A_SUBPROCESS_CODE],
            capture_output=True,
            text=True,
            check=True,
        )
        payload: dict[str, Any] = json.loads(proc.stdout)

        self.assertEqual(
            payload["mutations"],
            [],
            msg=(
                "Importing/loading dialects mutated base class or sqlglot.typing state:\n"
                + "\n".join(
                    f"  dialect={m['dialect']!r} -> {m['target']}\n"
                    f"    BEFORE: {m['before']}\n"
                    f"    AFTER : {m['after']}"
                    for m in payload["mutations"]
                )
            ),
        )
        self.assertEqual(
            payload["aliased_bq_keys"],
            [],
            msg=(
                "BigQuery.COERCES_TO shares inner set identity with TypeAnnotator.COERCES_TO "
                f"for overridden keys: {payload['aliased_bq_keys']}"
            ),
        )
        self.assertEqual(
            payload["varchar_temporal_leaks"],
            [],
            msg=(
                "TypeAnnotator.COERCES_TO[DType.VARCHAR] was polluted with temporal types: "
                f"{payload['varchar_temporal_leaks']}"
            ),
        )

    def test_bigquery_import_does_not_corrupt_other_dialects_annotate_types(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-c", _G1_CROSS_DIALECT_SUBPROCESS_CODE],
            capture_output=True,
            text=True,
            check=True,
        )
        payload: dict[str, Any] = json.loads(proc.stdout)
        before: dict[str, list[str | None]] = payload["before"]
        after: dict[str, list[str | None]] = payload["after"]

        for dialect_key in (d or "sqlglot" for d in G1_AFFECTED_DIALECTS):
            with self.subTest(dialect=dialect_key):
                self.assertEqual(
                    before[dialect_key],
                    ["VARCHAR", "VARCHAR"],
                    msg=f"Unexpected baseline types before BigQuery load ({dialect_key}): {before[dialect_key]}",
                )
                self.assertEqual(
                    after[dialect_key],
                    before[dialect_key],
                    msg=(
                        f"Loading BigQuery corrupted annotate_types in {dialect_key!r}: "
                        f"before={before[dialect_key]} -> after={after[dialect_key]}"
                    ),
                )

        # Positive control: BigQuery itself still coerces string literals & VARCHAR to DATE/TIMESTAMPTZ
        bq_date, bq_ts, bq_varchar_date = payload["bq_controls"]
        self.assertEqual(bq_date, "DATE")
        self.assertEqual(bq_ts, "TIMESTAMPTZ")
        self.assertEqual(bq_varchar_date, "DATE")

    def test_runtime_parse_transpile_optimize_never_mutates_class_state(self) -> None:
        diffs = run_runtime_immutability_sweep(heavy=False)
        self.assertEqual(
            diffs,
            [],
            msg="Runtime parse/transpile/optimize mutated class state:\n" + "\n".join(diffs[:10]),
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Class-attribute immutability snapshot fuzzer across all 34 SQLGlot dialects."
    )
    parser.add_argument(
        "--heavy",
        action="store_true",
        help="Run full cross-dialect transpile and optimize across all 34 dialects.",
    )
    args = parser.parse_args(argv)
    diffs = run_runtime_immutability_sweep(heavy=args.heavy)
    print(f"Runtime class-state immutability sweep complete: diffs={len(diffs)}")
    for d in diffs:
        print(d)
    return 1 if diffs else 0


if __name__ == "__main__":
    if any(arg.startswith("--") for arg in sys.argv[1:]):
        raise SystemExit(main())
    unittest.main()
