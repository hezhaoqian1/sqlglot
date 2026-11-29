import unittest

import sqlglot.generator as _generator_module
from sqlglot import ErrorLevel, UnsupportedError, exp, parse_one
from sqlglot.dialects.dialect import Dialect
from sqlglot.generator import _DISPATCH_CACHE, Generator
from tests.helpers import is_compiled

_GENERATOR_IS_COMPILED = is_compiled(_generator_module)


@unittest.skipIf(_GENERATOR_IS_COMPILED, "mypyc compiled generators cannot be subclassed")
class TestRegressionsDialectAud47DispatchCache(unittest.TestCase):
    def test_pruning_json_path_parts_invalidates_warm_dispatch_cache(self) -> None:
        class _Aud47PrewarmedGen(Generator):
            SUPPORTED_JSON_PATH_PARTS = {exp.JSONPathRoot, exp.JSONPathKey}

        # Warm _DISPATCH_CACHE before _Dialect.__new__ prunes _Aud47PrewarmedGen.TRANSFORMS
        _Aud47PrewarmedGen()
        self.assertIn(_Aud47PrewarmedGen, _DISPATCH_CACHE)
        self.assertIn(exp.JSONPathRecursive, _DISPATCH_CACHE[_Aud47PrewarmedGen])

        try:

            class _Aud47Dialect(Dialect):
                generator_class = _Aud47PrewarmedGen

            self.assertNotIn(_Aud47PrewarmedGen, _DISPATCH_CACHE)

            expr_unsupported = parse_one("SELECT JSON_EXTRACT(x, '$..a')")
            with self.assertRaises(UnsupportedError):
                _Aud47Dialect().generate(expr_unsupported, unsupported_level=ErrorLevel.RAISE)

            # Rebuilt cache must exclude pruned parts while keeping supported parts
            self.assertNotIn(exp.JSONPathRecursive, _DISPATCH_CACHE[_Aud47PrewarmedGen])
            self.assertIn(exp.JSONPathKey, _DISPATCH_CACHE[_Aud47PrewarmedGen])
            self.assertEqual(
                _Aud47Dialect().generate(parse_one("SELECT JSON_EXTRACT(x, '$.a')")),
                "SELECT JSON_EXTRACT(x, '$.a')",
            )
        finally:
            Dialect.classes.pop("_aud47dialect", None)
            _DISPATCH_CACHE.pop(_Aud47PrewarmedGen, None)

    def test_pruning_invalidates_prewarmed_subclasses_without_touching_base_generator(
        self,
    ) -> None:
        Generator()
        base_dispatch_before = _DISPATCH_CACHE[Generator]

        class _Aud47BaseGen(Generator):
            SUPPORTED_JSON_PATH_PARTS = {exp.JSONPathRoot, exp.JSONPathKey}

        class _Aud47SubGen(_Aud47BaseGen):
            pass

        _Aud47BaseGen()
        _Aud47SubGen()
        self.assertIn(exp.JSONPathSubscript, _DISPATCH_CACHE[_Aud47BaseGen])
        self.assertIn(exp.JSONPathSubscript, _DISPATCH_CACHE[_Aud47SubGen])

        try:

            class _Aud47BaseDialect(Dialect):
                generator_class = _Aud47BaseGen

            self.assertNotIn(_Aud47BaseGen, _DISPATCH_CACHE)
            self.assertNotIn(_Aud47SubGen, _DISPATCH_CACHE)
            self.assertIs(_DISPATCH_CACHE[Generator], base_dispatch_before)

            expr = parse_one("SELECT JSON_EXTRACT(x, '$[0]')")
            with self.assertRaises(UnsupportedError):
                _Aud47SubGen(unsupported_level=ErrorLevel.RAISE).generate(expr)
        finally:
            Dialect.classes.pop("_aud47basedialect", None)
            _DISPATCH_CACHE.pop(_Aud47BaseGen, None)
            _DISPATCH_CACHE.pop(_Aud47SubGen, None)


if __name__ == "__main__":
    unittest.main()
