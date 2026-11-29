import unittest

from sqlglot import exp
from sqlglot.dialects.dialect import ALL_JSON_PATH_PARTS, Dialect
from sqlglot.dialects.postgres import Postgres


class TestAud26DialectTransformsIsolation(unittest.TestCase):
    def test_subclass_supported_json_path_parts_does_not_mutate_parent_transforms(self) -> None:
        parent_transforms_before = dict(Postgres.generator_class.TRANSFORMS)
        parent_parts_before = {
            part for part in ALL_JSON_PATH_PARTS if part in Postgres.generator_class.TRANSFORMS
        }
        self.assertIn(exp.JSONPathSubscript, parent_parts_before)

        try:

            class _Aud26CustomPostgres(Postgres):
                class Generator(Postgres.Generator):
                    SUPPORTED_JSON_PATH_PARTS = {exp.JSONPathRoot, exp.JSONPathKey}

            # Child drops unsupported JSONPathPart transforms cleanly...
            self.assertNotIn(exp.JSONPathSubscript, _Aud26CustomPostgres.generator_class.TRANSFORMS)
            self.assertIn(exp.JSONPathKey, _Aud26CustomPostgres.generator_class.TRANSFORMS)
            self.assertIsNot(
                _Aud26CustomPostgres.generator_class.TRANSFORMS,
                Postgres.generator_class.TRANSFORMS,
            )

            # ...while parent Postgres.Generator.TRANSFORMS stays 100% untouched.
            self.assertEqual(Postgres.generator_class.TRANSFORMS, parent_transforms_before)
            self.assertIn(exp.JSONPathSubscript, Postgres.generator_class.TRANSFORMS)
        finally:
            Dialect.classes.pop("_aud26custompostgres", None)

    def test_aliased_transforms_dict_also_isolated(self) -> None:
        parent_transforms_before = dict(Postgres.generator_class.TRANSFORMS)

        try:

            class _Aud26AliasedPostgres(Postgres):
                class Generator(Postgres.Generator):
                    TRANSFORMS = Postgres.Generator.TRANSFORMS
                    SUPPORTED_JSON_PATH_PARTS = {exp.JSONPathRoot}

            self.assertNotIn(exp.JSONPathKey, _Aud26AliasedPostgres.generator_class.TRANSFORMS)
            self.assertNotIn(
                exp.JSONPathSubscript, _Aud26AliasedPostgres.generator_class.TRANSFORMS
            )
            self.assertEqual(Postgres.generator_class.TRANSFORMS, parent_transforms_before)
        finally:
            Dialect.classes.pop("_aud26aliasedpostgres", None)


if __name__ == "__main__":
    unittest.main()
