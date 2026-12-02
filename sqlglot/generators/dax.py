from __future__ import annotations

from sqlglot import generator


class DAXGenerator(generator.Generator):
    SUPPORTS_COTH = True
    AFTER_HAVING_MODIFIER_TRANSFORMS = generator.AFTER_HAVING_MODIFIER_TRANSFORMS
