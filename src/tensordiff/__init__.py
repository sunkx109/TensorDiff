# SPDX-License-Identifier: Apache-2.0
"""tensordiff: tensor dumping and cross-backend precision comparison."""

from tensordiff.compare import (
    ElemDiff,
    Row,
    Tolerance,
    align_dumps,
    compare,
    compare_tensor,
    element_diffs,
    load_dump,
    natural_key,
    normalize_key,
)
from tensordiff.dump import dump

__version__ = "0.3.0"

__all__ = [
    "ElemDiff",
    "Row",
    "Tolerance",
    "align_dumps",
    "compare",
    "compare_tensor",
    "dump",
    "element_diffs",
    "load_dump",
    "natural_key",
    "normalize_key",
    "__version__",
]
