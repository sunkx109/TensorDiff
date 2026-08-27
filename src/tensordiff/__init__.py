# SPDX-License-Identifier: Apache-2.0
"""tensordiff: tensor dumping and cross-backend precision comparison."""

from tensordiff.compare import (
    Row,
    Tolerance,
    align_dumps,
    compare_tensor,
    load_dump,
    natural_key,
    normalize_key,
)
from tensordiff.dump import dump_tensor, flush_dump

__version__ = "0.1.0"

__all__ = [
    "Row",
    "Tolerance",
    "align_dumps",
    "compare_tensor",
    "dump_tensor",
    "flush_dump",
    "load_dump",
    "natural_key",
    "normalize_key",
    "__version__",
]
