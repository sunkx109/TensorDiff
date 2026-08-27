# SPDX-License-Identifier: Apache-2.0
"""Load tensor dumps and compare them with precision metrics.

A dump is a ``.pt``/``.npz`` file holding a ``{name: tensor}`` dict, or a
directory tree of them. When a directory is loaded, each file's relative
path (sans extension) prefixes its keys, so per-step dumps written by
``tensordiff.dump`` naturally address as ``step0000/<name>``.

A tensor passes when it has no NaN/Inf on either side, cosine similarity
>= ``cos_min``, relative L2 error <= ``rel_max``, and at least ``pass_ratio``
of elements satisfy ``|a - b| <= atol + rtol * |b|``. All metrics are
computed in float64.
"""

from __future__ import annotations

import fnmatch
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

PT_EXTS = (".pt", ".pth")
NPZ_EXTS = (".npz",)
_TINY = 1e-30
_WORST_SHOWN = 5

STATUS_PASS = "PASS"
STATUS_FAIL = "FAIL"


@dataclass
class Tolerance:
    """Pass/fail thresholds; mirrors the tensordiff CLI flags."""

    cos_min: float = 0.999
    rel_max: float = 1e-2
    atol: float = 1e-2
    rtol: float = 1e-2
    pass_ratio: float = 0.99
    rel_eps: float = 1e-6


@dataclass
class Row:
    """Comparison result for one tensor pair."""

    name: str
    status: str
    note: str = ""
    shape: str = ""
    dtype: str = ""
    cos: float = math.nan
    rel_l2: float = math.nan
    max_abs: float = math.nan
    max_rel: float = math.nan
    snr_db: float = math.nan
    pass_ratio: float = math.nan
    bitexact: bool = False
    # Worst diverging elements, [(index_tuple, a, b), ...]; show_worst only.
    worst: list[tuple[tuple[int, ...], float, float]] = field(
        default_factory=list
    )

    @property
    def sort_key(self) -> tuple:
        # Worst first: NaN metrics sink into the bad region.
        cos = -1.0 if math.isnan(self.cos) else self.cos
        rel = math.inf if math.isnan(self.rel_l2) else self.rel_l2
        return (self.status == STATUS_PASS, -cos, rel)


def _torch_to_np(t: torch.Tensor) -> np.ndarray:
    t = t.detach().cpu()
    if t.dtype == torch.bfloat16:
        t = t.to(torch.float32)
    return t.numpy()


def _load_file(path: Path) -> dict[str, np.ndarray]:
    if path.suffix in PT_EXTS:
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(obj, dict):
            raise ValueError(f"{path}: expected a dict, got {type(obj)}")
        return {k: _torch_to_np(v) for k, v in obj.items()}
    if path.suffix in NPZ_EXTS:
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    raise ValueError(f"{path}: unsupported file type {path.suffix}")


def load_dump(path: str | Path) -> dict[str, np.ndarray]:
    """Load a dump file or a directory tree of dump files."""
    root = Path(path)
    if root.is_file():
        return _load_file(root)
    if not root.is_dir():
        raise FileNotFoundError(path)

    out: dict[str, np.ndarray] = {}
    for f in sorted(root.rglob("*")):
        if not f.is_file() or not (
            f.suffix in PT_EXTS or f.suffix in NPZ_EXTS
        ):
            continue
        prefix = f.relative_to(root).with_suffix("")
        for k, v in _load_file(f).items():
            key = f"{prefix.as_posix()}/{k}"
            if key in out:
                print(f"warning: duplicate key {key}, keeping the later file")
            out[key] = v
    return out


def natural_key(name: str) -> list:
    """Sort key ordering layer2 after layer10; safe for mixed names."""
    return [
        (0, int(p)) if p.isdigit() else (1, p)
        for p in re.split(r"(\d+)", name)
    ]


def compare_tensor(
    name: str,
    a: np.ndarray,
    b: np.ndarray,
    tol: Tolerance | None = None,
    show_worst: bool = False,
) -> Row:
    """Compare reference `a` against test `b`; see module docstring."""
    tol = tol or Tolerance()
    row = Row(
        name=name,
        status=STATUS_FAIL,
        shape=f"{list(a.shape)}",
        dtype=f"{a.dtype}|{b.dtype}",
        bitexact=np.array_equal(a, b),
    )
    if a.shape != b.shape:
        row.status = "SHAPE"
        row.note = f"shape {a.shape} vs {b.shape}"
        return row

    bad_a = int(np.sum(~np.isfinite(a)) if a.dtype.kind == "f" else 0)
    bad_b = int(np.sum(~np.isfinite(b)) if b.dtype.kind == "f" else 0)
    if bad_a or bad_b:
        row.status = "NAN"
        row.note = f"non-finite a={bad_a} b={bad_b}"
        return row

    a64 = a.astype(np.float64).ravel()
    b64 = b.astype(np.float64).ravel()
    diff = a64 - b64
    absd = np.abs(diff)
    absb = np.abs(b64)

    row.max_abs = float(absd.max()) if absd.size else 0.0
    denom = np.maximum(absb, tol.rel_eps)
    row.max_rel = float((absd / denom).max()) if absd.size else 0.0

    elem_tol = tol.atol + tol.rtol * absb
    row.pass_ratio = float((absd <= elem_tol).mean()) if absd.size else 1.0

    norm_d = float(np.linalg.norm(diff))
    norm_b = float(np.linalg.norm(b64))
    norm_a = float(np.linalg.norm(a64))
    if norm_d == 0.0:
        row.cos, row.rel_l2, row.snr_db = 1.0, 0.0, math.inf
    else:
        row.cos = float(np.dot(a64, b64) / max(norm_a * norm_b, _TINY))
        row.rel_l2 = norm_d / max(norm_b, _TINY)
        row.snr_db = 20.0 * math.log10(max(norm_b, _TINY) / norm_d)

    reasons = []
    if row.cos < tol.cos_min:
        reasons.append(f"cos {row.cos:.5f} < {tol.cos_min}")
    if row.rel_l2 > tol.rel_max:
        reasons.append(f"rel_l2 {row.rel_l2:.3e} > {tol.rel_max:.3e}")
    if row.pass_ratio < tol.pass_ratio:
        reasons.append(
            f"pass_ratio {row.pass_ratio:.6f} < {tol.pass_ratio}"
        )
    if reasons:
        row.note = "; ".join(reasons)
    else:
        row.status = STATUS_PASS

    if show_worst and not row.bitexact and absd.size:
        k = min(_WORST_SHOWN, absd.size)
        idx = np.argpartition(absd, -k)[-k:]
        idx = idx[np.argsort(-absd[idx])]
        pos = np.unravel_index(idx, a.shape)
        row.worst = [
            (tuple(int(i) for i in p), float(x), float(y))
            for p, x, y in zip(zip(*pos), a64[idx], b64[idx])
        ]
    return row


def normalize_key(key: str, subs: list[list[str]]) -> str:
    """Apply [regex, replacement] pairs to a dump key."""
    for pattern, repl in subs:
        key = re.sub(pattern, repl, key)
    return key


def align_dumps(
    a: dict[str, np.ndarray],
    b: dict[str, np.ndarray],
    pattern: str | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Return (common, only_a, only_b) key lists, optionally filtered."""
    if pattern:
        a = {k: v for k, v in a.items() if fnmatch.fnmatch(k, pattern)}
        b = {k: v for k, v in b.items() if fnmatch.fnmatch(k, pattern)}
    only_a = sorted(set(a) - set(b), key=natural_key)
    only_b = sorted(set(b) - set(a), key=natural_key)
    common = sorted(set(a) & set(b), key=natural_key)
    return common, only_a, only_b


def fmt(value: float, spec: str) -> str:
    """Format a metric, keeping nan/inf readable."""
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf"
    return format(value, spec)
