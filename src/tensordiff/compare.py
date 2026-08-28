# SPDX-License-Identifier: Apache-2.0
"""Load tensor dumps and compare them with precision metrics.

A dump is a ``.pt`` file holding a tensor or a ``{name: tensor}`` dict, or
a directory tree of them. When a directory is loaded, each file's relative
path (sans extension) prefixes its keys, so per-op dumps written by
``tensordiff.dump`` naturally address as ``layer3/<name>``.

All metrics are computed in float64 with PyTorch.

A tensor passes when it has no NaN/Inf on either side, cosine similarity
>= ``cos_min``, relative L2 error <= ``rel_max``, and at least ``pass_ratio``
of elements satisfy ``|a - b| <= atol + rtol * |b|``.
"""

from __future__ import annotations

import fnmatch
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import torch

PT_EXTS = (".pt", ".pth")
_TINY = 1e-30
_WORST_SHOWN = 5

STATUS_PASS = "PASS"
STATUS_FAIL = "FAIL"


@dataclass(frozen=True)
class ElemDiff:
    """One element of a tensor pair: values from both sides and the gap."""

    pos: tuple[int, ...]
    a: float
    b: float
    abs_diff: float
    rel_diff: float
    out_of_tol: bool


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
    # Worst diverging elements (show_worst / element_diffs only).
    worst: list[ElemDiff] = field(default_factory=list)

    @property
    def sort_key(self) -> tuple:
        # Worst first: NaN metrics sink into the bad region.
        cos = -1.0 if math.isnan(self.cos) else self.cos
        rel = math.inf if math.isnan(self.rel_l2) else self.rel_l2
        return (self.status == STATUS_PASS, -cos, rel)


def _to_cpu_tensor(t) -> torch.Tensor:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"expected torch.Tensor, got {type(t).__name__}")
    return t.detach().cpu()


def _load_pt_value(v) -> torch.Tensor:
    if not isinstance(v, torch.Tensor):
        raise ValueError(f"expected a tensor under each key, got {type(v).__name__}")
    t = v.detach().cpu()
    if t.dtype == torch.bfloat16:
        # fp32 holds bf16 values exactly, so both sides compare bit-for-bit.
        t = t.to(torch.float32)
    return t


def _load_file(path: Path) -> dict[str, torch.Tensor]:
    if path.suffix not in PT_EXTS:
        raise ValueError(f"{path}: unsupported file type {path.suffix}")
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(obj, torch.Tensor):
        obj = {"tensor": obj}
    if not isinstance(obj, dict):
        raise ValueError(f"{path}: expected a dict of tensors, got {type(obj)}")
    return {k: _load_pt_value(v) for k, v in obj.items()}


def load_dump(path: str | Path) -> dict[str, torch.Tensor]:
    """Load a dump file or a directory tree of dump files."""
    root = Path(path)
    if root.is_file():
        return _load_file(root)
    if not root.is_dir():
        raise FileNotFoundError(path)

    out: dict[str, torch.Tensor] = {}
    for f in sorted(root.rglob("*")):
        if not f.is_file() or f.suffix not in PT_EXTS:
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


def _nonfinite(t: torch.Tensor) -> int:
    """Count NaN/Inf elements in a float tensor; non-float tensors are 0."""
    if t.dtype.is_floating_point:
        return int((~torch.isfinite(t)).sum())
    return 0


def _unravel(indices: torch.Tensor, shape: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
    """Linear indices -> per-dimension index tensors."""
    strides = []
    acc = 1
    for d in reversed(shape):
        strides.append(acc)
        acc *= d
    strides = tuple(reversed(strides))
    rem = indices
    out = []
    for s in strides:
        out.append(rem // s)
        rem = rem % s
    return tuple(out)


def element_diffs(
    a: torch.Tensor,
    b: torch.Tensor,
    tol: Tolerance | None = None,
    n: int = 10,
) -> list[ElemDiff]:
    """Compare two same-shape tensors element by element, worst first.

    Returns up to ``n`` :class:`ElemDiff` entries ordered by descending
    ``|a - b|``. ``rel_diff`` is ``|a - b| / max(|b|, rel_eps)``;
    ``out_of_tol`` marks elements violating the element-wise tolerance
    ``|a - b| <= atol + rtol*|b|`` — or carrying non-finite values.
    """
    tol = tol or Tolerance()
    a = _to_cpu_tensor(a)
    b = _to_cpu_tensor(b)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {list(a.shape)} vs {list(b.shape)}")
    if a.numel() == 0:
        return []
    a64 = a.to(torch.float64).ravel()
    b64 = b.to(torch.float64).ravel()
    absd = (a64 - b64).abs()
    absb = b64.abs()
    _, idx = torch.topk(absd, min(n, absd.numel()))
    pos = _unravel(idx, a.shape)
    per_dim = [p.tolist() for p in pos]  # 0-d tensors give no dims: ()
    out = []
    for j, ii in enumerate(idx.tolist()):
        av, bv = float(a64[ii]), float(b64[ii])
        d = float(absd[ii])
        out.append(ElemDiff(
            pos=tuple(dim[j] for dim in per_dim),
            a=av,
            b=bv,
            abs_diff=d,
            rel_diff=d / max(float(absb[ii]), tol.rel_eps),
            out_of_tol=not (math.isfinite(d)
                            and d <= tol.atol + tol.rtol * float(absb[ii])),
        ))
    return out


def compare_tensor(
    name: str,
    a: torch.Tensor,
    b: torch.Tensor,
    tol: Tolerance | None = None,
    show_worst: bool = False,
) -> Row:
    """Compare reference `a` against test `b`; see module docstring."""
    tol = tol or Tolerance()
    a = _to_cpu_tensor(a)
    b = _to_cpu_tensor(b)
    row = Row(
        name=name,
        status=STATUS_FAIL,
        shape=f"{list(a.shape)}",
        dtype=f"{a.dtype}|{b.dtype}",
        bitexact=torch.equal(a, b),
    )
    if a.shape != b.shape:
        row.status = "SHAPE"
        row.note = f"shape {a.shape} vs {b.shape}"
        return row

    bad_a = _nonfinite(a)
    bad_b = _nonfinite(b)
    if bad_a or bad_b:
        row.status = "NAN"
        row.note = f"non-finite a={bad_a} b={bad_b}"
        return row

    a64 = a.to(torch.float64).ravel()
    b64 = b.to(torch.float64).ravel()
    diff = a64 - b64
    absd = diff.abs()
    absb = b64.abs()

    row.max_abs = float(absd.max()) if absd.numel() else 0.0
    if absd.numel():
        denom = torch.maximum(
            absb, torch.tensor(tol.rel_eps, dtype=torch.float64)
        )
        row.max_rel = float((absd / denom).max())
    else:
        row.max_rel = 0.0

    elem_tol = tol.atol + tol.rtol * absb
    row.pass_ratio = float((absd <= elem_tol).float().mean()) if absd.numel() else 1.0

    norm_d = float(torch.linalg.vector_norm(diff))
    norm_b = float(torch.linalg.vector_norm(b64))
    norm_a = float(torch.linalg.vector_norm(a64))
    if norm_d == 0.0:
        row.cos, row.rel_l2, row.snr_db = 1.0, 0.0, math.inf
    else:
        row.cos = float(torch.dot(a64, b64) / max(norm_a * norm_b, _TINY))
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

    if show_worst and not row.bitexact and absd.numel():
        row.worst = element_diffs(a, b, tol, _WORST_SHOWN)
    return row


def compare(
    a: str | Path | Mapping[str, torch.Tensor],
    b: str | Path | Mapping[str, torch.Tensor],
    tol: Tolerance | None = None,
    *,
    pattern: str | None = None,
    show_worst: bool = False,
) -> dict[str, Row]:
    """Compare two dumps — dump paths or ``{name: tensor}`` dicts — by key.

    Returns ``{name: Row}`` for the keys present on both sides. Keys missing
    on one side are ignored here; inspect them with :func:`align_dumps`.
    """
    def as_dict(x):
        if isinstance(x, (str, Path)):
            return load_dump(x)
        if isinstance(x, Mapping):
            return dict(x)
        raise TypeError(
            f"expected a path or dict, got {type(x).__name__}"
        )

    da, db = as_dict(a), as_dict(b)
    tol = tol or Tolerance()
    common, _, _ = align_dumps(da, db, pattern)
    return {k: compare_tensor(k, da[k], db[k], tol, show_worst) for k in common}


def normalize_key(key: str, subs: list[list[str]]) -> str:
    """Apply [regex, replacement] pairs to a dump key."""
    for pattern, repl in subs:
        key = re.sub(pattern, repl, key)
    return key


def align_dumps(
    a: Mapping[str, torch.Tensor],
    b: Mapping[str, torch.Tensor],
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
