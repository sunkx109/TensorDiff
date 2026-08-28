# SPDX-License-Identifier: Apache-2.0
"""Save tensors from model code so two backends can be compared later.

Usage::

    from tensordiff import dump

    dump(hidden_states, "/data/dumps_gpu/attn_in.pt")             # single tensor
    dump({"q": q, "k": k, "v": v}, "/data/dumps_gpu/attn_io.pt")  # a batch

Install this package on every backend being compared (e.g. NVIDIA GPU and an
in-house chip) and dump the same op args to matching paths; then compare the
two sides with the ``tensordiff`` CLI or :func:`tensordiff.compare`.
Repeated dumps to one path are numbered, not overwritten (``attn.pt``,
``attn.0001.pt``, ...), so a long-running inference keeps every step.

Every tensor is detached and synchronously copied to the host (CPU) before
saving, so source tensors may live on any device (CUDA, a custom
accelerator, ...) and are safe to reuse or free right after the call. This
copy is the dump's only synchronization point: in an async pipeline it
captures whatever the device has already computed at call time.
"""

from __future__ import annotations

import numbers
import threading
from collections.abc import Mapping
from pathlib import Path

import torch

_counts: dict[tuple[str, str], int] = {}
_counts_lock = threading.Lock()


def _target(path: Path, tag: str | None) -> Path:
    """Pick a file name that is not taken yet: ``path``, then
    ``path.0001.ext``, ``path.0002.ext``, ...

    The in-process count per name short-circuits the common first-dump
    case; the existence checks also step over files left by earlier
    processes, so nothing on disk is ever overwritten.
    """
    stem, suffix = path.stem, path.suffix
    if tag:
        stem = f"{stem}.{tag}"
    with _counts_lock:
        key = str(path.parent), stem
        n = _counts.get(key, 0)
        _counts[key] = n + 1
    plain = path.with_name(f"{stem}{suffix}")
    if n == 0 and not plain.exists():
        return plain
    m = max(n, 1)
    while path.with_name(f"{stem}.{m:04d}{suffix}").exists():
        m += 1
    return path.with_name(f"{stem}.{m:04d}{suffix}")


def dump(
    data: torch.Tensor | Mapping[str, torch.Tensor],
    path: str | Path,
    *,
    tag: str | None = None,
) -> Path:
    """Save a tensor or a ``{name: tensor}`` dict to a ``.pt`` file.

    Tensors are detached and copied to CPU first. Plain int/float/bool
    scalars (common in op args) are kept as 0-d tensors; anything else
    raises TypeError. Returns the path written.

    Dumping repeatedly — a long-running inference serving many requests
    — never overwrites: the first write to a path keeps the name as
    given, later ones number it (``attn.pt``, ``attn.0001.pt``, ...).
    Call order is the same on both backends, so ``.0001`` pairs with
    ``.0001``. Pass ``tag`` to choose the discriminator yourself, e.g.
    ``dump(t, ".../attn.pt", tag=f"req{request_id}")`` ->
    ``attn.req17.pt``. For many runs, prefer one directory per run
    (``dumps/run0007/attn.pt``): ``load_dump`` walks directories, so a
    single ``tensordiff gpu/ chip/`` call then compares every run.
    """
    if not isinstance(data, Mapping):
        data = {"tensor": data}
    out = {}
    for name, value in data.items():
        if isinstance(value, torch.Tensor):
            out[name] = value.detach().to("cpu", copy=True)
        elif isinstance(value, numbers.Real):
            out[name] = torch.tensor(value)
        else:
            raise TypeError(
                f"{name!r}: expected a tensor or scalar, "
                f"got {type(value).__name__}"
            )

    path = _target(Path(path), tag)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    return path
