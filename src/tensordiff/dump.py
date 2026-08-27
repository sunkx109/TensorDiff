# SPDX-License-Identifier: Apache-2.0
"""Tensor dumper for cross-backend precision debugging.

Activation is controlled by ``TENSORDIFF_DUMP_DIR``: when unset, every call
is a no-op so dump hooks can stay in model code at near-zero cost. Install
this package on every backend being compared (e.g. NVIDIA GPU and an
in-house chip) so all sides emit the same dump format.

Env vars:
    TENSORDIFF_DUMP_DIR: output directory. Empty/unset disables dumping.
    TENSORDIFF_DUMP_FORMAT: "pt" (default) or "npz" for numpy-only runtimes.
    TENSORDIFF_DUMP_DTYPE: optional cast before saving, e.g. "float32"
        (needed for npz, which cannot hold bfloat16).

Usage inside model code::

    from tensordiff import dump_tensor, flush_dump

    def forward(self, hidden_states, ...):
        ...
        dump_tensor(f"layer.{self.layer_idx}.attn_out", attn_out, step=step)

Dumps land in ``<TENSORDIFF_DUMP_DIR>/step{N:04d}.pt``, one file per forward
step holding a ``{name: tensor}`` dict. A step switch or an explicit
``flush_dump()`` writes the file.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

_DUMP_DIR_ENV = "TENSORDIFF_DUMP_DIR"
_FORMAT_ENV = "TENSORDIFF_DUMP_FORMAT"
_DTYPE_ENV = "TENSORDIFF_DUMP_DTYPE"

# {step: {name: cpu tensor}}
_buffers: dict[int, dict[str, torch.Tensor]] = {}
_last_step: int | None = None
_warned_names: set[str] = set()


def dump_tensor(name: str, tensor: torch.Tensor, step: int = 0) -> None:
    """Record `tensor` under `name` for the given forward `step`.

    No-op unless ``TENSORDIFF_DUMP_DIR`` is set. Passing a non-tensor logs a
    one-time warning and is ignored.
    """
    dump_dir = os.environ.get(_DUMP_DIR_ENV, "")
    if not dump_dir:
        return

    if not isinstance(tensor, torch.Tensor):
        if name not in _warned_names:
            _warned_names.add(name)
            logger.warning(
                "dump_tensor(%s) got %s, expected torch.Tensor; skipped",
                name,
                type(tensor).__name__,
            )
        return

    global _last_step
    if _last_step is not None and step != _last_step:
        # A new forward started: write out everything from the previous one.
        flush_dump()
    _last_step = step

    if name in _buffers.get(step, {}) and name not in _warned_names:
        _warned_names.add(name)
        logger.warning("dump_tensor(%s) dumped twice in step %d", name, step)

    t = tensor.detach()
    if t.device.type != "cpu":
        t = t.to("cpu")
    dtype_name = os.environ.get(_DTYPE_ENV, "")
    if dtype_name:
        t = t.to(getattr(torch, dtype_name))
    _buffers.setdefault(step, {})[name] = t


def flush_dump() -> list[Path]:
    """Write all buffered steps to disk and clear the buffer."""
    dump_dir = os.environ.get(_DUMP_DIR_ENV, "")
    if not dump_dir or not _buffers:
        return []

    out_dir = Path(dump_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_npz = os.environ.get(_FORMAT_ENV, "pt").lower() == "npz"

    paths = []
    for step in sorted(_buffers):
        tensors = _buffers[step]
        if use_npz:
            import numpy as np

            path = out_dir / f"step{step:04d}.npz"
            arrays = {}
            for k, v in tensors.items():
                if v.dtype == torch.bfloat16:
                    # numpy has no bfloat16; fp32 holds bf16 values exactly.
                    v = v.to(torch.float32)
                arrays[k] = v.numpy()
            np.savez(path, **arrays)
        else:
            path = out_dir / f"step{step:04d}.pt"
            torch.save(tensors, path)
        paths.append(path)
        logger.info("Dumped %d tensors to %s", len(tensors), path)

    _buffers.clear()
    return paths
