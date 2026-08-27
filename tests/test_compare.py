# SPDX-License-Identifier: Apache-2.0
import numpy as np
import torch

from tensordiff import (
    Tolerance,
    compare_tensor,
    dump_tensor,
    flush_dump,
    load_dump,
)


def _make_dumps(tmp_path, monkeypatch, fmt="pt"):
    torch.manual_seed(0)
    base = torch.randn(8, 64, dtype=torch.float32)
    monkeypatch.setenv("TENSORDIFF_DUMP_DIR", str(tmp_path / "ref"))
    monkeypatch.setenv("TENSORDIFF_DUMP_FORMAT", fmt)
    dump_tensor("bitexact", base.clone())
    dump_tensor("close", base + 1e-4 * torch.randn(8, 64))
    dump_tensor("far", base + torch.randn(8, 64))
    dump_tensor("bf16", base.to(torch.bfloat16))
    flush_dump()

    monkeypatch.setenv("TENSORDIFF_DUMP_DIR", str(tmp_path / "test"))
    dump_tensor("bitexact", base.clone())
    dump_tensor("close", base.clone())
    dump_tensor("far", base.clone())
    dump_tensor("bf16", base.to(torch.bfloat16).float())  # bf16 -> fp32
    dump_tensor("extra_on_test", torch.zeros(2))
    flush_dump()
    return load_dump(tmp_path / "ref"), load_dump(tmp_path / "test")


def test_roundtrip_and_key_namespace(tmp_path, monkeypatch):
    ref, test = _make_dumps(tmp_path, monkeypatch)
    assert set(ref) == {
        "step0000/bitexact",
        "step0000/close",
        "step0000/far",
        "step0000/bf16",
    }
    assert "step0000/extra_on_test" in test


def test_bitexact_and_close_pass(tmp_path, monkeypatch):
    ref, test = _make_dumps(tmp_path, monkeypatch)
    row = compare_tensor("bitexact", ref["step0000/bitexact"],
                         test["step0000/bitexact"])
    assert row.status == "PASS"
    assert row.bitexact and row.max_abs == 0.0

    row = compare_tensor("close", ref["step0000/close"],
                         test["step0000/close"])
    assert row.status == "PASS"
    assert row.rel_l2 < 1e-3


def test_diverging_tensor_fails_with_reasons(tmp_path, monkeypatch):
    ref, test = _make_dumps(tmp_path, monkeypatch)
    row = compare_tensor("far", ref["step0000/far"], test["step0000/far"],
                         show_worst=True)
    assert row.status == "FAIL"
    assert "cos" in row.note
    assert len(row.worst) == 5
    assert all(x != y for _, x, y in row.worst)


def test_bf16_widened_on_load_compares_exactly(tmp_path, monkeypatch):
    ref, test = _make_dumps(tmp_path, monkeypatch)
    # ref holds bf16, test holds the same values as fp32; both load as fp32.
    row = compare_tensor("bf16", ref["step0000/bf16"], test["step0000/bf16"])
    assert row.status == "PASS"
    assert row.bitexact
    assert row.max_abs == 0.0


def test_shape_mismatch_and_nan(tmp_path):
    a = np.zeros((4, 8), dtype=np.float32)
    row = compare_tensor("s", a, np.zeros((2, 8), dtype=np.float32))
    assert row.status == "SHAPE"

    row = compare_tensor("n", a, np.full((4, 8), np.nan, dtype=np.float32))
    assert row.status == "NAN"


def test_npz_format_roundtrip(tmp_path, monkeypatch):
    _make_dumps(tmp_path, monkeypatch, fmt="npz")
    ref = load_dump(tmp_path / "ref")
    test = load_dump(tmp_path / "test")
    row = compare_tensor("bf16", ref["step0000/bf16"], test["step0000/bf16"])
    assert row.status == "PASS"


def test_noop_without_env(monkeypatch):
    monkeypatch.delenv("TENSORDIFF_DUMP_DIR", raising=False)
    dump_tensor("never", torch.zeros(2))  # must not raise or write
    assert flush_dump() == []


def test_strict_tolerance_can_fail_close_pair(tmp_path, monkeypatch):
    ref, test = _make_dumps(tmp_path, monkeypatch)
    tol = Tolerance(cos_min=1.0 - 1e-9, rel_max=1e-9,
                    atol=1e-9, rtol=1e-9, pass_ratio=1.0)
    row = compare_tensor("close", ref["step0000/close"],
                         test["step0000/close"], tol)
    assert row.status == "FAIL"
