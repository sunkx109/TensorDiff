# SPDX-License-Identifier: Apache-2.0
import torch

from tensordiff import (
    ElemDiff,
    Row,
    Tolerance,
    compare,
    compare_tensor,
    dump,
    element_diffs,
    load_dump,
)


def _make_dumps(tmp_path):
    torch.manual_seed(0)
    base = torch.randn(8, 64, dtype=torch.float32)
    dump({
        "bitexact": base.clone(),
        "close": base + 1e-4 * torch.randn(8, 64),
        "far": base + torch.randn(8, 64),
        "bf16": base.to(torch.bfloat16),
    }, tmp_path / "ref" / "step0000.pt")
    dump({
        "bitexact": base.clone(),
        "close": base.clone(),
        "far": base.clone(),
        "bf16": base.to(torch.bfloat16).float(),  # bf16 -> fp32
        "extra_on_test": torch.zeros(2),
    }, tmp_path / "test" / "step0000.pt")
    return load_dump(tmp_path / "ref"), load_dump(tmp_path / "test")


def test_roundtrip_and_key_namespace(tmp_path):
    ref, test = _make_dumps(tmp_path)
    assert set(ref) == {
        "step0000.0000/bitexact",
        "step0000.0000/close",
        "step0000.0000/far",
        "step0000.0000/bf16",
    }
    assert "step0000.0000/extra_on_test" in test


def test_bitexact_and_close_pass(tmp_path):
    ref, test = _make_dumps(tmp_path)
    row = compare_tensor("bitexact", ref["step0000.0000/bitexact"],
                         test["step0000.0000/bitexact"])
    assert row.status == "PASS"
    assert row.bitexact and row.max_abs == 0.0

    row = compare_tensor("close", ref["step0000.0000/close"],
                         test["step0000.0000/close"])
    assert row.status == "PASS"
    assert row.rel_l2 < 1e-3


def test_diverging_tensor_fails_with_reasons(tmp_path):
    ref, test = _make_dumps(tmp_path)
    row = compare_tensor("far", ref["step0000.0000/far"], test["step0000.0000/far"],
                         show_worst=True)
    assert row.status == "FAIL"
    assert "cos" in row.note
    assert len(row.worst) == 5
    assert all(e.a != e.b for e in row.worst)
    assert all(row.worst[i].abs_diff >= row.worst[i + 1].abs_diff
               for i in range(len(row.worst) - 1))


def test_bf16_widened_on_load_compares_exactly(tmp_path):
    ref, test = _make_dumps(tmp_path)
    # ref holds bf16, test holds the same values as fp32; both load as fp32.
    row = compare_tensor("bf16", ref["step0000.0000/bf16"], test["step0000.0000/bf16"])
    assert row.status == "PASS"
    assert row.bitexact
    assert row.max_abs == 0.0


def test_single_tensor_dump_roundtrips(tmp_path):
    t = torch.arange(12, dtype=torch.float16).reshape(3, 4)
    p = dump(t, tmp_path / "x.pt")
    assert p.name == "x.0000.pt"
    assert torch.equal(load_dump(p)["tensor"], t)


def test_dump_scalar_op_args(tmp_path):
    p = dump({"scale": 1.25, "heads": 8, "q": torch.zeros(2)},
             tmp_path / "x.pt")
    loaded = load_dump(p)
    assert float(loaded["scale"]) == 1.25 and loaded["scale"].numel() == 1
    assert float(loaded["heads"]) == 8.0


def test_shape_mismatch_and_nan(tmp_path):
    a = torch.zeros((4, 8), dtype=torch.float32)
    row = compare_tensor("s", a, torch.zeros((2, 8), dtype=torch.float32))
    assert row.status == "SHAPE"

    row = compare_tensor("n", a, torch.full((4, 8), torch.nan,
                                            dtype=torch.float32))
    assert row.status == "NAN"


def test_compare_over_paths_and_dicts(tmp_path):
    ref, test = _make_dumps(tmp_path)
    rows = compare(tmp_path / "ref", tmp_path / "test")
    assert rows["step0000.0000/bitexact"].status == "PASS"
    assert rows["step0000.0000/close"].status == "PASS"
    assert rows["step0000.0000/far"].status == "FAIL"
    # keys only on one side are not compared
    assert "step0000.0000/extra_on_test" not in rows

    # same result when fed dicts, optionally filtered by pattern
    rows = compare(ref, test, pattern="step0000.0000/f*")
    assert set(rows) == {"step0000.0000/far"}


def test_noop_dump_still_needs_a_tensor():
    try:
        dump("not a tensor", "/tmp/tensordiff_must_not_write.pt")
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError")


def test_strict_tolerance_can_fail_close_pair(tmp_path):
    ref, test = _make_dumps(tmp_path)
    tol = Tolerance(cos_min=1.0 - 1e-9, rel_max=1e-9,
                    atol=1e-9, rtol=1e-9, pass_ratio=1.0)
    row = compare_tensor("close", ref["step0000.0000/close"],
                         test["step0000.0000/close"], tol)
    assert row.status == "FAIL"


def test_dump_snapshots_cpu_source(tmp_path):
    t = torch.randn(4)
    expected = t.clone()
    p = dump({"x": t}, tmp_path / "d" / "x.pt")
    t.mul_(100)  # in-place mutation after the dump must not corrupt it
    loaded = load_dump(p)["x"]
    assert torch.equal(loaded, expected)


def test_dump_detaches_grad_tensor(tmp_path):
    t = torch.randn(4, requires_grad=True)
    p = dump({"x": t}, tmp_path / "d" / "x.pt")
    loaded = load_dump(p)["x"]
    assert not loaded.requires_grad
    assert torch.equal(loaded, t.detach())


def test_dump_repeats_are_numbered_not_overwritten(tmp_path):
    dump(torch.zeros(2), tmp_path / "x.pt")
    dump(torch.ones(2), tmp_path / "x.pt")
    assert sorted(p.name for p in tmp_path.glob("x*")) == [
        "x.0000.pt", "x.0001.pt",
    ]
    assert torch.equal(load_dump(tmp_path / "x.0000.pt")["tensor"],
                       torch.zeros(2))
    assert torch.equal(load_dump(tmp_path / "x.0001.pt")["tensor"],
                       torch.ones(2))


def test_dump_steps_over_files_from_previous_processes(tmp_path):
    (tmp_path / "x.0000.pt").touch()
    (tmp_path / "x.0001.pt").touch()
    assert dump(torch.zeros(2), tmp_path / "x.pt").name == "x.0002.pt"


def test_dump_tag_discriminates(tmp_path):
    dump(torch.zeros(2), tmp_path / "layer3.pt", tag="req42")
    p = dump(torch.ones(2), tmp_path / "layer3.pt", tag="req42")
    assert (tmp_path / "layer3.req42.0000.pt").exists()
    assert p.name == "layer3.req42.0001.pt"
    # a different tag counts independently
    assert dump(torch.zeros(3), tmp_path / "layer3.pt",
                tag="req43").name == "layer3.req43.0000.pt"


def test_dump_counting_is_per_path(tmp_path):
    dump(torch.zeros(1), tmp_path / "a.pt")
    dump(torch.zeros(1), tmp_path / "b.pt")
    assert dump(torch.ones(1), tmp_path / "a.pt").name == "a.0001.pt"
    assert (tmp_path / "b.0000.pt").exists()


def test_element_diffs_orders_and_flags():
    a = torch.zeros(4)
    b = torch.tensor([0.0, 0.005, 0.5, 5.0])  # |a-b|: 0, 5e-3, 0.5, 5
    tol = Tolerance(atol=1e-2, rtol=1e-2)
    rows = element_diffs(a, b, tol, n=3)
    # worst |a-b| first, capped at n
    assert [e.pos[0] for e in rows] == [3, 2, 1]
    assert rows[0].abs_diff == 5.0
    # only the two elements outside atol+rtol*|b| are flagged
    assert [e.out_of_tol for e in rows] == [True, True, False]
    assert rows[0].rel_diff == 1.0  # 5 / max(|b|, eps)
    assert isinstance(rows[0], ElemDiff)

    # n above numel is fine; scalars give a 0-d position
    assert len(element_diffs(a, b, tol, n=100)) == 4
    one = element_diffs(torch.tensor(1.0), torch.tensor(2.0), tol)
    assert one[0].pos == () and one[0].out_of_tol

    try:
        element_diffs(torch.zeros(2), torch.zeros(3), tol)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError on shape mismatch")


def test_print_table_marks_out_of_tol_elements(capsys):
    from tensordiff.cli import print_table

    row = Row(name="x", status="FAIL", shape="[2]",
              note="rel_l2 1e+00 > 1e-02")
    elems = [ElemDiff(pos=(0,), a=0.0, b=1.0, abs_diff=1.0, rel_diff=1.0,
                      out_of_tol=True),
             ElemDiff(pos=(1,), a=0.0, b=0.001, abs_diff=0.001,
                      rel_diff=1.0, out_of_tol=False)]
    print_table([row], {"x": elems})
    out = capsys.readouterr().out
    assert "index" in out and "|a-b|" in out
    assert out.count("<<< out of tol") == 1
    assert "\033[" not in out  # no ANSI when stdout is not a tty
