# SPDX-License-Identifier: Apache-2.0
"""Command-line interface: ``tensordiff <reference_dump> <test_dump>``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tensordiff.compare import (
    STATUS_FAIL,
    STATUS_PASS,
    ElemDiff,
    Row,
    Tolerance,
    align_dumps,
    compare_tensor,
    element_diffs,
    fmt,
    load_dump,
    natural_key,
    normalize_key,
)


def print_table(
    shown: list[Row],
    elements: dict[str, list[ElemDiff]] | None = None,
) -> None:
    name_w = min(max((len(r.name) for r in shown), default=4), 44)
    header = (
        f"{'tensor':<{name_w}}  {'shape':<16}  {'cos':>8}  {'rel_l2':>9}  "
        f"{'max_abs':>9}  {'max_rel':>9}  {'pass%':>7}  {'snr_dB':>7}  status"
    )
    print(header)
    print("-" * len(header))
    # highlight out-of-tolerance elements only on a real terminal
    red = "\033[31m" if sys.stdout.isatty() else ""
    reset = "\033[0m" if red else ""
    for r in shown:
        name = r.name if len(r.name) <= name_w else "..." + r.name[-(name_w - 3):]
        print(
            f"{name:<{name_w}}  {r.shape:<16}  {fmt(r.cos, '8.5f'):>8}  "
            f"{fmt(r.rel_l2, '9.3e'):>9}  {fmt(r.max_abs, '9.3e'):>9}  "
            f"{fmt(r.max_rel, '9.3e'):>9}  "
            f"{fmt(r.pass_ratio * 100, '7.3f'):>7}  "
            f"{fmt(r.snr_db, '7.1f'):>7}  {r.status}"
        )
        if r.note:
            print(f"{'':<{name_w}}  -> {r.note}")
        for e in r.worst:
            print(f"{'':<{name_w}}     @{e.pos}: a={e.a:.6g} b={e.b:.6g}")
        elems = (elements or {}).get(r.name)
        if elems:
            print(f"{'':<{name_w}}    {'index':<18}  {'a':>12}  {'b':>12}  "
                  f"{'|a-b|':>12}  {'rel_err':>10}")
            for e in elems:
                mark = "  <<< out of tol" if e.out_of_tol else ""
                line = (f"{'':<{name_w}}    {str(e.pos):<18}  {e.a:>12.6g}  "
                        f"{e.b:>12.6g}  {e.abs_diff:>12.6g}  "
                        f"{e.rel_diff:>10.3g}{mark}")
                print(red + line + reset if e.out_of_tol else line)
    if not shown:
        print("(no tensors matched)")


def write_report(
    rows: list[Row],
    only_a: list[str],
    only_b: list[str],
    args: argparse.Namespace,
    path: Path,
) -> None:
    lines = [
        "# Tensor dump comparison",
        "",
        f"- A (reference): `{args.dump_a}`",
        f"- B (test): `{args.dump_b}`",
        f"- cos_min={args.cos_min}, rel_max={args.rel_max}, "
        f"atol={args.atol}, rtol={args.rtol}, "
        f"pass_ratio={args.pass_ratio}",
        "",
        f"- compared: {len(rows)}, "
        f"pass: {sum(r.status == STATUS_PASS for r in rows)}, "
        f"fail: {sum(r.status != STATUS_PASS for r in rows)}",
        f"- only in A: {len(only_a)}, only in B: {len(only_b)}",
        "",
        "| tensor | shape | dtype | cos | rel_l2 | max_abs | max_rel |"
        " pass_ratio | snr_dB | bitexact | status | note |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(rows, key=lambda r: r.sort_key):
        lines.append(
            f"| `{r.name}` | {r.shape} | {r.dtype} | {fmt(r.cos, '.6f')} | "
            f"{fmt(r.rel_l2, '.3e')} | {fmt(r.max_abs, '.3e')} | "
            f"{fmt(r.max_rel, '.3e')} | {fmt(r.pass_ratio, '.6f')} | "
            f"{fmt(r.snr_db, '.1f')} | {r.bitexact} | {r.status} |"
            f" {r.note.replace('|', '/')} |"
        )
    for title, keys in (("Only in A", only_a), ("Only in B", only_b)):
        if keys:
            lines += ["", f"## {title}", *[f"- `{k}`" for k in keys]]
    path.write_text("\n".join(lines) + "\n")
    print(f"\nreport written to {path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compare two tensor dumps and report per-tensor "
                    "precision metrics.",
    )
    p.add_argument("dump_a", nargs="?", help="reference dump (e.g. NVIDIA)")
    p.add_argument("dump_b", nargs="?", help="test dump (e.g. chip)")
    p.add_argument("--cos-min", type=float, default=0.999,
                   help="min cosine similarity (default 0.999)")
    p.add_argument("--rel-max", type=float, default=1e-2,
                   help="max relative L2 error (default 1e-2)")
    p.add_argument("--atol", type=float, default=1e-2,
                   help="element-wise atol for pass_ratio (default 1e-2)")
    p.add_argument("--rtol", type=float, default=1e-2,
                   help="element-wise rtol for pass_ratio (default 1e-2)")
    p.add_argument("--pass-ratio", type=float, default=0.99,
                   help="min fraction of in-tolerance elements (default 0.99)")
    p.add_argument("--rel-eps", type=float, default=1e-6,
                   help="denominator floor for max_rel (default 1e-6)")
    p.add_argument("--pattern", default=None,
                   help="fnmatch filter applied to both sides")
    p.add_argument("--key-sub", nargs=2, action="append", default=[],
                   metavar=("REGEX", "REPL"),
                   help="regex substitution applied to keys on both sides; "
                        "repeatable, applied in order")
    p.add_argument("--top", type=int, default=30,
                   help="rows to show, worst first (0 = all, default 30)")
    p.add_argument("--elements", type=int, default=0,
                   help="per-element a/b table under each FAILing tensor, "
                        "worst N elements each (default 0 = off)")
    p.add_argument("--sort", choices=["metric", "name"], default="metric",
                   help="row order (default metric, worst first)")
    p.add_argument("--report", type=Path, default=None,
                   help="write a markdown report to this path")
    p.add_argument("--strict", action="store_true",
                   help="also fail on keys present on only one side")
    p.add_argument("--verbose", action="store_true",
                   help="show worst diverging elements per tensor")
    p.add_argument("--list-only", action="store_true",
                   help="print the contents of dump_a and exit")
    args = p.parse_args()

    if args.list_only:
        if not args.dump_a:
            p.error("--list-only needs a dump path")
    elif not (args.dump_a and args.dump_b):
        p.error("need two dump paths (or --list-only <dump>)")
    return args


def main() -> int:
    args = parse_args()

    if args.list_only:
        tensors = load_dump(args.dump_a)
        print(f"{args.dump_a}: {len(tensors)} tensors")
        for k in sorted(tensors, key=natural_key):
            v = tensors[k]
            dtype = str(v.dtype).replace("torch.", "")
            print(f"  {k:<60} {str(list(v.shape)):<20} {dtype}")
        return 0

    a_all = {normalize_key(k, args.key_sub): v
             for k, v in load_dump(args.dump_a).items()}
    b_all = {normalize_key(k, args.key_sub): v
             for k, v in load_dump(args.dump_b).items()}
    common, only_a, only_b = align_dumps(a_all, b_all, args.pattern)

    tol = Tolerance(
        cos_min=args.cos_min,
        rel_max=args.rel_max,
        atol=args.atol,
        rtol=args.rtol,
        pass_ratio=args.pass_ratio,
        rel_eps=args.rel_eps,
    )
    rows = [compare_tensor(k, a_all[k], b_all[k], tol, args.verbose)
            for k in common]

    print(f"A: {args.dump_a} ({len(a_all)} tensors)")
    print(f"B: {args.dump_b} ({len(b_all)} tensors)")
    print()
    key_func = natural_key if args.sort == "name" else (lambda r: r.sort_key)
    shown = sorted(rows, key=key_func)
    if args.top:
        shown = shown[: args.top]
    elements = None
    if args.elements:
        elements = {
            r.name: element_diffs(a_all[r.name], b_all[r.name], tol,
                                  args.elements)
            for r in shown
            if r.status == STATUS_FAIL
        }
    print_table(shown, elements)

    n_pass = sum(r.status == STATUS_PASS for r in rows)
    print()
    print(f"== compared {len(rows)}, pass {n_pass}, "
          f"fail {len(rows) - n_pass}; only-A {len(only_a)}, "
          f"only-B {len(only_b)}")
    for title, keys in (("only in A", only_a), ("only in B", only_b)):
        for k in keys[:20]:
            print(f"  {title}: {k}")
        if len(keys) > 20:
            print(f"  {title}: ... and {len(keys) - 20} more")

    if args.report:
        write_report(rows, only_a, only_b, args, args.report)

    failed = any(r.status != STATUS_PASS for r in rows)
    if args.strict and (only_a or only_b):
        failed = True
    print(f"OVERALL: {'FAIL' if failed else 'PASS'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
