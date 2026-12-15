"""SIMD against scalar, as plain text, from the benches' Markdown.

`python3 summary.py results.md`: how many times faster the path the
CPU runs is than the scalar one, in cache and over a longer pass.
Takes whole outputs only; exits 1 if a bench's rows are missing.
"""

import re
import sys


def tables(text):
    """Every Markdown table: (header cells, rows of cells)."""
    out, table = [], []
    for line in [*text.splitlines(), ""]:
        if line.startswith("|"):
            table.append([c.strip() for c in line.strip("|\n").split("|")])
        elif table:
            out.append((table[0], table[2:]))
            table = []
    return out


def speedups(text):
    """(kernel, path, in cache, longer pass) per kernel."""
    found = {}

    def add(kernel, path, scalar, simd, cols):
        near, far = (float(scalar[c]) / float(simd[c]) for c in cols)
        found.setdefault(kernel, (path, near, far))

    best = re.search(r"; best: (.+)", text)
    for head, rows in tables(text):
        if head[:3] == ["path", "op", "L1 pair"]:
            by = {(r[0].split(" (")[0], r[1]): r for r in rows}
            for op in ("l2_sq", "dot", "cosine"):
                add(f"distance {op}", best[1], by["scalar", op],
                    by["dispatched", op], (2, 3))
        elif head[:2] == ["path", "1024 codes (96 KB)"]:
            add("popcount, one code at a time", rows[-1][0], rows[0],
                rows[-1], (1, 3))
        elif head[:3] == ["path", "record-major, 1024 rec", "block, 1024 rec"]:
            # The first of these tables is 768-d; `add` keeps it.
            add("block scan", rows[-1][0], rows[0], rows[-1], (2, 6))
        elif head[-1] == "vs one by one":
            one = next(r for r in rows if r[0].startswith("one by one"))
            fn, path = rows[-1][0].split(": ")
            add(fn.strip("`"), path.split(",")[0], one, rows[-1], (1, 2))
        elif head[:2] == ["step", "path"]:
            for scalar, simd in zip(rows[::2], rows[1::2]):
                add(f"f8unit {scalar[0]}", simd[1], scalar, simd, (2, 3))
    return found


KERNELS = [
    "distance l2_sq",
    "distance dot",
    "distance cosine",
    "popcount, one code at a time",
    "block scan",
    "halves_to_f32",
    "f32_to_halves",
    "f8unit encode",
    "f8unit decode",
]


def main():
    with open(sys.argv[1]) as f:
        found = speedups(f.read())
    print("SIMD speedup over scalar, 768-d (1.00x: no gain)\n")
    print(f"{'kernel':<30}{'path':<20}{'in cache':>9}{'long pass':>11}")
    for kernel in KERNELS:
        if kernel in found:
            path, near, far = found[kernel]
            path = path.replace("`", "")
            print(f"{kernel:<30}{path:<20}{near:>8.2f}x{far:>10.2f}x")
        else:
            print(f"{kernel:<30}missing from the output")
    return any(k not in found for k in KERNELS)


if __name__ == "__main__":
    sys.exit(main())
