"""SIMD against scalar, as plain text, from the benches' Markdown.

`python3 summary.py results.md`: how many times faster the path the
CPU runs is than the scalar one, in cache and over a longer pass;
then a `halfvec` row's exact distance read in place against copied
to `f32` first. Takes whole outputs only; exits 1 if a bench's rows
are missing, or if the distance kernel reads no halves (every CI
runner's does).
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
    """(path, in cache, longer pass) per kernel; `None` for a
    `halfvec` distance whose kernel reads no halves."""
    found = {}

    def add(kernel, path, scalar, simd, cols):
        near, far = (float(scalar[c]) / float(simd[c]) for c in cols)
        found.setdefault(kernel, (path, near, far))

    best = re.search(r"; best: (.+)", text)
    reads = re.search(r"distance kernel: (.+?)\. `copied`", text)
    for head, rows in tables(text):
        if head[:3] == ["path", "op", "L1 pair"]:
            by = {(r[0].split(" (")[0], r[1]): r for r in rows}
            for op in ("l2_sq", "dot", "cosine"):
                add(f"distance {op}", best[1], by["scalar", op],
                    by["dispatched", op], (2, 3))
        elif head[:2] == ["path", "normalize, 8 vectors"]:
            by = {r[0].split(" (")[0]: r for r in rows}
            add("normalize", best[1], by["scalar"], by["dispatched"],
                (1, 2))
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
        elif head == ["op", "path", "L1", "stream", "vs copied"]:
            by = {(r[0], r[1]): r for r in rows}
            for op in ("l2_sq", "dot", "cosine"):
                if by[op, "in place"][2] == "-":
                    found.setdefault(f"halfvec {op}", None)
                else:
                    add(f"halfvec {op}", reads[1], by[op, "copied"],
                        by[op, "in place"], (2, 3))
    return found


SECTIONS = [
    ("SIMD speedup over scalar, 768-d (1.00x: no gain)", [
        "distance l2_sq",
        "distance dot",
        "distance cosine",
        "normalize",
        "popcount, one code at a time",
        "block scan",
        "FP16::ne_bytes_to_f32s",
        "FP16::from_f32s",
        "E3M4::to_f32s",
        "E3M4::from_f32s",
    ]),
    ("A halfvec row's distance read in place, over copied to f32 first,"
     " 768-d", [
        "halfvec l2_sq",
        "halfvec dot",
        "halfvec cosine",
    ]),
]


def main():
    with open(sys.argv[1]) as f:
        found = speedups(f.read())
    for title, kernels in SECTIONS:
        print(f"{title}\n")
        print(f"{'kernel':<30}{'path':<20}{'in cache':>9}{'long pass':>11}")
        for kernel in kernels:
            if found.get(kernel):
                path, near, far = found[kernel]
                path = path.replace("`", "")
                print(f"{kernel:<30}{path:<20}{near:>8.2f}x{far:>10.2f}x")
            elif kernel in found:
                print(f"{kernel:<30}the distance kernel reads no halves")
            else:
                print(f"{kernel:<30}missing from the output")
        print()
    return any(not found.get(k) for _, ks in SECTIONS for k in ks)


if __name__ == "__main__":
    sys.exit(main())
