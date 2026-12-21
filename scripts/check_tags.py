"""Check an ELMO run: compare the tags in output/printdata.txt with the expected tags.

Usage: python3 check_tags.py <ELMO>/output/printdata.txt <OUTDIR of gen_inputs.py>

A mismatch means the binary did not process the inputs you think it did (wrong data file
in elmodefines.h, wrong -Ntrace, or a broken build), and the traces should not be used.
"""
import os
import sys

import numpy as np


def main():
    printdata, outdir = sys.argv[1], sys.argv[2]
    expected = np.load(os.path.join(outdir, "tags.npy"))
    with open(printdata) as f:
        got = np.array([int(t, 16) for t in f.read().split()], dtype=np.uint8)
    n = len(got) // 8
    if len(got) % 8 or n == 0:
        sys.exit(f"printdata.txt has {len(got)} bytes, expected a multiple of 8")
    got = got[: n * 8].reshape(n, 8)
    bad = np.flatnonzero((got != expected[:n]).any(axis=1))
    print(f"{n} tags checked, {len(bad)} mismatches" + (f" (first at trace {bad[0]})" if len(bad) else ""))
    sys.exit(1 if len(bad) else 0)


if __name__ == "__main__":
    main()
