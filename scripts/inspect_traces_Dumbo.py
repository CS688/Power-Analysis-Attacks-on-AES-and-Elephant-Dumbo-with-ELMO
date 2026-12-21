#!/usr/bin/env python3
"""
Inspect ELMO traces for Elephant-160 / Dumbo.

Checks:
  * trace count/length/range
  * ELMO printed tags vs expected tags from tags.npy
  * determinism: identical A1 blocks should give identical traces
  * optional instruction-log summary if an objdump listing is available
  * plots example traces and a difference trace

Usage:
  python3 inspect_traces_Dumbo.py data/dumbo_cpa [results/] [target/elephant_elmo.list]
"""

import os
import re
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from elmo_io import load_traces, load_asm

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LIST = os.path.join(HERE, "..", "target", "elephant_elmo.list")


def load_a1(expdir):
    """Return uint8 array (N,20) = AD[:,8:28]."""
    p = os.path.join(expdir, "a1.npy")
    if os.path.exists(p):
        return np.load(p).astype(np.uint8)

    p = os.path.join(expdir, "ad.npy")
    if os.path.exists(p):
        return np.load(p)[:, 8:28].astype(np.uint8)

    # Fallback: parse data.txt, 40 bytes/trace = 12 nonce + 28 AD
    vals = []
    with open(os.path.join(expdir, "data.txt")) as f:
        for line in f:
            line = line.strip()
            if line:
                vals.append(int(line, 16))
    arr = np.array(vals, dtype=np.uint8)
    if arr.size % 40 != 0:
        raise ValueError("data.txt does not contain 40 bytes per trace")
    arr = arr.reshape(-1, 40)
    return arr[:, 12 + 8:12 + 28]


def load_expected_tags(expdir):
    p = os.path.join(expdir, "tags.npy")
    if os.path.exists(p):
        return np.load(p).astype(np.uint8)
    return None


def load_output_tags(expdir):
    p = os.path.join(expdir, "output", "printdata.txt")
    if not os.path.exists(p):
        p = os.path.join(expdir, "printdata.txt")
    if not os.path.exists(p):
        return None

    vals = []
    with open(p) as f:
        for line in f:
            for tok in line.split():
                vals.append(int(tok, 16))
    arr = np.array(vals, dtype=np.uint8)
    if arr.size % 8 != 0:
        raise ValueError("printdata byte count is not a multiple of 8")
    return arr.reshape(-1, 8)


def function_ranges(listing):
    """[(start_addr, name)] sorted, from objdump -S output lines like '080002dc <name>:'."""
    funcs = []
    with open(listing) as f:
        for line in f:
            m = re.match(r"^([0-9a-f]{8}) <([^>]+)>:", line)
            if m:
                funcs.append((int(m.group(1), 16), m.group(2)))
    return sorted(funcs)


def func_of(addr, funcs):
    name = "?"
    for start, n in funcs:
        if start > addr:
            break
        name = n
    return name


def main():
    expdir = sys.argv[1]
    outdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "results")
    listing = sys.argv[3] if len(sys.argv) > 3 else DEFAULT_LIST
    os.makedirs(outdir, exist_ok=True)

    report = []

    def say(s=""):
        print(s)
        report.append(s)

    traces = load_traces(expdir)
    a1 = load_a1(expdir)
    n, length = traces.shape

    say(f"Experiment: {expdir}")
    say(f"Traces: {n}, samples per trace: {length}")
    say(f"A1 inputs: {a1.shape[0]} x {a1.shape[1]} bytes")

    expected = load_expected_tags(expdir)
    got = load_output_tags(expdir)
    if expected is not None and got is not None:
        m = min(len(expected), len(got))
        ok = np.all(expected[:m] == got[:m], axis=1)
        say(f"Functional check: {int(ok.sum())}/{m} printed tags match tags.npy")
        if m > 0:
            say(f"  trace 1 tag: got {got[0].tobytes().hex()} expected {expected[0].tobytes().hex()}")
    else:
        say("Functional check skipped: tags.npy or output/printdata.txt missing")

    say(f"Sample value range: min {traces.min():.4f}, max {traces.max():.4f}, "
        f"mean {traces.mean():.4f}")
    varying = np.ptp(traces, axis=0) > 1e-12
    say(f"Samples whose value depends on the data: {int(varying.sum())}/{length}")

    # Determinism: the trigger window depends on A1 (and fixed key), not on nonce.
    _, first_idx, inverse = np.unique(a1, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    dup = [i for i in range(n) if first_idx[inverse[i]] != i]
    if dup:
        i = dup[0]
        j = first_idx[inverse[i]]
        say(f"Determinism: traces {j + 1} and {i + 1} have the same A1; "
            f"max |difference| = {np.abs(traces[i] - traces[j]).max():.3g}")
    else:
        say("Determinism: no duplicate A1 blocks in this experiment")

    # Optional instruction-log inspection.
    if os.path.exists(listing):
        try:
            asm = load_asm(expdir, 1)
            funcs = function_ranges(listing)
            say(f"Executed instructions in trigger window (trace 1): {len(asm)}")
            say("  first: " + " | ".join(
                f"0x{a:08x} {t} [{func_of(a, funcs)}]" for a, t in asm[:3]))
            say("  last:  " + " | ".join(
                f"0x{a:08x} {t} [{func_of(a, funcs)}]" for a, t in asm[-3:]))
            per_func = Counter(func_of(a, funcs) for a, _ in asm)
            say("  instructions per function: " +
                ", ".join(f"{k}={v}" for k, v in per_func.most_common()))
            mnem = Counter(t.split()[0] for _, t in asm)
            say("  most common instructions: " +
                ", ".join(f"{k}={v}" for k, v in mnem.most_common(8)))
        except Exception as e:
            say(f"Instruction-log inspection skipped: {e}")
    else:
        say(f"Instruction-log inspection skipped: listing not found at {listing}")

    with open(os.path.join(outdir,
              f"inspect_{os.path.basename(os.path.normpath(expdir))}.txt"), "w") as f:
        f.write("\n".join(report) + "\n")

    fig, ax = plt.subplots(3, 1, figsize=(10, 8), constrained_layout=True)
    x = np.arange(length)

    for k in range(min(3, n)):
        ax[0].plot(x, traces[k], lw=0.6, label=f"trace {k + 1}")
    ax[0].set(
        title=f"Dumbo ELMO traces: A1 xor mask^1,0 and first-round S-boxes ({length} samples)",
        xlabel="sample index",
        ylabel="modelled power (a.u.)",
    )
    ax[0].legend(loc="upper right")

    z = slice(0, min(150, length))
    for k in range(min(3, n)):
        ax[1].plot(x[z], traces[k, z], marker=".", lw=0.6)
    ax[1].set(title="Zoom: first samples", xlabel="sample index", ylabel="modelled power (a.u.)")

    if n >= 2:
        ax[2].plot(x, traces[0] - traces[1], lw=0.6, color="k")
        ax[2].set(title="Difference trace 1 - trace 2",
                  xlabel="sample index", ylabel="delta power (a.u.)")
    else:
        ax[2].set_title("Need at least two traces for a difference plot")

    path = os.path.join(outdir, "fig_traces_Dumbo.png")
    fig.savefig(path, dpi=150)
    print(f"saved {path}")


if __name__ == "__main__":
    main()