"""Part 1, steps 3-4: validate an ELMO run and inspect the trace format / trigger window.

  * functional check: ELMO ciphertexts (printbyte) == reference AES (Python 'cryptography')
  * trace count and length, determinism (identical inputs -> identical traces)
  * executed-instruction log: first/last instructions of the trigger window and which
    functions (from target/aes_elmo.list) the window covers
  * figure: example traces and the difference between two traces

Usage: python3 scripts/inspect_traces.py data/cpa [results/]
"""
import os
import re
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from elmo_io import (aes_encrypt_reference, load_asm, load_ciphertexts, load_plaintexts,
                     load_traces)

HERE = os.path.dirname(os.path.abspath(__file__))
LIST = os.path.join(HERE, "..", "target", "AES","aes_elmo.list")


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
    os.makedirs(outdir, exist_ok=True)
    report = []

    def say(s=""):
        print(s)
        report.append(s)

    traces = load_traces(expdir)
    pts = load_plaintexts(expdir)
    cts = load_ciphertexts(expdir)
    ref = aes_encrypt_reference(pts)
    n, length = traces.shape

    say(f"Experiment: {expdir}")
    say(f"Traces: {n}, samples per trace: {length} (all traces have equal length)")
    say(f"Functional check: {np.sum(np.all(cts == ref, axis=1))}/{len(cts)} ciphertexts match reference AES")
    say(f"  trace 1: pt {pts[0].tobytes().hex()} -> ct {cts[0].tobytes().hex()}")
    say(f"Sample value range: min {traces.min():.4f}, max {traces.max():.4f}, "
        f"mean {traces.mean():.4f} (modelled differential voltage, arbitrary units)")
    varying = np.ptp(traces, axis=0) > 1e-12
    say(f"Samples whose value depends on the data (differ between traces): {np.sum(varying)}/{length}")
    with open(os.path.join(expdir, "nonprofiledindexes", "indextrace00001.txt")) as f:
        nonprof = [int(v) - 1 for v in f.read().split()]      # file is 1-based
    say(f"Samples from non-profiled instructions (modelled with zero operands -> constant): "
        f"{len(nonprof)}/{length}; data-dependent among them: {int(np.sum(varying[nonprof]))}")

    # Determinism: identical plaintexts must give bit-identical traces (ELMO is noise-free).
    _, first_idx, inverse = np.unique(pts, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    dup = [i for i in range(n) if first_idx[inverse[i]] != i]
    if dup:
        i = dup[0]
        j = first_idx[inverse[i]]
        say(f"Determinism: traces {j + 1} and {i + 1} have the same plaintext; "
            f"max |difference| = {np.abs(traces[i] - traces[j]).max():.3g}")

    asm = load_asm(expdir, 1)
    funcs = function_ranges(LIST)
    say(f"Executed instructions in trigger window (trace 1): {len(asm)}")
    say("  first: " + " | ".join(f"0x{a:08x} {t} [{func_of(a, funcs)}]" for a, t in asm[:3]))
    say("  last:  " + " | ".join(f"0x{a:08x} {t} [{func_of(a, funcs)}]" for a, t in asm[-3:]))
    per_func = Counter(func_of(a, funcs) for a, _ in asm)
    say("  instructions per function: " + ", ".join(f"{k}={v}" for k, v in per_func.most_common()))
    mnem = Counter(t.split()[0] for _, t in asm)
    say("  most common instructions: " + ", ".join(f"{k}={v}" for k, v in mnem.most_common(8)))

    with open(os.path.join(outdir, f"inspect_{os.path.basename(os.path.normpath(expdir))}.txt"), "w") as f:
        f.write("\n".join(report) + "\n")

    fig, ax = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    x = np.arange(length)
    for k in range(3):
        ax[0].plot(x, traces[k], lw=0.6, label=f"trace {k + 1}")
    ax[0].set(title=f"ELMO simulated traces of one AES-128 encryption (Cortex-M0 model), {length} samples",
              xlabel="sample index (≈ clock cycle inside trigger window)", ylabel="modelled power")
    ax[0].legend(loc="upper right")
    z = slice(0, 150)
    for k in range(3):
        ax[1].plot(x[z], traces[k, z], marker=".", lw=0.6)
    ax[1].set(title="The first 150 samples",
              xlabel="sample index", ylabel="modelled power")
    # ax[2].plot(x, traces[0] - traces[1], lw=0.6, color="k")
    # ax[2].set(title="Difference trace 1 − trace 2 (only data-dependent samples differ; no noise)",
    #           xlabel="sample index", ylabel="Δ power")
    path = os.path.join(outdir, "fig_traces.png")
    fig.savefig(path, dpi=150)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
