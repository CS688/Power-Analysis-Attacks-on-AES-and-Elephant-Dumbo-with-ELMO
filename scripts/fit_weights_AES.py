#!/usr/bin/env python3
"""
Fit per-bit leakage weights of the first-round AES S-box output, Sbox(p_b XOR k_b),
at each key byte's peak sample in ELMO traces. Companion to cpa.py.

For every key byte b:
  1. find the sample where the TRUE key's HW(Sbox(p xor k)) prediction correlates best
  2. least-squares fit   trace[:, peak] = c + sum_j w_j * bit_j(Sbox(p_b xor k_b))
  3. report the 8 weights and R^2 (how much of that sample the 8 bits explain)
The mean weights are saved to <outdir>/bit_weights_aes.npy.

If --compare points to Dumbo's bit_weights.npy, a bar chart of both weight
vectors (each normalised to its low-nibble mean) is saved as fig_bit_weights.png.

Usage:
  python3 scripts/fit_weights_aes.py runs/cpa results/
  python3 scripts/fit_weights_aes.py runs/cpa results/ --compare runs/Dumbo/results/bit_weights.npy
  python3 scripts/fit_weights_aes.py runs/cpa_profiling results/ --key <hex of the profiling key>
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from elmo_io import HW, KEY, SBOX, load_plaintexts, load_traces


def corr_vec(h, t):
    """Pearson correlation of vector h (N,) with every column of t (N, L) -> (L,)."""
    h = h - h.mean()
    t = t - t.mean(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (h @ t) / (np.sqrt((h ** 2).sum()) * np.sqrt((t ** 2).sum(axis=0)))
    return np.nan_to_num(r)


def bits(v):
    return ((v[:, None] >> np.arange(8)) & 1).astype(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("expdir")
    ap.add_argument("outdir", nargs="?",
                    default=os.path.join(os.path.dirname(__file__), "..", "results"))
    ap.add_argument("--key", default=None,
                    help="hex key used to generate these traces (default: KEY from elmo_io)")
    ap.add_argument("--compare", default=None,
                    help="path to Dumbo bit_weights.npy for a side-by-side plot")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    traces = load_traces(args.expdir).astype(float)
    pts = load_plaintexts(args.expdir)
    key = np.frombuffer(bytes.fromhex(args.key) if args.key else KEY, dtype=np.uint8)
    n, length = traces.shape
    print(f"{args.expdir}: {n} traces x {length} samples, key {key.tobytes().hex()}")
    print("byte  peak   rho(HW)   bit weights w0..w7                               "
          "R^2(bits)  R^2(HW)")

    coefs = []
    for b in range(16):
        y = SBOX[pts[:, b] ^ key[b]]                       # true S-box output
        r = corr_vec(HW[y].astype(float), traces)
        p = int(np.argmax(np.abs(r)))                       # true key's best sample
        t = traces[:, p]

        X = np.c_[np.ones(n), bits(y)]
        c, *_ = np.linalg.lstsq(X, t, rcond=None)
        r2_bits = 1 - (t - X @ c).var() / t.var()
        r2_hw = r[p] ** 2                                   # R^2 of a plain HW fit
        coefs.append(c[1:])
        print(f"{b:4d}  {p:4d}   {r[p]:+.3f}   {np.array2string(c[1:], precision=4, max_line_width=200)}"
              f"   {r2_bits:.3f}      {r2_hw:.3f}")

    coefs = np.array(coefs)
    W = coefs.mean(axis=0)
    rel = W / W[:4].mean()
    spread = W.std() / abs(W.mean())
    print("\nmean bit weights (bit0..bit7):", np.round(W, 4))
    print("relative to low-nibble mean:  ", np.round(rel, 2))
    print(f"high-nibble / low-nibble ratio: {W[4:].mean() / W[:4].mean():.2f}")
    print(f"weight spread (std/mean): {spread:.2f}   (0 = all bits equal, i.e. pure HW)")

    path = os.path.join(args.outdir, "bit_weights_aes.npy")
    np.save(path, W)
    print(f"saved {path}")

    # --- plot: per-byte weights, and optional comparison with Dumbo ---
    ncols = 2 if args.compare else 1
    fig, ax = plt.subplots(1, ncols, figsize=(6 * ncols, 4), constrained_layout=True,
                           squeeze=False)
    ax = ax[0]
    for b in range(16):
        ax[0].plot(range(8), coefs[b] / coefs[b][:4].mean(), color="0.75", lw=0.8)
    ax[0].plot(range(8), rel, color="tab:blue", marker="o", lw=2, label="mean over 16 bytes")
    ax[0].axhline(1, color="k", lw=0.6, ls=":")
    ax[0].set(title="AES: S-box output bit weights (ELMO)",
              xlabel="bit index of S-box output", ylabel="weight / low-nibble mean",
              xticks=range(8))
    ax[0].legend()

    if args.compare:
        Wd = np.load(args.compare)
        reld = Wd / Wd[:4].mean()
        x = np.arange(8)
        ax[1].bar(x - 0.2, rel, 0.4, label="AES")
        ax[1].bar(x + 0.2, reld, 0.4, label="Dumbo")
        ax[1].axhline(1, color="k", lw=0.6, ls=":")
        ax[1].set(title="AES vs Dumbo bit weights (normalised)",
                  xlabel="bit index of S-box output", ylabel="weight / low-nibble mean",
                  xticks=x)
        ax[1].legend()
        print("\n          bit:  " + "  ".join(f"{j:5d}" for j in range(8)))
        print("AES   (rel.):   " + "  ".join(f"{v:5.2f}" for v in rel))
        print("Dumbo (rel.):   " + "  ".join(f"{v:5.2f}" for v in reld))

    fpath = os.path.join(args.outdir, "fig_bit_weights.png")
    fig.savefig(fpath, dpi=150)
    print(f"saved {fpath}")


if __name__ == "__main__":
    main()