#!/usr/bin/env python3
"""
CPA against Dumb.

Target:
  first permutation during absorption of associated-data block A1,
  i.e. recovery of mask_K^{1,0} byte-by-byte.

Leakage model:
  HW( SBox( (A1[i] xor k) xor const_i ) )
  const_0 = 0x75, const_19 = 0xAE, all other const_i = 0.

Outputs in results/:
  cpa_mask.npy
  cpa_Dumbo_summary.txt
  fig_cpa_Dumbo.png

Usage:
  python3 cpa_Dumbo.py runs/Dumbo runs/Dumbo/results [--noise SIGMA] [--seed 0]
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from elmo_io import load_traces


# Spongent 8-bit S-box, exactly as in ref/spongent.c
SBOX = np.array([
    0xee, 0xed, 0xeb, 0xe0, 0xe2, 0xe1, 0xe4, 0xef, 0xe7, 0xea, 0xe8, 0xe5, 0xe9, 0xec, 0xe3, 0xe6,
    0xde, 0xdd, 0xdb, 0xd0, 0xd2, 0xd1, 0xd4, 0xdf, 0xd7, 0xda, 0xd8, 0xd5, 0xd9, 0xdc, 0xd3, 0xd6,
    0xbe, 0xbd, 0xbb, 0xb0, 0xb2, 0xb1, 0xb4, 0xbf, 0xb7, 0xba, 0xb8, 0xb5, 0xb9, 0xbc, 0xb3, 0xb6,
    0x0e, 0x0d, 0x0b, 0x00, 0x02, 0x01, 0x04, 0x0f, 0x07, 0x0a, 0x08, 0x05, 0x09, 0x0c, 0x03, 0x06,
    0x2e, 0x2d, 0x2b, 0x20, 0x22, 0x21, 0x24, 0x2f, 0x27, 0x2a, 0x28, 0x25, 0x29, 0x2c, 0x23, 0x26,
    0x1e, 0x1d, 0x1b, 0x10, 0x12, 0x11, 0x14, 0x1f, 0x17, 0x1a, 0x18, 0x15, 0x19, 0x1c, 0x13, 0x16,
    0x4e, 0x4d, 0x4b, 0x40, 0x42, 0x41, 0x44, 0x4f, 0x47, 0x4a, 0x48, 0x45, 0x49, 0x4c, 0x43, 0x46,
    0xfe, 0xfd, 0xfb, 0xf0, 0xf2, 0xf1, 0xf4, 0xff, 0xf7, 0xfa, 0xf8, 0xf5, 0xf9, 0xfc, 0xf3, 0xf6,
    0x7e, 0x7d, 0x7b, 0x70, 0x72, 0x71, 0x74, 0x7f, 0x77, 0x7a, 0x78, 0x75, 0x79, 0x7c, 0x73, 0x76,
    0xae, 0xad, 0xab, 0xa0, 0xa2, 0xa1, 0xa4, 0xaf, 0xa7, 0xaa, 0xa8, 0xa5, 0xa9, 0xac, 0xa3, 0xa6,
    0x8e, 0x8d, 0x8b, 0x80, 0x82, 0x81, 0x84, 0x8f, 0x87, 0x8a, 0x88, 0x85, 0x89, 0x8c, 0x83, 0x86,
    0x5e, 0x5d, 0x5b, 0x50, 0x52, 0x51, 0x54, 0x5f, 0x57, 0x5a, 0x58, 0x55, 0x59, 0x5c, 0x53, 0x56,
    0x9e, 0x9d, 0x9b, 0x90, 0x92, 0x91, 0x94, 0x9f, 0x97, 0x9a, 0x98, 0x95, 0x99, 0x9c, 0x93, 0x96,
    0xce, 0xcd, 0xcb, 0xc0, 0xc2, 0xc1, 0xc4, 0xcf, 0xc7, 0xca, 0xc8, 0xc5, 0xc9, 0xcc, 0xc3, 0xc6,
    0x3e, 0x3d, 0x3b, 0x30, 0x32, 0x31, 0x34, 0x3f, 0x37, 0x3a, 0x38, 0x35, 0x39, 0x3c, 0x33, 0x36,
    0x6e, 0x6d, 0x6b, 0x60, 0x62, 0x61, 0x64, 0x6f, 0x67, 0x6a, 0x68, 0x65, 0x69, 0x6c, 0x63, 0x66,
], dtype=np.uint8)

HW = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)

# Round-0 counter XOR applied before the S-box layer.
CONST = np.zeros(20, dtype=np.uint8)
CONST[0] = 0x75       # IV
CONST[19] = 0xAE      # retnuoCl(0x75)


def load_a1(expdir):
    """Return uint8 array (N,20) = AD[:,8:28]."""
    p = os.path.join(expdir, "a1.npy")
    if os.path.exists(p):
        return np.load(p).astype(np.uint8)

    p = os.path.join(expdir, "ad.npy")
    if os.path.exists(p):
        return np.load(p)[:, 8:28].astype(np.uint8)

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


def corr(h, t):
    """Pearson correlation of each column of h (N,G) with each column of t (N,L)."""
    h = h - h.mean(axis=0)
    t = t - t.mean(axis=0)
    num = h.T @ t
    den = np.outer(np.sqrt((h ** 2).sum(axis=0)),
                   np.sqrt((t ** 2).sum(axis=0)))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = num / den
    return np.nan_to_num(r)


def hypotheses(a_byte, const):
    """
    Return (N,256) Hamming-weight predictions for one mask byte.

    a_byte: (N,) uint8 = A1[:, i]
    const:  uint8 = round-0 counter byte for this position
    """
    guesses = np.arange(256, dtype=np.uint8)
    x = np.bitwise_xor.outer(a_byte, guesses) ^ const
    return HW[SBOX[x]]
# def hypotheses(a_byte, const):
#     guesses = np.arange(256, dtype=np.uint8)
#     x = np.bitwise_xor.outer(a_byte, guesses) ^ const
#     return HW[x] + HW[SBOX[x]]          # model B + model A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("expdir")
    ap.add_argument("outdir", nargs="?",
                    default=os.path.join(os.path.dirname(__file__), "..", "results"))
    ap.add_argument("--noise", type=float, default=0.0,
                    help="std of added Gaussian noise (a.u.)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    traces = load_traces(args.expdir)
    a1 = load_a1(args.expdir)

    if args.noise > 0:
        traces = traces + np.random.default_rng(args.seed).normal(
            0, args.noise, traces.shape)

    n, length = traces.shape
    if a1.shape[0] != n:
        raise ValueError(f"traces N={n} but A1 N={a1.shape[0]}")

    tag = f"_noise{args.noise:g}" if args.noise > 0 else ""

    lines = [
        f"CPA on Dumbo {args.expdir}: {n} traces x {length} samples",
        f"model HW(SBox((A1[i] xor mask[i]) xor const_i)), const_0=0x75, const_19=0xae, "
        f"noise sigma={args.noise:g}",
        "byte  best  max|rho|  second  margin  peak sample",
    ]

    recovered = []
    rho0 = None
    best0 = None

    cand_rank = np.zeros((20, 4), dtype=np.uint8)
    for b in range(20):
        h = hypotheses(a1[:, b], CONST[b])
        r = corr(h, traces)
        score = np.abs(r).max(axis=1)

        order = np.argsort(-score)
        best = int(order[0])
        second = int(order[1])
        peak = int(np.argmax(np.abs(r[best])))
        recovered.append(best)
        cand_rank[b] = order[:4].astype(np.uint8)
        lines.append(
            f"{b:4d}  0x{best:02x}  {score[best]:8.4f}  "
            f"0x{second:02x}  {score[best] - score[second]:7.4f}  {peak:11d}"
        )

        if b == 0:
            rho0 = r
            best0 = best
    np.save(os.path.join(args.outdir, f"cpa_candidates{tag}.npy"), cand_rank)

    mask = bytes(recovered)
    lines.append(f"recovered mask_K^1,0 = {mask.hex()}")

    np.save(os.path.join(args.outdir, f"cpa_mask{tag}.npy"),
            np.array(recovered, dtype=np.uint8))

    # Convergence plot for byte 0: best vs second-best max|rho|.
    steps = np.unique(np.linspace(10, n, 40).astype(int))
    h0 = hypotheses(a1[:, 0], CONST[0])
    best_c, second_c = [], []
    for m in steps:
        s = np.abs(corr(h0[:m], traces[:m])).max(axis=1)
        ss = np.sort(s)[::-1]
        best_c.append(ss[0])
        second_c.append(ss[1])

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(args.outdir, f"cpa_Dumbo_summary{tag}.txt"), "w") as f:
        f.write(text + "\n")

    fig, ax = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    x = np.arange(length)

    for g in range(256):
        if g != best0:
            ax[0].plot(x, rho0[g], color="0.75", lw=0.4)
    ax[0].plot(x, rho0[best0], color="tab:red", lw=0.8,
               label=f"best guess 0x{best0:02x}")
    ax[0].set(
        title=f"Dumbo CPA, mask byte 0, model HW(SBox((A1[0] xor k) xor 0x75)), {n} traces"
              + (f", noise sigma={args.noise:g}" if args.noise else " (noise-free)"),
        xlabel="sample index",
        ylabel="Pearson correlation rho",
    )
    ax[0].plot([], [], color="0.75", label="255 other guesses")
    ax[0].legend(loc="upper right")

    ax[1].plot(steps, best_c, color="tab:red", marker=".", label="best guess")
    ax[1].plot(steps, second_c, color="0.4", marker=".", label="second best")
    ax[1].set(
        title="Mask byte 0: max |rho| over all samples vs number of traces",
        xlabel="number of traces",
        ylabel="max |rho|",
    )
    ax[1].legend()

    path = os.path.join(args.outdir, f"fig_cpa_Dumbo{tag}.png")
    fig.savefig(path, dpi=150)
    print(f"saved {path}")


if __name__ == "__main__":
    main()