#!/usr/bin/env python3
"""
Reproduce Figure 3 
The true mask is known in this ELMO simulation (fixed KAT key), so we
compute it directly from the key via P(K||0^32) followed by one LFSR step.

Usage:
  python3 scripts/fig3_Dumbo.py runs/Dumbo runs/Dumbo/results
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from elmo_io import load_traces
from cpa_Dumbo import SBOX, HW, CONST, load_a1, corr


# ---------- ground truth: key -> mask^{1,0} -----------------------------
def lcounter(b):
    return ((b << 1) | (((b & 0x40) >> 6) ^ ((b & 0x20) >> 5))) & 0x7F

def retnuoCl(b):
    b &= 0x7F
    r = 0
    for i in range(7):
        r |= ((b >> i) & 1) << (7 - i)
    return r

def lfsr_step(state):
    s = bytes(state)
    out = bytearray(20)
    out[19] = (((s[0] << 3) | (s[0] >> 5)) & 0xFF) ^ ((s[3] & 1) << 7) ^ (s[13] >> 7)
    for i in range(19):
        out[i] = s[i + 1]
    return bytes(out)

PI160 = [((i * 40) % 159) if i < 159 else 159 for i in range(160)]

def pLayer(state):
    out = bytearray(len(state))
    for k in range(160):
        bit = (state[k // 8] >> (k % 8)) & 1
        out[PI160[k] // 8] |= bit << (PI160[k] % 8)
    return bytes(out)

def spongent_p(state):
    st = bytearray(state)
    IV = 0x75
    for _ in range(80):
        st[0]  ^= IV
        st[19] ^= retnuoCl(IV)
        IV = lcounter(IV)
        for j in range(20):
            st[j] = SBOX[st[j]]
        st = bytearray(pLayer(st))
    return bytes(st)

def true_mask_from_key(key_bytes):
    return lfsr_step(spongent_p(bytes(key_bytes) + b"\x00" * 4))


# ---------- precompute H and per-byte peak sample -----------------------

#weighted model
# W = np.array([0.58, 1.53 ,0.84, 1.05, 0.71 ,0.67, 0.27, 0.6])                                   # 8 weights from fit_weights.py
W = np.load("runs/Dumbo_profiling/weights.npy")
WHW = ((np.arange(256)[:, None] >> np.arange(8)) & 1) @ W   # weighted-HW lookup table

def precompute_H(a1):
    n = a1.shape[0]
    H = np.zeros((n, 20, 256), dtype=np.float32)
    guesses = np.arange(256, dtype=np.uint8)
    for b in range(20):
        x = np.bitwise_xor.outer(a1[:, b], guesses) ^ CONST[b]
        H[:, b, :] = WHW[SBOX[x]].astype(np.float32)
    return H

#HW[SBOX[x]]model
# def precompute_H(a1):
#     """H[j, b, k] = HW(SBox(a1[j,b] ^ k ^ CONST[b]))."""
#     n = a1.shape[0]
#     H = np.zeros((n, 20, 256), dtype=np.float32)
#     guesses = np.arange(256, dtype=np.uint8)
#     for b in range(20):
#         x = np.bitwise_xor.outer(a1[:, b], guesses) ^ CONST[b]
#         H[:, b, :] = HW[SBOX[x]].astype(np.float32)
#     return H

#HW[x] + HW[SBOX[x]]model
# def precompute_H(a1):
#     n = a1.shape[0]
#     H = np.zeros((n, 20, 256), dtype=np.float32)
#     guesses = np.arange(256, dtype=np.uint8)
#     for b in range(20):
#         x = np.bitwise_xor.outer(a1[:, b], guesses) ^ CONST[b]
#         H[:, b, :] = (HW[x] + HW[SBOX[x]]).astype(np.float32)
#     return H


def compute_peaks(H, traces):
    """For each byte, the sample of maximum |rho| for the best guess (full-pool CPA)."""
    peaks = np.zeros(20, dtype=int)
    SIGN = 1
    for b in range(20):
        r = corr(H[:, b, :], traces)                # (256, L)
        # best_guess = int(np.argmax(np.abs(r).max(axis=1)))
        # peaks[b] = int(np.argmax(np.abs(r[best_guess])))
        best_guess = int(np.argmax((SIGN * r).max(axis=1)))
        peaks[b] = int(np.argmax(SIGN * (r[best_guess])))
    return peaks


# ---------- one Monte-Carlo trial ---------------------------------------
def run_trial(idx, H, traces, peaks, window, true_mask):
    """Return (n_wrong, all_in_top4) for this subsample."""
    top4 = np.zeros((20, 4), dtype=np.uint8)
    L = traces.shape[1]
    SIGN = 1

    for b in range(20):
        lo = max(0, peaks[b] - window)
        hi = min(L, peaks[b] + window + 1)
        hb = H[idx, b, :]                          # (N, 256)
        tw = traces[idx, lo:hi]                    # (N, W)
        hc = hb - hb.mean(axis=0)
        tc = tw - tw.mean(axis=0)
        num = hc.T @ tc                            # (256, W)
        den = (np.sqrt((hc ** 2).sum(axis=0))[:, None]
               * np.sqrt((tc ** 2).sum(axis=0))[None, :])
        rho = num / np.maximum(den, 1e-15)
        # score = np.abs(rho).max(axis=1)            # (256,)
        score = (SIGN * rho).max(axis=1) 
        top4[b] = np.argsort(-score)[:4]

    n_wrong = int(sum(int(top4[b, 0]) != int(true_mask[b]) for b in range(20)))
    all_in_top4 = all(int(true_mask[b]) in top4[b].tolist() for b in range(20))
    return n_wrong, all_in_top4


# ---------- main --------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("expdir")
    ap.add_argument("outdir", nargs="?",
                    default=os.path.join(os.path.dirname(__file__), "..", "results"))
    ap.add_argument("--key", default="000102030405060708090a0b0c0d0e0f",
                    help="true key (hex), used to compute true mask^{1,0}")
    ap.add_argument("--true-mask", default=None,
                    help="optional: supply true mask^{1,0} (40 hex chars)")
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--window", type=int, default=300,
                    help="+/- samples per byte around the full-pool peak "
                         "(use very large for full-trace mode)")
    ap.add_argument("--trace-counts",
                    default="25,30,35,40,45,50,55,60,65,70,75,80,85,90,95,100")
    ap.add_argument("--pool-size", type=int, default=None,
                    help="optional cap on the trace pool")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # outdir = args.outdir or os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(args.outdir, exist_ok=True)

    # --- load data ---
    traces = load_traces(args.expdir)
    a1     = load_a1(args.expdir)
    if args.pool_size:
        traces, a1 = traces[:args.pool_size], a1[:args.pool_size]

    pool, L = traces.shape
    print(f"Pool: {pool} traces x {L} samples")

    # --- true mask ---
    true_mask = (bytes.fromhex(args.true_mask) if args.true_mask
                 else true_mask_from_key(bytes.fromhex(args.key)))
    print(f"True mask^{{1,0}} = {true_mask.hex()}")

    # --- precompute H and per-byte peaks ---
    print("Precomputing H and per-byte peak samples ...")
    H = precompute_H(a1)
    peaks = compute_peaks(H, traces)
    print(f"Peaks (sample index per byte): {peaks.tolist()}")

    # --- Monte-Carlo ---
    trace_counts = [int(x) for x in args.trace_counts.split(",")]
    success = {e: np.zeros(len(trace_counts)) for e in range(4)}
    denom   = {e: np.zeros(len(trace_counts), dtype=int) for e in range(4)}
    rng = np.random.default_rng(args.seed)

    for i, N in enumerate(trace_counts):
        N_eff = min(N, pool)
        r_wrong   = np.zeros(args.trials, dtype=int)
        r_recover = np.zeros(args.trials, dtype=bool)

        for t in range(args.trials):
            idx = (rng.choice(pool, size=N_eff, replace=False)
                   if N_eff < pool else np.arange(pool))
            r_wrong[t], r_recover[t] = run_trial(idx, H, traces, peaks,
                                                 args.window, true_mask)

        # CPA only (e=0): all trials
        success[0][i] = np.mean(r_wrong == 0)
        denom[0][i]   = args.trials

        # Exhaustive search (e>=1): exclude hopeless trials
        for e in (1, 2, 3):
            inc = r_recover
            denom[e][i] = int(inc.sum())
            success[e][i] = (float(np.sum(inc & (r_wrong <= e)) / inc.sum())
                             if inc.sum() > 0 else 0.0)

        print(f"N={N}: "
              f"e=0={success[0][i]:.3f}  "
              f"e<=1={success[1][i]:.3f} ({denom[1][i]}/{args.trials})  "
              f"e<=2={success[2][i]:.3f} ({denom[2][i]}/{args.trials})  "
              f"e<=3={success[3][i]:.3f} ({denom[3][i]}/{args.trials})")

    # --- save + plot ---
    np.savez(os.path.join(args.outdir, "fig3_Dumbo_data.npz"),
             trace_counts=trace_counts,
             success={e: success[e] for e in range(4)},
             denom={e: denom[e] for e in range(4)},
             true_mask=np.frombuffer(true_mask, dtype=np.uint8),
             window=args.window, trials=args.trials)

    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    styles = [(0, "0 error", "tab:blue",   "o"),
              (1, "1 error", "tab:orange", "s"),
              (2, "2 errors", "tab:green", "^"),
              (3, "3 errors", "tab:red",   "D")]
    for e, label, color, marker in styles:
        ax.plot(trace_counts, success[e], color=color, marker=marker,
                lw=1.5, ms=6, label=label)
    ax.set_xlabel("number of power traces")
    ax.set_ylabel("success rate")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks(trace_counts)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    ax.set_title(f"Dumbo CPA success vs #traces  ")
    path = os.path.join(args.outdir, "fig3_Dumbo_profiled.png")
    fig.savefig(path, dpi=150)
    print(f"saved {path}")


if __name__ == "__main__":
    main()