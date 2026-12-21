#!/usr/bin/env python3
"""
Per-byte diagnostics for the Dumbo CPA (companion to fig3_Dumbo.py).

For every byte b of mask_K^{1,0} and every trace count N it reports:
  * per-byte success rate   P(correct key is ranked 1st)
  * top-4 rate              P(correct key is in the top 4)   (what exhaustive search needs)
  * rank of the correct key (0 = best, 255 = worst): mean / median / worst
It also runs one CPA on the full trace pool and reports, per byte, the correct
key's peak correlation, the best wrong key's peak correlation, and the margin.

It uses the same scoring as fig3_Dumbo.run_trial (max |rho| in a +/- window
around each byte's peak) and the same random subsamples (same --seed), so the
numbers line up with your Figure 3.

Usage:
  python3 scripts/per_byte_Dumbo.py runs/Dumbo runs/Dumbo/results
  python3 scripts/per_byte_Dumbo.py runs/Dumbo runs/Dumbo/results --window 1000000   # full-trace mode
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from elmo_io import load_traces
from cpa_Dumbo import load_a1, corr
from fig3_Dumbo import true_mask_from_key, precompute_H, compute_peaks


# ---------- scoring (same as fig3_Dumbo.run_trial) ----------------------
def byte_scores(idx, H, traces, peak, window, b):
    """Return score[k] = max_t |rho_{k,t}| for byte b on traces idx."""
    L = traces.shape[1]
    lo, hi = max(0, peak - window), min(L, peak + window + 1)
    hb = H[idx, b, :]                                   # (N, 256)
    tw = traces[idx, lo:hi]                             # (N, W)
    hc = hb - hb.mean(axis=0)
    tc = tw - tw.mean(axis=0)
    num = hc.T @ tc                                     # (256, W)
    den = (np.sqrt((hc ** 2).sum(axis=0))[:, None]
           * np.sqrt((tc ** 2).sum(axis=0))[None, :])
    rho = num / np.maximum(den, 1e-15)
    return np.abs(rho).max(axis=1)                      # (256,)


def rank_of(score, true_k):
    """0 = correct key has the highest score. Ties count against the correct key."""
    return int(np.sum(score >= score[true_k]) - 1)


# ---------- full-pool diagnostic ----------------------------------------
def full_pool_report(H, traces, peaks, true_mask):
    """CPA on all traces, whole trace length: how well separated is each byte?"""
    rows = []
    for b in range(20):
        r = np.abs(corr(H[:, b, :], traces))            # (256, L)
        per_key = r.max(axis=1)                         # (256,)
        tk = int(true_mask[b])
        wrong = per_key.copy(); wrong[tk] = -1
        best_wrong = int(np.argmax(wrong))
        rows.append(dict(
            byte=b,
            true_key=tk,
            rank_full=rank_of(per_key, tk),
            rho_true=float(per_key[tk]),
            t_true=int(np.argmax(r[tk])),
            best_wrong_key=best_wrong,
            rho_best_wrong=float(per_key[best_wrong]),
            margin=float(per_key[tk] - per_key[best_wrong]),
            window_peak=int(peaks[b]),
            # does the window used in the trials sit on the correct key's peak?
            window_on_true_peak=bool(int(np.argmax(r[tk])) == int(peaks[b])),
        ))
    return rows


# ---------- main --------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("expdir")
    ap.add_argument("outdir", nargs="?",
                    default=os.path.join(os.path.dirname(__file__), "..", "results"))
    ap.add_argument("--key", default="000102030405060708090a0b0c0d0e0f")
    ap.add_argument("--true-mask", default=None)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--window", type=int, default=300)
    ap.add_argument("--trace-counts",
                    default="25,30,35,40,45,50,55,60,65,70,75,80,85,90,95,100")
    ap.add_argument("--pool-size", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rank-at", type=int, default=30,
                    help="trace count used for the rank boxplot")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # --- load data (same as fig3_Dumbo.py) ---
    traces = load_traces(args.expdir)
    a1 = load_a1(args.expdir)
    if args.pool_size:
        traces, a1 = traces[:args.pool_size], a1[:args.pool_size]
    pool, L = traces.shape
    print(f"Pool: {pool} traces x {L} samples")

    true_mask = (bytes.fromhex(args.true_mask) if args.true_mask
                 else true_mask_from_key(bytes.fromhex(args.key)))
    tm = np.frombuffer(true_mask, dtype=np.uint8)
    print(f"True mask^{{1,0}} = {true_mask.hex()}")

    H = precompute_H(a1)
    peaks = compute_peaks(H, traces)

    # --- 1. full-pool separation per byte ---
    full = full_pool_report(H, traces, peaks, tm)
    print("\nFull-pool CPA (all traces, whole trace):")
    print(" byte  true  rank  rho_true  @t      best_wrong  rho_wrong  margin   window_on_true_peak")
    for r in full:
        print(f"  {r['byte']:2d}   0x{r['true_key']:02x}  {r['rank_full']:4d}  "
              f"{r['rho_true']:.3f}   {r['t_true']:<6d}  0x{r['best_wrong_key']:02x}        "
              f"{r['rho_best_wrong']:.3f}      {r['margin']:+.3f}   {r['window_on_true_peak']}")

    # --- 2. Monte-Carlo ranks, same subsamples as fig3_Dumbo.py ---
    trace_counts = [int(x) for x in args.trace_counts.split(",")]
    ranks = np.zeros((len(trace_counts), args.trials, 20), dtype=np.int16)
    rng = np.random.default_rng(args.seed)

    for i, N in enumerate(trace_counts):
        N_eff = min(N, pool)
        for t in range(args.trials):
            idx = (rng.choice(pool, size=N_eff, replace=False)
                   if N_eff < pool else np.arange(pool))
            for b in range(20):
                s = byte_scores(idx, H, traces, peaks[b], args.window, b)
                ranks[i, t, b] = rank_of(s, int(tm[b]))
        print(f"N={N} done")

    succ = (ranks == 0).mean(axis=1)          # (nN, 20)
    top4 = (ranks < 4).mean(axis=1)           # (nN, 20)
    mean_rank = ranks.mean(axis=1)            # (nN, 20)
    med_rank = np.median(ranks, axis=1)
    worst_rank = ranks.max(axis=1)

    # sanity check: product of per-byte rates vs. observed all-20-correct rate
    all_ok = (ranks == 0).all(axis=2).mean(axis=1)
    prod = succ.prod(axis=1)

    print("\nPer-byte success rate (correct key ranked 1st):")
    print("   N  " + " ".join(f"{b:5d}" for b in range(20)) + "   all20  prod")
    for i, N in enumerate(trace_counts):
        print(f" {N:3d}  " + " ".join(f"{v:5.2f}" for v in succ[i])
              + f"   {all_ok[i]:.3f}  {prod[i]:.3f}")

    print("\nMean rank of correct key (0 = best):")
    print("   N  " + " ".join(f"{b:5d}" for b in range(20)))
    for i, N in enumerate(trace_counts):
        print(f" {N:3d}  " + " ".join(f"{v:5.1f}" for v in mean_rank[i]))

    worst_bytes = np.argsort(succ.mean(axis=0))[:5]
    print(f"\nHardest bytes (lowest average success): {worst_bytes.tolist()}")

    # --- save ---
    np.savez(os.path.join(args.outdir, "per_byte_Dumbo_data.npz"),
             trace_counts=trace_counts, ranks=ranks, success=succ, top4=top4,
             mean_rank=mean_rank, median_rank=med_rank, worst_rank=worst_rank,
             true_mask=tm, peaks=peaks, window=args.window, trials=args.trials)

    with open(os.path.join(args.outdir, "per_byte_Dumbo.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["N", "byte", "success_top1", "success_top4",
                    "mean_rank", "median_rank", "worst_rank"])
        for i, N in enumerate(trace_counts):
            for b in range(20):
                w.writerow([N, b, f"{succ[i, b]:.4f}", f"{top4[i, b]:.4f}",
                            f"{mean_rank[i, b]:.2f}", f"{med_rank[i, b]:.1f}",
                            int(worst_rank[i, b])])

    with open(os.path.join(args.outdir, "per_byte_Dumbo_fullpool.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(full[0].keys()))
        w.writeheader(); w.writerows(full)

    # --- plots ---
    # (a) heatmap of per-byte success rate
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    im = ax.imshow(succ.T, aspect="auto", cmap="viridis", vmin=0, vmax=1, origin="lower")
    ax.set_xticks(range(len(trace_counts))); ax.set_xticklabels(trace_counts)
    ax.set_yticks(range(20))
    ax.set_xlabel("number of power traces"); ax.set_ylabel("byte index i")
    ax.set_title("Per-byte success rate (correct key ranked 1st)")
    for i in range(len(trace_counts)):
        for b in range(20):
            ax.text(i, b, f"{succ[i, b]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if succ[i, b] < 0.6 else "black")
    fig.colorbar(im, ax=ax, label="success rate")
    fig.savefig(os.path.join(args.outdir, "per_byte_success.png"), dpi=150)
    plt.close(fig)

    # (b) rank distribution per byte at one trace count
    j = trace_counts.index(args.rank_at) if args.rank_at in trace_counts else 0
    fig, ax = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
    ax.boxplot([ranks[j, :, b] for b in range(20)], positions=range(20), widths=0.6,
               flierprops=dict(markersize=3))
    ax.axhline(3.5, color="tab:red", ls="--", lw=1, label="top-4 limit")
    ax.set_yscale("symlog", linthresh=4)
    ax.set_ylim(-0.3, 300)
    ax.set_xlabel("byte index i"); ax.set_ylabel("rank of correct key (0 = best)")
    ax.set_title(f"Rank of the correct key per byte, N = {trace_counts[j]} traces, "
                 f"{args.trials} trials")
    ax.legend(loc="upper right")
    fig.savefig(os.path.join(args.outdir, "per_byte_rank.png"), dpi=150)
    plt.close(fig)

    # (c) full-pool correct vs best wrong correlation
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    x = np.arange(20)
    ax.bar(x - 0.2, [r["rho_true"] for r in full], 0.4, label="correct key")
    ax.bar(x + 0.2, [r["rho_best_wrong"] for r in full], 0.4, label="best wrong key")
    ax.set_xticks(x); ax.set_xlabel("byte index i"); ax.set_ylabel("max |ρ|")
    ax.set_title(f"Full-pool CPA ({pool} traces): peak correlation per byte")
    ax.legend()
    fig.savefig(os.path.join(args.outdir, "per_byte_fullpool_corr.png"), dpi=150)
    plt.close(fig)

    print(f"\nSaved results and plots to {args.outdir}")


if __name__ == "__main__":
    main()
