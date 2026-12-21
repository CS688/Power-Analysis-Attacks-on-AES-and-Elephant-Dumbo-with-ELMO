"""Part 1, step 5: fixed-vs-random Welch t-test (TVLA) on ELMO traces.

The tvla experiment interleaves fixed-plaintext traces (label 1) and random-plaintext traces
(label 0) in random order. For every sample the Welch t-statistic is computed; |t| > 4.5 is the
usual TVLA threshold for first-order leakage.

Control: a random-vs-random test (the random class split in two halves by an independent,
fixed-seed coin) must NOT exceed the threshold; this checks that the test itself is sound.

Outputs (in results/): fig_tvla.png, tvla_summary.txt

Usage: python3 scripts/tvla.py data/tvla [results/] [--noise SIGMA]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from elmo_io import load_traces

THRESHOLD = 4.5


EPS = 1e-12   # ELMO values are ~0.01-0.1; smaller differences are floating-point round-off


def welch_t(a, b):
    ma, mb = a.mean(axis=0), b.mean(axis=0)
    va, vb = a.var(axis=0, ddof=1), b.var(axis=0, ddof=1)
    den = np.sqrt(va / len(a) + vb / len(b))
    with np.errstate(invalid="ignore", divide="ignore"):
        t = (ma - mb) / den
    # Noise-free simulation: where both classes are constant, the variances are pure round-off
    # (~1e-35) and t would be round-off/round-off. Set t = 0 if the constants are equal (no
    # evidence) and +-inf if they differ (perfect separation).
    const = (np.ptp(a, axis=0) < EPS) & (np.ptp(b, axis=0) < EPS)
    same = np.abs(ma - mb) < EPS
    t[const & same] = 0.0
    t[const & ~same] = np.sign(ma - mb)[const & ~same] * np.inf
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("expdir")
    ap.add_argument("outdir", nargs="?", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    ap.add_argument("--noise", type=float, default=0.0, help="std of added Gaussian noise (a.u.)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    traces = load_traces(args.expdir)
    labels = np.load(os.path.join(args.expdir, "labels.npy"))
    rng = np.random.default_rng(args.seed)
    if args.noise > 0:
        traces = traces + rng.normal(0, args.noise, traces.shape)
    tag = f"_noise{args.noise:g}" if args.noise > 0 else ""
    fixed, rand = traces[labels == 1], traces[labels == 0]

    t_fvr = welch_t(fixed, rand)
    split = rng.integers(0, 2, size=len(rand)).astype(bool)
    t_rvr = welch_t(rand[split], rand[~split])

    def stats(t):
        finite = np.abs(t[np.isfinite(t)])
        return (int(np.sum(np.abs(t) > THRESHOLD)), int(np.sum(np.isinf(t))),
                float(finite.max()) if finite.size else 0.0)

    n_f, inf_f, max_f = stats(t_fvr)
    n_r, inf_r, max_r = stats(t_rvr)
    text = (f"TVLA on {args.expdir}: {len(fixed)} fixed + {len(rand)} random traces, "
            f"{traces.shape[1]} samples, added noise sigma = {args.noise:g}\n"
            f"fixed vs random : {n_f} samples with |t| > {THRESHOLD} ({inf_f} infinite), max finite |t| = {max_f:.1f}\n"
            f"random vs random: {n_r} samples with |t| > {THRESHOLD} ({inf_r} infinite), max finite |t| = {max_r:.2f}"
            f"  (control, split {split.sum()}/{(~split).sum()})")
    print(text)
    with open(os.path.join(args.outdir, f"tvla_summary{tag}.txt"), "w") as f:
        f.write(text + "\n")

    fig, ax = plt.subplots(2, 1, figsize=(10, 6.5), constrained_layout=True)
    x = np.arange(traces.shape[1])
    cap = 200.0
    ax[0].plot(x, np.clip(np.nan_to_num(t_fvr, posinf=cap, neginf=-cap), -cap, cap), lw=0.5)
    ax[0].set(title=f"Fixed vs random Welch t-test, {len(fixed)} + {len(rand)} ELMO traces"
                    + (f", noise σ={args.noise:g}" if args.noise else f" (noise-free; |t| clipped at {cap:g})"),
              xlabel="sample index", ylabel="t")
    ax[1].plot(x, t_rvr, lw=0.5, color="tab:green")
    ax[1].set(title="Control: random vs random (no leakage expected)", xlabel="sample index", ylabel="t",
              ylim=(-8, 8))
    for a in ax:
        for s in (THRESHOLD, -THRESHOLD):
            a.axhline(s, color="tab:red", ls="--", lw=0.8)
    ax[0].plot([], [], color="tab:red", ls="--", label="±4.5 threshold")
    ax[0].legend(loc="upper right")
    path = os.path.join(args.outdir, f"fig_tvla{tag}.png")
    fig.savefig(path, dpi=150)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
