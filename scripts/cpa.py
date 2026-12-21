"""Part 1, step 5: correlation power analysis (CPA) on the first AES round of ELMO traces.

Leakage model: Hamming weight of the first-round S-box output, HW(SBOX[p_b XOR k]), for each key
byte b and each of the 256 key guesses k. Pearson correlation is computed for every sample;
the guess with the highest max |rho| over the window is the CPA result.

Outputs (in results/):
  fig_cpa.png   (a) rho vs sample for key byte 0, all guesses grey, correct key red
                (b) max|rho| of correct key vs best wrong guess as a function of #traces
  cpa_summary.txt  recovered key, rank of the correct key byte, peak sample for every byte

Usage: python3 scripts/cpa.py runs/cpa [results/] [--noise SIGMA]
  --noise adds Gaussian noise (fixed seed) to the noise-free ELMO traces, as a robustness check.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from elmo_io import HW, KEY, SBOX, load_plaintexts, load_traces


def corr(h, t):
    """Pearson correlation of each column of h (N, G) with each column of t (N, L) -> (G, L)."""
    h = h - h.mean(axis=0)
    t = t - t.mean(axis=0)
    num = h.T @ t
    den = np.outer(np.sqrt((h ** 2).sum(axis=0)), np.sqrt((t ** 2).sum(axis=0)))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = num / den
    return np.nan_to_num(r)          # constant samples (zero variance) -> correlation 0


def hypotheses(pt_byte):
    guesses = np.arange(256, dtype=np.uint8)
    return HW[SBOX[np.bitwise_xor.outer(pt_byte, guesses)]]   # (N, 256)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("expdir")
    ap.add_argument("outdir", nargs="?", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    ap.add_argument("--noise", type=float, default=0.0, help="std of added Gaussian noise (a.u.)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    traces = load_traces(args.expdir)
    pts = load_plaintexts(args.expdir)
    if args.noise > 0:
        traces = traces + np.random.default_rng(args.seed).normal(0, args.noise, traces.shape)
    n, length = traces.shape
    key = np.frombuffer(KEY, dtype=np.uint8)
    tag = f"_noise{args.noise:g}" if args.noise > 0 else ""

    lines = [f"CPA on {args.expdir}: {n} traces x {length} samples, model HW(Sbox(p xor k)), "
             f"added noise sigma = {args.noise:g}",
             "byte  true  best  rank(true)  max|rho|(true)  best wrong  peak sample"]
    recovered = []
    rho0 = None
    for b in range(16):
        r = corr(hypotheses(pts[:, b]), traces)
        score = np.abs(r).max(axis=1)
        order = np.argsort(-score)
        rank = int(np.where(order == key[b])[0][0])
        wrong = np.max(np.delete(score, key[b]))
        recovered.append(int(order[0]))
        lines.append(f"{b:4d}  0x{key[b]:02x}  0x{order[0]:02x}  {rank:10d}  {score[key[b]]:14.3f}  "
                     f"{wrong:10.3f}  {int(np.argmax(np.abs(r[key[b]]))):11d}")
        if b == 0:
            rho0 = r
    ok = bytes(recovered) == KEY
    lines.append(f"recovered key {bytes(recovered).hex()}  ({'CORRECT' if ok else 'WRONG'}; true {KEY.hex()})")

    # Convergence for byte 0: max|rho| of true key vs best wrong guess over #traces.
    steps = np.unique(np.linspace(10, n, 40).astype(int))
    h0 = hypotheses(pts[:, 0])
    true_c, wrong_c = [], []
    for m in steps:
        s = np.abs(corr(h0[:m], traces[:m])).max(axis=1)
        true_c.append(s[key[0]])
        wrong_c.append(np.max(np.delete(s, key[0])))
    first = next((m for m, a, w in zip(steps, true_c, wrong_c) if a > w), None)
    lines.append(f"byte 0: correct key ranked first from {first} traces on (tested steps {steps[0]}..{steps[-1]})")

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(args.outdir, f"cpa_summary{tag}.txt"), "w") as f:
        f.write(text + "\n")

    fig, ax = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    x = np.arange(length)
    for g in range(256):
        if g != key[0]:
            ax[0].plot(x, rho0[g], color="0.75", lw=0.4)
    ax[0].plot(x, rho0[key[0]], color="tab:red", lw=0.8, label=f"correct key")
    ax[0].set(title=f"CPA, key byte 0, model HW(Sbox(p⊕k))",
              xlabel="sample index", ylabel="Pearson correlation ρ")
    ax[0].plot([], [], color="0.75", label="wrong guesses")
    ax[0].legend(loc="upper right")
    ax[1].plot(steps, true_c, color="tab:red", marker=".", label="correct key")
    ax[1].plot(steps, wrong_c, color="0.4", marker=".", label="best wrong guess")
    ax[1].set(title="Key byte 0: max |ρ| over all samples vs number of traces",
              xlabel="number of traces", ylabel="max |ρ|")
    ax[1].legend()
    path = os.path.join(args.outdir, f"fig_cpa{tag}.png")
    fig.savefig(path, dpi=150)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
