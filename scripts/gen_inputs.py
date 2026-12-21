"""Generate reproducible plaintext inputs for ELMO (read by readbyte() in aes_elmo.c).

Modes
  cpa  : N uniformly random plaintexts.
  tvla : N plaintexts, each either the FIXED plaintext (label 1) or a random one (label 0),
         with the class chosen by a random coin per trace (interleaved, as recommended by TVLA,
         so that the two classes are not separated in time/order).

Writes into OUTDIR:
  data.txt        one hex byte per line, 16 lines per trace (ELMO data file format)
  plaintexts.npy  uint8 array (N, 16)
  labels.npy      uint8 array (N,)  -- tvla mode only
"""
import argparse
import os

import numpy as np

# FIPS-197 Appendix B plaintext; with the key in aes_elmo.c the ciphertext is
# 39 25 84 1d 02 dc 09 fb dc 11 85 97 19 6a 0b 32 (used as a functional test vector).
FIXED_PT = bytes.fromhex("3243f6a8885a308d313198a2e0370734")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["cpa", "tvla"])
    ap.add_argument("n", type=int, help="number of traces")
    ap.add_argument("outdir")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    pts = rng.integers(0, 256, size=(args.n, 16), dtype=np.uint8)
    os.makedirs(args.outdir, exist_ok=True)

    if args.mode == "tvla":
        labels = rng.integers(0, 2, size=args.n, dtype=np.uint8)
        pts[labels == 1] = np.frombuffer(FIXED_PT, dtype=np.uint8)
        np.save(os.path.join(args.outdir, "labels.npy"), labels)

    np.save(os.path.join(args.outdir, "plaintexts.npy"), pts)
    with open(os.path.join(args.outdir, "data.txt"), "w") as f:
        f.write("\n".join(f"{b:02x}" for b in pts.ravel()) + "\n")
    print(f"{args.mode}: wrote {args.n} plaintexts (seed {args.seed}) to {args.outdir}")


if __name__ == "__main__":
    main()
