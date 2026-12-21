"""Generate reproducible Elephant-160 (Dumbo) inputs for ELMO (read by readbyte() in elephant_elmo.c).

Per trace the target reads 40 bytes: the 12-byte nonce, then 28 bytes of associated data.
The message is empty. A1 = AD bytes 8..27 is the block the CPA targets.

Modes
  cpa  : N uniformly random (nonce, AD) inputs.
  tvla : N inputs, each either the FIXED input (label 1) or a random one (label 0),
         with the class chosen by a random coin per trace (interleaved, as recommended by TVLA,
         so that the two classes are not separated in time/order).

Writes into OUTDIR:
  data.txt        one hex byte per line, 40 lines per trace (ELMO data file format)
  nonces.npy      uint8 array (N, 12)
  ad.npy          uint8 array (N, 28)
  a1.npy          uint8 array (N, 20)  -- = ad[:, 8:28], the attacked bytes, for convenience
  tags.npy        uint8 array (N, 8)   -- expected tags, to check output/printdata.txt
  labels.npy      uint8 array (N,)     -- tvla mode only
"""
import argparse
import os

import numpy as np

import elephant160

# Must match fixed_key in elephant_elmo.c (the KAT key).
KEY = bytes(range(16))

# KAT Count = 29: with KEY this gives tag cf4da0da9357ce35 (used as a functional test vector).
FIXED_NONCE = bytes.fromhex("000102030405060708090a0b")
FIXED_AD = bytes.fromhex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b")
FIXED_TAG = bytes.fromhex("cf4da0da9357ce35")

NPUB, AD_LEN = 12, 28


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["cpa", "tvla"])
    ap.add_argument("n", type=int, help="number of traces")
    ap.add_argument("outdir")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    assert elephant160.encrypt(KEY, FIXED_NONCE, FIXED_AD) == FIXED_TAG, "Python reference disagrees with KAT"

    rng = np.random.default_rng(args.seed)
    inputs = rng.integers(0, 256, size=(args.n, NPUB + AD_LEN), dtype=np.uint8)
    os.makedirs(args.outdir, exist_ok=True)

    if args.mode == "tvla":
        labels = rng.integers(0, 2, size=args.n, dtype=np.uint8)
        inputs[labels == 1] = np.frombuffer(FIXED_NONCE + FIXED_AD, dtype=np.uint8)
        np.save(os.path.join(args.outdir, "labels.npy"), labels)

    nonces, ad = inputs[:, :NPUB], inputs[:, NPUB:]
    tags = np.array([np.frombuffer(elephant160.encrypt(KEY, bytes(n), bytes(a)), dtype=np.uint8)
                     for n, a in zip(nonces, ad)], dtype=np.uint8).reshape(args.n, 8)

    np.save(os.path.join(args.outdir, "nonces.npy"), nonces)
    np.save(os.path.join(args.outdir, "ad.npy"), ad)
    np.save(os.path.join(args.outdir, "a1.npy"), ad[:, 8:28])
    np.save(os.path.join(args.outdir, "tags.npy"), tags)
    with open(os.path.join(args.outdir, "data.txt"), "w") as f:
        f.write("\n".join(f"{b:02x}" for b in inputs.ravel()) + "\n")
    print(f"{args.mode}: wrote {args.n} inputs (seed {args.seed}) to {args.outdir}")


if __name__ == "__main__":
    main()
