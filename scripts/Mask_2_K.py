#!/usr/bin/env python3
"""
Verify a recovered mask_K^{1,0} for Dumbo.

  mask^{1,0} --lfsr_inv--> expandedKey --P^-1--> K||0^32
  Accept iff the last 4 bytes of the result are 00 00 00 00.

Also supports the "exhaustive search over top-k CPA candidates" fallback
when a few mask bytes are wrong (paper §4.2).

Usage:
  python3 scritpts/Mask_2_K.py  runs/Dumbo/results/cpa_mask.npy
"""

import argparse
import itertools
import math
import numpy as np

# ---- Spongent-160 S-box and its inverse -------------------------------
SBOX = np.array([
    0xee,0xed,0xeb,0xe0,0xe2,0xe1,0xe4,0xef,0xe7,0xea,0xe8,0xe5,0xe9,0xec,0xe3,0xe6,
    0xde,0xdd,0xdb,0xd0,0xd2,0xd1,0xd4,0xdf,0xd7,0xda,0xd8,0xd5,0xd9,0xdc,0xd3,0xd6,
    0xbe,0xbd,0xbb,0xb0,0xb2,0xb1,0xb4,0xbf,0xb7,0xba,0xb8,0xb5,0xb9,0xbc,0xb3,0xb6,
    0x0e,0x0d,0x0b,0x00,0x02,0x01,0x04,0x0f,0x07,0x0a,0x08,0x05,0x09,0x0c,0x03,0x06,
    0x2e,0x2d,0x2b,0x20,0x22,0x21,0x24,0x2f,0x27,0x2a,0x28,0x25,0x29,0x2c,0x23,0x26,
    0x1e,0x1d,0x1b,0x10,0x12,0x11,0x14,0x1f,0x17,0x1a,0x18,0x15,0x19,0x1c,0x13,0x16,
    0x4e,0x4d,0x4b,0x40,0x42,0x41,0x44,0x4f,0x47,0x4a,0x48,0x45,0x49,0x4c,0x43,0x46,
    0xfe,0xfd,0xfb,0xf0,0xf2,0xf1,0xf4,0xff,0xf7,0xfa,0xf8,0xf5,0xf9,0xfc,0xf3,0xf6,
    0x7e,0x7d,0x7b,0x70,0x72,0x71,0x74,0x7f,0x77,0x7a,0x78,0x75,0x79,0x7c,0x73,0x76,
    0xae,0xad,0xab,0xa0,0xa2,0xa1,0xa4,0xaf,0xa7,0xaa,0xa8,0xa5,0xa9,0xac,0xa3,0xa6,
    0x8e,0x8d,0x8b,0x80,0x82,0x81,0x84,0x8f,0x87,0x8a,0x88,0x85,0x89,0x8c,0x83,0x86,
    0x5e,0x5d,0x5b,0x50,0x52,0x51,0x54,0x5f,0x57,0x5a,0x58,0x55,0x59,0x5c,0x53,0x56,
    0x9e,0x9d,0x9b,0x90,0x92,0x91,0x94,0x9f,0x97,0x9a,0x98,0x95,0x99,0x9c,0x93,0x96,
    0xce,0xcd,0xcb,0xc0,0xc2,0xc1,0xc4,0xcf,0xc7,0xca,0xc8,0xc5,0xc9,0xcc,0xc3,0xc6,
    0x3e,0x3d,0x3b,0x30,0x32,0x31,0x34,0x3f,0x37,0x3a,0x38,0x35,0x39,0x3c,0x33,0x36,
    0x6e,0x6d,0x6b,0x60,0x62,0x61,0x64,0x6f,0x67,0x6a,0x68,0x65,0x69,0x6c,0x63,0x66,
], dtype=np.uint8)
INV_SBOX = np.zeros(256, dtype=np.uint8)
for i in range(256):
    INV_SBOX[SBOX[i]] = i

# ---- Helpers ----------------------------------------------------------
def lcounter(b):
    return ((b << 1) | (((b & 0x40) >> 6) ^ ((b & 0x20) >> 5))) & 0x7F

def lcounter_inv(b):
    # new = (old << 1) | (old[6] ^ old[5]), masked to 7 bits
    return ((b >> 1) | (((b & 1) ^ ((b >> 6) & 1)) << 6)) & 0x7F

def retnuoCl(b):
    b &= 0x7F
    r = 0
    for i in range(7):
        r |= ((b >> i) & 1) << (7 - i)
    return r

def rotl3(b):  return ((b << 3) | (b >> 5)) & 0xFF
def rotr3(b):  return ((b >> 3) | (b << 5)) & 0xFF

# ---- Inverse Dumbo LFSR (mask^{1,0} -> expandedKey) -------------------
def lfsr_step_inv(state):
    """Given y = lfsr_step(x), recover x."""
    s = bytes(state)
    out = bytearray(20)
    out[0] = rotr3(s[19] ^ ((s[2] & 1) << 7) ^ (s[12] >> 7))
    for i in range(1, 20):
        out[i] = s[i - 1]
    return bytes(out)

# ---- Inverse Spongent-π[160] -----------------------------------------
PI160 = [((i * 40) % 159) if i < 159 else 159 for i in range(160)]

def pLayer_inv(state):
    out = bytearray(len(state))
    for k in range(160):
        bit = (state[PI160[k] // 8] >> (PI160[k] % 8)) & 1
        out[k // 8] |= bit << (k % 8)
    return bytes(out)

def permutation_inv(state):
    st = bytearray(state)
    IVs = [0x75]
    for _ in range(80):
        IVs.append(lcounter(IVs[-1]))
    for i in range(79, -1, -1):
        st = bytearray(pLayer_inv(st))
        for j in range(20):
            st[j] = INV_SBOX[st[j]]
        st[0]  ^= IVs[i]
        st[19] ^= retnuoCl(IVs[i])
    return bytes(st)

# ---- Verification ----------------------------------------------------
def verify_mask(mask, verbose=True):
    exp_key = lfsr_step_inv(mask)
    out = permutation_inv(exp_key)
    ok = out[16:20] == b"\x00\x00\x00\x00"
    if verbose:
        print(f"  mask^{{1,0}}    = {bytes(mask).hex()}")
        print(f"  expandedKey  = {exp_key.hex()}")
        print(f"  P^-1 result  = {out.hex()}")
        print(f"  trailing 4B  = {out[16:20].hex()}  ->",
              "VALID" if ok else "INVALID")
        if ok:
            print(f"  RECOVERED KEY = {out[:16].hex()}")
    return ok, out[:16]

# ---- Exhaustive search fallback (paper Section 4.2) ------------------
def exhaustive_search(candidates, max_errors=3):
    """
    candidates: list[20] of list[byte] — ranked CPA candidates per byte.
    Returns (key, num_errors) or (None, None).
    """
    base = bytes(c[0] for c in candidates)
    for e in range(max_errors + 1):
        n = 1 if e == 0 else (4 ** e) * math.comb(20, e)
        print(f"\n[e={e}] trying up to {n} combinations")
        for positions in itertools.combinations(range(20), e):
            alts = [[c for c in candidates[p][:4] if c != base[p]]
                    for p in positions]
            for combo in itertools.product(*alts):
                m = bytearray(base)
                for p, v in zip(positions, combo):
                    m[p] = v
                ok, key = verify_mask(m, verbose=False)
                if ok:
                    print(f"  FOUND at {e} error(s): key = {key.hex()}")
                    return key, e
    return None, None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mask_npy", help="results/cpa_mask.npy (uint8[20])")
    ap.add_argument("--candidates", default=None,
                    help="optional results/cpa_candidates.npy (uint8[20,K]) "
                         "for the exhaustive-search fallback")
    args = ap.parse_args()

    mask = np.load(args.mask_npy).astype(np.uint8)
    print("Verifying top-1 mask guess from CPA:")
    ok, key = verify_mask(mask, verbose=True)

    if not ok and args.candidates is not None:
        cand = np.load(args.candidates).astype(np.uint8)  # (20, K)
        print("\nTop-1 failed; running paper's exhaustive search over top-4/byte, up to 3 errors")
        candidates = [list(cand[b]) for b in range(20)]
        key, e = exhaustive_search(candidates, max_errors=3)
        if key is None:
            print("No valid key up to 3 errors. Increase traces or max_errors.")

if __name__ == "__main__":
    main()