# profiling.py — run: python3 scripts/profiling.py runs/Dumbo_profiling
import sys,os
import numpy as np
from elmo_io import load_traces
from cpa_Dumbo import SBOX, CONST, HW, corr, load_a1
from fig3_Dumbo import true_mask_from_key


T = load_traces(sys.argv[1]); a1 = load_a1(sys.argv[1])
tm = true_mask_from_key(bytes(range(15,-1,-1)))
# Sample where each byte's S-box output leaks most. Found from the traces, because the
# position depends on the compiler version (the profiling key is known, so this is allowed).
peaks = []
for b in range(20):
    h = HW[SBOX[a1[:, b] ^ tm[b] ^ CONST[b]]].astype(float)[:, None]
    peaks.append(int(np.argmax(np.abs(corr(h, T)[0]))))
print("peak samples:", peaks)

coefs = []
for b in range(20):
    y = SBOX[a1[:, b] ^ tm[b] ^ CONST[b]]            # true S-box output
    B = ((y[:, None] >> np.arange(8)) & 1).astype(float)
    X = np.c_[np.ones(len(y)), B]
    c, *_ = np.linalg.lstsq(X, T[:, peaks[b]], rcond=None)
    coefs.append(c[1:])
W = np.mean(coefs, axis=0)
print("bit weights (bit0..bit7):", np.round(W, 4))
print("normalised to mean of low nibble:", np.round(W / W[:4].mean(), 2))
np.save(os.path.join(sys.argv[1], "weights.npy"), np.round(W / W[:4].mean(), 2))
