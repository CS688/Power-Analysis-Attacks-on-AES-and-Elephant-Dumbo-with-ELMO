# margin_check.py  — run: python3 scripts/margin_check.py runs/Dumbo
import sys
import numpy as np
from elmo_io import load_traces
from cpa_Dumbo import SBOX, HW, CONST, load_a1, corr
from fig3_Dumbo import true_mask_from_key

T = load_traces(sys.argv[1]); a1 = load_a1(sys.argv[1])
tm = true_mask_from_key(bytes(range(16)))
G = np.arange(256, dtype=np.uint8)
models = {
    "HW(S(x))":       lambda x: HW[SBOX[x]],
    "HW(x)":          lambda x: HW[x],
    "HW(x)+HW(S(x))": lambda x: HW[x] + HW[SBOX[x]],
    "HD(x,S(x))":     lambda x: HW[x ^ SBOX[x]],
}
for name, f in models.items():
    print(f"\n=== {name} ===\nbyte   t*  rho_true  best_wrong (k^d)  rho_wrong  margin")
    margins = []
    for b in range(20):
        x = np.bitwise_xor.outer(a1[:, b], G) ^ CONST[b]
        r = corr(f(x).astype(float), T)            # (256, L), signed
        k = tm[b]; t = int(np.argmax(r[k]))
        s = r.max(axis=1); st = s[k]; s[k] = -np.inf; w = int(np.argmax(s))
        margins.append(st - s[w])
        print(f"{b:4d} {t:4d}   {st:+.3f}    0x{w:02x} (d=0x{w^k:02x})   {s[w]:+.3f}   {st-s[w]:+.3f}")
    print(f"mean margin = {np.mean(margins):+.3f}, min = {np.min(margins):+.3f}")