import numpy as np
from elmo_io import load_traces
from cpa_Dumbo import SBOX, HW, CONST, load_a1, corr

traces = load_traces("../runs/Dumbo")            # (P, 300)
a1     = load_a1("../runs/Dumbo")                # (P, 20)
P, L   = traces.shape

# KAT key
K = bytes(range(16))
# you already have this function from fig3_Dumbo.py
from fig3_Dumbo import true_mask_from_key
mask = true_mask_from_key(K)

print(f"true mask^{{1,0}} = {mask.hex()}\n")
print("byte  |rho|_peak  peak  |rho| @ HW(A1^mask^c) if you swap the model")
for b in range(20):
    # model A: HW(SBox(...))  <-- current
    guesses = np.arange(256, dtype=np.uint8)
    hA = HW[SBOX[np.bitwise_xor.outer(a1[:, b], guesses) ^ CONST[b]]][:, mask[b]]
    # model B: HW(A1^mask^c)  <-- address / pre-S-box value
    hB = HW[np.bitwise_xor(a1[:, b], np.uint8(mask[b])) ^ np.uint8(CONST[b])]

    def best(h):
        hc = h - h.mean()
        tc = traces - traces.mean(axis=0)
        r  = hc @ tc / (np.sqrt((hc**2).sum()) * np.sqrt((tc**2).sum(axis=0)) + 1e-15)
        i  = int(np.argmax(np.abs(r)))
        return abs(r[i]), i

    rA, pA = best(hA)
    rB, pB = best(hB)
    print(f"{b:4d}  {rA:7.4f}  {pA:4d}   {rB:7.4f}  {pB:4d}")