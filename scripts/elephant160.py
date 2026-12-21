"""Pure-Python Elephant-160 (Dumbo) v2, ported line by line from the reference C code in ref/.

Used to compute the expected tags for checking ELMO's outputs.
Run this file directly to test it against the KAT file.
"""

BLOCK = 20      # bytes of state
ROUNDS = 80
NPUB = 12
TAG = 8

SBOX4 = [0xE, 0xD, 0xB, 0x0, 0x2, 0x1, 0x4, 0xF, 0x7, 0xA, 0x8, 0x5, 0x9, 0xC, 0x3, 0x6]
SBOX8 = [(SBOX4[x >> 4] << 4) | SBOX4[x & 0xF] for x in range(256)]   # = sBoxLayer[] in spongent.c

NBITS = 8 * BLOCK
PI = [(i * NBITS // 4) % (NBITS - 1) if i != NBITS - 1 else NBITS - 1 for i in range(NBITS)]


def _lcounter(lfsr):
    return ((lfsr << 1) | (((lfsr & 0x40) >> 6) ^ ((lfsr & 0x20) >> 5))) & 0x7F


def _reverse8(b):
    return int(f"{b:08b}"[::-1], 2)


def _round_constants():
    iv, out = 0x75, []
    for _ in range(ROUNDS):
        out.append((iv, _reverse8(iv)))
        iv = _lcounter(iv)
    return out


RC = _round_constants()   # (constant for byte 0, constant for byte 19) per round


def _player(state):
    out = [0] * BLOCK
    for i in range(BLOCK):
        for j in range(8):
            p = PI[8 * i + j]
            out[p // 8] ^= ((state[i] >> j) & 1) << (p % 8)
    return out



def permutation(block):
    s = list(block)
    for c0, c19 in RC:
        s[0] ^= c0
        s[BLOCK - 1] ^= c19
        s = [SBOX8[b] for b in s]
        s = _player(s)
    return bytes(s)



def _rotl3(b):
    return ((b << 3) | (b >> 5)) & 0xFF


def lfsr_step(x):
    x = list(x)
    new = _rotl3(x[0]) ^ ((x[3] << 7) & 0xFF) ^ (x[13] >> 7)
    return bytes(x[1:] + [new])



def _xor(a, b):
    return bytes(p ^ q for p, q in zip(a, b))


def expanded_key(key):
    return permutation(bytes(key) + bytes(BLOCK - len(key)))



def _ad_block(ad, npub, i):
    out = bytearray(BLOCK)
    ln = 0
    if i == 0:
        out[:NPUB] = npub
        ln = NPUB
    off = i * BLOCK - (NPUB if i != 0 else 0)
    if i != 0 and off == len(ad):
        out[0] = 0x01
        return bytes(out)
    r_out, r_ad = BLOCK - ln, len(ad) - off
    if r_out <= r_ad:
        out[ln:] = ad[off:off + r_out]
    else:
        if r_ad > 0:
            out[ln:ln + r_ad] = ad[off:]
        out[ln + r_ad] = 0x01
    return bytes(out)


def _c_block(c, i):
    out = bytearray(BLOCK)
    off = i * BLOCK
    if off == len(c):
        out[0] = 0x01
        return bytes(out)
    r = len(c) - off
    if BLOCK <= r:
        out[:] = c[off:off + BLOCK]
    else:
        out[:r] = c[off:]
        out[r] = 0x01
    return bytes(out)


def encrypt(key, npub, ad, m=b""):
    """Returns ciphertext || tag, exactly like crypto_aead_encrypt()."""
    mlen = len(m)
    nb_c = 1 + mlen // BLOCK
    nb_m = nb_c if mlen % BLOCK else nb_c - 1
    nb_ad = 1 + (NPUB + len(ad)) // BLOCK
    nb_it = max(nb_c + 1, nb_ad - 1)

    ek = expanded_key(key)
    prev, cur = bytes(BLOCK), ek
    tag = _ad_block(ad, npub, 0)
    c = bytearray()
    for i in range(nb_it):
        nxt = lfsr_step(cur)
        if i < nb_m:
            buf = _xor(_xor(bytes(npub) + bytes(BLOCK - NPUB), cur), nxt)
            buf = _xor(_xor(permutation(buf), cur), nxt)
            r = mlen - i * BLOCK if i == nb_m - 1 else BLOCK
            c += _xor(buf[:r], m[i * BLOCK:i * BLOCK + r])
        if 0 < i <= nb_c:
            buf = _xor(_xor(_c_block(bytes(c), i - 1), prev), nxt)
            tag = _xor(tag, _xor(_xor(permutation(buf), prev), nxt))
        if i + 1 < nb_ad:
            buf = _xor(_ad_block(ad, npub, i + 1), nxt)
            tag = _xor(tag, _xor(permutation(buf), nxt))
        prev, cur = cur, nxt
    tag = _xor(permutation(_xor(tag, ek)), ek)
    return bytes(c) + tag[:TAG]


def _kat(path):
    n = bad = 0
    entry = {}
    for line in open(path):
        if "=" not in line:
            continue
        k, v = (s.strip() for s in line.split("=", 1))
        if k == "Count":
            continue
        entry[k] = bytes.fromhex(v)
        if k == "CT":
            n += 1
            bad += encrypt(entry["Key"], entry["Nonce"], entry["AD"], entry["PT"]) != entry["CT"]
    return n, bad


if __name__ == "__main__":
    import os
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "ref", "LWC_AEAD_KAT_128_96.txt")
    n, bad = _kat(path)
    print(f"{n} test vectors, {bad} failures")
    sys.exit(bad != 0)
