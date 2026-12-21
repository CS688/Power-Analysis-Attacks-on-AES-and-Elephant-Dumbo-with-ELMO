/* Native check of ref/ against LWC_AEAD_KAT_128_96.txt: encrypts every entry, compares
 * the output with CT, and checks that decryption returns the plaintext.
 * Usage: ./kat_test ref/LWC_AEAD_KAT_128_96.txt */
#include <stdio.h>
#include <string.h>
#include "crypto_aead.h"

static size_t parse_hex(const char *s, unsigned char *out)
{
    size_t n = 0;
    unsigned int b;
    while (sscanf(s, "%2x", &b) == 1) { out[n++] = (unsigned char)b; s += 2; }
    return n;
}

int main(int argc, char **argv)
{
    FILE *f = fopen(argc > 1 ? argv[1] : "ref/LWC_AEAD_KAT_128_96.txt", "r");
    if (!f) { perror("KAT file"); return 2; }

    char line[1024];
    unsigned char key[16], npub[12], pt[64], ad[64], ct[96], out[96], dec[64];
    size_t ptlen = 0, adlen = 0, ctlen = 0;
    int count = 0, failures = 0, have_ct = 0;

    while (fgets(line, sizeof line, f)) {
        char *v = strchr(line, '=');
        if (!v) continue;
        v += 2;
        if      (!strncmp(line, "Key", 3))   parse_hex(v, key);
        else if (!strncmp(line, "Nonce", 5)) parse_hex(v, npub);
        else if (!strncmp(line, "PT", 2))    ptlen = parse_hex(v, pt);
        else if (!strncmp(line, "AD", 2))    adlen = parse_hex(v, ad);
        else if (!strncmp(line, "CT", 2))  { ctlen = parse_hex(v, ct); have_ct = 1; }

        if (have_ct) {
            unsigned long long clen = 0, mlen = 0;
            crypto_aead_encrypt(out, &clen, pt, ptlen, ad, adlen, 0, npub, key);
            int ok = clen == ctlen && !memcmp(out, ct, ctlen);
            ok = ok && crypto_aead_decrypt(dec, &mlen, 0, ct, ctlen, ad, adlen, npub, key) == 0
                    && mlen == ptlen && !memcmp(dec, pt, ptlen);
            if (!ok) failures++;
            count++;
            have_ct = 0;
        }
    }
    fclose(f);
    printf("%d test vectors, %d failures\n", count, failures);
    return failures != 0;
}
