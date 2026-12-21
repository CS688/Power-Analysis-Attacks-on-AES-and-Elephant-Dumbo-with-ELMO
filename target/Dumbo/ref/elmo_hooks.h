/*
 * Trigger hooks for running the Elephant-160 (Dumbo) reference code under ELMO.
 *
 * The trace window covers exactly the attack point of Vialar's CPA:
 *   start: in crypto_aead_impl(), just before A1 is XORed with mask^{1,0}
 *          (loop i == 0, the permutation call that absorbs associated-data block 1);
 *   end:   in permutation(), right after the S-box layer of round 0.
 * It therefore contains the mask XOR, the round-0 constants and the 20 S-box lookups,
 * and nothing else. elmo_armed makes the end hook fire only for that one permutation.
 *
 * Build with -DELMO_TARGET for ELMO. Without it the hooks compile to nothing, so the
 * same sources can be built natively to check them against the official test vectors.
 */
#ifndef ELMO_HOOKS_H
#define ELMO_HOOKS_H

#ifdef ELMO_TARGET
#include "elmoasmfunctionsdef.h"

extern volatile int elmo_armed;   /* defined in elephant_elmo.c */

#define ELMO_AD1_BEGIN()  do { elmo_armed = 1; starttrigger(); } while (0)
#define ELMO_SBOX_DONE()  do { if (elmo_armed) { endtrigger(); elmo_armed = 0; } } while (0)

#else

#define ELMO_AD1_BEGIN()  do { } while (0)
#define ELMO_SBOX_DONE()  do { } while (0)

#endif

#endif /* ELMO_HOOKS_H */
