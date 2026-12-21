# Power Analysis Attacks on AES and Elephant Dumbo with ELMO

This project attacks two ciphers with simulated power traces. No hardware is needed: the traces come from [ELMO](https://github.com/sca-research/ELMO), a leakage simulator for the ARM Cortex-M0.

- **Part 1, AES-128:** correlation power analysis (CPA) and a leakage test (TVLA) on mbedTLS AES.
- **Part 2, Elephant Dumbo:** a reproduction of the CPA in [*Fast Side-Channel Key-Recovery Attack against Elephant Dumbo*](https://eprint.iacr.org/2022/446) (L. Vialar, 2022), including its Figure 3. It is followed by a profiled attack that is not in the paper.

Both attacks recover the full 128-bit key.

> This is an academic project. It uses public reference code, published test keys and simulated traces only.

## Results

### Part 1: AES-128

| Experiment | Traces | Result |
|---|---|---|
| CPA, no noise | 1000 | All 16 key bytes correct |
| CPA, Gaussian noise (σ = 0.01) | 1000 | 11 of 16 key bytes correct |
| TVLA, fixed vs random | 986 + 1014 | 1460 of 2014 samples exceed \|t\| = 4.5 |
| TVLA, random vs random (control) | 541 + 473 | No sample exceeds the threshold |

Without noise, the correct value of key byte 0 ranks first from about 35 traces.

![CPA on AES key byte 0](runs/results/fig_cpa.png)

### Part 2: Elephant Dumbo

With 1000 noise-free traces, the CPA recovers the whole 20-byte mask, and the key follows from it.

The table shows how often all 20 mask bytes were correct, over 200 random subsets of the traces for each trace count. "Up to 3 errors" also counts attempts that the paper's exhaustive search could repair. Like the paper, it leaves out attempts where a correct byte is not among the top four candidates.

| Traces | CPA | CPA, up to 3 errors | Profiled | Profiled, up to 3 errors |
|---:|---:|---:|---:|---:|
| 25 | 2.0% | 62.7% | 74.5% | 100% |
| 35 | 17.5% | 96.3% | 94.0% | 100% |
| 50 | 58.0% | 100% | 99.5% | 100% |
| 100 | 97.0% | 100% | 100% | 100% |

For comparison, the paper reports over 90% for the CPA alone with more than 35 traces, measured on a real Cortex-M4.

| CPA (Hamming weight model) | Profiled attack (weighted bits) |
|---|---|
| ![CPA success rate](runs/Dumbo/results/fig3_Dumbo_reproduce.png) | ![Profiled success rate](runs/Dumbo/results/fig3_Dumbo_profiled.png) |

The plain model treats all eight output bits as equally important, but in ELMO they are not. The fitted weights range from 0.27 to 1.54, which is why the profiled attack needs fewer traces.

## How the attacks work

### CPA

For each secret byte, the attack predicts the Hamming weight of the first-round S-box output for all 256 candidates. It then correlates the predictions with every sample of the traces. The candidate with the highest correlation wins.

| | AES | Dumbo |
|---|---|---|
| Known input | Plaintext byte `p` | Associated data byte `A1[i]` |
| Secret | Key byte `k` | Mask byte `mask[i]` |
| Prediction | `HW(SBox(p ^ k))` | `HW(SBox(A1[i] ^ mask[i] ^ c[i]))` |

In Dumbo, `c[i]` is the first-round constant: `0x75` for byte 0, `0xAE` for byte 19 and 0 for the others.

### Profiled attack

1. **Profiling:** simulate traces with a known key that is different from the attacked key. At the sample where each S-box output leaks most, fit one weight per output bit by least squares, then average the weights over the 20 bytes.
2. **Attack:** repeat the CPA with the weighted sum of the bits instead of the Hamming weight. Candidates are ranked by the highest positive correlation, while the plain CPA uses the absolute value.

### From the Dumbo mask to the key

`Mask_2_K.py` inverts one LFSR step and then the 80-round Spongent permutation. A correct mask gives `K || 00000000`, so the four zero bytes confirm the key.

## Repository structure

```
.
├── elmo.c, elmodefines.h, coeffs*.txt   ELMO simulator and its leakage models
├── Examples/                            ELMO examples (some files are used by our targets)
├── input/                               Input file that ELMO reads (generated)
├── target/
│   ├── AES/                             AES program that runs in ELMO
│   └── Dumbo/                           Dumbo program that runs in ELMO
│       └── ref/                         Elephant reference code with trigger hooks added
├── scripts/                             Python scripts for inputs and analysis
├── runs/
│   ├── results/                         AES figures and summaries
│   ├── Dumbo/results/                   Dumbo figures and summaries
│   └── Dumbo_profiling/weights.npy      Fitted bit weights
├── docs/report.pdf                      Project report
└── README_ELMO.md                       Original ELMO documentation
```

`Model Building Code/`, `ModelBuilding_M3/`, `test/` and `include/` also come from ELMO. Raw traces are not included because they are large and can be regenerated.

### Scripts

| Script | Purpose |
|---|---|
| `gen_inputs.py`, `gen_inputs_Dumbo.py` | Generate reproducible inputs |
| `inspect_traces.py`, `inspect_traces_Dumbo.py` | Check the cipher outputs and plot traces |
| `cpa.py`, `cpa_Dumbo.py` | CPA |
| `tvla.py` | TVLA leakage test for AES |
| `fit_weights_AES.py` | Fit the bit weights for AES |
| `check_tags.py` | Compare Dumbo tags with the expected values |
| `Mask_2_K.py` | Convert the Dumbo mask to the key |
| `profiling.py` | Fit the bit weights for Dumbo |
| `fig3_Dumbo.py` | Success rate against number of traces (Figure 3 of the paper) |
| `per_byte_Dumbo.py` | Success rate and key rank for each byte |
| `margin_check.py`, `iCPA_correlation_check.py` | Compare leakage models |
| `elmo_io.py`, `elephant160.py` | Shared helpers and a Python version of Dumbo |

## Setup

You need:

- Python 3.10 or later
- A C compiler and `make`
- The Arm GNU Toolchain (`arm-none-eabi-gcc`)

```bash
pip install numpy matplotlib cryptography
mkdir -p input
make
make -C target/AES ELMO_DIR=../..
```

`elmodefines.h` is already set for this project: `COEFFSFILE` is `coeffs.txt` (the Cortex-M0 model) and `DATAFILEPATH` is `input/data.txt`. Run `make` again if you change either one.

## Usage

Run all commands from the repository root. ELMO always reads `input/data.txt` and writes to `output/`, so each run copies its input in and moves its output away.

### Part 1: AES

**CPA**

```bash
python3 scripts/gen_inputs.py cpa 1000 runs/cpa --seed 1
cp runs/cpa/data.txt input/data.txt
rm -rf output runs/cpa/traces runs/cpa/asmoutput runs/cpa/nonprofiledindexes
./elmo target/AES/aes_elmo.bin -Ntrace 1000 2>/dev/null | grep -v "TRACE NO"
mv output/* runs/cpa/

python3 scripts/inspect_traces.py runs/cpa runs/results
python3 scripts/cpa.py runs/cpa runs/results
```

Add `--noise 0.01` to `cpa.py` to repeat the attack with noise.

**TVLA**

```bash
python3 scripts/gen_inputs.py tvla 2000 runs/tvla --seed 2
cp runs/tvla/data.txt input/data.txt
rm -rf output runs/tvla/traces runs/tvla/asmoutput runs/tvla/nonprofiledindexes
./elmo target/AES/aes_elmo.bin -Ntrace 2000 2>/dev/null | grep -v "TRACE NO"
mv output/* runs/tvla/

python3 scripts/tvla.py runs/tvla runs/results
```

### Part 2: Dumbo

`target/Dumbo/elephant_elmo.c` contains two versions of `fixed_key`, one for the attack and one for profiling. Keep one active and comment out the other. Rebuild after every change.

**CPA:** activate the attack key (`00 01 02 ... 0f`), then run:

```bash
make -C target/Dumbo
python3 scripts/gen_inputs_Dumbo.py cpa 1000 runs/Dumbo --seed 1
cp runs/Dumbo/data.txt input/data.txt
rm -rf output runs/Dumbo/traces runs/Dumbo/asmoutput runs/Dumbo/nonprofiledindexes
./elmo target/Dumbo/elephant_elmo.bin -Ntrace 1000 2>/dev/null | grep -v "TRACE NO"
mv output/* runs/Dumbo/

python3 scripts/check_tags.py runs/Dumbo/printdata.txt runs/Dumbo
python3 scripts/cpa_Dumbo.py runs/Dumbo runs/Dumbo/results
python3 scripts/Mask_2_K.py runs/Dumbo/results/cpa_mask.npy
```

If some mask bytes are wrong, add `--candidates runs/Dumbo/results/cpa_candidates.npy` to `Mask_2_K.py` to try the paper's exhaustive search.

**Profiled attack:** activate the profiling key (`0f 0e 0d ... 00`), then run:

```bash
make -C target/Dumbo
python3 scripts/gen_inputs_Dumbo.py cpa 1000 runs/Dumbo_profiling --seed 1
cp runs/Dumbo_profiling/data.txt input/data.txt
rm -rf output runs/Dumbo_profiling/traces runs/Dumbo_profiling/asmoutput runs/Dumbo_profiling/nonprofiledindexes
./elmo target/Dumbo/elephant_elmo.bin -Ntrace 1000 2>/dev/null | grep -v "TRACE NO"
mv output/* runs/Dumbo_profiling/

python3 scripts/profiling.py runs/Dumbo_profiling
python3 scripts/fig3_Dumbo.py runs/Dumbo runs/Dumbo/results
```

`fig3_Dumbo.py` currently uses the profiled weights. For the plain CPA curve, switch to the commented-out Hamming weight version of `precompute_H` and to the absolute-value scoring in `compute_peaks` and `run_trial`.

**Check the Dumbo code against the official test vectors:**

```bash
make -C target/Dumbo kat
```

## Differences from the paper

| | Paper | This project |
|---|---|---|
| Traces | Measured with a ChipWhisperer Lite | Simulated with ELMO |
| Target | STM32F303, Cortex-M4 | Cortex-M0 model |
| Dumbo code | C reference implementation, `-O3` | C reference implementation, `-O3`, with trigger hooks |
| Recorded window | 24,000 samples | 338 samples around the attacked S-box layer |
| Noise | Real measurement noise | None in the Dumbo results |
| Attacks | CPA | CPA and profiled attack |

## Limitations

- The Dumbo results are noise-free. A real device would probably need more traces.
- The processor and the noise level differ from the paper, so trace counts are not directly comparable.
- The profiling run and the attack run use the same inputs with different keys. Different seeds would be a stricter test.
- The original results were produced with GCC 15.3.1. Other compiler versions can shift the sample positions.

## References

1. L. Vialar, [*Fast Side-Channel Key-Recovery Attack against Elephant Dumbo*](https://eprint.iacr.org/2022/446), Cryptology ePrint Archive, Paper 2022/446, 2022. Original code: [kudelskisecurity/nist-lwc-power-analysis](https://github.com/kudelskisecurity/nist-lwc-power-analysis).
2. D. McCann, E. Oswald and C. Whitnall, [*Towards Practical Tools for Side Channel Aware Software Engineering: 'Grey Box' Modelling for Instruction Leakages*](https://www.usenix.org/conference/usenixsecurity17/technical-sessions/presentation/mccann), USENIX Security 2017.
3. T. Beyne, Y. L. Chen, C. Dobraunig and B. Mennink, [*Elephant v2*](https://csrc.nist.gov/CSRC/media/Projects/lightweight-cryptography/documents/finalist-round/updated-spec-doc/elephant-spec-final.pdf), NIST LWC finalist specification.
4. E. Brier, C. Clavier and F. Olivier, *Correlation Power Analysis with a Leakage Model*, CHES 2004.

## Credits and license

This repository is based on [ELMO](https://github.com/sca-research/ELMO) by the University of Bristol. ELMO is covered by the licence in [LICENSE.txt](LICENSE.txt), which also asks users to report use in scientific publications.

The Dumbo code in `target/Dumbo/ref/` comes from the Elephant authors' reference implementation. The AES code comes from mbedTLS (Apache License 2.0), through ELMO's examples. Both remain under their original terms.
