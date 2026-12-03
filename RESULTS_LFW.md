# Results: LFW with proxy demographic labels

**Status: proxy results.** Groups come from Columbia's LFW attribute classifier (sign-only
rule, see `glare/data.py::from_lfw`), not self-reported identity. RFW would give real ones.

Setup: MobileFaceNet (InsightFace `w600k_mbf`), SCRFD-10G detector at 320 px, one global
threshold set at a 1e-3 false-match rate on all impostor pairs pooled, CPU (2 vCPU Xeon).
Pairs: every same-person pair (≤10 photos per person) + 5x as many random different-person
pairs within each group. Indian left out: only 35 same-person pairs.

| Group | People | Same-person pairs | Different-person pairs |
|---|---|---|---|
| Asian | 382 | 983 | 4,915 |
| Black | 269 | 403 | 2,015 |
| White | 4,093 | 11,349 | 56,745 |

## What we found

![False-accept rate by group](results/lfw_fmr.png)
![Speed vs false-reject gap](results/lfw.png)

| Config | Size | CPU p50 | False rejects A / B / W | False accepts A / B / W | Asian vs White false accepts |
|---|---|---|---|---|---|
| FP32 | 13.6 MB | 23.8 ms | 0.20 / 0.00 / 0.39 % | 0.326 / 0.050 / 0.081 % | **4.0x** (p = 2.0e-5) |
| FP16 | 6.8 MB | 31.0 ms | 0.20 / 0.00 / 0.40 % | 0.326 / 0.050 / 0.081 % | 4.0x (p = 2.0e-5) |
| FP32, 64 px capture | 13.6 MB | 19.1 ms | 0.20 / 0.00 / 0.43 % | 0.244 / 0.248 / 0.081 % | 3.0x (p = 1.8e-3) |
| INT8, balanced calibration | 3.7 MB | 40.8 ms | 0.20 / 0.00 / 0.39 % | 0.346 / 0.149 / 0.076 % | 4.6x (p = 2.8e-6) |
| INT8, calibrated on Asian faces only | 3.7 MB | 31.6 ms | 0.20 / 0.00 / 0.40 % | 0.366 / 0.099 / 0.076 % | 4.8x (p = 7.6e-7) |
| INT8, calibrated on Black faces only | 3.7 MB | 31.4 ms | 0.20 / 0.00 / 0.39 % | 0.387 / 0.050 / 0.076 % | 5.1x (p = 1.9e-7) |
| INT8, calibrated on White faces only | 3.7 MB | 29.6 ms | 0.20 / 0.00 / 0.41 % | 0.366 / 0.149 / 0.074 % | 4.9x (p = 5.8e-7) |

(p values: Fisher's exact test, Asian vs White false-accept counts.)

1. **The disparity is in false accepts, and it is in the base model.** At one shared threshold,
   different Asian people are wrongly matched about 4x as often as different White people
   (16/4,915 vs 46/56,745 at FP32). It holds in every configuration (3.0x to 5.1x).
2. **The "one fair threshold" isn't neutral.** 89% of the impostor pairs that set it are White,
   so it is effectively tuned to White faces. That is how a single threshold for everyone
   becomes unequal in practice.
3. **Speed optimizations did not measurably change fairness on this data.** INT8 moves the ratio
   to 4.6-5.1x, but that is 17-19 false accepts instead of 16: noise, not an effect. We do not
   claim INT8 makes it worse. Calibration-set composition showed no measurable effect either.
4. **False rejects are near zero for every group** (≤0.43%). LFW is too easy (celebrity photos,
   mostly frontal, good light) to separate configs on false rejects; RFW is built to be harder.
5. **Black: too little data.** 2,015 impostor pairs with 1-5 false accepts can't support a claim.
6. **On this CPU, FP16/INT8 were slower than FP32** (see DESIGN.md); speedups need a GPU/TensorRT.

## What went wrong first (and why the first numbers were thrown away)

The first run showed Black faces falsely rejected at 6.7% vs 1.8% for Asian faces, a
striking gap. Checking the failures showed nearly all of them (27/27 Black, 17/18 Asian,
443/480 White) involved photos with more than one person, and scored ~0: the loader picked
the *biggest* face, often a bystander, instead of the centred subject. After switching to the
centred face, the false-reject gap fell from 4.87 to 0.39 points. A second bug (INT8 models
cached by config name, so a model calibrated on the synthetic set was reused) was fixed by
keying the cache on the calibration faces. Both have regression tests.
