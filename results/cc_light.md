| config | MB | p50 ms (b1) | faces/s (b32) | FNMR I-II_bright | FNMR I-II_lowlight | FNMR III-IV_bright | FNMR III-IV_lowlight | FNMR V-VI_bright | FNMR V-VI_lowlight | FMR I-II_bright [95% CI] | FMR I-II_lowlight [95% CI] | FMR III-IV_bright [95% CI] | FMR III-IV_lowlight [95% CI] | FMR V-VI_bright [95% CI] | FMR V-VI_lowlight [95% CI] | gap | worst |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mbf_fp32 ★ | 14 | 8.1 | 4226 | 1.66% | 4.29% | 0.85% | 4.32% | 1.32% | 3.05% | 0.046% [0.023, 0.073] | 0.064% [0.031, 0.106] | 0.062% [0.027, 0.100] | 0.064% [0.036, 0.097] | 0.145% [0.100, 0.192] | 0.225% [0.161, 0.295] | 3.47 | III-IV_lowlight |
| r50_fp32 ★ | 174 | 10.1 | 917 | 1.34% | 3.97% | 0.85% | 4.23% | 1.28% | 2.76% | 0.059% [0.028, 0.094] | 0.049% [0.023, 0.079] | 0.060% [0.023, 0.101] | 0.053% [0.023, 0.088] | 0.165% [0.117, 0.219] | 0.223% [0.165, 0.288] | 3.38 | III-IV_lowlight |

★ = on the Pareto frontier (nothing else is both faster and fairer).
FMR = false accepts (different people matched). Intervals: 95%, resampling people (each person's pairs kept together).

Lighting, same people (r50_fp32):

| skin type | people | kind | bright | low light | low light - bright [95% CI] | real? |
|---|---|---|---|---|---|---|
| I-II | 187 | false rejects | 1.34% | 3.97% | +2.63 [+0.52, +4.87] | yes |
| I-II | 187 | false accepts | 0.06% | 0.05% | -0.01 [-0.04, +0.02] | no (CI includes 0) |
| III-IV | 213 | false rejects | 0.85% | 4.23% | +3.38 [+1.41, +5.45] | yes |
| III-IV | 213 | false accepts | 0.06% | 0.05% | -0.01 [-0.05, +0.04] | no (CI includes 0) |
| V-VI | 266 | false rejects | 1.28% | 2.78% | +1.50 [+0.00, +3.08] | no (CI includes 0) |
| V-VI | 266 | false accepts | 0.17% | 0.23% | +0.06 [-0.01, +0.13] | no (CI includes 0) |
