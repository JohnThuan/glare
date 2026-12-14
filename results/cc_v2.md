| config | MB | p50 ms (b1) | faces/s (b32) | FNMR I-II_bright | FNMR I-II_lowlight | FNMR III-IV_bright | FNMR III-IV_lowlight | FNMR V-VI_bright | FNMR V-VI_lowlight | FMR I-II_bright [95% CI] | FMR I-II_lowlight [95% CI] | FMR III-IV_bright [95% CI] | FMR III-IV_lowlight [95% CI] | FMR V-VI_bright [95% CI] | FMR V-VI_lowlight [95% CI] | gap | worst |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r50_fp16 ★ | 87 | 3.8 | 3136 | 8.23% | 3.34% | 5.39% | 3.98% | 0.00% | 4.26% | 0.058% [0.027, 0.096] | 0.090% [0.052, 0.134] | 0.044% [0.018, 0.074] | 0.070% [0.039, 0.104] | 0.156% [0.120, 0.198] | 0.180% [0.138, 0.225] | 8.23 | I-II_bright |
| mbf_fp16 | 7 | 3.9 | 5538 | 8.64% | 3.87% | 5.88% | 4.22% | 0.00% | 4.59% | 0.066% [0.030, 0.112] | 0.074% [0.044, 0.109] | 0.054% [0.026, 0.086] | 0.076% [0.045, 0.111] | 0.150% [0.112, 0.193] | 0.178% [0.134, 0.224] | 8.64 | I-II_bright |
| mbf_fp32 | 14 | 8.1 | 4466 | 8.64% | 3.87% | 5.88% | 4.22% | 0.00% | 4.59% | 0.066% [0.030, 0.112] | 0.074% [0.044, 0.109] | 0.054% [0.026, 0.086] | 0.076% [0.045, 0.111] | 0.150% [0.113, 0.193] | 0.178% [0.134, 0.224] | 8.64 | I-II_bright |
| r50_fp32 | 174 | 9.5 | 957 | 8.23% | 3.34% | 5.39% | 3.98% | 0.00% | 4.26% | 0.060% [0.029, 0.097] | 0.090% [0.052, 0.134] | 0.044% [0.018, 0.074] | 0.070% [0.039, 0.104] | 0.156% [0.120, 0.198] | 0.178% [0.136, 0.223] | 8.23 | I-II_bright |

★ = on the Pareto frontier (nothing else is both faster and fairer).
FMR = false accepts (different people matched). Intervals: 95%, resampling people (each person's pairs kept together).
