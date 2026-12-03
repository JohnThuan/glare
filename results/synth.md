| config | MB | p50 ms (b1) | faces/s (b32) | FNMR A | FNMR B | FNMR C | FNMR D | gap | worst |
|---|---|---|---|---|---|---|---|---|---|
| mbf_fp32 ★ | 14 | 14.6 | 57 | 0.83% | 0.83% | 0.00% | 1.67% | 1.67 | D |
| mbf_int8_minmax_calib-A ★ | 4 | 24.3 | 41 | 0.83% | 0.00% | 0.00% | 0.83% | 0.83 | A |
| mbf_int8_minmax_calib-D | 4 | 26.1 | 36 | 0.83% | 0.83% | 1.67% | 1.67% | 0.83 | C |
| mbf_int8_minmax_calib-balanced | 4 | 27.0 | 35 | 1.67% | 0.83% | 2.50% | 2.50% | 1.67 | C |

★ = on the Pareto frontier (nothing else is both faster and fairer).
