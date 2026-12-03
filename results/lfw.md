| config | MB | p50 ms (b1) | faces/s (b32) | FNMR Asian | FNMR Black | FNMR White | gap | worst |
|---|---|---|---|---|---|---|---|---|
| mbf_fp32_64px ★ | 14 | 19.1 | 46 | 0.20% | 0.00% | 0.43% | 0.43 | White |
| mbf_fp32 ★ | 14 | 23.8 | 44 | 0.20% | 0.00% | 0.39% | 0.39 | White |
| mbf_int8_minmax_calib-White | 4 | 29.6 | 32 | 0.20% | 0.00% | 0.41% | 0.41 | White |
| mbf_fp16 | 7 | 31.0 | 24 | 0.20% | 0.00% | 0.40% | 0.40 | White |
| mbf_int8_minmax_calib-Black | 4 | 31.4 | 31 | 0.20% | 0.00% | 0.39% | 0.39 | White |
| mbf_int8_minmax_calib-Asian | 4 | 31.6 | 28 | 0.20% | 0.00% | 0.40% | 0.40 | White |
| mbf_int8_minmax_calib-balanced | 4 | 40.8 | 26 | 0.20% | 0.00% | 0.39% | 0.39 | White |

★ = on the Pareto frontier (nothing else is both faster and fairer).
