# Speed

Written by `src/speed.py`. One CPU core for each side, medians of 5 repeats. "Matched" is the fastest Cantera setting that is still at least as accurate as
the best network (rtol 1e-03, atol 1e-13).

| Job | Cantera, default | Cantera, matched | Network | Against matched Cantera |
|---|---|---|---|---|
| 10,000 states at once, time per state | 84.9 µs | 39.9 µs | 3.05 µs | network 13.1× faster |
| One state at a time | 87 µs | 41 µs | 63.5 µs | network 1.5× slower |
| One whole ignition | 5.5 ms | 1.35 ms | 24.4 ms | network 18.1× slower |
| 1,000 whole ignitions at once, time per ignition | 5.5 ms | 1.35 ms | 1.14 ms | network 1.2× faster |

## Which Cantera setting is a fair match?

| rtol | atol | Time per state | One-step error (spreads) | Validation runs within 10% | Worst delay error | Accurate enough? |
|---|---|---|---|---|---|---|
| 1e-09 | 1e-15 | 84 µs | 7.6e-06 | 18 of 18 | 0.0% | yes |
| 1e-06 | 1e-12 | 56 µs | 2.4e-03 | 18 of 18 | 0.3% | yes |
| 1e-05 | 1e-11 | 46 µs | 7.4e-03 | 18 of 18 | 1.5% | yes |
| 1e-04 | 1e-13 | 42 µs | 7.7e-04 | 18 of 18 | 1.5% | yes |
| 1e-04 | 1e-10 | 41 µs | 2.7e-02 | 18 of 18 | 1.6% | no |
| 1e-03 | 1e-13 | 41 µs | 3.4e-03 | 18 of 18 | 4.0% | yes |
| 1e-03 | 1e-09 | 38 µs | 5.0e-02 | 18 of 18 | 5.3% | no |
| 1e-02 | 1e-08 | 36 µs | 8.6e-02 | 16 of 18 | 14.1% | no |
| Best network | | | 1.1e-02 | 18 of 18 | 6.8% | |
