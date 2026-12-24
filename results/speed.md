# Speed

Written by `src/speed.py`. One CPU core for each side, medians of 5 repeats. "Matched" is the fastest Cantera setting that is still at least as accurate as
the best network (rtol 1e-05, atol 1e-11).

| Job | Cantera, default | Cantera, matched | Network | Against matched Cantera |
|---|---|---|---|---|
| 10,000 states at once, time per state | 85.2 µs | 46.3 µs | 3.08 µs | network 15.0× faster |
| One state at a time | 86.9 µs | 47.7 µs | 63.4 µs | network 1.3× slower |
| One whole ignition | 5.52 ms | 1.99 ms | 24.2 ms | network 12.2× slower |

## Which Cantera setting is a fair match?

| rtol | atol | Time per state | One-step error (spreads) | Validation runs within 10% | Worst delay error | Accurate enough? |
|---|---|---|---|---|---|---|
| 1e-09 | 1e-15 | 85 µs | 7.6e-06 | 18 of 18 | 0.0% | yes |
| 1e-06 | 1e-12 | 53 µs | 2.4e-03 | 18 of 18 | 0.3% | yes |
| 1e-05 | 1e-11 | 47 µs | 7.4e-03 | 18 of 18 | 1.5% | yes |
| 1e-04 | 1e-10 | 42 µs | 2.7e-02 | 18 of 18 | 1.6% | no |
| 1e-03 | 1e-09 | 39 µs | 5.0e-02 | 18 of 18 | 5.3% | no |
| 1e-02 | 1e-08 | 37 µs | 8.6e-02 | 16 of 18 | 14.1% | no |
| Best network | | | 1.1e-02 | 18 of 18 | 6.8% | |
