# Final test

The **29 test runs**, scored once on 2026-12-23 by `src/score_test.py`. They were never used for training or for choosing settings.

| Model | R² of ΔT, one step | Runs that ignite | Runs within 10% | Delay error, median | Delay error, worst | Final T error, median [K] |
|---|---|---|---|---|---|---|
| Linear regression | 0.7311 | 19 of 29 | 1 of 29 | 91.3% | never ignites | 152 |
| Network, seed 0 | 0.9999 | 29 of 29 | 27 of 29 | 2.1% | 19.1% | 10 |
| Network, seed 1 | 0.9999 | 29 of 29 | 27 of 29 | 1.1% | 17.8% | 16 |
| Network, seed 2 | 0.9999 | 29 of 29 | 26 of 29 | 1.9% | 13.3% | 6 |
