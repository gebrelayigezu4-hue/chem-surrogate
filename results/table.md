# Results

Scores on the **18 validation runs**, used for choosing settings. The 29 test runs were
scored separately, once: see test.md. Written by the training scripts; don't edit by hand.

| Model | R² of ΔT, one step | RMSE of ΔT [K] | Worst species R² | Runs that ignite | Delay error, median | Delay error, worst | Runs within 10% | Final T error, median [K] |
|---|---|---|---|---|---|---|---|---|
| Linear regression | 0.7274 | 4.81 | 0.223 | 10 of 18 | 113.4% | never ignites | 0 of 18 | 256 |
| MLP 3×128, constant learning rate, seed 0 | 0.9995 | 0.21 | 0.998 | 18 of 18 | 3.6% | 30.0% | 16 of 18 | 50 |
| MLP 3×128, constant learning rate, seed 1 | 0.9990 | 0.28 | 0.999 | 18 of 18 | 2.7% | 5.0% | 18 of 18 | 49 |
| MLP 3×128, constant learning rate, seed 2 | 0.9995 | 0.21 | 0.998 | 18 of 18 | 5.2% | 23.9% | 14 of 18 | 24 |
| MLP 3×256, falling learning rate, seed 0 | 0.9999 | 0.11 | 1.000 | 18 of 18 | 2.3% | 11.1% | 17 of 18 | 13 |
| MLP 3×256, falling learning rate, seed 1 | 0.9999 | 0.08 | 1.000 | 18 of 18 | 0.5% | 6.8% | 18 of 18 | 10 |
| MLP 3×256, falling learning rate, seed 2 | 0.9999 | 0.09 | 1.000 | 18 of 18 | 1.3% | 11.7% | 17 of 18 | 6 |
