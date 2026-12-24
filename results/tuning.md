# Tuning

Validation runs only. Written by `src/tune.py`; don't edit by hand.

## Noise

| Option | Seeds | Runs within 10% | Cold runs within 10% | Lowest seed | Worst error, mean over seeds | Worst error of all | Delay error, median | Final T error [K] |
|---|---|---|---|---|---|---|---|---|
| width 128, learning rate falls, nudge 0.003, true answer | 3 | 49 of 54 | 13 of 18 | 16 of 18 | 32.9% | 40.1% | 3.3% | 14 |
| width 128, learning rate constant, no nudge | 3 | 48 of 54 | 12 of 18 | 14 of 18 | 19.6% | 30.0% | 3.6% | 49 |
| width 128, learning rate falls, nudge 0.03, old answer | 3 | 48 of 54 | 13 of 18 | 15 of 18 | 27.6% | 31.3% | 4.3% | 28 |
| width 128, learning rate falls, nudge 0.003, old answer | 3 | 48 of 54 | 13 of 18 | 15 of 18 | 31.4% | 34.9% | 3.8% | 17 |
| width 128, learning rate falls, nudge 0.01, old answer | 3 | 48 of 54 | 13 of 18 | 15 of 18 | 32.4% | 36.2% | 4.0% | 12 |
| width 128, learning rate falls, no nudge | 3 | 48 of 54 | 13 of 18 | 15 of 18 | 33.1% | 36.8% | 3.0% | 11 |
| width 128, learning rate falls, nudge 0.03, true answer | 3 | 47 of 54 | 11 of 18 | 15 of 18 | 25.6% | 32.6% | 3.6% | 39 |
| width 128, learning rate falls, nudge 0.01, true answer | 3 | 47 of 54 | 12 of 18 | 15 of 18 | 35.6% | 39.4% | 4.3% | 23 |

## Width

| Option | Seeds | Runs within 10% | Cold runs within 10% | Lowest seed | Worst error, mean over seeds | Worst error of all | Delay error, median | Final T error [K] |
|---|---|---|---|---|---|---|---|---|
| width 512, learning rate falls, no nudge | 3 | 54 of 54 | 18 of 18 | 18 of 18 | 4.1% | 4.2% | 0.0% | 7 |
| width 256, learning rate falls, no nudge | 3 | 52 of 54 | 16 of 18 | 17 of 18 | 9.9% | 11.7% | 1.3% | 10 |
| width 256, learning rate falls, nudge 0.003, true answer | 3 | 51 of 54 | 15 of 18 | 16 of 18 | 9.9% | 14.2% | 0.5% | 11 |
| width 256, learning rate constant, no nudge | 3 | 51 of 54 | 15 of 18 | 16 of 18 | 17.2% | 27.7% | 1.7% | 17 |
| width 128, learning rate falls, no nudge | 3 | 48 of 54 | 13 of 18 | 15 of 18 | 33.1% | 36.8% | 3.0% | 11 |
| width 64, learning rate falls, no nudge | 3 | 36 of 54 | 13 of 18 | 11 of 18 | 30.3% | 44.3% | 6.8% | 42 |

## Recheck

| Option | Seeds | Runs within 10% | Cold runs within 10% | Lowest seed | Worst error, mean over seeds | Worst error of all | Delay error, median | Final T error [K] |
|---|---|---|---|---|---|---|---|---|
| width 512, learning rate falls, no nudge | 5 | 89 of 90 | 29 of 30 | 17 of 18 | 6.5% | 14.3% | 0.0% | 5 |
| width 256, learning rate falls, no nudge | 5 | 88 of 90 | 28 of 30 | 16 of 18 | 11.8% | 27.4% | 0.3% | 14 |
| width 128, learning rate falls, no nudge | 5 | 76 of 90 | 20 of 30 | 13 of 18 | 31.0% | 38.8% | 4.3% | 18 |
| width 256, learning rate constant, no nudge | 5 | 64 of 90 | 13 of 30 | 9 of 18 | 25.0% | 42.8% | 7.2% | 22 |
