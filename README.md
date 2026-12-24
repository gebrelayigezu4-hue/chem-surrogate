# chem-surrogate

**Neural-network surrogate for hydrogen–air ignition chemistry, trained on Cantera simulations.**

A small neural network that learns to step hydrogen–air ignition chemistry forward in time. It is trained on Cantera simulations and judged on two things: how well it reproduces ignition delay, and how much faster it runs than the stiff solver.

> **Status:** work in progress. Release v0.1 is planned for 29 Dec 2026.

![First ignition: H2–air at 1100 K](figures/first_ignition.png)

## Problem

*To write (Day 11): about 120 words on why stiff chemistry slows propulsion CFD, and what a learned surrogate could change.*

## Data

| | |
|---|---|
| Solver | Cantera 3.2.0, closed constant-pressure reactor |
| Mechanism | `h2o2.yaml`: 10 species, 29 reactions |
| Conditions | T0 = 1000–1400 K in 50 K steps, φ = 0.5–2.0 in steps of 0.1, 1 atm |
| Size | 144 ignition runs, 57,081 samples, one every 1 µs |
| Split, by whole runs | 97 training, 18 validation, 29 test |
| What the network sees | temperature and 8 mass fractions (Box–Cox, λ = 0.1), standardized |

![Ignition delay against 1000/T0 for three mixtures](figures/ignition_delay.png)

Above about 1150 K the ignition delays follow a straight Arrhenius line. Near 1000 K they climb above it, because H + O₂ + M → HO₂ + M competes with the branching reaction H + O₂ → O + OH.

## Method

*To write: features, model, training and rollout. See [docs/spec.md](docs/spec.md) for the plan.*

## Results

The 29 test runs were never used for training or for choosing settings. They were scored once, on 23 Dec 2026, after every setting was locked.

| Model | Test runs with ignition delay within 10% | Delay error, median | Delay error, worst |
|---|---|---|---|
| Linear regression | 1 of 29 | 91% | never ignites |
| **Network** (3 × 256, 3 random starts) | **27, 27 and 26 of 29** | 2.1%, 1.1% and 1.9% | 19%, 18% and 13% |

![Predicted against true ignition delay for the 29 test runs](figures/test.png)

- **From 1050 K up,** all three networks are within 10% on all 24 runs.
- **At 1000 K,** they are within 10% in 8 of 15 cases (5 runs × 3 networks). So the 10% goal is met for most conditions, but not at the coldest start.

Given only the starting state, the networks follow Cantera through the whole ignition (validation runs):

![Network rollouts against Cantera](figures/rollout_v2.png)

The network size and learning rate were chosen on the 18 validation runs, and the finalists were trained again with five new random starts:

![Validation runs within 10% for each network size](figures/tuning.png)

Full numbers: [test](results/test.md), [validation](results/table.md), [tuning](results/tuning.md). Analysis: [docs/spec.md](docs/spec.md). The speed comparison with Cantera is still to come.

## How to run

You need Python 3.10–3.14 (Cantera 3.2.0 doesn't support 3.15 yet).

```bash
python -m pip install -r requirements.txt
python src/first_ignition.py        # one ignition → figures/first_ignition.png
python src/simulate.py              # interactive: move sliders for T0, φ and pressure, and watch it ignite
python src/make_data.py             # 144 ignition runs (~10 s) → data/raw/*.npz, data/ignition_delays.csv
python src/explore.py               # plots of the dataset → figures/temperature_traces.png, figures/ignition_delay.png
python src/make_table.py            # training table → data/train.npz, val.npz, test.npz, scaler.npz, data/split.csv
python src/train_baseline.py        # linear regression → results/table.md
python src/train_mlp.py             # 3 neural networks (~1 min on a laptop CPU) → figures/loss.png, results/table.md
python src/rollout.py               # networks against Cantera → figures/rollout_v2.png
python src/score_test.py final      # the 29 test runs, scored once (already done: results/test.md)

# Optional: repeat the tuning (~8 min, 8 trainings at a time)
python src/make_nudged.py           # nudged training states with their true changes → data/nudged.npz
python src/tune.py noise            # then: width, recheck → results/tuning.md, figures/tuning.png
```

The raw runs and tables aren't stored in the repo (see `.gitignore`); `make_data.py` and `make_table.py` rebuild them.

## Limitations

*To write once there are results.*

## References

- Cantera: https://cantera.org
- Vijayarangan et al. (2024), *Energy and AI*, https://doi.org/10.1016/j.egyai.2023.100325
- Baykan et al. (2025), arXiv:2505.01957, https://arxiv.org/abs/2505.01957

## Licence

MIT. See [LICENSE](LICENSE).
