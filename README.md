# chem-surrogate

**Neural-network surrogate for hydrogen–air ignition chemistry, trained on Cantera simulations.**

A small neural network that learns to step hydrogen–air ignition chemistry forward in time. It is trained on Cantera simulations and judged on two things: how well it reproduces ignition delay, and how much faster it runs than the stiff solver.

- **Accuracy:** ignition delay within 10% on 26–27 of 29 test runs it had never seen (three networks, all reported). A linear regression manages 1 of 29.
- **Speed:** 13× faster than Cantera at matched accuracy for 10,000 states at once, but 18× slower for a single ignition.
- **Weak spot:** the coldest starts, at 1000 K, where only 8 of 15 cases are within 10%.

*Version 0.1, 29 December 2026.*

![Network rollouts against Cantera on three test runs, and predicted against true ignition delay for all 29 test runs](figures/hero.png)

*The networks get only the starting state. The three runs in (a) were chosen by a fixed rule (the middle mixture at each temperature), not because they look good.*

## Problem

To simulate a flame in an engine, a flow solver splits the engine into many small cells and has to update the chemistry in every cell, at every time step. That chemistry is *stiff*: some reactions finish in a tiny fraction of the time that others need. A simple solver would need extremely small steps to stay stable, so codes like Cantera use implicit solvers, which take larger steps but do much more work in each one.

The cost adds up. In this project's timings, Cantera needs 40 µs of computer time to advance one state by 1 µs. For a million cells over 1,000 such steps, that is about 11 hours on one CPU core, for the chemistry alone. At the network's 3 µs per state, it would be about 51 minutes.

So the question here is: can a small neural network take over that step, stay accurate when it runs on its own output, and really be faster?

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

The network learns one thing: given the gas now, how does it change in the next 1 µs? Repeating that step simulates a whole ignition.

```
x(t + 1 µs) = x(t) + network(x(t))        x = [temperature, 8 transformed mass fractions]
```

1. **Inputs.** Temperature and the mass fractions of the 8 reacting species (H2, H, O, O2, OH, H2O, HO2, H2O2). Nitrogen never reacts in this mechanism, so it is left out.
2. **Transform.** Before ignition, the radicals grow through about 11 orders of magnitude. A Box–Cox transform, (Y^0.1 − 1) / 0.1, spreads the tiny values out like a logarithm does, but still works at zero, where every radical starts. Then every column is standardized.
3. **Network.** 9 inputs, 3 hidden layers of 256 units (GELU), 9 outputs: 136,457 weights.
4. **Training.** 37,398 one-step examples, mean squared error, Adam, 50 epochs, batches of 256, and a learning rate that falls from 1e-3 to 0. It is trained three times from different random starts, because one good network could be luck.
5. **Rollout.** The network gets the starting state only, then feeds on its own output for up to 1,173 steps. After each step, negative mass fractions are set to zero and the rest are rescaled to the right total.
6. **Judging.** Ignition delay is the time of the fastest temperature rise. The goal is an error below 10%.

Why not judge the single step? Because it hides failure. A linear regression explains 73% of the one-step temperature change (R² = 0.73), and still gets only 1 of 29 ignitions right.

## Results

The 29 test runs were never used for training or for choosing settings. They were scored once, on 23 Dec 2026, after every setting was locked.

| Model | Test runs with ignition delay within 10% | Delay error, median | Delay error, worst |
|---|---|---|---|
| Linear regression | 1 of 29 | 91% | never ignites |
| **Network** (3 × 256, 3 random starts) | **27, 27 and 26 of 29** | 2.1%, 1.1% and 1.9% | 19%, 18% and 13% |

- **From 1050 K up,** all three networks are within 10% on all 24 runs.
- **At 1000 K,** they are within 10% in 8 of 15 cases (5 runs × 3 networks). So the 10% goal is met for most conditions, but not at the coldest start.

The network size and learning rate were chosen on the 18 validation runs, and the finalists were trained again with five new random starts:

![Validation runs within 10% for each network size](figures/tuning.png)

Full numbers: [test](results/test.md) ([figure](figures/test.png)), [validation](results/table.md), [tuning](results/tuning.md). Analysis: [docs/spec.md](docs/spec.md).

### Is it faster than Cantera?

For many states at once, yes. For one ignition, no. Each side gets one CPU core, and Cantera uses its fastest setting that is still at least as accurate as the network.

| Job | Cantera | Network | Network is |
|---|---|---|---|
| 10,000 states at once, 1 µs each (time per state) | 40 µs | 3.1 µs | **13× faster** |
| One state, 1 µs | 41 µs | 64 µs | 1.5× slower |
| One whole ignition | 1.4 ms | 24 ms | 18× slower |
| 1,000 whole ignitions at once (time per ignition) | 1.4 ms | 1.1 ms | 1.2× faster |

![Time per state against the number of states handed over at once](figures/speed.png)

The network gains when Cantera must restart for every state, as in a flow solver that updates each cell's chemistry in every time step. When Cantera can follow one ignition without restarting, the gain almost disappears. Against Cantera's default precision, the first row would read 28×. Details: [results/speed.md](results/speed.md).

## How to run

You need Python 3.10–3.14 (Cantera 3.2.0 doesn't support 3.15 yet).

```bash
git clone https://github.com/gebrelayigezu4-hue/chem-surrogate.git
cd chem-surrogate
python -m pip install -r requirements.txt

python src/first_ignition.py        # one ignition → figures/first_ignition.png
python src/simulate.py              # interactive: move sliders for T0, φ and pressure, and watch it ignite
python src/make_data.py             # 144 ignition runs (~10 s) → data/raw/*.npz, data/ignition_delays.csv
python src/explore.py               # plots of the dataset → figures/temperature_traces.png, figures/ignition_delay.png
python src/make_table.py            # training table → data/train.npz, val.npz, test.npz, scaler.npz, data/split.csv
python src/train_baseline.py        # linear regression → results/table.md
python src/train_mlp.py             # 3 neural networks (1–2 min on a laptop CPU) → figures/loss.png, results/table.md
python src/rollout.py               # networks against Cantera, validation runs → figures/rollout_v2.png
python src/hero.py                  # the figure at the top of this page → figures/hero.png
python src/score_test.py rehearse   # the test script, on the validation runs
python src/speed.py                 # network against Cantera, timed (~35 s, laptop plugged in) → results/speed.md, figures/speed.png

# Optional: repeat the tuning (~8 min, 8 trainings at a time)
python src/make_nudged.py           # nudged training states with their true changes → data/nudged.npz
python src/tune.py noise            # then: width, recheck → results/tuning.md, figures/tuning.png
```

The raw runs, tables and trained networks aren't stored in the repo (see `.gitignore`); the scripts above rebuild them. The 29 test runs were scored with `python src/score_test.py final`, which refuses to run a second time.

## Limitations

- **Only inside the training range.** The test runs lie on the same grid as the training runs: 1000–1400 K, φ = 0.5–2.0, 1 atm. They show that the network interpolates well. They say nothing about other temperatures, mixtures or pressures.
- **Cold starts are not solved.** At 1000 K the worst ignition delay is 19% off. A cold run needs about 300 steps to ignite instead of about 20, so small errors in the radicals have more time to grow.
- **Atoms are not conserved exactly.** Only the total mass is corrected after each step. The number of hydrogen atoms drifts by up to about 5% on the validation runs.
- **Chemistry only.** This is one well-mixed parcel of gas with a fixed 1 µs step. It has not been connected to a flow solver, so the hours in "Problem" are an estimate from the timings, not a measured CFD speed-up.
- **The speed test has limits too.** It compares one CPU core with Cantera called from Python. Compiled chemistry solvers and GPUs were not tested.
- **The test runs are used up.** Any later change to the model needs new test runs to be judged fairly.

**Next steps:** more training runs near 1000 K, new test runs between the grid points, and a network that conserves atoms by design.

## How it was made

I built this project with help from Claude, Anthropic's AI assistant, including the code and the text of this README.

## References

- Cantera: https://cantera.org
- Vijayarangan et al. (2024), *Energy and AI*, https://doi.org/10.1016/j.egyai.2023.100325
- Baykan et al. (2025), arXiv:2505.01957, https://arxiv.org/abs/2505.01957

## Licence

MIT. See [LICENSE](LICENSE).
