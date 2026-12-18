# chem-surrogate

**Neural-network surrogate for hydrogen–air ignition chemistry, trained on Cantera simulations.**

A small neural network that learns to step hydrogen–air ignition chemistry forward in time. It is trained on Cantera simulations and judged on two things: how well it reproduces ignition delay, and how much faster it runs than the stiff solver.

> **Status:** work in progress. Release v0.1 is planned for 29 Dec 2026.

![First ignition: H2–air at 1100 K](figures/first_ignition.png)

## Problem

*To write (Day 11): about 120 words on why stiff chemistry slows propulsion CFD, and what a learned surrogate could change.*

## Data

*To write (Day 13): the data card — mechanism, species, temperature and equivalence-ratio ranges, number of runs and samples, Cantera version.*

![Ignition delay against 1000/T0 for three mixtures](figures/ignition_delay.png)

Above about 1150 K the ignition delays follow a straight Arrhenius line. Near 1000 K they climb above it, because H + O₂ + M → HO₂ + M competes with the branching reaction H + O₂ → O + OH.

## Method

*To write: features, model, training and rollout. See [docs/spec.md](docs/spec.md) for the plan.*

## Results

*To come: the hero figure, the results table and an honest timing comparison.*

## How to run

You need Python 3.10–3.14 (Cantera 3.2.0 doesn't support 3.15 yet).

```bash
python -m pip install -r requirements.txt
python src/first_ignition.py        # one ignition → figures/first_ignition.png
python src/simulate.py              # interactive: move sliders for T0, φ and pressure, and watch it ignite
python src/make_data.py             # 144 ignition runs (~10 s) → data/raw/*.npz, data/ignition_delays.csv
python src/explore.py               # plots of the dataset → figures/temperature_traces.png, figures/ignition_delay.png
```

The raw runs aren't stored in the repo (see `.gitignore`); `make_data.py` rebuilds them exactly.

## Limitations

*To write once there are results.*

## References

- Cantera: https://cantera.org
- Vijayarangan et al. (2024), *Energy and AI*, https://doi.org/10.1016/j.egyai.2023.100325
- Baykan et al. (2025), arXiv:2505.01957, https://arxiv.org/abs/2505.01957

## Licence

MIT. See [LICENSE](LICENSE).
