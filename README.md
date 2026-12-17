# chem-surrogate

**Neural-network surrogate for hydrogen–air ignition chemistry, trained on Cantera simulations.**

A small neural network that learns to step hydrogen–air ignition chemistry forward in time. It is trained on Cantera simulations and judged on two things: how well it reproduces ignition delay, and how much faster it runs than the stiff solver.

> **Status:** work in progress. Release v0.1 is planned for 29 Dec 2026.

![First ignition: H2–air at 1100 K](figures/first_ignition.png)

## Problem

*To write (Day 11): about 120 words on why stiff chemistry slows propulsion CFD, and what a learned surrogate could change.*

## Data

*To write (Day 13): the data card — mechanism, species, temperature and equivalence-ratio ranges, number of runs and samples, Cantera version.*

## Method

*To write: features, model, training and rollout. See [docs/spec.md](docs/spec.md) for the plan.*

## Results

*To come: the hero figure, the results table and an honest timing comparison.*

## How to run

You need Python 3.10–3.14 (Cantera 3.2.0 doesn't support 3.15 yet).

```bash
python -m pip install -r requirements.txt
python src/first_ignition.py        # one ignition → figures/first_ignition.png
```

## Limitations

*To write once there are results.*

## References

- Cantera: https://cantera.org
- Vijayarangan et al. (2024), *Energy and AI*, https://doi.org/10.1016/j.egyai.2023.100325
- Baykan et al. (2025), arXiv:2505.01957, https://arxiv.org/abs/2505.01957

## Licence

MIT. See [LICENSE](LICENSE).
