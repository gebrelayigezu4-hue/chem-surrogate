# Spec: chem-surrogate

*Draft, 18 Dec 2026. The question, data, model and metrics were agreed when the project was chosen. The sections marked "your call" are still open.*

## The question

Can a small neural network, trained on Cantera simulations, step hydrogen–air ignition chemistry forward by Δt = 1 µs well enough to reproduce the **ignition delay within 10%** on conditions it has never seen? And is it actually faster than Cantera's stiff solver?

This is a small reproduction inspired by Prof. Hong Im's group at KAUST (Vijayarangan et al. 2024; Baykan et al. 2025).

## Data

| | |
|---|---|
| Solver | Cantera 3.2.0, `IdealGasConstPressureReactor` (closed, well-mixed, constant pressure) |
| Mechanism | `h2o2.yaml` (ships with Cantera): 10 species (H2, H, O, O2, OH, H2O, HO2, H2O2, AR, N2), 29 reactions |
| Pressure | 1 atm, fixed |
| Grid | T0 = 1000–1400 K (about 10 values) × φ = 0.5–2.0 (about 15 values) ≈ 150 runs |
| Sampling | Fixed Δt = 1 µs; each run goes to about 3× its ignition delay |
| Saved per run | t, T and all 10 mass fractions → `data/raw/*.npz` (not committed; rebuilt by `src/make_data.py`) |
| Split | By whole runs: about 20% of the (T0, φ) cases held out, including a few at the edges of the grid |

**Reference case** (`src/first_ignition.py`): 1100 K, φ = 1 → ignition delay **89 µs**, 2,729 K after 1 ms.

### What the first checks showed (18 Dec)

Ignition delay (time of max dT/dt) at the corners of the grid:

| T0 | φ = 0.5 | φ = 1.0 | φ = 2.0 |
|---|---|---|---|
| 1000 K | 304 µs | 312 µs | 391 µs |
| 1100 K | 91 µs | 89 µs | 102 µs |
| 1200 K | 48 µs | 45 µs | 51 µs |
| 1400 K | 20 µs | 18 µs | 20 µs |

- **The runs are cheap:** every corner takes 0.2 s or less, so all 150 runs take well under a minute.
- **Delay depends mostly on T0, hardly on φ.** The 1400 K runs ignite 15–20× sooner than the 1000 K runs.
- **Hot runs are short on data.** At 1400 K there are only about 18 samples before ignition, and the temperature jump spans just a few steps of 1 µs. Measuring the delay to the nearest 1 µs alone gives up to about 3% error there.
- **The data is unbalanced.** If every run goes to 3× its delay, a 1000 K run gives about 1,000 samples and a 1400 K run about 60. The model would mostly learn slow cases.

## Model

1. **Input:** x = [T, transformed Yₖ] for the 8 reacting species. N2 and AR are dropped: at fixed pressure, T and the 8 mass fractions fix everything else, because the mass fractions sum to 1.
2. **Transform:** log or Box–Cox on the mass fractions, floored at 1e-12, so trace radicals (H, O, OH, HO2) aren't drowned out. Then standardize every feature.
3. **Target:** the change in x over one Δt, standardized.
4. **Baseline:** linear regression (scikit-learn) on the same table.
5. **Main model:** MLP, 3 hidden layers × 128 units, GELU, Adam (learning rate 1e-3), about 50 epochs, PyTorch on CPU.
6. **Rollout:** start from a held-out initial state and apply the MLP step by step. After each step, clip mass fractions at 0 and renormalize them so they sum to 1.

## Hero figure

(a) Temperature vs time, NN rollout vs Cantera, for 3 held-out cases.
(b) Parity plot of predicted vs true ignition delay for every held-out run (log axes, with ±10% bands).

## Success metrics

- One-step test R² ≥ 0.99 on temperature.
- **Ignition-delay error < 10% on held-out runs** (the main metric).
- An honest timing comparison: NN vs Cantera for 10,000 states in one batch, and for single states. Batched NN steps are usually faster; single-state calls may not be. Say so either way.

## Your call (decide by Day 10, when you write `make_data.py`)

- [ ] **Exact grid:** for example `np.linspace(1000, 1400, 10)` × `np.linspace(0.5, 2.0, 16)` = 160 runs?
- [ ] **How to handle the hot, short runs:** keep Δt = 1 µs and accept coarse ignition there; *or* narrow the range to 1000–1300 K; *or* use a smaller Δt (0.5 µs) for everything.
- [ ] **How to balance fast and slow runs:** run every case for the same number of steps (for example 1,000), *or* weight samples by run when training.
- [ ] **Transform:** log or Box–Cox.

## Data issues and fixes

*Fill in on Day 13, once you've built the training table: tiny mass fractions, the long flat tail after ignition, and what you did about each.*
