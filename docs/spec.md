# Spec: chem-surrogate

*Written as a plan on 18 Dec 2026, before any result. Results and decisions were added as they came, up to version 0.1 on 29 Dec 2026. Where a later choice replaced the plan, a note says so.*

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
| Split | By whole runs: 97 train, 18 validation, 29 test (20%), fixed in `data/split.csv` |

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
2. **Transform:** Box–Cox with λ = 0.1 on the mass fractions, (Y^0.1 − 1) / 0.1, so trace radicals (H, O, OH, HO2) aren't drowned out. Then standardize every feature.
3. **Target:** the change in x over one Δt, standardized.
4. **Baseline:** linear regression (scikit-learn) on the same table.
5. **Main model:** MLP, 3 hidden layers × 128 units, GELU, Adam (learning rate 1e-3), about 50 epochs, PyTorch on CPU. *(Tuning later changed this to 256 units and a learning rate that falls to 0.)*
6. **Rollout:** start from a held-out initial state and apply the MLP step by step. After each step, clip mass fractions at 0 and renormalize them so they sum to 1.

## Hero figure

(a) Temperature vs time, NN rollout vs Cantera, for 3 held-out cases.
(b) Parity plot of predicted vs true ignition delay for every held-out run (log axes, with ±10% bands).

*Made on 29 Dec with `src/hero.py`. The three runs in (a) are the test runs with the middle mixture at 1000, 1200 and 1400 K, a rule fixed before drawing. Panel (b) uses the scores saved on 23 Dec.*

## Success metrics

- One-step test R² ≥ 0.99 on temperature.
- **Ignition-delay error < 10% on held-out runs** (the main metric).
- An honest timing comparison: NN vs Cantera for 10,000 states in one batch, and for single states. Batched NN steps are usually faster; single-state calls may not be. Say so either way.

**Were they met?** (29 Dec)

| Goal | Result | Met? |
|---|---|---|
| One-step test R² ≥ 0.99 on the temperature change | 0.9999 for all three networks | Yes |
| Ignition delay within 10% on held-out runs | 27, 27 and 26 of 29 | From 1050 K up, yes. At 1000 K, no |
| An honest timing comparison | 13× faster for 10,000 states at once, 18× slower for one ignition | Yes, reported both ways |

## Decisions

Settled on 18 Dec in `src/make_data.py`. To change one, edit the settings at the top of that file and re-run it.

- [x] **Grid:** T0 = 1000–1400 K in 50 K steps (9 values) × φ = 0.5–2.0 in 0.1 steps (16 values) = **144 runs**. Round steps give readable file names and make it easy to hold out whole rows or columns.
- [x] **Hot, short runs:** keep Δt = 1 µs and the full range. Measuring the delay to the nearest step costs at most about 3% at 1400 K, well inside the 10% target. If the hot runs do badly, that becomes a finding in the error analysis rather than something hidden by narrowing the range.
- [x] **Balancing fast and slow runs:** each run stops at max(3 × its ignition delay, 300 µs). That gives 301–1,174 samples per run (about 4:1) instead of 60–1,174 (20:1), and every run reaches the hot tail after ignition. Any weighting happens later, when the training table is built.
- [x] **Transform (20 Dec):** Box–Cox with λ = 0.1, not log. See the trial below.
- [x] **Split (20 Dec):** by whole runs, random with a fixed seed. Each T0 row gives 3 test and 2 validation runs; the 1000 K row gives 5 test runs, because that is where the second regime is. Validation runs are for choosing settings. Test runs are only for the final score.
- [x] **Weighting (20 Dec):** none. Every row is kept, including the flat tail.

### The dataset (18 Dec)

144 runs, 57,081 samples, 4.5 MB, generated in 7 s with Cantera 3.2.0. Every run ignited. Mass fractions sum to 1 within 2e-13, and none are negative. Radicals start at exactly 0 (the fresh mixture is only H2, O2 and N2), then climb through about 11 orders of magnitude (to about 1e-13 after the first step, up to about 1e-2). That's why the mass fractions need a log transform with a floor.

### What the exploration plots showed (18 Dec)

From `src/explore.py`:

- **Two regimes.** For φ = 1, the delays at 1200–1400 K fit an Arrhenius line with an effective activation energy of 64 kJ/mol, close to the 71 kJ/mol barrier of H + O₂ → O + OH in this mechanism. At 1000 K that line predicts 164 µs, but Cantera gives 312 µs (1.9× slower), because H + O₂ + M → HO₂ + M takes H atoms away from branching. The surrogate has to learn both regimes, so the held-out runs should include some near 1000 K.
- **Most runs stop before full equilibrium.** The final temperature is up to 106 K below the equilibrium value (worst case: 1100 K, φ = 2), because the last radicals recombine slowly. Ignition delay is unaffected. But the network never sees that last stretch, so compare rollouts with Cantera only up to each run's own end time. Raising `MIN_END` in `make_data.py` would cover it, at the cost of many more nearly flat samples.

`src/simulate.py` solves the same cases with the solver's own variable steps. All 144 delays agree with the dataset to within 1 µs, the sampling step.

## Data issues and fixes

From building the training table with `src/make_table.py` (20 Dec). It has 56,937 rows: 37,398 train, 7,005 validation and 12,534 test. Each row is the state now (T and 8 transformed mass fractions) and its change over the next 1 µs.

| Issue | What we measured | What we did |
|---|---|---|
| Tiny mass fractions | Radicals start at exactly 0 and climb to about 1e-2 | Box–Cox with λ = 0.1. It spreads out small values like a log does, but stays finite at 0, so no floor is needed |
| The first step of each run | From 0 to a trace amount in 1 µs. For 6 of the 8 species this is the largest change in the training rows, up to 28 standard deviations | Kept, because every rollout starts there. Box–Cox makes it smaller than a log does (28 against 34) |
| Flat tail after ignition | 71% of the training rows come after 1.3 × the ignition delay, and T changes by less than 1 K in 54% of all training rows | Kept. Thinning it made the end of the rollouts worse |
| Hot runs ignite in a few steps | At 1400 K there are about 18 rows before ignition | Nothing yet. To check in the error analysis |

**The trial behind the two choices.** A quick 3 × 128 network, 50 epochs, 3 random seeds per option, rolled out on the 18 validation runs. The test runs were not used.

| Table | Delay error, median | Runs within 10% | Final T error, median |
|---|---|---|---|
| Log with a 1e-12 floor, all rows | 2.7–14.1% | 8–17 of 18 | 60–115 K |
| **Box–Cox, all rows** | **2.6–4.0%** | **15–17 of 18** | **11–14 K** |
| Box–Cox, tail thinned 10× | 2.7–4.7% | 15–17 of 18 | 21–86 K |

Ranges are over the 3 seeds. Box–Cox wins mainly by being steadier. Two cautions: three seeds is a small sample, and the thinned table also got about half as many training steps, because it has half the rows. The worst single run was still 27–37% off with the chosen table, so the 10% target is not met everywhere yet.

**What the test set can and cannot show.** The held-out runs sit on the same grid as the training runs, so most of them have close neighbours in the training set. A good score means the network interpolates well inside 1000–1400 K and φ = 0.5–2.0 at 1 atm. It says nothing about conditions outside that range.

## First results (23 Dec), before tuning

All scores here are on the **18 validation runs**. The test runs have not been used. Numbers for every model are in `results/table.md`.

**How we score.** One-step R² is measured on the *change* over 1 µs, not on the next state. A model that says "nothing happens" gets R² = 0.9997 on the next temperature, which would look like a success. On the change it gets −0.16.

**Linear baseline** (`src/train_baseline.py`): R² = 0.73 on the temperature change, but in rollout only 10 of 18 runs ignite and none has a delay within 10%. The cold runs drift below 0 K and blow up. So one-step scores alone don't show whether a model can simulate anything.

**MLP** (`src/train_mlp.py`), three random starts:

| Seed | R² of ΔT | Delay error, median | Worst | Within 10% |
|---|---|---|---|---|
| 0 | 0.9995 | 3.6% | 30.0% | 16 of 18 |
| 1 | 0.9990 | 2.7% | 5.0% | 18 of 18 |
| 2 | 0.9995 | 5.2% | 23.9% | 14 of 18 |

Seed 1 has the lowest one-step R² and the best rollouts, so R² can't be used to pick the best network.

### Where it goes wrong

- **Cold starts.** Every error above 10% is at 1100 K or below, and every error above 15% is at 1000 K or 1050 K. Hot runs need about 20 steps to ignite; a 1000 K run needs about 300, so a small bias is repeated far more often.
- **Before ignition, not during the jump.** Starting the rollout from Cantera's state at 80% of the ignition delay brings the error below 1% for all four cold validation runs.
- **The network leaves the states it was trained on.** Take T0 = 1000 K, φ = 0.9 with seed 0, which ignites 30% early. On Cantera's own states, its radical growth is only 5–8% too fast. On its own rollout it has 1.6 times too many H atoms after 20 µs, 2.8 times too many after 50 µs, and the H atoms then grow 1.8 times as fast as they should. See "What the tuning taught us" below for the cause.
- **The first steps matter in this run.** Starting it from Cantera's state at 20 µs cuts the error from −30% to −4%. This is not general: the networks trained with a falling learning rate only improve clearly when started at about 50 µs.
- **The early and late errors can cancel.** For the same run, seed 1 is 2% off from the start, but 13% off when it starts from Cantera's state at 20 µs. Part of its good score is luck.
- **Hydrogen isn't conserved.** We only force the mass fractions to add up to the right total. The number of H atoms still drifts: by 5–7% in the median run and by 47% in the worst (seed 0). In Cantera it is constant to 1e-11 percent. This run also ends 380 K too hot.

### One fix tried

The loss still jumps up and down late in training (`figures/loss.png`), so we let the learning rate fall to zero along a cosine curve. Same seeds, same epochs:

| Learning rate | Within 10% (3 seeds) | Worst delay error | Final T error, median |
|---|---|---|---|
| Constant 1e-3 (current) | 14–18 of 18 | 5–30% | 24–50 K |
| Falling to 0 | 15–17 of 18 | 27–37% | 11–14 K |

It clearly improves the end of the runs, but not the cold ignition delays, so the two problems have different causes. Not adopted yet: decide together with the next experiments.

## Tuning (23 Dec)

Script: `src/tune.py`. Numbers: `results/tuning.md`. Validation runs only.

**Rule, fixed before the first result:** (1) most validation runs within 10%, over all seeds; (2) if tied, the smaller worst error; (3) a bigger network must be clearly better, because it is slower.

| Tested | Result |
|---|---|
| Nudged training states (0.3%, 1% and 3% of each column's spread), with the old answer or with Cantera's true answer | No effect: 47–49 of 54 for every option |
| Width 64, 128, 256, 512 | 36, 48, 52 and 54 of 54 |

The finalists again, with 5 new random starts:

| Width | Learning rate | Within 10% | Worst error, mean over seeds | Time per state, relative to 128 |
|---|---|---|---|---|
| 512 | falls | 89 of 90 | 6.5% | 5.6× |
| **256** | **falls** | **88 of 90** | 11.8% | **1.8×** |
| 128 | falls | 76 of 90 | 31.0% | 1× |
| 256 | constant | 64 of 90 | 25.0% | 1.8× |

**Chosen: width 256, learning rate falling to 0, no nudges.** Size 512 has a smaller worst error, but gets only one more run right out of 90 and costs about three times as much per state as 256. The times are a rough measurement (batch of 10,000, one thread); the proper timing comes later.

### What the tuning taught us

- **Three seeds are not enough.** With seeds 0–2, a constant learning rate looked almost as good as a falling one at width 256 (51 against 52 of 54). With five new seeds it was far worse (64 against 88 of 90).
- **The networks drift off the true path.** On Cantera's own cold states, widths 128 and 256 both get the growth rate of H atoms right to about 2%. In their own rollouts the error is 22% for width 128 and 7% for width 256. The drift is largest in HO2 and H2O2, and width 256 drifts about half as far.
- **Why the nudges didn't help is still open.** The drift in HO2 and H2O2 (0.1–0.2 of the spread) is several times larger than our largest nudge (0.03), and it isn't random. Larger nudges in those two species are an idea for later.
- **Temperature is not the cause.** Feeding the true temperature into the cold rollouts barely helps (mean error 9% instead of 11%). Feeding the true H, O and OH brings it below 1%.
- **Hydrogen is conserved better, but not exactly.** The worst drift fell from 47% to 5%.

### What is still wrong

The run at 1000 K, φ = 0.9 is missed by 2 of the 3 final networks (−11% and −12%). Over all 8 seeds, every miss at width 256 is at 1000 K. The test set has 5 runs at 1000 K out of 29, so expect a few misses there.

### How the test runs will be scored

Once, with the three networks of `src/train_mlp.py` (seeds 0, 1, 2). We report all three, not the best one. After that, no setting changes.

**Locked on 23 Dec 2026, before scoring:** width 256, 3 hidden layers, 50 epochs, batch 256, learning rate 1e-3 falling to 0, no nudges, seeds 0, 1 and 2. When one number is needed (CV, statement of purpose), it is the middle one of the three networks, not the best.

## Final test (23 Dec): the 29 test runs, scored once

Script: `src/score_test.py`. Numbers: `results/test.md`. Fingerprints of the three networks are in `results/test.json`.

| Network | Within 10% | Delay error, median | Worst |
|---|---|---|---|
| Seed 0 | 27 of 29 | 2.1% | 19.1% |
| Seed 1 | 27 of 29 | 1.1% | 17.8% |
| Seed 2 | 26 of 29 | 1.9% | 13.3% |
| Middle value of each column | 27 of 29 | 1.9% | 17.8% |
| Linear regression | 1 of 29 | 91.3% | never ignites |

- **What we quote:** the range over the three networks, 26–27 of 29 within 10% and a median error of 1.1–2.1%. The middle values come from different networks, so they don't describe any single one.
- **The main goal (within 10%) is met from 1050 K up:** 72 of 72 cases (24 runs × 3 networks), worst 9.1%.
- **It is not met at 1000 K:** 8 of 15 cases, worst 19.1%.
- **Validation and test agree** (about 96% and 92% of cases), so the tuning did not overfit the validation runs badly.
- **Resolution:** delays are read to the nearest 1 µs, so at 1400 K one step already counts as 5.6%.

**A likely reason for the misses, not tested:** at 1000 K the random split left only one training run below φ = 1.0 (φ = 0.6). Six of the seven misses are at φ = 0.5–0.8. 1000 K is also the edge of the grid, so the networks have no colder runs to learn from.

**If we improve the model later,** for example with more training runs near 1000 K, these 29 runs can't judge it fairly any more. We would make new test runs with Cantera, at temperatures between the grid points.

## Speed (24 Dec)

Script: `src/speed.py`. Numbers: `results/speed.md`. Laptop with an AMD Ryzen AI 7 350, one core for each side, no GPU.

**Rules, fixed before the first timing:** the same job for both (temperature and mass fractions in and out, all conversions included); the same core count, taking turns; Cantera at its best; and the result is reported either way.

**Added after the first results:** the steadiness check, the job with 1,000 whole ignitions, and two more Cantera settings (atol 1e-13). All three make the test stricter. Before the faster Cantera setting was added, the first row read 14–15×.

**Which Cantera?** Its default tolerances are far stricter than the network can match. We used the fastest tolerance that is still at least as accurate as the best network on both exams: rtol 1e-3, atol 1e-13. The absolute tolerance has to stay small because the radicals start out tiny. A tighter setting for the radicals costs almost nothing, so in fact this Cantera is about three times more accurate than the network on one step.

| Job | Cantera | Network | Network is (3 runs) |
|---|---|---|---|
| 10,000 states at once, time per state | 40 µs | 3.1 µs | **12.6, 13.1 and 13.5× faster** |
| One state | 41 µs | 64 µs | 1.5–1.6× slower |
| One whole ignition | 1.35 ms | 24 ms | 18–19× slower |
| 1,000 whole ignitions at once, time per ignition | 1.35 ms | 1.1 ms | 1.2× faster |

The saved run is the one with the middle ratio. The network breaks even at about 2 states per call.

### Why the winner changes

- **The network has a fixed cost per call,** about 60 µs. Shared by 10,000 states it disappears; with one state it is nearly everything.
- **Cantera pays for restarting.** Restarting for every state costs 40 µs per simulated microsecond. Following one ignition without restarting costs about 3.5 µs. So most of the 13× comes from the restarts that a flow solver forces on it.

### Limits of this comparison

- **Python overhead:** 5.5 of Cantera's 40 µs are spent in the Python loop around it. Without them, the network would be about 11× faster.
- **Not the fastest possible chemistry solver:** compiled solvers with an analytical Jacobian exist, and we didn't test one. Cantera's preconditioned solver for large mechanisms was slower here (79 µs against 47 µs at rtol 1e-5).
- **Our time step is 1 µs.** With a longer flow time step, Cantera restarts less often, while the network must take more steps. We expect the advantage to shrink then. Not tested.
- **The mechanism is small** (10 species). Larger ones should favour a surrogate more. Not tested.
- **Training isn't free.** Data and training take about 50 s, repaid after about 1.4 million state updates (10,000 cells for 140 time steps).

### Runs we rejected

Two runs were not steady: in the first, the laptop was plugged in halfway and the processor sped up; in the other, the speed also changed. `src/speed.py` now checks this (Cantera's time per state must agree between the first two jobs) and saves nothing if it fails. One of the three runs we kept was about 1.45× slower throughout, on both sides, so its ratios are still valid.
