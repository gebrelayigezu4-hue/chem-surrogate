"""Nudge every training state a little and ask Cantera what happens next.

In a rollout the network lands on states that are slightly wrong. The training
table has no such states, because Cantera's own path is always right. This
script makes some: it adds a small random error to each training state, then
runs Cantera for 1 us from there to get the correct change.

Only training rows are nudged. Validation and test runs stay as they are.

Run it from the repo root, after src/make_table.py (about 20 s):
    python src/make_nudged.py

Output:
    data/nudged.npz   for each size s: X_s (nudged states) and dX_s (their true change)
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor

import cantera as ct
import numpy as np

from make_data import DT, MECH, P0
from make_table import DATA_DIR, SPECIES, from_features, to_features

# Size of the nudge, as a fraction of each column's spread in the training rows.
# 0.01 is about 6 K in temperature.
SIZES = (0.003, 0.01, 0.03)
SEED = 0
WORKERS = min(6, os.cpu_count() or 1)


def true_change(X):
    """The exact change of each state over one step, from Cantera."""
    gas = ct.Solution(MECH)
    gas.TP = 1000.0, P0
    reactor = ct.IdealGasConstPressureReactor(gas, clone=False)
    net = ct.ReactorNet([reactor])
    where = [gas.species_index(s) for s in SPECIES]
    nitrogen = gas.species_index("N2")
    T, Y = from_features(X)
    dX = np.empty_like(X)
    full = np.zeros(gas.n_species)
    for i in range(len(X)):
        full[:] = 0.0
        full[where] = Y[i]
        full[nitrogen] = 1.0 - Y[i].sum()        # nitrogen fills the rest
        gas.TPY = T[i], P0, full
        reactor.syncState()                      # tell the reactor its state changed
        net.initial_time = 0.0
        net.reinitialize()
        net.advance(DT)
        dX[i] = to_features(np.array(reactor.T), reactor.phase.Y[where]) - X[i]
    return dX


def nudge(X, spread, size, rng):
    """Add a random error of the given size, keeping the state physical."""
    total = from_features(X)[1].sum(axis=1, keepdims=True)
    T, Y = from_features(X + size * spread * rng.standard_normal(X.shape))
    Y = Y * total / Y.sum(axis=1, keepdims=True)  # same rule as in the rollout
    return to_features(T, Y)


def main():
    with np.load(DATA_DIR / "train.npz") as f:
        X, dX = f["X"], f["dX"]
    with np.load(DATA_DIR / "scaler.npz") as f:
        spread, dx_spread = f["x_std"], f["dx_std"]
    rng = np.random.default_rng(SEED)
    out = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        # Check the tool first: without a nudge it must give back the table.
        sample = rng.choice(len(X), 3000, replace=False)
        again = np.vstack(list(pool.map(true_change, np.array_split(X[sample], WORKERS))))
        worst = np.max(np.abs(again - dX[sample]) / dx_spread)
        print(f"Check without a nudge: largest difference from the table is {worst:.1e} of the spread")
        assert worst < 1e-2, "Cantera does not reproduce the training table"
        for size in SIZES:
            start = time.perf_counter()
            nudged = nudge(X, spread, size, rng)
            change = np.vstack(list(pool.map(true_change, np.array_split(nudged, 4 * WORKERS))))
            assert np.all(np.isfinite(change))
            out[f"X_{size}"], out[f"dX_{size}"] = nudged, change
            differs = np.sqrt(np.mean(((change - dX) / dx_spread) ** 2))
            print(f"size {size}: {len(X):,} states in {time.perf_counter() - start:.0f} s | "
                  f"true change differs from the old answer by {differs:.2f} of the spread")
    np.savez_compressed(DATA_DIR / "nudged.npz", **out)
    print("Saved data/nudged.npz")


if __name__ == "__main__":
    main()
