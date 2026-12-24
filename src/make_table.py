"""Turn the raw ignition runs into a training table for the neural network.

Each row of the table is one small lesson:
    X  = the gas now                 (temperature + 8 transformed mass fractions)
    dX = how X changes in the next DT (1 us)
so a model that learns X -> dX can step the chemistry forward by itself.

Run it from the repo root, after src/make_data.py:
    python src/make_table.py

Outputs:
    data/train.npz    rows the model learns from
    data/val.npz      rows for choosing settings (network width, when to stop, ...)
    data/test.npz     rows for the final score: don't look at these until the end
    data/scaler.npz   mean and spread of each column, from the training rows only
    data/split.csv    which run went where
"""
import csv
from pathlib import Path

import numpy as np

from make_data import DT, PHI_GRID, RAW_DIR, ROOT, T0_GRID

DATA_DIR = ROOT / "data"

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
# The species the model sees. N2 and AR are left out: no reaction in this
# mechanism makes or consumes them, so they stay constant during a run.
SPECIES = ["H2", "H", "O", "O2", "OH", "H2O", "HO2", "H2O2"]
COLUMNS = ["T"] + SPECIES

# Box-Cox power. Small enough to spread out the trace radicals like a log does,
# but unlike a log it is finite at Y = 0, where every radical starts.
LAMBDA = 0.1

# How many of the 16 runs at each T0 are held out. The coldest row gets more
# test runs because that is where the second regime (the Arrhenius bend) is.
TEST_PER_T0 = 3
TEST_AT_COLDEST = 5
VAL_PER_T0 = 2
SEED = 0                # fixes the random choice, so the split never changes


# ---------------------------------------------------------------------------
# The transform and its inverse. Training and rollout must use the same pair,
# so later scripts import these instead of rewriting them.
# ---------------------------------------------------------------------------
def to_features(T, Y):
    """Temperature [K] and mass fractions (..., 8) -> features (..., 9)."""
    Y = np.maximum(Y, 0.0)                       # a power of a negative is nan
    Z = (Y ** LAMBDA - 1.0) / LAMBDA
    return np.concatenate([np.asarray(T)[..., None], Z], axis=-1)


def from_features(X):
    """Features (..., 9) -> temperature [K] and mass fractions (..., 8)."""
    Y = np.maximum(LAMBDA * X[..., 1:] + 1.0, 0.0) ** (1.0 / LAMBDA)
    return X[..., 0], Y


# ---------------------------------------------------------------------------
# Building the table
# ---------------------------------------------------------------------------
def run_name(T0, phi):
    return f"T{T0:.0f}_phi{phi:.2f}"


def make_split():
    """Give every run one label: 'train', 'val' or 'test'.

    We split whole runs, never single rows. Neighbouring rows of one run are
    nearly identical, so a shuffled split would put near-copies of the training
    rows in the test set and the score would look far better than it is.
    """
    rng = np.random.default_rng(SEED)
    split = {}
    for T0 in T0_GRID:
        n_test = TEST_AT_COLDEST if T0 == T0_GRID[0] else TEST_PER_T0
        for rank, i in enumerate(rng.permutation(len(PHI_GRID))):
            if rank < n_test:
                label = "test"
            elif rank < n_test + VAL_PER_T0:
                label = "val"
            else:
                label = "train"
            split[(float(T0), float(PHI_GRID[i]))] = label
    return split


def load_rows(T0, phi):
    """Read one run and return its rows: (X, dX, t)."""
    with np.load(RAW_DIR / f"{run_name(T0, phi)}.npz") as run:
        t, T, Y = run["t"], run["T"], run["Y"]
        names = [str(s) for s in run["species"]]
    Y = Y[:, [names.index(s) for s in SPECIES]]
    X = to_features(T, Y)
    # Row i is "state i" and "state i+1 minus state i". The last state has no
    # next state, so a run with n samples gives n - 1 rows.
    return X[:-1], np.diff(X, axis=0), t[:-1]


def build_part(split, label):
    """Stack the rows of every run with this label."""
    X, dX, t, run = [], [], [], []
    for (T0, phi), run_label in split.items():
        if run_label != label:
            continue
        x, dx, times = load_rows(T0, phi)
        X.append(x)
        dX.append(dx)
        t.append(times)
        run += [run_name(T0, phi)] * len(x)
    return {"X": np.vstack(X), "dX": np.vstack(dX), "t": np.concatenate(t),
            "run": np.array(run), "columns": np.array(COLUMNS), "dt": DT}


def print_split_map(split):
    """Show the split as a grid: rows are T0, columns are phi."""
    letter = {"train": ".", "val": "v", "test": "T"}
    print("Split of the 144 runs (. = train, v = validation, T = test)")
    print("  phi   " + " ".join(f"{phi:3.1f}" for phi in PHI_GRID))
    for T0 in T0_GRID:
        cells = [letter[split[(float(T0), float(phi))]] for phi in PHI_GRID]
        print(f"  {T0:.0f} K " + " ".join(f"{c:>3}" for c in cells))


def main():
    split = make_split()
    print_split_map(split)
    print()

    parts = {label: build_part(split, label) for label in ("train", "val", "test")}
    for label, part in parts.items():
        np.savez_compressed(DATA_DIR / f"{label}.npz", **part)
        n_runs = len(np.unique(part["run"]))
        print(f"{label:5s}: {n_runs:3d} runs, {len(part['X']):6,} rows "
              f"-> data/{label}.npz")

    # The scaler: subtract the mean and divide by the spread, so that every
    # column is about the same size (T is ~2000, the others ~ -10 to 0).
    # It uses the training rows only. If validation or test rows were included,
    # the model would get a hint about data it is meant never to have seen.
    train = parts["train"]
    np.savez(DATA_DIR / "scaler.npz",
             x_mean=train["X"].mean(axis=0), x_std=train["X"].std(axis=0),
             dx_mean=train["dX"].mean(axis=0), dx_std=train["dX"].std(axis=0),
             columns=np.array(COLUMNS))

    with open(DATA_DIR / "split.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "T0_K", "phi", "part"])
        for (T0, phi), label in sorted(split.items()):
            writer.writerow([run_name(T0, phi), int(T0), phi, label])

    print()
    print("Typical values in the training rows:")
    print(f"  {'column':7s}{'mean':>10s}{'spread':>10s}{'change per step (spread)':>28s}")
    for j, name in enumerate(COLUMNS):
        print(f"  {name:7s}{train['X'][:, j].mean():10.2f}"
              f"{train['X'][:, j].std():10.2f}{train['dX'][:, j].std():28.4f}")


if __name__ == "__main__":
    main()
