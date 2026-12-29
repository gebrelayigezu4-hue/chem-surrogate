"""The exam every model takes, so the comparison between them is fair.

This file is not run directly. The training scripts import it. A model is just
a function  predict_change(X) -> dX  (features now -> their change in 1 us),
and it is judged twice:

1. One step:  given the TRUE state, how well does it predict the next change?
2. Rollout:   given only the START, can it simulate the whole ignition by
              feeding on its own output hundreds of times? This is the real job.
"""
import csv
import json

import numpy as np

from make_data import DT, IGNITION_RISE, RAW_DIR, ROOT
from make_table import COLUMNS, DATA_DIR, SPECIES, from_features, to_features

RESULTS_DIR = ROOT / "results"
RESULTS_JSON = RESULTS_DIR / "scores.json"
RESULTS_TABLE = RESULTS_DIR / "table.md"

DELAY_TARGET = 0.10     # the project's goal: ignition delay within 10%


def load_part(label):
    """Read one part of the training table ('train', 'val' or 'test')."""
    with np.load(DATA_DIR / f"{label}.npz") as f:
        return {k: f[k] for k in f.files}


def load_scaler():
    with np.load(DATA_DIR / "scaler.npz") as f:
        return {k: f[k] for k in f.files}


# ---------------------------------------------------------------------------
# Exam 1: one step
# ---------------------------------------------------------------------------
def one_step_scores(predict_change, part):
    """R2 and RMSE of the predicted CHANGE, for each column.

    R2 = 1 - (squared error) / (squared error of always guessing the mean).
    1 is perfect and 0 is no better than guessing the mean. We score the change,
    not the next state: in 1 us the gas barely moves, so even a model that says
    "nothing happens" would get R2 of about 1 on the next state.
    """
    true, pred = part["dX"], predict_change(part["X"])
    error = np.mean((pred - true) ** 2, axis=0)
    r2 = 1.0 - error / np.var(true, axis=0)
    return {"r2": dict(zip(COLUMNS, r2.tolist())),
            "rmse": dict(zip(COLUMNS, np.sqrt(error).tolist()))}


# ---------------------------------------------------------------------------
# Exam 2: rollout
# ---------------------------------------------------------------------------
def load_runs(label):
    """Read the raw Cantera runs of one part: a list of dicts."""
    runs = []
    with open(DATA_DIR / "split.csv", newline="") as f:
        names = [row["run"] for row in csv.DictReader(f) if row["part"] == label]
    for name in names:
        with np.load(RAW_DIR / f"{name}.npz") as run:
            columns = [str(s) for s in run["species"]]
            runs.append({"name": name, "T0": float(run["T0"]), "phi": float(run["phi"]),
                         "t": run["t"], "T": run["T"], "tau": float(run["tau"]),
                         "Y": run["Y"][:, [columns.index(s) for s in SPECIES]]})
    return runs


def rollout(predict_change, T0, Y0, n_steps):
    """Simulate many ignitions at once from their starting states.

    T0 has one temperature per run and Y0 one row of 8 mass fractions per run.
    Returns T (n_steps + 1, runs) and Y (n_steps + 1, runs, 8).
    """
    # The 8 reacting species always add up to 1 minus the nitrogen, which never
    # reacts. The model doesn't know that, so we enforce it after every step.
    total = Y0.sum(axis=1, keepdims=True)
    X = to_features(T0, Y0)
    T_path, Y_path = [np.asarray(T0, dtype=float)], [Y0]
    with np.errstate(all="ignore"):              # a bad model may overflow
        for _ in range(n_steps):
            X = X + predict_change(X)
            T, Y = from_features(X)              # also clips negative Y to 0
            Y = Y * total / Y.sum(axis=1, keepdims=True)
            X = to_features(T, Y)
            T_path.append(T)
            Y_path.append(Y)
    return np.array(T_path), np.array(Y_path)


def ignition_delay(t, T, T0):
    """Time of the fastest temperature rise, or nan if it never ignites.

    The same rule as in make_data.py, so both sides are measured alike.
    """
    if not np.all(np.isfinite(T)) or T.max() < T0 + IGNITION_RISE:
        return np.nan
    return t[np.argmax(np.gradient(T, t))]


def rollout_scores(predict_change, label="val"):
    """Roll out every run of one part and compare it with Cantera."""
    runs = load_runs(label)
    T_path, Y_path = rollout(predict_change,
                             np.array([r["T"][0] for r in runs]),
                             np.array([r["Y"][0] for r in runs]),
                             max(len(r["t"]) for r in runs) - 1)
    rows = []
    for i, run in enumerate(runs):
        T = T_path[:len(run["t"]), i]            # compare up to the run's own end
        tau = ignition_delay(run["t"], T, run["T0"])
        rows.append({"run": run["name"], "T0": run["T0"], "phi": run["phi"],
                     "tau_us": run["tau"] * 1e6, "tau_model_us": tau * 1e6,
                     "delay_error": abs(tau / run["tau"] - 1.0),
                     "final_T_error": abs(T[-1] - run["T"][-1])})
    # A run that never ignites (or blows up) counts as a miss, not as missing.
    err = np.array([r["delay_error"] for r in rows])
    counted = np.where(np.isfinite(err), err, np.inf)
    return {"rows": rows, "runs": len(rows), "ignited": int(np.isfinite(err).sum()),
            "delay_error_median": float(np.median(counted)),
            "delay_error_worst": float(counted.max()),
            "within_target": int((counted <= DELAY_TARGET).sum()),
            "final_T_error_median": float(np.median([r["final_T_error"] for r in rows]))}


# ---------------------------------------------------------------------------
# The results table
# ---------------------------------------------------------------------------
def save_scores(name, one_step, roll):
    """Store one model's validation scores and rewrite results/table.md."""
    RESULTS_DIR.mkdir(exist_ok=True)
    scores = json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.exists() else {}
    scores[name] = {
        "r2_T": one_step["r2"]["T"], "rmse_T": one_step["rmse"]["T"],
        "r2_species_worst": min(one_step["r2"][s] for s in SPECIES),
        **{k: (v if np.isfinite(v) else None) for k, v in roll.items() if k != "rows"}}
    RESULTS_JSON.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")

    def percent(x):
        return "never ignites" if x is None else f"{100 * x:.1f}%"

    lines = ["# Results", "",
             "Scores on the **18 validation runs**, used for choosing settings. The 29 test runs were",
             "scored separately, once: see test.md. Written by the training scripts; don't edit by hand.", "",
             "| Model | R² of ΔT, one step | RMSE of ΔT [K] | Worst species R² | Runs that ignite "
             "| Delay error, median | Delay error, worst | Runs within 10% | Final T error, median [K] |",
             "|---|---|---|---|---|---|---|---|---|"]
    for model, s in scores.items():
        final_T = s["final_T_error_median"]
        lines.append(f"| {model} | {s['r2_T']:.4f} | {s['rmse_T']:.2f} | {s['r2_species_worst']:.3f} "
                     f"| {s['ignited']} of {s['runs']} | {percent(s['delay_error_median'])} "
                     f"| {percent(s['delay_error_worst'])} | {s['within_target']} of {s['runs']} "
                     f"| {'-' if final_T is None else f'{final_T:.0f}'} |")
    RESULTS_TABLE.write_text("\n".join(lines) + "\n", encoding="utf-8")
