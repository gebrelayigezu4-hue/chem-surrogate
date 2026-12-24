"""Try different training settings and compare them fairly.

Every option gets the same rows, the same number of weight updates and the same
random starts, and is scored on the validation runs only.

The rule for choosing, fixed before the first result:
    1. most validation runs with an ignition delay within 10%, over all seeds
    2. if two options tie: the smaller worst error, averaged over the seeds
    3. a bigger network must be clearly better, because it is also slower to run

Run it from the repo root, after src/make_nudged.py:
    python src/tune.py noise       which nudge size, with which answer?
    python src/tune.py width       which network size?
    python src/tune.py recheck     the finalists again, with 5 new random starts
    python src/tune.py plot        only redraw the figure

Output:
    results/tuning.json, results/tuning.md and figures/tuning.png
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from make_nudged import SIZES
from scoring import RESULTS_DIR, load_part, load_scaler, one_step_scores, rollout_scores

TUNING_JSON = RESULTS_DIR / "tuning.json"
TUNING_TABLE = RESULTS_DIR / "tuning.md"
WORKERS = max(1, (os.cpu_count() or 2) // 2)   # leaves half the computer free
COLD = 1100.0            # K: at or below this start, the first networks struggled

# One option = (width, learning rate falls?, nudge size, answer for nudged rows).
# "old" keeps the answer of the state before the nudge. "true" asks Cantera.
PLAIN = (128, True, 0, "-")
STAGES = {
    "noise": ([(128, False, 0, "-"), PLAIN]
              + [(128, True, size, answer) for answer in ("old", "true") for size in SIZES],
              (0, 1, 2)),
    "width": ([(64, True, 0, "-"), PLAIN, (256, True, 0, "-"), (512, True, 0, "-"),
               (256, False, 0, "-"), (256, True, 0.003, "true")],
              (0, 1, 2)),
    "recheck": ([PLAIN, (256, True, 0, "-"), (256, False, 0, "-"), (512, True, 0, "-")],
                (3, 4, 5, 6, 7)),
}


def run_one(option, seed):
    """Train and score one network. Runs in its own process."""
    import torch
    from make_table import DATA_DIR
    from train_mlp import as_function, train
    torch.set_num_threads(1)                     # the parallelism is one network per core
    width, decay, size, answer = option
    nudged = None
    if size:
        with np.load(DATA_DIR / "nudged.npz") as f:
            dX = f[f"dX_{size}"] if answer == "true" else load_part("train")["dX"]
            nudged = f[f"X_{size}"], dX
    start = time.perf_counter()
    model, _ = train(seed, width=width, decay=decay, nudged=nudged)
    predict_change = as_function(model, load_scaler())
    one = one_step_scores(predict_change, load_part("val"))
    roll = rollout_scores(predict_change, "val")
    errors = {r["run"]: r["delay_error"] if np.isfinite(r["delay_error"]) else None for r in roll["rows"]}
    return {"width": width, "decay": decay, "size": size, "answer": answer, "seed": seed,
            "r2_T": one["r2"]["T"], "within": roll["within_target"], "runs": roll["runs"],
            "worst": roll["delay_error_worst"] if np.isfinite(roll["delay_error_worst"]) else None,
            "median": roll["delay_error_median"], "final_T": roll["final_T_error_median"],
            "cold_within": sum(bool(r["delay_error"] <= 0.10) for r in roll["rows"] if r["T0"] <= COLD),
            "cold_runs": sum(r["T0"] <= COLD for r in roll["rows"]),
            "errors": errors, "seconds": time.perf_counter() - start}


def key(r):
    return r["width"], r["decay"], r["size"], r["answer"]


def name(option):
    width, decay, size, answer = option
    nudge = {"-": "no nudge", "old": f"nudge {size}, old answer", "true": f"nudge {size}, true answer"}[answer]
    return f"width {width}, learning rate {'falls' if decay else 'constant'}, {nudge}"


def summary(results):
    """One line per option, best first by the rule above."""
    lines = []
    for option in {key(r) for r in results}:
        rows = [r for r in results if key(r) == option]
        worst = [np.inf if r["worst"] is None else r["worst"] for r in rows]
        lines.append({"option": option, "seeds": len(rows),
                      "within": sum(r["within"] for r in rows), "runs": sum(r["runs"] for r in rows),
                      "lowest": min(r["within"] for r in rows),
                      "cold": sum(r["cold_within"] for r in rows), "cold_runs": sum(r["cold_runs"] for r in rows),
                      "worst": float(np.mean(worst)), "worst_of_all": max(worst),
                      "median": float(np.median([r["median"] for r in rows])),
                      "final_T": float(np.median([r["final_T"] for r in rows])),
                      "r2_T": float(np.mean([r["r2_T"] for r in rows]))})
    return sorted(lines, key=lambda q: (-q["within"] / q["runs"], q["worst"]))


def write_table(store):
    text = ["# Tuning", "",
            "Validation runs only. Written by `src/tune.py`; don't edit by hand.", ""]
    for stage, results in store.items():
        text += [f"## {stage.capitalize()}", "",
                 "| Option | Seeds | Runs within 10% | Cold runs within 10% | Lowest seed | Worst error, mean over seeds "
                 "| Worst error of all | Delay error, median | Final T error [K] |",
                 "|---|---|---|---|---|---|---|---|---|"]
        for q in summary(results):
            text.append(f"| {name(q['option'])} | {q['seeds']} | {q['within']} of {q['runs']} | {q['cold']} of {q['cold_runs']} "
                        f"| {q['lowest']} of 18 | {100 * q['worst']:.1f}% | {100 * q['worst_of_all']:.1f}% "
                        f"| {100 * q['median']:.1f}% | {q['final_T']:.0f} |")
        text.append("")
    TUNING_TABLE.write_text("\n".join(text), encoding="utf-8")


def load_store():
    return json.loads(TUNING_JSON.read_text(encoding="utf-8")) if TUNING_JSON.exists() else {}


def save(stage, results):
    store = load_store()
    store[stage] = sorted(results, key=lambda r: (str(key(r)), r["seed"]))
    TUNING_JSON.write_text(json.dumps(store, indent=1) + "\n", encoding="utf-8")
    write_table(store)


def plot(store):
    """One dot per trained network: how many validation runs it gets right."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    widths = (64, 128, 256, 512)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for decay, color, shift, label in ((True, "#257de0", -0.13, "learning rate falls to 0"),
                                       (False, "#f47230", 0.13, "learning rate stays constant")):
        for i, width in enumerate(widths):
            # The same network can appear in two stages: count each seed once.
            found = {r["seed"]: r["within"] for rows in store.values() for r in rows
                     if key(r) == (width, decay, 0, "-")}
            if not found:
                continue
            values = np.sort(list(found.values()))
            # Spread equal values sideways so that every dot is visible.
            side = np.array([list(values[:k]).count(v) for k, v in enumerate(values)])
            side = side - np.array([(list(values).count(v) - 1) / 2 for v in values])
            ax.plot(i + shift + 0.035 * side, values, "o", ms=6.5, color=color, mec="white", mew=0.7,
                    label=label if width == 128 else None)
            ax.plot([i + shift - 0.1, i + shift + 0.1], [values.mean()] * 2, color=color, lw=2)
    ax.axhline(18, color="0.6", lw=1, ls="--")
    ax.set_xticks(range(len(widths)), [str(w) for w in widths])
    ax.set_ylim(8, 18.8)
    ax.set_yticks(range(8, 19, 2))
    ax.set_xlabel("Units per layer")
    ax.set_ylabel("Validation runs within 10%, out of 18")
    ax.set_title("Each dot is one trained network; the bar is their mean", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.0, 0.9))
    ax.grid(alpha=0.25, axis="y")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR.parent / "figures" / "tuning.png", dpi=150)


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "plot":
        return plot(load_store())
    if stage not in STAGES:
        sys.exit(f"Choose a stage: {', '.join(STAGES)} or plot")
    options, seeds = STAGES[stage]
    start, store = time.perf_counter(), load_store()
    # Skip what an earlier run already finished. The slowest networks go first.
    results = [r for r in store.get(stage, []) if key(r) in options and r["seed"] in seeds]
    done = {(key(r), r["seed"]) for r in results}
    todo = sorted(((o, k) for o in options for k in seeds if (o, k) not in done), key=lambda j: -j[0][0])
    with ProcessPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(run_one, option, seed) for option, seed in todo]
        for job in as_completed(jobs):
            results.append(job.result())
            save(stage, results)                 # after every network, so a crash loses nothing
    print(f"{len(todo)} networks trained in {time.perf_counter() - start:.0f} s")
    plot(load_store())
    for q in summary(results):
        print(f"{name(q['option']):62s} within {q['within']:3d}/{q['runs']} (lowest {q['lowest']}) | cold {q['cold']}/{q['cold_runs']} | "
              f"worst mean {100 * q['worst']:6.1f}% max {100 * q['worst_of_all']:6.1f}% | median {100 * q['median']:.1f}% | "
              f"final T {q['final_T']:.0f} K | R2 {q['r2_T']:.5f}")


if __name__ == "__main__":
    main()
