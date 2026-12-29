"""Is the network really faster than Cantera? An honest speed test.

Four jobs, because the answer depends on how the chemistry is used:
    many cells   advance 10,000 different gas states by 1 us, as a flow solver
                 does for all its cells in every time step
    one state    advance a single state by 1 us
    one ignition simulate one parcel from start to finish
    many         the same for 1,000 parcels at once
    ignitions

Rules (1 to 4 were fixed before the first timing):
    1. Same job. Both get temperature and mass fractions and must return them
       1 us later. The network's time includes every conversion and scaling.
    2. Same hardware. One CPU core each. The two take turns, so a slow moment
       of the computer hits both. The first call of each is a warm-up.
    3. Cantera at its best. Its default tolerances are far stricter than a
       network can match, so we also time the fastest tolerance that is still
       at least as accurate as the network, on both exams of src/scoring.py.
       That setting, "matched", is the one the headline is based on.
    4. We report the result either way.
    5. The computer must run at a steady speed. Cantera does the same work per
       state in the first two jobs, so its two times must agree. If they don't,
       nothing is saved. (Added after a run in which the laptop was plugged in
       halfway: on battery, Cantera was almost three times slower.)

Only validation runs are used. The test runs are not touched.

Run it from the repo root with the laptop plugged in and other programs closed:
    python src/speed.py

Output:
    results/speed.json, results/speed.md and figures/speed.png
"""
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cantera as ct
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from make_data import DT, MECH, P0
from make_table import SPECIES, from_features, to_features
from scoring import RESULTS_DIR, ROOT, ignition_delay, load_part, load_runs, load_scaler, rollout, rollout_scores
from train_mlp import SEEDS, as_function, load_model

CELLS = 10_000
BATCHES = (1, 2, 10, 100, 1000, CELLS)
PARCELS = 1000
REPEATS = 5
SEED = 0
STEADY = 0.15             # Cantera's two times per state may differ by at most 15%
# (relative, absolute) error allowed per step. The first is Cantera's default. The
# absolute one matters for the radicals, whose mass fractions start out tiny.
TOLERANCES = [(1e-9, 1e-15), (1e-6, 1e-12), (1e-5, 1e-11), (1e-4, 1e-13), (1e-4, 1e-10), (1e-3, 1e-13),
              (1e-3, 1e-9), (1e-2, 1e-8)]
torch.set_num_threads(1)


class Cantera:
    """Cantera, wrapped so that it does exactly the network's job."""

    def __init__(self, rtol, atol):
        self.gas = ct.Solution(MECH)
        self.gas.TP = 1000.0, P0
        self.reactor = ct.IdealGasConstPressureReactor(self.gas, clone=False)
        self.net = ct.ReactorNet([self.reactor])
        self.net.rtol, self.net.atol = rtol, atol
        self.where = [self.gas.species_index(s) for s in SPECIES]
        self.nitrogen = self.gas.species_index("N2")

    def set_state(self, T, Y):
        full = np.zeros(self.gas.n_species)
        full[self.where] = Y
        full[self.nitrogen] = 1.0 - Y.sum()      # nitrogen fills the rest
        self.gas.TPY = T, P0, full
        self.reactor.syncState()
        self.net.initial_time = 0.0
        self.net.reinitialize()                  # a new cell: the solver starts afresh

    def advance(self, T, Y, solve=True):
        """Advance every state by DT, one after the other."""
        T_new, Y_new = np.empty_like(T), np.empty_like(Y)
        for i in range(len(T)):
            self.set_state(T[i], Y[i])
            if solve:                            # solve=False times only the Python around it
                self.net.advance(DT)
            T_new[i], Y_new[i] = self.reactor.T, self.reactor.phase.Y[self.where]
        return T_new, Y_new

    def predict_change(self, X):
        """The same form as a network, so Cantera can take the same two exams."""
        return to_features(*self.advance(*from_features(X))) - X

    def ignite(self, T0, Y0, t_end):
        """One whole ignition. Cantera picks its own step sizes, its strongest point."""
        self.set_state(T0, Y0)
        t, T = [0.0], [T0]
        while t[-1] < t_end:
            t.append(self.net.step())
            T.append(self.reactor.T)
        return np.array(t), np.array(T)


def network_advance(predict_change, T, Y):
    """The network's version of the same job: physical state in, physical state out."""
    X = to_features(T, Y)
    T_new, Y_new = from_features(X + predict_change(X))
    return T_new, Y_new * Y.sum(axis=1, keepdims=True) / Y_new.sum(axis=1, keepdims=True)


def one_step_error(predict_change, part, s):
    """Typical (RMS) error of the change, in units of each column's spread."""
    return float(np.sqrt(np.mean(((predict_change(part["X"]) - part["dX"]) / s["dx_std"]) ** 2)))


def take_turns(jobs, repeats=REPEATS):
    """Time every job `repeats` times, in turns. Returns seconds, one list per job."""
    for job in jobs.values():
        job()                                    # warm-up, not counted
    seconds = {name: [] for name in jobs}
    for _ in range(repeats):
        for name, job in jobs.items():
            start = time.perf_counter()
            job()
            seconds[name].append(time.perf_counter() - start)
    return seconds


def summary(seconds, count):
    """Median, fastest and slowest repeat, in microseconds per item."""
    us = 1e6 * np.array(seconds) / count
    return {"median": float(np.median(us)), "min": float(us.min()), "max": float(us.max())}


def take_exams(tol):
    """Cantera, at one tolerance, takes the network's two exams."""
    solver, part = Cantera(*tol), load_part("val")
    roll = rollout_scores(solver.predict_change, "val")
    return {"one_step_error": one_step_error(solver.predict_change, part, load_scaler()),
            "within": roll["within_target"], "worst": roll["delay_error_worst"]}


def match_accuracy(part, s, sample):
    """Find the fastest Cantera setting that is at least as accurate as the network."""
    nets = [as_function(load_model(k), s) for k in SEEDS]
    # The bar is the BEST network on each exam, which is the strict choice.
    bar = {"error": min(one_step_error(f, part, s) for f in nets), "within": 0, "worst": np.inf}
    for f in nets:
        roll = rollout_scores(f, "val")
        bar["within"] = max(bar["within"], roll["within_target"])
        bar["worst"] = min(bar["worst"], roll["delay_error_worst"])
    print(f"Best network: one-step error {bar['error']:.1e}, {bar['within']} of 18 runs within 10%, "
          f"worst delay error {100 * bar['worst']:.1f}%")

    # Accuracy doesn't depend on the computer's speed, so the exams run side by
    # side. The timing below doesn't: there, one job runs at a time.
    with ProcessPoolExecutor(len(TOLERANCES)) as pool:
        exams = dict(zip(TOLERANCES, pool.map(take_exams, TOLERANCES)))
    solvers = {tol: Cantera(*tol) for tol in TOLERANCES}
    timed = take_turns({tol: (lambda c=c: c.advance(*sample)) for tol, c in solvers.items()}, repeats=3)
    rows = []
    for tol in TOLERANCES:
        row = {"rtol": tol[0], "atol": tol[1], "us": summary(timed[tol], len(sample[0]))["median"], **exams[tol]}
        row["accurate_enough"] = bool(row["one_step_error"] <= bar["error"] and row["within"] >= bar["within"]
                                      and row["worst"] <= bar["worst"])
        rows.append(row)
        print(f"  Cantera rtol {tol[0]:.0e}, atol {tol[1]:.0e}: {row['us']:6.0f} us per state | one-step error {row['one_step_error']:.1e} | "
              f"{row['within']} of 18, worst {100 * row['worst']:.1f}% | {'ok' if row['accurate_enough'] else 'too inaccurate'}")
    chosen = min((r for r in rows if r["accurate_enough"]), key=lambda r: r["us"])
    print(f"  Matched setting: rtol {chosen['rtol']:.0e}, atol {chosen['atol']:.0e}")
    return bar, rows, chosen


def main():
    s, part = load_scaler(), load_part("val")
    rng = np.random.default_rng(SEED)
    pick = np.concatenate([rng.permutation(len(part["X"])) for _ in range(1 + CELLS // len(part["X"]))])[:CELLS]
    T, Y = from_features(part["X"][pick])
    network = as_function(load_model(SEEDS[0]), s)   # all three seeds have the same size, so the same speed

    bar, tolerance_rows, chosen = match_accuracy(part, s, (T[:1000], Y[:1000]))
    default, matched = Cantera(*TOLERANCES[0]), Cantera(chosen["rtol"], chosen["atol"])
    out = {"settings": {"cpu": platform.processor(), "cores_used": 1, "cantera": ct.__version__, "torch": torch.__version__,
                        "matched_rtol": chosen["rtol"], "matched_atol": chosen["atol"]},
           "best_network": bar, "tolerances": tolerance_rows, "us_per_state": {}, "ms_per_ignition": {}}

    # Job 1: many cells. Cantera's cost per state doesn't depend on how many there are.
    cpu, wall = time.process_time(), time.perf_counter()
    timed = take_turns({"Cantera, default": lambda: default.advance(T, Y),
                        "Cantera, matched": lambda: matched.advance(T, Y),
                        "Cantera, Python only": lambda: matched.advance(T, Y, solve=False),
                        "Network": lambda: network_advance(network, T, Y)})
    out["settings"]["cores_busy"] = (time.process_time() - cpu) / (time.perf_counter() - wall)
    out["us_per_state"][str(CELLS)] = {k: summary(v, CELLS) for k, v in timed.items()}

    # Job 2: one state at a time, and the batch sizes in between.
    def in_batches(size, states):
        for i in range(0, states, size):
            network_advance(network, T[i:i + size], Y[i:i + size])
    count = {size: min(CELLS, 1000 * size) for size in BATCHES[:-1]}
    jobs = {size: (lambda size=size: in_batches(size, count[size])) for size in count}
    solvers = {"Cantera, default": default, "Cantera, matched": matched}
    for name, solver in solvers.items():
        jobs[name] = lambda solver=solver: [solver.advance(T[i:i + 1], Y[i:i + 1]) for i in range(1000)]
    timed = take_turns(jobs)
    for size in count:
        out["us_per_state"][str(size)] = {"Network": summary(timed[size], count[size])}
    out["us_per_state"]["1"] |= {name: summary(timed[name], 1000) for name in solvers}

    # Rule 5: was the computer steady?
    many, one = out["us_per_state"][str(CELLS)], out["us_per_state"]["1"]
    drift = max(abs(one[name]["median"] / many[name]["median"] - 1) for name in solvers)
    out["settings"]["drift"] = drift
    print(f"Steadiness: Cantera's times per state agree to {100 * drift:.0f}%")
    if drift > STEADY:
        sys.exit("The computer's speed changed during the test, so nothing was saved. "
                 "Plug the laptop in, close other programs and run it again.")

    # Job 3: whole ignitions, one after the other.
    runs = load_runs("val")

    def cantera_ignitions(solver):
        return [solver.ignite(r["T"][0], r["Y"][0], r["t"][-1]) for r in runs]

    timed = take_turns({"Cantera, default": lambda: cantera_ignitions(default),
                        "Cantera, matched": lambda: cantera_ignitions(matched),
                        "Network": lambda: [rollout(network, r["T"][:1], r["Y"][:1], len(r["t"]) - 1) for r in runs]})
    out["ms_per_ignition"] = {k: {q: v / 1000 for q, v in summary(sec, len(runs)).items()} for k, sec in timed.items()}

    # Job 4: many whole ignitions at once. Every step costs the same, so 1,000
    # parcels for the average number of steps give the average time per ignition.
    # Cantera still does them one by one, so its time per ignition stays the same.
    parcels = rng.integers(0, len(runs), PARCELS)
    T0, Y0 = np.array([runs[i]["T"][0] for i in parcels]), np.array([runs[i]["Y"][0] for i in parcels])
    steps = round(np.mean([len(r["t"]) - 1 for r in runs]))
    timed = take_turns({"Network": lambda: rollout(network, T0, Y0, steps)}, repeats=3)
    out["ms_per_ignition_many"] = out["ms_per_ignition"] | {
        "Network": {q: v / 1000 for q, v in summary(timed["Network"], PARCELS).items()}}
    paths = cantera_ignitions(matched)
    errors = [abs(ignition_delay(t, temp, r["T0"]) / r["tau"] - 1) for (t, temp), r in zip(paths, runs)]
    out["ignition_check"] = {"matched_worst_delay_error": float(max(errors)),
                             "cantera_steps": float(np.mean([len(t) - 1 for t, _ in paths])),
                             "network_steps": float(np.mean([len(r["t"]) - 1 for r in runs]))}

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "speed.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    write_table(out)
    plot(out)
    print((RESULTS_DIR / "speed.md").read_text(encoding="utf-8"))


def write_table(out):
    many, one = out["us_per_state"][str(CELLS)], out["us_per_state"]["1"]

    def verdict(row):
        ratio = row["Cantera, matched"]["median"] / row["Network"]["median"]
        return f"network {ratio:.1f}× faster" if ratio >= 1 else f"network {1 / ratio:.1f}× slower"

    lines = ["# Speed", "",
             "Written by `src/speed.py`. One CPU core for each side, medians of "
             f"{REPEATS} repeats. \"Matched\" is the fastest Cantera setting that is still at least as accurate as",
             f"the best network (rtol {out['settings']['matched_rtol']:.0e}, atol {out['settings']['matched_atol']:.0e}).", "",
             "| Job | Cantera, default | Cantera, matched | Network | Against matched Cantera |", "|---|---|---|---|---|"]
    for name, row, unit in ((f"{CELLS:,} states at once, time per state", many, "µs"),
                            ("One state at a time", one, "µs"), ("One whole ignition", out["ms_per_ignition"], "ms"),
                            (f"{PARCELS:,} whole ignitions at once, time per ignition", out["ms_per_ignition_many"], "ms")):
        cells = [f"{row[k]['median']:.3g} {unit}" for k in ("Cantera, default", "Cantera, matched", "Network")]
        lines.append(f"| {name} | {' | '.join(cells)} | {verdict(row)} |")
    lines += ["", "## Which Cantera setting is a fair match?", "",
              "| rtol | atol | Time per state | One-step error (spreads) | Validation runs within 10% | Worst delay error | Accurate enough? |",
              "|---|---|---|---|---|---|---|"]
    for r in out["tolerances"]:
        lines.append(f"| {r['rtol']:.0e} | {r['atol']:.0e} | {r['us']:.0f} µs | {r['one_step_error']:.1e} | {r['within']} of 18 "
                     f"| {100 * r['worst']:.1f}% | {'yes' if r['accurate_enough'] else 'no'} |")
    b = out["best_network"]
    lines.append(f"| Best network | | | {b['error']:.1e} | {b['within']} of 18 | {100 * b['worst']:.1f}% | |")
    (RESULTS_DIR / "speed.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(out):
    many = out["us_per_state"][str(CELLS)]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    network = [out["us_per_state"][str(b)]["Network"]["median"] for b in BATCHES]
    for name, label, color in (("Cantera, default", "Cantera, default precision", "0.62"),
                               ("Cantera, matched", "Cantera, as accurate as the network", "#f47230")):
        y = many[name]["median"]
        ax.axhline(y, color=color, lw=2)
        ax.annotate(f"{label}: {y:.0f} µs", (BATCHES[-1], y), xytext=(0, 5), textcoords="offset points",
                    ha="right", fontsize=9.5, color="0.25")
    ax.plot(BATCHES, network, "o-", color="#257de0", lw=2, ms=7, mec="white", mew=1)
    for i, (dx, dy, side) in {0: (9, 1, "left"), len(BATCHES) - 1: (0, -16, "right")}.items():
        ax.annotate(f"Network: {network[i]:.2g} µs", (BATCHES[i], network[i]), xytext=(dx, dy),
                    textcoords="offset points", ha=side, fontsize=9.5, color="0.25")
    ax.set(xscale="log", yscale="log")
    ax.set_xticks(BATCHES, [f"{b:,}" for b in BATCHES])
    ax.set_yticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
    ax.set_ylim(min(network) / 2.5, max(many["Cantera, default"]["median"], max(network)) * 2.5)
    ax.set_xlabel("Gas states handed over at once")
    ax.set_ylabel("Time per state for a 1 µs step [µs]")
    ax.set_title("The network is fast only when many states are handed over together (one CPU core)",
                 loc="left", fontsize=11)
    ax.grid(alpha=0.25)
    ax.minorticks_off()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "speed.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
