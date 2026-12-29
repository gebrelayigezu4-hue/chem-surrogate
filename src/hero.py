"""The project in one figure: the networks against Cantera on the test runs.

This script changes no score. Panel (b) is drawn from results/test.json, which
src/score_test.py wrote when it scored the test runs, once. Panel (a) lets the
same networks simulate three of those runs again, to show what a score looks like.

Run it from the repo root, after src/train_mlp.py:
    python src/hero.py

Output:
    figures/hero.png   (a) T(t) for 3 test runs, (b) all 29 ignition delays
"""
import hashlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from make_table import DATA_DIR
from scoring import DELAY_TARGET, RESULTS_DIR, ROOT, ignition_delay, load_runs, load_scaler, rollout
from train_mlp import SEEDS, as_function, load_model

# A cold, a middle and a hot start. At each one we show the test run with the
# middle mixture. The rule was fixed before drawing, so no run was picked
# because the networks do well on it. (The cold one is where they struggle.)
STARTS = {1000: "#84b9f3", 1200: "#257de0", 1400: "#0e3d7e"}
MARKERS = {0: "o", 1: "s", 2: "^"}


def middle_run(runs, T0):
    """Of the test runs with this start temperature, the one with the middle mixture."""
    same_start = sorted((r for r in runs if r["T0"] == T0), key=lambda r: r["phi"])
    return same_start[len(same_start) // 2]


def main():
    saved = json.loads((RESULTS_DIR / "test.json").read_text(encoding="utf-8"))
    fingerprints = {k: hashlib.sha256((DATA_DIR / f"mlp_seed{k}.pt").read_bytes()).hexdigest()[:16] for k in SEEDS}
    same = all(saved["locked"]["weights_sha256"][str(k)] == f for k, f in fingerprints.items())
    print("These are the networks that were scored." if same else
          "Note: these networks were trained again and differ slightly from the scored ones.")

    s = load_scaler()
    networks = {seed: as_function(load_model(seed), s) for seed in SEEDS}
    runs = load_runs("test")
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.9), width_ratios=(1.25, 1))

    # (a) Temperature against time. The networks get only the starting state.
    for T0, color in STARTS.items():
        run = middle_run(runs, T0)
        t_us = run["t"] * 1e6
        left.plot(t_us[1:], run["T"][1:], color="0.72", lw=6, solid_capstyle="round",
                  label="Cantera" if T0 == min(STARTS) else None)
        for seed, predict_change in networks.items():
            T, _ = rollout(predict_change, run["T"][:1], run["Y"][:1], len(t_us) - 1)
            left.plot(t_us[1:], T[1:, 0], color=color, lw=1.5,
                      label=f"Network, {T0} K start, φ = {run['phi']:.1f}" if seed == SEEDS[0] else None)
            error = ignition_delay(run["t"], T[:, 0], run["T0"]) / run["tau"] - 1
            print(f"  {run['name']}, seed {seed}: ignition delay {100 * error:+.1f}%")
    left.set_xscale("log")
    left.set_xlabel("Time [µs], log scale")
    left.set_ylabel("Temperature [K]")
    left.set_title("(a) Three test runs, 3 networks each, 1 atm", loc="left", fontsize=11)
    left.legend(frameon=False, fontsize=9, loc="upper left")

    # (b) Every test run: predicted against true ignition delay, as scored.
    line = np.array([14, 520])
    right.fill_between(line, line * (1 - DELAY_TARGET), line * (1 + DELAY_TARGET),
                       color="0.88", lw=0, label="within 10%")
    right.plot(line, line, color="0.45", lw=1)
    for seed in SEEDS:
        q = saved["scores"][f"Network, seed {seed}"]
        right.plot([r["tau_us"] for r in q["rows"]], [r["tau_model_us"] for r in q["rows"]],
                   MARKERS[seed], ms=6, color="#257de0", mec="white", mew=0.7, alpha=0.85, ls="",
                   label=f"seed {seed}: {q['within_target']} of {q['runs']} within 10%")
    ticks = [20, 50, 100, 200, 400]
    right.set(xscale="log", yscale="log", xlim=line, ylim=line)
    right.set_xticks(ticks, [str(v) for v in ticks])
    right.set_yticks(ticks, [str(v) for v in ticks])
    right.minorticks_off()
    right.set_aspect("equal")
    right.set_xlabel("Ignition delay, Cantera [µs]")
    right.set_ylabel("Ignition delay, network [µs]")
    right.set_title("(b) All 29 test runs, scored once", loc="left", fontsize=11)
    right.legend(frameon=False, fontsize=9, loc="upper left")

    for ax in (left, right):
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "hero.png", dpi=150)
    print("Saved figures/hero.png")


if __name__ == "__main__":
    main()
