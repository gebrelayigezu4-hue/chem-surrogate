"""Let the trained networks simulate whole ignitions and compare with Cantera.

Each network gets only the starting state. After that it lives on its own
output: predict the change, add it, repeat, up to 1,173 times. Small errors can
pile up, so this is a much harder exam than predicting a single step.

Run it from the repo root, after src/train_mlp.py:
    python src/rollout.py

Output:
    figures/rollout_v2.png   (a) T(t) for 3 validation runs, (b) all 18 ignition delays
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scoring import DELAY_TARGET, ROOT, load_runs, load_scaler, rollout, rollout_scores
from train_mlp import SEEDS, as_function, load_model

# Cold, middle and hot start with the same mixture. Chosen by position in the
# grid, not by how well the network does on them.
CASES = {"T1000_phi1.20": "#84b9f3", "T1200_phi1.20": "#257de0", "T1400_phi1.20": "#0e3d7e"}
SEED_MARKERS = {0: "o", 1: "s", 2: "^"}


def main():
    s = load_scaler()
    networks = {seed: as_function(load_model(seed), s) for seed in SEEDS}
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.9), width_ratios=(1.25, 1))

    # (a) Temperature against time
    for run in load_runs("val"):
        if run["name"] not in CASES:
            continue
        t_us, color = run["t"] * 1e6, CASES[run["name"]]
        left.plot(t_us[1:], run["T"][1:], color="0.72", lw=6, solid_capstyle="round",
                  label="Cantera" if run["T0"] == 1000 else None)
        for seed, predict_change in networks.items():
            T, _ = rollout(predict_change, run["T"][:1], run["Y"][:1], len(t_us) - 1)
            left.plot(t_us[1:], T[1:, 0], color=color, lw=1.5,
                      label=f"Network, {run['T0']:.0f} K start" if seed == SEEDS[0] else None)
    left.set_xscale("log")
    left.set_xlabel("Time [µs], log scale")
    left.set_ylabel("Temperature [K]")
    left.set_title("(a) 3 networks per start, φ = 1.2, 1 atm", loc="left", fontsize=11)
    left.legend(frameon=False, fontsize=9, loc="upper left")

    # (b) Every validation run: predicted against true ignition delay
    line = np.array([15, 450])
    right.fill_between(line, line * (1 - DELAY_TARGET), line * (1 + DELAY_TARGET),
                       color="0.88", lw=0, label="within 10%")
    right.plot(line, line, color="0.45", lw=1)
    for seed, predict_change in networks.items():
        scores = rollout_scores(predict_change, "val")
        right.plot([r["tau_us"] for r in scores["rows"]], [r["tau_model_us"] for r in scores["rows"]],
                   SEED_MARKERS[seed], ms=6, color="#257de0", mec="white", mew=0.7, alpha=0.85, ls="",
                   label=f"seed {seed}: {scores['within_target']} of {scores['runs']} within 10%")
        print(f"seed {seed}: {scores['within_target']} of {scores['runs']} runs within 10%, "
              f"median {100 * scores['delay_error_median']:.1f}%, worst {100 * scores['delay_error_worst']:.1f}%")
    ticks = [20, 50, 100, 200, 400]
    right.set(xscale="log", yscale="log", xlim=line, ylim=line)
    right.set_xticks(ticks, [str(v) for v in ticks])
    right.set_yticks(ticks, [str(v) for v in ticks])
    right.minorticks_off()
    right.set_aspect("equal")
    right.set_xlabel("Ignition delay, Cantera [µs]")
    right.set_ylabel("Ignition delay, network [µs]")
    right.set_title("(b) All 18 validation runs", loc="left", fontsize=11)
    right.legend(frameon=False, fontsize=9, loc="upper left")

    for ax in (left, right):
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "rollout_v2.png", dpi=150)
    print("Saved figures/rollout_v2.png  (v1 shows the first networks, before tuning)")


if __name__ == "__main__":
    main()
