"""The final exam: score the locked networks on the 29 test runs, once.

The test runs were never used for training or for choosing a setting. That is
what makes this score honest, and it only works once: if we changed a setting
after seeing it, the test runs would become just another validation set. So
this script refuses to score the test runs a second time.

Decided before the first run:
    - all three networks of src/train_mlp.py are reported, not the best one
    - when one number is needed, it is the middle value of the three networks
      (each number on its own, so the middle values can come from different networks)

Run it from the repo root:
    python src/score_test.py rehearse    same code on the validation runs
    python src/score_test.py final       the 29 test runs, one time only

Output (final):
    results/test.json, results/test.md and figures/test.png
"""
import hashlib
import json
import sys
from datetime import date

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import train_baseline
from make_table import DATA_DIR
from scoring import DELAY_TARGET, RESULTS_DIR, ROOT, load_part, load_scaler, one_step_scores, rollout_scores
from train_mlp import EPOCHS, SEEDS, WIDTH, as_function, load_model

TEST_JSON = RESULTS_DIR / "test.json"
MARKERS = {0: "o", 1: "s", 2: "^"}


def score(label):
    """Both exams for the baseline and the three networks."""
    s, part = load_scaler(), load_part(label)
    models = {"Linear regression": train_baseline.train()}
    models |= {f"Network, seed {k}": as_function(load_model(k), s) for k in SEEDS}
    out = {}
    for name, predict_change in models.items():
        one, roll = one_step_scores(predict_change, part), rollout_scores(predict_change, label)
        rows = [{k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in r.items()}
                for r in roll["rows"]]
        out[name] = {"r2_T": one["r2"]["T"], "rmse_T": one["rmse"]["T"],
                     **{k: (v if np.isfinite(v) else None) for k, v in roll.items() if k != "rows"}, "rows": rows}
    return out


def table(scores):
    def percent(x):
        return "never ignites" if x is None else f"{100 * x:.1f}%"
    lines = ["| Model | R² of ΔT, one step | Runs that ignite | Runs within 10% | Delay error, median "
             "| Delay error, worst | Final T error, median [K] |", "|---|---|---|---|---|---|---|"]
    for name, q in scores.items():
        T = q["final_T_error_median"]
        lines.append(f"| {name} | {q['r2_T']:.4f} | {q['ignited']} of {q['runs']} | {q['within_target']} of {q['runs']} "
                     f"| {percent(q['delay_error_median'])} | {percent(q['delay_error_worst'])} | {'-' if T is None else f'{T:.0f}'} |")
    return "\n".join(lines)


def middle(scores):
    """The middle network for each number, as decided above."""
    nets = [q for name, q in scores.items() if name.startswith("Network")]
    pick = lambda k: float(np.median([np.inf if q[k] is None else q[k] for q in nets]))
    return {k: pick(k) for k in ("within_target", "delay_error_median", "delay_error_worst")}


def plot(scores, path, title):
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    line = np.array([14, 520])
    ax.fill_between(line, line * (1 - DELAY_TARGET), line * (1 + DELAY_TARGET), color="0.88", lw=0, label="within 10%")
    ax.plot(line, line, color="0.45", lw=1)
    for k in SEEDS:
        q = scores[f"Network, seed {k}"]
        found = [r for r in q["rows"] if r["tau_model_us"] is not None]
        ax.plot([r["tau_us"] for r in found], [r["tau_model_us"] for r in found], MARKERS[k], ms=6, color="#257de0",
                mec="white", mew=0.7, alpha=0.85, label=f"seed {k}: {q['within_target']} of {q['runs']} within 10%")
    ticks = [20, 50, 100, 200, 400]
    ax.set(xscale="log", yscale="log", xlim=line, ylim=line)
    ax.set_xticks(ticks, [str(v) for v in ticks])
    ax.set_yticks(ticks, [str(v) for v in ticks])
    ax.minorticks_off()
    ax.set_aspect("equal")
    ax.set_xlabel("Ignition delay, Cantera [µs]")
    ax.set_ylabel("Ignition delay, network [µs]")
    ax.set_title(title, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "rehearse":
        scores = score("val")
        print(table(scores), "\nMiddle network:", middle(scores))
        return
    if mode != "final":
        sys.exit("Choose: rehearse or final")
    if TEST_JSON.exists():
        sys.exit(f"The test runs were already scored. The result is in {TEST_JSON.relative_to(ROOT)}.")
    # Fingerprints of the exact weights, so anyone can check which networks were scored.
    locked = {"width": WIDTH, "epochs": EPOCHS, "seeds": list(SEEDS), "date": date.today().isoformat(),
              "weights_sha256": {k: hashlib.sha256((DATA_DIR / f"mlp_seed{k}.pt").read_bytes()).hexdigest()[:16] for k in SEEDS}}
    scores = score("test")
    TEST_JSON.write_text(json.dumps({"locked": locked, "scores": scores}, indent=1) + "\n", encoding="utf-8")
    text = (f"# Final test\n\nThe **29 test runs**, scored once on {locked['date']} by `src/score_test.py`. "
            f"They were never used for training or for choosing settings.\n\n{table(scores)}\n")
    (RESULTS_DIR / "test.md").write_text(text, encoding="utf-8")
    plot(scores, ROOT / "figures" / "test.png", "The 29 test runs, scored once")
    print(table(scores), "\nMiddle network:", middle(scores))


if __name__ == "__main__":
    main()
