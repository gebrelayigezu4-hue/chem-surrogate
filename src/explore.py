"""Look at the dataset before training on it: two exploratory plots.

It only reads what make_data.py saved; it doesn't run Cantera again.

Run it from the repo root, after src/make_data.py:
    python src/explore.py

Outputs:
    figures/temperature_traces.png   T(t) for 5 starting temperatures, phi = 1
    figures/ignition_delay.png       ignition delay vs 1000/T0, the classic combustion plot
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to a file, no window
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
SUMMARY_CSV = ROOT / "data" / "ignition_delays.csv"
FIG_DIR = ROOT / "figures"

R = 8.314  # gas constant [J/(mol K)]

# One hue, light to dark, because temperature is an ordered quantity:
# darker means hotter. (A rainbow would hide that order.)
TRACE_COLORS = {1000: "#84b9f3", 1100: "#519ced", 1200: "#257de0", 1300: "#1b64be", 1400: "#0e3d7e"}
# Three separate hues for three mixtures; they stay distinct for colour-blind readers.
PHI_STYLE = {0.5: ("#257de0", "o"), 1.0: ("#f47230", "s"), 2.0: ("#00b894", "^")}


def plot_traces():
    """Temperature against time for five runs."""
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for T0, color in TRACE_COLORS.items():
        run = np.load(RAW_DIR / f"T{T0}_phi1.00.npz")
        t_us, T, tau_us = run["t"] * 1e6, run["T"], float(run["tau"]) * 1e6
        # Skip the first sample: t = 0 can't be shown on a log axis.
        ax.plot(t_us[1:], T[1:], color=color, lw=2, label=f"{T0} K  ({tau_us:.0f} µs)")
        # Mark the ignition delay: the point where T rises fastest.
        ax.plot(tau_us, np.interp(tau_us, t_us, T), "o", ms=7, color=color, mec="white", mew=1.5, zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(1, 1100)
    ax.set_xlabel("Time [µs], log scale")
    ax.set_ylabel("Temperature [K]")
    ax.set_title("A hotter start ignites much sooner (H$_2$–air, φ = 1, 1 atm)", loc="left", fontsize=11)
    ax.legend(title="Start (ignition delay)", fontsize=9, title_fontsize=9, loc="upper left", frameon=False)
    finish(fig, ax, "temperature_traces.png")


def plot_delays():
    """Ignition delay against 1000/T0, with an Arrhenius line fitted to the hot end."""
    with open(SUMMARY_CSV, newline="") as f:
        rows = [{k: float(r[k]) for k in ("T0_K", "phi", "tau_us")} for r in csv.DictReader(f)]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for phi, (color, marker) in PHI_STYLE.items():
        case = [r for r in rows if r["phi"] == phi]
        ax.plot([1000 / r["T0_K"] for r in case], [r["tau_us"] for r in case],
                color=color, marker=marker, ms=6, lw=1.8, mec="white", mew=0.8, label=f"φ = {phi:g}")

    # If one reaction with activation energy E controlled everything, then
    #   tau ~ exp(E / (R T0)),  so  ln(tau) = const + (E/R) / T0
    # is a straight line on this plot. Fit it where the gas is hot (1200 K and
    # up), then extend it to the cool side to see whether the data follows.
    hot = [r for r in rows if r["phi"] == 1.0 and r["T0_K"] >= 1200]
    inv_T = np.array([1 / r["T0_K"] for r in hot])
    slope, intercept = np.polyfit(inv_T, np.log([r["tau_us"] for r in hot]), 1)

    def arrhenius(T0):
        return np.exp(intercept + slope / T0)

    T_line = np.linspace(1000, 1400, 50)
    ax.plot(1000 / T_line, arrhenius(T_line), color="0.35", ls="--", lw=1.4,
            label="Arrhenius line fitted at 1200–1400 K (φ = 1)")

    actual = next(r["tau_us"] for r in rows if r["phi"] == 1.0 and r["T0_K"] == 1000)
    ax.set_yscale("log")
    ax.set_yticks([20, 50, 100, 200, 500], ["20", "50", "100", "200", "500"])
    ax.minorticks_off()
    ax.set_ylim(13, 600)
    ax.set_xlabel("1000 / T$_0$  [1/K]   (hotter on the left, cooler on the right)")
    ax.set_ylabel("Ignition delay [µs], log scale")
    ax.set_title("Near 1000 K ignition slows down more than Arrhenius predicts", loc="left", fontsize=11, pad=34)
    ax.legend(fontsize=9, loc="upper left", frameon=False)
    # The same axis in plain kelvin along the top, for easier reading.
    top = ax.secondary_xaxis("top", functions=(lambda x: 1000 / np.maximum(x, 1e-9),
                                               lambda T: 1000 / np.maximum(T, 1e-9)))
    top.set_xticks([1400, 1300, 1200, 1100, 1000])
    top.set_xlabel("Start temperature T$_0$ [K]", fontsize=9)
    top.tick_params(labelsize=9)
    finish(fig, ax, "ignition_delay.png")

    print(f"Arrhenius fit (phi = 1, 1200-1400 K): effective activation energy {slope * R / 1000:.0f} kJ/mol")
    print(f"At 1000 K the line predicts {arrhenius(1000):.0f} us; Cantera gives {actual:.0f} us "
          f"({actual / arrhenius(1000):.1f}x slower)")


def finish(fig, ax, name):
    """Shared look: light grid, no box, saved at a readable size."""
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / name, dpi=150)
    plt.close(fig)
    print(f"Saved figures/{name}")


if __name__ == "__main__":
    plot_traces()
    plot_delays()
