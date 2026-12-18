"""Ignition simulator: move the sliders and watch hydrogen-air ignite.

Every time a slider moves, Cantera solves the full chemistry again and the
curves are redrawn. "Pin" keeps the current temperature curve on the plot, so
you can change one thing and compare.

Run it from the repo root:
    python src/simulate.py                          # opens the slider window
    python src/simulate.py --T0 1200 --phi 0.7      # start from other values
    python src/simulate.py --save figures/my_run.png  # no window, just a picture
"""
import argparse
from pathlib import Path

import cantera as ct
import numpy as np

MECH = "h2o2.yaml"      # the same mechanism as the training data
T_END = 20e-3           # [s] how long we follow the gas
IGNITION_RISE = 400.0   # [K] "it has ignited" = T rose this far (as in make_data.py)

# Same species colours as figures/first_ignition.png.
SPECIES = [("H2", "#2c7fb8"), ("O2", "#7fcdbb"), ("H2O", "#253494"),
           ("OH", "#e6550d"), ("H", "#fdae6b"), ("HO2", "#756bb1")]

gas = ct.Solution(MECH)  # reading the mechanism file is slow, so do it once


# ---------------------------------------------------------------------------
# 1. The physics: one ignition
# ---------------------------------------------------------------------------
def simulate(T0, phi, P_atm):
    """Ignite one parcel of H2-air at constant pressure.

    Returns (t [s], T [K], Y, tau [s]). tau is NaN if it never ignites.
    """
    gas.TP = T0, P_atm * ct.one_atm
    gas.set_equivalence_ratio(phi, fuel="H2", oxidizer="O2:1.0, N2:3.76")
    reactor = ct.IdealGasConstPressureReactor(gas, clone=True)
    net = ct.ReactorNet([reactor])

    times, temps, mass_fracs = [0.0], [reactor.T], [reactor.phase.Y.copy()]
    # make_data.py uses net.advance(t) to get a sample every 1 us, because the
    # neural network needs equal steps. Here we only want a good curve, so
    # net.step() lets the solver pick: tiny steps while the gas is igniting,
    # huge ones when nothing happens.
    while net.time < T_END:
        net.step()
        times.append(net.time)
        temps.append(reactor.T)
        mass_fracs.append(reactor.phase.Y.copy())

    t, T, Y = np.array(times), np.array(temps), np.array(mass_fracs)
    ignited = T.max() > T0 + IGNITION_RISE
    tau = t[np.argmax(np.gradient(T, t))] if ignited else np.nan
    return t, T, Y, tau


def describe(T0, phi, P_atm, T, tau):
    """One line of text for the plot title and the terminal."""
    start = f"T0 = {T0:.0f} K, phi = {phi:.2f}, p = {P_atm:g} atm"
    if np.isnan(tau):
        return f"{start}  ->  no ignition within {T_END * 1e3:.0f} ms"
    return f"{start}  ->  ignition delay {tau * 1e6:.1f} us, final T {T[-1]:.0f} K"


# ---------------------------------------------------------------------------
# 2. The window
# ---------------------------------------------------------------------------
def build_window(T0, phi, P_atm):
    """Draw the plots, sliders and buttons. Returns the figure and its controls."""
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button, Slider

    fig, (ax_T, ax_Y) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    fig.subplots_adjust(left=0.1, right=0.97, top=0.94, bottom=0.27, hspace=0.08)

    # The axes never rescale. That way a slower ignition is something you see:
    # the curve slides to the right. Time is on a log scale because delays run
    # from a few microseconds to many milliseconds.
    ax_T.set_xscale("log")
    ax_T.set_xlim(1, T_END * 1e6)
    ax_T.set_ylim(700, 3300)
    ax_T.set_ylabel("Temperature [K]")
    ax_Y.set_yscale("log")
    ax_Y.set_ylim(1e-9, 1.5)
    ax_Y.set_ylabel("Mass fraction")
    ax_Y.set_xlabel("Time [µs], log scale")
    for ax in (ax_T, ax_Y):
        ax.grid(alpha=0.25)

    (line_T,) = ax_T.plot([], [], color="#c0392b", lw=2, zorder=3)
    lines_Y = {name: ax_Y.plot([], [], color=color, lw=1.6, label=name)[0]
               for name, color in SPECIES}
    markers = [ax.axvline(1, color="0.4", ls="--", lw=1) for ax in (ax_T, ax_Y)]
    ax_Y.legend(ncol=2, fontsize=9, loc="lower right")

    sliders = {
        "T0": Slider(fig.add_axes([0.2, 0.155, 0.6, 0.025]), "Start temperature [K]",
                     900, 1500, valinit=T0, valstep=10, valfmt="%.0f", color="#c0392b"),
        "phi": Slider(fig.add_axes([0.2, 0.115, 0.6, 0.025]), "Equivalence ratio φ",
                      0.3, 3.0, valinit=phi, valstep=0.1, valfmt="%.1f", color="#2c7fb8"),
        "P": Slider(fig.add_axes([0.2, 0.075, 0.6, 0.025]), "Pressure [atm]",
                    0.5, 20, valinit=P_atm, valstep=0.5, valfmt="%.1f", color="#756bb1"),
    }
    buttons = {
        "pin": Button(fig.add_axes([0.2, 0.015, 0.2, 0.04]), "Pin this curve"),
        "clear": Button(fig.add_axes([0.42, 0.015, 0.2, 0.04]), "Clear pins"),
    }
    pinned = []

    def update(_=None):
        T0, phi, P = (sliders[k].val for k in ("T0", "phi", "P"))
        t, T, Y, tau = simulate(T0, phi, P)
        t_us = t * 1e6
        line_T.set_data(t_us, T)
        for name, line in lines_Y.items():
            # Radicals start at exactly 0, which a log axis can't show.
            line.set_data(t_us, np.clip(Y[:, gas.species_index(name)], 1e-12, None))
        for marker in markers:
            marker.set_visible(not np.isnan(tau))
            if not np.isnan(tau):
                marker.set_xdata([tau * 1e6, tau * 1e6])
        text = describe(T0, phi, P, T, tau)
        ax_T.set_title(text, fontsize=11)
        fig.canvas.draw_idle()

    def pin(_):
        x, y = line_T.get_data()
        T0, phi, P = (sliders[k].val for k in ("T0", "phi", "P"))
        (ghost,) = ax_T.plot(x, y, lw=1.4, color="0.55", zorder=2,
                             ls=["-", "--", ":", "-."][len(pinned) % 4],
                             label=f"{T0:.0f} K, φ {phi:.1f}, {P:g} atm")
        pinned.append(ghost)
        print("Pinned:", ax_T.get_title())  # a record you can copy into your notes
        ax_T.legend(fontsize=9, loc="upper left", title="Pinned", title_fontsize=9)
        fig.canvas.draw_idle()

    def clear(_):
        while pinned:
            pinned.pop().remove()
        if ax_T.get_legend():
            ax_T.get_legend().remove()
        fig.canvas.draw_idle()

    for slider in sliders.values():
        slider.on_changed(update)
    buttons["pin"].on_clicked(pin)
    buttons["clear"].on_clicked(clear)
    update()
    # Hand the controls back: matplotlib stops listening to a slider or button
    # as soon as nothing in Python refers to it any more.
    return fig, {"sliders": sliders, "buttons": buttons, "pin": pin, "clear": clear}


def main():
    parser = argparse.ArgumentParser(description="Simulate hydrogen-air ignition.")
    parser.add_argument("--T0", type=float, default=1100, help="start temperature [K], 900-1500")
    parser.add_argument("--phi", type=float, default=1.0, help="equivalence ratio, 0.3-3")
    parser.add_argument("--P", type=float, default=1.0, help="pressure [atm], 0.5-20")
    parser.add_argument("--save", type=Path, help="save a picture here instead of opening a window")
    args = parser.parse_args()

    import matplotlib
    if args.save:
        matplotlib.use("Agg")  # draw straight to a file, no window
    import matplotlib.pyplot as plt

    fig, controls = build_window(args.T0, args.phi, args.P)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save, dpi=130)
        print(fig.axes[0].get_title())
        print(f"Saved {args.save}")
    else:
        print("Move the sliders, and pin the runs you want to compare. Close the window to stop.")
        plt.show()


if __name__ == "__main__":
    main()
