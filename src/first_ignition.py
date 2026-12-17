"""First Cantera ignition: hydrogen-air at constant pressure.

Runs one homogeneous ignition (H2-air, T0 = 1100 K, phi = 1, p = 1 atm) with
the h2o2.yaml mechanism that ships with Cantera. It prints the ignition delay
and saves figures/first_ignition.png.

Run it from the repo root:
    python src/first_ignition.py
"""
import time
from pathlib import Path

import cantera as ct
import matplotlib

matplotlib.use("Agg")  # draw straight to a file, no window
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # the repo folder
FIG_DIR = ROOT / "figures"

# ---------------------------------------------------------------------------
# 1. The gas: hydrogen-air at the chosen starting state
# ---------------------------------------------------------------------------
T0 = 1100.0       # initial temperature [K]
P0 = ct.one_atm   # pressure [Pa]; it stays constant during the run
PHI = 1.0         # equivalence ratio: 1 = stoichiometric, <1 lean, >1 rich

gas = ct.Solution("h2o2.yaml")
gas.TP = T0, P0
# Air is modelled as O2 + 3.76 N2 (by moles).
gas.set_equivalence_ratio(PHI, fuel="H2", oxidizer="O2:1.0, N2:3.76")

# ---------------------------------------------------------------------------
# 2. The reactor: a closed, well-mixed parcel of gas held at constant pressure
# ---------------------------------------------------------------------------
# clone=True gives the reactor its own copy of the gas (Cantera 3.2 warns otherwise).
reactor = ct.IdealGasConstPressureReactor(gas, clone=True)
net = ct.ReactorNet([reactor])  # the stiff ODE solver (CVODES) lives here

# ---------------------------------------------------------------------------
# 3. March forward in fixed steps and record the state after each one
# ---------------------------------------------------------------------------
DT = 1e-6       # 1 microsecond: the same step the neural net will learn
T_END = 1e-3    # 1 millisecond is plenty for this case
n_steps = round(T_END / DT)

times = [0.0]
temps = [reactor.T]
mass_fracs = [reactor.phase.Y.copy()]

start = time.perf_counter()
for n in range(1, n_steps + 1):
    t = n * DT              # n * DT avoids adding up rounding errors
    net.advance(t)          # the solver takes as many internal steps as it needs
    times.append(t)
    temps.append(reactor.T)
    mass_fracs.append(reactor.phase.Y.copy())
runtime = time.perf_counter() - start

times = np.array(times)
temps = np.array(temps)
mass_fracs = np.array(mass_fracs)  # shape: (n_steps + 1, n_species)

# ---------------------------------------------------------------------------
# 4. Ignition delay = the time when temperature rises fastest (max dT/dt)
# ---------------------------------------------------------------------------
dTdt = np.gradient(temps, times)
tau_ign = times[np.argmax(dTdt)]

print(f"Mechanism: h2o2.yaml, {gas.n_species} species, {gas.n_reactions} reactions")
print(f"Species: {', '.join(gas.species_names)}")
print(f"Start: T0 = {T0:.0f} K, phi = {PHI}, p = {P0 / ct.one_atm:.0f} atm")
print(f"Ignition delay: {tau_ign * 1e6:.1f} us")
print(f"Final temperature: {temps[-1]:.0f} K")
print(f"Cantera time for {n_steps} steps: {runtime:.2f} s")

# ---------------------------------------------------------------------------
# 5. Plot: temperature on top, key species underneath (log scale)
# ---------------------------------------------------------------------------
t_us = times * 1e6  # microseconds read better on the axis

fig, (ax_T, ax_Y) = plt.subplots(2, 1, figsize=(7, 6.5), sharex=True)

ax_T.plot(t_us, temps, color="#c0392b", lw=2)
ax_T.axvline(tau_ign * 1e6, color="0.4", ls="--", lw=1)
ax_T.annotate(f"ignition delay ≈ {tau_ign * 1e6:.0f} µs",
              xy=(tau_ign * 1e6, temps[0] + 0.12 * (temps[-1] - temps[0])),  # empty space under the curve
              xytext=(8, 0), textcoords="offset points", va="center", color="0.3")
ax_T.set_ylabel("Temperature [K]")
ax_T.set_title(f"H$_2$–air ignition at {T0:.0f} K, φ = {PHI}, 1 atm (Cantera, h2o2.yaml)")
ax_T.grid(alpha=0.3)

# Fuel and oxidiser fall, water rises, and the radicals (OH, H, HO2)
# build up quietly before the temperature jumps.
for name, color in [("H2", "#2c7fb8"), ("O2", "#7fcdbb"), ("H2O", "#253494"),
                    ("OH", "#e6550d"), ("H", "#fdae6b"), ("HO2", "#756bb1")]:
    k = gas.species_index(name)
    ax_Y.semilogy(t_us, np.clip(mass_fracs[:, k], 1e-12, None), label=name, color=color, lw=1.6)
ax_Y.axvline(tau_ign * 1e6, color="0.4", ls="--", lw=1)
ax_Y.set_ylim(1e-9, 1)
ax_Y.set_xlabel("Time [µs]")
ax_Y.set_ylabel("Mass fraction")
ax_Y.legend(ncol=3, fontsize=9, loc="lower right")
ax_Y.grid(alpha=0.3, which="both")

ax_Y.set_xlim(0, min(t_us[-1], 4 * tau_ign * 1e6))  # zoom in around ignition
fig.tight_layout()

FIG_DIR.mkdir(exist_ok=True)
out = FIG_DIR / "first_ignition.png"
fig.savefig(out, dpi=150)
print(f"Saved {out.relative_to(ROOT)}")
