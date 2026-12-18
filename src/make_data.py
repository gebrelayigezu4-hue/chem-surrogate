"""Generate the training data: one Cantera ignition run per (T0, phi) grid point.

Each run is a closed, constant-pressure parcel of hydrogen-air that we let
ignite, sampled every DT. The neural network will later learn to step from one
sample to the next.

Run it from the repo root:
    python src/make_data.py

Outputs:
    data/raw/T1100_phi1.00.npz   one file per run: t, T, Y (all species) + metadata
    data/ignition_delays.csv     one row per run: T0, phi, ignition delay, ...
"""
import csv
import time
from pathlib import Path

import cantera as ct
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
SUMMARY_CSV = ROOT / "data" / "ignition_delays.csv"

# ---------------------------------------------------------------------------
# Settings. Every choice the dataset depends on lives here, so it is easy to
# find, change and report in the README's data card.
# ---------------------------------------------------------------------------
MECH = "h2o2.yaml"      # H2/O2 mechanism that ships with Cantera
P0 = ct.one_atm         # constant pressure [Pa]

# The grid. Round steps (50 K, 0.1) give readable file names and make it easy
# to hold out whole rows or columns later. 9 x 16 = 144 runs.
T0_GRID = np.arange(1000, 1401, 50)                  # 1000, 1050, ..., 1400 K
PHI_GRID = np.round(np.arange(0.5, 2.001, 0.1), 2)   # 0.5, 0.6, ..., 2.0

DT = 1e-6               # sampling step [s]: the step the network will learn

# When to stop a run. Ignition delay ranges from ~18 us (1400 K) to ~390 us
# (1000 K), so one fixed end time would either cut slow runs short or waste
# thousands of flat samples on fast ones. Instead each run stops at
#   max(3 x its own ignition delay, MIN_END)
# 3x covers the induction, the jump and the relaxation after it. MIN_END makes
# sure fast runs still reach the hot, nearly-equilibrium tail, and it narrows
# the sample-count gap between fast and slow runs (about 4:1 instead of 20:1).
MIN_END = 300e-6        # [s]
MAX_END = 20e-3         # [s] safety cap in case a mixture never ignites
IGNITION_RISE = 400.0   # [K] "it has ignited" = T is this far above T0


def run_case(T0, phi):
    """Run one ignition and return its sampled trajectory.

    Returns (t, T, Y, tau, ignited, species_names), where Y has one row per
    sample and one column per species, and tau is the ignition delay [s].
    """
    gas = ct.Solution(MECH)
    gas.TP = T0, P0
    gas.set_equivalence_ratio(phi, fuel="H2", oxidizer="O2:1.0, N2:3.76")
    reactor = ct.IdealGasConstPressureReactor(gas, clone=True)
    net = ct.ReactorNet([reactor])

    times = [0.0]
    temps = [reactor.T]
    mass_fracs = [reactor.phase.Y.copy()]

    fastest_rate, t_fastest = 0.0, 0.0   # steepest heating seen so far
    ignited = False
    n = 0
    while True:
        n += 1
        t = n * DT
        net.advance(t)
        times.append(t)
        temps.append(reactor.T)
        mass_fracs.append(reactor.phase.Y.copy())

        # Track where the temperature rises fastest. That point is our running
        # estimate of the ignition delay, which tells us when to stop.
        rate = (temps[-1] - temps[-2]) / DT
        if rate > fastest_rate:
            fastest_rate, t_fastest = rate, t

        ignited = temps[-1] > T0 + IGNITION_RISE
        if ignited and t >= max(3 * t_fastest, MIN_END):
            break
        if t >= MAX_END:
            break

    times = np.array(times)
    temps = np.array(temps)
    mass_fracs = np.array(mass_fracs)

    # Final ignition delay: time of max dT/dt, using the same centred
    # derivative as src/first_ignition.py so the numbers agree.
    tau = times[np.argmax(np.gradient(temps, times))] if ignited else np.nan
    return times, temps, mass_fracs, tau, ignited, gas.species_names


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    start_all = time.perf_counter()

    for T0 in T0_GRID:
        row_start = time.perf_counter()
        row_taus = []
        for phi in PHI_GRID:
            start = time.perf_counter()
            t, T, Y, tau, ignited, species = run_case(float(T0), float(phi))
            seconds = time.perf_counter() - start

            # One compressed file per run. Keeping runs separate makes it easy
            # to inspect a single run, and to split train/test by whole runs.
            # We save every species (N2 and AR too) even though the model will
            # drop them: raw data stays complete, and the modelling choices
            # happen later, where they can change without re-running Cantera.
            name = f"T{T0:.0f}_phi{phi:.2f}"
            np.savez_compressed(
                RAW_DIR / f"{name}.npz",
                t=t, T=T, Y=Y, species=np.array(species),
                T0=T0, phi=phi, P=P0, dt=DT, tau=tau,
                mechanism=MECH, cantera_version=ct.__version__,
            )
            rows.append({
                "run": name,
                "T0_K": int(T0),
                "phi": float(phi),
                "tau_us": round(tau * 1e6, 1),
                "T_end_K": round(float(T[-1]), 1),
                "n_steps": len(t) - 1,
                "ignited": ignited,
                "seconds": round(seconds, 3),
            })
            row_taus.append(tau * 1e6)

        print(f"T0 = {T0:.0f} K: {len(PHI_GRID)} runs, ignition delay "
              f"{np.nanmin(row_taus):6.1f}–{np.nanmax(row_taus):6.1f} us, "
              f"{time.perf_counter() - row_start:.1f} s")

    with open(SUMMARY_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Summary for the README's data card.
    n_samples = sum(r["n_steps"] + 1 for r in rows)
    size_mb = sum(p.stat().st_size for p in RAW_DIR.glob("*.npz")) / 1e6
    not_ignited = [r["run"] for r in rows if not r["ignited"]]
    print()
    print(f"Runs: {len(rows)}  |  samples: {n_samples:,}  |  "
          f"size on disk: {size_mb:.1f} MB  |  "
          f"total time: {time.perf_counter() - start_all:.1f} s")
    print(f"Cantera {ct.__version__}, {MECH}, {len(species)} species, DT = {DT * 1e6:g} us")
    print(f"Saved {len(rows)} files to {RAW_DIR.relative_to(ROOT)} and "
          f"{SUMMARY_CSV.relative_to(ROOT)}")
    if not_ignited:
        print(f"WARNING: these runs never ignited: {', '.join(not_ignited)}")


# This block only runs when you start the file directly. Other scripts can
# still `from make_data import run_case` (for example, to time Cantera later)
# without regenerating the whole dataset.
if __name__ == "__main__":
    main()
