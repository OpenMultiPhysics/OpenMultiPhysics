"""Parameter sweep to a pandas DataFrame, with an HDF5-compatible dataset for machine learning on physics.

Sweeps the thermal conductance G of `_thermal_plant.py` (a case parameter '[g]') with a constant 500 W heater and compares
the temperature at t = 200 s with the analytic step response  T = T_amb + P/G (1 - exp(-t G / C)).

Run:  python examples/parameter_sweep_pandas.py
"""
import numpy as np

import _thermal_plant as plant

P_HEATER = 500.0
T_END = 200.0


def main() -> None:
    m = plant.build("conductance sweep", g_param=True, t_end=T_END, dt=0.25)
    m.set_params("Heater", P=P_HEATER)
    g_values = [5.0, 10.0, 15.0, 20.0, 40.0]
    df = m.sweep("g", g_values, outputs=["Plant | temperature"])
    analytic = plant.T_AMB + P_HEATER / df["g"] * (1.0 - np.exp(-T_END * df["g"] / plant.C))
    df["analytic [K]"] = analytic
    df["error [K]"] = df["Plant | temperature"] - analytic
    print(df[["g", "Plant | temperature", "analytic [K]", "error [K]"]].to_string())

    # the same runs as a training set: X = [g], Y = temperature history of every case
    path = m.export_dataset("conductance_sweep.npz", channels=["Plant | temperature"], run=False)
    data = np.load(path)
    print(f"dataset {path}: X {data['X'].shape}, Y {data['Y'].shape}, t {data['t'].shape}, names {list(data['y_names'])}")


if __name__ == "__main__":
    main()
