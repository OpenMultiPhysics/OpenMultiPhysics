"""Model editing, running, results as NumPy / pandas, sweeps and datasets (needs the built extension; not run by CI yet)."""
import numpy as np
import pytest

import _thermal_plant as plant

P_HEATER = 500.0
T_END = 100.0


def analytic(t, g=plant.G, p=P_HEATER):
    return plant.T_AMB + p / g * (1.0 - np.exp(-t * g / plant.C))


def make(po, g_param=False):
    m = plant.build("pytest plant", g_param=g_param, t_end=T_END, dt=0.25)
    m.set_params("Heater", P=P_HEATER)
    return m


def test_crud_components_and_params(po):
    m = make(po)
    names = [c["name"] for c in m.components]
    assert names == ["Heater", "Plant", "Loss", "Ambient"]
    m.set_params("Plant", c=600.0)
    assert "600" in m.call("get_component", component="Plant")
    m.remove_component("Ambient")
    assert "Ambient" not in [c["name"] for c in m.components]
    with pytest.raises(RuntimeError):
        m.set_params("NoSuchComponent", c=1.0)


def test_unknown_tool_is_an_error(po):
    m = make(po)
    with pytest.raises(RuntimeError):
        m.call("no_such_tool")
    assert "run_study" in po.tools()


def test_run_gives_numpy_results_matching_the_step_response(po):
    m = make(po)
    res = m.run(timeout_s=120)
    t = res.time()
    T = res["Plant | temperature"]
    assert isinstance(t, np.ndarray) and t.shape == T.shape
    assert t[0] == 0.0 and abs(t[-1] - T_END) < 1.0
    # backward Euler with dt = 0.25 s against tau = 50 s: well below 0.3 K
    assert np.max(np.abs(T - analytic(t))) < 0.3
    assert abs(res.final("Plant | temperature") - analytic(t[-1])) < 0.3


def test_channel_lookup_by_part_of_the_name(po):
    res = make(po).run(timeout_s=120)
    assert np.array_equal(res["Ambient | heat flow out"], res["heat flow out"])
    assert np.array_equal(res["Plant | temperature"], res["plant | temperature"])
    with pytest.raises(KeyError):
        res["plant | temp"]  # ambiguous: Plant | temperature and Plant | temperature (°C)
    with pytest.raises(KeyError):
        res["no such channel"]


def test_results_to_pandas(po):
    pd = pytest.importorskip("pandas")
    res = make(po).run(timeout_s=120)
    df = res.to_frame(channels=["Plant | temperature"])
    assert isinstance(df, pd.DataFrame)
    assert df.index.name == "time [s]" and len(df) == res.time().size


def test_sweep_matches_analytic_conductance_dependence(po):
    pytest.importorskip("pandas")
    m = make(po, g_param=True)
    df = m.sweep("g", [5.0, 10.0, 20.0], outputs=["Plant | temperature"], timeout_s=300)
    assert list(df.index) == [0, 1, 2]
    for g, T in zip(df["g"], df["Plant | temperature"]):
        assert abs(T - analytic(T_END, g=g)) < 0.3


def test_dataset_export_npz(po, tmp_path):
    m = make(po, g_param=True)
    m.set_case_param("g", [5.0, 10.0, 20.0])
    path = m.export_dataset(str(tmp_path / "ds.npz"), channels=["Plant | temperature"])
    d = np.load(path)
    assert d["X"].shape == (3, 1) and list(d["x_names"]) == ["g"]
    assert d["Y"].shape[0] == 3 and d["Y"].shape[1] == 1 and d["Y"].shape[2] == d["t"].size
    assert np.all(d["Y"][:, 0, -1] > plant.T_AMB)


def test_save_and_reopen_ompr(po, tmp_path):
    m = make(po)
    m.run(timeout_s=120)
    p = str(tmp_path / "m.ompr")
    m.save(p, with_results=True)
    m2 = po.open(p)
    assert [c["name"] for c in m2.components] == ["Heater", "Plant", "Loss", "Ambient"]
