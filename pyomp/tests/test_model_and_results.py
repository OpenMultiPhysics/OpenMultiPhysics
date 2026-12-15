"""Model editing, running, results as NumPy / pandas, metrics, cancel, error, case_name, and exports.

Analytic references:
- Lumped thermal plant (C = 500 J/K, G = 10 W/K, T_amb = 300 K):
  T(t) = T_amb + (P / G) * (1 - exp(-t * G / C)), time constant tau = C / G = 50 s.
- RC step response (el_rc_step: V0 = 5 V, R = 1 kOhm, C = 1 uF, tau = R * C = 1 ms):
  V_C(t) = V0 * (1 - exp(-t / tau)).
- Euler cantilever column buckling (fea_buckling_column: E = 210 GPa, 10 x 20 mm rectangular
  section, L = 1.0 m, axial load P = 100 N; Timoshenko & Gere, Theory of Elastic Stability):
  I_min = b * h^3 / 12 = 0.02 * 0.01^3 / 12 = 1.666667e-9 m^4,
  P_cr = pi^2 * E * I_min / (4 * L^2) = 863.5897 N, lambda_1 = P_cr / P = 8.635897,
  lambda_2 = 4 * lambda_1 (strong axis), lambda_3 = 9 * lambda_1, lambda_4 = 25 * lambda_1.
"""
import csv
import json
import math
import os
import threading
import time
import xml.etree.ElementTree as ET
import zipfile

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


def test_metrics_matches_euler_buckling_and_rc_step_analytic(po):
    # 1. Transient RC circuit: V_C(t) = 5 * (1 - exp(-t / 1e-3)), no scalar metrics emitted.
    m_rc = po.load_example("el_rc_step")
    res_rc = m_rc.run(timeout_s=60)
    t_rc = res_rc.time()
    vc = res_rc["C1 | voltage"]
    exact_vc = 5.0 * (1.0 - np.exp(-t_rc / 1.0e-3))
    # TR-BDF2 with dt = 10 us against tau = 1 ms (100 steps/tau): error well below 0.01 V.
    assert np.max(np.abs(vc - exact_vc)) < 0.01
    assert res_rc.metrics() == {}
    assert res_rc.metrics(case=0) == {}

    # 2. Linear buckling column: Euler closed-form critical load factors in Results.metrics().
    # E = 210 GPa, 10 x 20 mm rectangular section, L = 1.0 m, axial load P = 100 N.
    e_mod = 210.0e9
    b_width, h_weak = 0.02, 0.01
    length = 1.0
    p_ref = 100.0
    i_min = b_width * (h_weak**3) / 12.0
    lambda_1 = (math.pi**2 * e_mod * i_min / (4.0 * length**2)) / p_ref

    m_col = po.load_example("fea_buckling_column")
    res_col = m_col.run(timeout_s=60)
    metrics_default = res_col.metrics()
    metrics_case0 = res_col.metrics(case=0)
    assert metrics_default == metrics_case0

    # 10 Euler beam elements: discretization error is < 0.2% across the first 4 modes.
    expected = {
        "study | critical load factor": lambda_1,
        "study | load factor 1": lambda_1,
        "study | load factor 2": 4.0 * lambda_1,
        "study | load factor 3": 9.0 * lambda_1,
        "study | load factor 4": 25.0 * lambda_1,
    }
    for key, ref in expected.items():
        assert key in metrics_default, f"missing metric '{key}' in {list(metrics_default)}"
        got = metrics_default[key]
        assert got == pytest.approx(ref, rel=2.0e-3), f"{key}: got {got}, expected {ref}"
    assert metrics_default["study | critical load factor"] == pytest.approx(
        metrics_default["study | load factor 1"], rel=1.0e-12
    )

    with pytest.raises(KeyError):
        res_col.metrics(case=99)


def test_case_name_single_and_multi_case(po):
    # Single-case default and renamed case.
    m1 = make(po)
    res1 = m1.run(timeout_s=60)
    assert res1.cases == [0]
    assert res1.case_name() == res1.case_name(0)
    assert len(res1.case_name()) > 0

    m1.update_case(0, name="Nominal")
    res1_renamed = m1.run(timeout_s=60)
    assert res1_renamed.case_name() == "Nominal"
    assert res1_renamed.case_name(0) == "Nominal"

    # Multi-case sweep with distinct custom names.
    m3 = make(po, g_param=True)
    m3.set_case_param("g", [5.0, 10.0, 20.0])
    want_names = ["LowG", "MidG", "HighG"]
    for idx, label in enumerate(want_names):
        m3.update_case(idx, name=label)
    res3 = m3.run(timeout_s=120)
    assert res3.cases == [0, 1, 2]
    assert [res3.case_name(c) for c in res3.cases] == want_names
    assert res3.case_name() == "LowG"
    with pytest.raises(KeyError):
        res3.case_name(99)


def test_results_error_on_success_and_runtime_failure(po):
    # Successful run reports error() == None.
    m_ok = make(po)
    res_ok = m_ok.run(timeout_s=60)
    assert res_ok.error() is None
    assert res_ok.error(0) is None

    # Deliberately diverging thermal run: passes validate_model (positive finite params)
    # but exceeds the 1e5 K thermal solver ceiling within ~20 steps (P = 1e7 W, C = 500 J/K).
    m_fail = plant.build("pytest runtime failure", g_param=True, t_end=10.0, dt=0.25)
    m_fail.set_params("Heater", P=1.0e7)
    m_fail.set_case_param("g", [20000.0, 1.0])
    m_fail.update_case(0, name="Safe")
    m_fail.update_case(1, name="Runaway")

    with pytest.raises(RuntimeError, match="Runaway"):
        m_fail.run(timeout_s=60)

    # Model.run populates m.results before raising, exposing per-case Results.error().
    assert m_fail.results is not None
    assert m_fail.results.cases == [0, 1]
    assert m_fail.results.case_name(0) == "Safe"
    assert m_fail.results.case_name(1) == "Runaway"
    assert m_fail.results.error(0) is None
    err1 = m_fail.results.error(1)
    assert isinstance(err1, str) and "reaches" in err1


def test_model_cancel_stops_long_transient_run(po):
    # Simple pendulum with 5,000,000 steps (t_end = 5000 s, dt = 1 ms): ~35-40 s uncancelled.
    m = po.load_example("pendulum")
    t_long = 5000.0
    m.set_study(kind="transient", t_end=t_long, dt=1.0e-3, out_dt=1.0)

    done = threading.Event()

    def canceller():
        # Wait briefly so run_study starts stepping, then pulse cancel until run() returns.
        if done.wait(0.15):
            return
        while not done.is_set():
            m.cancel()
            done.wait(0.01)

    worker = threading.Thread(target=canceller, daemon=True)
    t0 = time.monotonic()
    worker.start()
    caught_err = None
    res = None
    try:
        res = m.run(timeout_s=30.0)
    except RuntimeError as exc:
        caught_err = exc
    finally:
        done.set()
        worker.join(timeout=5.0)
    elapsed = time.monotonic() - t0

    assert elapsed < 10.0, f"cancel did not stop the run promptly ({elapsed:.2f} s)"
    if caught_err is not None:
        # Cancelled during assembly/initialization: CaseResult.error is "cancelled".
        assert "cancelled" in str(caught_err).lower()
        assert m.results is not None
        assert m.results.error(0) == "cancelled"
    else:
        # Cancelled during time stepping: partial Results returned cleanly before t_end.
        assert res is not None
        assert res.error(0) is None
        t_arr = res.time()
        assert t_arr.size >= 1
        assert t_arr[-1] < t_long

    # Verify the session remains usable and the cancel flag resets on the next run.
    m.set_study(kind="transient", t_end=0.2, dt=1.0e-3, out_dt=0.05)
    res_after = m.run(timeout_s=60.0)
    assert res_after.error(0) is None
    assert res_after.time()[-1] == pytest.approx(0.2, abs=2.0e-3)


def test_model_export_csv_and_spice(po, tmp_path):
    m = make(po)
    res = m.run(timeout_s=60)

    csv_path = tmp_path / "plant.csv"
    msg = m.export(str(csv_path), channels=["Plant | temperature"])
    assert "exported" in msg.lower() and "bytes" in msg.lower()
    assert csv_path.is_file() and csv_path.stat().st_size > 0

    rows = []
    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            rows.append(next(csv.reader([line])))

    assert len(rows) == res.time().size + 1
    header = rows[0]
    assert header[0] == "time [s]"
    assert any("Plant: temperature" in col for col in header[1:])

    t_csv = np.array([float(r[0]) for r in rows[1:]], dtype=float)
    temp_csv = np.array([float(r[1]) for r in rows[1:]], dtype=float)
    assert np.allclose(t_csv, res.time(), rtol=0.0, atol=1.0e-9)
    assert np.allclose(temp_csv, res["Plant | temperature"], rtol=0.0, atol=1.0e-9)
    assert np.max(np.abs(temp_csv - analytic(t_csv))) < 0.3

    # SPICE3 netlist export from the RC step circuit (does not require running the study).
    m_rc = po.load_example("el_rc_step")
    cir_path = tmp_path / "rc.cir"
    spice_msg = m_rc.export(str(cir_path), format="spice")
    assert "exported" in spice_msg.lower()
    cir_text = cir_path.read_text(encoding="utf-8")
    assert "R1" in cir_text and "C1" in cir_text and "V1" in cir_text
    assert ".tran" in cir_text.lower()

    with pytest.raises(RuntimeError):
        m.export(str(tmp_path / "unknown.xyz"))


def test_export_vtkhdf_via_results_and_model_export(po, tmp_path):
    hdf5_magic = b"\x89HDF\r\n\x1a\n"

    # 1. Spatial FEA model via Results.export_vtkhdf and Model.export(..., format="vtkhdf").
    m_fe = po.load_example("fea_buckling_column")
    res_fe = m_fe.run(timeout_s=60)

    p_res = tmp_path / "column_results.vtkhdf"
    out_res = res_fe.export_vtkhdf(str(p_res), case=0)
    assert "bytes" in out_res and p_res.is_file()
    raw_res = p_res.read_bytes()
    assert len(raw_res) > 256
    assert raw_res[:8] == hdf5_magic

    p_mod = tmp_path / "column_model.vtkhdf"
    out_mod = m_fe.export(str(p_mod), format="vtkhdf", case=0)
    assert "exported" in out_mod.lower() and p_mod.is_file()
    raw_mod = p_mod.read_bytes()
    assert len(raw_mod) > 256
    assert raw_mod[:8] == hdf5_magic

    try:
        import h5py
    except ImportError:
        h5py = None
    if h5py is not None:
        with h5py.File(p_res, "r") as hf:
            assert "VTKHDF" in hf
            assert "FieldData" in hf["VTKHDF"] or "Points" in hf["VTKHDF"]

    # 2. 0D lumped transient model via Results.export_vtkhdf (FieldData time-series).
    m_rc = po.load_example("el_rc_step")
    res_rc = m_rc.run(timeout_s=60)
    p_0d = tmp_path / "rc_0d.vtkhdf"
    res_rc.export_vtkhdf(str(p_0d))
    assert p_0d.is_file() and p_0d.read_bytes()[:8] == hdf5_magic

    # 3. Missing case index raises RuntimeError.
    with pytest.raises(RuntimeError):
        res_fe.export_vtkhdf(str(tmp_path / "bad_case.vtkhdf"), case=99)


def test_export_fmu_fmi2_and_fmi3(po, tmp_path):
    m = make(po, g_param=True)

    # FMI 2.0 Co-Simulation FMU export.
    fmu2_path = tmp_path / "plant_fmi2.fmu"
    msg2 = m.export_fmu(
        str(fmu2_path),
        version="2.0",
        inputs=["Heater | Heat flow"],
        outputs=["Plant | temperature"],
        model_identifier="thermal_plant_v2",
    )
    assert "FMI 2.0" in msg2
    assert fmu2_path.is_file() and fmu2_path.stat().st_size > 0

    with zipfile.ZipFile(fmu2_path, "r") as zf:
        names = set(zf.namelist())
        assert {
            "modelDescription.xml",
            "resources/model.json",
            "resources/omp_fmu.json",
            "documentation/index.html",
        }.issubset(names)

        root2 = ET.fromstring(zf.read("modelDescription.xml"))
        assert root2.attrib["fmiVersion"] == "2.0"
        cs2 = root2.find("CoSimulation")
        assert cs2 is not None and cs2.attrib["modelIdentifier"] == "thermal_plant_v2"

        vars_by_name = {
            el.attrib["name"]: el.attrib.get("causality")
            for el in root2.findall("./ModelVariables/ScalarVariable")
        }
        assert vars_by_name.get("Heater | Heat flow") == "input"
        assert vars_by_name.get("Plant | temperature") == "output"
        assert vars_by_name.get("g") == "parameter"

        spec = json.loads(zf.read("resources/omp_fmu.json").decode("utf-8"))
        assert spec["dt"] == pytest.approx(0.25)
        assert spec["t_end"] == pytest.approx(T_END)

        has_binary_entry = any(n.startswith("binaries/") for n in names)
        if os.environ.get("OMP_REQUIRE_FMU_LIB") == "1":
            assert "(no library inside)" not in msg2, (
                "OMP_REQUIRE_FMU_LIB=1 is set, but export_fmu did not find omp-fmu cdylib"
            )
            assert has_binary_entry
        elif "(no library inside)" not in msg2:
            assert has_binary_entry

    # FMI 3.0 Co-Simulation FMU export.
    fmu3_path = tmp_path / "plant_fmi3.fmu"
    msg3 = m.export_fmu(
        str(fmu3_path),
        version="3.0",
        inputs=["Heater | Heat flow"],
        outputs=["Plant | temperature"],
        model_identifier="thermal_plant_v3",
    )
    assert "FMI 3.0" in msg3
    with zipfile.ZipFile(fmu3_path, "r") as zf:
        root3 = ET.fromstring(zf.read("modelDescription.xml"))
        assert root3.attrib["fmiVersion"] == "3.0"
        cs3 = root3.find("CoSimulation")
        assert cs3 is not None and cs3.attrib["modelIdentifier"] == "thermal_plant_v3"
        f64_vars = {
            el.attrib["name"]: el.attrib.get("causality")
            for el in root3.findall("./ModelVariables/Float64")
        }
        assert f64_vars.get("Heater | Heat flow") == "input"
        assert f64_vars.get("Plant | temperature") == "output"
        assert f64_vars.get("g") == "parameter"

    # Invalid path suffix or unsupported FMI version raises RuntimeError.
    with pytest.raises(RuntimeError):
        m.export_fmu(str(tmp_path / "wrong_ext.zip"), version="2.0")
    with pytest.raises(RuntimeError):
        m.export_fmu(str(tmp_path / "bad_ver.fmu"), version="1.0")
