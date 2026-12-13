"""Pure-Python unit tests for `pyomp.cad` (`CadBuilder`, `Select`, `expand_batch`).

Runs without requiring the compiled `pyomp._native` extension or NumPy.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import pytest

# Load `pyomp/python/pyomp/cad.py` directly so tests stay pure-Python even when `_native` is absent.
_CAD_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "python", "pyomp", "cad.py")
)
_SPEC = importlib.util.spec_from_file_location("_pyomp_cad_standalone", _CAD_PATH)
assert _SPEC is not None and _SPEC.loader is not None
cad_mod = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = cad_mod
_SPEC.loader.exec_module(cad_mod)

CadBuilder = cad_mod.CadBuilder
Select = cad_mod.Select
expand_batch = cad_mod.expand_batch


class _FakeScalar:
    """Duck-typed NumPy scalar stand-in (`.item()`)."""

    def __init__(self, value: Any) -> None:
        self._v = value

    def item(self) -> Any:
        return self._v


class _FakeArray:
    """Duck-typed NumPy ndarray stand-in (`.tolist()` + iterable)."""

    def __init__(self, values: List[Any]) -> None:
        self._values = values

    def tolist(self) -> List[Any]:
        return list(self._values)

    def __iter__(self):
        return iter(self._values)


class _MockSession:
    def __init__(self) -> None:
        self.calls: List[Tuple[str, Tuple[Any, ...]]] = []

    def cad_brep_batch(self, assembly_name: str, batch_json: str) -> str:
        self.calls.append(("cad_brep_batch", (assembly_name, batch_json)))
        return json.dumps({"ok": True, "assembly": assembly_name, "steps_run": len(json.loads(batch_json)["steps"])})

    def cad_brep_measure(self, assembly_name: str) -> str:
        self.calls.append(("cad_brep_measure", (assembly_name,)))
        return json.dumps({"assembly": assembly_name, "volume_m3": 5e-5})

    def cad_brep_topology(self, assembly_name: str) -> str:
        self.calls.append(("cad_brep_topology", (assembly_name,)))
        return json.dumps({"assembly": assembly_name, "faces": [], "edges": []})

    def cad_brep_help(self, filter: Optional[str] = None) -> str:
        self.calls.append(("cad_brep_help", (filter,)))
        return json.dumps({"filter": filter, "commands": ["solid.box"]})

    def cad_convert_to_model(self, assembly_name: str) -> str:
        self.calls.append(("cad_convert_to_model", (assembly_name,)))
        return json.dumps({"assembly": assembly_name, "bodies": 1})


class _MockModel:
    def __init__(self) -> None:
        self._s = _MockSession()


# ---- Select helpers -----------------------------------------------------------------------------


def test_select_face_and_edge_helpers():
    assert Select.top_face() == {"$select": {"kind": "top_face"}}
    assert Select.top_face(body="Plate") == {"$select": {"kind": "top_face", "body": "Plate"}}
    assert Select.bottom_face() == {"$select": {"kind": "bottom_face"}}
    assert Select.largest_planar_face(body="Housing") == {
        "$select": {"kind": "largest_planar_face", "body": "Housing"}
    }
    assert Select.coplanar_with([0, 0, 0.01], [0, 0, 1], tol_m=1e-4) == {
        "$select": {
            "kind": "coplanar_with",
            "point": [0.0, 0.0, 0.01],
            "normal": [0.0, 0.0, 1.0],
            "tol_m": 1e-4,
        }
    }
    assert Select.cylindrical_faces(r_min_m=0.002, r_max_m=0.01, body="Hub") == {
        "$select": {
            "kind": "cylindrical_faces",
            "r_min_m": 0.002,
            "r_max_m": 0.01,
            "body": "Hub",
        }
    }
    assert Select.edges_along_axis("Z") == {"$select": {"kind": "edges_along_axis", "axis": "z"}}
    assert Select.edges_along_axis([1, 0, 0], body="Arm") == {
        "$select": {"kind": "edges_along_axis", "axis": [1.0, 0.0, 0.0], "body": "Arm"}
    }
    assert Select.nearest_face([0.05, 0.02, 0.01]) == {
        "$select": {"kind": "nearest_face", "point": [0.05, 0.02, 0.01]}
    }
    assert Select.nearest_edge([0.0, 0.0, 0.005], body="Block") == {
        "$select": {"kind": "nearest_edge", "point": [0.0, 0.0, 0.005], "body": "Block"}
    }


def test_select_validation():
    with pytest.raises(ValueError):
        Select.edges_along_axis("w")
    with pytest.raises(ValueError):
        Select.coplanar_with([0, 0], [0, 0, 1])
    with pytest.raises(ValueError):
        Select.coplanar_with([0, 0, 0], [0, 0, 1], tol_m=0.0)
    with pytest.raises(ValueError):
        Select.cylindrical_faces(r_min_m=0.02, r_max_m=0.01)


# ---- CadBuilder primitives, features, sketch, booleans ------------------------------------------


def test_builder_fluent_and_context_manager_json_schema():
    with CadBuilder(rollback_on_error=True) as cad:
        cad.var("W", 100.0).var("H", 50.0)
        cad.param("W", "100 mm", comment="Plate width")
        cad.box("W", "H", 10.0, center=[0, 0, 0], body_name="Plate")
        cad.cylinder(radius=5.0, height=12.0, center=[0, 0, 0], operation="cut")
        cad.sphere(diameter=8.0, center=[30, 0, 5], operation="join")
        cad.hole([20.0, 10.0, 5.0], diameter=4.0, depth=10.0)
        cad.fillet(Select.edges_along_axis("z"), radius=2.0)
        cad.chamfer([[0, 0, 5], [100, 0, 5]], distance=1.0)
        cad.boolean("subtract", "Plate", "Cutter", keep_tools=False)
        cad.assert_volume(5e-5, rel_tol=0.02)
        cad.assert_body_count(1)
        cad.assert_bbox([0.1, 0.05, 0.01], abs_tol=1e-3)

    d = cad.to_dict()
    assert d["vars"] == {"W": 100.0, "H": 50.0}
    assert d["rollback_on_error"] is True
    assert [s["cmd"] for s in d["steps"]] == [
        "parameters.change",
        "solid.box",
        "solid.cylinder",
        "solid.sphere",
        "solid.hole",
        "solid.fillet",
        "solid.chamfer",
        "solid.combine",
    ]
    # Cylinder center=[0,0,0], height=12 along +Z converts to bottom base=[0,0,-6]
    assert d["steps"][2]["params"]["base"] == [0.0, 0.0, -6.0]
    assert d["steps"][5]["params"]["edges"] == {"$select": {"kind": "edges_along_axis", "axis": "z"}}
    assert d["steps"][6]["params"]["edges"] == [[0.0, 0.0, 5.0], [100.0, 0.0, 5.0]]
    assert d["steps"][7]["params"] == {
        "operation": "cut",
        "target": "Plate",
        "tools": ["Cutter"],
        "keep_tools": False,
    }
    assert d["assertions"] == [
        {"kind": "volume_m3", "expected": 5e-5, "rel_tol": 0.02},
        {"kind": "body_count", "expected": 1},
        {"kind": "bbox_size_m", "expected": [0.1, 0.05, 0.01], "abs_tol": 1e-3},
    ]

    # JSON round-trip and defensive copying
    parsed = json.loads(cad.to_json())
    assert parsed == d
    d["vars"]["W"] = 999.0
    assert cad.to_dict()["vars"]["W"] == 100.0


def test_sketch_extrude_revolve_and_raw_cmd():
    cad = CadBuilder()
    with cad.sketch(Select.top_face(), name="Profile") as sk:
        sk.rect([0, 0], [40, 20])
        sk.circle([20, 10], diameter=8.0)
        sk.line([[0, 0], [10, 5]], construction=True)
        sk.arc([0, 20], [40, 20], [20, 26])
        sk.polygon([10, 10], radius=4.0, sides=6)
        sk.dimension(["l1"], "length", "40 mm")
    cad.extrude(15.0, sketch="Profile", operation="new", body_name="Boss")
    cad.revolve("Y", angle=180.0, sketch="Profile", operation="join")
    cad.cmd("solid.shell", faces=Select.top_face("Boss"), thickness=2.0)

    cmds = [s["cmd"] for s in cad.to_dict()["steps"]]
    assert cmds == [
        "sketch.create",
        "sketch.rectangle.two_point",
        "sketch.circle.center",
        "sketch.line",
        "sketch.arc.three_point",
        "sketch.polygon.inscribed",
        "sketch.dimension",
        "sketch.finish",
        "solid.extrude",
        "solid.revolve",
        "solid.shell",
    ]
    assert cad.to_dict()["steps"][0]["params"]["plane"] == {"$select": {"kind": "top_face"}}
    assert cad.to_dict()["steps"][-1]["params"] == {
        "faces": {"$select": {"kind": "top_face", "body": "Boss"}},
        "thickness": 2.0,
    }


# ---- Repeat blocks & expansion ------------------------------------------------------------------


def test_repeat_context_manager_nested_and_expansion():
    cad = CadBuilder().var("Z", 10.0)
    with cad.repeat("row", [0, 1]):
        with cad.repeat("x", [-20.0, 20.0]):
            cad.hole(["${x}", "{{row}}", "${Z}"], diameter=5.0, name="H_${row}_${x}")

    raw = cad.to_dict()
    assert len(raw["steps"]) == 1
    outer = raw["steps"][0]
    assert outer["repeat"] == {"var": "row", "values": [0, 1]}
    inner = outer["steps"][0]
    assert inner["repeat"] == {"var": "x", "values": [-20.0, 20.0]}
    assert inner["steps"][0]["cmd"] == "solid.hole"

    expanded = cad.expand()
    assert len(expanded["steps"]) == 4
    positions = [s["params"]["position"] for s in expanded["steps"]]
    names = [s["params"]["name"] for s in expanded["steps"]]
    assert positions == [
        [-20.0, 0, 10.0],
        [20.0, 0, 10.0],
        [-20.0, 1, 10.0],
        [20.0, 1, 10.0],
    ]
    assert names == ["H_0_-20", "H_0_20", "H_1_-20", "H_1_20"]


def test_repeat_int_and_range_and_fluent_steps():
    cad = CadBuilder()
    with cad.repeat("i", range(3)):
        cad.box(5.0, 5.0, 5.0, corner=["${i}", 0.0, 0.0])
    cad.repeat("k", 2, steps=[{"cmd": "solid.sphere", "params": {"radius": 1.0, "center": ["${k}", 0.0, 0.0]}}])

    d = cad.to_dict()
    assert d["steps"][0]["repeat"] == {"var": "i", "values": [0, 1, 2]}
    assert d["steps"][1]["repeat"] == {"var": "k", "values": [0, 1]}
    assert len(expand_batch(d)["steps"]) == 5


# ---- Duck-typed NumPy coercion & error checks ---------------------------------------------------


def test_duck_typed_numpy_coercion_and_validation():
    cad = CadBuilder()
    cad.var("L", _FakeScalar(80.0))
    cad.box(_FakeScalar(80.0), _FakeScalar(40.0), _FakeScalar(10.0), center=_FakeArray([0, 0, 0]))
    cad.assert_volume(_FakeScalar(3.2e-5))
    cad.assert_body_count(_FakeScalar(1))
    cad.assert_bbox(_FakeArray([0.08, 0.04, 0.01]))

    d = cad.to_dict()
    assert d["vars"]["L"] == 80.0
    assert d["steps"][0]["params"]["center"] == [0.0, 0.0, 0.0]
    assert d["assertions"][1] == {"kind": "body_count", "expected": 1}
    assert json.loads(cad.to_json()) == d

    with pytest.raises(ValueError):
        cad.box(10, 10, 10, center=[0, 0, 0], corner=[0, 0, 0])
    with pytest.raises(ValueError):
        cad.cylinder(radius=5, diameter=10, height=10)
    with pytest.raises(ValueError):
        cad.boolean("xor", "A", "B")
    with pytest.raises(ValueError):
        cad.assert_volume(-1.0)
    with pytest.raises(ValueError):
        cad.assert_body_count(-1)
    with pytest.raises(ValueError):
        cad.assert_bbox([0.1, -0.1, 0.1])


# ---- apply_to and module-level native bridge wrappers -------------------------------------------


def test_apply_to_and_inspection_wrappers():
    cad = CadBuilder().box(100.0, 50.0, 10.0).assert_body_count(1)
    model = _MockModel()

    rep = cad.apply_to(model, assembly_name="Bracket")
    assert rep == {"ok": True, "assembly": "Bracket", "steps_run": 1}

    m_rep = cad_mod.measure(model, "Bracket")
    assert m_rep["volume_m3"] == pytest.approx(5e-5)

    t_rep = cad_mod.topology(model, "Bracket")
    assert t_rep["assembly"] == "Bracket"

    h_rep = cad_mod.help(model, filter="solid.")
    assert h_rep == {"filter": "solid.", "commands": ["solid.box"]}

    c_rep = cad_mod.convert_to_model(model, "Bracket")
    assert c_rep["bodies"] == 1

    # Also works directly on raw Session object
    sess = _MockSession()
    rep2 = cad.apply_to(sess, assembly_name="Direct")
    assert rep2["assembly"] == "Direct"
