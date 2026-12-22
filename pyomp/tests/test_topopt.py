"""Tests for `pyomp.topopt`: implicit SDF DAG constructors, DfmThresholds, and native MCP tool workflows.

Pure-Python schema and mock-dispatch tests run even when `pyomp._native` is not built.
Live geometry, DFM, CAD export, and bounded topology optimization tests use the `po` fixture
and validate against closed-form analytic geometry:
- 2D annulus (R_in = 0.015 m, R_out = 0.030 m): A = pi * (R_out^2 - R_in^2) = 2.120575e-3 m^2.
- 3D sphere (R = 0.020 m): V = (4 / 3) * pi * R^3 = 3.351032e-5 m^3.
- Binary STL layout: 80-byte header + 4-byte uint32 triangle count + 50 bytes per triangle.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import zipfile
from typing import Any, Dict, List, Tuple

import pytest

# Load `pyomp/python/pyomp/topopt.py` directly so schema tests stay pure-Python without `_native`.
_TOPOPT_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "python", "pyomp", "topopt.py")
)
_SPEC = importlib.util.spec_from_file_location("_pyomp_topopt_standalone", _TOPOPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
topopt_mod = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = topopt_mod
_SPEC.loader.exec_module(topopt_mod)

sdf = topopt_mod.sdf
DfmThresholds = topopt_mod.DfmThresholds


class _MockRawSession:
    """Stand-in for `_native.Session`: `.call(tool, args_json)`."""

    def __init__(self) -> None:
        self.calls: List[Tuple[str, Dict[str, Any]]] = []

    def call(self, tool: str, args_json: str) -> str:
        payload = json.loads(args_json)
        self.calls.append((tool, payload))
        return json.dumps({"tool": tool, "args": payload})


class _MockModel:
    """Stand-in for `pyomp.Model`: has `_s` and `.call(tool, **kwargs)`."""

    def __init__(self) -> None:
        self._s = object()
        self.calls: List[Tuple[str, Dict[str, Any]]] = []

    def call(self, tool: str, **kwargs: Any) -> str:
        self.calls.append((tool, dict(kwargs)))
        return json.dumps({"tool": tool, "args": dict(kwargs)})


# ----------------------------------------------------------------------
# Pure-Python SDF schema & validation tests
# ----------------------------------------------------------------------


def test_sdf_2d_primitives_and_fields_schema():
    assert sdf.circle([1, 2], 0.05) == {"kind": "Circle", "center": [1.0, 2.0], "radius": 0.05}
    assert sdf.annulus([0, 0], 0.01, 0.03) == {
        "kind": "Annulus",
        "center": [0.0, 0.0],
        "inner_radius": 0.01,
        "outer_radius": 0.03,
    }
    assert sdf.oriented_rect([0.0, 0.0], [0.04, 0.02], angle_rad=0.25) == {
        "kind": "OrientedRect",
        "center": [0.0, 0.0],
        "half_extents": [0.04, 0.02],
        "angle_rad": 0.25,
    }
    assert sdf.rounded_rect([0.0, 0.0], [0.04, 0.02], radius=0.003, angle_rad=0.1) == {
        "kind": "RoundedRect",
        "center": [0.0, 0.0],
        "half_extents": [0.04, 0.02],
        "radius": 0.003,
        "angle_rad": 0.1,
    }
    assert sdf.capsule([0, 0], [0.05, 0], 0.005) == {
        "kind": "Capsule",
        "a": [0.0, 0.0],
        "b": [0.05, 0.0],
        "radius": 0.005,
    }
    assert sdf.arc_slot([0, 0], 0.04, 0.3, 0.004, angle_rad=0.5) == {
        "kind": "ArcSlot",
        "center": [0.0, 0.0],
        "radius": 0.04,
        "half_angle_rad": 0.3,
        "half_width": 0.004,
        "angle_rad": 0.5,
    }
    assert sdf.polygon([[0, 0], [0.1, 0], [0, 0.1]]) == {
        "kind": "Polygon",
        "vertices": [[0.0, 0.0], [0.1, 0.0], [0.0, 0.1]],
    }
    assert sdf.half_plane([0, 0], [0, 1]) == {
        "kind": "HalfPlane",
        "point": [0.0, 0.0],
        "normal": [0.0, 1.0],
    }

    dom_c = sdf.bspline_cartesian(-0.05, 0.05, -0.02, 0.02)
    assert dom_c == {"type": "Cartesian", "x_min": -0.05, "x_max": 0.05, "y_min": -0.02, "y_max": 0.02}
    dom_p = sdf.bspline_polar(0.01, 0.05, 0.0, math.pi / 4.0)
    assert dom_p["type"] == "Polar" and dom_p["r_min"] == 0.01 and dom_p["r_max"] == 0.05

    bsp = sdf.bspline_field_2d(dom_c, 2, 3, [0.1, -0.2, 0.3, -0.4, 0.5, -0.6])
    assert bsp["kind"] == "BSplineField2D" and bsp["nu"] == 2 and bsp["nv"] == 3
    assert len(bsp["coeffs"]) == 6

    rbf = sdf.rbf_field_2d(
        centers=[[0, 0], [0.01, 0.01]],
        weights=[-1.0, 0.5],
        radius=0.02,
        kernel="thin-plate-spline",
        poly=[0.0, 1.0, -1.0],
    )
    assert rbf == {
        "kind": "RbfField2D",
        "centers": [[0.0, 0.0], [0.01, 0.01]],
        "weights": [-1.0, 0.5],
        "radius": 0.02,
        "kernel": "ThinPlateSpline",
        "poly": [0.0, 1.0, -1.0],
    }

    grid2 = sdf.density_grid_2d([0, 0], 0.01, 0.01, 2, 2, [0.0, 1.0, 1.0, 0.0], iso=0.4)
    assert grid2["kind"] == "DensityGrid2D" and grid2["iso"] == 0.4 and grid2["rho"] == [0.0, 1.0, 1.0, 0.0]

    with pytest.raises(ValueError):
        sdf.circle([0.0, 0.0, 0.0], 0.01)
    with pytest.raises(ValueError):
        sdf.bspline_field_2d(dom_c, 2, 2, [0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        sdf.rbf_field_2d([[0, 0]], [1.0], 0.01, kernel="unknown_kernel")


def test_sdf_3d_primitives_and_lattices_schema():
    assert sdf.box([0, 0, 0], [0.05, 0.02, 0.01]) == {
        "kind": "Box",
        "center": [0.0, 0.0, 0.0],
        "half_extents": [0.05, 0.02, 0.01],
    }
    assert sdf.rounded_box([0, 0, 0], [0.05, 0.02, 0.01], 0.002) == {
        "kind": "RoundedBox",
        "center": [0.0, 0.0, 0.0],
        "half_extents": [0.05, 0.02, 0.01],
        "radius": 0.002,
    }
    assert sdf.sphere([0, 0, 0], 0.02) == {"kind": "Sphere", "center": [0.0, 0.0, 0.0], "radius": 0.02}
    assert sdf.cylinder([0, 0, -0.01], [0, 0, 0.01], 0.005)["kind"] == "Cylinder"
    assert sdf.capsule_3d([0, 0, 0], [0, 0, 0.02], 0.004)["kind"] == "Capsule3D"
    assert sdf.cone([0, 0, 0], [0, 0, 0.02], 0.01, 0.005) == {
        "kind": "Cone",
        "a": [0.0, 0.0, 0.0],
        "b": [0.0, 0.0, 0.02],
        "ra": 0.01,
        "rb": 0.005,
    }
    assert sdf.torus([0, 0, 0], [0, 0, 1], 0.03, 0.005)["kind"] == "Torus"

    prof = sdf.circle([0.02, 0.0], 0.005)
    assert sdf.extrude_z(prof, -0.01, 0.01) == {"kind": "ExtrudeZ", "profile": prof, "z0": -0.01, "z1": 0.01}
    assert sdf.revolve_y(prof, offset_r=0.01) == {"kind": "RevolveY", "profile": prof, "offset_r": 0.01}
    assert sdf.revolve_z(prof, offset_r=0.02) == {"kind": "RevolveZ", "profile": prof, "offset_r": 0.02}

    tpms_scalar = sdf.tpms("schwarz_p", cell_size=0.015, thickness=0.002)
    assert tpms_scalar == {
        "kind": "Tpms",
        "tpms_kind": "SchwarzP",
        "cell_size": [0.015, 0.015, 0.015],
        "thickness": 0.002,
    }
    tpms_graded = sdf.tpms("schwarz-d", cell_size=[0.01, 0.02, 0.03], thickness=0.001, grade_coeffs=[0.01, 0.0, 0.0])
    assert tpms_graded["tpms_kind"] == "Diamond"
    assert tpms_graded["cell_size"] == [0.01, 0.02, 0.03]
    assert tpms_graded["grade_coeffs"] == [0.01, 0.0, 0.0]

    grid3 = sdf.density_grid_3d([0, 0, 0], 0.01, 0.01, 0.01, 2, 2, 2, [0.5] * 8, iso=0.5)
    assert grid3["kind"] == "DensityGrid3D" and len(grid3["rho"]) == 8

    with pytest.raises(ValueError):
        sdf.sphere([0.0, 0.0], 0.01)
    with pytest.raises(ValueError):
        sdf.tpms("not_a_tpms")


def test_sdf_booleans_transforms_and_multi_region_schema():
    a = sdf.circle([0, 0], 0.02)
    b = sdf.circle([0.01, 0], 0.01)
    assert sdf.union(a, b) == {"kind": "Union", "a": a, "b": b}
    assert sdf.intersect(a, b) == {"kind": "Intersect", "a": a, "b": b}
    assert sdf.subtract(a, b) == {"kind": "Subtract", "a": a, "b": b}
    assert sdf.smin(a, b, 0.002) == {"kind": "SmoothUnion", "a": a, "b": b, "k": 0.002}
    assert sdf.smax(a, b, 0.002) == {"kind": "SmoothIntersect", "a": a, "b": b, "k": 0.002}
    assert sdf.ssub(a, b, 0.002) == {"kind": "SmoothSubtract", "a": a, "b": b, "k": 0.002}
    assert sdf.smin_all([a, b], 0.003) == {"kind": "SmoothUnionAll", "items": [a, b], "k": 0.003}
    assert sdf.offset(a, 0.001) == {"kind": "Offset", "inner": a, "d": 0.001}
    assert sdf.shell(a, 0.002) == {"kind": "Shell", "inner": a, "thickness": 0.002}

    assert sdf.translate(a, [0.01, -0.02]) == {"kind": "Translate", "inner": a, "offset": [0.01, -0.02]}
    s3 = sdf.sphere([0, 0, 0], 0.01)
    assert sdf.translate(s3, [1, 2, 3]) == {"kind": "Translate", "inner": s3, "offset": [1.0, 2.0, 3.0]}
    assert sdf.rotate(a, 0.5) == {"kind": "Rotate", "inner": a, "angle_rad": 0.5}
    assert sdf.rotate_3d(s3, [0.1, 0.2, 0.3]) == {"kind": "Rotate", "inner": s3, "euler_rad": [0.1, 0.2, 0.3]}
    assert sdf.scale(a, 2.0) == {"kind": "Scale", "inner": a, "factor": 2.0}
    assert sdf.mirror(a, [1, 0], offset=0.01) == {"kind": "Mirror", "inner": a, "normal": [1.0, 0.0], "offset": 0.01}
    assert sdf.mirror(s3, [0, 0, 1]) == {"kind": "Mirror", "inner": s3, "normal": [0.0, 0.0, 1.0], "offset": 0.0}
    assert sdf.polar_array(a, 6) == {"kind": "PolarArray", "inner": a, "n": 6}
    assert sdf.dihedral_fold(a, 8) == {"kind": "DihedralFold", "inner": a, "n_sectors": 8}

    assert sdf.role("DesignZone") == {"role": "DesignZone"}
    assert sdf.role("PassiveSolid") == {"role": "PassiveSolid"}
    assert sdf.role("PassiveVoid") == {"role": "PassiveVoid"}
    assert sdf.role("FrozenSubdomain") == {"role": "FrozenSubdomain"}
    assert sdf.role("ActiveMaterial", material="NdFeB") == {"role": "ActiveMaterial", "material": "NdFeB"}

    r1 = sdf.region(1, "Outer", "DesignZone", a, [[-0.02, -0.02], [0.02, 0.02]])
    r2 = sdf.region(2, "Magnet", sdf.role("ActiveMaterial", material="NdFeB"), b, [[0.0, -0.01], [0.02, 0.01]])
    stack = sdf.multi_region([r1, r2])
    assert len(stack["regions"]) == 2
    assert stack["regions"][0]["role"] == {"role": "DesignZone"}
    assert stack["regions"][1]["role"] == {"role": "ActiveMaterial", "material": "NdFeB"}

    with pytest.raises(TypeError):
        sdf.offset("not_a_dict", 0.001)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sdf.translate(a, [1, 2, 3, 4])
    with pytest.raises(ValueError):
        sdf.mirror(a, [1])
    with pytest.raises(ValueError):
        sdf.role("ActiveMaterial")
    with pytest.raises(ValueError):
        sdf.role("UnknownRole")
    with pytest.raises(ValueError):
        sdf.region(1, "BadBox", "DesignZone", a, [[-0.02, -0.02]])


def test_dfm_thresholds_and_mock_session_dispatch():
    default_args = DfmThresholds().to_args()
    assert default_args == {
        "draft_two_part_mold": False,
        "check_islands": True,
        "check_trapped_voids": True,
    }

    full = DfmThresholds(
        min_wall_mm=2.0,
        max_wall_mm=12.0,
        min_fillet_radius_mm=1.5,
        min_clearance_mm=0.8,
        max_overhang_deg=45.0,
        build_dir=[0, 0, 1],
        baseplate_z_mm=0.0,
        min_draft_deg=2.0,
        draw_dir=[0, 1, 0],
        draft_two_part_mold=True,
        check_islands=False,
        check_trapped_voids=False,
    )
    args = full.to_args()
    assert args["min_wall_mm"] == 2.0
    assert args["max_wall_mm"] == 12.0
    assert args["min_fillet_radius_mm"] == 1.5
    assert args["min_clearance_mm"] == 0.8
    assert args["max_overhang_deg"] == 45.0
    assert args["build_dir"] == [0.0, 0.0, 1.0]
    assert args["baseplate_z_mm"] == 0.0
    assert args["min_draft_deg"] == 2.0
    assert args["draw_dir"] == [0.0, 1.0, 0.0]
    assert args["draft_two_part_mold"] is True
    assert args["check_islands"] is False
    assert args["check_trapped_voids"] is False

    with pytest.raises(ValueError):
        DfmThresholds(build_dir=[0, 1]).to_args()

    # Dispatch through Model-like object (has `_s`) and raw Session-like object.
    geom = sdf.annulus([0, 0], 0.01, 0.02)
    mock_model = _MockModel()
    out_def = topopt_mod.define_implicit(mock_model, geometry=geom, resolution=32, include_geometry=False)
    assert out_def["tool"] == "define_implicit_geometry"
    assert out_def["args"]["resolution"] == 32 and out_def["args"]["include_geometry"] is False

    # Keyword override wins over DfmThresholds fields.
    out_dfm = topopt_mod.check_dfm(
        mock_model,
        geometry=geom,
        thresholds=DfmThresholds(min_wall_mm=2.0, check_trapped_voids=True),
        min_wall_mm=5.0,
        check_trapped_voids=False,
        resolution=40,
    )
    assert out_dfm["tool"] == "check_implicit_dfm"
    assert out_dfm["args"]["min_wall_mm"] == 5.0
    assert out_dfm["args"]["check_trapped_voids"] is False
    assert out_dfm["args"]["resolution"] == 40

    mock_raw = _MockRawSession()
    out_opt = topopt_mod.run_topopt(
        mock_raw,
        "structural_stress_am",
        max_iter=4,
        vol_frac=0.4,
        seed=7,
        export_path="out.glb",
        export_format="glb",
    )
    assert out_opt["tool"] == "run_topopt_workflow"
    assert out_opt["args"]["workflow"] == "structural_stress_am"
    assert out_opt["args"]["max_iter"] == 4
    assert out_opt["args"]["vol_frac"] == 0.4
    assert out_opt["args"]["export_format"] == "glb"

    out_cad = topopt_mod.export_cad(
        mock_raw,
        geometry=geom,
        format="step",
        output_path="ring.step",
        extrude_thickness_mm=15.0,
        taubin_iters=2,
    )
    assert out_cad["tool"] == "export_implicit_cad"
    assert out_cad["args"]["format"] == "step"
    assert out_cad["args"]["extrude_thickness_mm"] == 15.0
    assert out_cad["args"]["taubin_iters"] == 2


# ----------------------------------------------------------------------
# Native integration tests (use compiled `pyomp._native` via `po`)
# ----------------------------------------------------------------------


def _measure(name, value, reference):
    """Prints one `OMP-MEASURE` line (value, reference, signed deviation) for the run log; asserts nothing."""
    dev = (value - reference) / abs(reference) if reference else value - reference
    print(f"OMP-MEASURE {name} value={value:.9e} ref={reference:.9e} dev={dev:+.4e}", flush=True)


def test_define_implicit_analytic_2d_annulus_and_3d_sphere(po):
    to = po.topopt
    m = po.Model("topopt_define")

    # 1. 2D annulus: exact area = pi * (R_out^2 - R_in^2) = 2.120575e-3 m^2.
    r_in, r_out = 0.015, 0.030
    ann = to.sdf.annulus([0.0, 0.0], r_in, r_out)
    exact_area = math.pi * (r_out**2 - r_in**2)
    info2 = to.define_implicit(m, geometry=ann, resolution=64)
    assert info2["dim"] == "2d"
    # Midpoint 64x64 cell-count integration of a curved circular boundary: for a grid box that is the annulus bounding
    # box padded by 0 to 25 % the error is -0.8 % .. +0.7 % (computed by direct cell counting), so 2 % is above the
    # midpoint-rule error for any such box and still below an off-by-half-cell integration error (~1.5 %/cell edge).
    _measure("annulus_area_rel", info2["solid_area_m2"] / exact_area - 1.0, 0.0)
    assert info2["solid_area_m2"] == pytest.approx(exact_area, rel=0.02)

    # 2. Standalone dispatch (`session=None`) produces the exact same area.
    info2_standalone = to.define_implicit(None, geometry=ann, resolution=64, include_geometry=False)
    assert info2_standalone["solid_area_m2"] == pytest.approx(info2["solid_area_m2"], rel=1.0e-12)
    assert "geometry" not in info2_standalone

    # 3. 2D MultiRegionImplicit stack (DesignZone disk minus PassiveVoid bore = same annulus).
    multi = to.sdf.multi_region(
        [
            to.sdf.region(1, "Disk", "DesignZone", to.sdf.circle([0.0, 0.0], r_out), [[-r_out, -r_out], [r_out, r_out]]),
            to.sdf.region(2, "Bore", "PassiveVoid", to.sdf.circle([0.0, 0.0], r_in), [[-r_in, -r_in], [r_in, r_in]]),
        ]
    )
    info_multi = to.define_implicit(m, geometry=multi, resolution=64)
    assert info_multi["representation"] == "multi_region_2d"
    _measure("multi_region_area_rel", info_multi["solid_area_m2"] / exact_area - 1.0, 0.0)
    assert info_multi["solid_area_m2"] == pytest.approx(exact_area, rel=0.02)

    # 4. 3D sphere: exact volume = (4 / 3) * pi * R^3 = 3.351032e-5 m^3.
    r_sph = 0.020
    sph = to.sdf.sphere([0.0, 0.0, 0.0], r_sph)
    exact_vol = (4.0 / 3.0) * math.pi * (r_sph**3)
    info3 = to.define_implicit(m, geometry=sph, resolution=24)
    assert info3["dim"] == "3d"
    # Midpoint 24^3 voxel counting of a sphere: -1.6 % .. +1.5 % over grid boxes padded by 0 to 25 % (direct cell
    # counting), so 3 % covers the midpoint-rule error for any such box.
    _measure("sphere_volume_rel", info3["solid_volume_m3"] / exact_vol - 1.0, 0.0)
    assert info3["solid_volume_m3"] == pytest.approx(exact_vol, rel=0.03)

    # 5. 3D CSG smooth-subtract (rounded plate minus central bore).
    plate = to.sdf.rounded_box([0.0, 0.0, 0.0], [0.04, 0.02, 0.01], radius=0.002)
    bore = to.sdf.cylinder([0.0, 0.0, -0.02], [0.0, 0.0, 0.02], radius=0.006)
    part = to.sdf.ssub(plate, bore, k=0.001)
    plate_info = to.define_implicit(m, geometry=plate, resolution=16)
    part_info = to.define_implicit(m, geometry=part, resolution=16)
    assert 0.0 < part_info["solid_volume_m3"] < plate_info["solid_volume_m3"]


def test_define_implicit_presets(po):
    to = po.topopt
    m = po.Model("topopt_presets")
    for preset in ("ipm_rotor_mmv", "ipm_rotor_bspline", "ribbed_gearbox_3d", "tpms_gyroid_panel"):
        rep = to.define_implicit(m, preset=preset, resolution=16, include_geometry=False)
        assert isinstance(rep["bbox_m"], list) and len(rep["bbox_m"]) == 2
        if rep["dim"] == "2d":
            assert rep["solid_area_m2"] > 0.0
        else:
            assert rep["solid_volume_m3"] > 0.0


def test_check_dfm_wall_thickness_criteria(po):
    to = po.topopt
    m = po.Model("topopt_dfm")

    # Thick ring: wall thickness = 15 mm (r_out - r_in = 30 - 15 mm).
    thick_ring = to.sdf.annulus([0.0, 0.0], 0.015, 0.030)
    thresholds = to.DfmThresholds(min_wall_mm=10.0, check_islands=True, check_trapped_voids=False)
    rep_ok = to.check_dfm(m, geometry=thick_ring, thresholds=thresholds, resolution=48)
    assert rep_ok["passed"] is True
    assert rep_ok["criterion_status"] == "meets_criterion"

    # Keyword override raises min_wall_mm above the 15 mm wall -> violation flagged.
    rep_override = to.check_dfm(m, geometry=thick_ring, thresholds=thresholds, min_wall_mm=22.0, resolution=48)
    assert rep_override["passed"] is False

    # Thin ring: wall thickness = 2 mm against 8 mm threshold -> violation flagged.
    thin_ring = to.sdf.annulus([0.0, 0.0], 0.028, 0.030)
    rep_thin = to.check_dfm(None, geometry=thin_ring, min_wall_mm=8.0, check_trapped_voids=False, resolution=48)
    assert rep_thin["passed"] is False


def test_export_cad_formats(po, tmp_path):
    to = po.topopt
    m = po.Model("topopt_export")
    ann = to.sdf.annulus([0.0, 0.0], 0.010, 0.025)
    sph = to.sdf.sphere([0.0, 0.0, 0.0], 0.020)

    # 1. 2D DXF contour export (inner + outer circle = 2 contours).
    p_dxf = tmp_path / "ring.dxf"
    r_dxf = to.export_cad(m, geometry=ann, format="dxf", output_path=str(p_dxf), resolution=32)
    assert r_dxf["contour_count"] == 2
    assert p_dxf.is_file() and p_dxf.stat().st_size > 0

    # 2. 3D binary STL export: watertight manifold and exact binary STL byte size.
    p_stl = tmp_path / "sphere.stl"
    r_stl = to.export_cad(m, geometry=sph, format="stl_binary", output_path=str(p_stl), resolution=14)
    assert r_stl["watertight_manifold"] is True
    n_tri = int(r_stl["triangle_count"])
    assert n_tri > 100
    assert p_stl.stat().st_size == 84 + 50 * n_tri

    # 3. 3D OPC-ZIP 3MF export with Taubin smoothing.
    p_3mf = tmp_path / "sphere.3mf"
    r_3mf = to.export_cad(
        m,
        geometry=sph,
        format="3mf",
        output_path=str(p_3mf),
        resolution=14,
        taubin_iters=2,
    )
    assert r_3mf["watertight_manifold"] is True
    assert r_3mf["taubin_iters"] == 2
    assert p_3mf.read_bytes()[:4] == b"PK\x03\x04"
    with zipfile.ZipFile(p_3mf, "r") as zf:
        assert any(name.endswith(".model") for name in zf.namelist())

    # 4. 3D binary glTF 2.0 (GLB).
    p_glb = tmp_path / "sphere.glb"
    to.export_cad(m, geometry=sph, format="glb", output_path=str(p_glb), resolution=12)
    assert p_glb.read_bytes()[:4] == b"glTF"

    # 5. 2D profile extruded to SolidCraft B-Rep STEP.
    p_step = tmp_path / "ring_extruded.step"
    r_step = to.export_cad(
        m,
        geometry=ann,
        format="step",
        output_path=str(p_step),
        extrude_thickness_mm=12.0,
        resolution=32,
    )
    assert r_step["representation"] == "solidcraft_brep"
    assert "ISO-10303-21" in p_step.read_text(encoding="utf-8")


def test_run_topopt_bounded_workflow_with_export(po, tmp_path):
    to = po.topopt
    m = po.Model("topopt_workflow")
    p_glb = tmp_path / "bracket_opt.glb"
    rep = to.run_topopt(
        m,
        "structural_stress_am",
        max_iter=4,
        export_path=str(p_glb),
        export_format="glb",
    )
    assert "exported" in rep
    assert rep["exported"]["format"] == "glb"
    assert int(rep["exported"]["triangle_count"]) > 10
    assert p_glb.is_file() and p_glb.read_bytes()[:4] == b"glTF"
