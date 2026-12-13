"""Code-first Implicit Geometry (SDF) and Multi-Physics Topology Optimization DSL for pyomp.

Builds serde-exact JSON DAG dictionaries matching ``omp::geom::implicit::{Implicit2D, Implicit3D,
MultiRegionImplicit2D, MultiRegionImplicit3D}`` (SI meters ``[m]``, radians ``[rad]``, ``phi < 0``
inside solid) and dispatches directly through the OpenMultiPhysics MCP tool layer via
``Session.call(...)`` or ``Model.call(...)``.

Example (Implicit SDF):
    import pyomp as po
    from pyomp import topopt as to

    plate = to.sdf.rounded_box([0.0, 0.0, 0.0], [0.04, 0.02, 0.01], radius=0.002)
    bore = to.sdf.cylinder([0.0, 0.0, -0.02], [0.0, 0.0, 0.02], radius=0.006)
    part = to.sdf.ssub(plate, bore, k=0.001)

    m = po.Model()
    info = to.define_implicit(m, geometry=part)
    dfm = to.check_dfm(m, geometry=part, min_wall_mm=2.0, max_overhang_deg=45.0)
    to.export_cad(m, geometry=part, format="3mf", output_path="part.3mf", taubin_iters=2)

Example (Pairing ``pyomp.cad.CadBuilder`` with ``pyomp.topopt``):
    from pyomp import Model, CadBuilder, Select
    from pyomp import topopt as to

    with CadBuilder() as cad:
        cad.box(80.0, 40.0, 12.0, center=[0, 0, 0], body_name="Bracket")
        cad.hole([0.0, 0.0, 6.0], diameter=10.0)
        cad.fillet(Select.edges_along_axis("z"), radius=3.0)

    m = Model("bracket")
    cad.apply_to(m, assembly_name="BracketAsm")
    dfm = to.check_dfm(m, assembly_id="BracketAsm", min_wall_mm=3.0, max_overhang_deg=45.0)
    to.export_cad(m, preset="ribbed_gearbox_3d", format="step", output_path="gearbox.step")
    to.export_cad(m, preset="ipm_rotor_mmv", format="step", output_path="rotor.step", extrude_thickness_mm=50.0)
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

__all__ = [
    "sdf",
    "DfmThresholds",
    "define_implicit",
    "check_dfm",
    "run_topopt",
    "export_cad",
]

Number = Union[int, float]
Vec2 = Sequence[Number]
Vec3 = Sequence[Number]
SdfDict = Dict[str, Any]

_TPMS_KINDS = {
    "gyroid": "Gyroid",
    "schwarz_p": "SchwarzP",
    "schwarzp": "SchwarzP",
    "primitive": "SchwarzP",
    "diamond": "Diamond",
    "schwarz_d": "Diamond",
    "schwarzd": "Diamond",
    "lidinoid": "Lidinoid",
}

_RBF_KERNELS = {
    "multiquadric": "Multiquadric",
    "gaussian": "Gaussian",
    "thin_plate_spline": "ThinPlateSpline",
    "thinplatespline": "ThinPlateSpline",
    "compact_c2": "CompactC2",
    "compactc2": "CompactC2",
}


def _v2(v: Vec2, name: str) -> List[float]:
    if len(v) != 2:
        raise ValueError(f"{name} must have length 2, got {len(v)}")
    return [float(v[0]), float(v[1])]


def _v3(v: Vec3, name: str) -> List[float]:
    if len(v) != 3:
        raise ValueError(f"{name} must have length 3, got {len(v)}")
    return [float(v[0]), float(v[1]), float(v[2])]


def _as_dict(node: Mapping[str, Any], name: str) -> SdfDict:
    if not isinstance(node, Mapping):
        raise TypeError(f"{name} must be an implicit geometry dict, got {type(node).__name__}")
    return dict(node)


class sdf:
    """Namespace of serde-exact constructors for ``Implicit2D``, ``Implicit3D``, and multi-region stacks.

    All lengths and coordinates are in SI meters ``[m]`` and angles are in radians ``[rad]``.
    Signed distance convention: ``phi(p) < 0`` inside solid, ``phi(p) = 0`` on the boundary,
    ``phi(p) > 0`` outside solid.
    """

    # ------------------------------------------------------------------
    # 2D Primitives & Fields (omp::geom::implicit::Implicit2D)
    # ------------------------------------------------------------------

    @staticmethod
    def circle(center: Vec2, radius: Number) -> SdfDict:
        """2D solid disk centered at ``center`` [m] with ``radius`` [m]."""
        return {"kind": "Circle", "center": _v2(center, "center"), "radius": float(radius)}

    @staticmethod
    def annulus(center: Vec2, inner_radius: Number, outer_radius: Number) -> SdfDict:
        """2D concentric ring ``inner_radius <= ||p - center|| <= outer_radius`` [m]."""
        return {
            "kind": "Annulus",
            "center": _v2(center, "center"),
            "inner_radius": float(inner_radius),
            "outer_radius": float(outer_radius),
        }

    @staticmethod
    def oriented_rect(center: Vec2, half_extents: Vec2, angle_rad: Number = 0.0) -> SdfDict:
        """2D oriented rectangle centered at ``center`` [m] with ``half_extents`` [m] and rotation ``angle_rad`` [rad]."""
        return {
            "kind": "OrientedRect",
            "center": _v2(center, "center"),
            "half_extents": _v2(half_extents, "half_extents"),
            "angle_rad": float(angle_rad),
        }

    @staticmethod
    def rounded_rect(
        center: Vec2,
        half_extents: Vec2,
        radius: Number,
        angle_rad: Number = 0.0,
    ) -> SdfDict:
        """2D oriented rounded rectangle with corner fillet ``radius`` [m]."""
        return {
            "kind": "RoundedRect",
            "center": _v2(center, "center"),
            "half_extents": _v2(half_extents, "half_extents"),
            "radius": float(radius),
            "angle_rad": float(angle_rad),
        }

    @staticmethod
    def capsule(a: Vec2, b: Vec2, radius: Number) -> SdfDict:
        """2D capsule (stadium) swept along segment ``a..b`` [m] with ``radius`` [m]."""
        return {
            "kind": "Capsule",
            "a": _v2(a, "a"),
            "b": _v2(b, "b"),
            "radius": float(radius),
        }

    @staticmethod
    def arc_slot(
        center: Vec2,
        radius: Number,
        half_angle_rad: Number,
        half_width: Number,
        angle_rad: Number = 0.0,
    ) -> SdfDict:
        """2D circular arc slot with centerline ``radius`` [m], angular half-span ``half_angle_rad`` [rad], and ``half_width`` [m]."""
        return {
            "kind": "ArcSlot",
            "center": _v2(center, "center"),
            "radius": float(radius),
            "half_angle_rad": float(half_angle_rad),
            "half_width": float(half_width),
            "angle_rad": float(angle_rad),
        }

    @staticmethod
    def polygon(vertices: Sequence[Vec2]) -> SdfDict:
        """Simple closed 2D polygon defined by ordered vertices [m]."""
        return {"kind": "Polygon", "vertices": [_v2(p, "vertex") for p in vertices]}

    @staticmethod
    def half_plane(point: Vec2, normal: Vec2) -> SdfDict:
        """2D half-plane ``(p - point) · unit(normal) <= 0`` (``normal`` points outward)."""
        return {
            "kind": "HalfPlane",
            "point": _v2(point, "point"),
            "normal": _v2(normal, "normal"),
        }

    @staticmethod
    def bspline_cartesian(x_min: Number, x_max: Number, y_min: Number, y_max: Number) -> SdfDict:
        """Cartesian domain descriptor ``[x_min, x_max] x [y_min, y_max]`` [m] for ``bspline_field_2d``."""
        return {
            "type": "Cartesian",
            "x_min": float(x_min),
            "x_max": float(x_max),
            "y_min": float(y_min),
            "y_max": float(y_max),
        }

    @staticmethod
    def bspline_polar(
        r_min: Number,
        r_max: Number,
        theta_min: Number,
        theta_max: Number,
    ) -> SdfDict:
        """Polar sector domain descriptor ``[r_min, r_max]`` [m] x ``[theta_min, theta_max]`` [rad] for ``bspline_field_2d``."""
        return {
            "type": "Polar",
            "r_min": float(r_min),
            "r_max": float(r_max),
            "theta_min": float(theta_min),
            "theta_max": float(theta_max),
        }

    @staticmethod
    def bspline_field_2d(
        domain: Mapping[str, Any],
        nu: int,
        nv: int,
        coeffs: Sequence[Number],
    ) -> SdfDict:
        """2D uniform tensor-product cubic B-spline level-set field (row-major ``nu * nv`` control weights)."""
        n_u = int(nu)
        n_v = int(nv)
        c_list = [float(c) for c in coeffs]
        if len(c_list) != n_u * n_v:
            raise ValueError(f"bspline_field_2d expects nu*nv={n_u * n_v} coeffs, got {len(c_list)}")
        return {
            "kind": "BSplineField2D",
            "domain": dict(domain),
            "nu": n_u,
            "nv": n_v,
            "coeffs": c_list,
        }

    @staticmethod
    def rbf_field_2d(
        centers: Sequence[Vec2],
        weights: Sequence[Number],
        radius: Number,
        kernel: str = "Multiquadric",
        poly: Sequence[Number] = (0.0, 0.0, 0.0),
    ) -> SdfDict:
        """2D Radial Basis Function level-set field."""
        k_key = kernel.strip().lower().replace("-", "_").replace(" ", "_")
        if k_key not in _RBF_KERNELS:
            raise ValueError(f"unknown RBF kernel '{kernel}'; valid: {sorted(set(_RBF_KERNELS.values()))}")
        return {
            "kind": "RbfField2D",
            "centers": [_v2(c, "center") for c in centers],
            "weights": [float(w) for w in weights],
            "radius": float(radius),
            "kernel": _RBF_KERNELS[k_key],
            "poly": _v3(poly, "poly"),
        }

    @staticmethod
    def density_grid_2d(
        origin: Vec2,
        dx: Number,
        dy: Number,
        nx: int,
        ny: int,
        rho: Sequence[Number],
        iso: Number = 0.5,
    ) -> SdfDict:
        """2D bilinear density grid iso-contour ``iso - rho(p)`` (negative where ``rho > iso``)."""
        return {
            "kind": "DensityGrid2D",
            "origin": _v2(origin, "origin"),
            "dx": float(dx),
            "dy": float(dy),
            "nx": int(nx),
            "ny": int(ny),
            "rho": [float(v) for v in rho],
            "iso": float(iso),
        }

    # ------------------------------------------------------------------
    # 3D Primitives & Lattices (omp::geom::implicit::Implicit3D)
    # ------------------------------------------------------------------

    @staticmethod
    def box(center: Vec3, half_extents: Vec3) -> SdfDict:
        """3D axis-aligned box centered at ``center`` [m] with ``half_extents`` [m]."""
        return {
            "kind": "Box",
            "center": _v3(center, "center"),
            "half_extents": _v3(half_extents, "half_extents"),
        }

    @staticmethod
    def rounded_box(center: Vec3, half_extents: Vec3, radius: Number) -> SdfDict:
        """3D axis-aligned rounded box with edge/corner fillet ``radius`` [m]."""
        return {
            "kind": "RoundedBox",
            "center": _v3(center, "center"),
            "half_extents": _v3(half_extents, "half_extents"),
            "radius": float(radius),
        }

    @staticmethod
    def sphere(center: Vec3, radius: Number) -> SdfDict:
        """3D sphere centered at ``center`` [m] with ``radius`` [m]."""
        return {"kind": "Sphere", "center": _v3(center, "center"), "radius": float(radius)}

    @staticmethod
    def cylinder(a: Vec3, b: Vec3, radius: Number) -> SdfDict:
        """3D capped circular cylinder along segment ``a..b`` [m] with ``radius`` [m]."""
        return {
            "kind": "Cylinder",
            "a": _v3(a, "a"),
            "b": _v3(b, "b"),
            "radius": float(radius),
        }

    @staticmethod
    def capsule_3d(a: Vec3, b: Vec3, radius: Number) -> SdfDict:
        """3D capsule swept along segment ``a..b`` [m] with ``radius`` [m]."""
        return {
            "kind": "Capsule3D",
            "a": _v3(a, "a"),
            "b": _v3(b, "b"),
            "radius": float(radius),
        }

    @staticmethod
    def cone(a: Vec3, b: Vec3, ra: Number, rb: Number) -> SdfDict:
        """3D capped circular frustum/cone along ``a..b`` [m] with end radii ``ra``, ``rb`` [m]."""
        return {
            "kind": "Cone",
            "a": _v3(a, "a"),
            "b": _v3(b, "b"),
            "ra": float(ra),
            "rb": float(rb),
        }

    @staticmethod
    def torus(center: Vec3, axis: Vec3, major_radius: Number, minor_radius: Number) -> SdfDict:
        """3D torus centered at ``center`` [m] with symmetry ``axis``, ``major_radius``, and ``minor_radius`` [m]."""
        return {
            "kind": "Torus",
            "center": _v3(center, "center"),
            "axis": _v3(axis, "axis"),
            "major_radius": float(major_radius),
            "minor_radius": float(minor_radius),
        }

    @staticmethod
    def extrude_z(profile: Mapping[str, Any], z0: Number, z1: Number) -> SdfDict:
        """3D extrusion of an ``Implicit2D`` profile along Z over ``[z0, z1]`` [m]."""
        return {
            "kind": "ExtrudeZ",
            "profile": _as_dict(profile, "profile"),
            "z0": float(z0),
            "z1": float(z1),
        }

    @staticmethod
    def revolve_y(profile: Mapping[str, Any], offset_r: Number = 0.0) -> SdfDict:
        """3D axisymmetric revolution of a 2D ``(r, y)`` profile around the Y axis."""
        return {
            "kind": "RevolveY",
            "profile": _as_dict(profile, "profile"),
            "offset_r": float(offset_r),
        }

    @staticmethod
    def revolve_z(profile: Mapping[str, Any], offset_r: Number = 0.0) -> SdfDict:
        """3D axisymmetric revolution of a 2D ``(r, z)`` profile around the Z axis."""
        return {
            "kind": "RevolveZ",
            "profile": _as_dict(profile, "profile"),
            "offset_r": float(offset_r),
        }

    @staticmethod
    def tpms(
        kind: str = "Gyroid",
        cell_size: Union[Number, Vec3] = (0.02, 0.02, 0.02),
        thickness: Number = 0.002,
        grade_coeffs: Optional[Sequence[Number]] = None,
    ) -> SdfDict:
        """3D sheet-type TPMS lattice (``Gyroid`` | ``SchwarzP`` | ``Diamond`` | ``Lidinoid``).

        Uses Taubin gradient normalization so ``thickness`` [m] is the physical sheet thickness.
        Optional ``grade_coeffs`` grades ``t(p) = thickness + c0*x + c1*y + c2*z + c3*x^2 + c4*y^2 + c5*z^2 + c6*r``.
        """
        t_key = kind.strip().lower().replace("-", "_").replace(" ", "_")
        if t_key not in _TPMS_KINDS:
            raise ValueError(f"unknown TPMS kind '{kind}'; valid: Gyroid, SchwarzP, Diamond, Lidinoid")
        if isinstance(cell_size, (int, float)):
            cs = [float(cell_size), float(cell_size), float(cell_size)]
        else:
            cs = _v3(cell_size, "cell_size")
        out: SdfDict = {
            "kind": "Tpms",
            "tpms_kind": _TPMS_KINDS[t_key],
            "cell_size": cs,
            "thickness": float(thickness),
        }
        if grade_coeffs is not None:
            out["grade_coeffs"] = [float(c) for c in grade_coeffs]
        return out

    @staticmethod
    def density_grid_3d(
        origin: Vec3,
        dx: Number,
        dy: Number,
        dz: Number,
        nx: int,
        ny: int,
        nz: int,
        rho: Sequence[Number],
        iso: Number = 0.5,
    ) -> SdfDict:
        """3D trilinear density grid iso-contour ``iso - rho(p)`` (negative where ``rho > iso``)."""
        return {
            "kind": "DensityGrid3D",
            "origin": _v3(origin, "origin"),
            "dx": float(dx),
            "dy": float(dy),
            "dz": float(dz),
            "nx": int(nx),
            "ny": int(ny),
            "nz": int(nz),
            "rho": [float(v) for v in rho],
            "iso": float(iso),
        }

    # ------------------------------------------------------------------
    # Dimension-Agnostic Booleans & Transforms (identical 2D & 3D serde)
    # ------------------------------------------------------------------

    @staticmethod
    def union(a: Mapping[str, Any], b: Mapping[str, Any]) -> SdfDict:
        """Sharp set union ``min(a, b)`` (2D or 3D)."""
        return {"kind": "Union", "a": _as_dict(a, "a"), "b": _as_dict(b, "b")}

    @staticmethod
    def intersect(a: Mapping[str, Any], b: Mapping[str, Any]) -> SdfDict:
        """Sharp set intersection ``max(a, b)`` (2D or 3D)."""
        return {"kind": "Intersect", "a": _as_dict(a, "a"), "b": _as_dict(b, "b")}

    @staticmethod
    def subtract(a: Mapping[str, Any], b: Mapping[str, Any]) -> SdfDict:
        """Sharp set difference ``a \\ b = max(a, -b)`` (2D or 3D)."""
        return {"kind": "Subtract", "a": _as_dict(a, "a"), "b": _as_dict(b, "b")}

    @staticmethod
    def smin(a: Mapping[str, Any], b: Mapping[str, Any], k: Number) -> SdfDict:
        """C2 cubic polynomial smooth union ``smin_cubic(a, b, k)`` with blend radius ``k`` [m] (2D or 3D)."""
        return {
            "kind": "SmoothUnion",
            "a": _as_dict(a, "a"),
            "b": _as_dict(b, "b"),
            "k": float(k),
        }

    @staticmethod
    def smax(a: Mapping[str, Any], b: Mapping[str, Any], k: Number) -> SdfDict:
        """C2 cubic polynomial smooth intersection ``smax_cubic(a, b, k)`` with blend radius ``k`` [m] (2D or 3D)."""
        return {
            "kind": "SmoothIntersect",
            "a": _as_dict(a, "a"),
            "b": _as_dict(b, "b"),
            "k": float(k),
        }

    @staticmethod
    def ssub(a: Mapping[str, Any], b: Mapping[str, Any], k: Number) -> SdfDict:
        """C2 cubic polynomial smooth difference ``smax_cubic(a, -b, k)`` with blend radius ``k`` [m] (2D or 3D)."""
        return {
            "kind": "SmoothSubtract",
            "a": _as_dict(a, "a"),
            "b": _as_dict(b, "b"),
            "k": float(k),
        }

    @staticmethod
    def smin_all(items: Sequence[Mapping[str, Any]], k: Number) -> SdfDict:
        """C2 cubic polynomial smooth union over a list of shapes with blend radius ``k`` [m] (2D or 3D)."""
        return {
            "kind": "SmoothUnionAll",
            "items": [_as_dict(it, "item") for it in items],
            "k": float(k),
        }

    @staticmethod
    def offset(inner: Mapping[str, Any], d: Number) -> SdfDict:
        """Dilate (``d > 0``) or erode (``d < 0``) an implicit shape by ``d`` [m] (2D or 3D)."""
        return {"kind": "Offset", "inner": _as_dict(inner, "inner"), "d": float(d)}

    @staticmethod
    def shell(inner: Mapping[str, Any], thickness: Number) -> SdfDict:
        """Hollow shell of wall ``thickness`` [m] centered on ``inner = 0`` (2D or 3D)."""
        return {
            "kind": "Shell",
            "inner": _as_dict(inner, "inner"),
            "thickness": float(thickness),
        }

    @staticmethod
    def translate(inner: Mapping[str, Any], offset: Sequence[Number]) -> SdfDict:
        """Rigid translation by ``offset`` [m] (length 2 for 2D, length 3 for 3D)."""
        if len(offset) == 2:
            off = _v2(offset, "offset")
        elif len(offset) == 3:
            off = _v3(offset, "offset")
        else:
            raise ValueError(f"translate offset must have length 2 or 3, got {len(offset)}")
        return {"kind": "Translate", "inner": _as_dict(inner, "inner"), "offset": off}

    @staticmethod
    def rotate(inner: Mapping[str, Any], angle_rad: Number) -> SdfDict:
        """2D counter-clockwise rotation about the origin by ``angle_rad`` [rad]."""
        return {
            "kind": "Rotate",
            "inner": _as_dict(inner, "inner"),
            "angle_rad": float(angle_rad),
        }

    @staticmethod
    def rotate_3d(inner: Mapping[str, Any], euler_rad: Vec3) -> SdfDict:
        """3D rigid rotation by XYZ Euler angles ``euler_rad`` [rad] (``R = Rz * Ry * Rx``)."""
        return {
            "kind": "Rotate",
            "inner": _as_dict(inner, "inner"),
            "euler_rad": _v3(euler_rad, "euler_rad"),
        }

    @staticmethod
    def scale(inner: Mapping[str, Any], factor: Number) -> SdfDict:
        """Uniform positive isotropic scaling by ``factor > 0`` (exact SDF preservation, 2D or 3D)."""
        return {"kind": "Scale", "inner": _as_dict(inner, "inner"), "factor": float(factor)}

    @staticmethod
    def mirror(inner: Mapping[str, Any], normal: Sequence[Number], offset: Number = 0.0) -> SdfDict:
        """Mirror across line/plane ``p · unit(normal) = offset`` (length 2 for 2D, length 3 for 3D)."""
        if len(normal) == 2:
            n = _v2(normal, "normal")
        elif len(normal) == 3:
            n = _v3(normal, "normal")
        else:
            raise ValueError(f"mirror normal must have length 2 or 3, got {len(normal)}")
        return {
            "kind": "Mirror",
            "inner": _as_dict(inner, "inner"),
            "normal": n,
            "offset": float(offset),
        }

    @staticmethod
    def polar_array(inner: Mapping[str, Any], n: int) -> SdfDict:
        """Rotational periodicity repeating ``inner`` ``n`` times around the origin / Z axis (2D or 3D)."""
        return {"kind": "PolarArray", "inner": _as_dict(inner, "inner"), "n": int(n)}

    @staticmethod
    def dihedral_fold(inner: Mapping[str, Any], n_sectors: int) -> SdfDict:
        """Rotational periodicity (``n_sectors``) plus bilateral mirror across the sector d-axis (2D or 3D)."""
        return {
            "kind": "DihedralFold",
            "inner": _as_dict(inner, "inner"),
            "n_sectors": int(n_sectors),
        }

    # ------------------------------------------------------------------
    # Multi-Region Painter's-Order Stacks (MultiRegionImplicit2D / 3D)
    # ------------------------------------------------------------------

    @staticmethod
    def role(kind: str, material: Optional[str] = None) -> SdfDict:
        """Construct a ``DomainRole`` dict (``DesignZone`` | ``PassiveSolid`` | ``PassiveVoid`` | ``FrozenSubdomain`` | ``ActiveMaterial``)."""
        if kind == "ActiveMaterial":
            if not material:
                raise ValueError("ActiveMaterial role requires a non-empty 'material' name")
            return {"role": "ActiveMaterial", "material": str(material)}
        if kind not in ("DesignZone", "PassiveSolid", "PassiveVoid", "FrozenSubdomain"):
            raise ValueError(
                f"unknown DomainRole '{kind}'; valid: DesignZone, PassiveSolid, PassiveVoid, FrozenSubdomain, ActiveMaterial"
            )
        return {"role": kind}

    @staticmethod
    def region(
        id: int,
        name: str,
        role: Union[str, Mapping[str, Any]],
        sdf_node: Mapping[str, Any],
        bbox: Sequence[Sequence[Number]],
        *,
        material: Optional[str] = None,
    ) -> SdfDict:
        """Construct one labeled ``ImplicitRegion2D`` or ``ImplicitRegion3D`` entry."""
        role_dict = sdf.role(role, material=material) if isinstance(role, str) else dict(role)
        if len(bbox) != 2:
            raise ValueError("region bbox must be [min_corner, max_corner]")
        bb = [[float(x) for x in bbox[0]], [float(x) for x in bbox[1]]]
        return {
            "id": int(id),
            "name": str(name),
            "role": role_dict,
            "sdf": _as_dict(sdf_node, "sdf_node"),
            "bbox": bb,
        }

    @staticmethod
    def multi_region(regions: Sequence[Mapping[str, Any]]) -> SdfDict:
        """Wrap an ordered list of ``region(...)`` dicts into a ``MultiRegionImplicit2D`` / ``3D`` stack."""
        return {"regions": [dict(r) for r in regions]}


@dataclass
class DfmThresholds:
    """Optional container for DFM / DfAM thresholds passed to :func:`check_dfm`."""

    min_wall_mm: Optional[float] = None
    max_wall_mm: Optional[float] = None
    min_fillet_radius_mm: Optional[float] = None
    min_clearance_mm: Optional[float] = None
    max_overhang_deg: Optional[float] = None
    build_dir: Optional[Vec3] = None
    baseplate_z_mm: Optional[float] = None
    min_draft_deg: Optional[float] = None
    draw_dir: Optional[Vec3] = None
    draft_two_part_mold: bool = False
    check_islands: bool = True
    check_trapped_voids: bool = True

    def to_args(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "draft_two_part_mold": self.draft_two_part_mold,
            "check_islands": self.check_islands,
            "check_trapped_voids": self.check_trapped_voids,
        }
        if self.min_wall_mm is not None:
            out["min_wall_mm"] = float(self.min_wall_mm)
        if self.max_wall_mm is not None:
            out["max_wall_mm"] = float(self.max_wall_mm)
        if self.min_fillet_radius_mm is not None:
            out["min_fillet_radius_mm"] = float(self.min_fillet_radius_mm)
        if self.min_clearance_mm is not None:
            out["min_clearance_mm"] = float(self.min_clearance_mm)
        if self.max_overhang_deg is not None:
            out["max_overhang_deg"] = float(self.max_overhang_deg)
        if self.build_dir is not None:
            out["build_dir"] = _v3(self.build_dir, "build_dir")
        if self.baseplate_z_mm is not None:
            out["baseplate_z_mm"] = float(self.baseplate_z_mm)
        if self.min_draft_deg is not None:
            out["min_draft_deg"] = float(self.min_draft_deg)
        if self.draw_dir is not None:
            out["draw_dir"] = _v3(self.draw_dir, "draw_dir")
        return out


# ======================================================================
# Session dispatch helpers
# ======================================================================


def _invoke(session: Any, tool: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """Dispatches an MCP tool through a ``pyomp.Model``, ``_native.Session``, or ``None``."""
    clean = {k: v for k, v in args.items() if v is not None}
    if session is None:
        from . import _native

        raw = _native.Session().call(tool, json.dumps(clean))
    elif hasattr(session, "_s"):
        raw = session.call(tool, **clean)
    else:
        raw = session.call(tool, json.dumps(clean))
    return json.loads(raw)


def define_implicit(
    session: Any = None,
    *,
    geometry: Optional[Mapping[str, Any]] = None,
    preset: Optional[str] = None,
    assembly_id: Optional[str] = None,
    params: Optional[Mapping[str, Any]] = None,
    dim: Optional[str] = None,
    bbox: Optional[Sequence[Sequence[Number]]] = None,
    resolution: Optional[int] = None,
    blend_k: Optional[Number] = None,
    include_geometry: bool = True,
) -> Dict[str, Any]:
    """Construct or inspect an implicit 2D/3D SDF, preset, or project CAD assembly via ``define_implicit_geometry``."""
    return _invoke(
        session,
        "define_implicit_geometry",
        {
            "geometry": dict(geometry) if geometry is not None else None,
            "preset": preset,
            "assembly_id": str(assembly_id) if assembly_id is not None else None,
            "params": dict(params) if params is not None else None,
            "dim": dim,
            "bbox": [[float(x) for x in c] for c in bbox] if bbox is not None else None,
            "resolution": int(resolution) if resolution is not None else None,
            "blend_k": float(blend_k) if blend_k is not None else None,
            "include_geometry": bool(include_geometry),
        },
    )


def check_dfm(
    session: Any = None,
    *,
    geometry: Optional[Mapping[str, Any]] = None,
    preset: Optional[str] = None,
    assembly_id: Optional[str] = None,
    params: Optional[Mapping[str, Any]] = None,
    dim: Optional[str] = None,
    bbox: Optional[Sequence[Sequence[Number]]] = None,
    blend_k: Optional[Number] = None,
    thresholds: Optional[DfmThresholds] = None,
    min_wall_mm: Optional[Number] = None,
    max_wall_mm: Optional[Number] = None,
    min_fillet_radius_mm: Optional[Number] = None,
    min_clearance_mm: Optional[Number] = None,
    max_overhang_deg: Optional[Number] = None,
    build_dir: Optional[Vec3] = None,
    baseplate_z_mm: Optional[Number] = None,
    min_draft_deg: Optional[Number] = None,
    draw_dir: Optional[Vec3] = None,
    draft_two_part_mold: Optional[bool] = None,
    check_islands: Optional[bool] = None,
    check_trapped_voids: Optional[bool] = None,
    resolution: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate continuous sub-millisecond DFM / DfAM checks on an SDF, preset, or CAD assembly via ``check_implicit_dfm``."""
    args: Dict[str, Any] = {
        "geometry": dict(geometry) if geometry is not None else None,
        "preset": preset,
        "assembly_id": str(assembly_id) if assembly_id is not None else None,
        "params": dict(params) if params is not None else None,
        "dim": dim,
        "bbox": [[float(x) for x in c] for c in bbox] if bbox is not None else None,
        "blend_k": float(blend_k) if blend_k is not None else None,
        "resolution": int(resolution) if resolution is not None else None,
    }
    if thresholds is not None:
        args.update(thresholds.to_args())
    if min_wall_mm is not None:
        args["min_wall_mm"] = float(min_wall_mm)
    if max_wall_mm is not None:
        args["max_wall_mm"] = float(max_wall_mm)
    if min_fillet_radius_mm is not None:
        args["min_fillet_radius_mm"] = float(min_fillet_radius_mm)
    if min_clearance_mm is not None:
        args["min_clearance_mm"] = float(min_clearance_mm)
    if max_overhang_deg is not None:
        args["max_overhang_deg"] = float(max_overhang_deg)
    if build_dir is not None:
        args["build_dir"] = _v3(build_dir, "build_dir")
    if baseplate_z_mm is not None:
        args["baseplate_z_mm"] = float(baseplate_z_mm)
    if min_draft_deg is not None:
        args["min_draft_deg"] = float(min_draft_deg)
    if draw_dir is not None:
        args["draw_dir"] = _v3(draw_dir, "draw_dir")
    if draft_two_part_mold is not None:
        args["draft_two_part_mold"] = bool(draft_two_part_mold)
    if check_islands is not None:
        args["check_islands"] = bool(check_islands)
    if check_trapped_voids is not None:
        args["check_trapped_voids"] = bool(check_trapped_voids)
    return _invoke(session, "check_implicit_dfm", args)


def run_topopt(
    session: Any,
    workflow: str,
    *,
    max_evals: Optional[int] = None,
    max_iter: Optional[int] = None,
    vol_frac: Optional[Number] = None,
    sigma_allow_mpa: Optional[Number] = None,
    min_bridge_mm: Optional[Number] = None,
    pm_temp_c: Optional[Number] = None,
    search_method: Optional[str] = None,
    run_uq: bool = False,
    seed: Optional[int] = None,
    mode: Optional[str] = None,
    export_path: Optional[str] = None,
    export_format: Optional[str] = None,
) -> Dict[str, Any]:
    """Run a bounded headless multi-physics topology optimization workflow via ``run_topopt_workflow``.

    Pass ``export_path`` (and optional ``export_format`` in ``step | stl_binary | 3mf | glb | obj | dxf | svg``)
    to export the winning candidate's geometry directly in one shot.
    """
    return _invoke(
        session,
        "run_topopt_workflow",
        {
            "workflow": str(workflow),
            "max_evals": int(max_evals) if max_evals is not None else None,
            "max_iter": int(max_iter) if max_iter is not None else None,
            "vol_frac": float(vol_frac) if vol_frac is not None else None,
            "sigma_allow_mpa": float(sigma_allow_mpa) if sigma_allow_mpa is not None else None,
            "min_bridge_mm": float(min_bridge_mm) if min_bridge_mm is not None else None,
            "pm_temp_c": float(pm_temp_c) if pm_temp_c is not None else None,
            "search_method": search_method,
            "run_uq": bool(run_uq),
            "seed": int(seed) if seed is not None else None,
            "mode": mode,
            "export_path": str(export_path) if export_path is not None else None,
            "export_format": str(export_format) if export_format is not None else None,
        },
    )


def export_cad(
    session: Any,
    *,
    format: str,
    output_path: str,
    geometry: Optional[Mapping[str, Any]] = None,
    preset: Optional[str] = None,
    assembly_id: Optional[str] = None,
    params: Optional[Mapping[str, Any]] = None,
    dim: Optional[str] = None,
    bbox: Optional[Sequence[Sequence[Number]]] = None,
    blend_k: Optional[Number] = None,
    resolution: Optional[int] = None,
    project_iters: Optional[int] = None,
    extrude_thickness_mm: Optional[Number] = None,
    taubin_iters: Optional[int] = None,
    unit: Optional[str] = None,
    layer_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Export an implicit 2D/3D geometry, preset, or project CAD assembly via ``export_implicit_cad``.

    Supported formats: ``dxf``, ``svg``, ``stl_binary``, ``stl_ascii``, ``3mf`` (valid OPC-ZIP archive),
    ``3mf_xml`` (raw 3MF model XML), ``obj``, ``glb``, ``step`` (SolidCraft AP214/AP242 B-Rep for 2D
    extruded profiles and ``ribbed_gearbox_3d``), and ``vtu``. 2D profiles automatically extrude along
    ``+Z`` by ``extrude_thickness_mm`` (default ``10.0`` mm) when exported to 3D mesh or STEP formats.
    """
    return _invoke(
        session,
        "export_implicit_cad",
        {
            "geometry": dict(geometry) if geometry is not None else None,
            "preset": preset,
            "assembly_id": str(assembly_id) if assembly_id is not None else None,
            "params": dict(params) if params is not None else None,
            "dim": dim,
            "bbox": [[float(x) for x in c] for c in bbox] if bbox is not None else None,
            "blend_k": float(blend_k) if blend_k is not None else None,
            "format": str(format),
            "output_path": str(output_path),
            "resolution": int(resolution) if resolution is not None else None,
            "project_iters": int(project_iters) if project_iters is not None else None,
            "extrude_thickness_mm": (
                float(extrude_thickness_mm) if extrude_thickness_mm is not None else None
            ),
            "taubin_iters": int(taubin_iters) if taubin_iters is not None else None,
            "unit": unit,
            "layer_name": layer_name,
        },
    )
