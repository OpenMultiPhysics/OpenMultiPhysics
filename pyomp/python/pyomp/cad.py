"""Code-first parametric B-rep CAD builder for OpenMultiPhysics (`cad_brep_batch`).

Builds declarative, JSON-serializable SolidCraft command batches with semantic
topological selectors (`Select`), parametric expressions, structured `repeat`
loops, and geometric assertions (`volume_m3`, `body_count`, `bbox_size_m`).

Zero external runtime dependencies: pure Python standard library with optional
NumPy scalar/array coercion via duck typing (`float()`, `.item()`, `.tolist()`).

Example
-------
    from pyomp import Model, CadBuilder, Select

    with CadBuilder() as cad:
        cad.var("W", 100.0).var("H", 50.0).var("T", 10.0)
        cad.param("W", "100 mm").param("H", "50 mm").param("T", "10 mm")
        cad.box("W", "H", "T", center=[0, 0, 0], body_name="Plate")
        with cad.repeat("x", [-30.0, 0.0, 30.0]):
            cad.hole(["${x}", 0.0, "T / 2"], diameter=6.0)
        cad.fillet(Select.edges_along_axis("z"), radius=3.0)
        cad.assert_body_count(1)
        cad.assert_bbox([0.1, 0.05, 0.01], abs_tol=1e-3)

    model = Model("bracket")
    report = cad.apply_to(model, assembly_name="Bracket")
"""
from __future__ import annotations

import copy
import json
import math
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

__all__ = [
    "Select",
    "SketchBuilder",
    "CadBuilder",
    "expand_batch",
    "measure",
    "topology",
    "help",
    "convert_to_model",
]

Number = Union[int, float]
Scalar = Union[int, float, str]
Vec2 = Sequence[Scalar]
Vec3 = Sequence[Scalar]
SelectorDict = Dict[str, Any]

_AXIS_VECTORS: Dict[str, Tuple[float, float, float]] = {
    "x": (1.0, 0.0, 0.0),
    "y": (0.0, 1.0, 0.0),
    "z": (0.0, 0.0, 1.0),
}

_BOOLEAN_ALIASES: Dict[str, str] = {
    "join": "join",
    "union": "join",
    "add": "join",
    "fuse": "join",
    "cut": "cut",
    "subtract": "cut",
    "difference": "cut",
    "intersect": "intersect",
    "common": "intersect",
}

_TEMPLATE_RE = re.compile(r"(?:\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\})")


def _is_selector(value: Any) -> bool:
    return isinstance(value, Mapping) and "$select" in value


def _coerce_float(value: Any, name: str = "value") -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be numeric, got bool")
    if isinstance(value, (int, float)):
        f = float(value)
    elif hasattr(value, "item") and callable(value.item):
        item = value.item()
        if isinstance(item, bool):
            raise TypeError(f"{name} must be numeric, got bool")
        f = float(item)
    else:
        f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return f


def _coerce_int(value: Any, name: str = "value") -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got bool")
    if isinstance(value, int):
        return value
    if hasattr(value, "item") and callable(value.item):
        item = value.item()
        if isinstance(item, bool) or not isinstance(item, int):
            raise TypeError(f"{name} must be an integer, got {type(item).__name__}")
        return int(item)
    raise TypeError(f"{name} must be an integer, got {type(value).__name__}")


def _coerce_scalar(value: Any, name: str = "value") -> Union[float, str]:
    if isinstance(value, str):
        return value
    return _coerce_float(value, name=name)


def _coerce_float_vec(value: Any, length: int, name: str) -> List[float]:
    if isinstance(value, (str, bytes, Mapping)):
        raise TypeError(f"{name} must be a sequence of {length} numbers")
    items = list(value)
    if len(items) != length:
        raise ValueError(f"{name} must have {length} elements, got {len(items)}")
    return [_coerce_float(x, name=f"{name}[{i}]") for i, x in enumerate(items)]


def _coerce_scalar_vec(value: Any, length: int, name: str) -> List[Union[float, str]]:
    if isinstance(value, (str, bytes, Mapping)):
        raise TypeError(f"{name} must be a sequence of {length} scalars/expressions")
    items = list(value)
    if len(items) != length:
        raise ValueError(f"{name} must have {length} elements, got {len(items)}")
    return [_coerce_scalar(x, name=f"{name}[{i}]") for i, x in enumerate(items)]


def _normalize(value: Any) -> Any:
    """Recursively converts Python / NumPy-like values into JSON-serializable primitives."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float in CAD batch: {value!r}")
        return value
    if isinstance(value, Mapping):
        return {str(k): _normalize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize(v) for v in value]
    if hasattr(value, "tolist") and callable(value.tolist):
        return _normalize(value.tolist())
    if hasattr(value, "item") and callable(value.item):
        return _normalize(value.item())
    if isinstance(value, Iterable) and not isinstance(value, (bytes, bytearray)):
        return [_normalize(v) for v in value]
    return _coerce_float(value)


def _merge_extra(params: Dict[str, Any], extra: Mapping[str, Any]) -> Dict[str, Any]:
    for key, val in extra.items():
        if val is not None:
            params[str(key)] = _normalize(val)
    return params


def _normalize_edges(edges: Any) -> Any:
    if _is_selector(edges):
        return _normalize(edges)
    if isinstance(edges, Mapping):
        return [_normalize(edges)]
    if isinstance(edges, (str, bytes)):
        raise TypeError("edges must be a Select.* selector, point [x, y, z], or sequence of edge picks")
    items = list(edges)
    if len(items) == 3 and all(not isinstance(x, (list, tuple, Mapping)) for x in items):
        return [_coerce_scalar_vec(items, 3, "edges")]
    out: List[Any] = []
    for item in items:
        if _is_selector(item) or isinstance(item, Mapping):
            out.append(_normalize(item))
        else:
            out.append(_coerce_scalar_vec(item, 3, "edge"))
    return out


class Select:
    """Semantic topological selectors serialized as `{"$select": {"kind": ..., ...}}`.

    Selectors resolve against live SolidCraft B-rep topology during batch execution,
    avoiding brittle hardcoded face/edge indices across parametric rebuilds.
    """

    @staticmethod
    def top_face(body: Optional[str] = None) -> SelectorDict:
        """Selects the highest planar/bounding face along `+Z`."""
        inner: Dict[str, Any] = {"kind": "top_face"}
        if body is not None:
            inner["body"] = str(body)
        return {"$select": inner}

    @staticmethod
    def bottom_face(body: Optional[str] = None) -> SelectorDict:
        """Selects the lowest planar/bounding face along `-Z`."""
        inner: Dict[str, Any] = {"kind": "bottom_face"}
        if body is not None:
            inner["body"] = str(body)
        return {"$select": inner}

    @staticmethod
    def largest_planar_face(body: Optional[str] = None) -> SelectorDict:
        """Selects the planar face with the largest surface area."""
        inner: Dict[str, Any] = {"kind": "largest_planar_face"}
        if body is not None:
            inner["body"] = str(body)
        return {"$select": inner}

    @staticmethod
    def coplanar_with(
        point: Sequence[Number],
        normal: Sequence[Number],
        tol_m: float = 1e-4,
        body: Optional[str] = None,
    ) -> SelectorDict:
        """Selects planar faces coplanar with the plane `(point, normal)` within `tol_m` [m]."""
        tol = _coerce_float(tol_m, name="tol_m")
        if tol <= 0.0:
            raise ValueError(f"tol_m must be positive, got {tol}")
        inner: Dict[str, Any] = {
            "kind": "coplanar_with",
            "point": _coerce_float_vec(point, 3, "point"),
            "normal": _coerce_float_vec(normal, 3, "normal"),
            "tol_m": tol,
        }
        if body is not None:
            inner["body"] = str(body)
        return {"$select": inner}

    @staticmethod
    def cylindrical_faces(
        r_min_m: Optional[float] = None,
        r_max_m: Optional[float] = None,
        body: Optional[str] = None,
    ) -> SelectorDict:
        """Selects cylindrical faces, optionally filtered by radius bounds `[r_min_m, r_max_m]` [m]."""
        inner: Dict[str, Any] = {"kind": "cylindrical_faces"}
        r_min = _coerce_float(r_min_m, name="r_min_m") if r_min_m is not None else None
        r_max = _coerce_float(r_max_m, name="r_max_m") if r_max_m is not None else None
        if r_min is not None and r_min < 0.0:
            raise ValueError(f"r_min_m must be non-negative, got {r_min}")
        if r_max is not None and r_max < 0.0:
            raise ValueError(f"r_max_m must be non-negative, got {r_max}")
        if r_min is not None and r_max is not None and r_min > r_max:
            raise ValueError(f"r_min_m ({r_min}) cannot exceed r_max_m ({r_max})")
        if r_min is not None:
            inner["r_min_m"] = r_min
        if r_max is not None:
            inner["r_max_m"] = r_max
        if body is not None:
            inner["body"] = str(body)
        return {"$select": inner}

    @staticmethod
    def edges_along_axis(
        axis: Union[str, Sequence[Number]] = "z",
        body: Optional[str] = None,
    ) -> SelectorDict:
        """Selects linear edges parallel to `axis` (`'x'`, `'y'`, `'z'`, or 3-vector)."""
        inner: Dict[str, Any] = {"kind": "edges_along_axis"}
        if isinstance(axis, str):
            ax = axis.strip().lower()
            if ax not in _AXIS_VECTORS:
                raise ValueError(f"axis must be 'x', 'y', 'z', or a 3-vector, got {axis!r}")
            inner["axis"] = ax
        else:
            inner["axis"] = _coerce_float_vec(axis, 3, "axis")
        if body is not None:
            inner["body"] = str(body)
        return {"$select": inner}

    @staticmethod
    def nearest_face(point: Sequence[Number], body: Optional[str] = None) -> SelectorDict:
        """Selects the face nearest to `point` (`[x, y, z]` in SI metres or batch coordinates)."""
        inner: Dict[str, Any] = {
            "kind": "nearest_face",
            "point": _coerce_float_vec(point, 3, "point"),
        }
        if body is not None:
            inner["body"] = str(body)
        return {"$select": inner}

    @staticmethod
    def nearest_edge(point: Sequence[Number], body: Optional[str] = None) -> SelectorDict:
        """Selects the edge nearest to `point` (`[x, y, z]` in SI metres or batch coordinates)."""
        inner: Dict[str, Any] = {
            "kind": "nearest_edge",
            "point": _coerce_float_vec(point, 3, "point"),
        }
        if body is not None:
            inner["body"] = str(body)
        return {"$select": inner}


class _RepeatContext:
    """Context manager pushing a `{"repeat": {"var": ..., "values": ...}, "steps": [...]}` block."""

    def __init__(self, builder: "CadBuilder", var: str, values: List[Any]) -> None:
        self._builder = builder
        self._block: Dict[str, Any] = {
            "repeat": {"var": var, "values": values},
            "steps": [],
        }

    def __enter__(self) -> "CadBuilder":
        self._builder._current_steps().append(self._block)
        self._builder._step_stack.append(self._block["steps"])
        return self._builder

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self._builder._step_stack.pop()
        return False


class SketchBuilder:
    """Context-managed 2D sketch builder emitting `sketch.create` ... `sketch.finish`."""

    def __init__(self, builder: "CadBuilder", create_params: Dict[str, Any]) -> None:
        self._builder = builder
        self._create_params = create_params
        self._started = False
        self._finished = False

    def _ensure_started(self) -> None:
        if not self._started:
            self._builder._append_cmd("sketch.create", self._create_params)
            self._started = True

    def __enter__(self) -> "SketchBuilder":
        self._ensure_started()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if exc_type is None and not self._finished:
            self.finish()
        return False

    def rect(
        self,
        p0: Vec2,
        p1: Vec2,
        *,
        construction: Optional[bool] = None,
        equal: Optional[bool] = None,
        **extra: Any,
    ) -> "SketchBuilder":
        """Adds a 2-point rectangle (`sketch.rectangle.two_point`) between `p0` and `p1`."""
        self._ensure_started()
        params: Dict[str, Any] = {
            "p0": _coerce_scalar_vec(p0, 2, "p0"),
            "p1": _coerce_scalar_vec(p1, 2, "p1"),
        }
        if construction is not None:
            params["construction"] = bool(construction)
        if equal is not None:
            params["equal"] = bool(equal)
        _merge_extra(params, extra)
        self._builder._append_cmd("sketch.rectangle.two_point", params)
        return self

    def center_rect(
        self,
        center: Vec2,
        corner: Vec2,
        *,
        construction: Optional[bool] = None,
        equal: Optional[bool] = None,
        **extra: Any,
    ) -> "SketchBuilder":
        """Adds a center-to-corner rectangle (`sketch.rectangle.center`)."""
        self._ensure_started()
        params: Dict[str, Any] = {
            "center": _coerce_scalar_vec(center, 2, "center"),
            "corner": _coerce_scalar_vec(corner, 2, "corner"),
        }
        if construction is not None:
            params["construction"] = bool(construction)
        if equal is not None:
            params["equal"] = bool(equal)
        _merge_extra(params, extra)
        self._builder._append_cmd("sketch.rectangle.center", params)
        return self

    def rounded_rect(
        self,
        p0: Vec2,
        p1: Vec2,
        radius: Scalar,
        *,
        construction: Optional[bool] = None,
        equal: Optional[bool] = None,
        **extra: Any,
    ) -> "SketchBuilder":
        """Adds a 2-point rounded rectangle (`sketch.rectangle.rounded`)."""
        self._ensure_started()
        params: Dict[str, Any] = {
            "p0": _coerce_scalar_vec(p0, 2, "p0"),
            "p1": _coerce_scalar_vec(p1, 2, "p1"),
            "radius": _coerce_scalar(radius, name="radius"),
        }
        if construction is not None:
            params["construction"] = bool(construction)
        if equal is not None:
            params["equal"] = bool(equal)
        _merge_extra(params, extra)
        self._builder._append_cmd("sketch.rectangle.rounded", params)
        return self

    def circle(
        self,
        center: Vec2,
        radius: Optional[Scalar] = None,
        *,
        diameter: Optional[Scalar] = None,
        construction: Optional[bool] = None,
        **extra: Any,
    ) -> "SketchBuilder":
        """Adds a center-radius or center-diameter circle (`sketch.circle.center`)."""
        self._ensure_started()
        if (radius is None) == (diameter is None):
            raise ValueError("circle() requires exactly one of radius or diameter")
        params: Dict[str, Any] = {
            "center": _coerce_scalar_vec(center, 2, "center"),
        }
        if radius is not None:
            params["radius"] = _coerce_scalar(radius, name="radius")
        if diameter is not None:
            params["diameter"] = _coerce_scalar(diameter, name="diameter")
        if construction is not None:
            params["construction"] = bool(construction)
        _merge_extra(params, extra)
        self._builder._append_cmd("sketch.circle.center", params)
        return self

    def line(
        self,
        points: Sequence[Union[Vec2, str]],
        *,
        closed: Optional[bool] = None,
        construction: Optional[bool] = None,
        ids: Optional[Sequence[str]] = None,
        infer: Optional[bool] = None,
        **extra: Any,
    ) -> "SketchBuilder":
        """Adds a line or polyline chain (`sketch.line`)."""
        self._ensure_started()
        pts: List[Any] = []
        for idx, pt in enumerate(points):
            if isinstance(pt, (str, Mapping)):
                pts.append(_normalize(pt))
            else:
                pts.append(_coerce_scalar_vec(pt, 2, f"points[{idx}]"))
        if len(pts) < 2:
            raise ValueError("line() requires at least 2 points")
        params: Dict[str, Any] = {"points": pts}
        if closed is not None:
            params["closed"] = bool(closed)
        if construction is not None:
            params["construction"] = bool(construction)
        if ids is not None:
            params["ids"] = [str(x) for x in ids]
        if infer is not None:
            params["infer"] = bool(infer)
        _merge_extra(params, extra)
        self._builder._append_cmd("sketch.line", params)
        return self

    def arc(
        self,
        start: Union[Vec2, str],
        end: Union[Vec2, str],
        through: Union[Vec2, str],
        *,
        construction: Optional[bool] = None,
        **extra: Any,
    ) -> "SketchBuilder":
        """Adds a 3-point arc (`sketch.arc.three_point`)."""
        self._ensure_started()
        params: Dict[str, Any] = {
            "start": start if isinstance(start, str) else _coerce_scalar_vec(start, 2, "start"),
            "end": end if isinstance(end, str) else _coerce_scalar_vec(end, 2, "end"),
            "through": through if isinstance(through, str) else _coerce_scalar_vec(through, 2, "through"),
        }
        if construction is not None:
            params["construction"] = bool(construction)
        _merge_extra(params, extra)
        self._builder._append_cmd("sketch.arc.three_point", params)
        return self

    def polygon(
        self,
        center: Vec2,
        radius: Scalar,
        sides: int,
        *,
        construction: Optional[bool] = None,
        **extra: Any,
    ) -> "SketchBuilder":
        """Adds a regular inscribed polygon (`sketch.polygon.inscribed`)."""
        self._ensure_started()
        n = _coerce_int(sides, name="sides")
        if n < 3:
            raise ValueError(f"polygon() requires at least 3 sides, got {n}")
        params: Dict[str, Any] = {
            "center": _coerce_scalar_vec(center, 2, "center"),
            "radius": _coerce_scalar(radius, name="radius"),
            "sides": n,
        }
        if construction is not None:
            params["construction"] = bool(construction)
        _merge_extra(params, extra)
        self._builder._append_cmd("sketch.polygon.inscribed", params)
        return self

    def dimension(
        self,
        entities: Sequence[str],
        dim_type: str,
        value: Scalar,
        **extra: Any,
    ) -> "SketchBuilder":
        """Adds a driving sketch dimension (`sketch.dimension`)."""
        self._ensure_started()
        params: Dict[str, Any] = {
            "entities": [str(e) for e in entities],
            "type": str(dim_type),
            "value": _coerce_scalar(value, name="value"),
        }
        _merge_extra(params, extra)
        self._builder._append_cmd("sketch.dimension", params)
        return self

    def cmd(
        self,
        command_id: str,
        params: Optional[Mapping[str, Any]] = None,
        **kw: Any,
    ) -> "SketchBuilder":
        """Appends an arbitrary sketch command inside this sketch context."""
        self._ensure_started()
        self._builder.cmd(command_id, params=params, **kw)
        return self

    def finish(self, **extra: Any) -> "CadBuilder":
        """Explicitly closes the sketch (`sketch.finish`)."""
        self._ensure_started()
        if not self._finished:
            params: Dict[str, Any] = {}
            _merge_extra(params, extra)
            self._builder._append_cmd("sketch.finish", params)
            self._finished = True
        return self._builder


class CadBuilder:
    """Fluent and context-managed builder for native SolidCraft `cad_brep_batch` programs.

    Dimensions default to SolidCraft's internal millimetres (`mm`) unless an explicit
    unit expression (e.g. `"100 mm"`, `"0.1 m"`) is supplied; geometric assertions use
    SI metres (`volume_m3`, `bbox_size_m`).
    """

    def __init__(self, *, rollback_on_error: bool = True) -> None:
        self._vars: Dict[str, Any] = {}
        self._steps: List[Dict[str, Any]] = []
        self._assertions: List[Dict[str, Any]] = []
        self._rollback_on_error: bool = bool(rollback_on_error)
        self._step_stack: List[List[Dict[str, Any]]] = [self._steps]

    def __enter__(self) -> "CadBuilder":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False

    def _current_steps(self) -> List[Dict[str, Any]]:
        return self._step_stack[-1]

    def _append_cmd(self, command_id: str, params: Dict[str, Any]) -> None:
        cmd_id = str(command_id).strip()
        if not cmd_id:
            raise ValueError("command_id must be non-empty")
        self._current_steps().append({"cmd": cmd_id, "params": params})

    # ---- Variables & Parameters -----------------------------------------------------------------

    def var(self, name: str, value: Any) -> "CadBuilder":
        """Defines a batch-level variable stored in the top-level `vars` map."""
        key = str(name).strip()
        if not key:
            raise ValueError("variable name must be non-empty")
        self._vars[key] = _normalize(value)
        return self

    def param(
        self,
        name: str,
        expr: Scalar,
        unit: str = "mm",
        comment: str = "",
    ) -> "CadBuilder":
        """Defines or updates a SolidCraft parametric design variable (`parameters.change`)."""
        key = str(name).strip()
        if not key:
            raise ValueError("parameter name must be non-empty")
        params: Dict[str, Any] = {
            "name": key,
            "expression": _coerce_scalar(expr, name="expr"),
        }
        if unit:
            params["unit"] = str(unit)
        if comment:
            params["comment"] = str(comment)
        self._append_cmd("parameters.change", params)
        return self

    # ---- 3D Solid Primitives & Features ---------------------------------------------------------

    def box(
        self,
        length: Scalar,
        width: Scalar,
        height: Scalar,
        *,
        center: Optional[Vec3] = None,
        corner: Optional[Vec3] = None,
        operation: str = "new",
        body_name: Optional[str] = None,
        name: Optional[str] = None,
        targets: Optional[Sequence[str]] = None,
        **extra: Any,
    ) -> "CadBuilder":
        """Creates a rectangular solid (`solid.box`) with X=`length`, Y=`width`, Z=`height`."""
        if center is not None and corner is not None:
            raise ValueError("box() accepts either center or corner, not both")
        params: Dict[str, Any] = {
            "length": _coerce_scalar(length, name="length"),
            "width": _coerce_scalar(width, name="width"),
            "height": _coerce_scalar(height, name="height"),
            "operation": str(operation),
        }
        if center is not None:
            params["center"] = _coerce_scalar_vec(center, 3, "center")
        if corner is not None:
            params["corner"] = _coerce_scalar_vec(corner, 3, "corner")
        if body_name is not None:
            params["body_name"] = str(body_name)
        if name is not None:
            params["name"] = str(name)
        if targets is not None:
            params["targets"] = [str(t) for t in targets]
        _merge_extra(params, extra)
        self._append_cmd("solid.box", params)
        return self

    def cylinder(
        self,
        radius: Optional[Scalar] = None,
        height: Optional[Scalar] = None,
        *,
        diameter: Optional[Scalar] = None,
        base: Optional[Vec3] = None,
        center: Optional[Vec3] = None,
        axis: Optional[Union[str, Sequence[Number]]] = None,
        operation: str = "new",
        body_name: Optional[str] = None,
        name: Optional[str] = None,
        targets: Optional[Sequence[str]] = None,
        **extra: Any,
    ) -> "CadBuilder":
        """Creates a circular cylinder (`solid.cylinder`).

        Provide `base` (center of bottom cap) or numeric `center` (converted to `base`
        along `axis`, defaulting to `+Z`).
        """
        if (radius is None) == (diameter is None):
            raise ValueError("cylinder() requires exactly one of radius or diameter")
        if height is None:
            raise ValueError("cylinder() requires height")
        if base is not None and center is not None:
            raise ValueError("cylinder() accepts either base or center, not both")

        h_val = _coerce_scalar(height, name="height")
        params: Dict[str, Any] = {"height": h_val, "operation": str(operation)}
        if radius is not None:
            params["radius"] = _coerce_scalar(radius, name="radius")
        if diameter is not None:
            params["diameter"] = _coerce_scalar(diameter, name="diameter")

        axis_vec: Tuple[float, float, float] = (0.0, 0.0, 1.0)
        if axis is not None:
            if isinstance(axis, str):
                ax = axis.strip().upper()
                if ax not in ("X", "Y", "Z"):
                    raise ValueError(f"axis must be 'X', 'Y', 'Z', or a 3-vector, got {axis!r}")
                params["axis"] = ax
                axis_vec = _AXIS_VECTORS[ax.lower()]
            else:
                v = _coerce_float_vec(axis, 3, "axis")
                norm = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
                if norm <= 0.0:
                    raise ValueError("cylinder() axis vector must be non-zero")
                params["axis"] = v
                axis_vec = (v[0] / norm, v[1] / norm, v[2] / norm)

        if base is not None:
            params["base"] = _coerce_scalar_vec(base, 3, "base")
        elif center is not None:
            if isinstance(h_val, str):
                raise ValueError("cylinder() with expression height requires base= instead of center=")
            c = _coerce_float_vec(center, 3, "center")
            half_h = 0.5 * h_val
            params["base"] = [
                c[0] - half_h * axis_vec[0],
                c[1] - half_h * axis_vec[1],
                c[2] - half_h * axis_vec[2],
            ]

        if body_name is not None:
            params["body_name"] = str(body_name)
        if name is not None:
            params["name"] = str(name)
        if targets is not None:
            params["targets"] = [str(t) for t in targets]
        _merge_extra(params, extra)
        self._append_cmd("solid.cylinder", params)
        return self

    def sphere(
        self,
        radius: Optional[Scalar] = None,
        *,
        diameter: Optional[Scalar] = None,
        center: Optional[Vec3] = None,
        operation: str = "new",
        body_name: Optional[str] = None,
        name: Optional[str] = None,
        targets: Optional[Sequence[str]] = None,
        **extra: Any,
    ) -> "CadBuilder":
        """Creates a sphere (`solid.sphere`)."""
        if (radius is None) == (diameter is None):
            raise ValueError("sphere() requires exactly one of radius or diameter")
        params: Dict[str, Any] = {"operation": str(operation)}
        if radius is not None:
            params["radius"] = _coerce_scalar(radius, name="radius")
        if diameter is not None:
            params["diameter"] = _coerce_scalar(diameter, name="diameter")
        if center is not None:
            params["center"] = _coerce_scalar_vec(center, 3, "center")
        if body_name is not None:
            params["body_name"] = str(body_name)
        if name is not None:
            params["name"] = str(name)
        if targets is not None:
            params["targets"] = [str(t) for t in targets]
        _merge_extra(params, extra)
        self._append_cmd("solid.sphere", params)
        return self

    def hole(
        self,
        position: Union[Vec3, SelectorDict],
        diameter: Optional[Scalar] = None,
        *,
        depth: Optional[Scalar] = None,
        direction: Optional[Vec3] = None,
        thread: Optional[str] = None,
        clearance: Optional[str] = None,
        hole_type: Optional[str] = None,
        cb_diameter: Optional[Scalar] = None,
        cb_depth: Optional[Scalar] = None,
        cs_diameter: Optional[Scalar] = None,
        cs_angle: Optional[Scalar] = None,
        to: Optional[Union[Vec3, SelectorDict]] = None,
        targets: Optional[Sequence[str]] = None,
        name: Optional[str] = None,
        **extra: Any,
    ) -> "CadBuilder":
        """Drills a simple, counterbored, countersunk, or tapped hole (`solid.hole`)."""
        if diameter is None and thread is None and clearance is None:
            raise ValueError("hole() requires diameter, thread, or clearance")
        params: Dict[str, Any] = {
            "position": _normalize(position) if _is_selector(position) else _coerce_scalar_vec(position, 3, "position"),
        }
        if diameter is not None:
            params["diameter"] = _coerce_scalar(diameter, name="diameter")
        if thread is not None:
            params["thread"] = str(thread)
        if clearance is not None:
            params["clearance"] = str(clearance)
        if depth is not None:
            params["depth"] = _coerce_scalar(depth, name="depth")
        if direction is not None:
            params["direction"] = _coerce_scalar_vec(direction, 3, "direction")
        if hole_type is not None:
            params["type"] = str(hole_type)
        if cb_diameter is not None:
            params["cb_diameter"] = _coerce_scalar(cb_diameter, name="cb_diameter")
        if cb_depth is not None:
            params["cb_depth"] = _coerce_scalar(cb_depth, name="cb_depth")
        if cs_diameter is not None:
            params["cs_diameter"] = _coerce_scalar(cs_diameter, name="cs_diameter")
        if cs_angle is not None:
            params["cs_angle"] = _coerce_scalar(cs_angle, name="cs_angle")
        if to is not None:
            params["to"] = _normalize(to) if _is_selector(to) else _coerce_scalar_vec(to, 3, "to")
        if targets is not None:
            params["targets"] = [str(t) for t in targets]
        if name is not None:
            params["name"] = str(name)
        _merge_extra(params, extra)
        self._append_cmd("solid.hole", params)
        return self

    def extrude(
        self,
        distance: Optional[Scalar] = None,
        *,
        sketch: Optional[Union[str, int]] = None,
        profiles: Optional[Any] = None,
        face: Optional[Union[Vec3, SelectorDict]] = None,
        faces: Optional[Any] = None,
        face_body: Optional[str] = None,
        direction: Optional[str] = None,
        through_all: bool = False,
        operation: str = "new",
        taper: Optional[Scalar] = None,
        start_offset: Optional[Scalar] = None,
        to: Optional[Union[Vec3, SelectorDict, Mapping[str, Any], str]] = None,
        targets: Optional[Sequence[str]] = None,
        body_name: Optional[str] = None,
        name: Optional[str] = None,
        **extra: Any,
    ) -> "CadBuilder":
        """Extrudes a sketch profile or planar face (`solid.extrude`)."""
        if distance is None and not through_all and to is None:
            raise ValueError("extrude() requires distance, through_all=True, or to=")
        params: Dict[str, Any] = {"operation": str(operation)}
        if distance is not None:
            params["distance"] = _coerce_scalar(distance, name="distance")
        if through_all:
            params["through_all"] = True
        if sketch is not None:
            params["sketch"] = _normalize(sketch)
        if profiles is not None:
            params["profiles"] = _normalize(profiles)
        if face is not None:
            params["face"] = _normalize(face) if _is_selector(face) else _coerce_scalar_vec(face, 3, "face")
        if faces is not None:
            params["faces"] = _normalize(faces)
        if face_body is not None:
            params["face_body"] = str(face_body)
        if direction is not None:
            params["direction"] = str(direction)
        if taper is not None:
            params["taper"] = _coerce_scalar(taper, name="taper")
        if start_offset is not None:
            params["start_offset"] = _coerce_scalar(start_offset, name="start_offset")
        if to is not None:
            params["to"] = _normalize(to)
        if targets is not None:
            params["targets"] = [str(t) for t in targets]
        if body_name is not None:
            params["body_name"] = str(body_name)
        if name is not None:
            params["name"] = str(name)
        _merge_extra(params, extra)
        self._append_cmd("solid.extrude", params)
        return self

    def revolve(
        self,
        axis: Any,
        angle: Scalar = 360.0,
        *,
        sketch: Optional[Union[str, int]] = None,
        profiles: Optional[Any] = None,
        face: Optional[Union[Vec3, SelectorDict]] = None,
        face_body: Optional[str] = None,
        direction: Optional[str] = None,
        operation: str = "new",
        targets: Optional[Sequence[str]] = None,
        body_name: Optional[str] = None,
        name: Optional[str] = None,
        **extra: Any,
    ) -> "CadBuilder":
        """Revolves a sketch profile or planar face about `axis` (`solid.revolve`)."""
        params: Dict[str, Any] = {
            "axis": _normalize(axis),
            "angle": _coerce_scalar(angle, name="angle"),
            "operation": str(operation),
        }
        if sketch is not None:
            params["sketch"] = _normalize(sketch)
        if profiles is not None:
            params["profiles"] = _normalize(profiles)
        if face is not None:
            params["face"] = _normalize(face) if _is_selector(face) else _coerce_scalar_vec(face, 3, "face")
        if face_body is not None:
            params["face_body"] = str(face_body)
        if direction is not None:
            params["direction"] = str(direction)
        if targets is not None:
            params["targets"] = [str(t) for t in targets]
        if body_name is not None:
            params["body_name"] = str(body_name)
        if name is not None:
            params["name"] = str(name)
        _merge_extra(params, extra)
        self._append_cmd("solid.revolve", params)
        return self

    def fillet(
        self,
        edges: Any,
        radius: Scalar,
        *,
        body: Optional[str] = None,
        tangent_chain: Optional[bool] = None,
        fit: Optional[str] = None,
        name: Optional[str] = None,
        **extra: Any,
    ) -> "CadBuilder":
        """Rounds selected edges (`solid.fillet`)."""
        params: Dict[str, Any] = {
            "edges": _normalize_edges(edges),
            "radius": _coerce_scalar(radius, name="radius"),
        }
        if body is not None:
            params["body"] = str(body)
        if tangent_chain is not None:
            params["tangent_chain"] = bool(tangent_chain)
        if fit is not None:
            params["fit"] = str(fit)
        if name is not None:
            params["name"] = str(name)
        _merge_extra(params, extra)
        self._append_cmd("solid.fillet", params)
        return self

    def chamfer(
        self,
        edges: Any,
        distance: Scalar,
        *,
        distance2: Optional[Scalar] = None,
        angle: Optional[Scalar] = None,
        body: Optional[str] = None,
        tangent_chain: Optional[bool] = None,
        flip: Optional[bool] = None,
        name: Optional[str] = None,
        **extra: Any,
    ) -> "CadBuilder":
        """Bevels selected edges (`solid.chamfer`)."""
        params: Dict[str, Any] = {
            "edges": _normalize_edges(edges),
            "distance": _coerce_scalar(distance, name="distance"),
        }
        if distance2 is not None:
            params["distance2"] = _coerce_scalar(distance2, name="distance2")
        if angle is not None:
            params["angle"] = _coerce_scalar(angle, name="angle")
        if body is not None:
            params["body"] = str(body)
        if tangent_chain is not None:
            params["tangent_chain"] = bool(tangent_chain)
        if flip is not None:
            params["flip"] = bool(flip)
        if name is not None:
            params["name"] = str(name)
        _merge_extra(params, extra)
        self._append_cmd("solid.chamfer", params)
        return self

    def boolean(
        self,
        operation: str,
        target: str,
        tools: Union[str, Sequence[str]],
        *,
        keep_tools: Optional[bool] = None,
        offset: Optional[Scalar] = None,
        name: Optional[str] = None,
        **extra: Any,
    ) -> "CadBuilder":
        """Combines solid bodies (`solid.combine`: join/union, cut/subtract, intersect)."""
        op_key = str(operation).strip().lower()
        if op_key not in _BOOLEAN_ALIASES:
            valid = ", ".join(sorted(_BOOLEAN_ALIASES))
            raise ValueError(f"unknown boolean operation {operation!r}; valid: {valid}")
        tool_list = [str(tools)] if isinstance(tools, str) else [str(t) for t in tools]
        if not tool_list:
            raise ValueError("boolean() requires at least one tool body")
        params: Dict[str, Any] = {
            "operation": _BOOLEAN_ALIASES[op_key],
            "target": str(target),
            "tools": tool_list,
        }
        if keep_tools is not None:
            params["keep_tools"] = bool(keep_tools)
        if offset is not None:
            params["offset"] = _coerce_scalar(offset, name="offset")
        if name is not None:
            params["name"] = str(name)
        _merge_extra(params, extra)
        self._append_cmd("solid.combine", params)
        return self

    def sketch(
        self,
        plane: Union[str, Mapping[str, Any]] = "XY",
        *,
        name: Optional[str] = None,
        offset: Optional[Scalar] = None,
        flip: Optional[Union[bool, str]] = None,
        project_edges: Optional[bool] = None,
        **extra: Any,
    ) -> SketchBuilder:
        """Opens a 2D sketch context (`sketch.create` ... `sketch.finish`).

        `plane` may be `'XY'`, `'XZ'`, `'YZ'`, a construction plane name, an explicit
        frame dict, or a `Select.*` face selector (e.g. `Select.top_face()`).
        """
        params: Dict[str, Any] = {"plane": _normalize(plane)}
        if name is not None:
            params["name"] = str(name)
        if offset is not None:
            params["offset"] = _coerce_scalar(offset, name="offset")
        if flip is not None:
            params["flip"] = flip if isinstance(flip, str) else bool(flip)
        if project_edges is not None:
            params["project_edges"] = bool(project_edges)
        _merge_extra(params, extra)
        return SketchBuilder(self, params)

    def cmd(
        self,
        command_id: str,
        params: Optional[Mapping[str, Any]] = None,
        **kw: Any,
    ) -> "CadBuilder":
        """Appends any raw SolidCraft command by ID (`solid.shell`, `joint.create`, ...)."""
        merged: Dict[str, Any] = {}
        if params is not None:
            for k, v in params.items():
                merged[str(k)] = _normalize(v)
        _merge_extra(merged, kw)
        self._append_cmd(command_id, merged)
        return self

    def repeat(
        self,
        var: str,
        values: Union[int, Iterable[Any]],
        steps: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Union[_RepeatContext, "CadBuilder"]:
        """Emits a `{"repeat": {"var": var, "values": [...]}, "steps": [...]}` block.

        Use either as a context manager (`with cad.repeat("i", range(3)):`) or pass
        pre-built `steps` directly for fluent chaining.
        """
        key = str(var).strip()
        if not key:
            raise ValueError("repeat variable name must be non-empty")
        if isinstance(values, bool):
            raise TypeError("repeat values cannot be a bool")
        if isinstance(values, int):
            if values < 0:
                raise ValueError(f"repeat count must be non-negative, got {values}")
            val_list: List[Any] = list(range(values))
        elif isinstance(values, (str, bytes)):
            raise TypeError("repeat values must be an int count or iterable of values, not str/bytes")
        else:
            val_list = [_normalize(v) for v in values]

        if steps is not None:
            self._current_steps().append(
                {
                    "repeat": {"var": key, "values": val_list},
                    "steps": [_normalize(s) for s in steps],
                }
            )
            return self
        return _RepeatContext(self, key, val_list)

    # ---- Geometric Assertions (SI metres) -------------------------------------------------------

    def assert_volume(self, expected_m3: Number, rel_tol: float = 0.02) -> "CadBuilder":
        """Asserts total solid volume matches `expected_m3` [m^3] within `rel_tol`."""
        expected = _coerce_float(expected_m3, name="expected_m3")
        tol = _coerce_float(rel_tol, name="rel_tol")
        if expected < 0.0:
            raise ValueError(f"expected_m3 must be non-negative, got {expected}")
        if tol < 0.0:
            raise ValueError(f"rel_tol must be non-negative, got {tol}")
        self._assertions.append(
            {"kind": "volume_m3", "expected": expected, "rel_tol": tol}
        )
        return self

    def assert_body_count(self, expected: int) -> "CadBuilder":
        """Asserts the evaluated assembly contains exactly `expected` solid bodies."""
        count = _coerce_int(expected, name="expected")
        if count < 0:
            raise ValueError(f"expected body count must be non-negative, got {count}")
        self._assertions.append({"kind": "body_count", "expected": count})
        return self

    def assert_bbox(self, size_m: Sequence[Number], abs_tol: float = 1e-3) -> "CadBuilder":
        """Asserts the assembly axis-aligned bounding box extents `[dx, dy, dz]` [m] within `abs_tol` [m]."""
        dims = _coerce_float_vec(size_m, 3, "size_m")
        if any(d < 0.0 for d in dims):
            raise ValueError(f"bbox dimensions must be non-negative, got {dims}")
        tol = _coerce_float(abs_tol, name="abs_tol")
        if tol < 0.0:
            raise ValueError(f"abs_tol must be non-negative, got {tol}")
        self._assertions.append(
            {"kind": "bbox_size_m", "expected": dims, "abs_tol": tol}
        )
        return self

    # ---- Serialization & Execution --------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Returns the exact `cad_brep_batch` JSON schema as a Python dict."""
        return {
            "vars": copy.deepcopy(self._vars),
            "steps": copy.deepcopy(self._steps),
            "assertions": copy.deepcopy(self._assertions),
            "rollback_on_error": self._rollback_on_error,
        }

    def to_json(self, *, indent: Optional[int] = None) -> str:
        """Serializes this batch to JSON matching the `cad_brep_batch` schema."""
        return json.dumps(self.to_dict(), indent=indent)

    def expand(self) -> Dict[str, Any]:
        """Returns a copy of `to_dict()` with all `repeat` blocks expanded and variables substituted."""
        return expand_batch(self.to_dict())

    def apply_to(self, project: Any, assembly_name: str = "Assembly") -> Dict[str, Any]:
        """Executes this batch on `project` (`pyomp.Model` or `_native.Session`) and returns the parsed JSON report."""
        payload = self.to_json()
        session = _resolve_session(project)
        if session is not None and hasattr(session, "cad_brep_batch"):
            raw = session.cad_brep_batch(str(assembly_name), payload)
        elif hasattr(project, "call"):
            data = self.to_dict()
            data["assembly"] = str(assembly_name)
            raw = project.call("cad_brep_batch", **data)
        else:
            raise TypeError(
                "project must be a pyomp.Model, pyomp._native.Session, or object "
                "implementing cad_brep_batch(assembly_name, batch_json)"
            )
        return json.loads(raw) if isinstance(raw, str) else raw


# ---- Pure-Python Repeat Expansion Helper --------------------------------------------------------


def _format_var(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _substitute_templates(obj: Any, env: Mapping[str, Any]) -> Any:
    if isinstance(obj, str):
        full = _TEMPLATE_RE.fullmatch(obj)
        if full:
            key = full.group(1) or full.group(2)
            if key in env:
                return copy.deepcopy(env[key])

        def _repl(match: re.Match[str]) -> str:
            key = match.group(1) or match.group(2)
            return _format_var(env[key]) if key in env else match.group(0)

        return _TEMPLATE_RE.sub(_repl, obj)
    if isinstance(obj, list):
        return [_substitute_templates(x, env) for x in obj]
    if isinstance(obj, dict):
        return {k: _substitute_templates(v, env) for k, v in obj.items()}
    return copy.deepcopy(obj)


def _expand_step_list(steps: Sequence[Mapping[str, Any]], env: Mapping[str, Any]) -> List[Dict[str, Any]]:
    expanded: List[Dict[str, Any]] = []
    for step in steps:
        if "repeat" in step:
            rep = step["repeat"]
            var_name = str(rep["var"])
            values = rep.get("values", [])
            sub_steps = step.get("steps", [])
            for val in values:
                child_env = dict(env)
                child_env[var_name] = val
                expanded.extend(_expand_step_list(sub_steps, child_env))
        else:
            expanded.append(_substitute_templates(dict(step), env))
    return expanded


def expand_batch(batch: Mapping[str, Any]) -> Dict[str, Any]:
    """Expands nested `repeat` blocks in a `cad_brep_batch` dict, substituting `${var}` / `{{var}}`."""
    base_vars = dict(batch.get("vars", {}))
    return {
        "vars": copy.deepcopy(base_vars),
        "steps": _expand_step_list(batch.get("steps", []), base_vars),
        "assertions": copy.deepcopy(list(batch.get("assertions", []))),
        "rollback_on_error": bool(batch.get("rollback_on_error", True)),
    }


# ---- Native Bridge Inspection & Conversion Helpers ----------------------------------------------


def _resolve_session(project: Any) -> Any:
    if hasattr(project, "cad_brep_batch") or hasattr(project, "cad_brep_measure"):
        return project
    inner = getattr(project, "_s", None)
    if inner is not None:
        return inner
    return None


def measure(project: Any, assembly_name: str = "Assembly") -> Dict[str, Any]:
    """Returns exact SI mass properties and bounding boxes for `assembly_name`."""
    session = _resolve_session(project)
    if session is None or not hasattr(session, "cad_brep_measure"):
        raise TypeError("project must be a pyomp.Model or pyomp._native.Session")
    raw = session.cad_brep_measure(str(assembly_name))
    return json.loads(raw) if isinstance(raw, str) else raw


def topology(project: Any, assembly_name: str = "Assembly") -> Dict[str, Any]:
    """Returns B-rep topology metadata (faces, edges, vertices) for `assembly_name`."""
    session = _resolve_session(project)
    if session is None or not hasattr(session, "cad_brep_topology"):
        raise TypeError("project must be a pyomp.Model or pyomp._native.Session")
    raw = session.cad_brep_topology(str(assembly_name))
    return json.loads(raw) if isinstance(raw, str) else raw


def help(project: Any, filter: Optional[str] = None) -> Dict[str, Any]:
    """Returns available B-rep CAD commands and parameter documentation, optionally filtered."""
    session = _resolve_session(project)
    if session is None or not hasattr(session, "cad_brep_help"):
        raise TypeError("project must be a pyomp.Model or pyomp._native.Session")
    raw = session.cad_brep_help(filter)
    return json.loads(raw) if isinstance(raw, str) else raw


def convert_to_model(project: Any, assembly_name: str = "Assembly") -> Dict[str, Any]:
    """Converts `assembly_name` into live OMP model bodies, joints, and connections."""
    session = _resolve_session(project)
    if session is None or not hasattr(session, "cad_convert_to_model"):
        raise TypeError("project must be a pyomp.Model or pyomp._native.Session")
    raw = session.cad_convert_to_model(str(assembly_name))
    return json.loads(raw) if isinstance(raw, str) else raw
