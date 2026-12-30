//! Fluent model builder ([`B`]) and geometry asset / attribute helpers shared by the built-in
//! example library, integration tests, and scripts.

use crate::fe::{BoolOp, ElemShape, Feature, Shape};
use crate::geom::{
    BoolOpOrMod, GeomDim, GeomEntityKind, GeomFeature, GeomInterfaceDef, GeomOp, GeomSelector, GeometryAsset, MeshSpec,
    ParamNum, RegionTag, v2_num, v3_num,
};
use crate::materials::{MaterialAppearance, find_builtin_material};
use crate::model::{FnSpec, Note, Project, Value};

pub fn n(v: f64) -> Value {
    Value::Num(v)
}
pub fn v3(a: f64, b: f64, c: f64) -> Value {
    Value::Vec3([a, b, c])
}
pub fn ch(s: &str) -> Value {
    Value::Choice(s.into())
}
pub fn f(spec: FnSpec) -> Value {
    Value::Func(spec)
}
pub fn i(v: i64) -> Value {
    Value::Int(v)
}
pub fn b(v: bool) -> Value {
    Value::Bool(v)
}
/// Text attribute value.
pub fn txt(s: &str) -> Value {
    Value::Text(s.into())
}
/// Boolean attribute value `true` (`b` is taken by the builder variable in most examples).
pub fn yes() -> Value {
    Value::Bool(true)
}
/// Boolean attribute value `false`.
pub fn no() -> Value {
    Value::Bool(false)
}
/// Function attribute with a constant value.
pub fn fc(v: f64) -> Value {
    Value::Func(FnSpec::Const { v })
}
/// Minimum-jerk blend of a move from rest to rest: 0 at s = 0, 1 at s = 1, zero velocity and acceleration at both ends.
pub fn min_jerk(s: f64) -> f64 {
    s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)
}

/// Fluent builder for constructing OpenMultiPhysics [`Project`] models.
pub struct B {
    pub p: Project,
}

impl B {
    pub fn new(name: &str, desc: &str) -> B {
        B { p: Project { name: name.into(), description: desc.into(), ..Default::default() } }
    }
    /// Adds a component; joints given a `pos` are placed in absolute coordinates, bodies
    /// given a `mass` use it (scaled inertia).
    pub fn add(&mut self, kind: &str, name: &str, x: f32, y: f32, params: &[(&str, Value)]) -> u32 {
        let id = self.p.add(kind, [x, y]);
        self.p.rename(id, name);
        for (k, v) in params {
            self.p.set(id, k, v.clone());
        }
        let has = |k: &str| params.iter().any(|(x, _)| *x == k);
        let def = crate::library::def(kind);
        if def.map(|d| d.has_location()).unwrap_or(false) && has("pos") && !has("loc_mode") {
            self.p.set(id, "loc_mode", ch("Absolute"));
        }
        if kind == "body" && has("mass") && !has("mass_mode") {
            self.p.set(id, "mass_mode", ch("Given mass (scaled inertia)"));
        }
        if matches!(kind, "gear" | "gearbox") && has("ratio") && !has("sizing") && !has("module_mm") {
            self.p.set(id, "sizing", ch("Ratio"));
        }
        if kind == "planetary" && has("t0") && !has("sizing") && !has("module_mm") {
            self.p.set(id, "sizing", ch("Ordinary ratio t0"));
        }
        if matches!(kind, "gear_3d" | "elastic_gear")
            && (has("ra") || has("rb"))
            && !has("sizing")
            && !has("module_mm")
        {
            self.p.set(id, "sizing", ch("Pitch radii"));
        }
        if kind == "rack_pinion" && has("radius") && !has("sizing") && !has("module_mm") {
            self.p.set(id, "sizing", ch("Pitch radius"));
        }
        if matches!(kind, "gear" | "gearbox" | "planetary" | "gear_3d" | "elastic_gear" | "rack_pinion") {
            let has_nonzero = |k: &str| {
                params.iter().any(|(x, v)| {
                    *x == k
                        && match v {
                            Value::Num(a) => a.abs() > 0.0,
                            Value::Int(i) => *i != 0,
                            Value::Param(_) => true,
                            _ => false,
                        }
                })
            };
            if kind != "rack_pinion"
                && !has("tooth_form")
                && (has_nonzero("beta") || has_nonzero("helix_angle_deg"))
            {
                self.p.set(id, "tooth_form", ch("Helical"));
            }
            if !has("microgeometry")
                && [
                    "tip_relief_um",
                    "tip_relief_b_um",
                    "root_relief_um",
                    "root_relief_b_um",
                    "profile_crowning_um",
                    "lead_crowning_um",
                    "end_relief_um",
                    "helix_slope_um",
                    "misalignment_mrad",
                    "tip_chamfer_mm",
                    "edge_chamfer_mm",
                ]
                .iter()
                .any(|k| has_nonzero(k))
            {
                self.p.set(id, "microgeometry", Value::Bool(true));
            }
        }
        if kind == "body"
            && params.iter().any(|(k, v)| *k == "mass_mode" && matches!(v, Value::Choice(s) if s == "Point mass"))
        {
            if let Some(aid) = self.p.comp(id).and_then(|c| c.geom.as_ref().map(|g| g.asset_id)) {
                if let Some(c) = self.p.comp_mut(id) {
                    c.geom = None;
                }
                if !self.p.is_geometry_referenced(aid) {
                    self.p.geometries.retain(|g| g.id != aid);
                }
            }
        }
        id
    }
    /// Adds a component with no initial parameter overrides (`self.add(kind, name, x, y, &[])`).
    pub fn node(&mut self, kind: &str, name: &str, x: f32, y: f32) -> u32 {
        self.add(kind, name, x, y, &[])
    }
    pub fn con(&mut self, a: u32, pa: &str, b: u32, pb: &str) {
        self.p.connect((a, pa), (b, pb));
    }
    pub fn note(&mut self, x: f32, y: f32, text: &str) {
        self.p.notes.push(Note { pos: [x, y], text: text.into() });
    }
    /// Fixed support wired to `interface` of component `c`.
    pub fn fix(&mut self, c: u32, interface: &str, x: f32, y: f32) -> u32 {
        let s = self.add("fixed_support", &format!("Support{}", self.p.components.len()), x, y, &[]);
        self.con(s, "to", c, interface);
        s
    }
    /// Clones a built-in material by `base_id`, overrides its ID, display name, base color, and
    /// PBR [`MaterialAppearance`], and appends it to `self.p.materials`. Returns `true` if
    /// `base_id` existed in the built-in material library.
    pub fn add_pbr_material(&mut self, base_id: &str, id: &str, name: &str, app: MaterialAppearance) -> bool {
        let Some(mut m) = find_builtin_material(base_id) else {
            return false;
        };
        m.id = id.into();
        m.name = name.into();
        m.color = app.color;
        m.appearance = Some(app);
        self.p.materials.push(m);
        true
    }
    /// Shorthand for [`Self::add_pbr_material`] overriding only base color, metallic, and roughness.
    pub fn add_pbr_color(
        &mut self,
        base_id: &str,
        id: &str,
        name: &str,
        color: [u8; 4],
        metallic: f32,
        roughness: f32,
    ) -> bool {
        self.add_pbr_material(base_id, id, name, MaterialAppearance { color, metallic, roughness, ..Default::default() })
    }
    /// Adds a [`GeometryAsset`] to the project and returns its ID.
    pub fn add_geom(&mut self, asset: GeometryAsset) -> u32 {
        self.p.add_geometry(asset)
    }

    /// Binds component `comp_id` to an existing `GeometryAsset` (`asset_id`), pruning any orphaned auto-default asset.
    pub fn bind_geom(&mut self, comp_id: u32, asset_id: u32) {
        self.bind_geom_ext(comp_id, asset_id, None, None);
    }

    /// Binds component `comp_id` to an existing `GeometryAsset` with optional multi-region tag and 2D open profile name.
    pub fn bind_geom_ext(&mut self, comp_id: u32, asset_id: u32, region: Option<&str>, profile: Option<&str>) {
        let prev = self.p.comp(comp_id).and_then(|c| c.geom.as_ref().map(|g| g.asset_id));
        self.p.bind_geometry(comp_id, asset_id, region.map(str::to_string), profile.map(str::to_string));
        if let Some(old_id) = prev
            && old_id != asset_id
        {
            let still_used = self.p.components.iter().any(|c| c.geom.as_ref().is_some_and(|g| g.asset_id == old_id));
            if !still_used {
                self.p.geometries.retain(|a| a.id != old_id);
            }
        }
    }

    /// Adds `asset` to the project, binds it to `comp_id`, syncs interfaces, and returns the new asset ID.
    pub fn set_geom(&mut self, comp_id: u32, asset: GeometryAsset) -> u32 {
        let id = self.add_geom(asset);
        self.bind_geom(comp_id, id);
        id
    }

    /// Adds `asset` with explicit mesh settings, binds it to `comp_id`, and returns the new asset ID.
    pub fn set_geom_mesh(
        &mut self,
        comp_id: u32,
        mut asset: GeometryAsset,
        shape: ElemShape,
        size: f64,
        min_size: f64,
        growth: f64,
    ) -> u32 {
        asset.mesh_spec = Some(MeshSpec { enabled: true, shape, size, min_size, growth, ..Default::default() });
        self.set_geom(comp_id, asset)
    }

    /// Updates the mesh sizing on the `GeometryAsset` currently bound to `comp_id`.
    pub fn set_geom_size(&mut self, comp_id: u32, size: f64, min_size: f64, growth: f64) {
        let Some(aid) = self.p.comp(comp_id).and_then(|c| c.geom.as_ref().map(|g| g.asset_id)) else { return };
        if let Some(a) = self.p.geometry_mut(aid) {
            let spec = a.mesh_spec.get_or_insert_with(MeshSpec::default);
            spec.enabled = true;
            spec.size = size;
            spec.min_size = min_size;
            spec.growth = growth;
        }
    }
}

pub fn geom_union(shape: GeomOp) -> GeomFeature {
    GeomFeature { id: 0, name: String::new(), enabled: true, op: BoolOpOrMod::Union, region: None, shape }
}

pub fn geom_sub(shape: GeomOp) -> GeomFeature {
    GeomFeature { id: 0, name: String::new(), enabled: true, op: BoolOpOrMod::Subtract, region: None, shape }
}

pub fn geom_inter(shape: GeomOp) -> GeomFeature {
    GeomFeature { id: 0, name: String::new(), enabled: true, op: BoolOpOrMod::Intersect, region: None, shape }
}

pub fn geom_iface(name: &str, entity_kind: GeomEntityKind, sel: GeomSelector) -> GeomInterfaceDef {
    GeomInterfaceDef {
        name: name.into(),
        entity_kind,
        selectors: vec![sel],
        surface_only: true,
        frame_axis: None,
        default_domain: None,
    }
}

pub fn plane_iface(name: &str, point: [f64; 3], normal: [f64; 3]) -> GeomInterfaceDef {
    geom_iface(name, GeomEntityKind::Face, GeomSelector::Plane { point, normal, tol: 1e-6 })
}

pub fn near_iface(name: &str, point: [f64; 3]) -> GeomInterfaceDef {
    geom_iface(name, GeomEntityKind::Point, GeomSelector::Nearest { point })
}

pub fn box_iface(name: &str, min: [f64; 3], max: [f64; 3]) -> GeomInterfaceDef {
    geom_iface(name, GeomEntityKind::Face, GeomSelector::Box { min, max })
}

pub fn all_iface(name: &str) -> GeomInterfaceDef {
    GeomInterfaceDef {
        name: name.into(),
        entity_kind: GeomEntityKind::Volume,
        selectors: vec![GeomSelector::All],
        surface_only: false,
        frame_axis: None,
        default_domain: None,
    }
}

pub fn point_iface(name: &str, pt: [f64; 3], axis: Option<[f64; 3]>) -> GeomInterfaceDef {
    GeomInterfaceDef {
        name: name.into(),
        entity_kind: GeomEntityKind::Point,
        selectors: vec![GeomSelector::Nearest { point: pt }],
        surface_only: true,
        frame_axis: axis,
        default_domain: None,
    }
}

pub fn cad_face_iface(name: &str, feature: u32, face: u32) -> GeomInterfaceDef {
    geom_iface(name, GeomEntityKind::Face, GeomSelector::CadFace { feature, face })
}

/// 3D solid box `[lo, hi]` with named interfaces and mesh size.
pub fn solid_box_asset(lo: [f64; 3], hi: [f64; 3], ifaces: Vec<GeomInterfaceDef>, size: f64) -> GeometryAsset {
    let center = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0];
    let sz = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    GeometryAsset {
        name: "SolidBox".into(),
        dim: GeomDim::D3,
        features: vec![geom_union(GeomOp::Box { center: v3_num(center), size: v3_num(sz), rot_deg: v3_num([0.0; 3]) })],
        interfaces: ifaces,
        mesh_spec: Some(MeshSpec {
            enabled: true,
            shape: ElemShape::Tet4,
            size,
            min_size: size,
            growth: 1.3,
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// 1D polyline part with `"end A"` and `"end B"` interfaces plus mesh size.
pub fn line_asset(pts: Vec<[f64; 3]>, mut ifaces: Vec<GeomInterfaceDef>, size: f64) -> GeometryAsset {
    let (a, z) = (pts[0], pts[pts.len() - 1]);
    let mut v = vec![near_iface("end A", a), near_iface("end B", z)];
    v.append(&mut ifaces);
    let shape = if pts.len() == 2 {
        GeomOp::Line { a: v3_num(a), b: v3_num(z) }
    } else {
        GeomOp::Polyline { pts: pts.into_iter().map(v3_num).collect(), closed: false }
    };
    GeometryAsset {
        name: "Line".into(),
        dim: GeomDim::D1,
        features: vec![geom_union(shape)],
        interfaces: v,
        mesh_spec: Some(MeshSpec {
            enabled: true,
            shape: ElemShape::Seg2,
            size,
            min_size: size,
            growth: 1.3,
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// 2D planar shell in the XY plane with named interfaces and mesh size.
pub fn shell_asset(features: Vec<GeomFeature>, ifaces: Vec<GeomInterfaceDef>, size: f64) -> GeometryAsset {
    GeometryAsset {
        name: "Shell".into(),
        dim: GeomDim::D2,
        features,
        interfaces: ifaces,
        mesh_spec: Some(MeshSpec {
            enabled: true,
            shape: ElemShape::Quad4,
            size,
            min_size: size,
            growth: 1.3,
            ..Default::default()
        }),
        ..Default::default()
    }
}

pub fn box_asset(name: &str, center: [f64; 3], size: [f64; 3], rot: [f64; 3]) -> GeometryAsset {
    let mut a = crate::geom::convert::box3d(name, center, size, rot);
    a.mesh_spec = None;
    a
}

pub fn sphere_asset(name: &str, center: [f64; 3], r: f64) -> GeometryAsset {
    let mut a = crate::geom::convert::sphere(name, center, r);
    a.mesh_spec = None;
    a
}

pub fn cyl_asset(name: &str, a: [f64; 3], b: [f64; 3], r: f64) -> GeometryAsset {
    let mut asset = crate::geom::convert::cylinder(name, a, b, r);
    asset.mesh_spec = None;
    asset
}

pub fn cone_asset(name: &str, a: [f64; 3], b: [f64; 3], ra: f64, rb: f64) -> GeometryAsset {
    let mut asset = crate::geom::convert::cone(name, a, b, ra, rb);
    asset.mesh_spec = None;
    asset
}

pub fn rect_asset(name: &str, center: [f64; 2], size: [f64; 2], angle: f64) -> GeometryAsset {
    let mut a = crate::geom::convert::rect2d(name, center, size, angle);
    a.mesh_spec = None;
    a
}

pub fn circle_asset(name: &str, center: [f64; 2], r: f64) -> GeometryAsset {
    let mut a = crate::geom::convert::circle2d(name, center, r);
    a.mesh_spec = None;
    a
}

pub fn poly_asset(name: &str, pts: Vec<[f64; 2]>) -> GeometryAsset {
    let mut a = crate::geom::convert::polygon2d(name, &pts);
    a.mesh_spec = None;
    a
}

pub fn pnum(v: f64) -> ParamNum {
    ParamNum::num(v)
}

pub fn pv2(v: [f64; 2]) -> [ParamNum; 2] {
    v2_num(v)
}

pub fn pv3(v: [f64; 3]) -> [ParamNum; 3] {
    v3_num(v)
}

/// Union feature of a box given by its two opposite corners.
pub fn geom_union_box(lo: [f64; 3], hi: [f64; 3]) -> GeomFeature {
    geom_union(GeomOp::Box {
        center: pv3([(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0]),
        size: pv3([hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]]),
        rot_deg: pv3([0.0; 3]),
    })
}

/// Union feature of a cylinder between the axis end points `a` and `b`.
pub fn geom_union_cyl(a: [f64; 3], b: [f64; 3], r: f64) -> GeomFeature {
    geom_union(GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(r) })
}

/// Interface that selects the volume inside the box `min` .. `max` (a region of the solid, not its surface).
pub fn volume_box_iface(name: &str, min: [f64; 3], max: [f64; 3]) -> GeomInterfaceDef {
    GeomInterfaceDef {
        name: name.into(),
        entity_kind: GeomEntityKind::Volume,
        selectors: vec![GeomSelector::Box { min, max }],
        surface_only: false,
        frame_axis: None,
        default_domain: None,
    }
}

/// 3D asset from named primitive features combined in order with the given boolean operations
/// (feature ids 1, 2, ...). The asset has no regions.
pub fn cad_csg(name: &str, shapes: Vec<(&str, BoolOpOrMod, GeomOp)>) -> GeometryAsset {
    let features: Vec<GeomFeature> = shapes
        .into_iter()
        .enumerate()
        .map(|(i, (fname, op, shape))| GeomFeature {
            id: (i + 1) as u32,
            name: fname.into(),
            enabled: true,
            op,
            region: None,
            shape,
        })
        .collect();
    let next_feature_id = (features.len() + 1) as u32;
    GeometryAsset { name: name.into(), dim: GeomDim::D3, features, next_feature_id, ..Default::default() }
}

/// 3D asset that is the union of the named primitive shapes (see [`cad_csg`]).
pub fn cad_union(name: &str, shapes: Vec<(&str, GeomOp)>) -> GeometryAsset {
    cad_csg(name, shapes.into_iter().map(|(n, s)| (n, BoolOpOrMod::Union, s)).collect())
}

/// 3D asset with one region (material id `mat_id`, display `color`) from named primitive features combined
/// in order with the given boolean operations.
pub fn compound_asset(
    name: &str,
    mat_id: &str,
    color: [u8; 3],
    ops: Vec<(&str, BoolOpOrMod, GeomOp)>,
) -> GeometryAsset {
    let mut asset = GeometryAsset {
        name: name.into(),
        dim: GeomDim::D3,
        regions: vec![RegionTag { name: mat_id.into(), color: Some(color), note: String::new() }],
        ..Default::default()
    };
    for (fname, op, shape) in ops {
        let id = asset.alloc_feature_id();
        asset.features.push(GeomFeature { id, name: fname.into(), enabled: true, op, region: None, shape });
    }
    asset
}

/// Sets the box size of a component on the model map.
pub fn set_comp_size(b: &mut B, id: u32, w: f32, h: f32) {
    if let Some(c) = b.p.comp_mut(id) {
        c.size = Some([w, h]);
    }
}

/// A free body that takes the reaction of a machine: no joints, no gravity, mass and inertia given.
pub fn reaction_frame(b: &mut B, name: &str, x: f32, y: f32, mass: f64, j: f64) -> u32 {
    let id = b.add(
        "body",
        name,
        x,
        y,
        &[("mass_mode", ch("Given mass and inertia")), ("mass", n(mass)), ("inertia", v3(j, j, j))],
    );
    b.set_geom(id, box_asset(name, [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    id
}

/// Rectangle feature of a 2D FE domain, combined with `op` (see [`fe_rect`] for a union).
pub fn fe_rect_op(op: BoolOp, cx: f64, cy: f64, w: f64, h: f64) -> Feature {
    Feature { op, shape: Shape::Rect { center: [cx, cy], size: [w, h], angle: 0.0 } }
}

/// Rectangle (center `cx`, `cy`, size `w` x `h`) added to a 2D FE region.
pub fn fe_rect(cx: f64, cy: f64, w: f64, h: f64) -> Feature {
    fe_rect_op(BoolOp::Union, cx, cy, w, h)
}

/// Circle of radius `r` about the origin of a 2D FE domain, combined with `op`.
pub fn fe_circle_op(r: f64, op: BoolOp) -> Feature {
    Feature { op, shape: Shape::Circle { center: [0.0, 0.0], r } }
}

/// Circle of radius `r` about the origin, added to a 2D FE region.
pub fn fe_circle(r: f64) -> Feature {
    fe_circle_op(r, BoolOp::Union)
}

/// Circle of radius `r` about the origin, cut out of a 2D FE region.
pub fn fe_circle_sub(r: f64) -> Feature {
    fe_circle_op(r, BoolOp::Subtract)
}

/// Torus about the origin with its axis along z (ring radius `major`, tube radius `minor`), combined with `op`.
pub fn fe_torus_z(major: f64, minor: f64, op: BoolOp) -> Feature {
    Feature { op, shape: Shape::Torus { center: [0.0; 3], axis: [0.0, 0.0, 1.0], major, minor } }
}
