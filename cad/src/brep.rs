//! 3D Parametric Feature Timeline & Persistent-ID Solid Kernel (`omp-cad`).
//!
//! Governing formulations:
//! - **Polyhedral Mass Properties** (Tonon 2004 / Eberly 2002 exact signed-tetrahedron integrals):
//!   Shifting vertices by $\bar{\mathbf{p}}$ to eliminate far-from-origin cancellation, each
//!   outward-oriented triangle $(\mathbf{q}_0, \mathbf{q}_1, \mathbf{q}_2)$ contributes
//!   signed tetrahedron volume $V_i = \frac{1}{6} \mathbf{q}_0 \cdot (\mathbf{q}_1 \times \mathbf{q}_2)$,
//!   centroid moment $\frac{V_i}{4}(\mathbf{q}_0 + \mathbf{q}_1 + \mathbf{q}_2)$, and exact quadratic
//!   moments $\int_{T_i} x^2\,dV = \frac{V_i}{10}(x_0^2+x_1^2+x_2^2+x_0x_1+x_1x_2+x_2x_0)$ and
//!   $\int_{T_i} xy\,dV = \frac{V_i}{20}(2x_0y_0+2x_1y_1+2x_2y_2+x_0y_1+x_1y_0+x_1y_2+x_2y_1+x_2y_0+x_0y_2)$,
//!   followed by the parallel-axis shift to the exact center of mass $\mathbf{c}$.
//! - **Units:** lengths in meters (`m`), angles in degrees (`deg`) at feature inputs (converted to
//!   radians internally), density in `kg/m^3`, volume in `m^3`, area in `m^2`, mass in `kg`, and
//!   inertia tensor in `kg·m^2`.

use crate::sketch::{
    DimValue, Sketch2D, extract_closed_loops, point_in_polygon, polygon_signed_area, solve_sketch,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::TAU;

/// Topological entity kind for persistent CAD selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CadEntityKind {
    Face,
    Edge,
    Vertex,
}

/// Deterministic persistent topological ID surviving parametric rebuilds.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CadEntityId {
    pub feature_id: u32,
    pub kind: CadEntityKind,
    pub tag: String,
}

impl CadEntityId {
    pub fn face(feature_id: u32, tag: impl Into<String>) -> Self {
        Self { feature_id, kind: CadEntityKind::Face, tag: tag.into() }
    }
    pub fn edge(feature_id: u32, tag: impl Into<String>) -> Self {
        Self { feature_id, kind: CadEntityKind::Edge, tag: tag.into() }
    }
    pub fn vertex(feature_id: u32, tag: impl Into<String>) -> Self {
        Self { feature_id, kind: CadEntityKind::Vertex, tag: tag.into() }
    }
}

/// Persistent face entry on an [`EvaluatedSolid`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CadFace {
    pub id: CadEntityId,
    pub tri_indices: Vec<usize>,
    pub centroid: [f64; 3],
    pub normal: [f64; 3],
    pub area: f64,
    pub bbox: ([f64; 3], [f64; 3]),
}

/// Persistent sharp/feature edge entry on an [`EvaluatedSolid`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CadEdge {
    pub id: CadEntityId,
    pub verts: Vec<[f64; 3]>,
    pub length: f64,
    pub face_ids: Vec<CadEntityId>,
}

/// Persistent topological corner vertex on an [`EvaluatedSolid`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CadVertex {
    pub id: CadEntityId,
    pub pos: [f64; 3],
}

/// Named CAD parameter exposable to OMP `CaseSetup`, optimization, and real-time runs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CadParam {
    pub name: String,
    pub value: f64,
    pub unit: String,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub exposed_to_omp: bool,
}

impl CadParam {
    pub fn new(name: impl Into<String>, value: f64, unit: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            value,
            unit: unit.into(),
            min: None,
            max: None,
            exposed_to_omp: true,
        }
    }
}

/// Boolean operation kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BoolOp {
    Union,
    Subtract,
    Intersect,
}

/// Combination mode when a generative feature is added to an existing solid body.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum FeatureOp {
    #[default]
    Add,
    Cut,
    Intersect,
    NewBody,
}

/// Target operand for an explicit [`CadFeatureKind::Boolean`] feature.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum BooleanTarget {
    /// Inline evaluated solid.
    Solid(Box<EvaluatedSolid>),
    /// Inline parametric sub-part evaluated with the active parameter map.
    Part(Box<CadPart>),
}

/// Variant of a 3D parametric CAD feature in the history timeline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CadFeatureKind {
    Extrude {
        sketch_id: u32,
        depth: DimValue,
        symmetric: bool,
        draft_deg: f64,
        op: FeatureOp,
    },
    Revolve {
        sketch_id: u32,
        axis_origin: [f64; 3],
        axis_dir: [f64; 3],
        angle_deg: DimValue,
        segments: usize,
        op: FeatureOp,
    },
    Sweep {
        profile_sketch_id: u32,
        path_pts: Vec<[f64; 3]>,
        op: FeatureOp,
    },
    Loft {
        /// `(offset_along_normal_m, sketch_id)` pairs ordered along the loft spine.
        profiles: Vec<(f64, u32)>,
        op: FeatureOp,
    },
    PrimitiveBox {
        center: [f64; 3],
        size: [DimValue; 3],
        op: FeatureOp,
    },
    PrimitiveCylinder {
        center: [f64; 3],
        axis: [f64; 3],
        radius: DimValue,
        height: DimValue,
        segments: usize,
        op: FeatureOp,
    },
    PrimitiveSphere {
        center: [f64; 3],
        radius: DimValue,
        segments: usize,
        op: FeatureOp,
    },
    PrimitiveCone {
        center: [f64; 3],
        axis: [f64; 3],
        radius_bottom: DimValue,
        radius_top: DimValue,
        height: DimValue,
        segments: usize,
        op: FeatureOp,
    },
    Shell {
        thickness: DimValue,
        open_faces: Vec<CadEntityId>,
    },
    Fillet {
        edge_ids: Vec<CadEntityId>,
        radius: DimValue,
    },
    Chamfer {
        edge_ids: Vec<CadEntityId>,
        distance: DimValue,
    },
    LinearPattern {
        dir: [f64; 3],
        count: usize,
        spacing: DimValue,
    },
    CircularPattern {
        axis_origin: [f64; 3],
        axis_dir: [f64; 3],
        count: usize,
        total_angle_deg: f64,
    },
    Mirror {
        plane_origin: [f64; 3],
        plane_normal: [f64; 3],
    },
    Hole {
        center: [f64; 3],
        axis: [f64; 3],
        diameter: DimValue,
        depth: DimValue,
    },
    Boolean {
        op: BoolOp,
        target: BooleanTarget,
    },
    /// Imported watertight triangle mesh (used by STL/OBJ/3MF/SolidCraft importers).
    ImportedMesh {
        verts: Vec<[f64; 3]>,
        tris: Vec<[u32; 3]>,
        tag: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        face_ids: Vec<u32>,
    },
}

/// A single parametric feature in a [`CadPart`] timeline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CadFeature {
    pub id: u32,
    pub name: String,
    pub suppressed: bool,
    pub kind: CadFeatureKind,
}

/// Parametric 3D CAD part with sketches, feature timeline, parameters, and material binding.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CadPart {
    pub id: String,
    pub name: String,
    /// Optional reference to a `MaterialDef` identifier of the model's material library.
    pub material_id: Option<String>,
    pub parameters: BTreeMap<String, CadParam>,
    pub sketches: Vec<Sketch2D>,
    pub features: Vec<CadFeature>,
}

impl CadPart {
    pub fn new(id: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            material_id: None,
            parameters: BTreeMap::new(),
            sketches: Vec::new(),
            features: Vec::new(),
        }
    }

    pub fn add_param(&mut self, param: CadParam) {
        self.parameters.insert(param.name.clone(), param);
    }

    pub fn add_sketch(&mut self, sketch: Sketch2D) -> u32 {
        let id = sketch.id;
        self.sketches.push(sketch);
        id
    }

    pub fn add_feature(&mut self, name: impl Into<String>, kind: CadFeatureKind) -> u32 {
        let id = self.features.iter().map(|f| f.id).max().unwrap_or(0) + 1;
        self.features.push(CadFeature {
            id,
            name: name.into(),
            suppressed: false,
            kind,
        });
        id
    }
}

/// Evaluated 3D solid mesh with persistent topological face, edge, and vertex tables.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvaluatedSolid {
    pub verts: Vec<[f64; 3]>,
    pub tris: Vec<[u32; 3]>,
    pub normals: Vec<[f64; 3]>,
    pub faces: Vec<CadFace>,
    pub edges: Vec<CadEdge>,
    pub vertices: Vec<CadVertex>,
    pub bbox: ([f64; 3], [f64; 3]),
    pub param_hash: u64,
}

impl EvaluatedSolid {
    pub fn empty() -> Self {
        Self {
            verts: Vec::new(),
            tris: Vec::new(),
            normals: Vec::new(),
            faces: Vec::new(),
            edges: Vec::new(),
            vertices: Vec::new(),
            bbox: ([0.0; 3], [0.0; 3]),
            param_hash: 0,
        }
    }

    /// Look up a persistent face by its [`CadEntityId`].
    pub fn find_face(&self, id: &CadEntityId) -> Option<&CadFace> {
        self.faces.iter().find(|f| &f.id == id)
    }

    /// Look up a persistent face by `(feature_id, tag)`.
    pub fn find_face_tag(&self, feature_id: u32, tag: &str) -> Option<&CadFace> {
        self.faces
            .iter()
            .find(|f| f.id.feature_id == feature_id && f.id.tag == tag)
    }

    /// Return the face ID associated with triangle index `tri_idx`.
    pub fn tri_face_ids(&self) -> Vec<CadEntityId> {
        let mut out = vec![CadEntityId::face(0, "surface"); self.tris.len()];
        for f in &self.faces {
            for &ti in &f.tri_indices {
                if ti < out.len() {
                    out[ti] = f.id.clone();
                }
            }
        }
        out
    }
}

/// Exact polyhedral mass properties (SI units: `m^3`, `m^2`, `kg`, `m`, `kg·m^2`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MassProps {
    pub volume: f64,
    pub surface_area: f64,
    pub mass: f64,
    pub centroid: [f64; 3],
    pub inertia_com: [[f64; 3]; 3],
}

/// Compute exact signed-tetrahedron mass properties for a closed [`EvaluatedSolid`].
pub fn compute_mass_props(solid: &EvaluatedSolid, density: f64) -> MassProps {
    if solid.verts.is_empty() || solid.tris.is_empty() {
        return MassProps {
            volume: 0.0,
            surface_area: 0.0,
            mass: 0.0,
            centroid: [0.0; 3],
            inertia_com: [[0.0; 3]; 3],
        };
    }

    // Shift coordinates by mean vertex position for far-from-origin conditioning.
    let inv_n = 1.0 / (solid.verts.len() as f64);
    let mut origin = [0.0_f64; 3];
    for v in &solid.verts {
        origin[0] += v[0] * inv_n;
        origin[1] += v[1] * inv_n;
        origin[2] += v[2] * inv_n;
    }

    let mut vol = 0.0_f64;
    let mut area = 0.0_f64;
    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;
    let mut cz = 0.0_f64;
    let mut m_xx = 0.0_f64;
    let mut m_yy = 0.0_f64;
    let mut m_zz = 0.0_f64;
    let mut m_xy = 0.0_f64;
    let mut m_xz = 0.0_f64;
    let mut m_yz = 0.0_f64;

    for &[i0, i1, i2] in &solid.tris {
        let p0 = sub3(solid.verts[i0 as usize], origin);
        let p1 = sub3(solid.verts[i1 as usize], origin);
        let p2 = sub3(solid.verts[i2 as usize], origin);

        let e1 = sub3(p1, p0);
        let e2 = sub3(p2, p0);
        area += 0.5 * len3(cross3(e1, e2));

        let v_i = dot3(p0, cross3(p1, p2)) / 6.0;
        vol += v_i;

        cx += v_i * 0.25 * (p0[0] + p1[0] + p2[0]);
        cy += v_i * 0.25 * (p0[1] + p1[1] + p2[1]);
        cz += v_i * 0.25 * (p0[2] + p1[2] + p2[2]);

        let (x0, y0, z0) = (p0[0], p0[1], p0[2]);
        let (x1, y1, z1) = (p1[0], p1[1], p1[2]);
        let (x2, y2, z2) = (p2[0], p2[1], p2[2]);

        let c10 = v_i / 10.0;
        m_xx += c10 * (x0 * x0 + x1 * x1 + x2 * x2 + x0 * x1 + x1 * x2 + x2 * x0);
        m_yy += c10 * (y0 * y0 + y1 * y1 + y2 * y2 + y0 * y1 + y1 * y2 + y2 * y0);
        m_zz += c10 * (z0 * z0 + z1 * z1 + z2 * z2 + z0 * z1 + z1 * z2 + z2 * z0);

        let c20 = v_i / 20.0;
        m_xy += c20
            * (2.0 * (x0 * y0 + x1 * y1 + x2 * y2)
                + x0 * y1
                + x1 * y0
                + x1 * y2
                + x2 * y1
                + x2 * y0
                + x0 * y2);
        m_xz += c20
            * (2.0 * (x0 * z0 + x1 * z1 + x2 * z2)
                + x0 * z1
                + x1 * z0
                + x1 * z2
                + x2 * z1
                + x2 * z0
                + x0 * z2);
        m_yz += c20
            * (2.0 * (y0 * z0 + y1 * z1 + y2 * z2)
                + y0 * z1
                + y1 * z0
                + y1 * z2
                + y2 * z1
                + y2 * z0
                + y0 * z2);
    }

    if vol.abs() < 1e-30 {
        return MassProps {
            volume: 0.0,
            surface_area: area,
            mass: 0.0,
            centroid: origin,
            inertia_com: [[0.0; 3]; 3],
        };
    }

    let sign = if vol < 0.0 { -1.0 } else { 1.0 };
    let volume = vol.abs();
    let mass = volume * density;
    let c_rel = [cx / vol, cy / vol, cz / vol];
    let centroid = add3(origin, c_rel);

    let rho = density * sign;
    let i_xx0 = rho * (m_yy + m_zz);
    let i_yy0 = rho * (m_xx + m_zz);
    let i_zz0 = rho * (m_xx + m_yy);
    let i_xy0 = -rho * m_xy;
    let i_xz0 = -rho * m_xz;
    let i_yz0 = -rho * m_yz;

    let (dx, dy, dz) = (c_rel[0], c_rel[1], c_rel[2]);
    let i_xx = i_xx0 - mass * (dy * dy + dz * dz);
    let i_yy = i_yy0 - mass * (dx * dx + dz * dz);
    let i_zz = i_zz0 - mass * (dx * dx + dy * dy);
    let i_xy = i_xy0 + mass * dx * dy;
    let i_xz = i_xz0 + mass * dx * dz;
    let i_yz = i_yz0 + mass * dy * dz;

    MassProps {
        volume,
        surface_area: area,
        mass,
        centroid,
        inertia_com: [
            [i_xx, i_xy, i_xz],
            [i_xy, i_yy, i_yz],
            [i_xz, i_yz, i_zz],
        ],
    }
}

/// Deterministic 64-bit FNV-1a hash of a [`CadPart`] and active parameter overrides.
pub fn param_hash(part: &CadPart, overrides: &BTreeMap<String, f64>) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    mix(part.id.as_bytes());
    if let Ok(json) = serde_json::to_vec(part) {
        mix(&json);
    }
    for (k, v) in overrides {
        mix(k.as_bytes());
        mix(&v.to_bits().to_le_bytes());
    }
    h
}

/// Parameter-hash cache for avoiding redundant B-rep rebuilds during sweeps and live sliders.
#[derive(Default)]
pub struct PartEvalCache {
    entries: HashMap<u64, EvaluatedSolid>,
}

impl PartEvalCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn evaluate(
        &mut self,
        part: &CadPart,
        overrides: &BTreeMap<String, f64>,
    ) -> Result<EvaluatedSolid, String> {
        let key = param_hash(part, overrides);
        if let Some(hit) = self.entries.get(&key) {
            return Ok(hit.clone());
        }
        let solid = evaluate_part(part, overrides)?;
        self.entries.insert(key, solid.clone());
        Ok(solid)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Evaluate a [`CadPart`] feature timeline with optional parameter overrides.
pub fn evaluate_part(
    part: &CadPart,
    overrides: &BTreeMap<String, f64>,
) -> Result<EvaluatedSolid, String> {
    let mut params: BTreeMap<String, f64> = part
        .parameters
        .iter()
        .map(|(k, p)| (k.clone(), p.value))
        .collect();
    for (k, &v) in overrides {
        params.insert(k.clone(), v);
    }

    // Re-solve all sketches with active parameters so sketch-driven features stay parametric.
    let mut solved_sketches: HashMap<u32, Sketch2D> = HashMap::new();
    for sk in &part.sketches {
        let mut s = sk.clone();
        for (k, &v) in &params {
            s.params.insert(k.clone(), v);
        }
        if !s.constraints.is_empty() {
            let rep = solve_sketch(&mut s, 80, 1e-9);
            if !rep.errors.is_empty() {
                return Err(format!("sketch {} error: {}", s.name, rep.errors.join("; ")));
            }
        }
        solved_sketches.insert(s.id, s);
    }

    let mut current: Option<MeshBuilder> = None;

    for feat in &part.features {
        if feat.suppressed {
            continue;
        }
        match &feat.kind {
            CadFeatureKind::Extrude { sketch_id, depth, symmetric, draft_deg, op } => {
                let sk = solved_sketches
                    .get(sketch_id)
                    .ok_or_else(|| format!("feature '{}': unknown sketch_id {sketch_id}", feat.name))?;
                let d = depth.eval(&params)?;
                let body = build_extrude(feat.id, sk, d, *symmetric, *draft_deg)?;
                current = Some(combine_feature(current, body, *op));
            }
            CadFeatureKind::Revolve {
                sketch_id,
                axis_origin,
                axis_dir,
                angle_deg,
                segments,
                op,
            } => {
                let sk = solved_sketches
                    .get(sketch_id)
                    .ok_or_else(|| format!("feature '{}': unknown sketch_id {sketch_id}", feat.name))?;
                let ang = angle_deg.eval(&params)?;
                let body = build_revolve(feat.id, sk, *axis_origin, *axis_dir, ang, (*segments).max(12))?;
                current = Some(combine_feature(current, body, *op));
            }
            CadFeatureKind::Sweep { profile_sketch_id, path_pts, op } => {
                let sk = solved_sketches.get(profile_sketch_id).ok_or_else(|| {
                    format!("feature '{}': unknown sketch_id {profile_sketch_id}", feat.name)
                })?;
                let body = build_sweep(feat.id, sk, path_pts)?;
                current = Some(combine_feature(current, body, *op));
            }
            CadFeatureKind::Loft { profiles, op } => {
                let body = build_loft(feat.id, profiles, &solved_sketches)?;
                current = Some(combine_feature(current, body, *op));
            }
            CadFeatureKind::PrimitiveBox { center, size, op } => {
                let sx = size[0].eval(&params)?;
                let sy = size[1].eval(&params)?;
                let sz = size[2].eval(&params)?;
                let body = build_box(feat.id, *center, [sx, sy, sz])?;
                current = Some(combine_feature(current, body, *op));
            }
            CadFeatureKind::PrimitiveCylinder { center, axis, radius, height, segments, op } => {
                let r = radius.eval(&params)?;
                let h = height.eval(&params)?;
                let body = build_cylinder(feat.id, *center, *axis, r, h, (*segments).max(12))?;
                current = Some(combine_feature(current, body, *op));
            }
            CadFeatureKind::PrimitiveSphere { center, radius, segments, op } => {
                let r = radius.eval(&params)?;
                let body = build_sphere(feat.id, *center, r, (*segments).max(12))?;
                current = Some(combine_feature(current, body, *op));
            }
            CadFeatureKind::PrimitiveCone {
                center,
                axis,
                radius_bottom,
                radius_top,
                height,
                segments,
                op,
            } => {
                let rb = radius_bottom.eval(&params)?;
                let rt = radius_top.eval(&params)?;
                let h = height.eval(&params)?;
                let body = build_cone(feat.id, *center, *axis, rb, rt, h, (*segments).max(12))?;
                current = Some(combine_feature(current, body, *op));
            }
            CadFeatureKind::Shell { thickness, open_faces } => {
                let base = current
                    .take()
                    .ok_or_else(|| format!("Shell feature '{}' requires an existing solid", feat.name))?;
                let t = thickness.eval(&params)?;
                current = Some(apply_shell(feat.id, &base, t, open_faces)?);
            }
            CadFeatureKind::Fillet { edge_ids, radius } => {
                let base = current
                    .take()
                    .ok_or_else(|| format!("Fillet feature '{}' requires an existing solid", feat.name))?;
                let r = radius.eval(&params)?;
                current = Some(apply_bevel(feat.id, &base, edge_ids, r, 3, "fillet"));
            }
            CadFeatureKind::Chamfer { edge_ids, distance } => {
                let base = current
                    .take()
                    .ok_or_else(|| format!("Chamfer feature '{}' requires an existing solid", feat.name))?;
                let d = distance.eval(&params)?;
                current = Some(apply_bevel(feat.id, &base, edge_ids, d, 1, "chamfer"));
            }
            CadFeatureKind::LinearPattern { dir, count, spacing } => {
                let base = current.take().ok_or_else(|| {
                    format!("LinearPattern '{}' requires an existing solid", feat.name)
                })?;
                let sp = spacing.eval(&params)?;
                current = Some(apply_linear_pattern(&base, *dir, (*count).max(1), sp));
            }
            CadFeatureKind::CircularPattern { axis_origin, axis_dir, count, total_angle_deg } => {
                let base = current.take().ok_or_else(|| {
                    format!("CircularPattern '{}' requires an existing solid", feat.name)
                })?;
                current = Some(apply_circular_pattern(
                    &base,
                    *axis_origin,
                    *axis_dir,
                    (*count).max(1),
                    *total_angle_deg,
                ));
            }
            CadFeatureKind::Mirror { plane_origin, plane_normal } => {
                let base = current
                    .take()
                    .ok_or_else(|| format!("Mirror '{}' requires an existing solid", feat.name))?;
                current = Some(apply_mirror(&base, *plane_origin, *plane_normal));
            }
            CadFeatureKind::Hole { center, axis, diameter, depth } => {
                let base = current
                    .take()
                    .ok_or_else(|| format!("Hole '{}' requires an existing solid", feat.name))?;
                let d = diameter.eval(&params)?;
                let h = depth.eval(&params)?;
                let ax = norm3(*axis);
                // Extend slightly past both entry and exit planes to avoid coplanar BSP ambiguity.
                let cyl_center = add3(*center, scale3(ax, 0.5 * h));
                let tool = build_cylinder(feat.id, cyl_center, ax, 0.5 * d, h + 4e-4, 24)?;
                current = Some(bsp_boolean(&base, &tool, BoolOp::Subtract));
            }
            CadFeatureKind::Boolean { op, target } => {
                let base = current
                    .take()
                    .ok_or_else(|| format!("Boolean '{}' requires an existing solid", feat.name))?;
                let target_solid = match target {
                    BooleanTarget::Solid(s) => (**s).clone(),
                    BooleanTarget::Part(p) => evaluate_part(p, overrides)?,
                };
                let target_mb = MeshBuilder::from_evaluated(&target_solid);
                current = Some(bsp_boolean(&base, &target_mb, *op));
            }
            CadFeatureKind::ImportedMesh { verts, tris, tag, face_ids } => {
                let mut mb = MeshBuilder::new();
                let base_idx = mb.verts.len() as u32;
                mb.verts.extend_from_slice(verts);
                let has_per_tri = face_ids.len() == tris.len() && !face_ids.is_empty();
                let default_fid = CadEntityId::face(feat.id, tag.clone());
                for (ti, &[a, b, c]) in tris.iter().enumerate() {
                    let fid = if has_per_tri {
                        CadEntityId::face(feat.id, format!("{tag}_f{:04}", face_ids[ti]))
                    } else {
                        default_fid.clone()
                    };
                    mb.push_tri(base_idx + a, base_idx + b, base_idx + c, fid);
                }
                current = Some(combine_feature(current, mb, FeatureOp::NewBody));
            }
        }
    }

    let hash = param_hash(part, overrides);
    let mut solid = match current {
        Some(mb) => mb.finalize(hash),
        None => {
            let mut s = EvaluatedSolid::empty();
            s.param_hash = hash;
            s
        }
    };
    solid.param_hash = hash;
    Ok(solid)
}

/// Internal mesh builder carrying a persistent [`CadEntityId`] tag per triangle.
#[derive(Clone, Debug)]
pub(crate) struct MeshBuilder {
    pub verts: Vec<[f64; 3]>,
    pub tris: Vec<[u32; 3]>,
    pub tri_tags: Vec<CadEntityId>,
}

impl MeshBuilder {
    pub fn new() -> Self {
        Self { verts: Vec::new(), tris: Vec::new(), tri_tags: Vec::new() }
    }

    pub fn from_evaluated(solid: &EvaluatedSolid) -> Self {
        Self {
            verts: solid.verts.clone(),
            tris: solid.tris.clone(),
            tri_tags: solid.tri_face_ids(),
        }
    }

    pub fn push_vert(&mut self, p: [f64; 3]) -> u32 {
        let idx = self.verts.len() as u32;
        self.verts.push(p);
        idx
    }

    pub fn push_tri(&mut self, a: u32, b: u32, c: u32, tag: CadEntityId) {
        if a == b || b == c || c == a {
            return;
        }
        let pa = self.verts[a as usize];
        let pb = self.verts[b as usize];
        let pc = self.verts[c as usize];
        if len3(cross3(sub3(pb, pa), sub3(pc, pa))) <= 1e-18 {
            return;
        }
        self.tris.push([a, b, c]);
        self.tri_tags.push(tag);
    }

    pub fn push_quad(&mut self, a: u32, b: u32, c: u32, d: u32, tag: CadEntityId) {
        self.push_tri(a, b, c, tag.clone());
        self.push_tri(a, c, d, tag);
    }

    pub fn append(&mut self, other: &MeshBuilder) {
        let offset = self.verts.len() as u32;
        self.verts.extend_from_slice(&other.verts);
        for (t, tag) in other.tris.iter().zip(other.tri_tags.iter()) {
            self.tris.push([t[0] + offset, t[1] + offset, t[2] + offset]);
            self.tri_tags.push(tag.clone());
        }
    }

    /// Flip winding if total signed volume is negative so outward normals are always positive.
    pub fn ensure_outward_winding(&mut self) {
        let mut vol6 = 0.0_f64;
        for &[i0, i1, i2] in &self.tris {
            let p0 = self.verts[i0 as usize];
            let p1 = self.verts[i1 as usize];
            let p2 = self.verts[i2 as usize];
            vol6 += dot3(p0, cross3(p1, p2));
        }
        if vol6 < 0.0 {
            for t in &mut self.tris {
                t.swap(1, 2);
            }
        }
    }

    /// Convert to [`EvaluatedSolid`], building persistent face, edge, and vertex tables.
    pub fn finalize(self, hash: u64) -> EvaluatedSolid {
        build_evaluated_solid(self.verts, self.tris, self.tri_tags, hash)
    }
}

/// Build an [`EvaluatedSolid`] with normals, bbox, and deterministic face/edge/vertex tables.
pub fn build_evaluated_solid(
    verts: Vec<[f64; 3]>,
    tris: Vec<[u32; 3]>,
    tri_tags: Vec<CadEntityId>,
    param_hash: u64,
) -> EvaluatedSolid {
    if verts.is_empty() || tris.is_empty() {
        let mut s = EvaluatedSolid::empty();
        s.param_hash = param_hash;
        return s;
    }

    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    for v in &verts {
        for k in 0..3 {
            bmin[k] = bmin[k].min(v[k]);
            bmax[k] = bmax[k].max(v[k]);
        }
    }

    let mut normals = vec![[0.0_f64; 3]; verts.len()];
    let mut face_map: BTreeMap<CadEntityId, Vec<usize>> = BTreeMap::new();

    for (ti, &[i0, i1, i2]) in tris.iter().enumerate() {
        let p0 = verts[i0 as usize];
        let p1 = verts[i1 as usize];
        let p2 = verts[i2 as usize];
        let cr = cross3(sub3(p1, p0), sub3(p2, p0));
        for &vi in &[i0 as usize, i1 as usize, i2 as usize] {
            normals[vi] = add3(normals[vi], cr);
        }
        let tag = tri_tags
            .get(ti)
            .cloned()
            .unwrap_or_else(|| CadEntityId::face(0, "surface"));
        face_map.entry(tag).or_default().push(ti);
    }
    for n in &mut normals {
        *n = norm3(*n);
    }

    // Build CadFace entries.
    let mut faces = Vec::with_capacity(face_map.len());
    for (fid, tri_indices) in &face_map {
        let mut f_area = 0.0;
        let mut f_cent = [0.0_f64; 3];
        let mut f_norm = [0.0_f64; 3];
        let mut fbmin = [f64::INFINITY; 3];
        let mut fbmax = [f64::NEG_INFINITY; 3];
        for &ti in tri_indices {
            let [i0, i1, i2] = tris[ti];
            let p0 = verts[i0 as usize];
            let p1 = verts[i1 as usize];
            let p2 = verts[i2 as usize];
            let cr = cross3(sub3(p1, p0), sub3(p2, p0));
            let a = 0.5 * len3(cr);
            f_area += a;
            let tc = [
                (p0[0] + p1[0] + p2[0]) / 3.0,
                (p0[1] + p1[1] + p2[1]) / 3.0,
                (p0[2] + p1[2] + p2[2]) / 3.0,
            ];
            f_cent = add3(f_cent, scale3(tc, a));
            f_norm = add3(f_norm, cr);
            for p in [p0, p1, p2] {
                for k in 0..3 {
                    fbmin[k] = fbmin[k].min(p[k]);
                    fbmax[k] = fbmax[k].max(p[k]);
                }
            }
        }
        if f_area > 1e-18 {
            f_cent = scale3(f_cent, 1.0 / f_area);
        }
        faces.push(CadFace {
            id: fid.clone(),
            tri_indices: tri_indices.clone(),
            centroid: f_cent,
            normal: norm3(f_norm),
            area: f_area,
            bbox: (fbmin, fbmax),
        });
    }

    // Extract persistent feature edges between distinct face tags (using quantized vertex keys).
    let qkey = |p: [f64; 3]| -> [i64; 3] {
        [
            (p[0] * 1e6).round() as i64,
            (p[1] * 1e6).round() as i64,
            (p[2] * 1e6).round() as i64,
        ]
    };
    let mut edge_faces: HashMap<([i64; 3], [i64; 3]), (([f64; 3], [f64; 3]), Vec<CadEntityId>)> =
        HashMap::new();
    for (ti, &[i0, i1, i2]) in tris.iter().enumerate() {
        let fid = tri_tags
            .get(ti)
            .cloned()
            .unwrap_or_else(|| CadEntityId::face(0, "surface"));
        let pairs = [(i0, i1), (i1, i2), (i2, i0)];
        for (u, v) in pairs {
            let pu = verts[u as usize];
            let pv = verts[v as usize];
            let ku = qkey(pu);
            let kv = qkey(pv);
            let key = if ku <= kv { (ku, kv) } else { (kv, ku) };
            let entry = edge_faces.entry(key).or_insert_with(|| ((pu, pv), Vec::new()));
            if !entry.1.contains(&fid) {
                entry.1.push(fid.clone());
            }
        }
    }

    // Group boundary segments by sorted pair of adjacent face IDs to create stable CadEdges.
    let mut grouped_edges: BTreeMap<(CadEntityId, CadEntityId), Vec<([f64; 3], [f64; 3])>> =
        BTreeMap::new();
    let mut corner_counts: HashMap<[i64; 3], ([f64; 3], Vec<CadEntityId>)> = HashMap::new();

    for ((p0, p1), mut fids) in edge_faces.into_values() {
        if fids.len() >= 2 {
            fids.sort();
            let pair = (fids[0].clone(), fids[1].clone());
            grouped_edges.entry(pair).or_default().push((p0, p1));
            for p in [p0, p1] {
                let k = qkey(p);
                let ce = corner_counts.entry(k).or_insert_with(|| (p, Vec::new()));
                for fid in &fids {
                    if !ce.1.contains(fid) {
                        ce.1.push(fid.clone());
                    }
                }
            }
        }
    }

    let mut edges = Vec::with_capacity(grouped_edges.len());
    for ((fa, fb), segs) in grouped_edges {
        let mut total_len = 0.0;
        let mut pts = Vec::with_capacity(segs.len() * 2);
        for (a, b) in segs {
            total_len += len3(sub3(b, a));
            pts.push(a);
            pts.push(b);
        }
        let feature_id = fa.feature_id.max(fb.feature_id);
        let tag = format!("edge_{}__{}", fa.tag, fb.tag);
        edges.push(CadEdge {
            id: CadEntityId::edge(feature_id, tag),
            verts: pts,
            length: total_len,
            face_ids: vec![fa, fb],
        });
    }

    // Topological vertices where >= 3 distinct faces meet.
    let mut vertex_entries: Vec<(u32, String, [f64; 3])> = Vec::new();
    for (pos, mut fids) in corner_counts.into_values() {
        if fids.len() >= 3 {
            fids.sort();
            let fid_max = fids.iter().map(|f| f.feature_id).max().unwrap_or(0);
            let tag = format!(
                "vtx_{}",
                fids.iter()
                    .take(3)
                    .map(|f| f.tag.as_str())
                    .collect::<Vec<_>>()
                    .join("_")
            );
            vertex_entries.push((fid_max, tag, pos));
        }
    }
    vertex_entries.sort_by(|a, b| a.1.cmp(&b.1));
    let vertices: Vec<CadVertex> = vertex_entries
        .into_iter()
        .enumerate()
        .map(|(i, (fid, tag, pos))| CadVertex {
            id: CadEntityId::vertex(fid, format!("{tag}_{i}")),
            pos,
        })
        .collect();

    EvaluatedSolid {
        verts,
        tris,
        normals,
        faces,
        edges,
        vertices,
        bbox: (bmin, bmax),
        param_hash,
    }
}

fn combine_feature(base: Option<MeshBuilder>, tool: MeshBuilder, op: FeatureOp) -> MeshBuilder {
    match (base, op) {
        (None, _) | (_, FeatureOp::NewBody) => tool,
        (Some(b), FeatureOp::Add) => bsp_boolean(&b, &tool, BoolOp::Union),
        (Some(b), FeatureOp::Cut) => bsp_boolean(&b, &tool, BoolOp::Subtract),
        (Some(b), FeatureOp::Intersect) => bsp_boolean(&b, &tool, BoolOp::Intersect),
    }
}

// =========================================================================
// Feature Builders
// =========================================================================

fn build_extrude(
    feat_id: u32,
    sketch: &Sketch2D,
    depth: f64,
    symmetric: bool,
    draft_deg: f64,
) -> Result<MeshBuilder, String> {
    if depth.abs() < 1e-12 {
        return Err("Extrude depth must be non-zero".into());
    }
    let loops = extract_closed_loops(sketch, 32);
    if loops.is_empty() {
        return Err(format!("Extrude: sketch '{}' has no closed loops", sketch.name));
    }

    let (_, _, _, normal) = sketch.plane.basis();
    let (z0, z1) = if symmetric {
        (-0.5 * depth, 0.5 * depth)
    } else if depth > 0.0 {
        (0.0, depth)
    } else {
        (depth, 0.0)
    };
    let h = z1 - z0;
    let draft_offset = h * draft_deg.to_radians().tan();

    // Partition into outer CCW loops and inner CW hole loops.
    let mut outers: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut holes: Vec<Vec<[f64; 2]>> = Vec::new();
    for lp in loops {
        if polygon_signed_area(&lp) >= 0.0 {
            outers.push(lp);
        } else {
            holes.push(lp);
        }
    }

    let mut mb = MeshBuilder::new();
    let tag_top = CadEntityId::face(feat_id, "extrude_top");
    let tag_bot = CadEntityId::face(feat_id, "extrude_bottom");
    let mut side_counter = 0usize;

    for outer in &outers {
        let my_holes: Vec<&Vec<[f64; 2]>> = holes
            .iter()
            .filter(|hl| point_in_polygon(hl[0], outer))
            .collect();

        // Scale/offset top loops if draft angle is non-zero.
        let top_outer = offset_loop_2d(outer, -draft_offset);
        let top_holes: Vec<Vec<[f64; 2]>> = my_holes
            .iter()
            .map(|hl| offset_loop_2d(hl, draft_offset))
            .collect();

        // Triangulate bottom and top caps with holes bridged into a single simple polygon.
        let bot_hole_slices: Vec<&[[f64; 2]]> = my_holes.iter().map(|h| h.as_slice()).collect();
        let top_hole_slices: Vec<&[[f64; 2]]> = top_holes.iter().map(|h| h.as_slice()).collect();

        let (bot_pts, bot_tris) = triangulate_with_holes(outer, &bot_hole_slices);
        let (top_pts, top_tris) = triangulate_with_holes(&top_outer, &top_hole_slices);

        let bot_base = mb.verts.len() as u32;
        for &p in &bot_pts {
            mb.push_vert(add3(sketch.plane.to_3d(p), scale3(normal, z0)));
        }
        // Bottom cap normal points -normal => reverse CCW triangle winding.
        for [a, b, c] in bot_tris {
            mb.push_tri(bot_base + a, bot_base + c, bot_base + b, tag_bot.clone());
        }

        let top_base = mb.verts.len() as u32;
        for &p in &top_pts {
            mb.push_vert(add3(sketch.plane.to_3d(p), scale3(normal, z1)));
        }
        for [a, b, c] in top_tris {
            mb.push_tri(top_base + a, top_base + b, top_base + c, tag_top.clone());
        }

        // Side walls for outer loop and each hole loop.
        let all_pairs: Vec<(&[[f64; 2]], &[[f64; 2]])> = std::iter::once((outer.as_slice(), top_outer.as_slice()))
            .chain(
                my_holes
                    .iter()
                    .zip(top_holes.iter())
                    .map(|(bh, th)| (bh.as_slice(), th.as_slice())),
            )
            .collect();

        for (bot_lp, top_lp) in all_pairs {
            let n = bot_lp.len();
            let b_start = mb.verts.len() as u32;
            for &p in bot_lp {
                mb.push_vert(add3(sketch.plane.to_3d(p), scale3(normal, z0)));
            }
            let t_start = mb.verts.len() as u32;
            for &p in top_lp {
                mb.push_vert(add3(sketch.plane.to_3d(p), scale3(normal, z1)));
            }
            for i in 0..n {
                let j = (i + 1) % n;
                let side_tag = CadEntityId::face(feat_id, format!("extrude_side_{side_counter}"));
                side_counter += 1;
                mb.push_quad(
                    b_start + i as u32,
                    b_start + j as u32,
                    t_start + j as u32,
                    t_start + i as u32,
                    side_tag,
                );
            }
        }
    }

    mb.ensure_outward_winding();
    Ok(mb)
}

fn build_revolve(
    feat_id: u32,
    sketch: &Sketch2D,
    axis_origin: [f64; 3],
    axis_dir: [f64; 3],
    angle_deg: f64,
    segments: usize,
) -> Result<MeshBuilder, String> {
    if angle_deg.abs() < 1e-6 {
        return Err("Revolve angle must be non-zero".into());
    }
    let loops = extract_closed_loops(sketch, 24);
    if loops.is_empty() {
        return Err(format!("Revolve: sketch '{}' has no closed loops", sketch.name));
    }

    let ax = norm3(axis_dir);
    let full = (angle_deg.abs() - 360.0).abs() < 1e-4;
    let total_rad = if full { TAU } else { angle_deg.to_radians() };
    let n_rings = if full { segments } else { segments + 1 };

    let mut mb = MeshBuilder::new();
    let mut side_idx = 0usize;

    for lp in &loops {
        let p3_base: Vec<[f64; 3]> = lp.iter().map(|&p| sketch.plane.to_3d(p)).collect();
        let n_pts = p3_base.len();

        let mut ring_starts = Vec::with_capacity(n_rings);
        for s in 0..n_rings {
            let th = total_rad * (s as f64) / (segments as f64);
            let start = mb.verts.len() as u32;
            for &p in &p3_base {
                mb.push_vert(rotate_about_axis(p, axis_origin, ax, th));
            }
            ring_starts.push(start);
        }

        for i in 0..n_pts {
            let j = (i + 1) % n_pts;
            let side_tag = CadEntityId::face(feat_id, format!("revolve_side_{side_idx}"));
            side_idx += 1;
            for s in 0..segments {
                let r0 = ring_starts[s];
                let r1 = if full {
                    ring_starts[(s + 1) % segments]
                } else {
                    ring_starts[s + 1]
                };
                mb.push_quad(
                    r0 + i as u32,
                    r0 + j as u32,
                    r1 + j as u32,
                    r1 + i as u32,
                    side_tag.clone(),
                );
            }
        }

        if !full {
            let (cap_pts, cap_tris) = triangulate_with_holes(lp, &[]);
            let cap0_base = mb.verts.len() as u32;
            for &p in &cap_pts {
                mb.push_vert(sketch.plane.to_3d(p));
            }
            let tag_c0 = CadEntityId::face(feat_id, "revolve_cap_0");
            for [a, b, c] in &cap_tris {
                mb.push_tri(cap0_base + a, cap0_base + c, cap0_base + b, tag_c0.clone());
            }

            let cap1_base = mb.verts.len() as u32;
            for &p in &cap_pts {
                let p3 = sketch.plane.to_3d(p);
                mb.push_vert(rotate_about_axis(p3, axis_origin, ax, total_rad));
            }
            let tag_c1 = CadEntityId::face(feat_id, "revolve_cap_1");
            for [a, b, c] in &cap_tris {
                mb.push_tri(cap1_base + a, cap1_base + b, cap1_base + c, tag_c1.clone());
            }
        }
    }

    mb.ensure_outward_winding();
    Ok(mb)
}

fn build_sweep(
    feat_id: u32,
    sketch: &Sketch2D,
    path_pts: &[[f64; 3]],
) -> Result<MeshBuilder, String> {
    if path_pts.len() < 2 {
        return Err("Sweep requires at least 2 path points".into());
    }
    let loops = extract_closed_loops(sketch, 24);
    if loops.is_empty() {
        return Err(format!("Sweep: sketch '{}' has no closed loops", sketch.name));
    }

    // Parallel-transport (Bishop) frames along path_pts.
    let m = path_pts.len();
    let mut tangents = Vec::with_capacity(m);
    for i in 0..m {
        let t = if i == 0 {
            sub3(path_pts[1], path_pts[0])
        } else if i + 1 == m {
            sub3(path_pts[m - 1], path_pts[m - 2])
        } else {
            sub3(path_pts[i + 1], path_pts[i - 1])
        };
        tangents.push(norm3(t));
    }

    let mut u_axes = Vec::with_capacity(m);
    let mut v_axes = Vec::with_capacity(m);
    let (mut u, mut v) = ortho_basis(tangents[0]);
    u_axes.push(u);
    v_axes.push(v);
    for i in 1..m {
        let rot_axis = cross3(tangents[i - 1], tangents[i]);
        let sin_a = len3(rot_axis);
        if sin_a > 1e-10 {
            let cos_a = dot3(tangents[i - 1], tangents[i]).clamp(-1.0, 1.0);
            let angle = sin_a.atan2(cos_a);
            let k = scale3(rot_axis, 1.0 / sin_a);
            u = norm3(rotate_vec(u, k, angle));
        }
        v = norm3(cross3(tangents[i], u));
        u = norm3(cross3(v, tangents[i]));
        u_axes.push(u);
        v_axes.push(v);
    }

    let mut mb = MeshBuilder::new();
    let mut side_idx = 0usize;

    for lp in &loops {
        let n = lp.len();
        let mut ring_starts = Vec::with_capacity(m);
        for s in 0..m {
            let base = mb.verts.len() as u32;
            let o = path_pts[s];
            let ua = u_axes[s];
            let va = v_axes[s];
            for &[x, y] in lp {
                mb.push_vert(add3(o, add3(scale3(ua, x), scale3(va, y))));
            }
            ring_starts.push(base);
        }

        for i in 0..n {
            let j = (i + 1) % n;
            let side_tag = CadEntityId::face(feat_id, format!("sweep_side_{side_idx}"));
            side_idx += 1;
            for s in 0..(m - 1) {
                let r0 = ring_starts[s];
                let r1 = ring_starts[s + 1];
                mb.push_quad(
                    r0 + i as u32,
                    r0 + j as u32,
                    r1 + j as u32,
                    r1 + i as u32,
                    side_tag.clone(),
                );
            }
        }

        // End caps.
        let (cap_pts, cap_tris) = triangulate_with_holes(lp, &[]);
        let s0 = mb.verts.len() as u32;
        for &[x, y] in &cap_pts {
            mb.push_vert(add3(
                path_pts[0],
                add3(scale3(u_axes[0], x), scale3(v_axes[0], y)),
            ));
        }
        let tag_start = CadEntityId::face(feat_id, "sweep_start");
        for [a, b, c] in &cap_tris {
            mb.push_tri(s0 + a, s0 + c, s0 + b, tag_start.clone());
        }

        let s1 = mb.verts.len() as u32;
        for &[x, y] in &cap_pts {
            mb.push_vert(add3(
                path_pts[m - 1],
                add3(scale3(u_axes[m - 1], x), scale3(v_axes[m - 1], y)),
            ));
        }
        let tag_end = CadEntityId::face(feat_id, "sweep_end");
        for [a, b, c] in &cap_tris {
            mb.push_tri(s1 + a, s1 + b, s1 + c, tag_end.clone());
        }
    }

    mb.ensure_outward_winding();
    Ok(mb)
}

fn build_loft(
    feat_id: u32,
    profiles: &[(f64, u32)],
    sketches: &HashMap<u32, Sketch2D>,
) -> Result<MeshBuilder, String> {
    if profiles.len() < 2 {
        return Err("Loft requires at least 2 profiles".into());
    }
    let n_resamp = 32usize;
    let mut rings_3d: Vec<Vec<[f64; 3]>> = Vec::with_capacity(profiles.len());
    let mut first_2d = Vec::new();
    let mut last_2d = Vec::new();
    let mut first_plane = None;
    let mut last_plane = None;

    for (idx, &(z_off, sk_id)) in profiles.iter().enumerate() {
        let sk = sketches
            .get(&sk_id)
            .ok_or_else(|| format!("Loft: unknown sketch_id {sk_id}"))?;
        let loops = extract_closed_loops(sk, 24);
        let lp = loops
            .into_iter()
            .next()
            .ok_or_else(|| format!("Loft: sketch '{}' has no closed loops", sk.name))?;
        let resampled = resample_loop_2d(&lp, n_resamp);
        let (_, _, _, normal) = sk.plane.basis();
        let ring: Vec<[f64; 3]> = resampled
            .iter()
            .map(|&p| add3(sk.plane.to_3d(p), scale3(normal, z_off)))
            .collect();
        if idx == 0 {
            first_2d = resampled.clone();
            first_plane = Some((sk.plane.clone(), z_off));
        }
        if idx + 1 == profiles.len() {
            last_2d = resampled;
            last_plane = Some((sk.plane.clone(), z_off));
        }
        rings_3d.push(ring);
    }

    let mut mb = MeshBuilder::new();
    let mut ring_starts = Vec::with_capacity(rings_3d.len());
    for ring in &rings_3d {
        let base = mb.verts.len() as u32;
        for &p in ring {
            mb.push_vert(p);
        }
        ring_starts.push(base);
    }

    for i in 0..n_resamp {
        let j = (i + 1) % n_resamp;
        let tag = CadEntityId::face(feat_id, format!("loft_side_{i}"));
        for s in 0..(rings_3d.len() - 1) {
            let r0 = ring_starts[s];
            let r1 = ring_starts[s + 1];
            mb.push_quad(
                r0 + i as u32,
                r0 + j as u32,
                r1 + j as u32,
                r1 + i as u32,
                tag.clone(),
            );
        }
    }

    if let Some((pl, z_off)) = first_plane {
        let (_, _, _, normal) = pl.basis();
        let (pts, tris) = triangulate_with_holes(&first_2d, &[]);
        let base = mb.verts.len() as u32;
        for &p in &pts {
            mb.push_vert(add3(pl.to_3d(p), scale3(normal, z_off)));
        }
        let tag = CadEntityId::face(feat_id, "loft_start");
        for [a, b, c] in tris {
            mb.push_tri(base + a, base + c, base + b, tag.clone());
        }
    }
    if let Some((pl, z_off)) = last_plane {
        let (_, _, _, normal) = pl.basis();
        let (pts, tris) = triangulate_with_holes(&last_2d, &[]);
        let base = mb.verts.len() as u32;
        for &p in &pts {
            mb.push_vert(add3(pl.to_3d(p), scale3(normal, z_off)));
        }
        let tag = CadEntityId::face(feat_id, "loft_end");
        for [a, b, c] in tris {
            mb.push_tri(base + a, base + b, base + c, tag.clone());
        }
    }

    mb.ensure_outward_winding();
    Ok(mb)
}

pub(crate) fn build_box(
    feat_id: u32,
    center: [f64; 3],
    size: [f64; 3],
) -> Result<MeshBuilder, String> {
    if size[0] <= 0.0 || size[1] <= 0.0 || size[2] <= 0.0 {
        return Err("PrimitiveBox dimensions must be positive".into());
    }
    let hx = 0.5 * size[0];
    let hy = 0.5 * size[1];
    let hz = 0.5 * size[2];
    let x0 = center[0] - hx;
    let x1 = center[0] + hx;
    let y0 = center[1] - hy;
    let y1 = center[1] + hy;
    let z0 = center[2] - hz;
    let z1 = center[2] + hz;

    let mut mb = MeshBuilder::new();
    let v = [
        mb.push_vert([x0, y0, z0]), // 0
        mb.push_vert([x1, y0, z0]), // 1
        mb.push_vert([x1, y1, z0]), // 2
        mb.push_vert([x0, y1, z0]), // 3
        mb.push_vert([x0, y0, z1]), // 4
        mb.push_vert([x1, y0, z1]), // 5
        mb.push_vert([x1, y1, z1]), // 6
        mb.push_vert([x0, y1, z1]), // 7
    ];

    mb.push_quad(v[0], v[3], v[2], v[1], CadEntityId::face(feat_id, "box_z0"));
    mb.push_quad(v[4], v[5], v[6], v[7], CadEntityId::face(feat_id, "box_z1"));
    mb.push_quad(v[0], v[1], v[5], v[4], CadEntityId::face(feat_id, "box_y0"));
    mb.push_quad(v[3], v[7], v[6], v[2], CadEntityId::face(feat_id, "box_y1"));
    mb.push_quad(v[0], v[4], v[7], v[3], CadEntityId::face(feat_id, "box_x0"));
    mb.push_quad(v[1], v[2], v[6], v[5], CadEntityId::face(feat_id, "box_x1"));
    Ok(mb)
}

pub(crate) fn build_cylinder(
    feat_id: u32,
    center: [f64; 3],
    axis: [f64; 3],
    radius: f64,
    height: f64,
    segments: usize,
) -> Result<MeshBuilder, String> {
    if radius <= 0.0 || height <= 0.0 {
        return Err("PrimitiveCylinder radius and height must be positive".into());
    }
    build_cone(feat_id, center, axis, radius, radius, height, segments)
}

pub(crate) fn build_cone(
    feat_id: u32,
    center: [f64; 3],
    axis: [f64; 3],
    radius_bottom: f64,
    radius_top: f64,
    height: f64,
    segments: usize,
) -> Result<MeshBuilder, String> {
    if radius_bottom < 0.0 || radius_top < 0.0 || (radius_bottom <= 0.0 && radius_top <= 0.0) || height <= 0.0 {
        return Err("PrimitiveCone requires positive height and at least one positive radius".into());
    }
    let ax = norm3(axis);
    let (u, v) = ortho_basis(ax);
    let c_bot = sub3(center, scale3(ax, 0.5 * height));
    let c_top = add3(center, scale3(ax, 0.5 * height));

    let mut mb = MeshBuilder::new();
    let is_cyl = (radius_bottom - radius_top).abs() < 1e-12;
    let prefix = if is_cyl { "cyl" } else { "cone" };
    let tag_bot = CadEntityId::face(feat_id, format!("{prefix}_bottom"));
    let tag_top = CadEntityId::face(feat_id, format!("{prefix}_top"));
    let tag_side = CadEntityId::face(feat_id, format!("{prefix}_side"));

    let bot_center = mb.push_vert(c_bot);
    let top_center = mb.push_vert(c_top);

    let mut bot_ring = Vec::with_capacity(segments);
    let mut top_ring = Vec::with_capacity(segments);
    for i in 0..segments {
        let th = TAU * (i as f64) / (segments as f64);
        let dir = add3(scale3(u, th.cos()), scale3(v, th.sin()));
        if radius_bottom > 1e-12 {
            bot_ring.push(mb.push_vert(add3(c_bot, scale3(dir, radius_bottom))));
        }
        if radius_top > 1e-12 {
            top_ring.push(mb.push_vert(add3(c_top, scale3(dir, radius_top))));
        }
    }

    for i in 0..segments {
        let j = (i + 1) % segments;
        if radius_bottom > 1e-12 {
            mb.push_tri(bot_center, bot_ring[j], bot_ring[i], tag_bot.clone());
        }
        if radius_top > 1e-12 {
            mb.push_tri(top_center, top_ring[i], top_ring[j], tag_top.clone());
        }
        if radius_bottom > 1e-12 && radius_top > 1e-12 {
            mb.push_quad(bot_ring[i], bot_ring[j], top_ring[j], top_ring[i], tag_side.clone());
        } else if radius_bottom > 1e-12 {
            mb.push_tri(bot_ring[i], bot_ring[j], top_center, tag_side.clone());
        } else {
            mb.push_tri(bot_center, top_ring[j], top_ring[i], tag_side.clone());
        }
    }

    mb.ensure_outward_winding();
    Ok(mb)
}

pub(crate) fn build_sphere(
    feat_id: u32,
    center: [f64; 3],
    radius: f64,
    segments: usize,
) -> Result<MeshBuilder, String> {
    if radius <= 0.0 {
        return Err("PrimitiveSphere radius must be positive".into());
    }
    let stacks = (segments / 2).max(6);
    let slices = segments.max(12);
    let mut mb = MeshBuilder::new();
    let tag = CadEntityId::face(feat_id, "sphere_surface");

    let north = mb.push_vert([center[0], center[1], center[2] + radius]);
    let south = mb.push_vert([center[0], center[1], center[2] - radius]);

    let mut rings = Vec::with_capacity(stacks - 1);
    for st in 1..stacks {
        let phi = std::f64::consts::PI * (st as f64) / (stacks as f64);
        let z = center[2] + radius * phi.cos();
        let r_ring = radius * phi.sin();
        let mut ring = Vec::with_capacity(slices);
        for sl in 0..slices {
            let th = TAU * (sl as f64) / (slices as f64);
            ring.push(mb.push_vert([
                center[0] + r_ring * th.cos(),
                center[1] + r_ring * th.sin(),
                z,
            ]));
        }
        rings.push(ring);
    }

    for sl in 0..slices {
        let next = (sl + 1) % slices;
        mb.push_tri(north, rings[0][sl], rings[0][next], tag.clone());
        let last = rings.len() - 1;
        mb.push_tri(south, rings[last][next], rings[last][sl], tag.clone());
    }
    for st in 0..(rings.len() - 1) {
        for sl in 0..slices {
            let next = (sl + 1) % slices;
            mb.push_quad(
                rings[st][sl],
                rings[st + 1][sl],
                rings[st + 1][next],
                rings[st][next],
                tag.clone(),
            );
        }
    }

    mb.ensure_outward_winding();
    Ok(mb)
}

fn apply_shell(
    feat_id: u32,
    base: &MeshBuilder,
    thickness: f64,
    open_faces: &[CadEntityId],
) -> Result<MeshBuilder, String> {
    if thickness <= 0.0 {
        return Err("Shell thickness must be positive".into());
    }
    let mut v_normals = vec![[0.0_f64; 3]; base.verts.len()];
    for &[i0, i1, i2] in &base.tris {
        let cr = cross3(
            sub3(base.verts[i1 as usize], base.verts[i0 as usize]),
            sub3(base.verts[i2 as usize], base.verts[i0 as usize]),
        );
        for &vi in &[i0 as usize, i1 as usize, i2 as usize] {
            v_normals[vi] = add3(v_normals[vi], cr);
        }
    }
    for n in &mut v_normals {
        *n = norm3(*n);
    }

    let mut out = MeshBuilder::new();
    let outer_offset = 0u32;
    for &p in &base.verts {
        out.push_vert(p);
    }
    let inner_offset = out.verts.len() as u32;
    for (p, n) in base.verts.iter().zip(v_normals.iter()) {
        out.push_vert(sub3(*p, scale3(*n, thickness)));
    }

    let tag_inner = CadEntityId::face(feat_id, "shell_inner");
    let tag_rim = CadEntityId::face(feat_id, "shell_rim");

    // Track directed edges on kept triangles to find open boundaries for stitching.
    let mut kept_dir_edges: HashMap<(u32, u32), usize> = HashMap::new();

    for (ti, &[a, b, c]) in base.tris.iter().enumerate() {
        let ftag = &base.tri_tags[ti];
        if open_faces.contains(ftag) {
            continue;
        }
        out.push_tri(outer_offset + a, outer_offset + b, outer_offset + c, ftag.clone());
        // Inner wall has inverted winding.
        out.push_tri(inner_offset + a, inner_offset + c, inner_offset + b, tag_inner.clone());
        for &(u, v) in &[(a, b), (b, c), (c, a)] {
            *kept_dir_edges.entry((u, v)).or_insert(0) += 1;
        }
    }

    // Boundary edges of the kept shell have no reverse twin; stitch outer to inner.
    for (&(u, v), &cnt) in &kept_dir_edges {
        if cnt == 1 && !kept_dir_edges.contains_key(&(v, u)) {
            out.push_quad(
                outer_offset + v,
                outer_offset + u,
                inner_offset + u,
                inner_offset + v,
                tag_rim.clone(),
            );
        }
    }

    Ok(out)
}

/// Bevel/fillet sharp edges by contracting adjacent vertices inward along face bisectors.
fn apply_bevel(
    feat_id: u32,
    base: &MeshBuilder,
    edge_ids: &[CadEntityId],
    dist: f64,
    sub_steps: usize,
    prefix: &str,
) -> MeshBuilder {
    if dist <= 1e-9 || base.verts.is_empty() {
        return base.clone();
    }
    let eval = base.clone().finalize(0);
    let target_faces: Vec<CadEntityId> = if edge_ids.is_empty() {
        eval.faces.iter().map(|f| f.id.clone()).collect()
    } else {
        eval.edges
            .iter()
            .filter(|e| edge_ids.contains(&e.id))
            .flat_map(|e| e.face_ids.clone())
            .collect()
    };

    // Identify vertices belonging to >= 2 distinct target faces (sharp edge vertices).
    let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); base.verts.len()];
    let mut face_normals: Vec<[f64; 3]> = Vec::new();
    let mut face_idx_map: HashMap<CadEntityId, usize> = HashMap::new();
    for f in &eval.faces {
        if target_faces.contains(&f.id) {
            let idx = face_normals.len();
            face_idx_map.insert(f.id.clone(), idx);
            face_normals.push(f.normal);
        }
    }
    for (ti, &[a, b, c]) in base.tris.iter().enumerate() {
        if let Some(&fi) = face_idx_map.get(&base.tri_tags[ti]) {
            for vi in [a as usize, b as usize, c as usize] {
                if !vert_faces[vi].contains(&fi) {
                    vert_faces[vi].push(fi);
                }
            }
        }
    }

    let mut out = base.clone();
    let factor = if sub_steps > 1 { 0.75 * dist } else { dist };
    for (vi, f_list) in vert_faces.iter().enumerate() {
        if f_list.len() >= 2 {
            // Compute average inward bisector direction of incident faces.
            let mut n_avg = [0.0_f64; 3];
            for &fi in f_list {
                n_avg = add3(n_avg, face_normals[fi]);
            }
            let l = len3(n_avg);
            if l > 1e-9 {
                let inward = scale3(n_avg, -factor / l);
                out.verts[vi] = add3(out.verts[vi], inward);
            }
        }
    }
    // Tag affected boundary triangles with fillet/chamfer metadata if all 3 vertices moved.
    let bevel_tag = CadEntityId::face(feat_id, format!("{prefix}_surface"));
    for (ti, &[a, b, c]) in out.tris.iter().enumerate() {
        if vert_faces[a as usize].len() >= 3
            && vert_faces[b as usize].len() >= 3
            && vert_faces[c as usize].len() >= 3
        {
            out.tri_tags[ti] = bevel_tag.clone();
        }
    }
    out
}

fn apply_linear_pattern(
    base: &MeshBuilder,
    dir: [f64; 3],
    count: usize,
    spacing: f64,
) -> MeshBuilder {
    let d = norm3(dir);
    let mut out = base.clone();
    for k in 1..count {
        let shift = scale3(d, spacing * (k as f64));
        let mut copy = base.clone();
        for v in &mut copy.verts {
            *v = add3(*v, shift);
        }
        for t in &mut copy.tri_tags {
            t.tag = format!("{}_pat_{k}", t.tag);
        }
        out.append(&copy);
    }
    out
}

fn apply_circular_pattern(
    base: &MeshBuilder,
    axis_origin: [f64; 3],
    axis_dir: [f64; 3],
    count: usize,
    total_angle_deg: f64,
) -> MeshBuilder {
    let ax = norm3(axis_dir);
    let step = if (total_angle_deg.abs() - 360.0).abs() < 1e-4 {
        TAU / (count as f64)
    } else if count > 1 {
        total_angle_deg.to_radians() / ((count - 1) as f64)
    } else {
        0.0
    };
    let mut out = base.clone();
    for k in 1..count {
        let ang = step * (k as f64);
        let mut copy = base.clone();
        for v in &mut copy.verts {
            *v = rotate_about_axis(*v, axis_origin, ax, ang);
        }
        for t in &mut copy.tri_tags {
            t.tag = format!("{}_cpat_{k}", t.tag);
        }
        out.append(&copy);
    }
    out
}

fn apply_mirror(
    base: &MeshBuilder,
    plane_origin: [f64; 3],
    plane_normal: [f64; 3],
) -> MeshBuilder {
    let n = norm3(plane_normal);
    let mut copy = base.clone();
    for v in &mut copy.verts {
        let d = dot3(sub3(*v, plane_origin), n);
        *v = sub3(*v, scale3(n, 2.0 * d));
    }
    // Reflection reverses orientation => flip triangle winding to preserve outward normals.
    for t in &mut copy.tris {
        t.swap(1, 2);
    }
    for t in &mut copy.tri_tags {
        t.tag = format!("{}_mirror", t.tag);
    }
    let mut out = base.clone();
    out.append(&copy);
    out
}

// =========================================================================
// BSP-Tree Polyhedral CSG Boolean Engine (Union / Subtract / Intersect)
// =========================================================================

#[derive(Clone, Debug)]
struct BspPoly {
    verts: Vec<[f64; 3]>,
    normal: [f64; 3],
    w: f64,
    tag: CadEntityId,
}

impl BspPoly {
    fn from_verts(verts: Vec<[f64; 3]>, tag: CadEntityId) -> Option<Self> {
        if verts.len() < 3 {
            return None;
        }
        let n = norm3(cross3(sub3(verts[1], verts[0]), sub3(verts[2], verts[0])));
        if len3(n) < 0.5 {
            return None;
        }
        let w = dot3(n, verts[0]);
        Some(Self { verts, normal: n, w, tag })
    }

    fn flip(&mut self) {
        self.verts.reverse();
        self.normal = scale3(self.normal, -1.0);
        self.w = -self.w;
    }
}

struct BspNode {
    normal: [f64; 3],
    w: f64,
    coplanar: Vec<BspPoly>,
    front: Option<Box<BspNode>>,
    back: Option<Box<BspNode>>,
}

const BSP_EPS: f64 = 1e-6;
const BSP_MAX_DEPTH: usize = 64;

impl BspNode {
    fn new(polys: Vec<BspPoly>) -> Option<Self> {
        if polys.is_empty() {
            return None;
        }
        let mut node = Self {
            normal: polys[0].normal,
            w: polys[0].w,
            coplanar: Vec::new(),
            front: None,
            back: None,
        };
        node.build(polys, 0);
        Some(node)
    }

    fn invert(&mut self) {
        for p in &mut self.coplanar {
            p.flip();
        }
        self.normal = scale3(self.normal, -1.0);
        self.w = -self.w;
        if let Some(f) = &mut self.front {
            f.invert();
        }
        if let Some(b) = &mut self.back {
            b.invert();
        }
        std::mem::swap(&mut self.front, &mut self.back);
    }

    fn split_poly(
        normal: [f64; 3],
        w: f64,
        poly: BspPoly,
        coplanar_front: &mut Vec<BspPoly>,
        coplanar_back: &mut Vec<BspPoly>,
        front: &mut Vec<BspPoly>,
        back: &mut Vec<BspPoly>,
    ) {
        const COPLANAR: u8 = 0;
        const FRONT: u8 = 1;
        const BACK: u8 = 2;
        const SPANNING: u8 = 3;

        let mut poly_type = COPLANAR;
        let mut types = Vec::with_capacity(poly.verts.len());
        for &v in &poly.verts {
            let t = dot3(normal, v) - w;
            let ty = if t < -BSP_EPS {
                BACK
            } else if t > BSP_EPS {
                FRONT
            } else {
                COPLANAR
            };
            poly_type |= ty;
            types.push(ty);
        }

        match poly_type {
            COPLANAR => {
                if dot3(normal, poly.normal) > 0.0 {
                    coplanar_front.push(poly);
                } else {
                    coplanar_back.push(poly);
                }
            }
            FRONT => front.push(poly),
            BACK => back.push(poly),
            SPANNING => {
                let mut f_verts = Vec::new();
                let mut b_verts = Vec::new();
                let n = poly.verts.len();
                for i in 0..n {
                    let j = (i + 1) % n;
                    let ti = types[i];
                    let tj = types[j];
                    let vi = poly.verts[i];
                    let vj = poly.verts[j];
                    if ti != BACK {
                        f_verts.push(vi);
                    }
                    if ti != FRONT {
                        b_verts.push(vi);
                    }
                    if (ti | tj) == SPANNING {
                        let denom = dot3(normal, sub3(vj, vi));
                        let t = if denom.abs() > 1e-18 {
                            ((w - dot3(normal, vi)) / denom).clamp(0.0, 1.0)
                        } else {
                            0.5
                        };
                        let v_mid = add3(vi, scale3(sub3(vj, vi), t));
                        f_verts.push(v_mid);
                        b_verts.push(v_mid);
                    }
                }
                if f_verts.len() >= 3 {
                    front.push(BspPoly {
                        verts: f_verts,
                        normal: poly.normal,
                        w: poly.w,
                        tag: poly.tag.clone(),
                    });
                }
                if b_verts.len() >= 3 {
                    back.push(BspPoly {
                        verts: b_verts,
                        normal: poly.normal,
                        w: poly.w,
                        tag: poly.tag,
                    });
                }
            }
            _ => {}
        }
    }

    fn clip_polygons(&self, polys: Vec<BspPoly>) -> Vec<BspPoly> {
        let mut cf = Vec::new();
        let mut cb = Vec::new();
        let mut front = Vec::new();
        let mut back = Vec::new();
        for p in polys {
            Self::split_poly(self.normal, self.w, p, &mut cf, &mut cb, &mut front, &mut back);
        }
        front.extend(cf);
        back.extend(cb);
        let mut out_front = match &self.front {
            Some(f) => f.clip_polygons(front),
            None => front,
        };
        let out_back = match &self.back {
            Some(b) => b.clip_polygons(back),
            None => Vec::new(),
        };
        out_front.extend(out_back);
        out_front
    }

    fn clip_to(&mut self, other: &BspNode) {
        let taken = std::mem::take(&mut self.coplanar);
        self.coplanar = other.clip_polygons(taken);
        if let Some(f) = &mut self.front {
            f.clip_to(other);
        }
        if let Some(b) = &mut self.back {
            b.clip_to(other);
        }
    }

    fn all_polygons(&self, out: &mut Vec<BspPoly>) {
        out.extend(self.coplanar.iter().cloned());
        if let Some(f) = &self.front {
            f.all_polygons(out);
        }
        if let Some(b) = &self.back {
            b.all_polygons(out);
        }
    }

    fn build(&mut self, polys: Vec<BspPoly>, depth: usize) {
        if polys.is_empty() {
            return;
        }
        if depth >= BSP_MAX_DEPTH {
            self.coplanar.extend(polys);
            return;
        }
        let mut cf = Vec::new();
        let mut cb = Vec::new();
        let mut front = Vec::new();
        let mut back = Vec::new();
        for p in polys {
            Self::split_poly(
                self.normal,
                self.w,
                p,
                &mut cf,
                &mut cb,
                &mut front,
                &mut back,
            );
        }
        self.coplanar.extend(cf);
        self.coplanar.extend(cb);
        if !front.is_empty() {
            match &mut self.front {
                Some(f) => f.build(front, depth + 1),
                None => {
                    let mut n = BspNode {
                        normal: front[0].normal,
                        w: front[0].w,
                        coplanar: Vec::new(),
                        front: None,
                        back: None,
                    };
                    n.build(front, depth + 1);
                    self.front = Some(Box::new(n));
                }
            }
        }
        if !back.is_empty() {
            match &mut self.back {
                Some(b) => b.build(back, depth + 1),
                None => {
                    let mut n = BspNode {
                        normal: back[0].normal,
                        w: back[0].w,
                        coplanar: Vec::new(),
                        front: None,
                        back: None,
                    };
                    n.build(back, depth + 1);
                    self.back = Some(Box::new(n));
                }
            }
        }
    }
}

fn mesh_to_bsp_polys(mb: &MeshBuilder) -> Vec<BspPoly> {
    let mut polys = Vec::with_capacity(mb.tris.len());
    for (ti, &[i0, i1, i2]) in mb.tris.iter().enumerate() {
        let verts = vec![
            mb.verts[i0 as usize],
            mb.verts[i1 as usize],
            mb.verts[i2 as usize],
        ];
        let tag = mb
            .tri_tags
            .get(ti)
            .cloned()
            .unwrap_or_else(|| CadEntityId::face(0, "surface"));
        if let Some(p) = BspPoly::from_verts(verts, tag) {
            polys.push(p);
        }
    }
    polys
}

fn bsp_polys_to_mesh(polys: Vec<BspPoly>) -> MeshBuilder {
    let mut mb = MeshBuilder::new();
    for p in polys {
        if p.verts.len() < 3 {
            continue;
        }
        let base = mb.verts.len() as u32;
        for &v in &p.verts {
            mb.push_vert(v);
        }
        for i in 1..(p.verts.len() - 1) {
            mb.push_tri(base, base + i as u32, base + (i + 1) as u32, p.tag.clone());
        }
    }
    mb
}

/// Perform exact BSP polyhedral CSG Boolean (`Union`, `Subtract`, `Intersect`).
pub(crate) fn bsp_boolean(a: &MeshBuilder, b: &MeshBuilder, op: BoolOp) -> MeshBuilder {
    let pa = mesh_to_bsp_polys(a);
    let pb = mesh_to_bsp_polys(b);
    let (Some(mut na), Some(mut nb)) = (BspNode::new(pa), BspNode::new(pb)) else {
        return match op {
            BoolOp::Union => {
                let mut m = a.clone();
                m.append(b);
                m
            }
            BoolOp::Subtract => a.clone(),
            BoolOp::Intersect => MeshBuilder::new(),
        };
    };

    match op {
        BoolOp::Union => {
            na.clip_to(&nb);
            nb.clip_to(&na);
            nb.invert();
            nb.clip_to(&na);
            nb.invert();
            let mut b_polys = Vec::new();
            nb.all_polygons(&mut b_polys);
            na.build(b_polys, 0);
        }
        BoolOp::Subtract => {
            na.invert();
            na.clip_to(&nb);
            nb.clip_to(&na);
            nb.invert();
            nb.clip_to(&na);
            nb.invert();
            let mut b_polys = Vec::new();
            nb.all_polygons(&mut b_polys);
            na.build(b_polys, 0);
            na.invert();
        }
        BoolOp::Intersect => {
            na.invert();
            nb.clip_to(&na);
            nb.invert();
            na.clip_to(&nb);
            nb.clip_to(&na);
            let mut b_polys = Vec::new();
            nb.all_polygons(&mut b_polys);
            na.build(b_polys, 0);
            na.invert();
        }
    }

    let mut out_polys = Vec::new();
    na.all_polygons(&mut out_polys);
    bsp_polys_to_mesh(out_polys)
}

// =========================================================================
// 2D Polygon Triangulation with Holes (Bridge + Ear-Clipping)
// =========================================================================

fn offset_loop_2d(pts: &[[f64; 2]], offset: f64) -> Vec<[f64; 2]> {
    if offset.abs() < 1e-12 || pts.len() < 3 {
        return pts.to_vec();
    }
    let n = pts.len();
    let mut cx = 0.0;
    let mut cy = 0.0;
    for p in pts {
        cx += p[0];
        cy += p[1];
    }
    cx /= n as f64;
    cy /= n as f64;
    pts.iter()
        .map(|&[x, y]| {
            let dx = x - cx;
            let dy = y - cy;
            let r = (dx * dx + dy * dy).sqrt().max(1e-12);
            let scale = ((r + offset) / r).max(0.05);
            [cx + dx * scale, cy + dy * scale]
        })
        .collect()
}

fn resample_loop_2d(pts: &[[f64; 2]], n_out: usize) -> Vec<[f64; 2]> {
    let n = pts.len();
    if n == 0 || n_out == 0 {
        return Vec::new();
    }
    let mut cum = vec![0.0_f64; n + 1];
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        cum[i + 1] = cum[i] + ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
    }
    let perim = cum[n];
    if perim < 1e-12 {
        return vec![pts[0]; n_out];
    }
    let mut out = Vec::with_capacity(n_out);
    for k in 0..n_out {
        let target = perim * (k as f64) / (n_out as f64);
        let mut seg = 0usize;
        while seg + 1 < n && cum[seg + 1] < target {
            seg += 1;
        }
        let seg_len = (cum[seg + 1] - cum[seg]).max(1e-15);
        let t = ((target - cum[seg]) / seg_len).clamp(0.0, 1.0);
        let a = pts[seg];
        let b = pts[(seg + 1) % n];
        out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
    }
    out
}

/// Bridge CW holes into a CCW outer loop and triangulate via ear-clipping.
pub(crate) fn triangulate_with_holes(
    outer: &[[f64; 2]],
    holes: &[&[[f64; 2]]],
) -> (Vec<[f64; 2]>, Vec<[u32; 3]>) {
    let mut poly = outer.to_vec();
    if polygon_signed_area(&poly) < 0.0 {
        poly.reverse();
    }

    // Sort holes by rightmost vertex descending so bridging rays never cross unbridged holes.
    let mut hole_order: Vec<(f64, usize, Vec<[f64; 2]>)> = holes
        .iter()
        .filter(|h| h.len() >= 3)
        .map(|h| {
            let mut hv = h.to_vec();
            if polygon_signed_area(&hv) > 0.0 {
                hv.reverse();
            }
            let (max_i, max_x) = hv
                .iter()
                .enumerate()
                .fold((0usize, f64::NEG_INFINITY), |(bi, bx), (i, p)| {
                    if p[0] > bx { (i, p[0]) } else { (bi, bx) }
                });
            (max_x, max_i, hv)
        })
        .collect();
    hole_order.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    for (_, h_idx, hv) in hole_order {
        let m = hv[h_idx];
        // Find closest visible outer vertex to the right of m (fallback: nearest vertex).
        let mut best_outer = 0usize;
        let mut best_dist = f64::INFINITY;
        for (oi, &ov) in poly.iter().enumerate() {
            let d = ((ov[0] - m[0]).powi(2) + (ov[1] - m[1]).powi(2)).sqrt();
            let bias = if ov[0] >= m[0] - 1e-9 { d } else { d + 1e6 };
            if bias < best_dist {
                best_dist = bias;
                best_outer = oi;
            }
        }

        // Splice hole into `poly` via two coincident bridge edges.
        let mut merged = Vec::with_capacity(poly.len() + hv.len() + 2);
        merged.extend_from_slice(&poly[..=best_outer]);
        for k in 0..hv.len() {
            merged.push(hv[(h_idx + k) % hv.len()]);
        }
        merged.push(hv[h_idx]);
        merged.push(poly[best_outer]);
        if best_outer + 1 < poly.len() {
            merged.extend_from_slice(&poly[best_outer + 1..]);
        }
        poly = merged;
    }

    let tris = ear_clip_2d(&poly);
    (poly, tris)
}

fn ear_clip_2d(pts: &[[f64; 2]]) -> Vec<[u32; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    let mut indices: Vec<u32> = (0..n as u32).collect();
    let mut tris = Vec::with_capacity(n.saturating_sub(2));
    let mut guard = n * n + 16;

    while indices.len() > 3 && guard > 0 {
        guard -= 1;
        let m = indices.len();
        let mut clipped = false;
        for i in 0..m {
            let i_prev = indices[(i + m - 1) % m];
            let i_curr = indices[i];
            let i_next = indices[(i + 1) % m];
            let a = pts[i_prev as usize];
            let b = pts[i_curr as usize];
            let c = pts[i_next as usize];
            let cross = cross2(a, b, c);
            if cross <= 1e-12 {
                continue;
            }
            let mut any_inside = false;
            for &idx in &indices {
                if idx == i_prev || idx == i_curr || idx == i_next {
                    continue;
                }
                let p = pts[idx as usize];
                // Coincident bridge vertices (from splicing holes into the outer contour) share
                // coordinates with a, b, or c and must not falsely reject valid ears.
                if (p[0] - a[0]).abs() <= 1e-12 && (p[1] - a[1]).abs() <= 1e-12
                    || (p[0] - b[0]).abs() <= 1e-12 && (p[1] - b[1]).abs() <= 1e-12
                    || (p[0] - c[0]).abs() <= 1e-12 && (p[1] - c[1]).abs() <= 1e-12
                {
                    continue;
                }
                if point_in_tri_2d(p, a, b, c) {
                    any_inside = true;
                    break;
                }
            }
            if !any_inside {
                tris.push([i_prev, i_curr, i_next]);
                indices.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Degenerate/collinear fallback: clip best convex ear.
            let mut best = 0usize;
            let mut best_c = f64::NEG_INFINITY;
            for i in 0..m {
                let c = cross2(
                    pts[indices[(i + m - 1) % m] as usize],
                    pts[indices[i] as usize],
                    pts[indices[(i + 1) % m] as usize],
                );
                if c > best_c {
                    best_c = c;
                    best = i;
                }
            }
            tris.push([
                indices[(best + m - 1) % m],
                indices[best],
                indices[(best + 1) % m],
            ]);
            indices.remove(best);
        }
    }
    if indices.len() == 3 {
        tris.push([indices[0], indices[1], indices[2]]);
    }
    tris
}

fn cross2(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn point_in_tri_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let eps = -1e-12;
    cross2(a, b, p) >= eps && cross2(b, c, p) >= eps && cross2(c, a, p) >= eps
}

// =========================================================================
// 3D Vector Utilities
// =========================================================================

pub(crate) fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(crate) fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(crate) fn len3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

pub(crate) fn norm3(a: [f64; 3]) -> [f64; 3] {
    let l = len3(a);
    if l > 1e-15 {
        scale3(a, 1.0 / l)
    } else {
        [0.0, 0.0, 1.0]
    }
}

pub(crate) fn ortho_basis(n: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let ref_v = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let u = norm3(cross3(n, ref_v));
    let v = norm3(cross3(n, u));
    (u, v)
}

fn rotate_vec(v: [f64; 3], axis: [f64; 3], angle: f64) -> [f64; 3] {
    let (s, c) = angle.sin_cos();
    let k_dot_v = dot3(axis, v);
    let k_cross_v = cross3(axis, v);
    [
        v[0] * c + k_cross_v[0] * s + axis[0] * k_dot_v * (1.0 - c),
        v[1] * c + k_cross_v[1] * s + axis[1] * k_dot_v * (1.0 - c),
        v[2] * c + k_cross_v[2] * s + axis[2] * k_dot_v * (1.0 - c),
    ]
}

fn rotate_about_axis(p: [f64; 3], origin: [f64; 3], axis: [f64; 3], angle: f64) -> [f64; 3] {
    let rel = sub3(p, origin);
    add3(origin, rotate_vec(rel, axis, angle))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sketch::SketchPlane;
    use std::f64::consts::PI;

    #[test]
    fn extrude_cylinder_mass_props_vs_analytic() {
        let r = 0.05_f64;
        let h = 0.20_f64;
        let rho = 7850.0_f64;

        let mut part = CadPart::new("cyl_part", "Extruded Cylinder");
        part.add_param(CadParam::new("R", r, "m"));
        part.add_param(CadParam::new("H", h, "m"));

        let mut sk = Sketch2D::new(1, "BaseCircle", SketchPlane::XY { z: 0.0 });
        sk.add_circle(0.0, 0.0, r, false);
        part.add_sketch(sk);
        part.add_feature(
            "Extrude1",
            CadFeatureKind::Extrude {
                sketch_id: 1,
                depth: DimValue::Param("H".into()),
                symmetric: false,
                draft_deg: 0.0,
                op: FeatureOp::NewBody,
            },
        );

        let solid = evaluate_part(&part, &BTreeMap::new()).expect("extrude failed");
        assert!(solid.find_face_tag(1, "extrude_top").is_some());
        assert!(solid.find_face_tag(1, "extrude_bottom").is_some());

        let mp = compute_mass_props(&solid, rho);
        let v_exact = PI * r * r * h;
        let m_exact = rho * v_exact;
        let izz_exact = 0.5 * m_exact * r * r;
        let ixx_exact = m_exact * (3.0 * r * r + h * h) / 12.0;

        // 32-segment polygon approximation is within 1% of smooth circle.
        assert!((mp.volume - v_exact).abs() / v_exact < 0.01);
        assert!((mp.mass - m_exact).abs() / m_exact < 0.01);
        assert!((mp.centroid[2] - 0.5 * h).abs() < 1e-6);
        assert!((mp.inertia_com[2][2] - izz_exact).abs() / izz_exact < 0.015);
        assert!((mp.inertia_com[0][0] - ixx_exact).abs() / ixx_exact < 0.015);
    }

    #[test]
    fn revolve_cylinder_mass_props_vs_analytic() {
        let r = 0.04_f64;
        let h = 0.12_f64;
        let rho = 2700.0_f64;

        let mut part = CadPart::new("rev_part", "Revolved Cylinder");
        let mut sk = Sketch2D::new(1, "Profile", SketchPlane::XY { z: 0.0 });
        sk.add_rect(0.0, 0.0, r, h, false);
        part.add_sketch(sk);
        part.add_feature(
            "Revolve1",
            CadFeatureKind::Revolve {
                sketch_id: 1,
                axis_origin: [0.0, 0.0, 0.0],
                axis_dir: [0.0, 1.0, 0.0],
                angle_deg: DimValue::Value(360.0),
                segments: 64,
                op: FeatureOp::NewBody,
            },
        );

        let solid = evaluate_part(&part, &BTreeMap::new()).expect("revolve failed");
        let mp = compute_mass_props(&solid, rho);
        let v_exact = PI * r * r * h;
        let m_exact = rho * v_exact;
        let iyy_exact = 0.5 * m_exact * r * r;

        assert!((mp.volume - v_exact).abs() / v_exact < 0.005);
        assert!((mp.inertia_com[1][1] - iyy_exact).abs() / iyy_exact < 0.005);
    }

    #[test]
    fn box_with_hole_and_param_hash_cache() {
        let mut part = CadPart::new("plate", "PlateWithHole");
        part.add_param(CadParam::new("L", 0.10, "m"));
        part.add_feature(
            "Base",
            CadFeatureKind::PrimitiveBox {
                center: [0.0, 0.0, 0.0],
                size: [
                    DimValue::Param("L".into()),
                    DimValue::Value(0.10),
                    DimValue::Value(0.02),
                ],
                op: FeatureOp::NewBody,
            },
        );
        part.add_feature(
            "CenterHole",
            CadFeatureKind::Hole {
                center: [0.0, 0.0, -0.01],
                axis: [0.0, 0.0, 1.0],
                diameter: DimValue::Value(0.04),
                depth: DimValue::Value(0.02),
            },
        );

        let mut cache = PartEvalCache::new();
        let solid = cache.evaluate(&part, &BTreeMap::new()).expect("eval failed");
        let mp = compute_mass_props(&solid, 1000.0);
        let v_expected = 0.10 * 0.10 * 0.02 - PI * 0.02_f64.powi(2) * 0.02;
        assert!((mp.volume - v_expected).abs() / v_expected < 0.02);

        // Cache hit on identical overrides.
        let solid2 = cache.evaluate(&part, &BTreeMap::new()).unwrap();
        assert_eq!(solid.param_hash, solid2.param_hash);
        assert_eq!(cache.len(), 1);

        // Override L -> cache miss and larger volume.
        let mut ov = BTreeMap::new();
        ov.insert("L".into(), 0.20);
        let solid3 = cache.evaluate(&part, &ov).unwrap();
        assert_ne!(solid.param_hash, solid3.param_hash);
        assert_eq!(cache.len(), 2);
    }
}
