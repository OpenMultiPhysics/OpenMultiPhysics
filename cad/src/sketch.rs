//! 2D Parametric Constraint-Based Sketcher (`omp-cad`).
//!
//! Governing formulation:
//! A 2D sketch consists of geometric entities whose free scalar coordinates form a state vector
//! $\mathbf{x} \in \mathbb{R}^n$ (meters for lengths/positions, radians for arc angles) and
//! geometric/dimensional constraints expressed as nonlinear residual equations
//! $\mathbf{r}(\mathbf{x}; \mathbf{p}) = \mathbf{0} \in \mathbb{R}^m$, where $\mathbf{p}$ is the
//! named parameter table (`BTreeMap<String, f64>`).
//!
//! Constraints are solved via a damped Levenberg–Marquardt Gauss–Newton method:
//! $$(J^T J + \lambda D) \Delta \mathbf{x} = -J^T \mathbf{r}, \qquad D = \operatorname{diag}(\max(\operatorname{diag}(J^T J), 1))$$
//! with central finite-difference Jacobian $J_{ij} = \frac{r_i(\mathbf{x} + h\mathbf{e}_j) - r_i(\mathbf{x} - h\mathbf{e}_j)}{2h}$
//! and Nielsen's adaptive gain-ratio damping schedule.
//!
//! Degrees of freedom are computed from the numerical rank $k = \operatorname{rank}(J)$ via
//! column-pivoted Householder QR factorization at the converged state:
//! $$\text{DOF} = n - k, \qquad \text{redundant} = m - k.$$

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::{PI, TAU};

/// Stable identifier for a 2D sketch entity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct EntityId(pub u32);

/// Reference to a specific anchor point on a sketch entity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PointAnchor {
    /// Point entity position.
    Origin,
    /// Start point of a Line, Arc, or Spline.
    Start,
    /// End point of a Line, Arc, or Spline.
    End,
    /// Center of a Circle, Arc, Rect, or RegularPolygon.
    Center,
    /// Midpoint of a Line.
    Midpoint,
    /// Corner of a Rect: 0=(x,y), 1=(x+w,y), 2=(x+w,y+h), 3=(x,y+h).
    Corner(u8),
    /// Specific control point index of a Spline.
    Control(usize),
}

/// A point reference targeting an anchor on a sketch entity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PointRef {
    pub entity: EntityId,
    pub anchor: PointAnchor,
}

impl PointRef {
    pub fn origin(entity: EntityId) -> Self {
        Self { entity, anchor: PointAnchor::Origin }
    }
    pub fn start(entity: EntityId) -> Self {
        Self { entity, anchor: PointAnchor::Start }
    }
    pub fn end(entity: EntityId) -> Self {
        Self { entity, anchor: PointAnchor::End }
    }
    pub fn center(entity: EntityId) -> Self {
        Self { entity, anchor: PointAnchor::Center }
    }
    pub fn corner(entity: EntityId, idx: u8) -> Self {
        Self { entity, anchor: PointAnchor::Corner(idx % 4) }
    }
}

/// Parametric scalar value for sketch dimensions and 3D features.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum DimValue {
    /// Literal numeric value (SI meters or degrees depending on constraint).
    Value(f64),
    /// Direct lookup of a named parameter in `params`.
    Param(String),
    /// Arithmetic expression referencing named parameters (`+ - * / ^ ( )`, `pi`, `sin`, `cos`, `sqrt`, etc.).
    Expr(String),
}

impl From<f64> for DimValue {
    fn from(v: f64) -> Self {
        DimValue::Value(v)
    }
}

impl From<&str> for DimValue {
    fn from(s: &str) -> Self {
        if let Ok(v) = s.trim().parse::<f64>()
            && v.is_finite()
        {
            DimValue::Value(v)
        } else {
            DimValue::Expr(s.to_string())
        }
    }
}

impl DimValue {
    /// Evaluate this dimensional value against a parameter map.
    pub fn eval(&self, params: &BTreeMap<String, f64>) -> Result<f64, String> {
        match self {
            DimValue::Value(v) => {
                if v.is_finite() {
                    Ok(*v)
                } else {
                    Err("non-finite dimension value".into())
                }
            }
            DimValue::Param(name) => params
                .get(name)
                .copied()
                .ok_or_else(|| format!("unknown parameter '{name}'")),
            DimValue::Expr(expr) => eval_expr(expr, params),
        }
    }
}

/// 3D embedding plane for a 2D sketch.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SketchPlane {
    /// World XY plane at z = offset (normal +Z).
    XY { z: f64 },
    /// World XZ plane at y = offset (normal -Y, x->+X, y->+Z).
    XZ { y: f64 },
    /// World YZ plane at x = offset (normal +X, x->+Y, y->+Z).
    YZ { x: f64 },
    /// Arbitrary orthonormal plane defined by origin and in-plane basis vectors.
    Custom {
        origin: [f64; 3],
        x_axis: [f64; 3],
        y_axis: [f64; 3],
    },
}

impl Default for SketchPlane {
    fn default() -> Self {
        SketchPlane::XY { z: 0.0 }
    }
}

impl SketchPlane {
    /// Return `(origin, x_axis, y_axis, normal)` as unit basis vectors.
    pub fn basis(&self) -> ([f64; 3], [f64; 3], [f64; 3], [f64; 3]) {
        match *self {
            SketchPlane::XY { z } => ([0.0, 0.0, z], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            SketchPlane::XZ { y } => ([0.0, y, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]),
            SketchPlane::YZ { x } => ([x, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
            SketchPlane::Custom { origin, x_axis, y_axis } => {
                let x = norm3(x_axis);
                let n = norm3(cross3(x, y_axis));
                let y = norm3(cross3(n, x));
                (origin, x, y, n)
            }
        }
    }

    /// Map a 2D sketch point `(u, v)` to 3D world coordinates.
    pub fn to_3d(&self, p: [f64; 2]) -> [f64; 3] {
        let (o, x, y, _) = self.basis();
        [
            o[0] + p[0] * x[0] + p[1] * y[0],
            o[1] + p[0] * x[1] + p[1] * y[1],
            o[2] + p[0] * x[2] + p[1] * y[2],
        ]
    }
}

/// Geometric variant of a 2D sketch entity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SketchEntityKind {
    Point { x: f64, y: f64 },
    Line { x1: f64, y1: f64, x2: f64, y2: f64 },
    Circle { cx: f64, cy: f64, r: f64 },
    Arc { cx: f64, cy: f64, r: f64, start_angle: f64, end_angle: f64 },
    Rect { x: f64, y: f64, w: f64, h: f64 },
    RegularPolygon { cx: f64, cy: f64, r: f64, sides: u32, rotation: f64 },
    Spline { points: Vec<[f64; 2]>, closed: bool },
}

/// A 2D sketch entity with stable ID and construction-geometry flag.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SketchEntity {
    pub id: EntityId,
    pub construction: bool,
    pub kind: SketchEntityKind,
}

impl SketchEntity {
    /// Evaluate the 2D position of `anchor` on this entity.
    pub fn anchor_point(&self, anchor: PointAnchor) -> Option<[f64; 2]> {
        match (&self.kind, anchor) {
            (SketchEntityKind::Point { x, y }, PointAnchor::Origin | PointAnchor::Center | PointAnchor::Start | PointAnchor::End) => {
                Some([*x, *y])
            }
            (SketchEntityKind::Line { x1, y1, .. }, PointAnchor::Start) => Some([*x1, *y1]),
            (SketchEntityKind::Line { x2, y2, .. }, PointAnchor::End) => Some([*x2, *y2]),
            (SketchEntityKind::Line { x1, y1, x2, y2 }, PointAnchor::Midpoint | PointAnchor::Center) => {
                Some([0.5 * (*x1 + *x2), 0.5 * (*y1 + *y2)])
            }
            (SketchEntityKind::Circle { cx, cy, .. }, PointAnchor::Center | PointAnchor::Origin) => {
                Some([*cx, *cy])
            }
            (SketchEntityKind::Arc { cx, cy, .. }, PointAnchor::Center | PointAnchor::Origin) => {
                Some([*cx, *cy])
            }
            (SketchEntityKind::Arc { cx, cy, r, start_angle, .. }, PointAnchor::Start) => {
                Some([cx + r * start_angle.cos(), cy + r * start_angle.sin()])
            }
            (SketchEntityKind::Arc { cx, cy, r, end_angle, .. }, PointAnchor::End) => {
                Some([cx + r * end_angle.cos(), cy + r * end_angle.sin()])
            }
            (SketchEntityKind::Rect { x, y, w, h }, PointAnchor::Center) => {
                Some([x + 0.5 * w, y + 0.5 * h])
            }
            (SketchEntityKind::Rect { x, y, .. }, PointAnchor::Origin) => Some([*x, *y]),
            (SketchEntityKind::Rect { x, y, w, h }, PointAnchor::Corner(c)) => match c % 4 {
                0 => Some([*x, *y]),
                1 => Some([x + w, *y]),
                2 => Some([x + w, y + h]),
                _ => Some([*x, y + h]),
            },
            (SketchEntityKind::RegularPolygon { cx, cy, .. }, PointAnchor::Center | PointAnchor::Origin) => {
                Some([*cx, *cy])
            }
            (SketchEntityKind::Spline { points, .. }, PointAnchor::Start) => points.first().copied(),
            (SketchEntityKind::Spline { points, .. }, PointAnchor::End) => points.last().copied(),
            (SketchEntityKind::Spline { points, .. }, PointAnchor::Control(i)) => points.get(i).copied(),
            _ => None,
        }
    }
}

/// Geometric and dimensional constraints in a 2D sketch.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SketchConstraint {
    Fixed { target: PointRef, x: f64, y: f64 },
    Coincident { a: PointRef, b: PointRef },
    Horizontal { entity: EntityId },
    Vertical { entity: EntityId },
    Parallel { a: EntityId, b: EntityId },
    Perpendicular { a: EntityId, b: EntityId },
    Tangent { a: EntityId, b: EntityId },
    Concentric { a: EntityId, b: EntityId },
    Equal { a: EntityId, b: EntityId },
    Midpoint { point: PointRef, line: EntityId },
    Symmetric { a: PointRef, b: PointRef, axis_line: EntityId },
    Distance { a: PointRef, b: PointRef, value: DimValue },
    HorizontalDist { a: PointRef, b: PointRef, value: DimValue },
    VerticalDist { a: PointRef, b: PointRef, value: DimValue },
    Length { entity: EntityId, value: DimValue },
    Radius { entity: EntityId, value: DimValue },
    Diameter { entity: EntityId, value: DimValue },
    AngleDeg { a: EntityId, b: EntityId, value: DimValue },
}

/// Constraint state classification after solving.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConstraintStatus {
    UnderConstrained,
    FullyConstrained,
    OverConstrained,
    Inconsistent,
}

/// Summary report returned by [`solve_sketch`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SolveReport {
    pub converged: bool,
    pub iterations: usize,
    pub residual_norm: f64,
    pub n_vars: usize,
    pub n_equations: usize,
    pub jacobian_rank: usize,
    pub degrees_of_freedom: i32,
    pub redundant_constraints: i32,
    pub status: ConstraintStatus,
    pub errors: Vec<String>,
}

/// Parametric 2D sketch container with entities, constraints, and named parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sketch2D {
    pub id: u32,
    pub name: String,
    pub plane: SketchPlane,
    pub entities: Vec<SketchEntity>,
    pub constraints: Vec<SketchConstraint>,
    pub params: BTreeMap<String, f64>,
    pub next_id: u32,
}

impl Sketch2D {
    pub fn new(id: u32, name: impl Into<String>, plane: SketchPlane) -> Self {
        Self {
            id,
            name: name.into(),
            plane,
            entities: Vec::new(),
            constraints: Vec::new(),
            params: BTreeMap::new(),
            next_id: 1,
        }
    }

    fn alloc_id(&mut self) -> EntityId {
        let id = EntityId(self.next_id);
        self.next_id += 1;
        id
    }

    pub fn set_param(&mut self, name: impl Into<String>, value: f64) {
        self.params.insert(name.into(), value);
    }

    pub fn add_entity(&mut self, kind: SketchEntityKind, construction: bool) -> EntityId {
        let id = self.alloc_id();
        self.entities.push(SketchEntity { id, construction, kind });
        id
    }

    pub fn add_point(&mut self, x: f64, y: f64, construction: bool) -> EntityId {
        self.add_entity(SketchEntityKind::Point { x, y }, construction)
    }

    pub fn add_line(&mut self, x1: f64, y1: f64, x2: f64, y2: f64, construction: bool) -> EntityId {
        self.add_entity(SketchEntityKind::Line { x1, y1, x2, y2 }, construction)
    }

    pub fn add_circle(&mut self, cx: f64, cy: f64, r: f64, construction: bool) -> EntityId {
        self.add_entity(SketchEntityKind::Circle { cx, cy, r }, construction)
    }

    pub fn add_arc(
        &mut self,
        cx: f64,
        cy: f64,
        r: f64,
        start_angle: f64,
        end_angle: f64,
        construction: bool,
    ) -> EntityId {
        self.add_entity(
            SketchEntityKind::Arc { cx, cy, r, start_angle, end_angle },
            construction,
        )
    }

    pub fn add_rect(&mut self, x: f64, y: f64, w: f64, h: f64, construction: bool) -> EntityId {
        self.add_entity(SketchEntityKind::Rect { x, y, w, h }, construction)
    }

    pub fn add_regular_polygon(
        &mut self,
        cx: f64,
        cy: f64,
        r: f64,
        sides: u32,
        rotation: f64,
        construction: bool,
    ) -> EntityId {
        self.add_entity(
            SketchEntityKind::RegularPolygon {
                cx,
                cy,
                r,
                sides: sides.max(3),
                rotation,
            },
            construction,
        )
    }

    pub fn add_spline(&mut self, points: Vec<[f64; 2]>, closed: bool, construction: bool) -> EntityId {
        self.add_entity(SketchEntityKind::Spline { points, closed }, construction)
    }

    pub fn add_constraint(&mut self, c: SketchConstraint) {
        self.constraints.push(c);
    }

    pub fn entity(&self, id: EntityId) -> Option<&SketchEntity> {
        self.entities.iter().find(|e| e.id == id)
    }

    pub fn entity_mut(&mut self, id: EntityId) -> Option<&mut SketchEntity> {
        self.entities.iter_mut().find(|e| e.id == id)
    }
}

/// Pack all free scalar entity coordinates into a flat vector.
fn pack_vars(sketch: &Sketch2D) -> Vec<f64> {
    let mut x = Vec::new();
    for e in &sketch.entities {
        match &e.kind {
            SketchEntityKind::Point { x: px, y: py } => x.extend_from_slice(&[*px, *py]),
            SketchEntityKind::Line { x1, y1, x2, y2 } => x.extend_from_slice(&[*x1, *y1, *x2, *y2]),
            SketchEntityKind::Circle { cx, cy, r } => x.extend_from_slice(&[*cx, *cy, *r]),
            SketchEntityKind::Arc { cx, cy, r, start_angle, end_angle } => {
                x.extend_from_slice(&[*cx, *cy, *r, *start_angle, *end_angle]);
            }
            SketchEntityKind::Rect { x: rx, y: ry, w, h } => x.extend_from_slice(&[*rx, *ry, *w, *h]),
            SketchEntityKind::RegularPolygon { cx, cy, r, rotation, .. } => {
                x.extend_from_slice(&[*cx, *cy, *r, *rotation]);
            }
            SketchEntityKind::Spline { points, .. } => {
                for p in points {
                    x.extend_from_slice(p);
                }
            }
        }
    }
    x
}

/// Unpack a flat variable vector back into sketch entities (clamping radii positive if requested).
fn unpack_vars(sketch: &mut Sketch2D, vars: &[f64], clamp_positive: bool) {
    let mut k = 0usize;
    for e in &mut sketch.entities {
        match &mut e.kind {
            SketchEntityKind::Point { x, y } => {
                *x = vars[k];
                *y = vars[k + 1];
                k += 2;
            }
            SketchEntityKind::Line { x1, y1, x2, y2 } => {
                *x1 = vars[k];
                *y1 = vars[k + 1];
                *x2 = vars[k + 2];
                *y2 = vars[k + 3];
                k += 4;
            }
            SketchEntityKind::Circle { cx, cy, r } => {
                *cx = vars[k];
                *cy = vars[k + 1];
                *r = if clamp_positive { vars[k + 2].abs().max(1e-9) } else { vars[k + 2] };
                k += 3;
            }
            SketchEntityKind::Arc { cx, cy, r, start_angle, end_angle } => {
                *cx = vars[k];
                *cy = vars[k + 1];
                *r = if clamp_positive { vars[k + 2].abs().max(1e-9) } else { vars[k + 2] };
                *start_angle = vars[k + 3];
                *end_angle = vars[k + 4];
                k += 5;
            }
            SketchEntityKind::Rect { x, y, w, h } => {
                *x = vars[k];
                *y = vars[k + 1];
                *w = vars[k + 2];
                *h = vars[k + 3];
                k += 4;
            }
            SketchEntityKind::RegularPolygon { cx, cy, r, rotation, .. } => {
                *cx = vars[k];
                *cy = vars[k + 1];
                *r = if clamp_positive { vars[k + 2].abs().max(1e-9) } else { vars[k + 2] };
                *rotation = vars[k + 3];
                k += 4;
            }
            SketchEntityKind::Spline { points, .. } => {
                for p in points {
                    p[0] = vars[k];
                    p[1] = vars[k + 1];
                    k += 2;
                }
            }
        }
    }
}

fn entity_line_endpoints(e: &SketchEntity) -> Option<([f64; 2], [f64; 2])> {
    match e.kind {
        SketchEntityKind::Line { x1, y1, x2, y2 } => Some(([x1, y1], [x2, y2])),
        _ => None,
    }
}

fn entity_circle_params(e: &SketchEntity) -> Option<([f64; 2], f64)> {
    match e.kind {
        SketchEntityKind::Circle { cx, cy, r }
        | SketchEntityKind::Arc { cx, cy, r, .. }
        | SketchEntityKind::RegularPolygon { cx, cy, r, .. } => Some(([cx, cy], r)),
        _ => None,
    }
}

fn line_signed_distance(p1: [f64; 2], p2: [f64; 2], c: [f64; 2]) -> f64 {
    let dx = p2[0] - p1[0];
    let dy = p2[1] - p1[1];
    let len = (dx * dx + dy * dy + 1e-18).sqrt();
    (dx * (c[1] - p1[1]) - dy * (c[0] - p1[0])) / len
}

/// Capture the initial signed side (+1 / -1) for each Line-Circle Tangent constraint so
/// Levenberg-Marquardt preserves the user-intended side without flipping across the line.
fn capture_tangent_signs(sketch: &Sketch2D) -> Vec<f64> {
    let idx: HashMap<EntityId, &SketchEntity> =
        sketch.entities.iter().map(|e| (e.id, e)).collect();
    sketch
        .constraints
        .iter()
        .map(|c| match c {
            SketchConstraint::Tangent { a, b } => {
                if let (Some(ea), Some(eb)) = (idx.get(a), idx.get(b)) {
                    let sd = if let (Some((p1, p2)), Some((cc, _))) =
                        (entity_line_endpoints(ea), entity_circle_params(eb))
                    {
                        Some(line_signed_distance(p1, p2, cc))
                    } else if let (Some((cc, _)), Some((p1, p2))) =
                        (entity_circle_params(ea), entity_line_endpoints(eb))
                    {
                        Some(line_signed_distance(p1, p2, cc))
                    } else {
                        None
                    };
                    match sd {
                        Some(d) if d.abs() > 1e-12 => {
                            if d >= 0.0 { 1.0 } else { -1.0 }
                        }
                        _ => 0.0,
                    }
                } else {
                    0.0
                }
            }
            _ => 0.0,
        })
        .collect()
}

/// Evaluate the constraint residual vector $\mathbf{r}(\mathbf{x}; \mathbf{p})$.
fn eval_residuals(sketch: &Sketch2D, tangent_signs: &[f64], errors: &mut Vec<String>) -> Vec<f64> {
    let idx: HashMap<EntityId, &SketchEntity> =
        sketch.entities.iter().map(|e| (e.id, e)).collect();
    let mut r = Vec::with_capacity(sketch.constraints.len() * 2);

    let get_pt = |pr: PointRef, errs: &mut Vec<String>| -> Option<[f64; 2]> {
        match idx.get(&pr.entity).and_then(|e| e.anchor_point(pr.anchor)) {
            Some(p) => Some(p),
            None => {
                errs.push(format!("missing anchor {:?} on entity {}", pr.anchor, pr.entity.0));
                None
            }
        }
    };

    for (ci, c) in sketch.constraints.iter().enumerate() {
        match c {
            SketchConstraint::Fixed { target, x, y } => {
                if let Some(p) = get_pt(*target, errors) {
                    r.push(p[0] - x);
                    r.push(p[1] - y);
                }
            }
            SketchConstraint::Coincident { a, b } => {
                let pa = get_pt(*a, errors);
                let pb = get_pt(*b, errors);
                if let (Some(pa), Some(pb)) = (pa, pb) {
                    r.push(pa[0] - pb[0]);
                    r.push(pa[1] - pb[1]);
                }
            }
            SketchConstraint::Horizontal { entity } => {
                if let Some(e) = idx.get(entity)
                    && let Some((p1, p2)) = entity_line_endpoints(e)
                {
                    r.push(p2[1] - p1[1]);
                } else {
                    errors.push(format!("Horizontal requires Line entity {}", entity.0));
                }
            }
            SketchConstraint::Vertical { entity } => {
                if let Some(e) = idx.get(entity)
                    && let Some((p1, p2)) = entity_line_endpoints(e)
                {
                    r.push(p2[0] - p1[0]);
                } else {
                    errors.push(format!("Vertical requires Line entity {}", entity.0));
                }
            }
            SketchConstraint::Parallel { a, b } => {
                if let (Some(ea), Some(eb)) = (idx.get(a), idx.get(b))
                    && let (Some((a1, a2)), Some((b1, b2))) =
                        (entity_line_endpoints(ea), entity_line_endpoints(eb))
                {
                    let va = [a2[0] - a1[0], a2[1] - a1[1]];
                    let vb = [b2[0] - b1[0], b2[1] - b1[1]];
                    let la = (va[0] * va[0] + va[1] * va[1] + 1e-18).sqrt();
                    let lb = (vb[0] * vb[0] + vb[1] * vb[1] + 1e-18).sqrt();
                    r.push((va[0] * vb[1] - va[1] * vb[0]) / (la * lb));
                } else {
                    errors.push(format!("Parallel requires two Line entities ({}, {})", a.0, b.0));
                }
            }
            SketchConstraint::Perpendicular { a, b } => {
                if let (Some(ea), Some(eb)) = (idx.get(a), idx.get(b))
                    && let (Some((a1, a2)), Some((b1, b2))) =
                        (entity_line_endpoints(ea), entity_line_endpoints(eb))
                {
                    let va = [a2[0] - a1[0], a2[1] - a1[1]];
                    let vb = [b2[0] - b1[0], b2[1] - b1[1]];
                    let la = (va[0] * va[0] + va[1] * va[1] + 1e-18).sqrt();
                    let lb = (vb[0] * vb[0] + vb[1] * vb[1] + 1e-18).sqrt();
                    r.push((va[0] * vb[0] + va[1] * vb[1]) / (la * lb));
                } else {
                    errors.push(format!("Perpendicular requires two Line entities ({}, {})", a.0, b.0));
                }
            }
            SketchConstraint::Tangent { a, b } => {
                let side = tangent_signs.get(ci).copied().unwrap_or(0.0);
                if let (Some(ea), Some(eb)) = (idx.get(a), idx.get(b)) {
                    if let (Some((p1, p2)), Some((c, rad))) =
                        (entity_line_endpoints(ea), entity_circle_params(eb))
                    {
                        r.push(line_circle_tangent_residual(p1, p2, c, rad, side));
                    } else if let (Some((c, rad)), Some((p1, p2))) =
                        (entity_circle_params(ea), entity_line_endpoints(eb))
                    {
                        r.push(line_circle_tangent_residual(p1, p2, c, rad, side));
                    } else if let (Some((ca, ra)), Some((cb, rb))) =
                        (entity_circle_params(ea), entity_circle_params(eb))
                    {
                        let d = ((ca[0] - cb[0]).powi(2) + (ca[1] - cb[1]).powi(2) + 1e-18).sqrt();
                        let ext = d - (ra + rb);
                        let int = d - (ra - rb).abs();
                        r.push(if ext.abs() <= int.abs() { ext } else { int });
                    } else {
                        errors.push(format!(
                            "Tangent requires Line/Circle/Arc entities ({}, {})",
                            a.0, b.0
                        ));
                    }
                } else {
                    errors.push(format!("Tangent entity missing ({}, {})", a.0, b.0));
                }
            }
            SketchConstraint::Concentric { a, b } => {
                if let (Some(ea), Some(eb)) = (idx.get(a), idx.get(b))
                    && let (Some((ca, _)), Some((cb, _))) =
                        (entity_circle_params(ea), entity_circle_params(eb))
                {
                    r.push(ca[0] - cb[0]);
                    r.push(ca[1] - cb[1]);
                } else {
                    errors.push(format!("Concentric requires Circle/Arc entities ({}, {})", a.0, b.0));
                }
            }
            SketchConstraint::Equal { a, b } => {
                if let (Some(ea), Some(eb)) = (idx.get(a), idx.get(b)) {
                    let va = entity_measure(ea);
                    let vb = entity_measure(eb);
                    if let (Some(ma), Some(mb)) = (va, vb) {
                        r.push(ma - mb);
                    } else {
                        errors.push(format!("Equal requires Line/Circle/Arc entities ({}, {})", a.0, b.0));
                    }
                } else {
                    errors.push(format!("Equal entity missing ({}, {})", a.0, b.0));
                }
            }
            SketchConstraint::Midpoint { point, line } => {
                if let (Some(p), Some(el)) = (get_pt(*point, errors), idx.get(line))
                    && let Some((p1, p2)) = entity_line_endpoints(el)
                {
                    r.push(p[0] - 0.5 * (p1[0] + p2[0]));
                    r.push(p[1] - 0.5 * (p1[1] + p2[1]));
                } else {
                    errors.push(format!("Midpoint requires valid point and Line {}", line.0));
                }
            }
            SketchConstraint::Symmetric { a, b, axis_line } => {
                let pa = get_pt(*a, errors);
                let pb = get_pt(*b, errors);
                if let (Some(pa), Some(pb), Some(el)) = (pa, pb, idx.get(axis_line))
                    && let Some((l1, l2)) = entity_line_endpoints(el)
                {
                    let dl = [l2[0] - l1[0], l2[1] - l1[1]];
                    let ll = (dl[0] * dl[0] + dl[1] * dl[1] + 1e-18).sqrt();
                    let mid = [0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])];
                    // Midpoint lies on axis line:
                    let cross_m = (dl[0] * (mid[1] - l1[1]) - dl[1] * (mid[0] - l1[0])) / ll;
                    // Segment (b - a) perpendicular to axis line:
                    let dot_ab = ((pb[0] - pa[0]) * dl[0] + (pb[1] - pa[1]) * dl[1]) / ll;
                    r.push(cross_m);
                    r.push(dot_ab);
                } else {
                    errors.push(format!("Symmetric requires valid points and axis Line {}", axis_line.0));
                }
            }
            SketchConstraint::Distance { a, b, value } => {
                if let Some(pa) = get_pt(*a, errors)
                    && let Some(pb) = get_pt(*b, errors)
                {
                    match value.eval(&sketch.params) {
                        Ok(d) => {
                            let dist = ((pa[0] - pb[0]).powi(2) + (pa[1] - pb[1]).powi(2) + 1e-18).sqrt();
                            r.push(dist - d);
                        }
                        Err(e) => errors.push(e),
                    }
                }
            }
            SketchConstraint::HorizontalDist { a, b, value } => {
                let pa = get_pt(*a, errors);
                let pb = get_pt(*b, errors);
                if let (Some(pa), Some(pb)) = (pa, pb) {
                    match value.eval(&sketch.params) {
                        Ok(d) => r.push((pb[0] - pa[0]) - d),
                        Err(e) => errors.push(e),
                    }
                }
            }
            SketchConstraint::VerticalDist { a, b, value } => {
                let pa = get_pt(*a, errors);
                let pb = get_pt(*b, errors);
                if let (Some(pa), Some(pb)) = (pa, pb) {
                    match value.eval(&sketch.params) {
                        Ok(d) => r.push((pb[1] - pa[1]) - d),
                        Err(e) => errors.push(e),
                    }
                }
            }
            SketchConstraint::Length { entity, value } => {
                if let Some(e) = idx.get(entity)
                    && let Some((p1, p2)) = entity_line_endpoints(e)
                {
                    match value.eval(&sketch.params) {
                        Ok(target_len) => {
                            let len = ((p2[0] - p1[0]).powi(2) + (p2[1] - p1[1]).powi(2) + 1e-18).sqrt();
                            r.push(len - target_len);
                        }
                        Err(err) => errors.push(err),
                    }
                } else {
                    errors.push(format!("Length requires Line entity {}", entity.0));
                }
            }
            SketchConstraint::Radius { entity, value } => {
                if let Some(e) = idx.get(entity)
                    && let Some((_, rad)) = entity_circle_params(e)
                {
                    match value.eval(&sketch.params) {
                        Ok(target_r) => r.push(rad - target_r),
                        Err(err) => errors.push(err),
                    }
                } else {
                    errors.push(format!("Radius requires Circle/Arc entity {}", entity.0));
                }
            }
            SketchConstraint::Diameter { entity, value } => {
                if let Some(e) = idx.get(entity)
                    && let Some((_, rad)) = entity_circle_params(e)
                {
                    match value.eval(&sketch.params) {
                        Ok(target_d) => r.push(2.0 * rad - target_d),
                        Err(err) => errors.push(err),
                    }
                } else {
                    errors.push(format!("Diameter requires Circle/Arc entity {}", entity.0));
                }
            }
            SketchConstraint::AngleDeg { a, b, value } => {
                if let (Some(ea), Some(eb)) = (idx.get(a), idx.get(b))
                    && let (Some((a1, a2)), Some((b1, b2))) =
                        (entity_line_endpoints(ea), entity_line_endpoints(eb))
                {
                    match value.eval(&sketch.params) {
                        Ok(deg) => {
                            let va = [a2[0] - a1[0], a2[1] - a1[1]];
                            let vb = [b2[0] - b1[0], b2[1] - b1[1]];
                            let cross = va[0] * vb[1] - va[1] * vb[0];
                            let dot = va[0] * vb[0] + va[1] * vb[1];
                            let cur = cross.atan2(dot);
                            let target = deg.to_radians();
                            let diff = (cur - target).sin().atan2((cur - target).cos());
                            r.push(diff);
                        }
                        Err(err) => errors.push(err),
                    }
                } else {
                    errors.push(format!("AngleDeg requires two Line entities ({}, {})", a.0, b.0));
                }
            }
        }
    }
    r
}

fn line_circle_tangent_residual(p1: [f64; 2], p2: [f64; 2], c: [f64; 2], rad: f64, side: f64) -> f64 {
    let signed_d = line_signed_distance(p1, p2, c);
    if side != 0.0 {
        side * signed_d - rad
    } else {
        let abs_d = (signed_d * signed_d + 1e-18).sqrt();
        abs_d - rad
    }
}

fn entity_measure(e: &SketchEntity) -> Option<f64> {
    match e.kind {
        SketchEntityKind::Line { x1, y1, x2, y2 } => {
            Some(((x2 - x1).powi(2) + (y2 - y1).powi(2) + 1e-18).sqrt())
        }
        SketchEntityKind::Circle { r, .. }
        | SketchEntityKind::Arc { r, .. }
        | SketchEntityKind::RegularPolygon { r, .. } => Some(r),
        _ => None,
    }
}

/// Solve all constraints in `sketch` using a Levenberg–Marquardt damped Gauss–Newton solver.
pub fn solve_sketch(sketch: &mut Sketch2D, max_iters: usize, tol: f64) -> SolveReport {
    let mut x = pack_vars(sketch);
    let n = x.len();
    let tangent_signs = capture_tangent_signs(sketch);
    let mut init_errors = Vec::new();
    let mut r = eval_residuals(sketch, &tangent_signs, &mut init_errors);
    let m = r.len();

    if !init_errors.is_empty() {
        return SolveReport {
            converged: false,
            iterations: 0,
            residual_norm: f64::NAN,
            n_vars: n,
            n_equations: m,
            jacobian_rank: 0,
            degrees_of_freedom: n as i32,
            redundant_constraints: 0,
            status: ConstraintStatus::Inconsistent,
            errors: init_errors,
        };
    }

    if n == 0 || m == 0 {
        let status = if n == 0 {
            ConstraintStatus::FullyConstrained
        } else {
            ConstraintStatus::UnderConstrained
        };
        return SolveReport {
            converged: true,
            iterations: 0,
            residual_norm: 0.0,
            n_vars: n,
            n_equations: m,
            jacobian_rank: 0,
            degrees_of_freedom: n as i32,
            redundant_constraints: 0,
            status,
            errors: Vec::new(),
        };
    }

    let mut cost = 0.5 * dot(&r, &r);
    let mut norm_r = (2.0 * cost).sqrt();
    let mut lambda = 1e-3_f64;
    let mut nu = 2.0_f64;
    let mut iters = 0usize;

    let mut j_mat = vec![0.0_f64; m * n];
    let mut dummy_errs = Vec::new();

    for iter in 0..max_iters {
        if norm_r <= tol {
            break;
        }
        iters = iter + 1;

        // Compute central finite-difference Jacobian J (m x n, row-major).
        compute_fd_jacobian(sketch, &x, m, &tangent_signs, &mut j_mat);

        // Normal equations: A = J^T J (n x n), g = J^T r (n).
        let mut jtj = vec![0.0_f64; n * n];
        let mut g = vec![0.0_f64; n];
        for i in 0..m {
            let row = &j_mat[i * n..(i + 1) * n];
            let ri = r[i];
            for col in 0..n {
                let jic = row[col];
                if jic == 0.0 {
                    continue;
                }
                g[col] += jic * ri;
                for col2 in col..n {
                    jtj[col * n + col2] += jic * row[col2];
                }
            }
        }
        for i in 0..n {
            for j in 0..i {
                jtj[i * n + j] = jtj[j * n + i];
            }
        }

        let diag: Vec<f64> = (0..n).map(|i| jtj[i * n + i].max(1.0)).collect();
        let mut accepted = false;

        for _ in 0..12 {
            let mut a = jtj.clone();
            let mut rhs = vec![0.0_f64; n];
            for i in 0..n {
                a[i * n + i] += lambda * diag[i];
                rhs[i] = -g[i];
            }

            if let Some(dx) = solve_dense_linear(&mut a, &mut rhs, n) {
                let step_norm = dot(&dx, &dx).sqrt();
                let mut x_trial = vec![0.0_f64; n];
                for i in 0..n {
                    x_trial[i] = x[i] + dx[i];
                }
                unpack_vars(sketch, &x_trial, true);
                let x_clamped = pack_vars(sketch);
                dummy_errs.clear();
                let r_trial = eval_residuals(sketch, &tangent_signs, &mut dummy_errs);
                let cost_trial = 0.5 * dot(&r_trial, &r_trial);

                // Predicted reduction: 0.5 * dx^T (lambda * D * dx - g)
                let mut pred = 0.0;
                for i in 0..n {
                    pred += 0.5 * dx[i] * (lambda * diag[i] * dx[i] - g[i]);
                }
                let actual = cost - cost_trial;
                if actual > 0.0 || cost_trial <= 0.5 * tol * tol {
                    let rho = if pred > 1e-30 { actual / pred } else { 1.0 };
                    x = x_clamped;
                    r = r_trial;
                    cost = cost_trial;
                    norm_r = (2.0 * cost).sqrt();
                    let factor = (1.0 - (2.0 * rho - 1.0).powi(3)).max(1.0 / 3.0);
                    lambda = (lambda * factor).max(1e-12);
                    nu = 2.0;
                    accepted = true;
                    if step_norm <= tol * 1e-3 && norm_r <= tol {
                        break;
                    }
                    break;
                }
            }
            lambda = (lambda * nu).min(1e12);
            nu *= 2.0;
        }

        if !accepted {
            // Restore last accepted state and exit.
            unpack_vars(sketch, &x, true);
            break;
        }
    }

    // Recompute Jacobian at final state for exact numerical rank and DOF count.
    unpack_vars(sketch, &x, true);
    compute_fd_jacobian(sketch, &x, m, &tangent_signs, &mut j_mat);
    let rank = numerical_rank_qr(&j_mat, m, n, 1e-7);
    let dof = (n as i32) - (rank as i32);
    let redundant = (m as i32) - (rank as i32);
    let converged = norm_r <= tol;

    let status = if !converged {
        ConstraintStatus::Inconsistent
    } else if redundant > 0 {
        ConstraintStatus::OverConstrained
    } else if dof == 0 {
        ConstraintStatus::FullyConstrained
    } else {
        ConstraintStatus::UnderConstrained
    };

    SolveReport {
        converged,
        iterations: iters,
        residual_norm: norm_r,
        n_vars: n,
        n_equations: m,
        jacobian_rank: rank,
        degrees_of_freedom: dof,
        redundant_constraints: redundant,
        status,
        errors: Vec::new(),
    }
}

fn compute_fd_jacobian(
    sketch: &mut Sketch2D,
    x: &[f64],
    m: usize,
    tangent_signs: &[f64],
    j_out: &mut [f64],
) {
    let n = x.len();
    let mut x_work = x.to_vec();
    let mut errs = Vec::new();
    for col in 0..n {
        let base = x[col];
        let h = 1e-7 * base.abs().max(1.0);
        x_work[col] = base + h;
        unpack_vars(sketch, &x_work, false);
        let rp = eval_residuals(sketch, tangent_signs, &mut errs);

        x_work[col] = base - h;
        unpack_vars(sketch, &x_work, false);
        let rm = eval_residuals(sketch, tangent_signs, &mut errs);

        x_work[col] = base;
        let inv_2h = 0.5 / h;
        for row in 0..m {
            j_out[row * n + col] = (rp[row] - rm[row]) * inv_2h;
        }
    }
    unpack_vars(sketch, x, true);
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Gaussian elimination with partial pivoting for an $n \times n$ linear system.
fn solve_dense_linear(a: &mut [f64], b: &mut [f64], n: usize) -> Option<Vec<f64>> {
    for k in 0..n {
        let mut pivot_row = k;
        let mut max_val = a[k * n + k].abs();
        for i in (k + 1)..n {
            let v = a[i * n + k].abs();
            if v > max_val {
                max_val = v;
                pivot_row = i;
            }
        }
        if max_val < 1e-18 || !max_val.is_finite() {
            return None;
        }
        if pivot_row != k {
            for j in k..n {
                a.swap(k * n + j, pivot_row * n + j);
            }
            b.swap(k, pivot_row);
        }
        let piv = a[k * n + k];
        for i in (k + 1)..n {
            let f = a[i * n + k] / piv;
            if f == 0.0 {
                continue;
            }
            a[i * n + k] = 0.0;
            for j in (k + 1)..n {
                a[i * n + j] -= f * a[k * n + j];
            }
            b[i] -= f * b[k];
        }
    }

    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in (i + 1)..n {
            s -= a[i * n + j] * x[j];
        }
        let diag = a[i * n + i];
        if diag.abs() < 1e-18 {
            return None;
        }
        x[i] = s / diag;
    }
    Some(x)
}

/// Compute numerical rank of an $m \times n$ matrix via column-pivoted Householder QR.
fn numerical_rank_qr(mat: &[f64], m: usize, n: usize, rel_tol: f64) -> usize {
    if m == 0 || n == 0 {
        return 0;
    }
    let mut a = mat.to_vec();
    let k_max = m.min(n);
    let mut col_norms = vec![0.0_f64; n];
    for j in 0..n {
        let mut s = 0.0;
        for i in 0..m {
            let v = a[i * n + j];
            s += v * v;
        }
        col_norms[j] = s;
    }

    let mut max_diag = 0.0_f64;
    let mut rank = 0usize;

    for k in 0..k_max {
        // Pick column with largest remaining norm.
        let mut piv_col = k;
        let mut best_norm = col_norms[k];
        for j in (k + 1)..n {
            if col_norms[j] > best_norm {
                best_norm = col_norms[j];
                piv_col = j;
            }
        }
        if piv_col != k {
            for i in 0..m {
                a.swap(i * n + k, i * n + piv_col);
            }
            col_norms.swap(k, piv_col);
        }

        // Householder vector for column k, rows k..m.
        let mut norm_sq = 0.0;
        for i in k..m {
            let v = a[i * n + k];
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if k == 0 {
            max_diag = norm;
        }
        if norm <= rel_tol * max_diag.max(1.0) {
            break;
        }
        rank += 1;

        let sign = if a[k * n + k] >= 0.0 { 1.0 } else { -1.0 };
        let alpha = -sign * norm;
        let v0 = a[k * n + k] - alpha;
        let mut v = vec![0.0_f64; m - k];
        v[0] = v0;
        let mut beta_den = v0 * v0;
        for i in (k + 1)..m {
            v[i - k] = a[i * n + k];
            beta_den += v[i - k] * v[i - k];
        }
        if beta_den < 1e-30 {
            continue;
        }
        let beta = 2.0 / beta_den;

        // Apply reflection to columns k..n.
        for j in k..n {
            let mut dot_vj = 0.0;
            for i in k..m {
                dot_vj += v[i - k] * a[i * n + j];
            }
            let scale = beta * dot_vj;
            for i in k..m {
                a[i * n + j] -= scale * v[i - k];
            }
        }
        // Refresh trailing column norms.
        for j in (k + 1)..n {
            let mut s = 0.0;
            for i in (k + 1)..m {
                let val = a[i * n + j];
                s += val * val;
            }
            col_norms[j] = s;
        }
    }

    rank
}

/// Extract closed 2D profile loops from non-construction sketch entities.
///
/// Outer contours are oriented counter-clockwise (positive signed area) and inner hole loops
/// are oriented clockwise (negative signed area), sorted outer-first.
pub fn extract_closed_loops(sketch: &Sketch2D, arc_segments: usize) -> Vec<Vec<[f64; 2]>> {
    let segs = arc_segments.max(12);
    let mut loops: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut open_chains: Vec<Vec<[f64; 2]>> = Vec::new();

    for e in &sketch.entities {
        if e.construction {
            continue;
        }
        match &e.kind {
            SketchEntityKind::Point { .. } => {}
            SketchEntityKind::Circle { cx, cy, r } => {
                if *r > 1e-9 {
                    let pts: Vec<[f64; 2]> = (0..segs)
                        .map(|i| {
                            let th = TAU * (i as f64) / (segs as f64);
                            [cx + r * th.cos(), cy + r * th.sin()]
                        })
                        .collect();
                    loops.push(pts);
                }
            }
            SketchEntityKind::Rect { x, y, w, h } => {
                if w.abs() > 1e-9 && h.abs() > 1e-9 {
                    let x0 = x.min(x + w);
                    let x1 = x.max(x + w);
                    let y0 = y.min(y + h);
                    let y1 = y.max(y + h);
                    loops.push(vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]]);
                }
            }
            SketchEntityKind::RegularPolygon { cx, cy, r, sides, rotation } => {
                let n = (*sides).max(3) as usize;
                if *r > 1e-9 {
                    let pts: Vec<[f64; 2]> = (0..n)
                        .map(|i| {
                            let th = rotation + TAU * (i as f64) / (n as f64);
                            [cx + r * th.cos(), cy + r * th.sin()]
                        })
                        .collect();
                    loops.push(pts);
                }
            }
            SketchEntityKind::Spline { points, closed } => {
                if points.len() >= 3 && *closed {
                    loops.push(sample_catmull_rom(points, true, 6));
                } else if points.len() >= 2 {
                    open_chains.push(sample_catmull_rom(points, false, 6));
                }
            }
            SketchEntityKind::Line { x1, y1, x2, y2 } => {
                if ((x2 - x1).powi(2) + (y2 - y1).powi(2)).sqrt() > 1e-9 {
                    open_chains.push(vec![[*x1, *y1], [*x2, *y2]]);
                }
            }
            SketchEntityKind::Arc { cx, cy, r, start_angle, end_angle } => {
                if *r > 1e-9 {
                    let mut sweep = end_angle - start_angle;
                    while sweep <= 0.0 {
                        sweep += TAU;
                    }
                    let n_sub = ((sweep / TAU) * (segs as f64)).ceil().max(4.0) as usize;
                    let pts: Vec<[f64; 2]> = (0..=n_sub)
                        .map(|i| {
                            let th = start_angle + sweep * (i as f64) / (n_sub as f64);
                            [cx + r * th.cos(), cy + r * th.sin()]
                        })
                        .collect();
                    open_chains.push(pts);
                }
            }
        }
    }

    // Stitch open chains into closed loops by endpoint proximity.
    let snap_tol = 1e-4;
    let mut used = vec![false; open_chains.len()];
    for start_idx in 0..open_chains.len() {
        if used[start_idx] {
            continue;
        }
        used[start_idx] = true;
        let mut poly = open_chains[start_idx].clone();
        loop {
            let head = poly[0];
            let tail = *poly.last().unwrap();
            if poly.len() >= 3 && dist2(head, tail) <= snap_tol {
                poly.pop();
                loops.push(poly);
                break;
            }
            // Find an unused chain whose start or end matches `tail`.
            let mut found = None;
            for (j, ch) in open_chains.iter().enumerate() {
                if used[j] {
                    continue;
                }
                if dist2(tail, ch[0]) <= snap_tol {
                    found = Some((j, false));
                    break;
                }
                if dist2(tail, *ch.last().unwrap()) <= snap_tol {
                    found = Some((j, true));
                    break;
                }
            }
            if let Some((j, rev)) = found {
                used[j] = true;
                if rev {
                    for &p in open_chains[j].iter().rev().skip(1) {
                        poly.push(p);
                    }
                } else {
                    for &p in open_chains[j].iter().skip(1) {
                        poly.push(p);
                    }
                }
            } else {
                break;
            }
        }
    }

    // Deduplicate consecutive coincident points and filter degenerate loops.
    let mut clean_loops: Vec<Vec<[f64; 2]>> = Vec::new();
    for lp in loops {
        let mut out: Vec<[f64; 2]> = Vec::with_capacity(lp.len());
        for p in lp {
            if out.last().is_none_or(|&prev| dist2(prev, p) > 1e-8) {
                out.push(p);
            }
        }
        if out.len() >= 3 && dist2(out[0], *out.last().unwrap()) <= 1e-8 {
            out.pop();
        }
        if out.len() >= 3 && polygon_signed_area(&out).abs() > 1e-12 {
            clean_loops.push(out);
        }
    }

    // Determine containment depth: even depth -> outer (CCW), odd depth -> hole (CW).
    let n_loops = clean_loops.len();
    let mut depths = vec![0usize; n_loops];
    for i in 0..n_loops {
        let sample = clean_loops[i][0];
        let area_i = polygon_signed_area(&clean_loops[i]).abs();
        for j in 0..n_loops {
            if i == j {
                continue;
            }
            let area_j = polygon_signed_area(&clean_loops[j]).abs();
            if area_j > area_i && point_in_polygon(sample, &clean_loops[j]) {
                depths[i] += 1;
            }
        }
    }

    let mut tagged: Vec<(usize, f64, Vec<[f64; 2]>)> = clean_loops
        .into_iter()
        .enumerate()
        .map(|(i, mut lp)| {
            let area = polygon_signed_area(&lp);
            let want_ccw = depths[i] % 2 == 0;
            if (want_ccw && area < 0.0) || (!want_ccw && area > 0.0) {
                lp.reverse();
            }
            (depths[i], area.abs(), lp)
        })
        .collect();

    // Sort outer loops first (largest area first), then inner holes.
    tagged.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal))
    });

    tagged.into_iter().map(|(_, _, lp)| lp).collect()
}

/// Signed area of a 2D polygon (>0 for CCW, <0 for CW).
pub fn polygon_signed_area(pts: &[[f64; 2]]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let mut s = 0.0;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        s += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * s
}

/// Even-odd ray-casting point-in-polygon test.
pub fn point_in_polygon(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if ((a[1] > p[1]) != (b[1] > p[1]))
            && (p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0])
        {
            inside = !inside;
        }
    }
    inside
}

fn sample_catmull_rom(pts: &[[f64; 2]], closed: bool, sub: usize) -> Vec<[f64; 2]> {
    let n = pts.len();
    if n < 2 {
        return pts.to_vec();
    }
    let mut out = Vec::new();
    let seg_count = if closed { n } else { n - 1 };
    for i in 0..seg_count {
        let p0 = if closed {
            pts[(i + n - 1) % n]
        } else {
            pts[i.saturating_sub(1)]
        };
        let p1 = pts[i];
        let p2 = pts[(i + 1) % n];
        let p3 = if closed {
            pts[(i + 2) % n]
        } else {
            pts[(i + 2).min(n - 1)]
        };
        for s in 0..sub {
            let t = (s as f64) / (sub as f64);
            let t2 = t * t;
            let t3 = t2 * t;
            let x = 0.5
                * ((2.0 * p1[0])
                    + (-p0[0] + p2[0]) * t
                    + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
                    + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3);
            let y = 0.5
                * ((2.0 * p1[1])
                    + (-p0[1] + p2[1]) * t
                    + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
                    + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3);
            out.push([x, y]);
        }
    }
    if !closed {
        out.push(*pts.last().unwrap());
    }
    out
}

/// Parse an ASCII DXF string into a [`Sketch2D`] (`LINE`, `CIRCLE`, `ARC`, `LWPOLYLINE`).
pub fn import_dxf_sketch(text: &str) -> Result<Sketch2D, String> {
    let lines: Vec<&str> = text.lines().map(|l| l.trim()).collect();
    if lines.len() < 4 {
        return Err("DXF input too short".into());
    }

    let mut pairs: Vec<(i32, &str)> = Vec::with_capacity(lines.len() / 2);
    let mut i = 0;
    while i + 1 < lines.len() {
        if let Ok(code) = lines[i].parse::<i32>() {
            pairs.push((code, lines[i + 1]));
            i += 2;
        } else {
            i += 1;
        }
    }

    let mut sketch = Sketch2D::new(1, "DXF Import", SketchPlane::default());
    let mut in_entities = false;
    let mut idx = 0usize;

    while idx < pairs.len() {
        let (code, val) = pairs[idx];
        if code == 2 && val.eq_ignore_ascii_case("ENTITIES") {
            in_entities = true;
            idx += 1;
            continue;
        }
        if code == 0 && val.eq_ignore_ascii_case("ENDSEC") && in_entities {
            break;
        }
        if !in_entities {
            // Also allow minimal header-less DXF snippets starting directly with entity records.
            if code == 0
                && matches!(
                    val.to_ascii_uppercase().as_str(),
                    "LINE" | "CIRCLE" | "ARC" | "LWPOLYLINE"
                )
            {
                in_entities = true;
            } else {
                idx += 1;
                continue;
            }
        }

        if code == 0 {
            let kind = val.to_ascii_uppercase();
            idx += 1;
            let mut rec: Vec<(i32, &str)> = Vec::new();
            while idx < pairs.len() && pairs[idx].0 != 0 {
                rec.push(pairs[idx]);
                idx += 1;
            }
            match kind.as_str() {
                "LINE" => {
                    let mut x1 = 0.0;
                    let mut y1 = 0.0;
                    let mut x2 = 0.0;
                    let mut y2 = 0.0;
                    for (c, v) in rec {
                        let f = v.parse::<f64>().unwrap_or(0.0);
                        match c {
                            10 => x1 = f,
                            20 => y1 = f,
                            11 => x2 = f,
                            21 => y2 = f,
                            _ => {}
                        }
                    }
                    sketch.add_line(x1, y1, x2, y2, false);
                }
                "CIRCLE" => {
                    let mut cx = 0.0;
                    let mut cy = 0.0;
                    let mut r = 0.0;
                    for (c, v) in rec {
                        let f = v.parse::<f64>().unwrap_or(0.0);
                        match c {
                            10 => cx = f,
                            20 => cy = f,
                            40 => r = f,
                            _ => {}
                        }
                    }
                    if r > 0.0 {
                        sketch.add_circle(cx, cy, r, false);
                    }
                }
                "ARC" => {
                    let mut cx = 0.0;
                    let mut cy = 0.0;
                    let mut r = 0.0;
                    let mut sa = 0.0;
                    let mut ea = 0.0;
                    for (c, v) in rec {
                        let f = v.parse::<f64>().unwrap_or(0.0);
                        match c {
                            10 => cx = f,
                            20 => cy = f,
                            40 => r = f,
                            50 => sa = f.to_radians(),
                            51 => ea = f.to_radians(),
                            _ => {}
                        }
                    }
                    if r > 0.0 {
                        sketch.add_arc(cx, cy, r, sa, ea, false);
                    }
                }
                "LWPOLYLINE" => {
                    let mut closed = false;
                    let mut verts: Vec<([f64; 2], f64)> = Vec::new();
                    let mut cur_x: Option<f64> = None;
                    for (c, v) in rec {
                        match c {
                            70 => {
                                let flags = v.parse::<i32>().unwrap_or(0);
                                closed = (flags & 1) != 0;
                            }
                            10 => {
                                if let Some(x) = cur_x.take() {
                                    verts.push(([x, 0.0], 0.0));
                                }
                                cur_x = v.parse::<f64>().ok();
                            }
                            20 => {
                                let y = v.parse::<f64>().unwrap_or(0.0);
                                let x = cur_x.take().unwrap_or(0.0);
                                verts.push(([x, y], 0.0));
                            }
                            42 => {
                                if let Some(last) = verts.last_mut() {
                                    last.1 = v.parse::<f64>().unwrap_or(0.0);
                                }
                            }
                            _ => {}
                        }
                    }
                    let n = verts.len();
                    let seg_count = if closed { n } else { n.saturating_sub(1) };
                    for s in 0..seg_count {
                        let (p1, bulge) = verts[s];
                        let (p2, _) = verts[(s + 1) % n];
                        if bulge.abs() < 1e-9 {
                            sketch.add_line(p1[0], p1[1], p2[0], p2[1], false);
                        } else {
                            // Bulge = tan(included_angle / 4)
                            let theta = 4.0 * bulge.atan();
                            let dx = p2[0] - p1[0];
                            let dy = p2[1] - p1[1];
                            let chord = (dx * dx + dy * dy).sqrt();
                            let half_sin = (0.5 * theta).sin();
                            if chord > 1e-12 && half_sin.abs() > 1e-12 {
                                let r = (0.5 * chord / half_sin).abs();
                                let mid = [0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])];
                                let sag = (0.5 * chord) / (0.5 * theta).tan();
                                let nx = -dy / chord;
                                let ny = dx / chord;
                                let cx = mid[0] + nx * sag;
                                let cy = mid[1] + ny * sag;
                                let mut sa = (p1[1] - cy).atan2(p1[0] - cx);
                                let mut ea = (p2[1] - cy).atan2(p2[0] - cx);
                                if bulge < 0.0 {
                                    std::mem::swap(&mut sa, &mut ea);
                                }
                                sketch.add_arc(cx, cy, r, sa, ea, false);
                            } else {
                                sketch.add_line(p1[0], p1[1], p2[0], p2[1], false);
                            }
                        }
                    }
                }
                _ => {}
            }
        } else {
            idx += 1;
        }
    }

    if sketch.entities.is_empty() {
        return Err("no supported DXF entities (LINE/CIRCLE/ARC/LWPOLYLINE) found".into());
    }
    Ok(sketch)
}

/// Evaluate a scalar arithmetic expression with named parameters.
pub fn eval_expr(expr: &str, params: &BTreeMap<String, f64>) -> Result<f64, String> {
    let mut parser = ExprParser::new(expr, params);
    let val = parser.parse_add_sub()?;
    parser.skip_ws();
    if parser.pos < parser.bytes.len() {
        return Err(format!(
            "unexpected trailing token in expression '{expr}' at byte {}",
            parser.pos
        ));
    }
    if !val.is_finite() {
        return Err(format!("expression '{expr}' evaluated to non-finite value"));
    }
    Ok(val)
}

struct ExprParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    params: &'a BTreeMap<String, f64>,
}

impl<'a> ExprParser<'a> {
    fn new(s: &'a str, params: &'a BTreeMap<String, f64>) -> Self {
        Self { bytes: s.as_bytes(), pos: 0, params }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_add_sub(&mut self) -> Result<f64, String> {
        let mut lhs = self.parse_mul_div()?;
        loop {
            match self.peek() {
                Some(b'+') => {
                    self.pos += 1;
                    lhs += self.parse_mul_div()?;
                }
                Some(b'-') => {
                    self.pos += 1;
                    lhs -= self.parse_mul_div()?;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_mul_div(&mut self) -> Result<f64, String> {
        let mut lhs = self.parse_pow()?;
        loop {
            match self.peek() {
                Some(b'*') => {
                    self.pos += 1;
                    lhs *= self.parse_pow()?;
                }
                Some(b'/') => {
                    self.pos += 1;
                    let rhs = self.parse_pow()?;
                    if rhs.abs() < 1e-30 {
                        return Err("division by zero in expression".into());
                    }
                    lhs /= rhs;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_pow(&mut self) -> Result<f64, String> {
        let base = self.parse_unary()?;
        if self.peek() == Some(b'^') {
            self.pos += 1;
            let exp = self.parse_pow()?;
            Ok(base.powf(exp))
        } else {
            Ok(base)
        }
    }

    fn parse_unary(&mut self) -> Result<f64, String> {
        match self.peek() {
            Some(b'+') => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(b'-') => {
                self.pos += 1;
                Ok(-self.parse_unary()?)
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<f64, String> {
        match self.peek() {
            Some(b'(') => {
                self.pos += 1;
                let v = self.parse_add_sub()?;
                if self.peek() != Some(b')') {
                    return Err("unclosed '(' in expression".into());
                }
                self.pos += 1;
                Ok(v)
            }
            Some(c) if c.is_ascii_digit() || c == b'.' => {
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && (self.bytes[self.pos].is_ascii_digit() || self.bytes[self.pos] == b'.')
                {
                    self.pos += 1;
                }
                if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'e' | b'E') {
                    self.pos += 1;
                    if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'+' | b'-') {
                        self.pos += 1;
                    }
                    while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                        self.pos += 1;
                    }
                }
                let s = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|e| e.to_string())?;
                s.parse::<f64>().map_err(|e| format!("invalid number '{s}': {e}"))
            }
            Some(c) if c.is_ascii_alphabetic() || c == b'_' => {
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && (self.bytes[self.pos].is_ascii_alphanumeric() || self.bytes[self.pos] == b'_')
                {
                    self.pos += 1;
                }
                let ident = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|e| e.to_string())?;
                if self.peek() == Some(b'(') {
                    self.pos += 1;
                    let mut args = Vec::new();
                    if self.peek() != Some(b')') {
                        loop {
                            args.push(self.parse_add_sub()?);
                            if self.peek() == Some(b',') {
                                self.pos += 1;
                            } else {
                                break;
                            }
                        }
                    }
                    if self.peek() != Some(b')') {
                        return Err(format!("unclosed call '{ident}('"));
                    }
                    self.pos += 1;
                    eval_func(ident, &args)
                } else if let Some(&v) = self.params.get(ident) {
                    Ok(v)
                } else {
                    match ident {
                        "pi" | "PI" => Ok(PI),
                        "tau" | "TAU" => Ok(TAU),
                        _ => Err(format!("unknown parameter '{ident}'")),
                    }
                }
            }
            _ => Err(format!("unexpected token at byte {}", self.pos)),
        }
    }
}

fn eval_func(name: &str, args: &[f64]) -> Result<f64, String> {
    match (name, args) {
        ("sin", [a]) => Ok(a.sin()),
        ("cos", [a]) => Ok(a.cos()),
        ("tan", [a]) => Ok(a.tan()),
        ("sqrt", [a]) => Ok(a.sqrt()),
        ("abs", [a]) => Ok(a.abs()),
        ("min", [a, b]) => Ok(a.min(*b)),
        ("max", [a, b]) => Ok(a.max(*b)),
        ("atan2", [y, x]) => Ok(y.atan2(*x)),
        _ => Err(format!("unsupported function '{name}' with {} args", args.len())),
    }
}

fn dist2(a: [f64; 2], b: [f64; 2]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm3(v: [f64; 3]) -> [f64; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1e-15 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lm_solver_rectangle_and_tangent_circle_dof() {
        let mut sk = Sketch2D::new(1, "RectWithTangentCircle", SketchPlane::default());
        sk.set_param("W", 0.20);
        sk.set_param("H", 0.10);
        sk.set_param("R", 0.025);

        // Perturbed initial rectangle lines.
        let l_bot = sk.add_line(0.01, -0.02, 0.17, 0.01, false);
        let l_right = sk.add_line(0.18, 0.02, 0.22, 0.09, false);
        let l_top = sk.add_line(0.21, 0.12, 0.02, 0.08, false);
        let l_left = sk.add_line(-0.01, 0.09, 0.02, -0.01, false);
        let circ = sk.add_circle(0.14, 0.06, 0.03, false);

        // 4 coincidences + 1 fixed origin + 2 H + 2 V + 2 lengths => 16 eqs for 16 line vars.
        sk.add_constraint(SketchConstraint::Fixed {
            target: PointRef::start(l_bot),
            x: 0.0,
            y: 0.0,
        });
        sk.add_constraint(SketchConstraint::Coincident {
            a: PointRef::end(l_bot),
            b: PointRef::start(l_right),
        });
        sk.add_constraint(SketchConstraint::Coincident {
            a: PointRef::end(l_right),
            b: PointRef::start(l_top),
        });
        sk.add_constraint(SketchConstraint::Coincident {
            a: PointRef::end(l_top),
            b: PointRef::start(l_left),
        });
        sk.add_constraint(SketchConstraint::Coincident {
            a: PointRef::end(l_left),
            b: PointRef::start(l_bot),
        });
        sk.add_constraint(SketchConstraint::Horizontal { entity: l_bot });
        sk.add_constraint(SketchConstraint::Horizontal { entity: l_top });
        sk.add_constraint(SketchConstraint::Vertical { entity: l_left });
        sk.add_constraint(SketchConstraint::Vertical { entity: l_right });
        sk.add_constraint(SketchConstraint::Length {
            entity: l_bot,
            value: DimValue::Param("W".into()),
        });
        sk.add_constraint(SketchConstraint::Length {
            entity: l_left,
            value: DimValue::Param("H".into()),
        });

        // Circle: 3 vars constrained by Radius + 2 Tangent constraints => 0 DOF.
        sk.add_constraint(SketchConstraint::Radius {
            entity: circ,
            value: DimValue::Param("R".into()),
        });
        sk.add_constraint(SketchConstraint::Tangent { a: circ, b: l_top });
        sk.add_constraint(SketchConstraint::Tangent { a: circ, b: l_right });

        let report = solve_sketch(&mut sk, 80, 1e-10);
        assert!(report.converged, "LM failed: {:?}", report);
        assert_eq!(report.degrees_of_freedom, 0);
        assert_eq!(report.status, ConstraintStatus::FullyConstrained);
        assert!(report.residual_norm < 1e-10);

        let c = sk.entity(circ).unwrap();
        if let SketchEntityKind::Circle { cx, cy, r } = c.kind {
            assert!((r - 0.025).abs() < 1e-9, "r={r}");
            assert!(
                (cx - (0.20 - 0.025)).abs() < 1e-8,
                "cx={cx}, cy={cy}, r={r}, bot={:?}, right={:?}, top={:?}",
                sk.entity(l_bot).unwrap().kind,
                sk.entity(l_right).unwrap().kind,
                sk.entity(l_top).unwrap().kind
            );
            assert!((cy - (0.10 - 0.025)).abs() < 1e-8, "cy={cy}");
        } else {
            panic!("expected circle");
        }

        // Update parameter W and re-solve.
        sk.set_param("W", 0.30);
        let report2 = solve_sketch(&mut sk, 80, 1e-10);
        assert!(report2.converged);
        if let SketchEntityKind::Circle { cx, .. } = sk.entity(circ).unwrap().kind {
            assert!((cx - (0.30 - 0.025)).abs() < 1e-8);
        }

        // Extract loops: outer rect CCW + inner circle CW.
        let loops = extract_closed_loops(&sk, 24);
        assert_eq!(loops.len(), 2);
        assert!(polygon_signed_area(&loops[0]) > 0.0);
        assert!(polygon_signed_area(&loops[1]) < 0.0);
    }

    #[test]
    fn dxf_import_lines_circle_arc_lwpolyline() {
        let dxf = "\
0\nSECTION\n2\nENTITIES\n\
0\nLINE\n10\n0.0\n20\n0.0\n11\n1.0\n21\n0.0\n\
0\nCIRCLE\n10\n0.5\n20\n0.5\n40\n0.2\n\
0\nARC\n10\n0.0\n20\n0.0\n40\n1.0\n50\n0.0\n51\n90.0\n\
0\nLWPOLYLINE\n70\n1\n10\n0.0\n20\n0.0\n10\n2.0\n20\n0.0\n10\n2.0\n20\n1.0\n10\n0.0\n20\n1.0\n\
0\nENDSEC\n0\nEOF\n";
        let sk = import_dxf_sketch(dxf).expect("DXF parse failed");
        assert_eq!(sk.entities.len(), 7); // 1 line + 1 circle + 1 arc + 4 polyline edges
    }
}
