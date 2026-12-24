//! Pure-Rust OpenUSD `UsdPhysics` schema exporter for an OMP [`crate::model::Project`].
//!
//! Emits ASCII `.usda` conforming to the open OpenUSD `UsdPhysics` specification with zero C++
//! OpenUSD SDK or rendering dependencies (`omp-core` `services` layer):
//! * Stage units: `upAxis = "Z"`, `metersPerUnit = 1` [m], `kilogramsPerUnit = 1` [kg].
//! * Gravity: `g_vec = physics:gravityDirection * physics:gravityMagnitude` [m/s²].
//! * Body pose: `xformOp:translate = p_w` [m], `xformOp:orient = q_w = (w, x, y, z)` from Cardan
//!   Euler XYZ degrees `q = q_z * q_y * q_x` ([`crate::math::euler_quat`]).
//! * Velocities: `physics:velocity = v_w` [m/s], `physics:angularVelocity = ω_w * (180/π)` [deg/s].
//! * Inertia tensor: symmetric body tensor diagonalized via Jacobi eigendecomposition
//!   `J = R diag(I_p) R^T` with `det(R) = +1`.
//! * Joint frames: `localPos_k = q_k^{-1} (p_w - p_k)`, `localRot_k = q_k^{-1} q_j`.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const USD_STREAM_BUF_CAPACITY: usize = 64 * 1024;
static USD_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Summary of a pure-`Project` `UsdPhysics` export.
#[derive(Clone, Debug, Default)]
pub struct UsdPhysicsReport {
    /// Written `.usda` file path(s).
    pub files: Vec<PathBuf>,
    /// Number of USD prims defined.
    pub prims: usize,
    /// Non-fatal warnings emitted during export.
    pub warnings: Vec<String>,
}

struct AtomicTextWriter {
    dest: PathBuf,
    tmp: PathBuf,
    inner: Option<std::io::BufWriter<std::fs::File>>,
    err: Option<std::io::Error>,
    committed: bool,
}

impl AtomicTextWriter {
    fn create(dest: &Path) -> Result<Self, String> {
        let dir = dest
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let stem = dest.file_name().and_then(|s| s.to_str()).unwrap_or("scene.usda");
        let seq = USD_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = dir.join(format!(".{stem}.tmp.{}.{seq}", std::process::id()));
        let file = std::fs::File::create(&tmp).map_err(|e| format!("cannot create {}: {e}", tmp.display()))?;
        Ok(Self {
            dest: dest.to_path_buf(),
            tmp,
            inner: Some(std::io::BufWriter::with_capacity(USD_STREAM_BUF_CAPACITY, file)),
            err: None,
            committed: false,
        })
    }

    fn finish(mut self) -> Result<(), String> {
        if let Some(e) = self.err.take() {
            return Err(format!("cannot write {}: {e}", self.dest.display()));
        }
        if let Some(mut w) = self.inner.take() {
            w.flush().map_err(|e| format!("cannot flush {}: {e}", self.dest.display()))?;
        }
        #[cfg(windows)]
        let _ = std::fs::remove_file(&self.dest);
        std::fs::rename(&self.tmp, &self.dest).map_err(|e| format!("cannot rename to {}: {e}", self.dest.display()))?;
        self.committed = true;
        Ok(())
    }
}

impl std::fmt::Write for AtomicTextWriter {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        if self.err.is_some() {
            return Err(std::fmt::Error);
        }
        if let Some(w) = self.inner.as_mut() {
            if let Err(e) = w.write_all(s.as_bytes()) {
                self.err = Some(e);
                return Err(std::fmt::Error);
            }
        }
        Ok(())
    }
}

impl Drop for AtomicTextWriter {
    fn drop(&mut self) {
        self.inner.take();
        if !self.committed {
            let _ = std::fs::remove_file(&self.tmp);
        }
    }
}

fn ident(s: &str) -> String {
    let mut o: String = s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' }).collect();
    if o.is_empty() || o.as_bytes()[0].is_ascii_digit() {
        o.insert(0, '_');
    }
    o
}

#[derive(Default)]
struct Names(HashSet<String>);

impl Names {
    fn unique(&mut self, base: &str) -> String {
        let b = ident(base);
        let mut n = b.clone();
        let mut k = 2;
        while !self.0.insert(n.clone()) {
            n = format!("{b}_{k}");
            k += 1;
        }
        n
    }
}

fn usd_str(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push(' '),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn push_f32(o: &mut String, x: f32) {
    let x = if x.is_finite() { x } else { 0.0 };
    let _ = write!(o, "{x}");
}

fn push_f64(o: &mut String, x: f64) {
    let x = if x.is_finite() { x } else { 0.0 };
    let _ = write!(o, "{x}");
}

fn d3(p: [f64; 3]) -> String {
    let mut o = String::from("(");
    for (k, c) in p.iter().enumerate() {
        if k > 0 {
            o.push_str(", ");
        }
        push_f64(&mut o, *c);
    }
    o.push(')');
    o
}

fn v3_list(v: &[[f32; 3]]) -> String {
    let mut o = String::with_capacity(v.len() * 30 + 2);
    o.push('[');
    for (i, p) in v.iter().enumerate() {
        if i > 0 {
            o.push_str(", ");
        }
        o.push('(');
        for (k, c) in p.iter().enumerate() {
            if k > 0 {
                o.push_str(", ");
            }
            push_f32(&mut o, *c);
        }
        o.push(')');
    }
    o.push(']');
    o
}

fn i_list(v: impl Iterator<Item = u32>) -> String {
    let (lo, hi) = v.size_hint();
    let est = hi.unwrap_or(lo);
    let mut o = String::with_capacity(est.saturating_mul(7).saturating_add(2));
    o.push('[');
    for (i, x) in v.enumerate() {
        if i > 0 {
            o.push_str(", ");
        }
        let _ = write!(o, "{x}");
    }
    o.push(']');
    o
}

fn extent_of(p: &[[f32; 3]]) -> String {
    if p.is_empty() {
        return v3_list(&[[0.0; 3], [0.0; 3]]);
    }
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for q in p {
        for k in 0..3 {
            if q[k].is_finite() {
                lo[k] = lo[k].min(q[k]);
                hi[k] = hi[k].max(q[k]);
            }
        }
    }
    if !lo[0].is_finite() {
        return v3_list(&[[0.0; 3], [0.0; 3]]);
    }
    v3_list(&[lo, hi])
}

// --------------------------------------------------------------------------- UsdPhysics export

/// Pure-Rust OpenUSD `UsdPhysics` exporter for an OMP [`crate::model::Project`].
///
/// Emits valid ASCII `.usda` conforming to the open OpenUSD `UsdPhysics` specification with zero
/// C++ OpenUSD SDK dependency:
/// * `PhysicsScene` (`physics:gravityDirection`, `physics:gravityMagnitude`)
/// * Rigid bodies (`body`, `floor`, `ground`) as `Xform` prims with `PhysicsRigidBodyAPI`,
///   `PhysicsMassAPI`, and child collider prims (`Cube`, `Sphere`, `Cylinder`, `Mesh`) carrying
///   `PhysicsCollisionAPI` and `PhysicsMaterialAPI`
/// * Joints (`revolute`, `prismatic`, `spherical`, `fixed_joint`, `distance`) and driven joints
///   (`motor_rot`, `motor_lin`) as `PhysicsRevoluteJoint`, `PhysicsPrismaticJoint`,
///   `PhysicsSphericalJoint`, `PhysicsFixedJoint`, `PhysicsDistanceJoint` with optional
///   `PhysicsDriveAPI:angular` / `PhysicsDriveAPI:linear`.
pub fn write_usd_physics_usda(project: &crate::model::Project) -> Result<String, String> {
    let mut text = String::with_capacity(8192);
    let _report = write_usd_physics_to(&mut text, project)?;
    Ok(text)
}

/// Exports an OMP [`crate::model::Project`] directly to an ASCII `.usda` file carrying the
/// OpenUSD `UsdPhysics` scene description (streamed through a buffered sibling temp file, then atomically renamed).
pub fn export_usd_physics_project(project: &crate::model::Project, out: &Path) -> Result<UsdPhysicsReport, String> {
    if out.as_os_str().is_empty() {
        return Err("no output file".to_string());
    }
    let out_dir: PathBuf = out
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .map(|d| d.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("cannot create {}: {e}", out_dir.display()))?;
    let mut w = AtomicTextWriter::create(out)?;
    let mut report = write_usd_physics_to(&mut w, project)?;
    w.finish()?;
    report.files.push(out.to_path_buf());
    Ok(report)
}

fn write_usd_physics_to<W: std::fmt::Write>(text: &mut W, project: &crate::model::Project) -> Result<UsdPhysicsReport, String> {
    let mut report = UsdPhysicsReport::default();
    let _ = text.write_str("#usda 1.0\n(\n");
    let _ = text.write_str("    defaultPrim = \"World\"\n    metersPerUnit = 1\n    kilogramsPerUnit = 1\n    upAxis = \"Z\"\n");
    let _ = writeln!(text, "    doc = {}", usd_str(&format!("OpenMultiPhysics UsdPhysics scene '{}'", project.name)));
    let _ = text.write_str("    customLayerData = {\n");
    let _ = writeln!(text, "        string generator = {}", usd_str(&format!("OpenMultiPhysics {}", crate::VERSION)));
    let _ = writeln!(text, "        string source = {}", usd_str(&project.name));
    let _ = text.write_str("    }\n)\n\n");
    let _ = text.write_str("def Xform \"World\"\n{\n");
    report.prims += 1;
    append_usd_physics_prims(project, text, &mut report.prims, &mut report.warnings)?;
    let _ = text.write_str("}\n");
    Ok(report)
}

fn qconj(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

fn qnorm(q: [f64; 4]) -> [f64; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if !(n > 1e-15 && n.is_finite()) {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let s = if q[0] < 0.0 { -1.0 / n } else { 1.0 / n };
    [q[0] * s, q[1] * s, q[2] * s, q[3] * s]
}

fn v3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn v3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn v3_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn v3_norm(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn v3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn v3_unit(a: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let n = v3_norm(a);
    if n > 1e-12 && n.is_finite() { [a[0] / n, a[1] / n, a[2] / n] } else { fallback }
}

fn q4_text(q: [f64; 4]) -> String {
    let q = qnorm(q);
    let mut o = String::from("(");
    for (k, c) in q.iter().enumerate() {
        if k > 0 {
            o.push_str(", ");
        }
        push_f64(&mut o, *c);
    }
    o.push(')');
    o
}

/// Converts a proper 3x3 rotation matrix `r[row][col]` (`det(r) = +1`) into a unit quaternion `[w, x, y, z]`.
fn mat3_to_quat(r: [[f64; 3]; 3]) -> [f64; 4] {
    let tr = r[0][0] + r[1][1] + r[2][2];
    let q = if tr > 0.0 {
        let s = 2.0 * (tr + 1.0).sqrt();
        [0.25 * s, (r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s]
    } else if r[0][0] >= r[1][1] && r[0][0] >= r[2][2] {
        let s = 2.0 * (1.0 + r[0][0] - r[1][1] - r[2][2]).max(1e-30).sqrt();
        [(r[2][1] - r[1][2]) / s, 0.25 * s, (r[0][1] + r[1][0]) / s, (r[0][2] + r[2][0]) / s]
    } else if r[1][1] >= r[2][2] {
        let s = 2.0 * (1.0 + r[1][1] - r[0][0] - r[2][2]).max(1e-30).sqrt();
        [(r[0][2] - r[2][0]) / s, (r[0][1] + r[1][0]) / s, 0.25 * s, (r[1][2] + r[2][1]) / s]
    } else {
        let s = 2.0 * (1.0 + r[2][2] - r[0][0] - r[1][1]).max(1e-30).sqrt();
        [(r[1][0] - r[0][1]) / s, (r[0][2] + r[2][0]) / s, (r[1][2] + r[2][1]) / s, 0.25 * s]
    };
    qnorm(q)
}

/// Constructs a unit quaternion whose local +Z axis equals the unit vector `u`.
fn quat_from_z_axis(u: [f64; 3]) -> [f64; 4] {
    let z = v3_unit(u, [0.0, 0.0, 1.0]);
    let hint = if z[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let y = v3_unit(v3_cross(z, hint), [0.0, 1.0, 0.0]);
    let x = v3_unit(v3_cross(y, z), [1.0, 0.0, 0.0]);
    let r = [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]];
    mat3_to_quat(r)
}

/// Symmetric 3x3 Jacobi eigendecomposition of inertia tensor `J = [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]]`
/// into `(diagonalInertia, principalAxes)` such that `J = R(q) * diag(I_p) * R(q)^T`.
fn diagonalize_inertia(diag: [f64; 3], off: [f64; 3]) -> ([f64; 3], [f64; 4]) {
    if off[0].abs().max(off[1].abs()).max(off[2].abs()) < 1e-15 {
        return (diag, [1.0, 0.0, 0.0, 0.0]);
    }
    let mut a = [[diag[0], off[0], off[1]], [off[0], diag[1], off[2]], [off[1], off[2], diag[2]]];
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..32 {
        let pairs = [(0, 1), (0, 2), (1, 2)];
        let (p, q) =
            pairs.into_iter().max_by(|&(i, j), &(k, l)| a[i][j].abs().total_cmp(&a[k][l].abs())).unwrap_or((0, 1));
        let apq = a[p][q];
        if apq.abs() < 1e-14 {
            break;
        }
        let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
        let t =
            if tau >= 0.0 { 1.0 / (tau + (1.0 + tau * tau).sqrt()) } else { -1.0 / (-tau + (1.0 + tau * tau).sqrt()) };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let app = a[p][p];
        let aqq = a[q][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
        }
        for row in &mut v {
            let vrp = row[p];
            let vrq = row[q];
            row[p] = c * vrp - s * vrq;
            row[q] = s * vrp + c * vrq;
        }
    }
    // Enforce det(V) = +1 so V is a proper rotation matrix
    let det = v[0][0] * (v[1][1] * v[2][2] - v[1][2] * v[2][1]) - v[0][1] * (v[1][0] * v[2][2] - v[1][2] * v[2][0])
        + v[0][2] * (v[1][0] * v[2][1] - v[1][1] * v[2][0]);
    if det < 0.0 {
        for row in &mut v {
            row[2] = -row[2];
        }
    }
    ([a[0][0].max(1e-12), a[1][1].max(1e-12), a[2][2].max(1e-12)], mat3_to_quat(v))
}

fn eval_param_num(proj: &crate::model::Project, comp: &crate::model::Component, key: &str) -> f64 {
    let val = comp
        .params
        .get(key)
        .cloned()
        .or_else(|| crate::library::def(&comp.kind).and_then(|d| d.param(key)).map(|p| p.default.clone()));
    match val {
        Some(crate::model::Value::Num(v)) => v,
        Some(crate::model::Value::Int(i)) => i as f64,
        Some(crate::model::Value::Param(s)) => {
            proj.eval_attr_with_assets(&s, 0, &crate::model::attr_unit(&comp.kind, key)).unwrap_or(0.0)
        }
        _ => 0.0,
    }
}

fn eval_param_vec3(proj: &crate::model::Project, comp: &crate::model::Component, key: &str) -> [f64; 3] {
    let val = comp
        .params
        .get(key)
        .cloned()
        .or_else(|| crate::library::def(&comp.kind).and_then(|d| d.param(key)).map(|p| p.default.clone()));
    match val {
        Some(crate::model::Value::Vec3(v)) => v,
        Some(crate::model::Value::Param(s)) => {
            let unit = crate::model::attr_unit(&comp.kind, key);
            let parts: Vec<&str> = s.split(';').collect();
            if parts.len() == 3 {
                [
                    proj.eval_attr_with_assets(parts[0], 0, &unit).unwrap_or(0.0),
                    proj.eval_attr_with_assets(parts[1], 0, &unit).unwrap_or(0.0),
                    proj.eval_attr_with_assets(parts[2], 0, &unit).unwrap_or(0.0),
                ]
            } else {
                [0.0; 3]
            }
        }
        _ => [0.0; 3],
    }
}

fn eval_param_bool(comp: &crate::model::Component, key: &str) -> bool {
    let val = comp
        .params
        .get(key)
        .cloned()
        .or_else(|| crate::library::def(&comp.kind).and_then(|d| d.param(key)).map(|p| p.default.clone()));
    matches!(val, Some(crate::model::Value::Bool(true)))
}

fn eval_param_choice(comp: &crate::model::Component, key: &str) -> String {
    let val = comp
        .params
        .get(key)
        .cloned()
        .or_else(|| crate::library::def(&comp.kind).and_then(|d| d.param(key)).map(|p| p.default.clone()));
    match val {
        Some(crate::model::Value::Choice(s)) | Some(crate::model::Value::Text(s)) => s,
        _ => String::new(),
    }
}

fn eval_param_fn(proj: &crate::model::Project, comp: &crate::model::Component, key: &str) -> crate::model::FnSpec {
    let val = comp
        .params
        .get(key)
        .cloned()
        .or_else(|| crate::library::def(&comp.kind).and_then(|d| d.param(key)).map(|p| p.default.clone()));
    match val {
        Some(crate::model::Value::Func(f)) => proj.resolve_fn_fields(comp, key, &f, 0).unwrap_or(f),
        _ => crate::model::FnSpec::Const { v: 0.0 },
    }
}

#[derive(Clone, Debug)]
pub enum ColliderShape {
    Cube { center: [f64; 3], size: [f64; 3], rot: [f64; 4] },
    Sphere { center: [f64; 3], radius: f64 },
    Cylinder { center: [f64; 3], radius: f64, height: f64, axis: &'static str, rot: [f64; 4] },
    Ellipsoid { center: [f64; 3], semi: [f64; 3], rot: [f64; 4] },
    Mesh { verts: Vec<[f32; 3]>, tris: Vec<[u32; 3]> },
}

impl ColliderShape {
    /// Analytical `(volume [m³], unit-density diagonal inertia [m⁵], centroid [m], principal axes quat)` for primitives.
    fn unit_mass_props(&self) -> Option<(f64, [f64; 3], [f64; 3], [f64; 4])> {
        use std::f64::consts::PI;
        match self {
            ColliderShape::Cube { center, size, rot } => {
                let vol = size[0].abs() * size[1].abs() * size[2].abs();
                if vol <= 0.0 {
                    return None;
                }
                let i = [
                    vol * (size[1] * size[1] + size[2] * size[2]) / 12.0,
                    vol * (size[0] * size[0] + size[2] * size[2]) / 12.0,
                    vol * (size[0] * size[0] + size[1] * size[1]) / 12.0,
                ];
                Some((vol, i, *center, *rot))
            }
            ColliderShape::Sphere { center, radius } => {
                let r = radius.abs();
                let vol = (4.0 / 3.0) * PI * r * r * r;
                if vol <= 0.0 {
                    return None;
                }
                let i0 = 0.4 * vol * r * r;
                Some((vol, [i0, i0, i0], *center, [1.0, 0.0, 0.0, 0.0]))
            }
            ColliderShape::Cylinder { center, radius, height, axis, rot } => {
                let r = radius.abs();
                let h = height.abs();
                let vol = PI * r * r * h;
                if vol <= 0.0 {
                    return None;
                }
                let iax = 0.5 * vol * r * r;
                let iperp = vol * (3.0 * r * r + h * h) / 12.0;
                let i = match *axis {
                    "X" => [iax, iperp, iperp],
                    "Y" => [iperp, iax, iperp],
                    _ => [iperp, iperp, iax],
                };
                Some((vol, i, *center, *rot))
            }
            ColliderShape::Ellipsoid { center, semi, rot } => {
                let (a, b, c) = (semi[0].abs(), semi[1].abs(), semi[2].abs());
                let vol = (4.0 / 3.0) * PI * a * b * c;
                if vol <= 0.0 {
                    return None;
                }
                let i = [0.2 * vol * (b * b + c * c), 0.2 * vol * (a * a + c * c), 0.2 * vol * (a * a + b * b)];
                Some((vol, i, *center, *rot))
            }
            ColliderShape::Mesh { .. } => None,
        }
    }
}

struct PhysicsBodyExport {
    prim_path: String,
    pos: [f64; 3],
    quat: [f64; 4],
    lo: [f64; 3],
    hi: [f64; 3],
}

fn world_aabb(
    pos: [f64; 3],
    quat: [f64; 4],
    local_center: [f64; 3],
    local_rot: [f64; 4],
    half: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let c_w = v3_add(pos, crate::math::qrot(quat, local_center));
    let q_tot = qnorm(crate::math::qmul(quat, local_rot));
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for sx in [-1.0, 1.0] {
        for sy in [-1.0, 1.0] {
            for sz in [-1.0, 1.0] {
                let p = v3_add(c_w, crate::math::qrot(q_tot, [sx * half[0], sy * half[1], sz * half[2]]));
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
        }
    }
    (lo, hi)
}

pub fn collider_world_aabb(pos: [f64; 3], quat: [f64; 4], shape: Option<&ColliderShape>) -> ([f64; 3], [f64; 3]) {
    let Some(shape) = shape else {
        return (pos, pos);
    };
    match shape {
        ColliderShape::Cube { center, size, rot } => world_aabb(pos, quat, *center, *rot, v3_scale(*size, 0.5)),
        ColliderShape::Sphere { center, radius } => {
            let c_w = v3_add(pos, crate::math::qrot(quat, *center));
            let r = radius.abs();
            (v3_sub(c_w, [r; 3]), v3_add(c_w, [r; 3]))
        }
        ColliderShape::Cylinder { center, radius, height, axis, rot } => {
            let half = match *axis {
                "X" => [0.5 * height.abs(), radius.abs(), radius.abs()],
                "Y" => [radius.abs(), 0.5 * height.abs(), radius.abs()],
                _ => [radius.abs(), radius.abs(), 0.5 * height.abs()],
            };
            world_aabb(pos, quat, *center, *rot, half)
        }
        ColliderShape::Ellipsoid { center, semi, rot } => {
            world_aabb(pos, quat, *center, *rot, [semi[0].abs(), semi[1].abs(), semi[2].abs()])
        }
        ColliderShape::Mesh { verts, .. } => {
            if verts.is_empty() {
                return (pos, pos);
            }
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for v in verts {
                let p = v3_add(pos, crate::math::qrot(quat, [v[0] as f64, v[1] as f64, v[2] as f64]));
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
            (lo, hi)
        }
    }
}

fn write_collider_prim<W: std::fmt::Write>(
    out: &mut W,
    ind: &str,
    shape: &ColliderShape,
    collide: bool,
    friction: f64,
    restitution: f64,
    prims: &mut usize,
) {
    let i2 = format!("{ind}    ");
    let ty = match shape {
        ColliderShape::Cube { .. } => "Cube",
        ColliderShape::Sphere { .. } | ColliderShape::Ellipsoid { .. } => "Sphere",
        ColliderShape::Cylinder { .. } => "Cylinder",
        ColliderShape::Mesh { .. } => "Mesh",
    };
    let _ = writeln!(out, "{ind}def {ty} \"Collider\" (");
    let _ = writeln!(out, "{i2}prepend apiSchemas = [\"PhysicsCollisionAPI\", \"PhysicsMaterialAPI\"]");
    let _ = writeln!(out, "{ind})\n{ind}{{");
    *prims += 1;

    let mut ops: Vec<&'static str> = Vec::new();
    match shape {
        ColliderShape::Cube { center, size, rot } => {
            let _ = writeln!(out, "{i2}double size = 1");
            if v3_norm(*center) > 1e-12 {
                let _ = writeln!(out, "{i2}double3 xformOp:translate = {}", d3(*center));
                ops.push("xformOp:translate");
            }
            let q = qnorm(*rot);
            if (q[0] - 1.0).abs() > 1e-12 || v3_norm([q[1], q[2], q[3]]) > 1e-12 {
                let _ = writeln!(out, "{i2}quatf xformOp:orient = {}", q4_text(q));
                ops.push("xformOp:orient");
            }
            let _ = writeln!(out, "{i2}float3 xformOp:scale = {}", d3(*size));
            ops.push("xformOp:scale");
        }
        ColliderShape::Sphere { center, radius } => {
            let mut r = String::new();
            push_f64(&mut r, *radius);
            let _ = writeln!(out, "{i2}double radius = {r}");
            if v3_norm(*center) > 1e-12 {
                let _ = writeln!(out, "{i2}double3 xformOp:translate = {}", d3(*center));
                ops.push("xformOp:translate");
            }
        }
        ColliderShape::Cylinder { center, radius, height, axis, rot } => {
            let mut r = String::new();
            push_f64(&mut r, *radius);
            let mut h = String::new();
            push_f64(&mut h, *height);
            let _ = writeln!(out, "{i2}double radius = {r}");
            let _ = writeln!(out, "{i2}double height = {h}");
            let _ = writeln!(out, "{i2}uniform token axis = \"{axis}\"");
            if v3_norm(*center) > 1e-12 {
                let _ = writeln!(out, "{i2}double3 xformOp:translate = {}", d3(*center));
                ops.push("xformOp:translate");
            }
            let q = qnorm(*rot);
            if (q[0] - 1.0).abs() > 1e-12 || v3_norm([q[1], q[2], q[3]]) > 1e-12 {
                let _ = writeln!(out, "{i2}quatf xformOp:orient = {}", q4_text(q));
                ops.push("xformOp:orient");
            }
        }
        ColliderShape::Ellipsoid { center, semi, rot } => {
            let _ = writeln!(out, "{i2}double radius = 1");
            if v3_norm(*center) > 1e-12 {
                let _ = writeln!(out, "{i2}double3 xformOp:translate = {}", d3(*center));
                ops.push("xformOp:translate");
            }
            let q = qnorm(*rot);
            if (q[0] - 1.0).abs() > 1e-12 || v3_norm([q[1], q[2], q[3]]) > 1e-12 {
                let _ = writeln!(out, "{i2}quatf xformOp:orient = {}", q4_text(q));
                ops.push("xformOp:orient");
            }
            let _ = writeln!(out, "{i2}float3 xformOp:scale = {}", d3(*semi));
            ops.push("xformOp:scale");
        }
        ColliderShape::Mesh { verts, tris } => {
            let counts = i_list(std::iter::repeat_n(3u32, tris.len()));
            let indices = i_list(tris.iter().flat_map(|t| t.iter().copied()));
            let _ = writeln!(out, "{i2}int[] faceVertexCounts = {counts}");
            let _ = writeln!(out, "{i2}int[] faceVertexIndices = {indices}");
            let _ = writeln!(out, "{i2}point3f[] points = {}", v3_list(verts));
            let _ = writeln!(out, "{i2}float3[] extent = {}", extent_of(verts));
            let _ = writeln!(out, "{i2}uniform token subdivisionScheme = \"none\"");
            let _ = writeln!(out, "{i2}uniform token physics:approximation = \"convexHull\"");
        }
    }
    if !ops.is_empty() {
        let list: Vec<String> = ops.iter().map(|s| format!("\"{s}\"")).collect();
        let _ = writeln!(out, "{i2}uniform token[] xformOpOrder = [{}]", list.join(", "));
    }
    let _ = writeln!(out, "{i2}bool physics:collisionEnabled = {}", if collide { "true" } else { "false" });
    let mut fr = String::new();
    push_f64(&mut fr, friction.max(0.0));
    let mut re = String::new();
    push_f64(&mut re, restitution.clamp(0.0, 1.0));
    let _ = writeln!(out, "{i2}float physics:staticFriction = {fr}");
    let _ = writeln!(out, "{i2}float physics:dynamicFriction = {fr}");
    let _ = writeln!(out, "{i2}float physics:restitution = {re}");
    let _ = writeln!(out, "{ind}}}");
}

/// Finds the connected rigid-body component ID (`body`, `floor`, `ground`) reachable from `(comp_id, iface)`
/// over `project.connections`.
fn find_connected_body(
    project: &crate::model::Project,
    bodies: &HashMap<u32, PhysicsBodyExport>,
    comp_id: u32,
    iface: &str,
) -> Option<u32> {
    let mut visited: HashSet<(u32, String)> = HashSet::new();
    let mut stack: Vec<(u32, String)> = vec![(comp_id, iface.to_string())];
    while let Some((cid, iname)) = stack.pop() {
        if !visited.insert((cid, iname.clone())) {
            continue;
        }
        if cid != comp_id && bodies.contains_key(&cid) {
            return Some(cid);
        }
        for cn in &project.connections {
            if cn.a.comp == cid && cn.a.interface == iname {
                stack.push((cn.b.comp, cn.b.interface.clone()));
            } else if cn.b.comp == cid && cn.b.interface == iname {
                stack.push((cn.a.comp, cn.a.interface.clone()));
            }
        }
    }
    None
}

/// Resolves world-space joint origin and axis identically to `crate::assemble::resolve_location`.
fn resolve_joint_pose(
    project: &crate::model::Project,
    comp: &crate::model::Component,
    b0: Option<&PhysicsBodyExport>,
    b1: Option<&PhysicsBodyExport>,
    default_axis: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let (p0, q0) = b0.map_or(([0.0; 3], [1.0, 0.0, 0.0, 0.0]), |b| (b.pos, b.quat));
    let (p1, q1) = b1.map_or(([0.0; 3], [1.0, 0.0, 0.0, 0.0]), |b| (b.pos, b.quat));
    let mode = eval_param_choice(comp, "loc_mode");
    let pos = match mode.as_str() {
        "Absolute" => eval_param_vec3(project, comp, "pos"),
        "Relative to A" => v3_add(p0, crate::math::qrot(q0, eval_param_vec3(project, comp, "offset"))),
        "Relative to B" => v3_add(p1, crate::math::qrot(q1, eval_param_vec3(project, comp, "offset"))),
        _ => match (b0, b1) {
            (None, None) => [0.0; 3],
            (None, Some(b)) => b.pos,
            (Some(a), None) => a.pos,
            (Some(a), Some(b)) => {
                let mut p = [0.0; 3];
                for k in 0..3 {
                    let lo = a.lo[k].max(b.lo[k]);
                    let hi = a.hi[k].min(b.hi[k]);
                    p[k] = if lo <= hi {
                        0.5 * (lo + hi)
                    } else if a.hi[k] < b.lo[k] {
                        0.5 * (a.hi[k] + b.lo[k])
                    } else {
                        0.5 * (b.hi[k] + a.lo[k])
                    };
                }
                p
            }
        },
    };
    let axis = if comp.params.contains_key("axis")
        || crate::library::def(&comp.kind).and_then(|d| d.param("axis")).is_some()
    {
        let ax = eval_param_vec3(project, comp, "axis");
        let v = match eval_param_choice(comp, "axis_mode").as_str() {
            "In A frame" => crate::math::qrot(q0, ax),
            "In B frame" => crate::math::qrot(q1, ax),
            _ => ax,
        };
        v3_unit(v, default_axis)
    } else {
        default_axis
    };
    (pos, axis)
}

/// Chooses the `UsdPhysics` joint axis token (`"X"|"Y"|"Z"`) and world-frame joint quaternion `q_j`
/// such that `qrot(q_j, basis(token)) == u_w`.
fn joint_axis_frame(u_w: [f64; 3]) -> (&'static str, [f64; 4]) {
    let u = v3_unit(u_w, [0.0, 0.0, 1.0]);
    if (u[0] - 1.0).abs() < 1e-6 && u[1].abs() < 1e-6 && u[2].abs() < 1e-6 {
        ("X", [1.0, 0.0, 0.0, 0.0])
    } else if u[0].abs() < 1e-6 && (u[1] - 1.0).abs() < 1e-6 && u[2].abs() < 1e-6 {
        ("Y", [1.0, 0.0, 0.0, 0.0])
    } else if u[0].abs() < 1e-6 && u[1].abs() < 1e-6 && (u[2] - 1.0).abs() < 1e-6 {
        ("Z", [1.0, 0.0, 0.0, 0.0])
    } else {
        ("Z", quat_from_z_axis(u))
    }
}

/// Appends `/World/PhysicsScene` and `/World/Physics/{Bodies, Joints}` inside an open `/World` prim.
pub fn append_usd_physics_prims<W: std::fmt::Write>(
    project: &crate::model::Project,
    out: &mut W,
    prims: &mut usize,
    warnings: &mut Vec<String>,
) -> Result<(), String> {
    let rooted = project.rooted();
    let proj = rooted.resolve_choice_params(0);
    let env = crate::geom::eval::case_env(&proj.cases, 0);

    // ---- PhysicsScene
    let g = proj.study.gravity;
    let g_mag = v3_norm(g);
    let g_dir = if g_mag > 1e-12 { v3_scale(g, 1.0 / g_mag) } else { [0.0, 0.0, -1.0] };
    let mut g_mag_s = String::new();
    push_f64(&mut g_mag_s, g_mag);
    let _ = writeln!(out, "    def PhysicsScene \"PhysicsScene\"\n    {{");
    let _ = writeln!(out, "        vector3f physics:gravityDirection = {}", d3(g_dir));
    let _ = writeln!(out, "        float physics:gravityMagnitude = {g_mag_s}");
    let _ = writeln!(out, "    }}\n");
    *prims += 1;

    // ---- Physics root
    let _ = writeln!(out, "    def Xform \"Physics\"\n    {{");
    *prims += 1;

    // ---- Bodies
    let _ = writeln!(out, "        def Xform \"Bodies\"\n        {{");
    *prims += 1;
    let mut body_names = Names::default();
    let mut body_map: HashMap<u32, PhysicsBodyExport> = HashMap::new();

    for comp in &proj.components {
        match comp.kind.as_str() {
            "ground" => {
                let pname = body_names.unique(&comp.name);
                let path = format!("/World/Physics/Bodies/{pname}");
                let _ = writeln!(out, "            def Xform \"{pname}\" (");
                let _ = writeln!(out, "                prepend apiSchemas = [\"PhysicsRigidBodyAPI\"]");
                let _ = writeln!(
                    out,
                    "                customData = {{\n                    string omp:kind = \"ground\"\n                }}"
                );
                let _ = writeln!(out, "            )\n            {{");
                let _ = writeln!(out, "                double3 xformOp:translate = (0, 0, 0)");
                let _ = writeln!(out, "                quatf xformOp:orient = (1, 0, 0, 0)");
                let _ = writeln!(
                    out,
                    "                uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:orient\"]"
                );
                let _ = writeln!(out, "                bool physics:rigidBodyEnabled = true");
                let _ = writeln!(out, "                bool physics:kinematicEnabled = true");
                let _ = writeln!(out, "            }}");
                *prims += 1;
                body_map.insert(
                    comp.id,
                    PhysicsBodyExport {
                        prim_path: path,
                        pos: [0.0; 3],
                        quat: [1.0, 0.0, 0.0, 0.0],
                        lo: [0.0; 3],
                        hi: [0.0; 3],
                    },
                );
            }
            "floor" => {
                let pname = body_names.unique(&comp.name);
                let path = format!("/World/Physics/Bodies/{pname}");
                let friction = eval_param_num(&proj, comp, "friction");
                let restitution = eval_param_num(&proj, comp, "restitution");
                let (mut center, mut size, mut rot_deg) = ([0.0, 0.0, -0.1], [10.0, 10.0, 0.2], [0.0; 3]);
                if let Some(gr) = &comp.geom
                    && let Some(asset) = proj.geometry(gr.asset_id)
                    && let Ok(Some(crate::geom::eval::EvaluatedPrimitive::Box { center: c, size: sz, rot_deg: r })) =
                        asset.single_primitive(&env)
                {
                    center = c;
                    size = sz;
                    rot_deg = r;
                }
                let quat = crate::math::euler_quat(rot_deg);
                let _ = writeln!(out, "            def Xform \"{pname}\" (");
                let _ = writeln!(out, "                prepend apiSchemas = [\"PhysicsRigidBodyAPI\"]");
                let _ = writeln!(
                    out,
                    "                customData = {{\n                    string omp:kind = \"floor\"\n                }}"
                );
                let _ = writeln!(out, "            )\n            {{");
                let _ = writeln!(out, "                double3 xformOp:translate = {}", d3(center));
                let _ = writeln!(out, "                quatf xformOp:orient = {}", q4_text(quat));
                let _ = writeln!(
                    out,
                    "                uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:orient\"]"
                );
                let _ = writeln!(out, "                bool physics:rigidBodyEnabled = true");
                let _ = writeln!(out, "                bool physics:kinematicEnabled = true");
                let shape = ColliderShape::Cube { center: [0.0; 3], size, rot: [1.0, 0.0, 0.0, 0.0] };
                write_collider_prim(out, "                ", &shape, true, friction, restitution, prims);
                let _ = writeln!(out, "            }}");
                *prims += 1;
                let (lo, hi) = world_aabb(center, quat, [0.0; 3], [1.0, 0.0, 0.0, 0.0], v3_scale(size, 0.5));
                body_map.insert(comp.id, PhysicsBodyExport { prim_path: path, pos: center, quat, lo, hi });
            }
            "body" => {
                let pname = body_names.unique(&comp.name);
                let path = format!("/World/Physics/Bodies/{pname}");
                let pos = eval_param_vec3(&proj, comp, "pos");
                let rot_deg = eval_param_vec3(&proj, comp, "rot");
                let quat = crate::math::euler_quat(rot_deg);
                let fixed = eval_param_bool(comp, "fixed");
                let vel = eval_param_vec3(&proj, comp, "vel");
                let angvel_rad = eval_param_vec3(&proj, comp, "angvel");
                // OpenUSD UsdPhysics specifies physics:angularVelocity in deg/s
                let angvel_deg = [angvel_rad[0].to_degrees(), angvel_rad[1].to_degrees(), angvel_rad[2].to_degrees()];
                let collide = eval_param_bool(comp, "collide");
                let friction = eval_param_num(&proj, comp, "friction");
                let restitution = eval_param_num(&proj, comp, "restitution");
                let mass_mode = eval_param_choice(comp, "mass_mode");

                // Extract collider shape & optional mesh mass properties from bound GeometryAsset
                let mut collider: Option<ColliderShape> = None;
                let mut mesh_unit_props: Option<(f64, [f64; 6], [f64; 3])> = None;
                if mass_mode != "Point mass"
                    && let Some(gr) = &comp.geom
                    && let Some(asset) = proj.geometry(gr.asset_id)
                {
                    if asset.dim == crate::geom::GeomDim::D3 {
                        if let Ok(Some(prim)) = asset.single_primitive(&env) {
                            match prim {
                                crate::geom::eval::EvaluatedPrimitive::Box { center, size, rot_deg: r } => {
                                    collider =
                                        Some(ColliderShape::Cube { center, size, rot: crate::math::euler_quat(r) });
                                }
                                crate::geom::eval::EvaluatedPrimitive::Sphere { center, radius } => {
                                    collider = Some(ColliderShape::Sphere { center, radius });
                                }
                                crate::geom::eval::EvaluatedPrimitive::Cylinder { a, b, radius } => {
                                    let mid = v3_scale(v3_add(a, b), 0.5);
                                    let d = v3_sub(b, a);
                                    let h = v3_norm(d);
                                    if h > 1e-12 {
                                        let u = v3_scale(d, 1.0 / h);
                                        let (axis, rot) = joint_axis_frame(u);
                                        collider =
                                            Some(ColliderShape::Cylinder { center: mid, radius, height: h, axis, rot });
                                    }
                                }
                                crate::geom::eval::EvaluatedPrimitive::Ellipsoid { center, semi, rot_deg: r } => {
                                    collider = Some(ColliderShape::Ellipsoid {
                                        center,
                                        semi,
                                        rot: crate::math::euler_quat(r),
                                    });
                                }
                                _ => {}
                            }
                        }
                        if collider.is_none() {
                            match crate::geom::eval::eval_asset_cached(asset, &env, Some(&proj.geometries)) {
                                Ok(outcome)
                                    if !outcome.preview.verts.is_empty() && !outcome.preview.tris.is_empty() =>
                                {
                                    if let Some(mp) = crate::geom::sync::derive_mass_props(&outcome.preview, 1.0) {
                                        mesh_unit_props = Some((mp.volume, mp.inertia, mp.centroid));
                                    }
                                    let verts = outcome
                                        .preview
                                        .verts
                                        .iter()
                                        .map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
                                        .collect();
                                    collider = Some(ColliderShape::Mesh { verts, tris: outcome.preview.tris.clone() });
                                }
                                Ok(_) => warnings.push(format!(
                                    "'{}': geometry produced no mesh for UsdPhysics collider",
                                    comp.name
                                )),
                                Err(e) => warnings.push(format!("'{}': geometry evaluation failed ({e})", comp.name)),
                            }
                        }
                    }
                }

                // Resolve mass, diagonal inertia, principal axes, COM, and optional density
                let mut density_opt: Option<f64> = None;
                let mut com = [0.0; 3];
                let (mass, diag_i, principal_q) = match mass_mode.as_str() {
                    "From density" => {
                        let rho = eval_param_num(&proj, comp, "density").max(1e-9);
                        density_opt = Some(rho);
                        if let Some((vol, i_u, c, q)) = collider.as_ref().and_then(ColliderShape::unit_mass_props) {
                            com = c;
                            (rho * vol, v3_scale(i_u, rho), q)
                        } else if let Some((vol, i6, c)) = mesh_unit_props {
                            com = c;
                            let (d, q) = diagonalize_inertia(
                                [i6[0] * rho, i6[1] * rho, i6[2] * rho],
                                [i6[3] * rho, i6[4] * rho, i6[5] * rho],
                            );
                            (rho * vol, d, q)
                        } else {
                            let m = eval_param_num(&proj, comp, "mass").max(1e-9);
                            (m, [1e-2, 1e-2, 1e-2], [1.0, 0.0, 0.0, 0.0])
                        }
                    }
                    "Given mass (scaled inertia)" => {
                        let m = eval_param_num(&proj, comp, "mass").max(1e-9);
                        if let Some((vol, i_u, c, q)) = collider.as_ref().and_then(ColliderShape::unit_mass_props) {
                            com = c;
                            (m, v3_scale(i_u, m / vol), q)
                        } else if let Some((vol, i6, c)) = mesh_unit_props {
                            com = c;
                            let sc = m / vol;
                            let (d, q) = diagonalize_inertia(
                                [i6[0] * sc, i6[1] * sc, i6[2] * sc],
                                [i6[3] * sc, i6[4] * sc, i6[5] * sc],
                            );
                            (m, d, q)
                        } else {
                            (m, [1e-2, 1e-2, 1e-2], [1.0, 0.0, 0.0, 0.0])
                        }
                    }
                    "Given mass and inertia" => {
                        let m = eval_param_num(&proj, comp, "mass").max(1e-9);
                        let i1 = eval_param_vec3(&proj, comp, "inertia");
                        let i2 = eval_param_vec3(&proj, comp, "inertia_xy");
                        let (d, q) = diagonalize_inertia(i1, i2);
                        (m, d, q)
                    }
                    "Given mass, COM and inertia" => {
                        let m = eval_param_num(&proj, comp, "mass").max(1e-9);
                        com = eval_param_vec3(&proj, comp, "com");
                        let i1 = eval_param_vec3(&proj, comp, "inertia");
                        let i2 = eval_param_vec3(&proj, comp, "inertia_xy");
                        let (d, q) = diagonalize_inertia(i1, i2);
                        (m, d, q)
                    }
                    _ => {
                        // Point mass
                        let m = eval_param_num(&proj, comp, "mass").max(1e-9);
                        (m, [1e-3, 1e-3, 1e-3], [1.0, 0.0, 0.0, 0.0])
                    }
                };

                let _ = writeln!(out, "            def Xform \"{pname}\" (");
                let _ =
                    writeln!(out, "                prepend apiSchemas = [\"PhysicsRigidBodyAPI\", \"PhysicsMassAPI\"]");
                let _ = writeln!(out, "            )\n            {{");
                let _ = writeln!(out, "                double3 xformOp:translate = {}", d3(pos));
                let _ = writeln!(out, "                quatf xformOp:orient = {}", q4_text(quat));
                let _ = writeln!(
                    out,
                    "                uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:orient\"]"
                );
                let _ = writeln!(out, "                bool physics:rigidBodyEnabled = true");
                let _ = writeln!(
                    out,
                    "                bool physics:kinematicEnabled = {}",
                    if fixed { "true" } else { "false" }
                );
                let _ = writeln!(out, "                vector3f physics:velocity = {}", d3(vel));
                let _ = writeln!(out, "                vector3f physics:angularVelocity = {}", d3(angvel_deg));
                let mut m_s = String::new();
                push_f64(&mut m_s, mass);
                let _ = writeln!(out, "                float physics:mass = {m_s}");
                if let Some(rho) = density_opt {
                    let mut r_s = String::new();
                    push_f64(&mut r_s, rho);
                    let _ = writeln!(out, "                float physics:density = {r_s}");
                }
                let _ = writeln!(out, "                float3 physics:diagonalInertia = {}", d3(diag_i));
                if v3_norm(com) > 1e-12 {
                    let _ = writeln!(out, "                point3f physics:centerOfMass = {}", d3(com));
                }
                let pq = qnorm(principal_q);
                if (pq[0] - 1.0).abs() > 1e-9 || v3_norm([pq[1], pq[2], pq[3]]) > 1e-9 {
                    let _ = writeln!(out, "                quatf physics:principalAxes = {}", q4_text(pq));
                }
                if let Some(ref shape) = collider {
                    write_collider_prim(out, "                ", shape, collide, friction, restitution, prims);
                }
                let _ = writeln!(out, "            }}");
                *prims += 1;

                let (lo, hi) = collider_world_aabb(pos, quat, collider.as_ref());
                body_map.insert(comp.id, PhysicsBodyExport { prim_path: path, pos, quat, lo, hi });
            }
            _ => {}
        }
    }
    let _ = writeln!(out, "        }}\n");

    // ---- Joints
    let _ = writeln!(out, "        def Scope \"Joints\"\n        {{");
    *prims += 1;
    let mut joint_names = Names::default();
    let i1 = "            ";
    let i2 = "                ";

    // Per OpenUSD UsdPhysics specification:
    //   physics:body0 = parent / reference body (OMP `B`, `stator`, `guide`; omitted for world)
    //   physics:body1 = child / moving body (OMP `A`, `rotor`, `slider`)
    for comp in &proj.components {
        match comp.kind.as_str() {
            "revolute" | "prismatic" | "spherical" | "fixed_joint" => {
                let ba_id = find_connected_body(&proj, &body_map, comp.id, "A");
                let bb_id = find_connected_body(&proj, &body_map, comp.id, "B");
                let ba = ba_id.and_then(|id| body_map.get(&id));
                let bb = bb_id.and_then(|id| body_map.get(&id));
                let (pos_w, axis_w) = resolve_joint_pose(&proj, comp, ba, bb, [0.0, 0.0, 1.0]);
                let (axis_tok, q_joint) = if matches!(comp.kind.as_str(), "revolute" | "prismatic") {
                    joint_axis_frame(axis_w)
                } else {
                    ("Z", [1.0, 0.0, 0.0, 0.0])
                };
                let (b0, b1) = (bb, ba);
                let (p0, q0) = b0.map_or(([0.0; 3], [1.0, 0.0, 0.0, 0.0]), |b| (b.pos, b.quat));
                let (p1, q1) = b1.map_or(([0.0; 3], [1.0, 0.0, 0.0, 0.0]), |b| (b.pos, b.quat));
                let local_pos0 = crate::math::qrot(qconj(q0), v3_sub(pos_w, p0));
                let local_pos1 = crate::math::qrot(qconj(q1), v3_sub(pos_w, p1));
                let local_rot0 = qnorm(crate::math::qmul(qconj(q0), q_joint));
                let local_rot1 = qnorm(crate::math::qmul(qconj(q1), q_joint));
                let usd_ty = match comp.kind.as_str() {
                    "revolute" => "PhysicsRevoluteJoint",
                    "prismatic" => "PhysicsPrismaticJoint",
                    "spherical" => "PhysicsSphericalJoint",
                    _ => "PhysicsFixedJoint",
                };
                let jname = joint_names.unique(&comp.name);
                let _ = writeln!(out, "{i1}def {usd_ty} \"{jname}\"\n{i1}{{");
                *prims += 1;
                let _ = writeln!(out, "{i2}bool physics:jointEnabled = true");
                if let Some(b) = b0 {
                    let _ = writeln!(out, "{i2}rel physics:body0 = <{}>", b.prim_path);
                }
                if let Some(b) = b1 {
                    let _ = writeln!(out, "{i2}rel physics:body1 = <{}>", b.prim_path);
                }
                let _ = writeln!(out, "{i2}point3f physics:localPos0 = {}", d3(local_pos0));
                let _ = writeln!(out, "{i2}quatf physics:localRot0 = {}", q4_text(local_rot0));
                let _ = writeln!(out, "{i2}point3f physics:localPos1 = {}", d3(local_pos1));
                let _ = writeln!(out, "{i2}quatf physics:localRot1 = {}", q4_text(local_rot1));
                if matches!(comp.kind.as_str(), "revolute" | "prismatic" | "spherical") {
                    let _ = writeln!(out, "{i2}uniform token physics:axis = \"{axis_tok}\"");
                }
                if matches!(comp.kind.as_str(), "revolute" | "prismatic") && eval_param_bool(comp, "limits") {
                    let lo = eval_param_num(&proj, comp, "lim_min");
                    let hi = eval_param_num(&proj, comp, "lim_max");
                    // UsdPhysics revolute limits are in degrees; prismatic limits are in meters
                    let (lo_u, hi_u) =
                        if comp.kind == "revolute" { (lo.to_degrees(), hi.to_degrees()) } else { (lo, hi) };
                    let mut lo_s = String::new();
                    push_f64(&mut lo_s, lo_u);
                    let mut hi_s = String::new();
                    push_f64(&mut hi_s, hi_u);
                    let _ = writeln!(out, "{i2}float physics:lowerLimit = {lo_s}");
                    let _ = writeln!(out, "{i2}float physics:upperLimit = {hi_s}");
                }
                let _ = writeln!(out, "{i1}}}");
            }
            "distance" => {
                let ba_id = find_connected_body(&proj, &body_map, comp.id, "A");
                let bb_id = find_connected_body(&proj, &body_map, comp.id, "B");
                let ba = ba_id.and_then(|id| body_map.get(&id));
                let bb = bb_id.and_then(|id| body_map.get(&id));
                let (pa_b, qa_b) = ba.map_or(([0.0; 3], [1.0, 0.0, 0.0, 0.0]), |b| (b.pos, b.quat));
                let (pb_b, qb_b) = bb.map_or(([0.0; 3], [1.0, 0.0, 0.0, 0.0]), |b| (b.pos, b.quat));
                let (pa_w, pb_w) = match eval_param_choice(comp, "pt_mode").as_str() {
                    "Relative to parts" => (
                        v3_add(pa_b, crate::math::qrot(qa_b, eval_param_vec3(&proj, comp, "pa"))),
                        v3_add(pb_b, crate::math::qrot(qb_b, eval_param_vec3(&proj, comp, "pb"))),
                    ),
                    "Part origins" => (pa_b, pb_b),
                    _ => (eval_param_vec3(&proj, comp, "pa"), eval_param_vec3(&proj, comp, "pb")),
                };
                // body0 <-> B (point pb_w), body1 <-> A (point pa_w)
                let (b0, b1) = (bb, ba);
                let local_pos0 = crate::math::qrot(qconj(qb_b), v3_sub(pb_w, pb_b));
                let local_pos1 = crate::math::qrot(qconj(qa_b), v3_sub(pa_w, pa_b));
                let dist = v3_norm(v3_sub(pb_w, pa_w));
                let mut dist_s = String::new();
                push_f64(&mut dist_s, dist);
                let jname = joint_names.unique(&comp.name);
                let _ = writeln!(out, "{i1}def PhysicsDistanceJoint \"{jname}\"\n{i1}{{");
                *prims += 1;
                let _ = writeln!(out, "{i2}bool physics:jointEnabled = true");
                if let Some(b) = b0 {
                    let _ = writeln!(out, "{i2}rel physics:body0 = <{}>", b.prim_path);
                }
                if let Some(b) = b1 {
                    let _ = writeln!(out, "{i2}rel physics:body1 = <{}>", b.prim_path);
                }
                let _ = writeln!(out, "{i2}point3f physics:localPos0 = {}", d3(local_pos0));
                let _ = writeln!(out, "{i2}quatf physics:localRot0 = (1, 0, 0, 0)");
                let _ = writeln!(out, "{i2}point3f physics:localPos1 = {}", d3(local_pos1));
                let _ = writeln!(out, "{i2}quatf physics:localRot1 = (1, 0, 0, 0)");
                let _ = writeln!(out, "{i2}float physics:minDistance = {dist_s}");
                let _ = writeln!(out, "{i2}float physics:maxDistance = {dist_s}");
                let _ = writeln!(out, "{i1}}}");
            }
            "motor_rot" | "motor_lin" => {
                let is_rot = comp.kind == "motor_rot";
                let (if_a, if_b, def_ax) =
                    if is_rot { ("rotor", "stator", [0.0, 0.0, 1.0]) } else { ("slider", "guide", [1.0, 0.0, 0.0]) };
                let ba_id = find_connected_body(&proj, &body_map, comp.id, if_a);
                let bb_id = find_connected_body(&proj, &body_map, comp.id, if_b);
                let ba = ba_id.and_then(|id| body_map.get(&id));
                let bb = bb_id.and_then(|id| body_map.get(&id));
                let (pos_w, axis_w) = resolve_joint_pose(&proj, comp, ba, bb, def_ax);
                let (axis_tok, q_joint) = joint_axis_frame(axis_w);
                // body0 <-> stator/guide (parent/reference), body1 <-> rotor/slider (child/moving)
                let (b0, b1) = (bb, ba);
                let (p0, q0) = b0.map_or(([0.0; 3], [1.0, 0.0, 0.0, 0.0]), |b| (b.pos, b.quat));
                let (p1, q1) = b1.map_or(([0.0; 3], [1.0, 0.0, 0.0, 0.0]), |b| (b.pos, b.quat));
                let local_pos0 = crate::math::qrot(qconj(q0), v3_sub(pos_w, p0));
                let local_pos1 = crate::math::qrot(qconj(q1), v3_sub(pos_w, p1));
                let local_rot0 = qnorm(crate::math::qmul(qconj(q0), q_joint));
                let local_rot1 = qnorm(crate::math::qmul(qconj(q1), q_joint));

                let mode = eval_param_choice(comp, "mode");
                let fspec = eval_param_fn(&proj, comp, "fn");
                if !matches!(fspec, crate::model::FnSpec::Const { .. }) {
                    warnings.push(format!(
                        "'{}': time-varying motor setpoint exported as initial t = 0 target in PhysicsDriveAPI",
                        comp.name
                    ));
                }
                let v0 = fspec.eval(0.0);
                // UsdPhysics angular drive targetPosition/targetVelocity are in deg / deg/s; linear in m / m/s
                let (stiff, damp, tpos, tvel, max_f) = match (is_rot, mode.as_str()) {
                    (true, "Angle") => (1e4, 1e2, v0.to_degrees(), 0.0, 1e6),
                    (true, "Speed") => (0.0, 1e3, 0.0, v0.to_degrees(), 1e6),
                    (true, _) => (0.0, 0.0, 0.0, 0.0, v0.abs()),
                    (false, "Position") => (1e5, 1e3, v0, 0.0, 1e6),
                    (false, "Speed") => (0.0, 1e4, 0.0, v0, 1e6),
                    (false, _) => (0.0, 0.0, 0.0, 0.0, v0.abs()),
                };
                let (usd_ty, drive_ns) =
                    if is_rot { ("PhysicsRevoluteJoint", "angular") } else { ("PhysicsPrismaticJoint", "linear") };
                let jname = joint_names.unique(&comp.name);
                let _ = writeln!(out, "{i1}def {usd_ty} \"{jname}\" (");
                let _ = writeln!(out, "{i2}prepend apiSchemas = [\"PhysicsDriveAPI:{drive_ns}\"]");
                if matches!(mode.as_str(), "Torque" | "Force") {
                    let mut v0_s = String::new();
                    push_f64(&mut v0_s, v0);
                    let _ = writeln!(
                        out,
                        "{i2}customData = {{\n{i2}    string omp:motorMode = {}\n{i2}    double omp:motorValue = {v0_s}\n{i2}}}",
                        usd_str(&mode)
                    );
                }
                let _ = writeln!(out, "{i1})\n{i1}{{");
                *prims += 1;
                let _ = writeln!(out, "{i2}bool physics:jointEnabled = true");
                if let Some(b) = b0 {
                    let _ = writeln!(out, "{i2}rel physics:body0 = <{}>", b.prim_path);
                }
                if let Some(b) = b1 {
                    let _ = writeln!(out, "{i2}rel physics:body1 = <{}>", b.prim_path);
                }
                let _ = writeln!(out, "{i2}point3f physics:localPos0 = {}", d3(local_pos0));
                let _ = writeln!(out, "{i2}quatf physics:localRot0 = {}", q4_text(local_rot0));
                let _ = writeln!(out, "{i2}point3f physics:localPos1 = {}", d3(local_pos1));
                let _ = writeln!(out, "{i2}quatf physics:localRot1 = {}", q4_text(local_rot1));
                let _ = writeln!(out, "{i2}uniform token physics:axis = \"{axis_tok}\"");
                let _ = writeln!(out, "{i2}uniform token drive:{drive_ns}:physics:type = \"force\"");
                let fmt_val = |x: f64| {
                    let mut s = String::new();
                    push_f64(&mut s, x);
                    s
                };
                let _ = writeln!(out, "{i2}float drive:{drive_ns}:physics:stiffness = {}", fmt_val(stiff));
                let _ = writeln!(out, "{i2}float drive:{drive_ns}:physics:damping = {}", fmt_val(damp));
                let _ = writeln!(out, "{i2}float drive:{drive_ns}:physics:targetPosition = {}", fmt_val(tpos));
                let _ = writeln!(out, "{i2}float drive:{drive_ns}:physics:targetVelocity = {}", fmt_val(tvel));
                let _ = writeln!(out, "{i2}float drive:{drive_ns}:physics:maxForce = {}", fmt_val(max_f));
                let _ = writeln!(out, "{i1}}}");
            }
            _ => {}
        }
    }
    let _ = writeln!(out, "        }}");
    let _ = writeln!(out, "    }}");
    Ok(())
}
