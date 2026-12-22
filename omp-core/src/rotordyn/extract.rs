//! Builds the lateral [`RotorModel`] of a `rotor_dynamics` analysis from the model map: the shaft
//! part wired to its 'rotor' interface, the bodies rigidly attached to it (disks, impellers, wheels),
//! and the bearings, bushings and joints that support it. When 'rotor' is not wired, the station
//! tables of the component describe the rotor instead.
//!
//! * Flexible shaft: an `fe_line` part with a beam element and a straight line geometry (world
//!   coordinates). Stations: both ends, every connection-area point of the part, the centres of
//!   mass of the disks and the bearing locations, subdivided to the mesh size of the part.
//!   Timoshenko shear for the Timoshenko elements, Euler–Bernoulli bending otherwise; rotary
//!   inertia and the gyroscopic moments of the section always.
//! * Rigid rotor: a `body`. One master station at its centre of mass carries the mass, the
//!   diametral and the polar inertia; bearing and support stations are rigidly slaved to it.
//! * Disks: `body` components wired directly to a connection area of the shaft or through a
//!   `fixed_joint`: mass m, polar inertia I_p = a·I·a about the rotor axis a, diametral inertia
//!   the mean of the two transverse principal values, placed at the axial position of the centre of
//!   mass.
//! * Supports: `bearing_journal` (linearized at its static equilibrium for every speed),
//!   `bearing_rolling` (Hertz tangent stiffness at the static load), `bushing` (lateral and tilt
//!   stiffness and damping), `revolute` / `cylindrical` (clamped station), `spherical` (pinned
//!   station), a `motor_rot` with a revolute or cylindrical guide (clamped). The far side of a
//!   support is taken as a rigid foundation.
//!
//! Frame: z along the shaft (end A to end B, or from the first to the last bearing of a rigid
//! rotor), y opposite to the gravity component normal to the axis (up), x = y × z.

use super::fem::{Bearing, BearingLaw, Disk, RotorModel, ShaftElement};
use crate::bearing::journal::{Film, JournalBearing};
use crate::bearing::rolling::{RollingBearing, e_eff};
use crate::geom::GeomSelector;
use crate::math::{euler_quat, qrot};
use crate::model::{Component, FnSpec, Project, Value};
use crate::params::P;

type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}
fn unit(a: V3) -> V3 {
    let n = norm(a);
    if n > 0.0 { scale(a, 1.0 / n) } else { a }
}

/// Rotor frame: origin, lateral axes x, y and the rotor axis z (unit vectors, world frame).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RotorFrame {
    pub origin: V3,
    pub ex: V3,
    pub ey: V3,
    pub ez: V3,
}

impl RotorFrame {
    /// Frame with the axis `ez`; y opposite to the lateral part of `gravity`.
    pub fn new(origin: V3, ez: V3, gravity: V3) -> RotorFrame {
        let ez = unit(ez);
        let gp = sub(gravity, scale(ez, dot(gravity, ez)));
        let ey = if norm(gp) > 1e-9 * norm(gravity).max(1e-300) && norm(gp) > 0.0 {
            unit(scale(gp, -1.0))
        } else {
            // any normal: the world axis least aligned with the rotor axis
            let w = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
                .into_iter()
                .min_by(|a, b| dot(*a, ez).abs().total_cmp(&dot(*b, ez).abs()))
                .unwrap_or([1.0, 0.0, 0.0]);
            unit(sub(w, scale(ez, dot(w, ez))))
        };
        RotorFrame { origin, ex: cross(ey, ez), ey, ez }
    }
    /// Axial coordinate of a world point [m].
    pub fn z_of(&self, p: V3) -> f64 {
        dot(sub(p, self.origin), self.ez)
    }
}

/// Rotor model with its provenance.
#[derive(Debug, Default)]
pub struct Extracted {
    pub model: RotorModel,
    pub frame: Option<RotorFrame>,
    /// description of where the rotor came from (log)
    pub source: String,
    /// model-check warnings (fallbacks, ignored components)
    pub warnings: Vec<String>,
    /// named response stations: disks first, then bearings
    pub stations: Vec<(String, usize)>,
    /// operating speed found on the map [rpm] (Const speed motor, body spin)
    pub op_rpm: Option<f64>,
    /// whether the station tables were used
    pub from_tables: bool,
}

/// Mass properties of a body in the world frame: mass [kg], centre of mass [m], inertia tensor
/// about the centre of mass [kg m²].
pub fn body_mass_props(p: &P) -> Result<(f64, V3, [[f64; 3]; 3]), String> {
    let c = p.comp;
    let q = euler_quat(p.vec3("rot")?);
    let pos = p.vec3("pos")?;
    let mode = p.choice("mass_mode");
    let shape = p.choice("shape");
    if matches!(shape.as_str(), "Capsule" | "Cone") {
        return Err(format!(
            "{}: capsule / cone bodies are not supported as rotor disks; use a Geometry Asset or given inertia",
            c.name
        ));
    }
    let asset = c.geom.as_ref().and_then(|g| p.project.geometry(g.asset_id));
    let env = crate::geom::eval::case_env(&p.project.cases, p.case);
    // unit-density volume, centroid and inertia [Ixx, Iyy, Izz, Ixy, Ixz, Iyz] in the body frame
    let unit_props = || -> Result<(f64, V3, [f64; 6]), String> {
        let a = asset.ok_or_else(|| format!("{}: mass mode '{mode}' needs a Geometry Asset", c.name))?;
        if let Some(crate::geom::eval::EvaluatedPrimitive::Cylinder { a: pa, b: pb, radius: r }) =
            a.single_primitive(&env)?
        {
            let ax = sub(pb, pa);
            let h = norm(ax);
            let n = unit(ax);
            let v = std::f64::consts::PI * r * r * h;
            let (ip, id) = (0.5 * v * r * r, v * (3.0 * r * r + h * h) / 12.0);
            // I = id (1 − n nᵀ) + ip n nᵀ
            let t = |i: usize, j: usize| -> f64 {
                let d = if i == j { 1.0 } else { 0.0 };
                id * (d - n[i] * n[j]) + ip * n[i] * n[j]
            };
            return Ok((v, scale(add(pa, pb), 0.5), [t(0, 0), t(1, 1), t(2, 2), t(0, 1), t(0, 2), t(1, 2)]));
        }
        let out = crate::geom::eval::eval_asset_cached(a, &env, Some(&p.project.geometries))?;
        let mp = crate::geom::sync::derive_mass_props(&out.preview, 1.0)
            .ok_or_else(|| format!("{}: the Geometry Asset has no volume", c.name))?;
        Ok((mp.volume, mp.centroid, mp.inertia))
    };
    let (m, com_l, i6) = match mode.as_str() {
        "Point mass" => (p.num("mass")?, [0.0; 3], [0.0; 6]),
        "Given mass and inertia" | "Given mass, COM and inertia" => {
            let (i1, i2) = (p.vec3("inertia")?, p.vec3("inertia_xy")?);
            let com = if mode == "Given mass, COM and inertia" {
                p.vec3("com")?
            } else {
                unit_props().map(|u| u.1).unwrap_or([0.0; 3])
            };
            (p.num("mass")?, com, [i1[0], i1[1], i1[2], i2[0], i2[1], i2[2]])
        }
        "Given mass (scaled inertia)" => {
            let (v, cen, i) = unit_props()?;
            let m = p.num("mass")?;
            (m, cen, i.map(|x| x * m / v))
        }
        _ => {
            let (v, cen, i) = unit_props()?;
            let rho = p.num("density")?;
            (rho * v, cen, i.map(|x| x * rho))
        }
    };
    let il = [[i6[0], i6[3], i6[4]], [i6[3], i6[1], i6[5]], [i6[4], i6[5], i6[2]]];
    // world inertia R I Rᵀ with the columns of R the rotated body axes
    let r: [V3; 3] = [qrot(q, [1.0, 0.0, 0.0]), qrot(q, [0.0, 1.0, 0.0]), qrot(q, [0.0, 0.0, 1.0])];
    let mut iw = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            for k in 0..3 {
                for l in 0..3 {
                    iw[a][b] += r[k][a] * il[k][l] * r[l][b];
                }
            }
        }
    }
    Ok((m, add(pos, qrot(q, com_l)), iw))
}

/// Polar and diametral inertia about the axis `a` of an inertia tensor.
fn polar_diametral(i: &[[f64; 3]; 3], a: V3) -> (f64, f64) {
    let ia = |v: V3| -> f64 { (0..3).map(|r| (0..3).map(|c| v[r] * i[r][c] * v[c]).sum::<f64>()).sum() };
    let ip = ia(a);
    let tr = i[0][0] + i[1][1] + i[2][2];
    (ip, 0.5 * (tr - ip))
}

/// Interface points of a component's Geometry Asset (Nearest point or box centre).
fn interface_points(p: &P) -> Vec<(String, V3)> {
    let Some(a) = p.comp.geom.as_ref().and_then(|g| p.project.geometry(g.asset_id)) else { return vec![] };
    a.interfaces
        .iter()
        .filter_map(|i| {
            i.selectors
                .iter()
                .find_map(|s| match s {
                    GeomSelector::Nearest { point } => Some(*point),
                    GeomSelector::Box { min, max } => Some(scale(add(*min, *max), 0.5)),
                    _ => None,
                })
                .map(|pt| (i.name.clone(), pt))
        })
        .collect()
}

/// The (component, interface) pairs wired to the interface `iface` of component `id`.
fn wired(project: &Project, id: u32, iface: &str) -> Vec<(u32, String)> {
    project
        .connections
        .iter()
        .filter_map(|c| {
            if c.a.comp == id && c.a.interface == iface {
                Some((c.b.comp, c.b.interface.clone()))
            } else if c.b.comp == id && c.b.interface == iface {
                Some((c.a.comp, c.a.interface.clone()))
            } else {
                None
            }
        })
        .collect()
}

/// Every (own interface, other component, other interface) wired to component `id`.
fn all_wired(project: &Project, id: u32) -> Vec<(String, u32, String)> {
    project
        .connections
        .iter()
        .filter_map(|c| {
            if c.a.comp == id {
                Some((c.a.interface.clone(), c.b.comp, c.b.interface.clone()))
            } else if c.b.comp == id {
                Some((c.b.interface.clone(), c.a.comp, c.a.interface.clone()))
            } else {
                None
            }
        })
        .collect()
}

/// A hydrodynamic journal bearing from the attributes of a `bearing_journal`.
pub fn journal_from_params(p: &P) -> Result<(JournalBearing, f64), String> {
    let jp = crate::bearing::comp::BearingJournalParams::try_read(p)?;
    let film = if jp.film.starts_with("Finite") {
        Film::Finite { n_theta: jp.n_theta.max(8) as usize, n_z: jp.n_z.max(2) as usize }
    } else {
        Film::Short
    };
    let mut b = JournalBearing::new(0.5 * jp.d, jp.l, jp.clearance, jp.mu, film);
    b.k_contact = jp.k_contact.max(0.0);
    Ok((b, jp.k_tilt.max(0.0)))
}

/// A rolling-element bearing from the attributes of a `bearing_rolling`.
pub fn rolling_from_params(p: &P) -> Result<RollingBearing, String> {
    let rp = crate::bearing::comp::BearingRollingParams::try_read(p)?;
    let ep = e_eff(rp.e_mod, rp.nu, rp.e_mod, rp.nu);
    let z = rp.z.max(0) as usize;
    let angled = matches!(rp.bearing_type.as_str(), "Angular contact ball" | "Tapered roller");
    let alpha0 = if angled { rp.alpha0.to_radians() } else { 0.0 };
    let mut b = if rp.bearing_type.ends_with("ball") {
        RollingBearing::ball(z, rp.d, rp.dm, alpha0, rp.clearance, rp.fi, rp.fo, ep, !angled)
    } else {
        RollingBearing::roller(z, rp.d, rp.dm, rp.length, alpha0, rp.clearance, ep)
    };
    if rp.k_contact > 0.0 {
        b.k = rp.k_contact;
    }
    b.c_contact = rp.c_contact.max(0.0);
    b.cage = rp.cage;
    Ok(b)
}

/// A support found on the map before the stations are known.
struct Support {
    name: String,
    pos: V3,
    kind: SupportKind,
}

enum SupportKind {
    Bearing(BearingLaw),
    Pinned,
    Clamped,
}

/// Operating speed [rpm] of a Const / Step speed motor driving the rotor.
fn motor_rpm(c: &Component) -> Option<f64> {
    let speed = matches!(c.params.get("mode"), Some(Value::Choice(m)) if m == "Speed");
    if !speed {
        return None;
    }
    let w = match c.params.get("fn") {
        Some(Value::Func(FnSpec::Const { v })) => *v,
        Some(Value::Func(FnSpec::Step { y1, .. })) => *y1,
        _ => return None,
    };
    (w != 0.0).then(|| w.abs() * 30.0 / std::f64::consts::PI)
}

/// Builds the rotor of the `rotor_dynamics` component `p` from the map (or from its tables).
pub fn extract(p: &P) -> Result<Extracted, String> {
    let project = p.project;
    let Some((sid, _)) = wired(project, p.comp.id, "rotor").into_iter().next() else {
        return from_tables(p);
    };
    let shaft = project.comp(sid).ok_or("the component wired to 'rotor' does not exist")?;
    let sp = P { comp: shaft, project, case: p.case };
    let mut ex = Extracted::default();
    let grav = project.study.gravity;
    let flexible = match shaft.kind.as_str() {
        "fe_line" => true,
        "body" => false,
        k => {
            return Err(format!(
                "'rotor' is wired to '{}' ({k}); wire it to the shaft: an FE Line Part (beam elements) or a rigid body",
                shaft.name
            ));
        }
    };

    // ---------------------------------------------------------------- shaft geometry / rigid body
    let mut rigid: Option<(f64, V3, [[f64; 3]; 3])> = None;
    let (frame, length, ifaces) = if flexible {
        let elem = sp.choice("element");
        if !crate::fe::params::BEAMS.contains(&elem.as_str()) {
            return Err(format!("{}: the shaft needs a beam element (it uses '{elem}')", shaft.name));
        }
        let asset = shaft
            .geom
            .as_ref()
            .and_then(|g| project.geometry(g.asset_id))
            .ok_or_else(|| format!("{}: the shaft has no line geometry", shaft.name))?;
        let env = crate::geom::eval::case_env(&project.cases, p.case);
        let out = crate::geom::eval::eval_asset_cached(asset, &env, Some(&project.geometries))?;
        let pts = out
            .curves_1d
            .first()
            .filter(|c| c.len() >= 2)
            .ok_or_else(|| format!("{}: the shaft geometry has no line", shaft.name))?;
        if out.curves_1d.len() > 1 {
            ex.warnings.push(format!(
                "{}: the shaft geometry has {} curves; only the first is the rotor",
                shaft.name,
                out.curves_1d.len()
            ));
        }
        let (a, b) = (pts[0], pts[pts.len() - 1]);
        let l = norm(sub(b, a));
        if !(l > 0.0) {
            return Err(format!("{}: the shaft line has zero length", shaft.name));
        }
        let ez = unit(sub(b, a));
        if pts.iter().any(|q| norm(cross(sub(*q, a), ez)) > 1e-6 * l) {
            return Err(format!("{}: the shaft line must be straight for the rotordynamics analysis", shaft.name));
        }
        (RotorFrame::new(a, ez, grav), l, interface_points(&sp))
    } else {
        let mp = body_mass_props(&sp)?;
        rigid = Some(mp);
        // provisional axis: the body z axis; replaced by the line through the bearings below
        let q = euler_quat(sp.vec3("rot")?);
        (RotorFrame::new(mp.1, qrot(q, [0.0, 0.0, 1.0]), grav), 0.0, interface_points(&sp))
    };
    let mut frame = frame;
    let iface_pt = |name: &str| -> Option<V3> { ifaces.iter().find(|(n, _)| n == name).map(|x| x.1) };

    // ---------------------------------------------------------------- attachments
    let mut disks: Vec<(String, f64, V3, [[f64; 3]; 3])> = vec![];
    let mut supports: Vec<Support> = vec![];
    let attach_body = |b: &Component, disks: &mut Vec<(String, f64, V3, [[f64; 3]; 3])>, warns: &mut Vec<String>| {
        if matches!(b.params.get("fixed"), Some(Value::Bool(true))) {
            warns.push(format!("{}: fixed body ignored as a rotor disk", b.name));
            return;
        }
        match body_mass_props(&P { comp: b, project, case: p.case }) {
            Ok((m, com, i)) => disks.push((b.name.clone(), m, com, i)),
            Err(e) => warns.push(format!("{e} (not added to the rotor)")),
        }
    };
    let wired_shaft_point = |own_iface: &str| -> Option<V3> { if flexible { iface_pt(own_iface) } else { None } };
    for (own, oid, oif) in all_wired(project, sid) {
        if oid == p.comp.id {
            continue;
        }
        let Some(o) = project.comp(oid) else { continue };
        let op = P { comp: o, project, case: p.case };
        match o.kind.as_str() {
            "body" => attach_body(o, &mut disks, &mut ex.warnings),
            "fixed_joint" => {
                let far = if oif == "A" { "B" } else { "A" };
                for (bid, _) in wired(project, oid, far) {
                    if let Some(b) = project.comp(bid).filter(|b| b.kind == "body") {
                        attach_body(b, &mut disks, &mut ex.warnings);
                    }
                }
            }
            "bearing_journal" | "bearing_rolling" | "bushing" => {
                let pos = support_pos(&op, &sp, wired_shaft_point(own.as_str()), rigid.map(|r| r.1));
                let far = if oif == "A" { "B" } else { "A" };
                for (hid, _) in wired(project, oid, far) {
                    if let Some(h) = project.comp(hid).filter(|h| h.kind != "ground") {
                        ex.warnings.push(format!("{}: its housing '{}' is taken as a rigid foundation", o.name, h.name));
                    }
                }
                if let Ok(ax) = op.vec3("axis")
                    && op.choice("axis_mode") != "In A frame"
                    && op.choice("axis_mode") != "In B frame"
                    && norm(ax) > 0.0
                    && dot(unit(ax), frame.ez).abs() < 0.99
                    && flexible
                {
                    ex.warnings.push(format!("{}: its axis is not parallel to the shaft", o.name));
                }
                let law = match o.kind.as_str() {
                    "bearing_journal" => {
                        let (law, k_tilt) = journal_from_params(&op)?;
                        BearingLaw::Journal { law: Box::new(law), k_tilt }
                    }
                    "bearing_rolling" => BearingLaw::Rolling { law: Box::new(rolling_from_params(&op)?) },
                    _ => {
                        let (kt, ct) = (op.vec3("kt")?, op.vec3("ct")?);
                        let spherical = op.choice("type").starts_with("Spherical");
                        let (kr, cr) = if spherical { ([0.0; 3], [0.0; 3]) } else { (op.vec3("kr").unwrap_or([0.0; 3]), op.vec3("cr").unwrap_or([0.0; 3])) };
                        if (kt[0] - kt[1]).abs() > 1e-6 * kt[0].abs().max(kt[1].abs()) {
                            ex.warnings.push(format!("{}: unequal lateral stiffnesses are averaged (isotropic support)", o.name));
                        }
                        let (k, c, r, d) = (0.5 * (kt[0] + kt[1]), 0.5 * (ct[0] + ct[1]), 0.5 * (kr[0] + kr[1]), 0.5 * (cr[0] + cr[1]));
                        let mut kk = [[0.0; 4]; 4];
                        let mut cc = [[0.0; 4]; 4];
                        for (i, (kv, cv)) in [(k, c), (k, c), (r, d), (r, d)].into_iter().enumerate() {
                            kk[i][i] = kv;
                            cc[i][i] = cv;
                        }
                        BearingLaw::Linear { k: kk, c: cc }
                    }
                };
                supports.push(Support { name: o.name.clone(), pos, kind: SupportKind::Bearing(law) });
            }
            "revolute" | "cylindrical" | "spherical" => {
                let pos = support_pos(&op, &sp, wired_shaft_point(own.as_str()), rigid.map(|r| r.1));
                let kind = if o.kind == "spherical" { SupportKind::Pinned } else { SupportKind::Clamped };
                supports.push(Support { name: o.name.clone(), pos, kind });
            }
            "motor_rot" => {
                if oif == "rotor" {
                    ex.op_rpm = ex.op_rpm.or(motor_rpm(o));
                }
                let guide = op.choice("guide");
                if guide == "Revolute" || guide == "Cylindrical" {
                    let pos = support_pos(&op, &sp, wired_shaft_point(own.as_str()), rigid.map(|r| r.1));
                    ex.warnings.push(format!("{}: its {guide} guide holds the shaft rigidly (clamped station); choose the guide 'Free' to leave the rotor on its bearings", o.name));
                    supports.push(Support { name: o.name.clone(), pos, kind: SupportKind::Clamped });
                }
            }
            "ground" => {
                let pos = wired_shaft_point(own.as_str()).unwrap_or(frame.origin);
                supports.push(Support { name: format!("{} (ground)", shaft.name), pos, kind: SupportKind::Clamped });
            }
            k if k.starts_with("ctl_") || matches!(k, "point_probe" | "relative_probe" | "energy_probe" | "rotor_dynamics") => {}
            _ => ex.warnings.push(format!("{}: '{}' is not part of the rotordynamic model (only bodies, fixed joints, bearings, bushings and joints are)", o.name, o.kind)),
        }
    }
    if supports.is_empty() {
        return Err(format!("{}: no bearings or supports are wired to the shaft", shaft.name));
    }

    let mut model = RotorModel::default();
    if let Some((m0, com0, i0)) = rigid {
        // rigid rotor: axis through the first and last support when they differ
        let (pa, pb) = (supports[0].pos, supports[supports.len() - 1].pos);
        let mut ez = frame.ez;
        if norm(sub(pb, pa)) > 1e-6 {
            ez = unit(sub(pb, pa));
        }
        // lump the attached bodies into the rigid rotor
        let (mut m, mut mom) = (m0, scale(com0, m0));
        for d in &disks {
            m += d.1;
            mom = add(mom, scale(d.2, d.1));
        }
        let com = scale(mom, 1.0 / m.max(1e-300));
        let mut it = [[0.0; 3]; 3];
        let mut add_body = |mb: f64, c: V3, i: &[[f64; 3]; 3]| {
            let r = sub(c, com);
            let r2 = dot(r, r);
            for a in 0..3 {
                for b in 0..3 {
                    it[a][b] += i[a][b] + mb * (if a == b { r2 } else { 0.0 } - r[a] * r[b]);
                }
            }
        };
        add_body(m0, com0, &i0);
        for d in &disks {
            add_body(d.1, d.2, &d.3);
        }
        frame = RotorFrame::new(com, ez, grav);
        let (ip, id) = polar_diametral(&it, frame.ez);
        let mut zs: Vec<f64> = vec![0.0];
        zs.extend(supports.iter().map(|s| frame.z_of(s.pos)));
        zs.sort_by(f64::total_cmp);
        zs.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
        model.z = zs;
        let node = |z: f64, zs: &[f64]| {
            zs.iter().enumerate().min_by(|a, b| (a.1 - z).abs().total_cmp(&(b.1 - z).abs())).map(|x| x.0).unwrap_or(0)
        };
        let master = node(0.0, &model.z);
        model.disks.push(Disk { name: shaft.name.clone(), node: master, m, id, ip });
        for s in 0..model.z.len() {
            if s != master {
                model.slaves.push((s, master));
            }
        }
        ex.stations.push((shaft.name.clone(), master));
        ex.op_rpm = ex.op_rpm.or_else(|| {
            let w = sp.vec3("angvel").ok().map(|w| dot(w, frame.ez).abs()).unwrap_or(0.0);
            (w > 0.0).then(|| w * 30.0 / std::f64::consts::PI)
        });
        ex.source = format!(
            "rigid rotor '{}' ({} kg with {} attached bodies, I_p = {:.4} kg·m², I_d = {:.4} kg·m²)",
            shaft.name,
            crate::model::fmt_num(m),
            disks.len(),
            ip,
            id
        );
        add_supports(&mut model, &mut ex, supports, &frame);
    } else {
        // flexible shaft: stations at the ends, interface points, disk centres and supports
        let lp = crate::fe::params::FeLineParams::try_read(&sp)?;
        let mut zs: Vec<f64> = vec![0.0, length];
        zs.extend(ifaces.iter().map(|(_, q)| frame.z_of(*q)).filter(|z| *z > -1e-9 && *z < length + 1e-9));
        zs.extend(disks.iter().map(|d| frame.z_of(d.2).clamp(0.0, length)));
        zs.extend(supports.iter().map(|s| frame.z_of(s.pos).clamp(0.0, length)));
        zs.sort_by(f64::total_cmp);
        zs.dedup_by(|a, b| (*a - *b).abs() < 1e-6 * length.max(1e-3));
        let h = shaft
            .geom
            .as_ref()
            .and_then(|g| project.geometry(g.asset_id))
            .and_then(|a| a.mesh_spec.as_ref().map(|m| m.size))
            .filter(|h| *h > 0.0)
            .unwrap_or(length / 20.0)
            .clamp(length / 200.0, length / 4.0);
        let mut z = vec![zs[0]];
        for w in zs.windows(2) {
            let n = ((w[1] - w[0]) / h - 1e-9).ceil().max(1.0) as usize;
            for k in 1..=n {
                z.push(w[0] + (w[1] - w[0]) * k as f64 / n as f64);
            }
        }
        model.z = z;
        let (d_out, rho) = if sp.choice("section") == "Circular" {
            (lp.wy, lp.rho)
        } else {
            // rectangular section: the circle of the mean second moment, density scaled to keep the mass
            let i = 0.5 * (lp.wz * lp.wy.powi(3) + lp.wy * lp.wz.powi(3)) / 12.0;
            let d = (64.0 * i / std::f64::consts::PI).powf(0.25);
            ex.warnings.push(format!("{}: rectangular section taken as a circular shaft of diameter {:.4} m with the same bending stiffness and mass", shaft.name, d));
            (d, lp.rho * lp.wy * lp.wz / (std::f64::consts::PI / 4.0 * d * d))
        };
        let shear = sp.choice("element").contains("Timoshenko");
        let beta =
            if p.boolean("internal_damping") && crate::fe::params::LINE_BETA.contains(&sp.choice("element").as_str()) {
                lp.beta.max(0.0)
            } else {
                0.0
            };
        let g = lp.e_mod / (2.0 * (1.0 + lp.nu));
        for i in 0..model.z.len() - 1 {
            model.elems.push(ShaftElement { n1: i, e: lp.e_mod, g, rho, d_out, d_in: 0.0, shear, beta });
        }
        let zs_all = model.z.clone();
        let node = |zz: f64| {
            zs_all
                .iter()
                .enumerate()
                .min_by(|a, b| (a.1 - zz).abs().total_cmp(&(b.1 - zz).abs()))
                .map(|x| x.0)
                .unwrap_or(0)
        };
        for d in &disks {
            let (ip, id) = polar_diametral(&d.3, frame.ez);
            let n = node(frame.z_of(d.2).clamp(0.0, length));
            model.disks.push(Disk { name: d.0.clone(), node: n, m: d.1, id, ip });
            ex.stations.push((d.0.clone(), n));
        }
        ex.source = format!(
            "shaft '{}' ({}, L = {} m, d = {} m, {} stations) with {} disks",
            shaft.name,
            sp.choice("element"),
            crate::model::fmt_num(length),
            crate::model::fmt_num(d_out),
            model.z.len(),
            disks.len()
        );
        add_supports(&mut model, &mut ex, supports, &frame);
    }
    model.gravity = [dot(grav, frame.ex), dot(grav, frame.ey)];
    ex.model = model;
    ex.frame = Some(frame);
    Ok(ex)
}

/// World location of a support: absolute position, offset from the shaft part, or the shaft
/// connection area it is wired to.
fn support_pos(op: &P, shaft: &P, area: Option<V3>, rigid_com: Option<V3>) -> V3 {
    let mode = op.choice("loc_mode");
    match mode.as_str() {
        "Absolute" => op.vec3("pos").unwrap_or([0.0; 3]),
        "Relative to A" | "Relative to B" => {
            let off = op.vec3("offset").unwrap_or([0.0; 3]);
            match (area, shaft.comp.kind.as_str()) {
                (Some(a), _) => add(a, off),
                (None, "body") => {
                    let q = euler_quat(shaft.vec3("rot").unwrap_or([0.0; 3]));
                    add(shaft.vec3("pos").unwrap_or([0.0; 3]), qrot(q, off))
                }
                _ => off,
            }
        }
        _ => area.or(rigid_com).unwrap_or([0.0; 3]),
    }
}

fn add_supports(model: &mut RotorModel, ex: &mut Extracted, supports: Vec<Support>, frame: &RotorFrame) {
    let zs = model.z.clone();
    let node = |zz: f64| {
        zs.iter().enumerate().min_by(|a, b| (a.1 - zz).abs().total_cmp(&(b.1 - zz).abs())).map(|x| x.0).unwrap_or(0)
    };
    for s in supports {
        let n = node(frame.z_of(s.pos));
        match s.kind {
            SupportKind::Bearing(law) => {
                ex.stations.push((s.name.clone(), n));
                model.bearings.push(Bearing { name: s.name, node: n, law, load: [0.0; 2] });
            }
            SupportKind::Pinned => model.pinned.push(n),
            SupportKind::Clamped => model.clamped.push(n),
        }
    }
}

/// Numbers of the non-empty, non-comment lines of a station table.
fn table_rows(text: &str) -> Vec<Vec<String>> {
    text.lines()
        .map(|l| l.split('#').next().unwrap_or("").trim())
        .filter(|l| !l.is_empty())
        .map(|l| {
            l.split(|c: char| c.is_whitespace() || c == ',' || c == ';')
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect()
        })
        .collect()
}

fn nums(row: &[String], n: usize, what: &str) -> Result<Vec<f64>, String> {
    let v: Vec<f64> = row
        .iter()
        .take(n)
        .map(|s| s.parse::<f64>())
        .collect::<Result<_, _>>()
        .map_err(|_| format!("{what}: '{}' is not a row of numbers", row.join(" ")))?;
    Ok(v)
}

/// Rotor from the station tables of the component (fallback when 'rotor' is not wired).
pub fn from_tables(p: &P) -> Result<Extracted, String> {
    let mut ex = Extracted { from_tables: true, ..Default::default() };
    let shaft = table_rows(&p.text("shaft_table"));
    if shaft.is_empty() {
        return Err("wire 'rotor' to the shaft (an FE Line Part with beam elements, or a rigid body), or describe the rotor in the station tables".into());
    }
    ex.warnings.push(
        "'rotor' is not wired: the rotor comes from the station tables of the analysis, not from the parts on the map"
            .into(),
    );
    let (e, nu, rho) = (p.num("t_e")?, p.num("t_nu")?, p.num("t_rho")?);
    let g = e / (2.0 * (1.0 + nu));
    let mut segs = vec![];
    let mut total = 0.0;
    for r in &shaft {
        let v = nums(r, r.len().min(3), "shaft table")?;
        if v.len() < 2 || !(v[0] > 0.0 && v[1] > 0.0) {
            return Err("shaft table: each row is 'length d_out [d_in]' in m".into());
        }
        let di = v.get(2).copied().unwrap_or(0.0);
        if !(di >= 0.0 && di < v[1]) {
            return Err("shaft table: the inner diameter must be smaller than the outer".into());
        }
        segs.push((total, total + v[0], v[1], di));
        total += v[0];
    }
    let disks = table_rows(&p.text("disk_table"));
    let brgs = table_rows(&p.text("bearing_table"));
    let mut zs: Vec<f64> = segs.iter().flat_map(|s| [s.0, s.1]).collect();
    let mut disk_rows = vec![];
    for (k, r) in disks.iter().enumerate() {
        let v = nums(r, 4, "disk table")?;
        if v.len() < 4 {
            return Err("disk table: each row is 'z m I_d I_p [name]'".into());
        }
        zs.push(v[0].clamp(0.0, total));
        disk_rows.push((r.get(4).cloned().unwrap_or(format!("disk {}", k + 1)), v));
    }
    let mut brg_rows = vec![];
    for (k, r) in brgs.iter().enumerate() {
        let n_num = r.iter().take_while(|s| s.parse::<f64>().is_ok()).count();
        let v = nums(r, n_num, "bearing table")?;
        if !(v.len() == 3 || v.len() == 5 || v.len() == 9) {
            return Err("bearing table: each row is 'z kxx kyy [kxy kyx [cxx cyy cxy cyx]] [name]'".into());
        }
        zs.push(v[0].clamp(0.0, total));
        brg_rows.push((r.get(n_num).cloned().unwrap_or(format!("bearing {}", k + 1)), v));
    }
    if brg_rows.is_empty() {
        return Err("bearing table: the rotor needs at least one bearing".into());
    }
    zs.sort_by(f64::total_cmp);
    zs.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    let h = total / 40.0;
    let mut z = vec![zs[0]];
    for w in zs.windows(2) {
        let n = ((w[1] - w[0]) / h - 1e-9).ceil().max(1.0) as usize;
        for k in 1..=n {
            z.push(w[0] + (w[1] - w[0]) * k as f64 / n as f64);
        }
    }
    let node = |zz: f64| {
        z.iter().enumerate().min_by(|a, b| (a.1 - zz).abs().total_cmp(&(b.1 - zz).abs())).map(|x| x.0).unwrap_or(0)
    };
    let mut m = RotorModel::default();
    for i in 0..z.len() - 1 {
        let zm = 0.5 * (z[i] + z[i + 1]);
        let s = segs.iter().find(|s| zm >= s.0 && zm <= s.1).unwrap_or(&segs[0]);
        m.elems.push(ShaftElement { n1: i, e, g, rho, d_out: s.2, d_in: s.3, shear: true, beta: 0.0 });
    }
    for (name, v) in disk_rows {
        let n = node(v[0]);
        m.disks.push(Disk { name: name.clone(), node: n, m: v[1], id: v[2], ip: v[3] });
        ex.stations.push((name, n));
    }
    for (name, v) in brg_rows {
        let n = node(v[0]);
        let mut k = [[0.0; 4]; 4];
        let mut c = [[0.0; 4]; 4];
        k[0][0] = v[1];
        k[1][1] = v[2];
        if v.len() >= 5 {
            k[0][1] = v[3];
            k[1][0] = v[4];
        }
        if v.len() == 9 {
            c[0][0] = v[5];
            c[1][1] = v[6];
            c[0][1] = v[7];
            c[1][0] = v[8];
        }
        ex.stations.push((name.clone(), n));
        m.bearings.push(Bearing { name, node: n, law: BearingLaw::Linear { k, c }, load: [0.0; 2] });
    }
    let gr = p.project.study.gravity;
    m.gravity = [0.0, -(gr[0] * gr[0] + gr[1] * gr[1] + gr[2] * gr[2]).sqrt()];
    m.z = z;
    ex.source = format!(
        "station tables ({} shaft segments, {} disks, {} bearings)",
        segs.len(),
        m.disks.len(),
        m.bearings.len()
    );
    ex.model = m;
    Ok(ex)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_points_up_against_gravity() {
        let f = RotorFrame::new([0.0; 3], [1.0, 0.0, 0.0], [0.0, 0.0, -9.81]);
        // ey points up (+z), ez along +x, so right-handed ex = ey × ez = (0, +1, 0)
        assert!((f.ey[2] - 1.0).abs() < 1e-12 && (f.ex[1] - 1.0).abs() < 1e-12, "{f:?}");
        assert!((dot(cross(f.ex, f.ey), f.ez) - 1.0).abs() < 1e-12);
        // gravity along the axis (vertical rotor): any normal
        let v = RotorFrame::new([0.0; 3], [0.0, 0.0, 1.0], [0.0, 0.0, -9.81]);
        assert!(dot(v.ey, v.ez).abs() < 1e-12 && (norm(v.ey) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn polar_and_diametral_inertia_of_a_disk() {
        // thin disk r = 0.3, t = 0.06, m = 133.2 kg about x
        let (m, r, t) = (133.2, 0.3, 0.06);
        let (ip, id) = (0.5 * m * r * r, m * (3.0 * r * r + t * t) / 12.0);
        let i = [[ip, 0.0, 0.0], [0.0, id, 0.0], [0.0, 0.0, id]];
        let (p, d) = polar_diametral(&i, [1.0, 0.0, 0.0]);
        assert!((p - ip).abs() < 1e-12 && (d - id).abs() < 1e-12);
    }

    #[test]
    fn station_table_rows() {
        let rows = table_rows("# z m Id Ip\n0.5, 10 0.1 0.2 wheel\n\n1.0 5 0.05 0.1\n");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0][4], "wheel");
        assert_eq!(nums(&rows[1], 4, "t").unwrap(), vec![1.0, 5.0, 0.05, 0.1]);
    }
}
