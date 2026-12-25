//! Helpers shared by the OpenMultiPhysics integration tests (grouped by physics module under `tests/<module>/`).
#![allow(dead_code, unused_imports)]

pub use omp::demos::demos;
pub use omp::demos::{B, b, ch, f, i, n, v3};
pub use omp::demos::{
    all_iface, box_asset, box_iface, circle_asset, cone_asset, cyl_asset, geom_iface, geom_sub, geom_union, line_asset,
    near_iface, plane_iface, point_iface, poly_asset, rect_asset, shell_asset, solid_box_asset, sphere_asset,
};
pub use omp::fe::{
    self, Area, BoolOp, ElemShape, FePart, Feature, MeshParams, PartDim, Plane, Selector, Shape, tet_volume,
};
pub use omp::geom::{
    BoolOpOrMod, GeomDim, GeomEntityKind, GeomFeature, GeomInterfaceDef, GeomOp, GeomSelector, GeometryAsset, MeshSpec,
};
pub use omp::model::{FnSpec, Integrator, Project, StudyKind, Value};
pub use omp::run::CaseResult;
pub mod cross_solver;
mod save_model;
pub use std::sync::atomic::AtomicBool;
pub use std::time::Instant;

/// Example model whose name starts with `name`.
pub fn demo(name: &str) -> Project {
    let d = demos().into_iter().find(|d| d.name.starts_with(name)).unwrap_or_else(|| panic!("demo {name}"));
    (d.build)()
}

/// Example model by id (file name).
pub fn demo_id(id: &str) -> Project {
    let d = demos().into_iter().find(|d| d.id == id).unwrap_or_else(|| panic!("demo {id}"));
    (d.build)()
}

/// `omp::run::run_case`; the models that tests run through it are shown in the app.
pub fn run_case(p: &Project, case: usize, cancel: &AtomicBool, progress: &mut dyn FnMut(f32)) -> CaseResult {
    save_model::save_instead_of_run(p, case);
    omp::run::run_case(p, case, cancel, progress)
}

/// `omp::run::run_cases`; the models that tests run through it are shown in the app.
pub fn run_cases(
    p: &Project,
    cases: &[usize],
    cancel: &AtomicBool,
    tx: &std::sync::mpsc::Sender<omp::run::RunMsg>,
    stream: bool,
) {
    save_model::save_instead_of_run(p, cases.first().copied().unwrap_or(0));
    omp::run::run_cases(p, cases, cancel, tx, stream);
}

/// Runs case `case` of a model and fails on a run error.
pub fn run(p: &Project, case: usize) -> CaseResult {
    let r = run_case(p, case, &AtomicBool::new(false), &mut |_| {});
    assert!(r.error.is_none(), "{}: {:?}", p.name, r.error);
    r
}

/// Data of result channel `comp`:`name`.
pub fn channel(r: &CaseResult, comp: &str, name: &str) -> Vec<f64> {
    let k = r.channels.iter().position(|c| c.comp == comp && c.name == name).unwrap_or_else(|| {
        let names: Vec<String> = r.channels.iter().filter(|c| c.comp == comp).map(|c| c.name.clone()).collect();
        panic!("channel {comp}:{name} (channels of {comp}: {names:?})")
    });
    r.data[k].clone()
}

/// Last value of a channel.
pub fn last(r: &CaseResult, comp: &str, name: &str) -> f64 {
    *channel(r, comp, name).last().unwrap()
}

/// Mean period of an oscillating signal from its crossings of the mean (samples with t > t0).
pub fn period(t: &[f64], y: &[f64], t0: f64) -> f64 {
    let pts: Vec<(f64, f64)> = t.iter().cloned().zip(y.iter().cloned()).filter(|(t, _)| *t > t0).collect();
    let mean = pts.iter().map(|p| p.1).sum::<f64>() / pts.len() as f64;
    let cross: Vec<f64> = pts
        .windows(2)
        .filter(|w| (w[0].1 - mean) * (w[1].1 - mean) < 0.0)
        .map(|w| w[0].0 + (w[1].0 - w[0].0) * (mean - w[0].1) / (w[1].1 - w[0].1))
        .collect();
    assert!(cross.len() >= 3, "too few oscillations");
    2.0 * (cross[cross.len() - 1] - cross[0]) / (cross.len() - 1) as f64
}

/// Relative error |a − b| / |b|.
pub fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs()
}

/// Asserts that `got` and `expected` are finite and within absolute tolerance `tol`.
pub fn close(got: f64, expected: f64, tol: f64, label: &str) {
    let ok = got.is_finite() && expected.is_finite() && (got - expected).abs() <= tol;
    if omp::telemetry::active() {
        omp::telemetry::record_comparison(label, got, expected, tol, "abs", ok);
    }
    assert!(
        ok,
        "{label}: got = {got:.12e}, expected = {expected:.12e}, abs_err = {:.3e} > {tol:.1e}",
        (got - expected).abs(),
    );
}

/// Asserts that `got` and `expected` are finite and that the absolute error |got − expected| is strictly below `tol`
/// (the strict twin of [`close`], which accepts equality).
pub fn assert_abs_below(got: f64, expected: f64, tol: f64, label: &str) {
    let ok = got.is_finite() && expected.is_finite() && (got - expected).abs() < tol;
    if omp::telemetry::active() {
        omp::telemetry::record_comparison(label, got, expected, tol, "abs", ok);
    }
    assert!(
        ok,
        "{label}: got = {got:.12e}, expected = {expected:.12e}, abs_err = {:.3e} >= {tol:.1e}",
        (got - expected).abs(),
    );
}

/// Asserts that `got` and `expected` are finite and within relative tolerance `tol` (with floor `1e-12` when `expected` is near zero).
pub fn assert_rel_close(got: f64, expected: f64, tol: f64, label: &str) {
    let denom = expected.abs().max(1e-12);
    let err = (got - expected).abs() / denom;
    let ok = got.is_finite() && expected.is_finite() && err <= tol;
    if omp::telemetry::active() {
        omp::telemetry::record_comparison(label, got, expected, tol, "rel", ok);
    }
    assert!(
        ok,
        "{label}: got = {got:.12e}, expected = {expected:.12e}, rel_err = {err:.3e} > {tol:.1e}",
    );
}

/// Asserts that `got` and `expected` are finite and that the relative error |got − expected| / |expected| (no floor:
/// an `expected` of zero never meets it) is strictly below `tol`.
pub fn assert_rel_below(got: f64, expected: f64, tol: f64, label: &str) {
    let err = rel(got, expected);
    let ok = got.is_finite() && expected.is_finite() && err < tol;
    if omp::telemetry::active() {
        omp::telemetry::record_comparison(label, got, expected, tol, "rel", ok);
    }
    assert!(
        ok,
        "{label}: got = {got:.12e}, expected = {expected:.12e}, rel_err = {err:.3e} >= {tol:.1e}",
    );
}

// ---- mesher helpers ----
pub fn part(dim: PartDim, features: Vec<Feature>) -> FePart {
    FePart { dim, features, plane: Plane::default(), areas: vec![] }
}
pub fn u(shape: Shape) -> Feature {
    Feature { op: BoolOp::Union, shape }
}
pub fn s(shape: Shape) -> Feature {
    Feature { op: BoolOp::Subtract, shape }
}

pub fn union(shape: Shape) -> Feature {
    Feature { op: BoolOp::Union, shape }
}
pub fn subtract(shape: Shape) -> Feature {
    Feature { op: BoolOp::Subtract, shape }
}
pub fn plane_area(name: &str, point: [f64; 3], normal: [f64; 3]) -> Area {
    Area { name: name.into(), sel: vec![Selector::Plane { point, normal, tol: 1e-6 }], surface_only: true }
}
pub fn near_area(name: &str, point: [f64; 3]) -> Area {
    Area { name: name.into(), sel: vec![Selector::Nearest { point }], surface_only: true }
}
pub fn box_area(name: &str, min: [f64; 3], max: [f64; 3]) -> Area {
    Area { name: name.into(), sel: vec![Selector::Box { min, max }], surface_only: true }
}
pub fn all_area(name: &str) -> Area {
    Area { name: name.into(), sel: vec![Selector::All], surface_only: false }
}
pub fn solid_box(lo: [f64; 3], hi: [f64; 3], areas: Vec<Area>) -> FePart {
    let center = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0];
    let size = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    FePart {
        dim: PartDim::Solid,
        features: vec![union(Shape::Box { center, size, rot: [0.0; 3] })],
        plane: Plane::default(),
        areas,
    }
}
pub fn line(pts: Vec<[f64; 3]>, mut areas: Vec<Area>) -> FePart {
    let (a, z) = (pts[0], pts[pts.len() - 1]);
    let mut v = vec![near_area("end A", a), near_area("end B", z)];
    v.append(&mut areas);
    let shape = if pts.len() == 2 { Shape::Line { a, b: z } } else { Shape::Polyline { pts } };
    FePart { dim: PartDim::Line, features: vec![union(shape)], plane: Plane::default(), areas: v }
}
pub fn shell(features: Vec<Feature>, areas: Vec<Area>) -> FePart {
    FePart { dim: PartDim::Shell, features, plane: Plane::default(), areas }
}

/// Compatibility shim for existing integration tests written against `FePart`: converts `part`
/// (and any legacy `size`/`min_size`/`growth` attributes on `comp_id`) into a `GeometryAsset`.
pub trait FeTestCompat {
    fn set_fe(&mut self, comp_id: u32, part: FePart);
}

impl FeTestCompat for B {
    fn set_fe(&mut self, comp_id: u32, part: FePart) {
        let (size, min_size, growth, el_shape) = if let Some(c) = self.p.comp_mut(comp_id) {
            let num = |v: Option<Value>, d: f64| match v {
                Some(Value::Num(x)) => x,
                _ => d,
            };
            let s = num(c.params.remove("size"), 0.05);
            let ms = num(c.params.remove("min_size"), s);
            let g = num(c.params.remove("growth"), 1.3);
            let shape = match c.params.get("element") {
                Some(Value::Choice(lbl)) => fe::elem_info(lbl).map(|e| e.shape),
                _ => None,
            }
            .unwrap_or(match part.dim {
                PartDim::Line => ElemShape::Seg2,
                PartDim::Shell => ElemShape::Quad4,
                PartDim::Solid => ElemShape::Tet4,
            });
            (s, ms, g, shape)
        } else {
            (0.05, 0.05, 1.3, ElemShape::Tet4)
        };
        let mp = MeshParams { shape: el_shape, size, min_size, growth };
        let asset = omp::geom::convert::from_fe_part(&part, &mp, "Part");
        self.set_geom(comp_id, asset);
    }
}

/// Large-deflection cantilever (inextensible elastica) of length `l` under a dead tip load
/// perpendicular to the undeformed axis with load parameter `alpha` = P·L²/EI. Returns the tip
/// deflection along the load and the shortening along the axis, both divided by L. Solved by
/// shooting on the root curvature (RK4), the reference of Bisshopp & Drucker (1945).
pub fn elastica_tip(alpha: f64) -> (f64, f64) {
    // nondimensional: s ∈ [0, 1], θ'' = −α cos θ, θ(0) = 0, θ'(1) = 0
    let shoot = |k0: f64| -> (f64, f64, f64) {
        let nsteps = 4000;
        let h = 1.0 / nsteps as f64;
        let (mut th, mut k, mut x, mut z) = (0.0f64, k0, 0.0f64, 0.0f64);
        let d = |th: f64, k: f64| (k, -alpha * th.cos(), th.cos(), th.sin());
        for _ in 0..nsteps {
            let a = d(th, k);
            let b2 = d(th + 0.5 * h * a.0, k + 0.5 * h * a.1);
            let c = d(th + 0.5 * h * b2.0, k + 0.5 * h * b2.1);
            let e = d(th + h * c.0, k + h * c.1);
            th += h / 6.0 * (a.0 + 2.0 * b2.0 + 2.0 * c.0 + e.0);
            k += h / 6.0 * (a.1 + 2.0 * b2.1 + 2.0 * c.1 + e.1);
            x += h / 6.0 * (a.2 + 2.0 * b2.2 + 2.0 * c.2 + e.2);
            z += h / 6.0 * (a.3 + 2.0 * b2.3 + 2.0 * c.3 + e.3);
        }
        (k, x, z)
    };
    let (mut lo, mut hi) = (0.0, alpha);
    for _ in 0..80 {
        let m = 0.5 * (lo + hi);
        if shoot(m).0 > 0.0 {
            hi = m;
        } else {
            lo = m;
        }
    }
    let (_, x, z) = shoot(0.5 * (lo + hi));
    (z, 1.0 - x)
}

/// Static study without gravity.
pub fn static_study(p: &mut Project) {
    p.study.kind = StudyKind::Static;
    p.study.gravity = [0.0; 3];
    p.study.static_nonlinear = true;
}

/// Cantilever along x from the origin, clamped at "end A", with a tip force `p` (N) in −z at
/// "end B": an FE line part of `element` with a square w × w section.
pub fn beam_cantilever(element: &str, l: f64, w: f64, e: f64, p: f64, h: f64) -> Project {
    let mut bld = B::new("cantilever", "");
    let bm = bld.add(
        "fe_line",
        "Beam",
        300.0,
        100.0,
        &[
            ("element", ch(element)),
            ("wy", n(w)),
            ("wz", n(w)),
            ("E", n(e)),
            ("nu", n(0.0)),
            ("rho", n(1000.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_geom_mesh(bm, line_asset(vec![[0.0; 3], [l, 0.0, 0.0]], vec![], h), ElemShape::Seg2, h, h, 1.3);
    bld.fix(bm, "end A", 100.0, 100.0);
    let fz =
        bld.add("force", "TipLoad", 500.0, 100.0, &[("dir", v3(0.0, 0.0, -p)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(fz, "to", bm, "end B");
    let mut p = bld.p;
    static_study(&mut p);
    p
}

/// Tip displacement (x, z) of `beam_cantilever` after a static solve.
pub fn beam_tip(p: &Project) -> (f64, f64) {
    let r = run(p, 0);
    (last(&r, "Beam", "end B displacement x"), last(&r, "Beam", "end B displacement z"))
}

// ---- BST plate support helpers ----

/// Thickness [m] of the BST plates of the support tests.
pub const BST_H: f64 = 0.002;
/// Young's modulus [Pa] of the BST plates of the support tests.
pub const BST_E: f64 = 2.1e11;

/// Plate bending stiffness D = E·h³/(12(1 − ν²)) of the BST support tests (h = `BST_H`, E = `BST_E`).
pub fn bst_plate_stiffness(nu: f64) -> f64 {
    BST_E * BST_H.powi(3) / (12.0 * (1.0 - nu * nu))
}

/// Adds a BST thin shell part "Plate" (h = `BST_H`, E = `BST_E`, no gravity) of element size `size`.
pub fn bst_shell(bld: &mut B, nu: f64, size: f64) -> u32 {
    bld.add(
        "fe_shell",
        "Plate",
        300.0,
        100.0,
        &[
            ("element", ch("BST thin shell (triangle)")),
            ("size", n(size)),
            ("min_size", n(size)),
            ("t", n(BST_H)),
            ("E", n(BST_E)),
            ("nu", n(nu)),
            ("rho", n(7800.0)),
            ("gravity", b(false)),
        ],
    )
}

/// Square BST plate a × a (element size 0.02 m, ν = 0.3) under the pressure q, one fixed support on all four edges
/// ("Support", rotations fixed when `clamped`) and the pressure "Load"; linear static solve.
pub fn bst_square_plate(a: f64, q: f64, clamped: bool) -> CaseResult {
    let mut bld = B::new("plate", "");
    let sh = bst_shell(&mut bld, 0.3, 0.02);
    let edges = fe::Area {
        name: "edges".into(),
        sel: vec![
            fe::Selector::Plane { point: [0.0; 3], normal: [1.0, 0.0, 0.0], tol: 1e-6 },
            fe::Selector::Plane { point: [a, 0.0, 0.0], normal: [1.0, 0.0, 0.0], tol: 1e-6 },
            fe::Selector::Plane { point: [0.0; 3], normal: [0.0, 1.0, 0.0], tol: 1e-6 },
            fe::Selector::Plane { point: [0.0, a, 0.0], normal: [0.0, 1.0, 0.0], tol: 1e-6 },
        ],
        surface_only: true,
    };
    bld.set_fe(
        sh,
        shell(
            vec![union(Shape::Rect { center: [0.5 * a, 0.5 * a], size: [a, a], angle: 0.0 })],
            vec![edges, all_area("surface")],
        ),
    );
    let prm: Vec<(&str, Value)> =
        ["cx", "cy", "cz", "crx", "cry", "crz"].iter().map(|c| (*c, b(clamped || !c.starts_with("cr")))).collect();
    let s = bld.add("fixed_support", "Support", 100.0, 100.0, &prm);
    bld.con(s, "to", sh, "edges");
    let pr = bld.add("pressure", "Load", 500.0, 100.0, &[("p", n(q)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(pr, "surface", sh, "surface");
    let mut p = bld.p;
    static_study(&mut p);
    p.study.static_nonlinear = false;
    run(&p, 0)
}

// ---- CFD moving body (`omp-lbm` helper protocol) helpers ----

/// BUDGET reply of a running `omp-lbm` helper: fluid mass and momentum, the lattice pool's mass and momentum, and
/// (thermal) the heat.
pub fn cfd_budget(h: &mut omp::cfd::helper::Helper) -> Vec<f64> {
    let r = h.call("BUDGET", None, std::time::Duration::from_secs(60)).unwrap();
    let b = r.first("BUDGET").expect("BUDGET reply");
    assert!(b.len() >= 6, "BUDGET without the pool (rebuild the helpers): {b:?}");
    b.iter().map(|x| x.parse().unwrap()).collect()
}

// ---- circuit drive enable helpers ----

/// Sets the `enable` input of drive controller `comp` to a step 0 → 1 at `t_on` (rise time 0.1 ms).
pub fn set_drive_enable(p: &mut Project, comp: &str, t_on: f64) {
    let id = p.components.iter().find(|c| c.name == comp).unwrap_or_else(|| panic!("component {comp}")).id;
    p.set(id, "enable", f(FnSpec::Step { t0: t_on, y0: 0.0, t1: t_on + 1e-4, y1: 1.0 }));
}

// ---- circuit self-heating helpers ----

/// 24 V source on a 4.8 Ω resistor "H1" with a thermal node (C = 60 J/K, `r_th`, temperature coefficient `alpha`);
/// transient 300 s at dt = 0.05 s.
pub fn self_heating_heater(alpha: f64, r_th: f64) -> Project {
    let mut b = B::new("heater", "");
    let v = b.add("el_vsource", "V1", 0.0, 0.0, &[("dc", n(24.0))]);
    let h = b.add(
        "el_resistor",
        "H1",
        200.0,
        0.0,
        &[("r", n(4.8)), ("thermal", Value::Bool(true)), ("c_th", n(60.0)), ("r_th", n(r_th)), ("alpha_r", n(alpha))],
    );
    let g = b.add("el_ground", "GND", 100.0, 100.0, &[]);
    b.con(v, "p", h, "p");
    b.con(h, "n", g, "p");
    b.con(v, "n", g, "p");
    let mut p = b.p;
    p.study.t_end = 300.0;
    p.study.dt = 0.05;
    p.study.out_dt = 0.5;
    p
}

// ---- PID controller on Chrono motors helpers ----

/// Text attribute value.
pub fn pid_text(s: &str) -> Value {
    Value::Text(s.into())
}

/// Inertia `j` with viscous drag `b_drag` (torsion spring without stiffness to the ground) and a torque source,
/// driven by a PID measuring the shaft speed.
pub fn pid_shaft_plant(j: f64, b_drag: f64, sp: f64, kp: f64, ki: f64, lim: f64) -> Project {
    let mut b = B::new("PID shaft speed", "");
    let sh = b.add("shaft", "Wheel", 300.0, 0.0, &[("inertia", n(j))]);
    let drag = b.add("torsion_spring", "Drag", 300.0, 150.0, &[("k", n(0.0)), ("c", n(b_drag))]);
    let tq = b.add("torque_source", "Drive", 100.0, 0.0, &[("torque", f(FnSpec::Const { v: 0.0 }))]);
    b.add(
        "ctl_pid",
        "Cruise",
        100.0,
        -150.0,
        &[
            ("meas", pid_text("Wheel | speed")),
            ("sp", f(FnSpec::Const { v: sp })),
            ("target", pid_text("Drive | torque")),
            ("kp", n(kp)),
            ("ki", n(ki)),
            ("u_min", n(-lim)),
            ("u_max", n(lim)),
        ],
    );
    b.con(tq, "out", sh, "shaft");
    b.con(drag, "A", sh, "shaft");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 3.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.01;
    p
}

// ---- PID controller on a convection film coefficient helpers ----

/// Thermal mass (500 J/K) heated by `q` W and cooled by a Convection "Fan" (A = 1 m², ambient 293.15 K) whose film
/// coefficient h is driven by the reverse-acting PI "FanPID" (set-point 313.15 K, h in [1, `h_max`]); transient 600 s.
pub fn pid_fan_plant(q: f64, h_max: f64) -> Project {
    let (ta, sp) = (293.15, 313.15);
    let mut b = B::new("PID fan cooling", "");
    let m = b.add("th_mass", "Mass", 0.0, 0.0, &[("c", n(500.0)), ("T0", n(ta))]);
    let cv = b.add(
        "th_convection",
        "Fan",
        150.0,
        0.0,
        &[("h", n(10.0)), ("area", n(1.0)), ("Tf", f(FnSpec::Const { v: ta }))],
    );
    let src = b.add("th_heat_source", "Load", -150.0, 0.0, &[("P", f(FnSpec::Const { v: q }))]);
    b.add(
        "ctl_pid",
        "FanPID",
        -150.0,
        -120.0,
        &[
            ("meas", Value::Text("Mass | temperature".into())),
            ("sp", f(FnSpec::Const { v: sp })),
            ("target", Value::Text("Fan | h".into())),
            ("action", ch("Reverse (more output lowers the measurement)")),
            ("kp", n(20.0)),
            ("ki", n(2.0)),
            ("u_min", n(1.0)),
            ("u_max", n(h_max)),
        ],
    );
    b.con(cv, "surface", m, "node");
    b.con(src, "node", m, "node");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 600.0;
    p.study.dt = 0.5;
    p.study.out_dt = 5.0;
    p
}

// ---- PID controller output cut-off (switch off below the minimum) helpers ----

/// Constants, plant A and run analysis of the PID "Below the output minimum = Switch off" tests: a thermal mass
/// C = 2000 J/K with a constant load Q = 20 W cooled through a fan Convection driven by the P(I) controller.
pub mod pid_cutoff {
    use super::*;

    pub const C: f64 = 2000.0;
    pub const Q: f64 = 20.0;
    pub const TF: f64 = 293.15;
    pub const TSP: f64 = 300.0;
    pub const KP: f64 = 5.0;
    pub const U_MIN: f64 = 10.0;
    pub const DT: f64 = 0.25;
    pub const T_INF: f64 = TF + Q / U_MIN; // 295.15 K
    pub const TAU: f64 = C / U_MIN; // 200 s

    pub struct Cfg {
        pub ki: f64,
        pub cut: bool,
        pub m_off: f64,
        pub min_off: f64,
        pub min_on: f64,
        pub t0: f64,
        pub t_end: f64,
    }

    /// Plant A: cooled thermal mass with a constant load, fan film coefficient driven by the PID (reverse action).
    pub fn plant_a(c: &Cfg) -> Project {
        let mut b = B::new("PID cut-off: fan cooling", "");
        let m = b.add("th_mass", "Mass", 0.0, 0.0, &[("c", n(C)), ("T0", n(c.t0))]);
        let cv = b.add(
            "th_convection",
            "Fan",
            150.0,
            0.0,
            &[("h", n(U_MIN)), ("area", n(1.0)), ("Tf", f(FnSpec::Const { v: TF }))],
        );
        let src = b.add("th_heat_source", "Load", -150.0, 0.0, &[("P", f(FnSpec::Const { v: Q }))]);
        let mut pa: Vec<(&str, Value)> = vec![
            ("meas", Value::Text("Mass | temperature".into())),
            ("sp", f(FnSpec::Const { v: TSP })),
            ("target", Value::Text("Fan | h".into())),
            ("action", ch("Reverse (more output lowers the measurement)")),
            ("kp", n(KP)),
            ("ki", n(c.ki)),
            ("u_min", n(U_MIN)),
            ("u_max", n(100.0)),
        ];
        if c.cut {
            pa.extend([
                ("below_min", ch("Switch off")),
                ("off_margin", n(c.m_off)),
                ("on_margin", n(0.0)),
                ("min_off", n(c.min_off)),
                ("min_on", n(c.min_on)),
            ]);
        }
        b.add("ctl_pid", "FanPID", -150.0, -120.0, &pa);
        b.con(cv, "surface", m, "node");
        b.con(src, "node", m, "node");
        let mut p = b.p;
        p.study.kind = StudyKind::Transient;
        p.study.t_end = c.t_end;
        p.study.dt = DT;
        p.study.out_dt = DT;
        p
    }

    /// Runs of the 0/1 channel `en`: (state, first sample, number of samples).
    pub fn runs(en: &[f64]) -> Vec<(bool, usize, usize)> {
        let mut v: Vec<(bool, usize, usize)> = vec![];
        for (i, x) in en.iter().enumerate() {
            let s = *x > 0.5;
            match v.last_mut() {
                Some(r) if r.0 == s => r.2 += 1,
                _ => v.push((s, i, 1)),
            }
        }
        v
    }

    /// Durations [s] of the complete runs in state `s` (the first and the last run are cut by the record).
    pub fn durations(en: &[f64], s: bool) -> Vec<f64> {
        let r = runs(en);
        r[1..r.len() - 1].iter().filter(|x| x.0 == s).map(|x| x.2 as f64 * DT).collect()
    }
}

// ---- PID example (pump flow, cruise control) helpers ----

/// Index of the first sample of `t` at or after `t0` (with relative 1e-9 tolerance for floating-point step rounding).
pub fn index_at_time(t: &[f64], t0: f64) -> usize {
    let tol = 1e-9 * t0.abs().max(1e-12);
    t.iter().position(|x| *x >= t0 - tol).unwrap()
}

// ---- propulsion nozzle helpers ----

/// Constants, model and air properties of the nozzle thrust tests: air supply (P0, T0) → nozzle → ambient PB.
pub mod gas_nozzle {
    use super::*;

    pub const P0: f64 = 5e5;
    pub const PB: f64 = 1e5;
    pub const T0: f64 = 300.0;
    pub const AT: f64 = 1e-3;
    pub const CD: f64 = 0.98;

    /// Air supply (P0, T0) → nozzle (throat AT, exit `ae`) → ambient PB.
    pub fn model(ae: f64) -> Project {
        let mut b = B::new("nozzle", "");
        let src = b.add(
            "gas_ambient",
            "Supply",
            80.0,
            100.0,
            &[("p", f(FnSpec::Const { v: P0 })), ("T", f(FnSpec::Const { v: T0 }))],
        );
        let noz = b.add("gas_nozzle", "Nozzle", 260.0, 100.0, &[("a_t", n(AT)), ("a_e", n(ae)), ("cd", n(CD))]);
        let amb = b.add(
            "gas_ambient",
            "Ambient",
            440.0,
            100.0,
            &[("p", f(FnSpec::Const { v: PB })), ("T", f(FnSpec::Const { v: T0 }))],
        );
        b.con(src, "node", noz, "in");
        b.con(noz, "out", amb, "node");
        let s = &mut b.p.study;
        s.kind = StudyKind::Transient;
        s.gravity = [0.0; 3];
        s.t_end = 0.02;
        s.dt = 1e-3;
        s.out_dt = 1e-3;
        b.p
    }

    /// (γ, R) of the air of the Gas Setup at T0.
    pub fn air() -> (f64, f64) {
        let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
        let y = mech.y_of_x("O2:1, N2:3.76").unwrap();
        let m = mech.mix(&y);
        (m.gamma(T0), m.r)
    }
}

// ---- thermal network helpers ----

/// Model check errors of `p` as text.
pub fn validation_errors(p: &Project) -> Vec<String> {
    omp::validate::validate(p).into_iter().filter(|i| i.error).map(|i| i.text(p)).collect()
}

// ---- rolling friction sphere helpers ----

/// Rolling sphere that meets a rolling resistance torque (see `rolling_friction_sphere_decel_nsc`).
pub mod rolling_sphere {
    use super::*;
    use omp::model::{ContactMethod, LinearSolver};

    pub const R: f64 = 0.1;
    pub const MU_R: f64 = 0.005;
    pub const V0: f64 = 1.0;
    pub const G: f64 = 9.81;

    pub fn model(method: ContactMethod) -> Project {
        let mut bld = B::new("rolling_resistance", "");
        let fl = bld.add(
            "floor",
            "Floor",
            0.0,
            0.0,
            &[("friction", n(0.5)), ("restitution", n(0.0)), ("young", n(1e8)), ("rolling_friction", n(MU_R))],
        );
        bld.set_geom(fl, box_asset("Floor", [0.0, 0.0, -0.1], [40.0, 40.0, 0.2], [0.0; 3]));
        let ball = bld.add(
            "body",
            "Ball",
            200.0,
            0.0,
            &[
                ("density", n(1000.0)),
                ("pos", v3(0.0, 0.0, R)),
                // rolling forward along +x: ω_y = v / R
                ("vel", v3(V0, 0.0, 0.0)),
                ("angvel", v3(0.0, V0 / R, 0.0)),
                ("collide", b(true)),
                ("friction", n(0.5)),
                ("restitution", n(0.0)),
                ("young", n(1e8)),
                ("rolling_friction", n(MU_R)),
            ],
        );
        bld.set_geom(ball, sphere_asset("Ball", [0.0; 3], R));
        let mut p = bld.p;
        p.study.gravity = [0.0, 0.0, -G];
        p.study.contact_method = method;
        if method == ContactMethod::Nsc {
            p.study.solver = Some(LinearSolver::Psor);
        }
        p.study.t_end = 4.0;
        p.study.dt = 1e-3;
        p.study.out_dt = 0.01;
        p
    }

    pub fn check(method: ContactMethod) {
        let r = run(&model(method), 0);
        let vx = channel(&r, "Ball", "velocity x");
        let x = channel(&r, "Ball", "position x");
        let at = |t: f64| r.time.iter().position(|v| *v >= t - 1e-9).unwrap();
        let a_exact = 5.0 / 7.0 * MU_R * G / R;
        let s_exact = V0 * V0 / (2.0 * a_exact);
        let (i0, i1) = (at(0.3), at(2.5));
        let a = (vx[i0] - vx[i1]) / (r.time[i1] - r.time[i0]);
        assert!(rel(a, a_exact) < 0.03, "{method:?}: deceleration {a} m/s² vs 5/7·μ_r·g/R = {a_exact}");
        let s = *x.last().unwrap() - x[0];
        assert!(rel(s, s_exact) < 0.03, "{method:?}: stopping distance {s} m vs 7·R·v0²/(10·μ_r·g) = {s_exact}");
        let v_end = vx.last().unwrap().abs();
        assert!(
            v_end < 0.01,
            "{method:?}: the sphere still moves at {v_end} m/s after {} s (stops at {:.2} s)",
            r.time.last().unwrap(),
            V0 / a_exact
        );
    }
}

// ---- flexible block drop helpers ----

/// Drops the block of `block_drop_corotational` once per (material physics, element) pair and checks each
/// against the energy and statics criteria listed there.
pub mod block_drop {
    use super::*;

    pub fn drop_blocks(cases: &[(&str, &str)]) {
        let (rho, g) = (1000.0f64, 9.81f64);
        let weight = rho * 0.3 * 0.08 * 0.08 * g;
        let mut fails = vec![];
        for &(physics, element) in cases {
            let mut bld = B::new("block drop", "");
            bld.add("floor", "Floor", 0.0, 0.0, &[]);
            let blk = bld.add(
                "fe_solid",
                "Block",
                300.0,
                0.0,
                &[
                    ("physics", ch(physics)),
                    ("element", ch(element)),
                    ("E", n(2e6)),
                    ("nu", n(0.3)),
                    ("rho", n(rho)),
                    ("beta", n(0.002)),
                    ("gravity", b(true)),
                    ("contact", ch("Surface mesh (faces)")),
                    ("contact_radius", n(0.002)),
                    ("contact_young", n(1e7)),
                    ("contact_friction", n(0.3)),
                    ("contact_restitution", n(0.2)),
                ],
            );
            let el_shape = fe::elem_info(element).map(|e| e.shape).unwrap_or(ElemShape::Tet4);
            bld.set_geom_mesh(
                blk,
                solid_box_asset([-0.15, -0.04, 0.05], [0.15, 0.04, 0.13], vec![all_iface("all")], 0.03),
                el_shape,
                0.03,
                0.03,
                1.3,
            );
            let mut p = bld.p;
            p.study.kind = StudyKind::Transient;
            // Sample at 500 Hz (out_dt = 2e-3) and average rest force over 0.8..1.0 s (10 full cycles of
            // the ~50 Hz vertical breathing mode) to avoid aliasing the elastic contact oscillation.
            p.study.t_end = 1.0;
            p.study.dt = 4e-4;
            p.study.out_dt = 4e-4;
            let r = run(&p, 0);
            let what = format!("{physics}, {element}");
            let (uz, umax, fz) = (
                channel(&r, "Block", "part mean displacement z"),
                channel(&r, "Block", "part max displacement |u|"),
                channel(&r, "Floor", "contact force z"),
            );
            if uz.iter().chain(&umax).chain(&fz).any(|v| !v.is_finite()) {
                fails.push(format!("{what}: results are not finite"));
                continue;
            }
            let (rise, reach) = (uz.iter().cloned().fold(f64::MIN, f64::max), umax.iter().cloned().fold(0.0, f64::max));
            let from = r.time.iter().position(|t| *t >= 0.6 - 1e-9).expect("time");
            let rest = -fz[from..].iter().sum::<f64>() / (fz.len() - from) as f64;
            let down = -uz[uz.len() - 1];
            println!(
                "{what}: highest mean displacement {rise:.2e} m, largest nodal displacement {reach:.4} m, rest force {rest:.3} N (weight {weight:.3} N), came down {down:.4} m"
            );
            if rise > 1e-4 {
                fails.push(format!("{what}: the block rises {rise:.4} m above its start height (energy gain)"));
            }
            if reach > 0.07 {
                fails.push(format!("{what}: largest nodal displacement {reach:.4} m"));
            }
            if rel(rest, weight) > 0.03 {
                fails.push(format!("{what}: floor force at rest {rest:.3} N vs the weight {weight:.3} N"));
            }
            if (down - 0.05).abs() > 5e-3 {
                fails.push(format!("{what}: came down {down:.4} m, the drop is 0.05 m"));
            }
        }
        assert!(fails.is_empty(), "{}", fails.join("\n"));
    }
}

// ---- model check helpers ----

/// All model check issues of `p` as text, prefixed with "ERROR " or "warning ".
pub fn validation_texts(p: &Project) -> Vec<String> {
    omp::validate::validate(p)
        .iter()
        .map(|i| format!("{}{}", if i.error { "ERROR " } else { "warning " }, i.text(p)))
        .collect()
}

// ---- 2D axisymmetric / 3D finite-volume rocket nozzle helpers ----

/// Chamber gas of the H2/O2 rocket at O/F = 6 and 7 MPa (equilibrium composition, mole fractions) of the steady starts.
pub const NOZZLE_CHAMBER_X: &str = "H2O:0.5375, OH:0.0557, H:0.0489, O:0.0071, H2:0.2221, O2:0.0066";

/// The `rocket_nozzle` example (H2/O2, 80 % Rao bell, ε = 40, r_t = 25 mm, ṁ = 5.824 kg/s) set up for the
/// multi-dimensional finite-volume model: flow `model` and nozzle `chem` (the `omp::gas::nozzle` choice strings),
/// back pressure `pb` [Pa], run time `t_end` [s] (study step 10 µs, output every `out_dt`), grid `(axial, radial,
/// around the axis)`. A steady start fills the chamber with its 7 MPa, 3595 K operating state and starts the flow
/// from the quasi-1D frozen solution; otherwise chamber and nozzle start from 1 atm N2 at 300 K and the propellant is
/// ramped up over 0.5 ms. The back pressure is case 1 ("Altitude 30 km"); run it with `run(&p, 1)`. The finite-rate
/// steady profile of the quasi-1D analysis is switched off (it is not what these tests check).
pub fn nozzle_fv(
    model: &str,
    chem: &str,
    steady_start: bool,
    pb: f64,
    t_end: f64,
    out_dt: f64,
    grid: (i64, i64, i64),
) -> Project {
    use omp::gas::nozzle::{INIT_REST, INIT_STEADY};
    let mut p = demo_id("rocket_nozzle");
    for c in p.components.iter_mut() {
        if c.kind == "gas_combustor" {
            if steady_start {
                c.params.insert("p0".into(), Value::Num(7.0e6));
                c.params.insert("T0".into(), Value::Num(3595.0));
                c.params.insert("x".into(), Value::Text(NOZZLE_CHAMBER_X.into()));
                c.params.insert("fuel_flow".into(), Value::Func(FnSpec::Const { v: 5.824 }));
            } else {
                c.params
                    .insert("fuel_flow".into(), Value::Func(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 5e-4, y1: 5.824 }));
            }
        }
        if c.kind == "gas_rocket_nozzle" {
            c.params.insert("model".into(), Value::Choice(model.into()));
            c.params.insert("chem".into(), Value::Choice(chem.into()));
            c.params.insert("init".into(), Value::Choice((if steady_start { INIT_STEADY } else { INIT_REST }).into()));
            c.params.insert("n_ax".into(), Value::Int(grid.0));
            c.params.insert("n_rad".into(), Value::Int(grid.1));
            c.params.insert("n_theta".into(), Value::Int(grid.2));
            c.params.insert("kinetic".into(), Value::Bool(false));
        }
    }
    p.cases.params[0].values[1] = pb;
    p.study.t_end = t_end;
    p.study.dt = 1e-5;
    p.study.out_dt = out_dt;
    p
}

/// Sets attribute `key` of the first component of kind `kind` (for example the `gas_rocket_nozzle` of [`nozzle_fv`]).
pub fn set_attr(p: &mut Project, kind: &str, key: &str, v: Value) {
    let c = p.components.iter_mut().find(|c| c.kind == kind).unwrap_or_else(|| panic!("no component of kind {kind}"));
    c.params.insert(key.into(), v);
}

/// Scalar metric `comp` / `name` of a run.
pub fn metric(r: &CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics
        .iter()
        .find(|m| m.0 == comp && m.1 == name)
        .map(|m| m.2)
        .unwrap_or_else(|| panic!("metric {comp} / {name} missing"))
}

// ---- optional dependencies: skip visibly, or fail when a switch demands them ----

/// True when an optional environment-variable value is `1`, `true`, `yes` or `on` (trimmed, any letter case).
pub fn parse_env_flag(val: Option<&str>) -> bool {
    val.map(|v| ["1", "true", "yes", "on"].iter().any(|t| v.trim().eq_ignore_ascii_case(t))).unwrap_or(false)
}

/// True when environment variable `name` is `1`, `true`, `yes` or `on` (any letter case).
pub fn env_flag(name: &str) -> bool {
    parse_env_flag(std::env::var(name).ok().as_deref())
}

/// Records that the running test skipped itself: prints one line `OMP-SKIP <test>: <reason>` to stderr, and appends the
/// same line to the file named by `OMP_SKIP_LOG` when that is set. Count the skips of a run with
/// `cargo test ... -- --nocapture 2>&1 | grep -c '^OMP-SKIP'`, or `wc -l` on the log file (the log works without
/// `--nocapture`, where the harness hides the output of passing tests).
pub fn skip_note(reason: &str) {
    let t = std::thread::current();
    let line = format!("OMP-SKIP {}: {reason}", t.name().unwrap_or("?"));
    eprintln!("{line}");
    if let Ok(path) = std::env::var("OMP_SKIP_LOG") {
        use std::io::Write;
        // one write of the whole line (file in append mode), so parallel test threads cannot interleave lines
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = f.write_all(format!("{line}\n").as_bytes());
        }
    }
}

/// Records a measured value next to its reference: prints one line
/// `OMP-MEASURE <test> <name> value=<v> ref=<r> dev=<signed relative deviation>` to stderr, and appends the same line to
/// the file named by `OMP_MEASURE_LOG` when that is set. The line documents the margin that an assertion's tolerance
/// leaves; it asserts nothing itself. `dev` is `(value - reference) / |reference|`, or the absolute difference when the
/// reference is zero.
pub fn measure(name: &str, value: f64, reference: f64) {
    let t = std::thread::current();
    let dev = if reference != 0.0 { (value - reference) / reference.abs() } else { value - reference };
    let line =
        format!("OMP-MEASURE {} {name} value={value:.9e} ref={reference:.9e} dev={dev:+.4e}", t.name().unwrap_or("?"));
    eprintln!("{line}");
    if let Ok(path) = std::env::var("OMP_MEASURE_LOG") {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = f.write_all(format!("{line}\n").as_bytes());
        }
    }
}

/// Gate for a test that needs an optional piece. Returns `true` when `available`. Otherwise it fails the test when the
/// environment variable `require_var` is set (see [`env_flag`]), and else records a visible skip ([`skip_note`]) and
/// returns `false`, so the caller returns early.
pub fn require_or_skip(require_var: &str, available: bool, what: &str) -> bool {
    // a model that is only saved needs no optional piece
    if available || save_model::active() {
        return true;
    }
    if env_flag(require_var) {
        panic!("{what} is not available, but {require_var} is set");
    }
    skip_note(&format!("{what} is not available (set {require_var}=1 to fail instead of skip)"));
    false
}

/// Gate for a test that needs Cantera (`OMP_REQUIRE_CANTERA=1` fails instead of skipping visibly via [`skip_note`]).
pub fn require_cantera() -> bool {
    require_or_skip("OMP_REQUIRE_CANTERA", omp::gas::cantera::available(), "Cantera")
}

/// Returns `true` (and records a visible [`skip_note`]) when `OMP_SKIP_SLOW` is truthy (`1`, `true`, `yes`, `on`;
/// values such as `0`, `false`, or `""` do not skip), so long-running tests can skip early without hiding the skip
/// from `OMP_SKIP_LOG`.
pub fn skip_if_slow(what: &str) -> bool {
    if env_flag("OMP_SKIP_SLOW") {
        skip_note(&format!("{what} skipped (OMP_SKIP_SLOW is set)"));
        return true;
    }
    false
}

/// Decision of [`require_lbm`] given helper availability, device query result, and the environment switches
/// `OMP_REQUIRE_LBM` and `OMP_REQUIRE_DEVICE`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LbmGateDecision {
    /// Helper and an acceptable compute device are available (software Vulkan/DX12 devices are accepted unless
    /// `OMP_REQUIRE_DEVICE=gpu` is set).
    Run,
    /// Optional helper or device is missing and not required: skip visibly with `reason`.
    Skip(String),
    /// Required by `OMP_REQUIRE_LBM` or `OMP_REQUIRE_DEVICE`: fail the test with `message`.
    Fail(String),
}

/// Pure policy evaluation for [`require_lbm`]:
/// - When `OMP_REQUIRE_DEVICE` is unset, missing devices skip cleanly (`LbmGateDecision::Skip`).
/// - When `OMP_REQUIRE_DEVICE=1` (or `true`/`yes`/`on`), any reported compute device — including software-only
///   drivers such as Mesa lavapipe/llvmpipe, SwiftShader, or Windows WARP (`is_gpu == false`) — is accepted
///   (`LbmGateDecision::Run`); only zero devices or a missing/broken helper fails.
/// - Only `OMP_REQUIRE_DEVICE=gpu` rejects software-only devices (`have_gpu == false`).
pub fn evaluate_lbm_gate(
    have_helper: bool,
    devices: Result<&[(i32, u64, bool, String)], &str>,
    require_lbm_env: Option<&str>,
    require_device_env: Option<&str>,
) -> LbmGateDecision {
    let want_lbm = parse_env_flag(require_lbm_env);
    let want_gpu = require_device_env.map(|v| v.trim().eq_ignore_ascii_case("gpu")).unwrap_or(false);
    let want_device = want_gpu || parse_env_flag(require_device_env);
    if !have_helper {
        if want_lbm || want_device {
            return LbmGateDecision::Fail(
                "the omp-lbm CFD helper was not found, but OMP_REQUIRE_LBM / OMP_REQUIRE_DEVICE is set".into(),
            );
        }
        return LbmGateDecision::Skip("no omp-lbm helper (set OMP_REQUIRE_LBM=1 to fail instead of skip)".into());
    }
    let devs = match devices {
        Ok(d) => d,
        Err(e) => {
            // the helper exists but could not be started or queried: that is an error, not "no device"
            if want_lbm || want_device {
                return LbmGateDecision::Fail(format!("the omp-lbm helper failed to list compute devices: {e}"));
            }
            return LbmGateDecision::Skip(format!(
                "omp-lbm failed to list compute devices: {e} (set OMP_REQUIRE_LBM=1 to fail instead of skip)"
            ));
        }
    };
    if devs.is_empty() {
        if want_device {
            return LbmGateDecision::Fail("omp-lbm reports no compute device, but OMP_REQUIRE_DEVICE is set".into());
        }
        return LbmGateDecision::Skip(
            "no compute device for omp-lbm (set OMP_REQUIRE_DEVICE=1 to fail instead of skip)".into(),
        );
    }
    let have_gpu = devs.iter().any(|d| d.2);
    if want_gpu && !have_gpu {
        return LbmGateDecision::Fail(format!(
            "omp-lbm reports only software compute devices ({devs:?}), but OMP_REQUIRE_DEVICE=gpu is set"
        ));
    }
    LbmGateDecision::Run
}

/// Gate for the CFD tests: the `omp-lbm` helper must be found and report a compute device.
///
/// Returns `true` when both exist. Otherwise it records a visible skip ([`skip_note`]) and returns `false`, unless a
/// switch turns the missing piece into a failure:
/// - `OMP_REQUIRE_LBM=1`: a missing helper, or a helper that cannot list its devices, fails the test.
/// - `OMP_REQUIRE_DEVICE=1`: a helper without any compute device (or no helper) fails the test; software-only
///   compute devices (lavapipe/llvmpipe, SwiftShader, WARP) ARE accepted so headless CI runners pass.
/// - `OMP_REQUIRE_DEVICE=gpu`: as above, and a software-only device (no real GPU) fails as well.
pub fn require_lbm() -> bool {
    if save_model::active() {
        return true;
    }
    let have_helper = omp::cfd::helper::locate_lbm().is_some();
    let dev_res = if have_helper { omp::cfd::helper::devices() } else { Ok(Vec::new()) };
    let req_lbm = std::env::var("OMP_REQUIRE_LBM").ok();
    let req_dev = std::env::var("OMP_REQUIRE_DEVICE").ok();
    let decision = match &dev_res {
        Ok(d) => evaluate_lbm_gate(have_helper, Ok(d.as_slice()), req_lbm.as_deref(), req_dev.as_deref()),
        Err(e) => evaluate_lbm_gate(have_helper, Err(e.as_str()), req_lbm.as_deref(), req_dev.as_deref()),
    };
    match decision {
        LbmGateDecision::Run => true,
        LbmGateDecision::Skip(reason) => {
            skip_note(&reason);
            false
        }
        LbmGateDecision::Fail(msg) => panic!("{msg}"),
    }
}

// ---- energy-efficiency bound ----

/// First-law bound on every energy-efficiency quantity of a run: returns a message for the first channel sample or
/// metric whose efficiency lies outside `[-1e-3, 1.001]` (a unit `"%"` is scaled by 0.01), or `None`. A channel or
/// metric counts as an energy efficiency when its unit is `-`, `%` or empty and its name contains `efficiency` or
/// `eff_pct`, except the ratios that can exceed one by definition (inefficiency, radiation, volumetric and stroke
/// efficiency). The 1e-3 slack covers windowed time-series discretisation.
pub fn energy_efficiency_violation(r: &CaseResult) -> Option<String> {
    fn is_energy_efficiency(name: &str, unit: &str) -> bool {
        let u = unit.trim();
        if u != "-" && u != "%" && !u.is_empty() {
            return false;
        }
        let n = name.to_lowercase();
        if n.contains("inefficiency")
            || n.contains("radiation efficiency")
            || n.contains("volumetric efficiency")
            || n.contains("stroke efficiency")
        {
            return false;
        }
        n.contains("efficiency") || n.contains("eff_pct")
    }
    let range = -1e-3..=1.001;
    for (ch, series) in r.channels.iter().zip(&r.data) {
        if !is_energy_efficiency(&ch.name, &ch.unit) {
            continue;
        }
        let scale = if ch.unit.trim() == "%" { 0.01 } else { 1.0 };
        for &v in series {
            if v.is_finite() && !range.contains(&(v * scale)) {
                return Some(format!(
                    "channel '{} | {}' [{}] = {v:.6} outside [-1e-3, 1.001] after scaling",
                    ch.comp, ch.name, ch.unit
                ));
            }
        }
    }
    for (comp, name, val, unit) in &r.metrics {
        if !val.is_finite() || !is_energy_efficiency(name, unit) {
            continue;
        }
        let scale = if unit.trim() == "%" { 0.01 } else { 1.0 };
        if !range.contains(&(*val * scale)) {
            return Some(format!("metric '{comp} | {name}' [{unit}] = {val:.6} outside [-1e-3, 1.001] after scaling"));
        }
    }
    None
}

/// Panics when any time sample, channel sample, metric, curve, spectrum or mode value of a run is not finite.
pub fn assert_run_finite(label: &str, r: &CaseResult) {
    assert!(r.time.iter().all(|t| t.is_finite()), "{label}: non-finite time sample");
    for (ch, series) in r.channels.iter().zip(&r.data) {
        assert!(
            series.iter().all(|v| v.is_finite()),
            "{label}: non-finite value in channel '{} | {}'",
            ch.comp,
            ch.name
        );
    }
    for (comp, name, val, _) in &r.metrics {
        assert!(val.is_finite(), "{label}: non-finite metric '{comp} | {name}' = {val}");
    }
    for cv in &r.curves {
        assert!(
            cv.x.iter().chain(&cv.y).all(|v| v.is_finite()),
            "{label}: non-finite curve '{} | {}'",
            cv.comp,
            cv.name
        );
    }
    for sp in &r.spectra {
        assert!(
            sp.freq.iter().chain(&sp.data).all(|v| v.is_finite()),
            "{label}: non-finite spectrum '{} | {}'",
            sp.comp,
            sp.name
        );
    }
    for (k, m) in r.modes.iter().enumerate() {
        assert!(
            m.freq.is_finite() && m.damping.is_finite(),
            "{label}: non-finite mode {}: freq = {}, damping = {}",
            k + 1,
            m.freq,
            m.damping
        );
    }
}

// ---- small shared helpers (numbers of results and models) ----

/// Numeric attribute `key` of the component named `comp`.
pub fn num_of(p: &Project, comp: &str, key: &str) -> f64 {
    match p.components.iter().find(|c| c.name == comp).unwrap_or_else(|| panic!("no component {comp}")).params.get(key)
    {
        Some(Value::Num(v)) => *v,
        other => panic!("{comp}.{key} = {other:?}"),
    }
}

/// Trapezoidal integral of `y` over `t`.
pub fn trapz(t: &[f64], y: &[f64]) -> f64 {
    (1..t.len()).map(|k| 0.5 * (y[k] + y[k - 1]) * (t[k] - t[k - 1])).sum()
}

/// Copy of `p` with study step and output step `dt`.
pub fn with_dt(p: &Project, dt: f64) -> Project {
    let mut q = p.clone();
    q.study.dt = dt;
    q.study.out_dt = dt;
    q
}

/// Runs case `case` and evaluates the life monitors unless the run already did.
pub fn run_life_case(p: &Project, case: usize) -> CaseResult {
    let mut r = run(p, case);
    let has = r.metrics.iter().any(|m| p.components.iter().any(|c| omp::life::is_life(&c.kind) && c.name == m.0));
    if !has {
        omp::life::finalize(p, case, &mut r);
    }
    r
}

// ---- ellipsoid contact helpers ----

/// Ellipsoid geometry asset with centre `center` and semi-axes `semi`.
pub fn ellipsoid_asset(name: &str, center: [f64; 3], semi: [f64; 3]) -> GeometryAsset {
    use omp::geom::v3_num;
    GeometryAsset {
        name: name.into(),
        dim: GeomDim::D3,
        features: vec![geom_union(GeomOp::Ellipsoid { center: v3_num(center), semi: v3_num(semi) })],
        ..Default::default()
    }
}

/// Mean of `v` from index `i0` on.
pub fn mean_from(v: &[f64], i0: usize) -> f64 {
    v[i0..].iter().sum::<f64>() / (v.len() - i0) as f64
}

/// Center height of an ellipsoid with semi-axes `s` and unit quaternion `q` above its lowest point.
pub fn support_height(s: [f64; 3], q: [f64; 4]) -> f64 {
    let [w, x, y, z] = q;
    // third row of the rotation matrix: world z of the body axes
    let r2 = [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)];
    ((r2[0] * s[0]).powi(2) + (r2[1] * s[1]).powi(2) + (r2[2] * s[2]).powi(2)).sqrt()
}

// ---- graded tetrahedral box mesh (electromagnetic benchmark problems) ----

/// Tet4 mesh of the tensor grid `xs` x `ys` x `zs` (five tetrahedra per hexahedron, alternating split), with the
/// region id `reg_fn` of the centre of each hexahedron.
pub fn build_graded_tet4_mesh(xs: &[f64], ys: &[f64], zs: &[f64], reg_fn: impl Fn([f64; 3]) -> u32) -> omp::fe::Mesh {
    let (nx, ny, nz) = (xs.len(), ys.len(), zs.len());
    let nid = |i: usize, j: usize, k: usize| -> u32 { ((i * ny + j) * nz + k) as u32 };
    let mut nodes = Vec::with_capacity(nx * ny * nz);
    for &x in xs {
        for &y in ys {
            for &z in zs {
                nodes.push([x, y, z]);
            }
        }
    }
    let n_hex = (nx - 1) * (ny - 1) * (nz - 1);
    let mut elems = Vec::with_capacity(n_hex * 5);
    let mut elem_region = Vec::with_capacity(n_hex * 5);
    for i in 0..(nx - 1) {
        let xm = 0.5 * (xs[i] + xs[i + 1]);
        for j in 0..(ny - 1) {
            let ym = 0.5 * (ys[j] + ys[j + 1]);
            for k in 0..(nz - 1) {
                let zm = 0.5 * (zs[k] + zs[k + 1]);
                let reg = reg_fn([xm, ym, zm]);
                let (c000, c100, c110, c010) = (nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k));
                let (c001, c101, c111, c011) =
                    (nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1));
                let tets: [[u32; 4]; 5] = if (i + j + k) % 2 == 0 {
                    [
                        [c000, c110, c011, c101],
                        [c100, c110, c000, c101],
                        [c010, c000, c110, c011],
                        [c001, c101, c000, c011],
                        [c111, c110, c101, c011],
                    ]
                } else {
                    [
                        [c100, c010, c001, c111],
                        [c000, c100, c010, c001],
                        [c110, c010, c100, c111],
                        [c101, c100, c001, c111],
                        [c011, c001, c010, c111],
                    ]
                };
                for t in tets {
                    elems.push(t.to_vec());
                    elem_region.push(reg);
                }
            }
        }
    }
    let mut mesh = omp::fe::Mesh { nodes, elems, shape: ElemShape::Tet4, elem_region, ..Default::default() };
    mesh.finalize();
    mesh
}

// ---- MCP tool calls ----

/// Calls of the MCP tool layer (`omp::mcp::tools::call_tool`) on a local session.
pub mod mcp {
    use omp::mcp::tools::{Local, call_tool};
    use serde_json::Value;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    /// Result text (or error text) of tool `tool` with arguments `args`.
    pub fn call(l: &Local, tool: &str, args: Value) -> Result<String, String> {
        call_tool(l, tool, &args, &Arc::new(AtomicBool::new(false)))
    }

    /// Result text of tool `tool`; panics with the tool name, the arguments and the error when the call fails.
    pub fn ok(l: &Local, tool: &str, args: Value) -> String {
        call(l, tool, args.clone()).unwrap_or_else(|e| panic!("{tool} {args}: {e}"))
    }

    /// Result of tool `tool` parsed as JSON.
    pub fn json_of(l: &Local, tool: &str, args: Value) -> Value {
        let t = ok(l, tool, args);
        serde_json::from_str(&t).unwrap_or_else(|e| panic!("{tool}: not JSON ({e}): {t}"))
    }
}

// ---- structural model check messages ----

/// Issue lists of `omp::validate::validate` as text, and the assertions on them.
pub mod model_check {
    use omp::model::Project;
    use omp::validate::validate;

    /// All model check issues of `p` as `[error] message` / `[warning] message`.
    pub fn listing(p: &Project) -> Vec<String> {
        validate(p).iter().map(|i| format!("{}{}", if i.error { "[error] " } else { "[warning] " }, i.msg)).collect()
    }

    /// Fails unless the check of `p` has an issue (an error when `error`, else a warning) containing `needle`.
    pub fn expect(what: &str, p: &Project, error: bool, needle: &str) {
        let issues = validate(p);
        assert!(
            issues.iter().any(|i| i.error == error && i.msg.contains(needle)),
            "{what}: expected {} containing '{needle}', got {:#?}",
            if error { "an error" } else { "a warning" },
            listing(p)
        );
    }

    /// Fails when any issue of the check of `p` contains `needle`.
    pub fn expect_absent(what: &str, p: &Project, needle: &str) {
        assert!(
            !validate(p).iter().any(|i| i.msg.contains(needle)),
            "{what}: unexpected '{needle}' in {:#?}",
            listing(p)
        );
    }
}

/// Held by a test that starts jobs on the table of the process: one job runs at a time, so two such tests would queue
/// behind each other and their waits would depend on the order the tests run in.
pub fn job_table_guard() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}
