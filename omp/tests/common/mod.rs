//! Helpers shared by the OpenMultiPhysics integration tests (one test per file in `tests/`).
#![allow(dead_code, unused_imports)]

pub use omp::demos::demos;
pub use omp::fe::{self, BoolOp, ElemShape, FePart, Feature, MeshParams, PartDim, Plane, Shape, tet_volume};
pub use omp::model::{FnSpec, Integrator, Project, StudyKind, Value};
pub use omp::run::{CaseResult, run_case};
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

// ---- model building (the example builder) ----
pub use omp::demos::{B, all_area, b, box_area, ch, f, i, line, n, near_area, plane_area, shell, solid_box, subtract, union, v3};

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
    let bm = bld.add("fe_line", "Beam", 300.0, 100.0, &[("element", ch(element)), ("size", n(h)), ("min_size", n(h)), ("wy", n(w)), ("wz", n(w)), ("E", n(e)), ("nu", n(0.0)), ("rho", n(1000.0)), ("gravity", b(false))]);
    bld.set_fe(bm, line(vec![[0.0; 3], [l, 0.0, 0.0]], vec![]));
    bld.fix(bm, "end A", 100.0, 100.0);
    let fz = bld.add("force", "TipLoad", 500.0, 100.0, &[("dir", v3(0.0, 0.0, -p)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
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
