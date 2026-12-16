//! Background computations (solving, field evaluation, sweeps, convergence studies).

use num_complex::Complex64 as C64;
use rayon::prelude::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::time::Instant;
use wbm::analytic;
use wbm::geom::{Aabb, FaceGeom, V3};
use wbm::model::{Bc, Prepared};
use wbm::render::FieldGrid;
use wbm::solver::{self, FieldPoint, Settings, Solution};

/// What part of the field to evaluate for display.
#[derive(Clone, Debug)]
pub enum FieldRequest {
    D2 { view: [f64; 4], nx: usize, ny: usize },
    D3 { bounds: Aabb, slices: [Option<f64>; 3], n: usize, surfaces: bool },
}

/// A triangle of a boundary surface with the field at its centroid.
#[derive(Clone)]
pub struct SurfTri {
    pub p: [V3; 3],
    pub fp: Option<FieldPoint>,
    /// Boundary condition of the surface (for the boundary-condition colouring).
    pub bc: Bc,
}

pub enum FieldData {
    D2 { view: [f64; 4], grid: FieldGrid },
    D3 { slices: Vec<(usize, f64, FieldGrid)>, surface: Vec<SurfTri> },
}

/// One planar cut of the far-field pattern.
#[derive(Clone)]
pub struct FarCut {
    pub name: String,
    pub angles: Vec<f64>,
    pub wbm: Vec<C64>,
    pub exact: Option<Vec<C64>>,
}

#[derive(Clone, Debug)]
pub struct ConvRow {
    pub n: f64,
    pub dofs: usize,
    pub time: f64,
    pub err_exact: Option<f64>,
    pub bres: f64,
    pub probe: Option<C64>,
}

pub enum JobMsg {
    Solved { generation: u64, result: Result<(Arc<Solution>, FieldData, Vec<FarCut>), String> },
    Field { generation: u64, data: FieldData },
    SweepPoint { generation: u64, f: f64, wbm: Vec<Option<C64>>, exact: Vec<Option<C64>> },
    SweepDone { generation: u64, err: Option<String> },
    ConvRow { generation: u64, row: ConvRow },
    ConvDone { generation: u64, err: Option<String> },
}

pub fn compute_field(sol: &Solution, req: &FieldRequest) -> FieldData {
    match req {
        FieldRequest::D2 { view, nx, ny } => {
            let [x0, y0, x1, y1] = *view;
            let grid = FieldGrid::compute(sol, V3::xy(x0, y0), V3::xy(x1 - x0, 0.0), V3::xy(0.0, y1 - y0), *nx, *ny);
            FieldData::D2 { view: *view, grid }
        }
        FieldRequest::D3 { bounds, slices, n, surfaces } => {
            let mut out = Vec::new();
            let size = bounds.size();
            for axis in 0..3 {
                let Some(pos) = slices[axis] else { continue };
                let (ua, va) = ((axis + 1) % 3, (axis + 2) % 3);
                let mut origin = bounds.min;
                set(&mut origin, axis, pos);
                let mut u = V3::ZERO;
                set(&mut u, ua, size.get(ua));
                let mut v = V3::ZERO;
                set(&mut v, va, size.get(va));
                let (lu, lv) = (size.get(ua), size.get(va));
                let (nu, nv) = if lu >= lv {
                    (*n, ((*n as f64) * lv / lu).round().max(2.0) as usize)
                } else {
                    (((*n as f64) * lu / lv).round().max(2.0) as usize, *n)
                };
                out.push((axis, pos, FieldGrid::compute(sol, origin, u, v, nu, nv)));
            }
            let surface = if *surfaces { surface_tris(sol) } else { vec![] };
            FieldData::D3 { slices: out, surface }
        }
    }
}

fn set(v: &mut V3, axis: usize, val: f64) {
    match axis {
        0 => v.x = val,
        1 => v.y = val,
        _ => v.z = val,
    }
}

/// Boundary surfaces (walls / scatterers) of a 3D model, triangulated and evaluated.
pub fn surface_tris(sol: &Solution) -> Vec<SurfTri> {
    let mut tris: Vec<(usize, [V3; 3], Bc)> = Vec::new();
    for f in &sol.prep.faces {
        if f.bc == Bc::Interface {
            continue;
        }
        let d = f.geom.diameter();
        let n = ((d / 0.04).ceil() as usize).clamp(2, 24);
        let n = if matches!(f.geom, FaceGeom::Sphere { .. } | FaceGeom::HalfSphere { .. }) { 12 } else { n };
        for t in f.geom.triangles(n) {
            tris.push((f.owner, t, f.bc.clone()));
        }
    }
    let mut out: Vec<SurfTri> = tris
        .par_iter()
        .map(|(owner, t, bc)| {
            let c = (t[0] + t[1] + t[2]) / 3.0;
            SurfTri { p: *t, fp: Some(sol.eval_in(*owner, c)), bc: bc.clone() }
        })
        .collect();
    // obstacle surface of a hybrid FE-WB model
    if let (Some(mesh), Some(fi)) = (&sol.prep.fe, sol.prep.fe_index) {
        let fe_tris: Vec<SurfTri> = mesh
            .bfaces
            .par_iter()
            .flat_map_iter(|bf| {
                let q: [V3; 4] = std::array::from_fn(|i| mesh.nodes[bf.nodes[i]]);
                let c = (q[0] + q[1] + q[2] + q[3]) * 0.25;
                let (p, grad) = mesh.interpolate_at(&sol.fe_values, bf.elem, c);
                let (p_inc, grad_inc) = wbm::solver::incident_in(&sol.prep, fi, c, sol.k);
                let fp = FieldPoint { sub: fi, p, grad, p_inc, grad_inc };
                let bc = sol.prep.fe_bc.get(bf.patch).cloned().unwrap_or(Bc::Rigid);
                [
                    SurfTri { p: [q[0], q[1], q[2]], fp: Some(fp), bc: bc.clone() },
                    SurfTri { p: [q[0], q[2], q[3]], fp: Some(fp), bc },
                ]
            })
            .collect();
        out.extend(fe_tris);
    }
    out
}

pub fn far_field(sol: &Solution) -> Vec<FarCut> {
    if sol.prep.exterior_index.is_none() {
        return vec![];
    }
    let m = &sol.prep.model;
    let n = 361;
    let angles: Vec<f64> = (0..n).map(|i| 2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64).collect();
    let mut cuts: Vec<(String, Box<dyn Fn(f64) -> V3>)> =
        vec![("xy-plane (θ from +x)".into(), Box::new(|t: f64| V3::xy(t.cos(), t.sin())))];
    if sol.prep.is_3d() {
        cuts.push(("xz-plane (θ from +x)".into(), Box::new(|t: f64| V3::new(t.cos(), 0.0, t.sin()))));
    }
    let k = sol.k.re;
    cuts.into_iter()
        .map(|(name, dir)| {
            let wbm: Vec<C64> = angles.iter().map(|&t| sol.far_field(dir(t)).unwrap_or_default()).collect();
            let exact = m.analytic.as_ref().and_then(|an| {
                // far fields of the exact solutions are relative to the scatterer centre; the
                // examples place it at the expansion centre
                let v: Option<Vec<C64>> = angles
                    .iter()
                    .map(|&t| analytic::far_field(an, dir(t), k, sol.rho, sol.c.re, m.incident.as_ref()))
                    .collect();
                v
            });
            FarCut { name, angles: angles.clone(), wbm, exact }
        })
        .collect()
}

pub fn spawn_solve(
    tx: Sender<JobMsg>,
    ctx: eframe::egui::Context,
    generation: u64,
    prep: Arc<Prepared>,
    settings: Settings,
    req: FieldRequest,
) {
    std::thread::spawn(move || {
        let result = solver::solve(prep, &settings).map(|sol| {
            let sol = Arc::new(sol);
            let field = compute_field(&sol, &req);
            let far = far_field(&sol);
            (sol, field, far)
        });
        let _ = tx.send(JobMsg::Solved { generation, result });
        ctx.request_repaint();
    });
}

pub fn spawn_field(
    tx: Sender<JobMsg>,
    ctx: eframe::egui::Context,
    generation: u64,
    sol: Arc<Solution>,
    req: FieldRequest,
) {
    std::thread::spawn(move || {
        let data = compute_field(&sol, &req);
        let _ = tx.send(JobMsg::Field { generation, data });
        ctx.request_repaint();
    });
}

pub fn spawn_sweep(
    tx: Sender<JobMsg>,
    ctx: eframe::egui::Context,
    generation: u64,
    prep: Arc<Prepared>,
    settings: Settings,
    freqs: Vec<f64>,
    cancel: Arc<AtomicBool>,
) {
    std::thread::spawn(move || {
        let probes: Vec<V3> = prep.model.probes.iter().map(|p| V3::from_arr(*p)).collect();
        // solve frequencies in parallel chunks while streaming results in order
        let chunk = rayon::current_num_threads().max(1);
        // the frequencies of a chunk are factorized at the same time: share the cores of the native sparse solver
        let _share = wbm::sparse::parallel_solves(chunk.min(freqs.len()));
        for fs in freqs.chunks(chunk) {
            if cancel.load(Ordering::Relaxed) {
                let _ = tx.send(JobMsg::SweepDone { generation, err: Some("cancelled".into()) });
                ctx.request_repaint();
                return;
            }
            let results: Vec<Result<(f64, Vec<Option<C64>>, Vec<Option<C64>>), String>> = fs
                .par_iter()
                .map(|&f| {
                    let mut s = settings.clone();
                    s.freq = f;
                    s.par = faer::Par::Seq;
                    let sol = solver::solve(prep.clone(), &s)?;
                    let wbm = probes.iter().map(|p| sol.eval(*p).map(|v| v.p)).collect();
                    let exact = probes
                        .iter()
                        .map(|p| {
                            prep.model.analytic.as_ref().and_then(|an| {
                                analytic::pressure(an, *p, sol.k.re, sol.rho, sol.c.re, prep.model.incident.as_ref())
                            })
                        })
                        .collect();
                    Ok((f, wbm, exact))
                })
                .collect();
            for r in results {
                match r {
                    Ok((f, wbm, exact)) => {
                        let _ = tx.send(JobMsg::SweepPoint { generation, f, wbm, exact });
                    }
                    Err(e) => {
                        let _ = tx.send(JobMsg::SweepDone { generation, err: Some(e) });
                        ctx.request_repaint();
                        return;
                    }
                }
            }
            ctx.request_repaint();
        }
        let _ = tx.send(JobMsg::SweepDone { generation, err: None });
        ctx.request_repaint();
    });
}

/// Relative L2 pressure error against the exact solution over sample points.
pub fn exact_error(sol: &Solution, pts: &[V3]) -> Option<f64> {
    let an = sol.prep.model.analytic.as_ref()?;
    let vals = sol.eval_many(pts);
    let (mut num, mut den) = (0.0, 0.0);
    for (p, v) in pts.iter().zip(vals) {
        let Some(v) = v else { continue };
        let Some(ex) = analytic::pressure(an, *p, sol.k.re, sol.rho, sol.c.re, sol.prep.model.incident.as_ref()) else {
            continue;
        };
        num += (v.p - ex).norm_sqr();
        den += ex.norm_sqr();
    }
    (den > 0.0).then(|| (num / den).sqrt())
}

pub fn sample_points(prep: &Prepared, view: &[f64]) -> Vec<V3> {
    let bb = prep.extent();
    let mut pts = Vec::new();
    if prep.is_3d() {
        let (min, max) = if view.len() == 6 {
            (V3::new(view[0], view[1], view[2]), V3::new(view[3], view[4], view[5]))
        } else {
            (bb.min, bb.max)
        };
        let n = 12;
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    let f = |a: f64, b: f64, t: usize| a + (b - a) * (t as f64 + 0.5) / n as f64;
                    pts.push(V3::new(f(min.x, max.x, i), f(min.y, max.y, j), f(min.z, max.z, k)));
                }
            }
        }
    } else {
        let (min, max) =
            if view.len() == 4 { (V3::xy(view[0], view[1]), V3::xy(view[2], view[3])) } else { (bb.min, bb.max) };
        let n = 50;
        for i in 0..n {
            for j in 0..n {
                let f = |a: f64, b: f64, t: usize| a + (b - a) * (t as f64 + 0.5) / n as f64;
                pts.push(V3::xy(f(min.x, max.x, i), f(min.y, max.y, j)));
            }
        }
    }
    pts
}

pub fn spawn_convergence(
    tx: Sender<JobMsg>,
    ctx: eframe::egui::Context,
    generation: u64,
    prep: Arc<Prepared>,
    settings: Settings,
    ns: Vec<f64>,
    cancel: Arc<AtomicBool>,
) {
    std::thread::spawn(move || {
        let pts = sample_points(&prep, &prep.model.defaults.view);
        let probe = prep.model.probes.first().map(|p| V3::from_arr(*p));
        for n in ns {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            let mut s = settings.clone();
            s.n_trunc = n;
            s.n_ext = n;
            let t0 = Instant::now();
            match solver::solve(prep.clone(), &s) {
                Ok(sol) => {
                    let time = t0.elapsed().as_secs_f64();
                    let be = sol.boundary_errors(12);
                    let bres = be.iter().map(|x| x.2).sum::<f64>() / be.len().max(1) as f64;
                    let row = ConvRow {
                        n,
                        dofs: sol.stats.ndof,
                        time,
                        err_exact: exact_error(&sol, &pts),
                        bres,
                        probe: probe.and_then(|p| sol.eval(p)).map(|v| v.p),
                    };
                    let _ = tx.send(JobMsg::ConvRow { generation, row });
                    ctx.request_repaint();
                }
                Err(e) => {
                    let _ = tx.send(JobMsg::ConvDone { generation, err: Some(e) });
                    ctx.request_repaint();
                    return;
                }
            }
        }
        let _ = tx.send(JobMsg::ConvDone { generation, err: None });
        ctx.request_repaint();
    });
}
