//! Command line interface: solve examples or JSON models headlessly, validate against
//! exact solutions and export results.
//!
//! ```text
//! wbm-cli list
//! wbm-cli solve <example-id|model.json> [--freq F] [--n N] [--grid NX] [--out field.csv]
//! wbm-cli validate                      # all examples with an exact reference
//! wbm-cli sweep <example-id|model.json> --fmin A --fmax B --steps S [--n N]
//! wbm-cli convergence <example-id|model.json> [--freq F]
//! wbm-cli export <example-id> <model.json>
//! ```

use std::sync::Arc;
use wbm::geom::V3;
use wbm::model::Model;
use wbm::solver::{self, Settings};
use wbm::{analytic, examples};

fn load(arg: &str) -> Result<Model, String> {
    if let Some(m) = examples::by_id(arg) {
        return Ok(m);
    }
    let lower = arg.to_lowercase();
    if lower.ends_with(".obj") || lower.ends_with(".stl") {
        return examples::model_from_mesh(arg);
    }
    let txt = std::fs::read_to_string(arg).map_err(|e| format!("cannot read {arg}: {e}"))?;
    serde_json::from_str(&txt).map_err(|e| format!("invalid model JSON: {e}"))
}

fn flag(args: &[String], name: &str) -> Option<f64> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok())
}
fn flag_str<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(|s| s.as_str())
}

/// Sample points inside the fluid for error measures.
fn sample_points(sol: &solver::Solution, n: usize) -> Vec<V3> {
    let prep = &sol.prep;
    let bb = prep.extent();
    let m = &prep.model;
    let view = &m.defaults.view;
    let (min, max) = if prep.is_3d() && view.len() == 6 {
        (V3::new(view[0], view[1], view[2]), V3::new(view[3], view[4], view[5]))
    } else if !prep.is_3d() && view.len() == 4 {
        (V3::xy(view[0], view[1]), V3::xy(view[2], view[3]))
    } else {
        (bb.min, bb.max)
    };
    let mut pts = Vec::new();
    if prep.is_3d() {
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    let f = |a: f64, b: f64, t: usize| a + (b - a) * (t as f64 + 0.5) / n as f64;
                    pts.push(V3::new(f(min.x, max.x, i), f(min.y, max.y, j), f(min.z, max.z, k)));
                }
            }
        }
    } else {
        for i in 0..n {
            for j in 0..n {
                let f = |a: f64, b: f64, t: usize| a + (b - a) * (t as f64 + 0.5) / n as f64;
                pts.push(V3::xy(f(min.x, max.x, i), f(min.y, max.y, j)));
            }
        }
    }
    pts
}

/// Relative L2 error of the pressure w.r.t. the exact solution.
fn analytic_error(sol: &solver::Solution) -> Option<f64> {
    let an = sol.prep.model.analytic.as_ref()?;
    let pts = sample_points(sol, if sol.prep.is_3d() { 12 } else { 40 });
    let vals = sol.eval_many(&pts);
    let (mut num, mut den) = (0.0, 0.0);
    for (p, v) in pts.iter().zip(vals) {
        let Some(v) = v else { continue };
        let Some(ex) = analytic::pressure(an, *p, sol.k.re, sol.rho, sol.c.re, sol.prep.model.incident.as_ref()) else {
            continue;
        };
        num += (v.p - ex).norm_sqr();
        den += ex.norm_sqr();
    }
    Some((num / den).sqrt())
}

fn settings(freq: f64, n: f64) -> Settings {
    let mut s = Settings::new(freq, n);
    let a: Vec<String> = std::env::args().collect();
    if let Some(v) = flag(&a, "--wmin") {
        s.w_min = v as usize;
    }
    if let Some(v) = flag(&a, "--minext") {
        s.min_ext_order = v as usize;
    }
    if let Some(v) = flag(&a, "--quad") {
        s.quad_density = v;
    }
    if let Some(v) = flag(&a, "--zint") {
        s.z_int_factor = v;
    }
    if let Some(v) = flag(&a, "--geo") {
        s.geo_factor = v;
    }
    if let Some(v) = flag(&a, "--next") {
        s.n_ext = v;
    }
    s
}

fn run_one(model: Model, freq: f64, n: f64, quiet: bool) -> Result<solver::Solution, String> {
    let prep = Arc::new(model.prepare()?);
    let s = settings(freq, n);
    let sol = solver::solve(prep, &s)?;
    if !quiet {
        let st = &sol.stats;
        println!(
            "  f = {:7.1} Hz  N = {:.1}  subdomains = {:3}  dofs = {:5}  quad = {:7}  assembly = {:6.3} s  solve = {:6.3} s  residual = {:.1e}",
            freq,
            n,
            sol.sets.len(),
            st.ndof,
            st.n_quad,
            st.t_assembly,
            st.t_solve,
            st.residual
        );
    }
    Ok(sol)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("help");
    let result: Result<(), String> = (|| match cmd {
        "list" => {
            for e in examples::all() {
                println!("{:18} {:15} {}", e.id, e.category, e.title);
            }
            Ok(())
        }
        "slice" => {
            // render a planar cut of a 3D solution: slice <id> out.png --axis z --pos 0
            let m = load(args.get(1).ok_or("missing model")?)?;
            let out = args.get(2).ok_or("missing output path")?;
            let axis = match flag_str(&args, "--axis").unwrap_or("z") {
                "x" => 0,
                "y" => 1,
                _ => 2,
            };
            let pos = flag(&args, "--pos").unwrap_or(0.0);
            let freq = flag(&args, "--freq").unwrap_or(m.defaults.freq);
            let n = flag(&args, "--n").unwrap_or(m.defaults.n_trunc);
            let v = m.defaults.view.clone();
            let sol = run_one(m, freq, n, false)?;
            if let Some(mesh) = &sol.prep.fe {
                let mut counts = vec![0usize; mesh.patch_names.len()];
                for f in &mesh.bfaces {
                    counts[f.patch] += 1;
                }
                println!(
                    "  FE mesh: {} nodes, {} elements, {} solid voxels, cells {:?}",
                    mesh.n_nodes(),
                    mesh.elems.len(),
                    mesh.n_solid_voxels,
                    mesh.n
                );
                for (i, p) in mesh.patch_names.iter().enumerate() {
                    println!("    patch {p}: {} faces, bc {}", counts[i], sol.prep.fe_bc[i].label());
                }
            }
            let (ua, va) = ((axis + 1) % 3, (axis + 2) % 3);
            let (ua, va) = if ua < va { (ua, va) } else { (va, ua) };
            let lo = V3::new(v[0], v[1], v[2]);
            let hi = V3::new(v[3], v[4], v[5]);
            let w = 600usize;
            let h = ((hi.get(va) - lo.get(va)) / (hi.get(ua) - lo.get(ua)) * w as f64) as usize;
            let mut origin = lo;
            match axis {
                0 => origin.x = pos,
                1 => origin.y = pos,
                _ => origin.z = pos,
            }
            let mut u = V3::ZERO;
            let mut vv = V3::ZERO;
            match ua {
                0 => u.x = hi.x - lo.x,
                1 => u.y = hi.y - lo.y,
                _ => u.z = hi.z - lo.z,
            }
            match va {
                0 => vv.x = hi.x - lo.x,
                1 => vv.y = hi.y - lo.y,
                _ => vv.z = hi.z - lo.z,
            }
            let q = if args.iter().any(|a| a == "--spl") {
                wbm::render::Quantity::Spl
            } else {
                wbm::render::Quantity::Real
            };
            let grid = wbm::render::FieldGrid::compute(&sol, origin, u, vv, w, h);
            let vals = grid.scalars(wbm::render::Component::Total, q, 0.0, sol.rho, sol.omega);
            let range = wbm::render::auto_range(&vals, q);
            let img = wbm::render::colorize(&vals, w, h, range, q.default_cmap(), [60, 60, 60, 255]);
            image::save_buffer(out, &img, w as u32, h as u32, image::ColorType::Rgba8).map_err(|e| e.to_string())?;
            println!("  wrote {out}");
            Ok(())
        }
        "export-mesh" => {
            let name = args.get(1).ok_or("missing mesh name")?;
            let out = args.get(2).ok_or("missing output path")?;
            let m = wbm::meshgen::builtin(name).ok_or("unknown mesh")?;
            std::fs::write(out, m.to_obj()).map_err(|e| e.to_string())?;
            println!("wrote {out}: {} triangles, {} shells, patches {:?}", m.tris.len(), m.shells.len(), m.patch_names);
            Ok(())
        }
        "export" => {
            let id = args.get(1).ok_or("missing example id")?;
            let out = args.get(2).ok_or("missing output path")?;
            let m = examples::by_id(id).ok_or("unknown example")?;
            std::fs::write(out, serde_json::to_string_pretty(&m).unwrap()).map_err(|e| e.to_string())?;
            println!("wrote {out}");
            Ok(())
        }
        "solve" => {
            let m = load(args.get(1).ok_or("missing model")?)?;
            let freq = flag(&args, "--freq").unwrap_or(m.defaults.freq);
            let n = flag(&args, "--n").unwrap_or(m.defaults.n_trunc);
            println!("{}", m.name);
            let sol = run_one(m, freq, n, false)?;
            if let Some(e) = analytic_error(&sol) {
                println!("  relative L2 error vs exact solution: {e:.3e}");
            }
            let be = sol.boundary_errors(20);
            let maxe = be.iter().map(|x| x.2).fold(0.0, f64::max);
            println!("  max normalised boundary/interface residual: {maxe:.3e}");
            for (i, p) in sol.prep.model.probes.iter().enumerate() {
                if let Some(v) = sol.eval(V3::from_arr(*p)) {
                    println!(
                        "  probe {i} {:?}: p = {:.5e} {:+.5e}j  |p| = {:.4e} Pa  SPL = {:.2} dB",
                        p,
                        v.p.re,
                        v.p.im,
                        v.p.norm(),
                        solver::spl(v.p)
                    );
                }
            }
            if let Some(out) = flag_str(&args, "--out") {
                let nx = flag(&args, "--grid").unwrap_or(100.0) as usize;
                let pts = sample_points(&sol, nx);
                let vals = sol.eval_many(&pts);
                let mut s = String::from("x,y,z,re,im,abs\n");
                for (p, v) in pts.iter().zip(vals) {
                    if let Some(v) = v {
                        s += &format!("{},{},{},{},{},{}\n", p.x, p.y, p.z, v.p.re, v.p.im, v.p.norm());
                    }
                }
                std::fs::write(out, s).map_err(|e| e.to_string())?;
                println!("  wrote {out}");
            }
            Ok(())
        }
        "validate" => {
            for e in examples::all() {
                let m = (e.build)();
                if m.analytic.is_none() {
                    continue;
                }
                println!("{} [{}]", e.title, e.id);
                let freq = flag(&args, "--freq").unwrap_or(m.defaults.freq);
                for &n in &[1.0, 1.5, 2.0, 3.0] {
                    let sol = run_one(m.clone(), freq, n, false)?;
                    println!("      error vs exact: {:.3e}", analytic_error(&sol).unwrap());
                }
            }
            Ok(())
        }
        "all" => {
            for e in examples::all() {
                let m = (e.build)();
                println!("{} [{}]", e.title, e.id);
                let freq = m.defaults.freq;
                let n = m.defaults.n_trunc;
                let sol = run_one(m, freq, n, false)?;
                let be = sol.boundary_errors(10);
                let maxe = be.iter().map(|x| x.2).fold(0.0, f64::max);
                let mean = be.iter().map(|x| x.2).sum::<f64>() / be.len().max(1) as f64;
                print!("      boundary residual: mean {mean:.2e}  max {maxe:.2e}");
                if let Some(err) = analytic_error(&sol) {
                    print!("   error vs exact: {err:.2e}");
                }
                println!();
            }
            Ok(())
        }
        "png" => {
            let m = load(args.get(1).ok_or("missing model")?)?;
            let out = args.get(2).ok_or("missing output path")?;
            let freq = flag(&args, "--freq").unwrap_or(m.defaults.freq);
            let n = flag(&args, "--n").unwrap_or(m.defaults.n_trunc);
            let q = match flag_str(&args, "--qty").unwrap_or("re") {
                "abs" => wbm::render::Quantity::Magnitude,
                "spl" => wbm::render::Quantity::Spl,
                "im" => wbm::render::Quantity::Imag,
                _ => wbm::render::Quantity::Real,
            };
            let comp = if args.iter().any(|a| a == "--scat") {
                wbm::render::Component::Scattered
            } else {
                wbm::render::Component::Total
            };
            let view = if m.defaults.view.len() == 4 {
                [m.defaults.view[0], m.defaults.view[1], m.defaults.view[2], m.defaults.view[3]]
            } else {
                [-1.0, -1.0, 1.0, 1.0]
            };
            let sol = run_one(m, freq, n, false)?;
            let (img, w, h) =
                wbm::render::render_2d(&sol, view, flag(&args, "--width").unwrap_or(800.0) as usize, q, comp, true);
            image::save_buffer(out, &img, w as u32, h as u32, image::ColorType::Rgba8).map_err(|e| e.to_string())?;
            println!("  wrote {out}");
            Ok(())
        }
        "sweep" => {
            let m = load(args.get(1).ok_or("missing model")?)?;
            let fmin = flag(&args, "--fmin").unwrap_or(m.defaults.f_min);
            let fmax = flag(&args, "--fmax").unwrap_or(m.defaults.f_max);
            let steps = flag(&args, "--steps").unwrap_or(50.0) as usize;
            let n = flag(&args, "--n").unwrap_or(m.defaults.n_trunc);
            let prep = Arc::new(m.prepare()?);
            println!("freq,probe,re,im,spl");
            for i in 0..steps {
                let f = fmin + (fmax - fmin) * i as f64 / (steps - 1).max(1) as f64;
                let sol = solver::solve(prep.clone(), &settings(f, n))?;
                for (pi, p) in prep.model.probes.iter().enumerate() {
                    if let Some(v) = sol.eval(V3::from_arr(*p)) {
                        println!("{f:.2},{pi},{:.6e},{:.6e},{:.3}", v.p.re, v.p.im, solver::spl(v.p));
                    }
                }
            }
            Ok(())
        }
        "convergence" => {
            let m = load(args.get(1).ok_or("missing model")?)?;
            let freq = flag(&args, "--freq").unwrap_or(m.defaults.freq);
            for &n in &[0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0] {
                let sol = run_one(m.clone(), freq, n, false)?;
                let be = sol.boundary_errors(10);
                let mean = be.iter().map(|x| x.2).sum::<f64>() / be.len().max(1) as f64;
                let p = m.probes.first().and_then(|p| sol.eval(V3::from_arr(*p))).map(|v| v.p.norm()).unwrap_or(0.0);
                print!("      mean boundary residual {mean:.2e}  |p(probe0)| = {p:.6e}");
                if let Some(e) = analytic_error(&sol) {
                    print!("  error vs exact {e:.2e}");
                }
                println!();
            }
            Ok(())
        }
        _ => {
            println!(
                "usage: wbm-cli list | all | validate | solve <id|file.json> [--freq F] [--n N] [--out f.csv] | sweep <id|file> [--fmin A --fmax B --steps S] | convergence <id|file> | export <id> <file.json>"
            );
            Ok(())
        }
    })();
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
