//! `solid_elastic_2d`: plane elasticity of a plate with a central hole in tension (Static, optional
//! submodel of the hole region) or of one sector of a ring (Modal, cyclic symmetry by harmonic index).

use super::{Checks, FieldMesh, Out, PLANES, count, iso, iso_alpha, map_temp, nf, plane, plane_fields_thermal, pos};
use crate::assemble::P;
use crate::library::{Cat, CompDef, Dim, ParamDef, boolean, choice, int, num};
use crate::model::StudyKind;
use crate::pde::solid::cyclic::{CyclicSymmetry, pair_sector_nodes, sector_modes};
use crate::pde::solid::mat::PlaneKind;
use crate::pde::solid::mesh2d::{BlendOptions, ElemKind, Mesh2d, graded, polyline_point, uniform};
use crate::pde::solid::solid2d::{Solid2d, fix_nodes, solve_dirichlet};
use crate::pde::solid::submodel::cut_boundary_dirichlet;
use std::f64::consts::{FRAC_PI_2, PI};
use std::sync::atomic::{AtomicBool, Ordering};

const SHAPES: &[&str] = &["Plate with hole", "Ring sector"];
const PLATE: &[&str] = &["Plate with hole"];
const RING: &[&str] = &["Ring sector"];
const ELEMS: &[&str] = &["Q8 (quadratic)", "Q4 (bilinear)"];
const TRUE: &[&str] = &["true"];

pub(super) const NOTES: &str = "Plane elasticity (small strain) with isoparametric Q4 / Q8 elements.\n\n\
• Plate with hole (Static): quarter model of a square plate 2w × 2w with a central hole of radius r under the remote tension σ along x \
(symmetry on x = 0 and y = 0). The peak stress σ_xx at (0, r) is compared with Heywood's finite-width concentration factor \
K_t = [2 + (1 − d/W)³] / (1 − d/W) (gross section, d = 2r, W = 2w; Heywood 1952, Pilkey & Pilkey, Peterson's Stress Concentration \
Factors, 3rd ed., Eq. 4.2).\n\
• Submodel (M5): a finer O-grid around the hole out to the cut radius takes its cut-boundary displacements from the global solution \
(shape-function interpolation in the global element); the peak stress of the submodel is reported next to the global one. The cut must \
lie where the global solution is already accurate (St. Venant): about 3 r.\n\
• Ring sector (Modal, cyclic symmetry, M4): one sector (angle 2π/N) of a free ring r_in … r_out; each harmonic index k = 0 … N/2 \
(nodal diameters) imposes u_high = e^{ikα} R(α) u_low (Thomas 1979) and gives the modes of the whole ring with k nodal diameters \
(repeated pairs for 0 < k < N/2). k = 0 and 1 contain the rigid-body modes (0 Hz). The lowest in-plane bending frequency of each k ≥ 2 \
is compared with thin-ring theory ω_k = √(E h² / (12 ρ R⁴)) · k (k² − 1) / √(k² + 1) (Blevins 1979, Table 9-1).\n\
• Fields: displacement and stresses (Static), sector mode shapes (Modal, one frame per mode on the frequency axis).";

pub(super) fn def() -> CompDef {
    let (g_geo, g_mat, g_mesh, g_sub, g_cyc) = ("Geometry", "Material", "Mesh", "Submodel", "Cyclic symmetry");
    let params: Vec<ParamDef> = vec![
        choice("shape", "Specimen", g_geo, SHAPES, "Plate with hole").help("Plate with hole: Static study (tension). Ring sector: Modal study (cyclic-symmetry modes)."),
        num("half_w", "Half-width w", g_geo, "m", 0.1).when("shape", PLATE).help("The plate is 2w × 2w; the quarter x, y ≥ 0 is modelled."),
        num("hole_r", "Hole radius r", g_geo, "m", 0.01).when("shape", PLATE),
        num("sigma", "Remote tension σ", g_geo, "Pa", 100.0e6).when("shape", PLATE).help("Uniform traction on the edges x = ±w."),
        num("r_in", "Inner radius", g_geo, "m", 0.09).when("shape", RING),
        num("r_out", "Outer radius", g_geo, "m", 0.1).when("shape", RING),
        int("n_sectors", "Number of sectors N", g_cyc, 12).when("shape", RING),
        int("harmonic", "Harmonic index k (−1: all)", g_cyc, -1).when("shape", RING).help("Nodal diameters to solve: one k in 0 … N/2, or −1 for all of them. The number of modes per k is the study's number of modes."),
        num("e", "Young's modulus E", g_mat, "Pa", 200.0e9),
        num("nu", "Poisson's ratio ν", g_mat, "-", 0.3),
        num("alpha", "Thermal expansion α", g_mat, "1/K", 12.0e-6),
        num("t_ref", "Reference temperature T_ref", g_mat, "K", 293.15),
        num("rho", "Density ρ", g_mat, "kg/m³", 7850.0).when("shape", RING),
        choice("plane", "Plane state", g_mat, PLANES, "Plane stress"),
        num("thickness", "Thickness", g_mat, "m", 0.01),
        choice("element", "Element", g_mesh, ELEMS, "Q8 (quadratic)"),
        int("n_t", "Elements along the hole / sector arc", g_mesh, 16),
        int("n_r", "Elements radially", g_mesh, 10),
        boolean("submodel", "Submodel the hole region", g_sub, true).when("shape", PLATE),
        num("cut_ratio", "Cut radius / hole radius", g_sub, "-", 3.0).when("submodel", TRUE).when("shape", PLATE),
        int("sub_refine", "Submodel refinement factor", g_sub, 3).when("submodel", TRUE).when("shape", PLATE).help("Submodel elements = factor × the global ones along the arc and radially."),
    ];
    CompDef {
        kind: super::ELASTIC,
        name: "Elastic part 2D (plate with hole, cyclic ring sector)",
        dim: Dim::D2,
        cat: Cat::Flexible,
        also: &[],
        icon: "σ",
        chrono: "native plane-elasticity FE (Q4 / Q8)",
        description: "Plane stress / strain elasticity with Q4 / Q8 elements. Plate with a central hole in tension (Static) with an optional \
                      submodel of the hole region driven by the global displacements; or one sector of a ring with cyclic symmetry (Modal), \
                      solving each harmonic index (nodal diameter) on the sector. Checks against Heywood's K_t and thin-ring theory. \
                      Wire 'part' to an FE part (with supports/loads) and 'thermal' to thermal BCs on the model map (also runs standalone).",
        interfaces: super::part_interfaces(),
        params,
    }
}

fn elem_kind(p: &P) -> ElemKind {
    if p.choice("element") == ELEMS[1] { ElemKind::Q4 } else { ElemKind::Q8 }
}

fn plate_mesh(kind: ElemKind, nt: usize, nr: usize, w: f64, r: f64) -> Mesh2d {
    let inner = move |t: f64| [r * (FRAC_PI_2 * t).cos(), r * (FRAC_PI_2 * t).sin()];
    let poly = [[w, 0.0], [w, w], [0.0, w]];
    let outer = move |t: f64| polyline_point(&poly, t);
    Mesh2d::blended(&inner, &outer, &uniform(0.0, 1.0, nt), &graded(0.0, 1.0, nr, 1.12), kind, BlendOptions::default())
}

fn symmetry(s: &Solid2d) -> Vec<(usize, f64)> {
    let mut f = fix_nodes(&s.mesh.nodes_where(|q| q[0].abs() < 1e-12), Some(0), 0.0);
    f.extend(fix_nodes(&s.mesh.nodes_where(|q| q[1].abs() < 1e-12), Some(1), 0.0));
    f
}

fn hole_peak(s: &Solid2d, u: &[f64], r: f64, eps_th: [f64; 3]) -> f64 {
    let st = s.nodal_stress_thermal(u, eps_th);
    s.mesh.nodes_where(|q| q[0].abs() < 1e-9 * r && (q[1] - r).abs() < 1e-9 * r).first().map(|&n| st[n][0]).unwrap_or(f64::NAN)
}

pub(super) fn run(p: &P, study: StudyKind, out: &mut Out, cancel: &AtomicBool, log: &mut dyn FnMut(String)) -> Result<(), String> {
    let (d, e_mod, nu) = iso(p, "e", "nu")?;
    let alpha = iso_alpha(p, "alpha")?;
    let t_ref = pos(p, "t_ref")?;
    let t_op = map_temp(p).unwrap_or(t_ref);
    let dt = t_op - t_ref;
    let t = pos(p, "thickness")?;
    let kind = elem_kind(p);
    let nt = count(p, "n_t", 1, 400)?;
    let nr = count(p, "n_r", 1, 400)?;
    let pk = plane(p);
    if p.choice("shape") == RING[0] {
        if study != StudyKind::Modal {
            return Err(format!("{}: the ring sector needs a Modal study", p.comp.name));
        }
        return ring(p, d, t, alpha, t_op, dt, kind, nt, nr, out, cancel, log);
    }
    if study != StudyKind::Static {
        return Err(format!("{}: the plate with hole needs a Static study", p.comp.name));
    }
    let (w, r, sigma) = (pos(p, "half_w")?, pos(p, "hole_r")?, p.num("sigma")?);
    if r >= w {
        return Err(format!("{}: the hole radius must be smaller than the half-width", p.comp.name));
    }
    // Uniform thermoelastic strain: plane stress ε_th = α·ΔT, plane strain ε_th = (1 + ν)·α·ΔT
    // with out-of-plane restraint stress σ_zz,th = −E·α·ΔT.
    let eps_th0 = if pk == PlaneKind::Strain { (1.0 + nu) * alpha * dt } else { alpha * dt };
    let eps_th = [eps_th0, eps_th0, 0.0];
    let sz_th = if pk == PlaneKind::Strain { -e_mod * alpha * dt } else { 0.0 };
    let global = Solid2d::new(plate_mesh(kind, nt, nr, w, r), vec![d], t);
    let mut f = global.edge_load(&global.mesh.edges_where(|q| (q[0] - w).abs() < 1e-12 * w.max(1.0)), &|_, _| [sigma, 0.0]);
    let f_th = global.thermal_load(eps_th);
    for (fi, ft) in f.iter_mut().zip(&f_th) {
        *fi += *ft;
    }
    let ug = solve_dirichlet(global.ndof(), &global.stiffness(), &f, &symmetry(&global), true)?;
    let pg = hole_peak(&global, &ug, r, eps_th);
    let dw = r / w;
    let kt = (2.0 + (1.0 - dw).powi(3)) / (1.0 - dw);
    let max_u = (0..global.mesh.n_nodes()).map(|i| ug[2 * i].hypot(ug[2 * i + 1])).fold(0.0_f64, f64::max);
    let outer_x = global.mesh.nodes_where(|q| (q[0] - w).abs() < 1e-9 * w);
    let mean_ux = if outer_x.is_empty() { 0.0 } else { outer_x.iter().map(|&i| ug[2 * i]).sum::<f64>() / outer_x.len() as f64 };
    log(format!("{}: global plate {} elements, {} DOFs (T = {t_op:.2} K): σ_xx(0, r) = {:.5e} Pa, K_t = {:.4} (Heywood {kt:.4})", p.comp.name, global.mesh.elems.len(), global.ndof(), pg, pg / sigma));
    out.both("peak stress σ_xx (global)", "Pa", pg);
    out.both("K_t (global)", "-", pg / sigma);
    out.metric("K_t Heywood (finite width)", kt, "-");
    out.metric("K_t deviation from Heywood (global)", pg / sigma / kt - 1.0, "-");
    out.both("strain energy (quarter)", "J", global.strain_energy_thermal(&ug, eps_th));
    out.both("max displacement |u|", "m", max_u);
    out.both("outer-edge mean u_x", "m", mean_ux);
    out.metric("operating temperature", t_op, "K");
    out.metric("thermal strain", eps_th0, "-");
    let fm = FieldMesh::from_mesh2d(&global.mesh);
    out.fields(&fm, &[0.0], &[plane_fields_thermal(&global, &ug, pk, nu, eps_th, sz_th)], "");
    if p.boolean("submodel") {
        if cancel.load(Ordering::Relaxed) {
            return Err(crate::run::STOPPED.into());
        }
        let rs = p.num("cut_ratio")? * r;
        if !(rs > r && rs < w) {
            return Err(format!("{}: the cut radius must lie between the hole radius and the half-width", p.comp.name));
        }
        let fac = count(p, "sub_refine", 1, 10)?;
        let inner = move |s: f64| [r * (FRAC_PI_2 * s).cos(), r * (FRAC_PI_2 * s).sin()];
        let outer = move |s: f64| [rs * (FRAC_PI_2 * s).cos(), rs * (FRAC_PI_2 * s).sin()];
        let mesh = Mesh2d::blended(&inner, &outer, &uniform(0.0, 1.0, fac * nt), &graded(0.0, 1.0, (fac * nr).max(2), 1.08), kind, BlendOptions::default());
        let sub = Solid2d::new(mesh, vec![d], t);
        let cut = sub.mesh.nodes_where(|q| (q[0].hypot(q[1]) - rs).abs() < 1e-9 * rs);
        let mut fixed = cut_boundary_dirichlet(&global.mesh, &ug, &sub.mesh.nodes, &cut, 1e-6 * w)?;
        for (dof, v) in symmetry(&sub) {
            if !fixed.iter().any(|q| q.0 == dof) {
                fixed.push((dof, v));
            }
        }
        let f_sub = sub.thermal_load(eps_th);
        let us = solve_dirichlet(sub.ndof(), &sub.stiffness(), &f_sub, &fixed, true)?;
        let ps = hole_peak(&sub, &us, r, eps_th);
        log(format!("{}: submodel {} elements (cut at {:.4} m): σ_xx(0, r) = {:.5e} Pa ({:+.2} % vs global)", p.comp.name, sub.mesh.elems.len(), rs, ps, 100.0 * (ps / pg - 1.0)));
        out.both("peak stress σ_xx (submodel)", "Pa", ps);
        out.both("K_t (submodel)", "-", ps / sigma);
        out.metric("K_t deviation from Heywood (submodel)", ps / sigma / kt - 1.0, "-");
        out.metric("submodel change of the peak stress", ps / pg - 1.0, "-");
        let fs = FieldMesh::from_mesh2d(&sub.mesh);
        out.fields(&fs, &[0.0], &[plane_fields_thermal(&sub, &us, pk, nu, eps_th, sz_th)], "submodel ");
        // σ_xx along the hole edge (angle from the x axis), global and submodel
        for (name, s, u) in [("σ_xx on the hole edge (global)", &global, &ug), ("σ_xx on the hole edge (submodel)", &sub, &us)] {
            let st = s.nodal_stress_thermal(u, eps_th);
            let mut pts: Vec<(f64, f64)> = s.mesh.nodes_where(|q| (q[0].hypot(q[1]) - r).abs() < 1e-9 * r).into_iter().map(|n| (s.mesh.nodes[n][1].atan2(s.mesh.nodes[n][0]).to_degrees(), st[n][0])).collect();
            pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            out.curve(name, "angle from x", "deg", "Pa", pts.iter().map(|q| q.0).collect(), pts.iter().map(|q| q.1).collect());
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn ring(p: &P, d: crate::pde::solid::mat::D2, t: f64, alpha: f64, t_op: f64, dt: f64, kind: ElemKind, nt: usize, nr: usize, out: &mut Out, cancel: &AtomicBool, log: &mut dyn FnMut(String)) -> Result<(), String> {
    let scale = (1.0 + alpha * dt).max(1e-3);
    let (ri, ro, rho, e) = (pos(p, "r_in")? * scale, pos(p, "r_out")? * scale, pos(p, "rho")?, pos(p, "e")?);
    out.metric("operating temperature", t_op, "K");
    out.metric("thermal strain", alpha * dt, "-");
    if ri >= ro {
        return Err(format!("{}: the inner radius must be smaller than the outer one", p.comp.name));
    }
    let nsec = count(p, "n_sectors", 2, 360)?;
    let alpha = 2.0 * PI / nsec as f64;
    let inner = move |s: f64| [ri * (alpha * s).cos(), ri * (alpha * s).sin()];
    let outer = move |s: f64| [ro * (alpha * s).cos(), ro * (alpha * s).sin()];
    let mesh = Mesh2d::blended(&inner, &outer, &uniform(0.0, 1.0, nt), &uniform(0.0, 1.0, nr), kind, BlendOptions::default());
    let mut sec = Solid2d::new(mesh, vec![d], t);
    sec.rho = vec![rho];
    let cyc = CyclicSymmetry { n_sectors: nsec, pairs: pair_sector_nodes(&sec.mesh.nodes, nsec, 1e-9 * ro), dofs_per_node: 2 };
    if cyc.pairs.is_empty() {
        return Err(format!("{}: no matching nodes on the sector boundaries", p.comp.name));
    }
    let (ks, ms) = (sec.stiffness(), sec.mass());
    let nev = p.project.study.n_modes.max(1);
    let hsel = p.int("harmonic")?;
    let ks_list: Vec<usize> = if hsel < 0 { (0..=nsec / 2).collect() } else { vec![(hsel as usize).min(nsec / 2)] };
    let fm = FieldMesh::from_mesh2d(&sec.mesh);
    let mut axis = Vec::new();
    let mut frames = Vec::new();
    let mut by_order: Vec<(Vec<f64>, Vec<f64>)> = vec![(vec![], vec![]); nev];
    let (hring, rm) = (ro - ri, 0.5 * (ri + ro));
    for &k in &ks_list {
        if cancel.load(Ordering::Relaxed) {
            return Err(crate::run::STOPPED.into());
        }
        let modes = sector_modes(sec.ndof(), &ks, &ms, &[], &cyc, k, nev)?;
        log(format!(
            "{}: harmonic k = {k}: {} Hz{}",
            p.comp.name,
            modes.freqs_hz.iter().map(|f| format!("{f:.2}")).collect::<Vec<_>>().join(", "),
            if k > 0 && 2 * k < nsec { " (each a repeated pair)" } else { "" }
        ));
        for (m, (&f, shape)) in modes.freqs_hz.iter().zip(&modes.shapes).enumerate() {
            out.metric(format!("f k={k} mode {}", m + 1), f, "Hz");
            if m < nev {
                by_order[m].0.push(k as f64);
                by_order[m].1.push(f);
            }
            let n = sec.mesh.n_nodes();
            let ux: Vec<f64> = (0..n).map(|i| shape[2 * i]).collect();
            let uy: Vec<f64> = (0..n).map(|i| shape[2 * i + 1]).collect();
            axis.push(f);
            frames.push(vec![nf("mode shape |u|", "-", ux.iter().zip(&uy).map(|(a, b)| a.hypot(*b)).collect()), nf("mode shape u_x", "-", ux), nf("mode shape u_y", "-", uy)]);
        }
        if k >= 2 {
            let w = (e * hring * hring / (12.0 * rho * rm.powi(4))).sqrt() * (k * (k * k - 1)) as f64 / ((k * k + 1) as f64).sqrt();
            let f_th = w / (2.0 * PI);
            out.metric(format!("thin-ring bending f k={k}"), f_th, "Hz");
            if let Some(&f) = modes.freqs_hz.iter().find(|&&f| f > 1e-3 * f_th) {
                out.metric(format!("deviation from ring theory k={k}"), f / f_th - 1.0, "-");
            }
        }
    }
    for (m, (x, y)) in by_order.into_iter().enumerate() {
        out.curve(format!("frequency of mode {} per harmonic index", m + 1), "harmonic index k", "", "Hz", x, y);
    }
    out.fields(&fm, &axis, &frames, "");
    Ok(())
}

pub(super) fn validate(p: &P, study: StudyKind, v: &mut Checks) {
    v.positive(p, &["e", "thickness", "n_t", "n_r"]);
    v.range(p, "nu", -0.99, 0.499);
    if p.choice("shape") == RING[0] {
        if study != StudyKind::Modal {
            v.err("the ring sector needs a Modal study".into());
        }
        v.positive(p, &["r_in", "r_out", "rho"]);
        if p.num("r_in").unwrap_or(0.0) >= p.num("r_out").unwrap_or(0.0) {
            v.err("the inner radius must be smaller than the outer radius".into());
        }
        let n = p.int("n_sectors").unwrap_or(0);
        if n < 2 {
            v.err("at least 2 sectors are needed".into());
        }
        if p.int("harmonic").unwrap_or(-1) > n / 2 {
            v.err(format!("the harmonic index must not exceed N/2 = {}", n / 2));
        }
    } else {
        if study != StudyKind::Static {
            v.err("the plate with hole needs a Static study".into());
        }
        v.positive(p, &["half_w", "hole_r"]);
        let (w, r) = (p.num("half_w").unwrap_or(0.0), p.num("hole_r").unwrap_or(0.0));
        if r >= w {
            v.err("the hole radius must be smaller than the half-width".into());
        } else if r > 0.5 * w {
            v.warn("d/W > 0.5: Heywood's formula loses accuracy".into());
        }
        if p.boolean("submodel") {
            let c = p.num("cut_ratio").unwrap_or(0.0);
            if !(c > 1.0 && c * r < w) {
                v.err("the cut radius (ratio × r) must lie between the hole radius and the half-width".into());
            } else if c < 2.0 {
                v.warn("a cut closer than 2 r to the hole lies in the stress gradient: the submodel inherits the global error".into());
            }
        }
    }
}
