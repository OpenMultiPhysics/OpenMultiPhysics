//! `solid_crack_2d`: linear-elastic fracture mechanics of a cracked plate in tension: stress intensity
//! factors from the domain J integral and the interaction integral on a quarter-point spider mesh.

use super::{Checks, FieldMesh, Out, PLANES, count, iso, iso_alpha, map_temp, plane, plane_fields_thermal, pos};
use crate::assemble::P;
use crate::library::{Cat, CompDef, Dim, ParamDef, choice, int, num};
use crate::pde::solid::fracture::{CrackTip, domain_integrals, k_from_j, tada_center_crack, tada_edge_crack};
use crate::pde::solid::mat::PlaneKind;
use crate::pde::solid::mesh2d::{ElemKind, graded, spider_mesh};
use crate::pde::solid::solid2d::{Solid2d, fix_nodes, solve_dirichlet};
use std::f64::consts::PI;

const CONFIGS: &[&str] = &["Centre crack (tension)", "Edge crack (tension)"];

pub(super) const NOTES: &str = "Stress intensity factors of a through crack in a plate under remote tension σ (plane stress or strain).\n\n\
• Centre crack: plate 2b × 2h with a central crack 2a; quarter model x, y ≥ 0. Edge crack: plate b × 2h with an edge crack a; half \
model y ≥ 0. Symmetry on the ligament (v = 0); the crack faces are free.\n\
• Mesh: Q8 spider mesh centred on the tip with collapsed quarter-point elements in the first ring (Barsoum 1977), which reproduce the \
1/√r strain singularity.\n\
• J integral by the equivalent domain integral (Li, Shih & Needleman 1985) and K_I, K_II by the interaction integral with the Williams \
auxiliary fields (Yau, Wang & Corten 1980), each over three annular domains around the tip (path independence is a check of the \
solution). K from J: K = √(E′ J), E′ = E (plane stress) or E / (1 − ν²) (plane strain).\n\
• Reference: Tada, Paris & Irwin (2000), The Stress Analysis of Cracks Handbook: centre crack K_I = σ √(πa) (1 − 0.025λ² + 0.06λ⁴) \
√sec(πλ/2), λ = a/b (p. 2.2, 0.1 %); edge crack K_I = σ √(πa) F(a/b) with F = 1.122 − 0.231λ + 10.55λ² − 21.71λ³ + 30.382λ⁴ (p. 2.10, \
0.5 % for λ ≤ 0.6). Both hold for h/b ≥ 1 (centre: h/b ≥ 3 for 0.1 %).";

pub(super) fn def() -> CompDef {
    let (g_geo, g_mat, g_mesh) = ("Geometry and load", "Material", "Mesh and J domains");
    let params: Vec<ParamDef> = vec![
        choice("config", "Specimen", g_geo, CONFIGS, "Centre crack (tension)"),
        num("b", "Width b (centre crack: half-width)", g_geo, "m", 1.0),
        num("h", "Half-height h", g_geo, "m", 3.0),
        num("a", "Crack length a (centre crack: half-length)", g_geo, "m", 0.5),
        num("sigma", "Remote tension σ", g_geo, "Pa", 100.0e6),
        num("e", "Young's modulus E", g_mat, "Pa", 200.0e9),
        num("nu", "Poisson's ratio ν", g_mat, "-", 0.3),
        num("alpha", "Thermal expansion α", g_mat, "1/K", 12.0e-6),
        num("t_ref", "Reference temperature T_ref", g_mat, "K", 293.15),
        choice("plane", "Plane state", g_mat, PLANES, "Plane strain"),
        num("thickness", "Thickness", g_mat, "m", 1.0),
        int("n_rings", "Rings around the tip", g_mesh, 22).help("Radial element rings of the spider mesh (graded towards the tip)."),
        int("n_rays", "Rays per boundary side", g_mesh, 14).help("Element rays from the tip to each side of the outer boundary (the side opposite the tip gets 4/7 of them)."),
        num("r_domain", "Largest J-domain radius / a", g_mesh, "-", 0.6).help("Three domains are evaluated: [0.04, 0.2], [0.1, 0.4] and [0.2, 0.6] of this × a / 0.6."),
    ];
    CompDef {
        kind: super::CRACK,
        name: "Crack 2D (LEFM: J integral, K_I, K_II)",
        dim: Dim::D2,
        cat: Cat::Flexible,
        also: &[],
        icon: "K",
        chrono: "native plane FE with quarter-point crack-tip elements",
        description: "Stress intensity factors K_I, K_II and the J integral of a centre or edge crack in a plate under tension, from the \
                      domain J integral and the interaction integral on a quarter-point spider mesh. Checks against the Tada handbook. \
                      Wire 'part' to the cracked FE part (with supports/loads) and 'thermal' to thermal BCs on the model map (also runs standalone).",
        interfaces: super::part_interfaces(),
        params,
    }
}

pub(super) fn run(p: &P, out: &mut Out, log: &mut dyn FnMut(String)) -> Result<(), String> {
    let (b, h, a, sigma) = (pos(p, "b")?, pos(p, "h")?, pos(p, "a")?, p.num("sigma")?);
    if a >= b {
        return Err(format!("{}: the crack must be shorter than the width", p.comp.name));
    }
    let (d, e, nu) = iso(p, "e", "nu")?;
    let alpha = iso_alpha(p, "alpha")?;
    let t_ref = pos(p, "t_ref")?;
    let t_op = map_temp(p).unwrap_or(t_ref);
    let dt = t_op - t_ref;
    let pk = plane(p);
    let eps_th0 = if pk == PlaneKind::Strain { (1.0 + nu) * alpha * dt } else { alpha * dt };
    let eps_th = [eps_th0, eps_th0, 0.0];
    let sz_th = if pk == PlaneKind::Strain { -e * alpha * dt } else { 0.0 };
    let t = pos(p, "thickness")?;
    let edge = p.choice("config") == CONFIGS[1];
    let nr = count(p, "n_rings", 4, 200)?;
    let ny = count(p, "n_rays", 2, 200)?;
    let boundary = [[b, 0.0], [b, h], [0.0, h], [0.0, 0.0]];
    let rhos = graded(0.0, 1.0, nr, 1.25);
    let mesh = spider_mesh([a, 0.0], &boundary, &[ny, (ny * 4).div_ceil(7).max(1), ny], &rhos, ElemKind::Q8, true)?;
    let solid = Solid2d::new(mesh, vec![d], t);
    let m = &solid.mesh;
    let tol = 1e-12 * b.max(h);
    let mut f = solid.edge_load(&m.edges_where(|q| (q[1] - h).abs() < tol), &|_, _| [0.0, sigma]);
    let f_th = solid.thermal_load(eps_th);
    for (fi, ft) in f.iter_mut().zip(&f_th) {
        *fi += *ft;
    }
    let mut fixed = fix_nodes(&m.nodes_where(|q| q[1].abs() < tol && q[0] >= a - tol), Some(1), 0.0);
    if edge {
        fixed.extend(fix_nodes(&m.nodes_where(|q| q[1].abs() < tol && (q[0] - b).abs() < tol), Some(0), 0.0));
    } else {
        fixed.extend(fix_nodes(&m.nodes_where(|q| q[0].abs() < tol), Some(0), 0.0));
    }
    let u = solve_dirichlet(solid.ndof(), &solid.stiffness(), &f, &fixed, true)?;
    // Uniform ΔT in a homogeneous free cracked plate adds pure free thermal expansion u_th = ε_th0 [x - x_fix, y];
    // subtract it before evaluating the purely mechanical domain J / interaction integrals so K_I remains exact.
    let x_fix = if edge { b } else { 0.0 };
    let u_mech: Vec<f64> = if eps_th0 == 0.0 {
        u.clone()
    } else {
        let mut um = u.clone();
        for (i, q) in m.nodes.iter().enumerate() {
            um[2 * i] -= eps_th0 * (q[0] - x_fix);
            um[2 * i + 1] -= eps_th0 * q[1];
        }
        um
    };
    let k_ref = sigma * (PI * a).sqrt() * if edge { tada_edge_crack(a / b) } else { tada_center_crack(a / b) };
    let tip = CrackTip { tip: [a, 0.0], dir: [1.0, 0.0] };
    let rd = p.num("r_domain")?.clamp(0.05, 0.95) / 0.6;
    let lim = (b - a).min(a).min(h);
    let mut ks = Vec::new();
    for (i, (ri, ro)) in [(0.04, 0.2), (0.1, 0.4), (0.2, 0.6)].iter().enumerate() {
        let (ri, ro) = ((ri * rd * a).min(0.5 * lim), (ro * rd * a).min(0.95 * lim));
        let r = domain_integrals(&solid, &u_mech, &tip, ri, ro, e, nu, pk, true);
        let kj = k_from_j(r.j, e, nu, pk);
        log(format!("{}: domain {} [{ri:.4e}, {ro:.4e}] m (T = {t_op:.2} K): J = {:.5e} J/m², K_J = {kj:.5e}, K_I = {:.5e}, K_II = {:.3e} Pa√m (Tada {k_ref:.5e})", p.comp.name, i + 1, r.j, r.k1, r.k2));
        out.metric(format!("K_I domain {}", i + 1), r.k1, "Pa·√m");
        out.metric(format!("J domain {}", i + 1), r.j, "J/m²");
        ks.push((r.k1, r.k2, r.j, kj));
    }
    let nd = ks.len() as f64;
    let (k1, k2, j, kj) = ks.iter().fold((0.0, 0.0, 0.0, 0.0), |s, q| (s.0 + q.0 / nd, s.1 + q.1 / nd, s.2 + q.2 / nd, s.3 + q.3 / nd));
    let top_nodes = m.nodes_where(|q| (q[1] - h).abs() < tol);
    let top_uy = if top_nodes.is_empty() { 0.0 } else { top_nodes.iter().map(|&n| u[2 * n + 1]).sum::<f64>() / top_nodes.len() as f64 };
    let max_u = (0..m.n_nodes()).map(|i| u[2 * i].hypot(u[2 * i + 1])).fold(0.0_f64, f64::max);
    out.both("K_I (interaction integral)", "Pa·√m", k1);
    out.both("K_II (interaction integral)", "Pa·√m", k2);
    out.both("J integral", "J/m²", j);
    out.both("K from J", "Pa·√m", kj);
    out.both("top-edge mean u_y", "m", top_uy);
    out.both("max displacement |u|", "m", max_u);
    out.metric("operating temperature", t_op, "K");
    out.metric("thermal strain", eps_th0, "-");
    out.metric("K_I Tada handbook", k_ref, "Pa·√m");
    out.metric("K_I deviation from Tada", k1 / k_ref - 1.0, "-");
    out.metric("K_J deviation from Tada", kj / k_ref - 1.0, "-");
    out.metric("domain dependence of K_I (max − min) / mean", (ks.iter().map(|q| q.0).fold(f64::MIN, f64::max) - ks.iter().map(|q| q.0).fold(f64::MAX, f64::min)) / k1.abs().max(1e-300), "-");
    // crack opening profile (upper face, full opening 2v)
    let mut prof: Vec<(f64, f64)> = m.nodes_where(|q| q[1].abs() < tol && q[0] <= a + tol).into_iter().map(|n| (m.nodes[n][0], 2.0 * u[2 * n + 1])).collect();
    prof.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));
    prof.dedup_by(|x, y| (x.0 - y.0).abs() < tol);
    out.curve("crack opening 2v", "x", "m", "m", prof.iter().map(|q| q.0).collect(), prof.iter().map(|q| q.1).collect());
    let fm = FieldMesh::from_mesh2d(m);
    out.fields(&fm, &[0.0], &[plane_fields_thermal(&solid, &u, pk, nu, eps_th, sz_th)], "");
    Ok(())
}

pub(super) fn validate(p: &P, v: &mut Checks) {
    v.positive(p, &["b", "h", "a", "e", "thickness", "n_rings", "n_rays", "r_domain"]);
    v.range(p, "nu", -0.99, 0.499);
    let (a, b, h) = (p.num("a").unwrap_or(0.0), p.num("b").unwrap_or(1.0), p.num("h").unwrap_or(1.0));
    if a >= b {
        v.err("the crack length must be smaller than the width b".into());
    } else {
        let lam = a / b;
        let edge = p.choice("config") == CONFIGS[1];
        if edge && lam > 0.6 {
            v.warn("a/b > 0.6: the Tada edge-crack formula loses accuracy (reference only)".into());
        }
        if h < b {
            v.warn("h/b < 1: the handbook references assume a long plate".into());
        }
    }
}
