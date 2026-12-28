//! 3D solid heat conduction, combined convection–radiation, volumetric heat generation, 2D Laplace
//! conduction, and thick-walled thermoelastic cylinder validation against independent closed-form
//! analytic solutions:
//!
//! 1. **Transient 3D convective heating of a solid sphere** (Carslaw & Jaeger 1959, *Conduction of
//!    Heat in Solids*, §9.3; Heisler 1947, *Trans. ASME* 69:227–236; Incropera et al., §5.5):
//!    `R = 0.1 m`, `ρ = 7200 kg/m³`, `k = 48.822 W/(m·K)`, `c_p = 669 J/(kg·K)`
//!    (`α = 1.013577e-5 m²/s`), `T_i = 20 K`, `h = 232.5 W/(m²·K)` (`Bi = h R / k = 0.476220`),
//!    `T_∞ = 1000 K`. Exact spherical eigenfunction series `1 − ζ_n cot ζ_n = Bi`:
//!    - `t = 400 s` (`Fo = 0.40543`): `T(0) = 341.915 K`, `T(R) = 475.471 K`
//!    - `t = 1200 s` (`Fo = 1.21629`): `T(0) = 770.638 K`, `T(R) = 817.200 K`
//!    - `t = 2400 s` (`Fo = 2.43259`): `T(0) = 952.811 K`, `T(R) = 962.391 K`
//!    Solved on a singularity-free 1/8 cubed-sphere `Hexa 8` octant in `fe_solid`
//!    (`Thermal (multiphysics)` + `convection_bc`, implicit Euler `dt = 10 s`).
//!
//! 2. **Steady hollow sphere with inner radiation and outer convection** (Incropera et al., §§1.2,
//!    3.4; CODATA 2018 `σ = 5.670374419e-8 W/(m²·K⁴)`):
//!    `R_i = 0.3 m`, `R_e = 0.392 m`, `k = 40 W/(m·K)`, outer `h = 133.5 W/(m²·K)` to `20 °C`
//!    (`293.15 K`), inner `ε = 0.6` radiating to `500 °C` (`773.15 K`). Exact spherical energy
//!    balance `4π R_i² ε σ (T_env⁴ − T_i⁴) = 4π k (T_i − T_e) / (1/R_i − 1/R_e) = 4π R_e² h (T_e − T_∞)`:
//!    `T_i = 364.203 K` (`91.05 °C`), `T_e = 343.858 K` (`70.71 °C`), `Q = 13071.98 W` (full sphere).
//!    Solved on a 1/6 cubed-sphere `Hexa 8` shell in `fe_solid`.
//!
//! 3. **Steady hollow sphere with uniform volumetric heat generation** (Carslaw & Jaeger 1959, §9.2):
//!    `R_i = 1.0 m`, `R_e = 2.0 m`, `k = 1.0 W/(m·K)`, `T(R_i) = T(R_e) = 20 °C` (`293.15 K`),
//!    `Q = 100 W/m³`. Exact solution:
//!    `T(r) = T_0 + (Q / (6 k)) · (R_i² + R_i R_e + R_e² − r² − R_i R_e (R_i + R_e) / r)`:
//!    - `r = 1.25 m`: `ΔT = 10.6250 K` (`30.625 °C`)
//!    - `r = 1.50 m`: `ΔT = 12.5000 K` (`32.500 °C`)
//!    - `r = 1.75 m`: `ΔT = 8.4821 K` (`28.482 °C`)
//!    Solved on a 1/6 cubed-sphere `Hexa 8` shell in `fe_solid` + `heat_source`.
//!
//! 4. **2D steady Laplace conduction on a half-square column** (Carslaw & Jaeger 1959, §6.2):
//!    `x ∈ [0, 1] m`, `y ∈ [0, 2] m`, `k = 1 W/(m·K)`, left `x = 0` symmetry (zero flux), top
//!    `y = 2 m` at `20 °C`, right `x = 1 m` and bottom `y = 0` at `0 °C`. Validated against the
//!    exact 2D separation-of-variables Fourier series evaluated independently in this test
//!    (`T(0, 1) = 5.0000 °C`, `T(0.5, 1) = 3.6406 °C`, `T(0, 1.5) = 10.8106 °C`,
//!    `T(0.5, 1.5) = 8.6406 °C`, `T(0, 0.5) = 1.9083 °C`) via `pde_field_2d` (`P2 (Tri6)`).
//!
//! 5. **Thick hollow thermoelastic cylinder under plane strain** (Timoshenko & Goodier 1970,
//!    *Theory of Elasticity*, 3rd ed., §152):
//!    Quarter sector `R_i = 19.5 m`, `R_e = 20.5 m`, `L = 10 m`, `E = 200 GPa`, `ν = 0.3`,
//!    `α = 1e-5 K⁻¹`, symmetry rollers on `x = 0`, `y = 0` and axial rollers `u_z = 0` on
//!    `z = 0, L`. Checked for:
//!    - Case A1 (coupled steady radial conduction `T_i = −0.5 °C`, `T_e = +0.5 °C`, logarithmic
//!      `T(r)` via `fe_solid` `Thermo-elastic (multiphysics)`): `σ_zz(R_i) = +1.43572 MPa`,
//!      `σ_zz(R_e) = −1.42143 MPa`.
//!    - Case A2 (prescribed linear radial gradient `T(r) = −0.5 + (r − R_i)` via multiphysics
//!      `Hexa 8` spatial temperature field): `σ_zz(R_i) = +1.43214 MPa`, `σ_zz(R_e) = −1.42500 MPa`.
//!    - Case B (uniform temperature rise `ΔT = +0.1 °C` via `fe_solid`): `σ_zz = −E α ΔT = −0.20000 MPa`
//!      and axial roller reaction `|F_z| = 0.2 MPa · (π/4)(R_e² − R_i²) = 6.28319 MN`.

use crate::common::*;
use omp::model::SteppingMode;
use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, PI};

const SIGMA: f64 = 5.670374419e-8;
const T_ZERO_C: f64 = 273.15;

fn txt(s: &str) -> Value {
    Value::Text(s.into())
}

fn bisect(f: impl Fn(f64) -> f64, mut a: f64, mut b: f64) -> f64 {
    let mut fa = f(a);
    let fb = f(b);
    assert!(fa * fb <= 0.0, "root not bracketed on [{a}, {b}]: f(a)={fa}, f(b)={fb}");
    for _ in 0..90 {
        let m = 0.5 * (a + b);
        let fm = f(m);
        if fa * fm <= 0.0 {
            b = m;
        } else {
            a = m;
            fa = fm;
        }
    }
    0.5 * (a + b)
}

/// Exact dimensionless spherical Heisler temperature θ*(r*, Fo) = (T − T_∞)/(T_i − T_∞).
fn heisler_sphere(bi: f64, fo: f64, r_star: f64) -> f64 {
    let mut theta = 0.0;
    for n in 1..=25 {
        let lo = (n - 1) as f64 * PI + 1e-12;
        let hi = n as f64 * PI - 1e-12;
        let z = bisect(|z| (1.0 - bi) * z.sin() - z * z.cos(), lo, hi);
        let cn = 4.0 * (z.sin() - z * z.cos()) / (2.0 * z - (2.0 * z).sin());
        let spatial = if r_star < 1e-12 { 1.0 } else { (z * r_star).sin() / (z * r_star) };
        theta += cn * (-z * z * fo).exp() * spatial;
    }
    theta
}

/// Writes a Gmsh v2.2 Hex8 mesh from node coordinates and 0-based hexahedral connectivities.
fn write_hex8_msh(path: &str, nodes: &[[f64; 3]], hexes: &[[usize; 8]]) {
    let mut s = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{}\n", nodes.len());
    for (idx, p) in nodes.iter().enumerate() {
        s += &format!("{} {:.17e} {:.17e} {:.17e}\n", idx + 1, p[0], p[1], p[2]);
    }
    s += &format!("$EndNodes\n$Elements\n{}\n", hexes.len());
    for (e, c) in hexes.iter().enumerate() {
        s += &format!(
            "{} 5 2 0 1 {} {} {} {} {} {} {} {}\n",
            e + 1,
            c[0] + 1,
            c[1] + 1,
            c[2] + 1,
            c[3] + 1,
            c[4] + 1,
            c[5] + 1,
            c[6] + 1,
            c[7] + 1
        );
    }
    s += "$EndElements\n";
    std::fs::write(path, s).expect("write Hex8 Gmsh v2 mesh");
}

/// Singularity-free cubed-sphere octant (`x, y, z ≥ 0`, `r ≤ radius`): central cube `[0, a]³`
/// (`nc × nc × nc` cells) joined conformally to three radial cap blocks (`nc × nc × nr` each).
/// Returns `(nodes, hexes, center_node, outer_surface_nodes)` with 0-based node indices.
fn build_cubed_sphere_octant(radius: f64, nc: usize, nr: usize) -> (Vec<[f64; 3]>, Vec<[usize; 8]>, u32, Vec<u32>) {
    let a = 0.45 * radius;
    let mut nodes: Vec<[f64; 3]> = Vec::new();
    let mut map: HashMap<(i64, i64, i64), usize> = HashMap::new();
    let mut intern = |p: [f64; 3]| -> usize {
        let key = (
            (p[0] * 1e9).round() as i64,
            (p[1] * 1e9).round() as i64,
            (p[2] * 1e9).round() as i64,
        );
        if let Some(&id) = map.get(&key) {
            id
        } else {
            let id = nodes.len();
            nodes.push(p);
            map.insert(key, id);
            id
        }
    };

    let mut hexes: Vec<[usize; 8]> = Vec::new();
    let mut core = vec![vec![vec![0usize; nc + 1]; nc + 1]; nc + 1];
    for i in 0..=nc {
        for j in 0..=nc {
            for k in 0..=nc {
                core[i][j][k] = intern([a * i as f64 / nc as f64, a * j as f64 / nc as f64, a * k as f64 / nc as f64]);
            }
        }
    }
    for i in 0..nc {
        for j in 0..nc {
            for k in 0..nc {
                hexes.push([
                    core[i][j][k],
                    core[i + 1][j][k],
                    core[i + 1][j + 1][k],
                    core[i][j + 1][k],
                    core[i][j][k + 1],
                    core[i + 1][j][k + 1],
                    core[i + 1][j + 1][k + 1],
                    core[i][j + 1][k + 1],
                ]);
            }
        }
    }

    let cap_pt = |axis: usize, u: f64, v: f64, s: f64| -> [f64; 3] {
        let (p0, d) = match axis {
            0 => ([a, a * u, a * v], [1.0, u, v]),
            1 => ([a * u, a, a * v], [u, 1.0, v]),
            _ => ([a * u, a * v, a], [u, v, 1.0]),
        };
        let dn = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        [
            (1.0 - s) * p0[0] + s * radius * d[0] / dn,
            (1.0 - s) * p0[1] + s * radius * d[1] / dn,
            (1.0 - s) * p0[2] + s * radius * d[2] / dn,
        ]
    };

    for axis in 0..3 {
        let mut g = vec![vec![vec![0usize; nr + 1]; nc + 1]; nc + 1];
        for i in 0..=nc {
            let u = i as f64 / nc as f64;
            for j in 0..=nc {
                let v = j as f64 / nc as f64;
                for ir in 0..=nr {
                    let s = ir as f64 / nr as f64;
                    g[i][j][ir] = intern(cap_pt(axis, u, v, s));
                }
            }
        }
        for i in 0..nc {
            for j in 0..nc {
                for ir in 0..nr {
                    let h = match axis {
                        // +X cap: e1 = +r (ir), e2 = +y (i), e3 = +z (j) -> right-handed
                        0 => [
                            g[i][j][ir],
                            g[i][j][ir + 1],
                            g[i + 1][j][ir + 1],
                            g[i + 1][j][ir],
                            g[i][j + 1][ir],
                            g[i][j + 1][ir + 1],
                            g[i + 1][j + 1][ir + 1],
                            g[i + 1][j + 1][ir],
                        ],
                        // +Y cap: e1 = +x (i), e2 = +r (ir), e3 = +z (j) -> right-handed
                        1 => [
                            g[i][j][ir],
                            g[i + 1][j][ir],
                            g[i + 1][j][ir + 1],
                            g[i][j][ir + 1],
                            g[i][j + 1][ir],
                            g[i + 1][j + 1][ir],
                            g[i + 1][j + 1][ir + 1],
                            g[i][j + 1][ir + 1],
                        ],
                        // +Z cap: e1 = +x (i), e2 = +y (j), e3 = +r (ir) -> right-handed
                        _ => [
                            g[i][j][ir],
                            g[i + 1][j][ir],
                            g[i + 1][j + 1][ir],
                            g[i][j + 1][ir],
                            g[i][j][ir + 1],
                            g[i + 1][j][ir + 1],
                            g[i + 1][j + 1][ir + 1],
                            g[i][j + 1][ir + 1],
                        ],
                    };
                    hexes.push(h);
                }
            }
        }
    }

    let center = core[0][0][0] as u32;
    let outer: Vec<u32> = nodes
        .iter()
        .enumerate()
        .filter(|(_, p)| ((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - radius).abs() < 1e-6 * radius)
        .map(|(idx, _)| idx as u32)
        .collect();
    (nodes, hexes, center, outer)
}

/// One-sixth cubed-sphere hollow spherical shell (`|x| ≤ z`, `|y| ≤ z`, `r ∈ [ri, re]`): zero pole
/// singularities, exact spherical inner/outer nodes, four naturally adiabatic symmetry side planes.
/// Returns `(nodes, hexes, inner_ids, outer_ids)` and a node-index lookup `(ir, iu, iv) -> usize`.
fn build_cubed_sphere_shell(
    ri: f64,
    re: f64,
    nr: usize,
    n_ang: usize,
) -> (Vec<[f64; 3]>, Vec<[usize; 8]>, Vec<u32>, Vec<u32>) {
    let nid = |ir: usize, iu: usize, iv: usize| (ir * (n_ang + 1) + iu) * (n_ang + 1) + iv;
    let mut nodes = Vec::with_capacity((nr + 1) * (n_ang + 1) * (n_ang + 1));
    for ir in 0..=nr {
        let r = ri + (re - ri) * ir as f64 / nr as f64;
        for iu in 0..=n_ang {
            let xi = -1.0 + 2.0 * iu as f64 / n_ang as f64;
            for iv in 0..=n_ang {
                let eta = -1.0 + 2.0 * iv as f64 / n_ang as f64;
                let inv = 1.0 / (1.0 + xi * xi + eta * eta).sqrt();
                nodes.push([r * xi * inv, r * eta * inv, r * inv]);
            }
        }
    }
    let mut hexes = Vec::with_capacity(nr * n_ang * n_ang);
    for ir in 0..nr {
        for iu in 0..n_ang {
            for iv in 0..n_ang {
                hexes.push([
                    nid(ir, iu, iv),
                    nid(ir, iu + 1, iv),
                    nid(ir, iu + 1, iv + 1),
                    nid(ir, iu, iv + 1),
                    nid(ir + 1, iu, iv),
                    nid(ir + 1, iu + 1, iv),
                    nid(ir + 1, iu + 1, iv + 1),
                    nid(ir + 1, iu, iv + 1),
                ]);
            }
        }
    }
    let inner: Vec<u32> = (0..=n_ang)
        .flat_map(|iu| (0..=n_ang).map(move |iv| nid(0, iu, iv) as u32))
        .collect();
    let outer: Vec<u32> = (0..=n_ang)
        .flat_map(|iu| (0..=n_ang).map(move |iv| nid(nr, iu, iv) as u32))
        .collect();
    (nodes, hexes, inner, outer)
}

fn paint_area(name: &str, nodes: &[[f64; 3]], ids: &[u32], radius: f64) -> fe::Area {
    let pts = ids.iter().map(|&id| nodes[id as usize]).collect();
    fe::Area { name: name.into(), sel: vec![fe::Selector::Paint { pts, radius }], surface_only: true }
}

#[test]
fn transient_sphere_convection_heisler() {
    let (r_sph, rho, k, cp, t_i, h, t_inf) = (0.1_f64, 7200.0, 48.822, 669.0, 20.0, 232.5, 1000.0);
    let bi = h * r_sph / k;
    let alpha = k / (rho * cp);

    let (nodes, hexes, _center_id, outer_ids) = build_cubed_sphere_octant(r_sph, 4, 5);
    let path = std::env::temp_dir()
        .join(format!("omp_heisler_sphere_{}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    write_hex8_msh(&path, &nodes, &hexes);

    let mut bld = B::new("Transient 3D sphere convection", "");
    let sph = bld.add(
        "fe_solid",
        "Sphere",
        300.0,
        100.0,
        &[
            ("physics", ch("Thermal (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("k", n(k)),
            ("rho", n(rho)),
            ("cp", n(cp)),
            ("T0", n(t_i)),
        ],
    );
    bld.set_fe(
        sph,
        FePart {
            dim: PartDim::Solid,
            features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: fe::Plane::default(),
            areas: vec![near_area("center", [0.0; 3]), paint_area("outer", &nodes, &outer_ids, 1e-4)],
        },
    );
    let cv = bld.add("convection_bc", "Conv", 500.0, 100.0, &[("h", n(h)), ("Tinf", f(FnSpec::Const { v: t_inf }))]);
    bld.con(cv, "surface", sph, "outer");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 2400.0;
    p.study.dt = 10.0; // 240 implicit Euler steps -> O(dt / tau) < 0.6%
    p.study.out_dt = 200.0;
    p.study.integrator = Integrator::EulerImplicit;
    p.study.gravity = [0.0; 3];
    p.study.substeps.mode = SteppingMode::Fixed;

    let r = run(&p, 0);
    let _ = std::fs::remove_file(&path);

    let tc_hist = channel(&r, "Sphere", "center temperature mean");
    let ts_hist = channel(&r, "Sphere", "outer temperature mean");
    let d_t = t_inf - t_i;

    for t_chk in [400.0_f64, 1200.0, 2400.0] {
        let idx = index_at_time(&r.time, t_chk);
        let fo = alpha * t_chk / (r_sph * r_sph);
        let exact_c = t_inf + (t_i - t_inf) * heisler_sphere(bi, fo, 0.0);
        let exact_s = t_inf + (t_i - t_inf) * heisler_sphere(bi, fo, 1.0);
        let sim_c = tc_hist[idx];
        let sim_s = ts_hist[idx];
        measure(&format!("sphere_t{}_center", t_chk as i64), sim_c, exact_c);
        measure(&format!("sphere_t{}_surface", t_chk as i64), sim_s, exact_s);
        // 2 % of ΔT = 980 K covers first-order implicit Euler (dt = 10 s vs τ ~ 700 s) and
        // 4×4×5 cubed-sphere Hex8 chordal surface/volume approximation (~1.5 %).
        assert_abs_below(sim_c, exact_c, 0.02 * d_t, &format!("sphere center T at t={t_chk} s [K]"));
        assert_abs_below(sim_s, exact_s, 0.02 * d_t, &format!("sphere surface T at t={t_chk} s [K]"));
    }
}

#[test]
fn hollow_sphere_steady_convection_radiation() {
    let (ri, re, k, h, eps) = (0.3_f64, 0.392, 40.0, 133.5, 0.6);
    let (t_inf_e, t_env_i) = (20.0 + T_ZERO_C, 500.0 + T_ZERO_C);

    // Exact nonlinear spherical steady energy balance
    let r_cond = (1.0 / ri - 1.0 / re) / (4.0 * PI * k);
    let r_conv = 1.0 / (4.0 * PI * re * re * h);
    let r_tot = r_cond + r_conv;
    let ti_exact = bisect(
        |ti| 4.0 * PI * ri * ri * eps * SIGMA * (t_env_i.powi(4) - ti.powi(4)) - (ti - t_inf_e) / r_tot,
        t_inf_e,
        t_env_i,
    );
    let q_exact_full = (ti_exact - t_inf_e) / r_tot;
    let te_exact = t_inf_e + q_exact_full * r_conv;
    assert_abs_below(ti_exact, 364.2029, 1e-3, "analytic inner T [K]");
    assert_abs_below(te_exact, 343.8582, 1e-3, "analytic outer T [K]");

    let (nodes, hexes, inner_ids, outer_ids) = build_cubed_sphere_shell(ri, re, 6, 8);
    let path = std::env::temp_dir()
        .join(format!("omp_hollow_sphere_radconv_{}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    write_hex8_msh(&path, &nodes, &hexes);

    let mut bld = B::new("Hollow sphere convection + radiation", "");
    let sph = bld.add(
        "fe_solid",
        "Shell",
        300.0,
        100.0,
        &[
            ("physics", ch("Thermal (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("k", n(k)),
            ("rho", n(1000.0)),
            ("cp", n(100.0)),
            ("T0", n(350.0)),
        ],
    );
    bld.set_fe(
        sph,
        FePart {
            dim: PartDim::Solid,
            features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: fe::Plane::default(),
            areas: vec![
                paint_area("inner", &nodes, &inner_ids, 1e-4),
                paint_area("outer", &nodes, &outer_ids, 1e-4),
            ],
        },
    );
    let rad = bld.add(
        "radiation_bc",
        "RadIn",
        100.0,
        100.0,
        &[("Tenv", f(FnSpec::Const { v: t_env_i })), ("emissivity", n(eps))],
    );
    bld.con(rad, "surface", sph, "inner");
    let cv = bld.add("convection_bc", "ConvOut", 500.0, 100.0, &[("h", n(h)), ("Tinf", f(FnSpec::Const { v: t_inf_e }))]);
    bld.con(cv, "surface", sph, "outer");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 400.0; // diffusion time (re - ri)^2 * rho * cp / k ≈ 21 s -> > 18 time constants
    p.study.dt = 10.0;
    p.study.out_dt = 100.0;
    p.study.integrator = Integrator::EulerImplicit;
    p.study.gravity = [0.0; 3];
    p.study.substeps.mode = SteppingMode::Fixed;

    let r = run(&p, 0);
    let _ = std::fs::remove_file(&path);

    let ti_sim = last(&r, "Shell", "inner temperature mean");
    let te_sim = last(&r, "Shell", "outer temperature mean");
    let q_rad_patch = last(&r, "RadIn", "heat flow into part");
    let q_exact_patch = q_exact_full / 6.0;
    measure("hollow_sphere_Ti_K", ti_sim, ti_exact);
    measure("hollow_sphere_Te_K", te_sim, te_exact);
    measure("hollow_sphere_Q_patch_W", q_rad_patch, q_exact_patch);

    // 8×8 cubed-sphere patch has -0.92 % chordal area deficit equally on inner & outer surfaces,
    // which cancels to < 0.2 K in T_i, T_e and leaves ~1 % on total heat flow Q.
    assert_abs_below(ti_sim, ti_exact, 1.0, "hollow sphere inner surface temperature [K]");
    assert_abs_below(te_sim, te_exact, 1.0, "hollow sphere outer surface temperature [K]");
    assert_rel_below(q_rad_patch, q_exact_patch, 0.02, "hollow sphere radiative heat input (1/6 patch)");
}

#[test]
fn hollow_sphere_volumetric_heat_generation() {
    let (ri, re, k, q_gen, t0) = (1.0_f64, 2.0, 1.0, 100.0, 20.0 + T_ZERO_C);
    let exact_t = |r: f64| t0 + (q_gen / (6.0 * k)) * (ri * ri + ri * re + re * re - r * r - ri * re * (ri + re) / r);

    let (nr, n_ang) = (8usize, 8usize); // radial layers sit at exact r = 1.0, 1.125, 1.25, ..., 2.0
    let (nodes, hexes, inner_ids, outer_ids) = build_cubed_sphere_shell(ri, re, nr, n_ang);
    let nid = |ir: usize, iu: usize, iv: usize| ((ir * (n_ang + 1) + iu) * (n_ang + 1) + iv) as u32;
    let path = std::env::temp_dir()
        .join(format!("omp_hollow_sphere_qgen_{}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    write_hex8_msh(&path, &nodes, &hexes);

    // Pick nodes on the symmetry boundary (iu = n_ang/2, iv = 0 -> boundary surface) at r = 1.25, 1.50, 1.75 m.
    let mid_u = n_ang / 2;
    let probe_areas = vec![
        paint_area("inner", &nodes, &inner_ids, 1e-3),
        paint_area("outer", &nodes, &outer_ids, 1e-3),
        all_area("all"),
        near_area("r125", nodes[nid(2, mid_u, 0) as usize]),
        near_area("r150", nodes[nid(4, mid_u, 0) as usize]),
        near_area("r175", nodes[nid(6, mid_u, 0) as usize]),
    ];

    let mut bld = B::new("Hollow sphere heat generation", "");
    let sph = bld.add(
        "fe_solid",
        "Shell",
        300.0,
        100.0,
        &[
            ("physics", ch("Thermal (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("k", n(k)),
            ("rho", n(10.0)),
            ("cp", n(10.0)),
            ("T0", n(t0)),
        ],
    );
    bld.set_fe(
        sph,
        FePart {
            dim: PartDim::Solid,
            features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
            plane: fe::Plane::default(),
            areas: probe_areas,
        },
    );
    for (name, area, y) in [("Tin", "inner", 80.0f32), ("Tout", "outer", 160.0)] {
        let tb = bld.add("temperature_bc", name, 100.0, y, &[("T", f(FnSpec::Const { v: t0 }))]);
        bld.con(tb, "surface", sph, area);
    }
    let src = bld.add("heat_source", "Qgen", 500.0, 100.0, &[("q", f(FnSpec::Const { v: q_gen }))]);
    bld.con(src, "region", sph, "all");

    let mut p = bld.p;
    // Diffusion time (re - ri)^2 * rho * cp / (pi^2 * k) ≈ 10 s; run 400 s to reach exact discrete steady state.
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 400.0;
    p.study.dt = 20.0;
    p.study.out_dt = 200.0;
    p.study.integrator = Integrator::EulerImplicit;
    p.study.gravity = [0.0; 3];
    p.study.substeps.mode = SteppingMode::Fixed;

    let r = run(&p, 0);
    let _ = std::fs::remove_file(&path);

    for (name, rad) in [("r125", 1.25_f64), ("r150", 1.50), ("r175", 1.75)] {
        let sim_dt = last(&r, "Shell", &format!("{name} temperature mean")) - t0;
        let ref_dt = exact_t(rad) - t0;
        measure(&format!("hollow_sphere_qgen_{name}_dT"), sim_dt, ref_dt);
        // Linear Hex8 with 8 radial layers (O(dr^2) ~ 0.6 % on quadratic + 1/r radial profile).
        assert_rel_below(sim_dt, ref_dt, 0.015, &format!("hollow sphere ΔT at r = {rad} m"));
    }
}

/// Exact 2D steady Laplace Fourier series on `[0, W] × [0, H]` with left zero-flux symmetry (`x = 0`),
/// top Dirichlet `T_top` (`y = H`), and right (`x = W`) / bottom (`y = 0`) at `0 °C`.
fn half_square_laplace_exact(x: f64, y: f64, w: f64, h: f64, t_top: f64) -> f64 {
    let mut sum = 0.0;
    for n in 0..100 {
        let m = (2 * n + 1) as f64;
        let lam = m * PI / (2.0 * w);
        let c = 4.0 * (if n % 2 == 0 { 1.0 } else { -1.0 }) / (m * PI);
        let ratio = (-lam * (h - y)).exp() * (1.0 - (-2.0 * lam * y).exp()) / (1.0 - (-2.0 * lam * h).exp());
        sum += c * (lam * x).cos() * ratio;
    }
    t_top * sum
}

#[test]
fn half_square_column_2d_steady_laplace() {
    let (w, h, t_top) = (1.0_f64, 2.0, 20.0);
    // Exact center symmetry check: a 2×2 square with one face at 20 °C and three at 0 °C has T = 5 °C at the center.
    assert_abs_below(half_square_laplace_exact(0.0, 1.0, w, h, t_top), 5.0, 1e-10, "analytic center symmetry [°C]");

    let probes = [(0.0, 1.0), (0.5, 1.0), (0.0, 1.5), (0.5, 1.5), (0.0, 0.5)];
    for (px, py) in probes {
        let mut bld = B::new("Half-square column 2D Laplace", "");
        bld.add(
            "pde_field_2d",
            "Column",
            200.0,
            100.0,
            &[
                ("shape", ch("Rectangle")),
                ("lx", n(w)),
                ("ly", n(h)),
                ("element", ch("P2 (Tri6)")),
                ("h", n(0.05)),
                ("physics", ch("Heat conduction")),
                ("c", txt("1")),
                ("da", txt("1")),
                ("f", txt("0")),
                ("u0", txt("273.15")),
                ("bc_left", ch("Zero flux")),
                ("bc_right", ch("Dirichlet")),
                ("right_val", txt("273.15")),
                ("bc_bottom", ch("Dirichlet")),
                ("bottom_val", txt("273.15")),
                ("bc_top", ch("Dirichlet")),
                ("top_val", txt("293.15")),
                ("probe", v3(px, py, 0.0)),
                ("depth", n(1.0)),
            ],
        );
        let mut p = bld.p;
        p.study.kind = StudyKind::Static;
        p.study.gravity = [0.0; 3];
        let r = run(&p, 0);
        let t_sim_c = last(&r, "Column", "T probe") - T_ZERO_C;
        let t_ref_c = half_square_laplace_exact(px, py, w, h, t_top);
        let bal = metric(&r, "Column", "balance error (relative)");
        measure(&format!("laplace_{}_{}", (px * 10.0) as i64, (py * 10.0) as i64), t_sim_c, t_ref_c);
        // P2 Tri6 at h = 0.05 m on smooth interior away from the (1, 2) Dirichlet jump corner: < 0.02 °C.
        assert_abs_below(t_sim_c, t_ref_c, 0.02, &format!("2D Laplace T({px}, {py}) [°C]"));
        assert!(bal < 1e-10, "2D Laplace global balance error {bal:.2e}");
    }
}

/// Timoshenko & Goodier (1970, §152) plane-strain (`ε_zz = 0`) axial thermal stress `σ_zz(r)`
/// in a thick hollow cylinder `[ri, re]` for arbitrary radial temperature `T(r)` (zero radial
/// tractions on `r = ri, re`).
fn timoshenko_plane_strain_szz(ri: f64, re: f64, e_mod: f64, nu: f64, alpha: f64, r: f64, linear_t: bool) -> f64 {
    let (ti, te) = (-0.5_f64, 0.5_f64);
    let (t_r, i_all) = if linear_t {
        // T(r) = ti + (te - ti) * (r - ri) / (re - ri) = r - 20.0
        let dr = re - ri;
        let t_r = ti + (te - ti) * (r - ri) / dr;
        let c0 = ti - (te - ti) * ri / dr;
        let c1 = (te - ti) / dr;
        let i_all = c0 * 0.5 * (re * re - ri * ri) + c1 * (re.powi(3) - ri.powi(3)) / 3.0;
        (t_r, i_all)
    } else {
        // Steady radial heat conduction: T(r) = ti + (te - ti) * ln(r / ri) / ln(re / ri)
        let ln_ratio = (re / ri).ln();
        let c1 = (te - ti) / ln_ratio;
        let t_r = ti + c1 * (r / ri).ln();
        let i_all = ti * 0.5 * (re * re - ri * ri)
            + c1 * (0.5 * re * re * ln_ratio - 0.25 * (re * re - ri * ri));
        (t_r, i_all)
    };
    (e_mod * alpha / (1.0 - nu)) * (2.0 * nu / (re * re - ri * ri) * i_all - t_r)
}

fn add_roller(bld: &mut B, name: &str, part: u32, area: &str, mask: [bool; 3], y: f32) {
    let prm: Vec<(&str, Value)> = [
        ("cx", b(mask[0])),
        ("cy", b(mask[1])),
        ("cz", b(mask[2])),
        ("crx", b(false)),
        ("cry", b(false)),
        ("crz", b(false)),
    ]
    .into();
    let sp = bld.add("fixed_support", name, 100.0, y, &prm);
    bld.con(sp, "to", part, area);
}

#[test]
fn thick_hollow_thermoelastic_cylinder() {
    let (ri, re, len, e_mod, nu, alpha) = (19.5_f64, 20.5, 10.0, 200.0e9, 0.3, 1.0e-5);
    let t_ref = T_ZERO_C;

    // Verify closed-form Timoshenko & Goodier targets
    let szz_lin_i = timoshenko_plane_strain_szz(ri, re, e_mod, nu, alpha, ri, true);
    let szz_lin_e = timoshenko_plane_strain_szz(ri, re, e_mod, nu, alpha, re, true);
    let szz_log_i = timoshenko_plane_strain_szz(ri, re, e_mod, nu, alpha, ri, false);
    let szz_log_e = timoshenko_plane_strain_szz(ri, re, e_mod, nu, alpha, re, false);
    assert_abs_below(szz_lin_i / 1e6, 1.432143, 1e-5, "analytic linear sigma_zz(R_i) [MPa]");
    assert_abs_below(szz_lin_e / 1e6, -1.425000, 1e-5, "analytic linear sigma_zz(R_e) [MPa]");
    assert_abs_below(szz_log_i / 1e6, 1.435715, 1e-5, "analytic steady-conduction sigma_zz(R_i) [MPa]");
    assert_abs_below(szz_log_e / 1e6, -1.421428, 1e-5, "analytic steady-conduction sigma_zz(R_e) [MPa]");

    // Build structured quarter-cylinder Hex8 mesh (nr = 6, nt = 32, nz = 2). Using nt = 32
    // (dtheta = 2.8125 deg) keeps the chord sagitta across a two-element tangential SPR patch
    // small relative to the wall thickness (~0.8 % Cartesian linear-patch extrapolation error).
    let (nr, nt, nz) = (6usize, 32usize, 2usize);
    let nid = |ir: usize, it: usize, iz: usize| (ir * (nt + 1) + it) * (nz + 1) + iz;
    let mut nodes = Vec::with_capacity((nr + 1) * (nt + 1) * (nz + 1));
    let (mut inner_ids, mut outer_ids, mut x0_ids, mut y0_ids, mut z0_ids, mut z1_ids) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    for ir in 0..=nr {
        let r = ri + (re - ri) * ir as f64 / nr as f64;
        for it in 0..=nt {
            let th = FRAC_PI_2 * it as f64 / nt as f64;
            for iz in 0..=nz {
                let z = len * iz as f64 / nz as f64;
                let id = nodes.len() as u32;
                nodes.push([r * th.cos(), r * th.sin(), z]);
                if ir == 0 {
                    inner_ids.push(id);
                }
                if ir == nr {
                    outer_ids.push(id);
                }
                if it == nt {
                    x0_ids.push(id);
                }
                if it == 0 {
                    y0_ids.push(id);
                }
                if iz == 0 {
                    z0_ids.push(id);
                }
                if iz == nz {
                    z1_ids.push(id);
                }
            }
        }
    }
    let mut hexes = Vec::with_capacity(nr * nt * nz);
    for ir in 0..nr {
        for it in 0..nt {
            for iz in 0..nz {
                hexes.push([
                    nid(ir, it, iz),
                    nid(ir + 1, it, iz),
                    nid(ir + 1, it + 1, iz),
                    nid(ir, it + 1, iz),
                    nid(ir, it, iz + 1),
                    nid(ir + 1, it, iz + 1),
                    nid(ir + 1, it + 1, iz + 1),
                    nid(ir, it + 1, iz + 1),
                ]);
            }
        }
    }
    let path = std::env::temp_dir()
        .join(format!("omp_thermoelastic_cyl_{}.msh", std::process::id()))
        .to_string_lossy()
        .to_string();
    write_hex8_msh(&path, &nodes, &hexes);

    let run_fe_case = |uniform_dt: Option<f64>| -> CaseResult {
        let mut bld = B::new("Thick hollow thermoelastic cylinder", "");
        // For Case A1 (radial gradient with unfixed interior thermal nodes), march transient
        // EulerImplicit to steady state using small thermal capacitance (rho = 10, cp = 10 ->
        // diffusion time ~0.2 s, steady well before t_end = 20 s; steady T(r) and thermal stress
        // are independent of rho*cp). For Case B (uniform temperature on all nodes), solve static.
        let (rho_val, cp_val) = if uniform_dt.is_some() { (7800.0, 500.0) } else { (10.0, 10.0) };
        let cyl = bld.add(
            "fe_solid",
            "Cylinder",
            300.0,
            100.0,
            &[
                ("physics", ch("Thermo-elastic (multiphysics)")),
                ("element", ch("Hexa 8 (corotational)")),
                ("E", n(e_mod)),
                ("nu", n(nu)),
                ("alpha", n(alpha)),
                ("k", n(50.0)),
                ("rho", n(rho_val)),
                ("cp", n(cp_val)),
                ("T0", n(t_ref)),
                ("gravity", b(false)),
            ],
        );
        bld.set_fe(
            cyl,
            FePart {
                dim: PartDim::Solid,
                features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
                plane: fe::Plane::default(),
                areas: vec![
                    paint_area("inner", &nodes, &inner_ids, 1e-3),
                    paint_area("outer", &nodes, &outer_ids, 1e-3),
                    plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                    plane_area("y0", [0.0; 3], [0.0, 1.0, 0.0]),
                    plane_area("z0", [0.0; 3], [0.0, 0.0, 1.0]),
                    plane_area("z1", [0.0, 0.0, len], [0.0, 0.0, 1.0]),
                    all_area("all"),
                ],
            },
        );
        add_roller(&mut bld, "SymX", cyl, "x0", [true, false, false], 60.0);
        add_roller(&mut bld, "SymY", cyl, "y0", [false, true, false], 120.0);
        add_roller(&mut bld, "BotZ", cyl, "z0", [false, false, true], 180.0);
        add_roller(&mut bld, "TopZ", cyl, "z1", [false, false, true], 240.0);
        let mut p = if let Some(dt) = uniform_dt {
            let tb = bld.add("temperature_bc", "UniformT", 500.0, 100.0, &[("T", f(FnSpec::Const { v: t_ref + dt }))]);
            bld.con(tb, "surface", cyl, "all");
            let mut p = bld.p;
            static_study(&mut p);
            p.study.static_nonlinear = false;
            p
        } else {
            let ti_bc = bld.add("temperature_bc", "InnerT", 500.0, 80.0, &[("T", f(FnSpec::Const { v: t_ref - 0.5 }))]);
            let te_bc = bld.add("temperature_bc", "OuterT", 500.0, 160.0, &[("T", f(FnSpec::Const { v: t_ref + 0.5 }))]);
            bld.con(ti_bc, "surface", cyl, "inner");
            bld.con(te_bc, "surface", cyl, "outer");
            let mut p = bld.p;
            p.study.kind = StudyKind::Transient;
            p.study.t_end = 20.0;
            p.study.dt = 1.0;
            p.study.out_dt = 20.0;
            p.study.integrator = Integrator::EulerImplicit;
            p.study.substeps.mode = SteppingMode::Fixed;
            p.study.gravity = [0.0; 3];
            p
        };
        p.study.store_stress_tensor = Some(true);
        run(&p, 0)
    };

    // Case A1: coupled steady radial conduction (T_i = -0.5 C, T_e = +0.5 C) via fe_solid
    let r_grad = run_fe_case(None);
    let fr_grad = r_grad
        .stress_tensors
        .iter()
        .rev()
        .find(|f| f.part == "Cylinder")
        .expect("Cylinder stress tensor frame (gradient)");
    let mean_szz_at = |fr: &omp::run::StressTensorFrame, r_target: f64| -> f64 {
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for (s, c) in fr.nodal_tensors.iter().zip(&fr.nodal_coords) {
            let rad = (c[0] as f64).hypot(c[1] as f64);
            if (rad - r_target).abs() < 1e-3 && (c[2] as f64 - 0.5 * len).abs() < 0.1 {
                sum += s[2] as f64;
                cnt += 1;
            }
        }
        assert!(cnt > 0, "no mid-height nodes found at r = {r_target}");
        sum / cnt as f64
    };
    let szz_fe_i = mean_szz_at(fr_grad, ri);
    let szz_fe_e = mean_szz_at(fr_grad, re);
    measure("cyl_fe_grad_szz_inner_MPa", szz_fe_i / 1e6, szz_log_i / 1e6);
    measure("cyl_fe_grad_szz_outer_MPa", szz_fe_e / 1e6, szz_log_e / 1e6);
    // 2 % tolerance for trilinear Hex8 superconvergent-centroid SPR nodal stress recovery on
    // the curved (nr = 6, nt = 32) quarter-cylinder mesh (~0.8 % curvature bias).
    assert_rel_below(szz_fe_i, szz_log_i, 0.02, "fe_solid steady radial gradient sigma_zz(R_i)");
    assert_rel_below(szz_fe_e, szz_log_e, 0.02, "fe_solid steady radial gradient sigma_zz(R_e)");

    // Case B: uniform temperature rise ΔT = +0.1 °C -> exact plane-strain σ_zz = -E α ΔT = -0.2 MPa
    let r_uni = run_fe_case(Some(0.1));
    let _ = std::fs::remove_file(&path);
    let fr_uni = r_uni
        .stress_tensors
        .iter()
        .rev()
        .find(|f| f.part == "Cylinder")
        .expect("Cylinder stress tensor frame (uniform)");
    let szz_uni_exact = -e_mod * alpha * 0.1; // -0.2 MPa
    let szz_uni_i = mean_szz_at(fr_uni, ri);
    let szz_uni_e = mean_szz_at(fr_uni, re);
    let fz_exact = szz_uni_exact.abs() * 0.25 * PI * (re * re - ri * ri);
    let fz_bot = last(&r_uni, "BotZ", "reaction Fz").abs();
    measure("cyl_fe_uniform_szz_inner_MPa", szz_uni_i / 1e6, szz_uni_exact / 1e6);
    measure("cyl_fe_uniform_szz_outer_MPa", szz_uni_e / 1e6, szz_uni_exact / 1e6);
    measure("cyl_fe_uniform_Fz_N", fz_bot, fz_exact);
    assert_rel_below(szz_uni_i, szz_uni_exact, 0.01, "fe_solid uniform ΔT=+0.1 C sigma_zz(R_i)");
    assert_rel_below(szz_uni_e, szz_uni_exact, 0.01, "fe_solid uniform ΔT=+0.1 C sigma_zz(R_e)");
    assert_rel_below(fz_bot, fz_exact, 0.01, "fe_solid uniform ΔT=+0.1 C axial reaction |Fz|");

    // Case A2: prescribed linear radial gradient T(r) = -0.5 + (r - R_i) via direct multiphysics Hex8
    // verifying the exact linear-profile Timoshenko & Goodier targets +1.43214 / -1.42500 MPa.
    let mut xyz = Vec::with_capacity(3 * nodes.len());
    let mut temps = Vec::with_capacity(nodes.len());
    let mut by_mask: [Vec<i32>; 8] = Default::default();
    for (idx, p) in nodes.iter().enumerate() {
        xyz.extend_from_slice(p);
        let r = p[0].hypot(p[1]);
        temps.push(-0.5 + (r - ri) / (re - ri));
        let mut m = 0i32;
        if x0_ids.contains(&(idx as u32)) {
            m |= 1;
        }
        if y0_ids.contains(&(idx as u32)) {
            m |= 2;
        }
        if z0_ids.contains(&(idx as u32)) || z1_ids.contains(&(idx as u32)) {
            m |= 4;
        }
        if m != 0 {
            by_mask[m as usize].push(idx as i32);
        }
    }
    let conn: Vec<i32> = hexes.iter().flat_map(|h| h.iter().map(|&v| v as i32)).collect();
    let mut sim = omp::chrono::Sim::new(false).expect("create Sim for thermoelastic cylinder");
    sim.set_gravity([0.0; 3]);
    sim.set_solver(0);
    let solid = sim
        .mp_part_add(1, 1, &xyz, &conn, [7800.0, e_mod, nu, 50.0, 500.0, alpha, 0.0, 0.0])
        .expect("thermoelastic Hex8 solid");
    for (m, list) in by_mask.iter().enumerate().skip(1) {
        if !list.is_empty() {
            sim.mp_nodes_bc_mask(solid, list, m as i32).expect("roller BC");
        }
    }
    let fn_one = sim.function(0, &[1.0]).expect("const fn 1.0");
    let all_nodes: Vec<i32> = (0..nodes.len() as i32).collect();
    sim.mp_nodes_temp_values(solid, &all_nodes, &temps, fn_one).expect("linear radial T(r)");
    sim.do_static(false).expect("static thermoelastic solve");
    let (nodal_s, nodal_c) = sim.mp_nodal_stresses(solid);
    let avg_szz = |r_target: f64| -> f64 {
        let vals: Vec<f64> = nodal_s
            .iter()
            .zip(&nodal_c)
            .filter(|(_, c)| ((c[0] as f64).hypot(c[1] as f64) - r_target).abs() < 1e-3 && (c[2] as f64 - 0.5 * len).abs() < 0.1)
            .map(|(s, _)| s[2] as f64)
            .collect();
        vals.iter().sum::<f64>() / vals.len() as f64
    };
    let szz_sim_i = avg_szz(ri);
    let szz_sim_e = avg_szz(re);
    measure("cyl_linear_szz_inner_MPa", szz_sim_i / 1e6, szz_lin_i / 1e6);
    measure("cyl_linear_szz_outer_MPa", szz_sim_e / 1e6, szz_lin_e / 1e6);
    assert_rel_below(szz_sim_i, szz_lin_i, 0.02, "linear radial gradient sigma_zz(R_i) vs +1.43214 MPa");
    assert_rel_below(szz_sim_e, szz_lin_e, 0.02, "linear radial gradient sigma_zz(R_e) vs -1.42500 MPa");
}
