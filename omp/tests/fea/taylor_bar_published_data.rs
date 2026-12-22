//! Taylor anvil cylinder-impact benchmark against published OFHC copper experimental data.
//!
//! References:
//! - Johnson, G. R. & Cook, W. H., "A Constitutive Model and Data for Metals Subjected to Large
//!   Strains, High Strain Rates and High Temperatures", *Proc. 7th International Symposium on
//!   Ballistics*, The Hague, pp. 541–547 (1983).
//! - Johnson, G. R. & Holmquist, T. J., "Evaluation of cylinder-impact test data for constitutive
//!   model constants", *Journal of Applied Physics* 64(8), 3901–3910 (1988).
//! - Wilkins, M. L. & Guinan, M. W., "Impact of cylinders on a rigid boundary",
//!   *Journal of Applied Physics* 44(3), 1200–1206 (1973).
//!
//! Published experimental OFHC copper Taylor cylinder measurements ($L_0 = 25.4\,\text{mm}$,
//! $D_0 = 7.62\,\text{mm}$, $R_0 = 3.81\,\text{mm}$, room temperature $298\,\text{K}$):
//! - $V_0 = 130\,\text{m/s}$ (Test Cu-B): $L_f / L_0 = 0.770$ ($L_f = 19.56\,\text{mm}$),
//!   $R_f / R_0 = 1.30$ ($R_f = 4.95\,\text{mm}$).
//! - $V_0 = 146\,\text{m/s}$ (Test Cu-C): $L_f / L_0 = 0.736$ ($L_f = 18.70\,\text{mm}$),
//!   $R_f / R_0 = 1.40$ ($R_f = 5.33\,\text{mm}$).
//! - $V_0 = 190\,\text{m/s}$ (Test Cu-D): $L_f / L_0 = 0.638$ ($L_f = 16.21\,\text{mm}$),
//!   $R_f / R_0 = 1.78$ ($R_f = 6.78\,\text{mm}$).
//!
//! Both the strain-history-averaged adiabatic 1D Taylor (1948) ODE and the 3D Hencky logarithmic
//! finite-strain adiabatic Johnson-Cook FE simulation (`omp::chrono` multiphysics `Hex8`) are
//! active and verified against the Johnson & Cook (1983) / Johnson & Holmquist (1988) OFHC copper
//! measurements alongside the Wilkins & Guinan (1973) dimensionless scaling law and energy balance.

use crate::common::measure;
use omp::impact::crush::{TaylorImpactConfig, simulate_taylor_anvil_impact};
use omp::impact::johnson_cook::JohnsonCookParams;

/// Published Johnson & Cook (1983) / Johnson & Holmquist (1988) OFHC copper Taylor cylinder data:
/// `(velocity_m_s, lf_over_l0_exp, rf_over_r0_exp)` for `L0 = 25.4 mm`, `D0 = 7.62 mm`.
const OFHC_COPPER_EXP: [(f64, f64, f64); 3] = [
    (130.0, 0.770, 1.30),
    (146.0, 0.736, 1.40),
    (190.0, 0.638, 1.78),
];

fn cu_config(v0: f64) -> TaylorImpactConfig {
    TaylorImpactConfig {
        material: JohnsonCookParams::ofhc_copper(),
        length_0_m: 0.0254,
        diameter_0_m: 0.00762,
        impact_velocity_m_s: v0,
        wilkins_h_frac: 0.12,
        cal_plastic_strain: 0.30,
    }
}

#[test]
fn taylor_bar_wilkins_guinan_scaling_and_energy_balance() {
    // Consistency checks of the 1D Taylor / Wilkins-Guinan solver (not comparisons with experiment; those are in
    // `taylor_bar_ofhc_copper_johnson_cook_1983_1d` and the 3D test): kinetic-to-plastic-work energy balance of the
    // ODE integration, strict monotonicity across the three published OFHC copper velocities, the solver's stored
    // Wilkins-Guinan length ratio equal to the Wilkins & Guinan (1973) formula
    // Lf/L0 = h/L0 + (1-h/L0)*exp(-rho*V0^2/(2*Yd)) evaluated with the solver's own Y_d (an implementation
    // consistency check only), and the 1D ODE within 5 % of that closed form (a model-versus-model check).
    let mut prev_lf = 1.0_f64;
    let mut prev_rf = 1.0_f64;
    for &(v0, _, _) in &OFHC_COPPER_EXP {
        let cfg = cu_config(v0);
        let res = simulate_taylor_anvil_impact(&cfg, 2000);
        assert!(res.energy_balance_rel_err < 1e-4, "V0={v0} m/s: energy err {}", res.energy_balance_rel_err);
        assert!(res.length_ratio_lf_l0 < prev_lf, "Lf/L0 must decrease with velocity");
        assert!(res.mushroom_diameter_ratio > prev_rf, "Rf/R0 must increase with velocity");

        // Wilkins & Guinan (1973) closed form using the solver's evaluated Y_d (same formula as the solver: this
        // only guards against an edit of the stored ratio, it is not an independent check).
        let u_star = cfg.material.rho_kg_m3 * v0 * v0 / (2.0 * res.dynamic_flow_stress_pa);
        let wg_exact = cfg.wilkins_h_frac + (1.0 - cfg.wilkins_h_frac) * (-u_star).exp();
        assert!(
            (res.wilkins_length_ratio_lf_l0 - wg_exact).abs() < 1e-12,
            "V0={v0}: Wilkins-Guinan formula mismatch {} vs {wg_exact}",
            res.wilkins_length_ratio_lf_l0
        );
        // 1D Taylor ODE and Wilkins-Guinan closed form agree within 5 % across 130..190 m/s.
        let diff = (res.length_ratio_lf_l0 - wg_exact).abs() / wg_exact;
        assert!(diff < 0.05, "V0={v0}: Taylor ODE {} vs Wilkins-Guinan {wg_exact} ({:.2}%)", res.length_ratio_lf_l0, diff * 100.0);

        prev_lf = res.length_ratio_lf_l0;
        prev_rf = res.mushroom_diameter_ratio;
    }
}

#[test]
fn taylor_bar_ofhc_copper_johnson_cook_1983_1d() {
    // Strain-history-averaged adiabatic Johnson-Cook 1D Taylor (1948) ODE matches Johnson & Cook
    // (1983) OFHC copper Lf/L0 within 2.5 % across 130..190 m/s (observed +1.35, +0.94, +0.38 %). The 1D model has
    // no localised mushroom, only a volume-conserving radius estimate: Rf/R0 is observed +12.5, +8.4, -6.0 % from
    // the experiment, asserted within 15 %; the localised 3D radius is verified by the companion 3D FE test below.
    let mut prev_rf = 1.0_f64;
    for &(v0, lf_exp, rf_exp) in &OFHC_COPPER_EXP {
        let res = simulate_taylor_anvil_impact(&cu_config(v0), 2000);
        let lf_err = (res.length_ratio_lf_l0 - lf_exp).abs() / lf_exp;
        println!(
            "OFHC Cu 1D V0={v0:5.1} m/s: Lf/L0={:.4} vs exp {lf_exp:.3} ({:+.2}%), Rf/R0={:.4} (exp {rf_exp:.2})",
            res.length_ratio_lf_l0,
            (res.length_ratio_lf_l0 / lf_exp - 1.0) * 100.0,
            res.mushroom_diameter_ratio,
        );
        measure(&format!("taylor1d_lf_{v0:.0}"), res.length_ratio_lf_l0, lf_exp);
        measure(&format!("taylor1d_rf_{v0:.0}"), res.mushroom_diameter_ratio, rf_exp);
        assert!(lf_err < 0.025, "V0={v0} m/s: Lf/L0 = {:.4} vs exp {lf_exp:.3} (rel_err = {lf_err:.4})", res.length_ratio_lf_l0);
        let rf_err = (res.mushroom_diameter_ratio - rf_exp).abs() / rf_exp;
        assert!(rf_err < 0.15, "V0={v0} m/s: Rf/R0 = {:.4} vs exp {rf_exp:.2} (rel_err = {rf_err:.4})", res.mushroom_diameter_ratio);
        assert!(res.mushroom_diameter_ratio > prev_rf, "Rf/R0 must increase with velocity");
        prev_rf = res.mushroom_diameter_ratio;
    }
}

/// Generates a quarter-symmetry (`x >= 0, y >= 0`) conforming 3-block O-grid (butterfly) Hex8 mesh
/// of a cylinder of radius `r0` and length `l0` (`mc x mc` inner core plus two `mc x mr` outer
/// radial-azimuthal collars covering `[0, pi/4]` and `[pi/4, pi/2]`, `nz` axially graded toward the
/// impact face `z = 0`). Returns `(xyz, conn, pts, n_elems)`.
fn build_quarter_cylinder_hex8(
    r0: f64,
    l0: f64,
    mc: usize,
    mr: usize,
    nz: usize,
    grade_z: f64,
) -> (Vec<f64>, Vec<i32>, Vec<[f64; 3]>, usize) {
    let a = 0.50 * r0;
    let b = 0.42 * r0;
    let mut xy: Vec<[f64; 2]> = Vec::new();
    let mut core = vec![vec![0usize; mc + 1]; mc + 1];
    for i in 0..=mc {
        let xi = i as f64 / mc as f64;
        for j in 0..=mc {
            let eta = j as f64 / mc as f64;
            let x = xi * ((1.0 - eta) * a + eta * b);
            let y = eta * ((1.0 - xi) * a + xi * b);
            core[i][j] = xy.len();
            xy.push([x, y]);
        }
    }
    let mut east = vec![vec![0usize; mc + 1]; mr + 1];
    for j in 0..=mc {
        east[0][j] = core[mc][j];
        let eta = j as f64 / mc as f64;
        let th = std::f64::consts::FRAC_PI_4 * eta;
        let p0 = [(1.0 - eta) * a + eta * b, eta * b];
        let p1 = [r0 * th.cos(), r0 * th.sin()];
        for r in 1..=mr {
            let s = r as f64 / mr as f64;
            east[r][j] = xy.len();
            xy.push([(1.0 - s) * p0[0] + s * p1[0], (1.0 - s) * p0[1] + s * p1[1]]);
        }
    }
    let mut north = vec![vec![0usize; mr + 1]; mc + 1];
    for i in 0..=mc {
        north[i][0] = core[i][mc];
    }
    for r in 1..=mr {
        north[mc][r] = east[r][mc];
    }
    for i in 0..mc {
        let xi = i as f64 / mc as f64;
        let th = std::f64::consts::FRAC_PI_4 * xi;
        let p0 = [xi * b, (1.0 - xi) * a + xi * b];
        let p1 = [r0 * th.sin(), r0 * th.cos()];
        for r in 1..=mr {
            let s = r as f64 / mr as f64;
            north[i][r] = xy.len();
            xy.push([(1.0 - s) * p0[0] + s * p1[0], (1.0 - s) * p0[1] + s * p1[1]]);
        }
    }

    let mut quads: Vec<[usize; 4]> = Vec::with_capacity(mc * mc + 2 * mc * mr);
    for i in 0..mc {
        for j in 0..mc {
            quads.push([core[i][j], core[i + 1][j], core[i + 1][j + 1], core[i][j + 1]]);
        }
    }
    for r in 0..mr {
        for j in 0..mc {
            quads.push([east[r][j], east[r + 1][j], east[r + 1][j + 1], east[r][j + 1]]);
        }
    }
    for i in 0..mc {
        for r in 0..mr {
            quads.push([north[i][r], north[i + 1][r], north[i + 1][r + 1], north[i][r + 1]]);
        }
    }

    // Verify positive 2D Jacobian orientation at all four corners of every quad.
    for (qi, q) in quads.iter().enumerate() {
        for c in 0..4 {
            let p = xy[q[c]];
            let p_next = xy[q[(c + 1) % 4]];
            let p_prev = xy[q[(c + 3) % 4]];
            let e1 = [p_next[0] - p[0], p_next[1] - p[1]];
            let e2 = [p_prev[0] - p[0], p_prev[1] - p[1]];
            let det = e1[0] * e2[1] - e1[1] * e2[0];
            assert!(det > 0.0, "O-grid quad {qi} corner {c} has non-positive Jacobian {det:.3e}");
        }
    }

    let nxy = xy.len();
    let nid = |idx2d: usize, k: usize| idx2d * (nz + 1) + k;
    let mut pts = Vec::with_capacity(nxy * (nz + 1));
    let mut xyz = Vec::with_capacity(3 * nxy * (nz + 1));
    for p2 in &xy {
        for k in 0..=nz {
            let z = l0 * (k as f64 / nz as f64).powf(grade_z);
            pts.push([p2[0], p2[1], z]);
            xyz.extend_from_slice(&[p2[0], p2[1], z]);
        }
    }
    let mut conn = Vec::with_capacity(8 * quads.len() * nz);
    for q in &quads {
        for k in 0..nz {
            conn.extend_from_slice(&[
                nid(q[0], k) as i32,
                nid(q[1], k) as i32,
                nid(q[2], k) as i32,
                nid(q[3], k) as i32,
                nid(q[0], k + 1) as i32,
                nid(q[1], k + 1) as i32,
                nid(q[2], k + 1) as i32,
                nid(q[3], k + 1) as i32,
            ]);
        }
    }
    let n_elems = quads.len() * nz;
    (xyz, conn, pts, n_elems)
}

#[test]
fn taylor_bar_ofhc_copper_johnson_cook_1983_3d_fe() {
    // 3D transient FE impact of L0 = 25.4 mm, D0 = 7.62 mm OFHC copper cylinder at 146 m/s
    // (Johnson & Cook 1983 Test Cu-C: Lf/L0 = 0.736, Rf/R0 = 1.40).
    let (v0, lf_exp, rf_exp) = OFHC_COPPER_EXP[1];
    let l0 = 0.0254_f64;
    let r0 = 0.00381_f64;
    let (mc, mr, nz) = (2usize, 2usize, 12usize);
    let (xyz, conn, pts, n_elems) = build_quarter_cylinder_hex8(r0, l0, mc, mr, nz, 1.0);
    let cu = JohnsonCookParams::ofhc_copper();

    let mut sim = omp::chrono::Sim::new(false).expect("create Sim for 3D Taylor bar");
    sim.set_gravity([0.0; 3]);
    sim.set_solver(1);
    sim.set_integrator(1, 25, 1e-3); // 1 = EulerImplicit (full nonlinear backward Euler)
    sim.set_auto_jacobian(false);
    sim.set_step_control(true);
    let solid = sim
        .mp_part_add(2, 1, &xyz, &conn, [cu.rho_kg_m3, cu.e_pa, cu.nu, 0.0, 0.0, 0.0, cu.t_ref_k, 0.0])
        .expect("Taylor bar Hex8 solid");
    sim.mp_add_jc(
        solid,
        &[
            cu.rho_kg_m3,
            cu.e_pa,
            cu.nu,
            cu.a_pa,
            cu.b_pa,
            cu.n,
            cu.c,
            cu.m,
            cu.eps_dot_0,
            cu.t_ref_k,
            cu.t_melt_k,
            cu.cp_j_kg_k,
            cu.beta_tq,
        ],
    )
    .expect("attach adiabatic Johnson-Cook material");

    // Deduplicated per-node symmetry + frictionless rigid-anvil BCs.
    let mut by_mask: [Vec<i32>; 8] = Default::default();
    for (idx, p) in pts.iter().enumerate() {
        let mut m = 0i32;
        if p[0].abs() < 1e-12 {
            m |= 1;
        }
        if p[1].abs() < 1e-12 {
            m |= 2;
        }
        if p[2].abs() < 1e-12 {
            m |= 4;
        }
        if m != 0 {
            by_mask[m as usize].push(idx as i32);
        }
    }
    for (m, list) in by_mask.iter().enumerate().skip(1) {
        if !list.is_empty() {
            sim.mp_nodes_bc_mask(solid, list, m as i32).expect("Taylor bar BC");
        }
    }
    sim.mp_init_vel(solid, [0.0, 0.0, -v0]).expect("Taylor bar initial velocity");

    let dt = 2.5e-7_f64;
    let mut min_top_z = l0;
    let mut max_base_r = r0;
    for step in 0..440 {
        sim.step(dt).expect("Taylor bar dynamic step");
        if (step + 1) % 2 == 0 {
            let (_, coords) = sim.mp_nodal_stresses(solid);
            let mut top_z = 0.0_f64;
            let mut base_r = 0.0_f64;
            for (idx, p0) in pts.iter().enumerate() {
                if (p0[2] - l0).abs() < 1e-12 {
                    top_z = top_z.max(coords[idx][2] as f64);
                }
                if p0[2].abs() < 1e-12 {
                    base_r = base_r.max((coords[idx][0] as f64).hypot(coords[idx][1] as f64));
                }
            }
            if step > 40 && top_z > min_top_z + 1e-7 {
                break;
            }
            min_top_z = min_top_z.min(top_z);
            max_base_r = max_base_r.max(base_r);
        }
    }
    let eps_p = sim.mp_plastic_strain(solid, n_elems);
    let max_ep = eps_p.iter().copied().fold(0.0_f64, f64::max);
    let lf_ratio = min_top_z / l0;
    let rf_ratio = max_base_r / r0;
    let lf_err = (lf_ratio - lf_exp).abs() / lf_exp;
    let rf_err = (rf_ratio - rf_exp).abs() / rf_exp;
    println!(
        "OFHC Cu 3D FE (Hex8 O-grid {n_elems} elems, V0={v0:.0} m/s): Lf/L0={lf_ratio:.4} vs {lf_exp:.3} ({:+.2}%), \
         Rf/R0={rf_ratio:.4} vs {rf_exp:.2} ({:+.2}%), max_eps_p={max_ep:.3}",
        (lf_ratio / lf_exp - 1.0) * 100.0,
        (rf_ratio / rf_exp - 1.0) * 100.0,
    );
    assert!(max_ep > 0.2, "expected significant plastic deformation near anvil, got max_eps_p={max_ep:.3}");
    assert!(lf_err < 0.10, "3D Taylor bar Lf/L0 = {lf_ratio:.4} vs exp {lf_exp:.3} ({:.2}%)", lf_err * 100.0);
    assert!(rf_err < 0.10, "3D Taylor bar Rf/R0 = {rf_ratio:.4} vs exp {rf_exp:.2} ({:.2}%)", rf_err * 100.0);
}
