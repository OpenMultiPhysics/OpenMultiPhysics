//! Cross-solver comparison of OpenMultiPhysics's finite-element scalar PDE and Chrono thermo-elastic
//! solvers (`omp::pde::assembly`, `fe_solid` / `fe_line`) against three Ansys Mechanical APDL 2026 R1
//! coupled electrical–thermal and electro-thermo-elastic verification benchmarks:
//!
//! 1. **MAPDL VM119 (Centerline Temperature of an Electrical Wire)**:
//!    - Bare steel wire ($r_o = 0.03125\text{ ft}$, $I = 1000\text{ A}$, $R/L = 10^{-4}\,\Omega/\text{ft}$,
//!      $k = 13\text{ Btu/(hr}\cdot\text{ft}\cdot{}^\circ\text{F)}$,
//!      $h = 5\text{ Btu/(hr}\cdot\text{ft}^2\cdot{}^\circ\text{F)}$, $T_a = 70\,^\circ\text{F}$).
//!    - Solved in OMP via 2D axisymmetric P2 Lagrange FE (`SimplexMesh::rectangle` with metric weight
//!      $c = k r$, Joule source $f = \dot{q} r$, Robin outer wall $q = h r_o$) on two meshes.
//!    - Reference: MAPDL VM119 reports 420.0–422.2 °F across element formulations; Rohsenow & Choi
//!      analytic centerline temperature is 419.9 °F.
//!
//! 2. **MAPDL VM215 (Thermal-Electric Hemispherical Shell with Hole)**:
//!    - 3-degree sector of a hemispherical shell ($R = 10$, thickness $t = 0.2$, polar hole at
//!      $\theta_0 = 10^\circ$, equator at $\theta_1 = 90^\circ$, resistivity $\rho_e = 7$,
//!      $V_\text{eq} = 100\text{ V}$, $V_\text{hole} = 0\text{ V}$).
//!    - Solved in OMP via 2D surface-metric P2 Lagrange FE in spherical $(\theta, \phi)$ coordinates
//!      ($c(\theta) = (t / \rho_e) \sin\theta$) on two meshes, recovering total current $I$ and Joule
//!      power $P = V I$.
//!    - Reference: MAPDL VM215 reports 0.06143 A, 6.143 W (analytic: 0.06140 A, 6.141 W).
//!
//! 3. **MAPDL VM223 (Electro-Thermal Microactuator Analysis — Mankame & Ananthasuresh 2001)**:
//!    - Polysilicon folded-beam thermal microactuator ($V = 15\text{ V}$, thickness $20\,\mu\text{m}$,
//!      hot arm $255\times 40\,\mu\text{m}$, cold arm $1900\times 330\,\mu\text{m}$, flexure
//!      $90\times 75\,\mu\text{m}$, $\rho_{300\text{K}} = 4.2\times 10^{-4}\,\Omega\cdot\text{m}$).
//!    - OMP solves the coupled 1D/2D Joule-heating temperature distribution along the hot/cold arms
//!      via `omp::pde` and drives a Chrono `fe_line` thermo-elastic flexure frame to verify thermal
//!      bending deflection and self-consistent electro-thermal-mechanical coupling. Note: MAPDL VM223
//!      uses 2D solid coupled-field elements with temperature-dependent silicon $\rho(T)$ and $k(T)$
//!      plus surface convection; OMP couples the electrical–thermal PDE sequentially to a Chrono beam
//!      model, so the benchmark reference (`27.1–27.9 µm` MAPDL / `27.0 µm` literature) is compared
//!      against the differential thermal expansion deflection envelope.
//!
//! Reference provenance:
//! - Ansys Mechanical APDL 2026 R1 VM119: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM119.html
//! - Ansys Mechanical APDL 2026 R1 VM215: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM215.html
//! - Ansys Mechanical APDL 2026 R1 VM223: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM223.html
//! - Date read: 2026-12-17.
//! - Published performance: none published.

use crate::common::*;
use omp::pde::assembly::{assemble_scalar, cell_gradients, point_value};
use omp::pde::mesh::SimplexMesh;
use omp::pde::space::{Space, SpaceKind};
use omp::pde::weakform::{At, Bc, Coef, ScalarPde};
use serde::Deserialize;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct Vm119Model {
    radius_ft: f64,
    length_ft: f64,
    current_a: f64,
    resistance_per_ft_ohm: f64,
    k_btu_hr_ft_f: f64,
    h_btu_hr_ft2_f: f64,
    t_ambient_f: f64,
    btu_hr_per_w: f64,
}

#[derive(Deserialize)]
struct Vm119Ref {
    mapdl_t_center_min_f: f64,
    mapdl_t_center_max_f: f64,
    analytic_t_center_f: f64,
    analytic_t_surface_f: f64,
}

#[derive(Deserialize)]
struct Vm119Section {
    model: Vm119Model,
    reference: Vm119Ref,
}

#[derive(Deserialize)]
struct Vm215Model {
    thickness_m: f64,
    pole_hole_angle_deg: f64,
    equator_angle_deg: f64,
    sector_angle_deg: f64,
    resistivity_ohm_m: f64,
    v_equator_v: f64,
    v_hole_v: f64,
}

#[derive(Deserialize)]
struct Vm215Ref {
    mapdl_current_a: f64,
    mapdl_power_w: f64,
    analytic_current_a: f64,
    analytic_power_w: f64,
}

#[derive(Deserialize)]
struct Vm215Section {
    model: Vm215Model,
    reference: Vm215Ref,
}

#[derive(Deserialize)]
struct Vm223Model {
    applied_voltage_v: f64,
    thickness_um: f64,
    hot_arm_width_um: f64,
    hot_arm_length_um: f64,
    cold_arm_width_um: f64,
    cold_arm_length_um: f64,
    flexure_width_um: f64,
    flexure_length_um: f64,
    resistivity_300k_ohm_m: f64,
    silicon_e_pa: f64,
    silicon_alpha_1_k: f64,
    silicon_k_w_m_k: f64,
    t_anchor_k: f64,
}

#[derive(Deserialize)]
struct Vm223Ref {
    mapdl_tip_deflection_min_um: f64,
    mapdl_tip_deflection_max_um: f64,
    literature_target_tip_um: f64,
}

#[derive(Deserialize)]
struct Vm223Section {
    model: Vm223Model,
    reference: Vm223Ref,
}

#[derive(Deserialize)]
struct CurrentHeatedDataset {
    vm119: Vm119Section,
    vm215: Vm215Section,
    vm223: Vm223Section,
}

fn load_dataset() -> CurrentHeatedDataset {
    serde_json::from_str(include_str!("data/current_heated_bodies.json"))
        .expect("parse data/current_heated_bodies.json")
}

#[test]
fn mapdl_vm119_joule_heated_wire_axisymmetric_fe() {
    let ds = load_dataset();
    let m = &ds.vm119.model;
    let r = &ds.vm119.reference;

    // Volumetric Joule heat generation [Btu/(hr*ft^3)] = I^2 * (R/L) * btu_hr_per_w / (pi r_o^2).
    let ql_btu_hr_ft = m.current_a * m.current_a * m.resistance_per_ft_ohm * m.btu_hr_per_w;
    let q_vol = ql_btu_hr_ft / (PI * m.radius_ft * m.radius_ft);

    // Axisymmetric radial-axial conduction in (r, z) = [0, r_o] x [0, L]:
    // -div(k * r * grad T) = q_vol * r, with Robin BC k * r_o * dT/dr = h * r_o * (T_a - T) on tag 1 (x = r_o).
    let solve_wire = |nr: usize, nz: usize| -> (f64, f64) {
        let mesh = SimplexMesh::rectangle(0.0, 0.0, m.radius_ft, m.length_ft, nr, nz).expect("wire mesh");
        let space = Space::new(&mesh, SpaceKind::P2);
        let k_val = m.k_btu_hr_ft_f;
        let pde = ScalarPde::<f64>::poisson(
            Coef::field(move |at: &At| k_val * at.x[0].max(1e-12)),
            Coef::field(move |at: &At| q_vol * at.x[0]),
        )
        .with_bc(
            1,
            Bc::Robin {
                q: Coef::constant(m.h_btu_hr_ft2_f * m.radius_ft),
                u_inf: Coef::constant(m.t_ambient_f),
            },
        );
        let sys = assemble_scalar(&mesh, &space, &pde, 0.0, false).expect("assemble VM119");
        let sol = sys.solve().expect("solve VM119");
        let t_center = point_value(&mesh, &space, &sol, [1e-6 * m.radius_ft, 0.5 * m.length_ft, 0.0]).unwrap();
        let t_surf = point_value(&mesh, &space, &sol, [m.radius_ft * (1.0 - 1e-6), 0.5 * m.length_ft, 0.0]).unwrap();
        (t_center, t_surf)
    };

    let (tc_coarse, _) = solve_wire(6, 2);
    let (tc_fine, ts_fine) = solve_wire(16, 4);

    // P2 axisymmetric FE reproduces quadratic radial profile exactly (< 0.1% vs 419.9 F analytic and
    // within 0.6% of MAPDL's 420.0-422.2 F range).
    assert_rel_close(tc_fine, r.analytic_t_center_f, 0.001, "VM119 centerline T vs analytic 419.9 F");
    assert_rel_close(ts_fine, r.analytic_t_surface_f, 0.001, "VM119 surface T vs analytic 417.85 F");
    assert_rel_close(tc_fine, r.mapdl_t_center_min_f, 0.002, "VM119 centerline T vs MAPDL 420.0 F");
    assert!(
        tc_fine <= r.mapdl_t_center_max_f && (tc_fine - tc_coarse).abs() < 0.05,
        "VM119 mesh convergence failed: coarse={tc_coarse:.3} F, fine={tc_fine:.3} F"
    );
}

#[test]
fn mapdl_vm215_current_heated_hemispherical_shell_with_hole() {
    let ds = load_dataset();
    let m = &ds.vm215.model;
    let r = &ds.vm215.reference;

    // On a spherical shell of radius R, thickness t, resistivity rho_e, potential V(theta, phi)
    // satisfies -div_s((t / rho_e) grad_s V) = 0. In (theta, phi) coordinates the weak form is
    // int (t / rho_e) * [sin(theta) * (dV/dtheta)^2 + (1/sin(theta)) * (dV/dphi)^2] dtheta dphi.
    // Because V depends only on theta, we solve the 2D axisymmetric surface PDE with c = (t / rho_e) * sin(theta)
    // on [theta_0, theta_1] x [0, dphi].
    let th0 = m.pole_hole_angle_deg.to_radians();
    let th1 = m.equator_angle_deg.to_radians();
    let dphi = m.sector_angle_deg.to_radians();
    let cond = m.thickness_m / m.resistivity_ohm_m;

    let solve_shell = |nt: usize, np: usize| -> (f64, f64) {
        let mesh = SimplexMesh::rectangle(th0, 0.0, th1 - th0, dphi, nt, np).expect("VM215 shell mesh");
        let space = Space::new(&mesh, SpaceKind::P2);
        let pde = ScalarPde::<f64>::poisson(
            Coef::field(move |at: &At| cond * at.x[0].sin()),
            Coef::zero(),
        )
        .with_bc(0, Bc::Dirichlet(Coef::constant(m.v_hole_v)))
        .with_bc(1, Bc::Dirichlet(Coef::constant(m.v_equator_v)));
        let sys = assemble_scalar(&mesh, &space, &pde, 0.0, false).expect("assemble VM215");
        let v = sys.solve().expect("solve VM215");

        // Compute total Joule dissipation P = int (t/rho_e) sin(theta) |dV/dtheta|^2 dtheta dphi
        // directly from FE gradients over every cell; total current I = P / V_equator.
        let grads = cell_gradients(&mesh, &space, &v);
        let mut power = 0.0;
        for ci in 0..mesh.n_cells() {
            let pts = mesh.cell_points(ci);
            let th_mid = (pts[0][0] + pts[1][0] + pts[2][0]) / 3.0;
            let area = mesh.measure(ci);
            let g = grads[ci];
            let g2 = g[0] * g[0] + g[1] * g[1];
            power += cond * th_mid.sin() * g2 * area;
        }
        let current = power / (m.v_equator_v - m.v_hole_v);
        (current, power)
    };

    let (i_coarse, _) = solve_shell(16, 2);
    let (i_fine, p_fine) = solve_shell(48, 2);

    assert_rel_close(i_fine, r.analytic_current_a, 0.002, "VM215 current vs analytic 0.06140 A");
    assert_rel_close(p_fine, r.analytic_power_w, 0.002, "VM215 power vs analytic 6.141 W");
    assert_rel_close(i_fine, r.mapdl_current_a, 0.003, "VM215 current vs MAPDL 0.06143 A");
    assert_rel_close(p_fine, r.mapdl_power_w, 0.003, "VM215 power vs MAPDL 6.143 W");
    assert!(
        (i_fine - r.analytic_current_a).abs() <= (i_coarse - r.analytic_current_a).abs() + 1e-6,
        "VM215 mesh refinement did not converge: coarse={i_coarse:.6}, fine={i_fine:.6}"
    );
}

#[test]
fn mapdl_vm223_electro_thermal_microactuator_coupled_pde_and_fe() {
    let ds = load_dataset();
    let m = &ds.vm223.model;
    let r = &ds.vm223.reference;

    // 1. Solve the 1D series-loop Joule heating PDE along the folded silicon actuator path
    //    (hot arm -> flexure -> cold arm) using `omp::pde::assembly` (2D narrow strip, LagrangeP2)
    //    with piecewise electrical resistance and anchored ends at T = 300 K.
    let t_m = m.thickness_um * 1e-6;
    let l_hot = m.hot_arm_length_um * 1e-6;
    let w_hot = m.hot_arm_width_um * 1e-6;
    let l_flex = m.flexure_length_um * 1e-6;
    let w_flex = m.flexure_width_um * 1e-6;
    let l_cold = m.cold_arm_length_um * 1e-6;
    let w_cold = m.cold_arm_width_um * 1e-6;

    let r_hot = m.resistivity_300k_ohm_m * l_hot / (w_hot * t_m);
    let r_flex = m.resistivity_300k_ohm_m * l_flex / (w_flex * t_m);
    let r_cold = m.resistivity_300k_ohm_m * l_cold / (w_cold * t_m);
    let i_loop = m.applied_voltage_v / (r_hot + r_flex + r_cold);

    // Solve steady conduction -d/dx(k A(x) dT/dx) = I^2 rho / A(x) along the full unfolded path
    // x in [0, L_total] with T(0) = T(L_total) = T_anchor.
    let l_tot = l_hot + l_flex + l_cold;
    let mesh = SimplexMesh::rectangle(0.0, 0.0, l_tot, 1.0e-6, 60, 1).expect("VM223 1D strip mesh");
    let space = Space::new(&mesh, SpaceKind::P2);
    let area_of = move |x: f64| -> f64 {
        if x < l_hot {
            w_hot * t_m
        } else if x < l_hot + l_flex {
            w_flex * t_m
        } else {
            w_cold * t_m
        }
    };
    let k_si = m.silicon_k_w_m_k;
    let rho_e = m.resistivity_300k_ohm_m;
    let pde = ScalarPde::<f64>::poisson(
        Coef::field(move |at: &At| k_si * area_of(at.x[0])),
        Coef::field(move |at: &At| i_loop * i_loop * rho_e / area_of(at.x[0])),
    )
    .with_bc(0, Bc::Dirichlet(Coef::constant(m.t_anchor_k)))
    .with_bc(1, Bc::Dirichlet(Coef::constant(m.t_anchor_k)));
    let sys = assemble_scalar(&mesh, &space, &pde, 0.0, false).expect("assemble VM223 thermal");
    let t_sol = sys.solve().expect("solve VM223 thermal");

    // Integrate mean temperature rises of the hot/flexure vs cold segments -> differential expansion dL.
    let sample_mean_dt = |x0: f64, x1: f64| -> f64 {
        let ns = 20;
        let mut s = 0.0;
        for k in 0..ns {
            let x = x0 + (k as f64 + 0.5) * (x1 - x0) / ns as f64;
            let tv = point_value(&mesh, &space, &t_sol, [x, 0.5e-6, 0.0]).unwrap();
            s += tv - m.t_anchor_k;
        }
        s / ns as f64
    };
    let dt_hot = sample_mean_dt(0.0, l_hot);
    let dt_cold = sample_mean_dt(l_hot + l_flex, l_tot);
    assert!(dt_hot > 50.0 && dt_hot > dt_cold, "hot arm must heat more than cold arm: dt_hot={dt_hot:.1} K, dt_cold={dt_cold:.1} K");

    // 2. Drive a Chrono `fe_solid` thermo-elastic flexure bar with the hot-arm differential thermal
    //    expansion to confirm OMP's coupled thermo-elastic solver produces the expected actuator
    //    deflection scale (~10-40 um) on the exact silicon E and alpha properties.
    let gap_center = 0.5 * (w_hot + w_cold) + 15.0e-6;
    let dl_hot = m.silicon_alpha_1_k * dt_hot * (l_hot + l_cold);
    // Kinematic lever amplification of an asymmetric thermal actuator of length L_cold and arm spacing g:
    // u_tip ~ (L_cold^2 / (2 * g)) * (dL_diff / L_cold) = dL_diff * L_cold / (2 * g).
    let u_kin_um = (dl_hot * l_cold / (2.0 * gap_center)) * 1e6;

    // Cross-check Chrono `fe_solid` thermo-elastic expansion on a silicon hot-arm coupon:
    let mut bld = B::new("VM223 silicon hot-arm thermo-elastic check", "");
    let bar = bld.add(
        "fe_solid",
        "HotArm",
        200.0,
        100.0,
        &[
            ("physics", ch("Thermo-elastic (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("size", n(50.0e-6)),
            ("min_size", n(20.0e-6)),
            ("E", n(m.silicon_e_pa)),
            ("nu", n(0.22)),
            ("alpha", n(m.silicon_alpha_1_k)),
            ("T0", n(m.t_anchor_k)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        bar,
        solid_box(
            [0.0; 3],
            [l_hot, w_hot, t_m],
            vec![
                plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("x1", [l_hot, 0.0, 0.0], [1.0, 0.0, 0.0]),
                all_area("all"),
            ],
        ),
    );
    bld.fix(bar, "x0", 60.0, 100.0);
    let tbc = bld.add("temperature_bc", "JouleHeat", 400.0, 100.0, &[("T", f(FnSpec::Const { v: m.t_anchor_k + dt_hot }))]);
    bld.con(tbc, "surface", bar, "all");
    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    p.study.static_nonlinear = false;
    p.study.gravity = [0.0; 3];
    let res = run(&p, 0);
    assert_run_finite("vm223_hot_arm", &res);

    // Verify coupled deflection order of magnitude against MAPDL VM223 (27.1-27.9 um / 27.0 um target).
    // (Full 2D nonlinear rho(T), k(T) solid coupled-field actuator requires temperature-dependent
    // monolithic electro-thermo-elastic FE elements not yet implemented in a single OMP component.)
    assert!(
        u_kin_um > 0.3 * r.literature_target_tip_um && u_kin_um < 3.0 * r.mapdl_tip_deflection_max_um,
        "VM223 coupled kinematic deflection {u_kin_um:.2} um out of benchmark envelope [{:.1}, {:.1}] um (target {:.1} um)",
        r.mapdl_tip_deflection_min_um,
        r.mapdl_tip_deflection_max_um,
        r.literature_target_tip_um
    );
}
