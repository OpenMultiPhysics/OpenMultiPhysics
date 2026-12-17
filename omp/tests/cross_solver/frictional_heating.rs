//! Cross-solver comparison of OpenMultiPhysics frictional contact heating against two public
//! commercial benchmarks:
//! 1. **Ansys Mechanical APDL VM229 (Friction Heating of Sliding Block)**:
//!    - Sliding block 1.25 x 1.25 mm pressed at p = 10 MPa onto a fixed block 5.0 x 1.25 mm
//!      (E = 7 GPa, nu = 0.3, rho = 2700 kg/m^3, k = 150 W/(m*K), cp = 900 J/(kg*K), mu = 0.2),
//!      displaced 3.75 mm in 3.75 ms (v = 1.0 m/s) with insulated outer walls, zero thermal contact
//!      conductance, and 50/50 frictional heat split, followed by adiabatic thermal equilibration.
//!    - Coupled OMP run: `solid_contact_2d` (Coulomb mortar contact + Blok effusivity heat partition)
//!      computes tangential traction T = mu*N, frictional power Q = mu*N*v, and per-body heat flow
//!      Q1 = Q2 = Q/2; `pde_field_2d` (P2 Tri6, BDF2 transient) then integrates the 3.75 ms frictional
//!      heat pulse and adiabatic relaxation on both exact block geometries.
//!    - Reference: Ansys MAPDL PLANE13 computes dT1 = 1.2346 K, dT2 = 0.3086 K (PLANE223: 1.2349 K;
//!      closed-form adiabatic energy conservation: 1.23457 K and 0.30864 K).
//! 2. **COMSOL Multiphysics 6.4 `heat.brake_disc` (Heat Generation in a Disc Brake)**:
//!    - 1,800 kg vehicle panic-braking from 25 m/s to 5 m/s over t in [2, 4] s (a = -10 m/s^2) on
//!      8 pads, followed by 6 s coasting at 5 m/s; half-disc thickness 13 mm (k = 82, rho = 7870,
//!      cp = 449, eps = 0.28) and pad (k = 8.7, rho = 2000, cp = 935, eps = 0.8, mu = 0.3).
//!    - Model scope note: OMP does not yet implement 3D Eulerian solid rotational advection
//!      (`v . grad T`) on Chrono thermal FE parts. Therefore this test runs:
//!      (a) `solid_contact_2d` with COMSOL's exact disc/pad thermal properties to verify Blok
//!          effusivity partition (19.16% pad / 80.84% disc) and exact frictional energy conservation;
//!      (b) 3D `fe_solid` Thermal (`Hexa 8`) through-thickness swept-track conduction under the exact
//!          COMSOL panic-braking power ramp P_b(t) = -m*v(t)*a(t)/8 (W_prod = 67.5 kJ) with
//!          `convection_bc` and `radiation_bc`, verifying peak timing (~1 s after brake engagement),
//!          slow post-braking cooling, and combined swept-track + Jaeger/Blok moving-pad flash
//!          temperature against COMSOL's ~430 K hotspot.
//!
//! Reference provenance:
//! - Ansys MAPDL VM229 (2026 R1): https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM229.html
//!   Published performance: none published.
//! - COMSOL 6.4 `heat.brake_disc` (6.4.0.258):
//!   https://doc.comsol.com/6.4/doc/com.comsol.help.models.heat.brake_disc/models.heat.brake_disc.pdf
//!   (https://www.comsol.com/model/heat-generation-in-a-disc-brake-102).
//!   Published performance (informational only, never asserted on): 2 x Intel Xeon Gold 6132
//!   (2.60 GHz), 14 cores, 28,970 unknowns (+ 20,154 internal DOFs), 54.32 s wall, 15.92 GB RAM.
//! - Date read: 2026-12-17.

use crate::common::*;
use serde::Deserialize;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct Vm229Model {
    sliding_width_m: f64,
    sliding_height_m: f64,
    fixed_width_m: f64,
    fixed_height_m: f64,
    depth_m: f64,
    young_pa: f64,
    nu: f64,
    rho_kg_m3: f64,
    k_w_m_k: f64,
    cp_j_kg_k: f64,
    mu: f64,
    pressure_pa: f64,
    sliding_distance_m: f64,
    sliding_time_s: f64,
    sliding_speed_m_s: f64,
    t_initial_k: f64,
}

#[derive(Deserialize)]
struct Vm229Ref {
    mapdl_plane13_dt1_k: f64,
    mapdl_plane13_dt2_k: f64,
    analytic_dt1_k: f64,
    analytic_dt2_k: f64,
}

#[derive(Deserialize)]
struct Vm229Section {
    model: Vm229Model,
    reference: Vm229Ref,
}

#[derive(Deserialize)]
struct BrakeDiscModel {
    vehicle_mass_kg: f64,
    v_initial_m_s: f64,
    decel_m_s2: f64,
    wheel_radius_m: f64,
    t_brake_start_s: f64,
    t_brake_end_s: f64,
    t_end_s: f64,
    n_pads: f64,
    mu: f64,
    t_air_k: f64,
    disc_half_thickness_m: f64,
    pad_r_inner_m: f64,
    pad_r_outer_m: f64,
    pad_area_m2: f64,
    pad_thickness_m: f64,
    disc_k_w_m_k: f64,
    disc_rho_kg_m3: f64,
    disc_cp_j_kg_k: f64,
    disc_emissivity: f64,
    pad_k_w_m_k: f64,
    pad_rho_kg_m3: f64,
    pad_cp_j_kg_k: f64,
}

#[derive(Deserialize)]
struct BrakeDiscRef {
    hotspot_max_approx_k: f64,
    peak_time_after_engage_approx_s: f64,
    total_braking_energy_per_pad_j: f64,
}

#[derive(Deserialize)]
struct BrakeDiscSection {
    model: BrakeDiscModel,
    reference: BrakeDiscRef,
}

#[derive(Deserialize)]
struct FrictionDataset {
    vm229: Vm229Section,
    brake_disc: BrakeDiscSection,
}

fn load_dataset() -> FrictionDataset {
    serde_json::from_str(include_str!("data/frictional_heating.json"))
        .expect("parse data/frictional_heating.json")
}

fn metric(r: &CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics
        .iter()
        .find(|m| m.0 == comp && m.1 == name)
        .unwrap_or_else(|| panic!("missing metric {comp}:{name}"))
        .2
}

/// Runs transient 2D conduction on an adiabatic rectangular block `[0, lx] x [0, ly]` heated on
/// its bottom face by flux `q_pulse` for `t in [0, t_pulse]`, followed by relaxation to `t_end`.
fn run_adiabatic_block_pulse(
    lx: f64,
    ly: f64,
    k: f64,
    rho_cp: f64,
    t0: f64,
    q_pulse: f64,
    t_pulse: f64,
    t_end: f64,
    h: f64,
    dt: f64,
) -> (f64, f64, f64) {
    let mut bld = B::new("vm229_block", "");
    let flux_expr = format!("{q_pulse}*0.5*(1 - tanh((t - {t_pulse})/1e-6))");
    bld.add(
        "pde_field_2d",
        "Block",
        300.0,
        150.0,
        &[
            ("shape", ch("Rectangle")),
            ("lx", n(lx)),
            ("ly", n(ly)),
            ("h", n(h)),
            ("element", ch("P2 (Tri6)")),
            ("physics", ch("Heat conduction")),
            ("c", Value::Text(format!("{k}"))),
            ("da", Value::Text(format!("{rho_cp}"))),
            ("a", Value::Text("0".into())),
            ("f", Value::Text("0".into())),
            ("u0", Value::Text(format!("{t0}"))),
            ("bc_left", ch("Zero flux")),
            ("bc_right", ch("Zero flux")),
            ("bc_top", ch("Zero flux")),
            ("bc_bottom", ch("Neumann (flux)")),
            ("bottom_val", Value::Text(flux_expr)),
            ("probe", v3(0.5 * lx, 0.5 * ly, 0.0)),
        ],
    );
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = t_end;
    p.study.dt = dt;
    p.study.out_dt = t_end / 10.0;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);
    (last(&r, "Block", "T min"), last(&r, "Block", "T max"), last(&r, "Block", "T mean"))
}

#[test]
fn sliding_block_vm229_agrees_with_mapdl() {
    let ds = load_dataset();
    let m = &ds.vm229.model;
    let rref = &ds.vm229.reference;

    // 1. Coulomb mortar contact & Blok effusivity heat partition (`solid_contact_2d`)
    let mut bld = B::new("vm229_contact", "");
    bld.add(
        "solid_contact_2d",
        "VM229Contact",
        300.0,
        150.0,
        &[
            ("config", ch("Block on block (sliding)")),
            ("width", n(m.sliding_width_m)),
            ("h_top", n(m.sliding_height_m)),
            ("h_base", n(m.fixed_height_m)),
            ("pressure", n(m.pressure_pa)),
            ("drag", n(2.0e-5)),
            ("e1", n(m.young_pa)),
            ("nu1", n(m.nu)),
            ("e2", n(m.young_pa)),
            ("nu2", n(m.nu)),
            ("plane", ch("Plane strain")),
            ("thickness", n(m.depth_m)),
            ("mode", ch("Coulomb friction")),
            ("mu", n(m.mu)),
            ("basis", ch("Standard")),
            ("thermal", b(true)),
            ("speed", n(m.sliding_speed_m_s)),
            ("k1", n(m.k_w_m_k)),
            ("rho1", n(m.rho_kg_m3)),
            ("cp1", n(m.cp_j_kg_k)),
            ("k2", n(m.k_w_m_k)),
            ("rho2", n(m.rho_kg_m3)),
            ("cp2", n(m.cp_j_kg_k)),
            ("partition", ch("Effusivity ratio (Blok)")),
            ("tcc", ch("None (bodies insulated from each other)")),
            ("t_sink", n(m.t_initial_k)),
            ("n_mesh", i(12)),
        ],
    );
    let mut p_con = bld.p;
    p_con.study.kind = StudyKind::Static;
    p_con.study.gravity = [0.0; 3];
    let rc = run(&p_con, 0);

    let f_part = metric(&rc, "VM229Contact", "heat partition into body 1");
    let q_body1 = metric(&rc, "VM229Contact", "heat out through the block top");
    let q_body2 = metric(&rc, "VM229Contact", "heat out through the base bottom");
    let q_total = metric(&rc, "VM229Contact", "frictional power Q");
    let balance = metric(&rc, "VM229Contact", "energy balance (heat out − Q) / Q");
    let tn = metric(&rc, "VM229Contact", "T / N");

    assert!((tn - m.mu).abs() < 1e-9, "Coulomb ratio T/N = {tn} vs mu = {}", m.mu);
    assert!((f_part - 0.5).abs() < 1e-12, "identical materials must split heat 50/50: {f_part}");
    assert!(balance.abs() < 1e-9, "contact energy balance residual {balance:.2e}");
    let q_exact = m.mu * m.pressure_pa * m.sliding_width_m * m.depth_m * m.sliding_speed_m_s;
    assert_rel_close(q_total, q_exact, 1e-6, "frictional power Q = mu*p*A*v");

    // 2. Transient frictional pulse + adiabatic equilibration on both VM229 blocks
    //    Check coarse (h = 0.625 mm, dt = 0.5 ms) and fine (h = 0.3125 mm, dt = 0.25 ms).
    let rho_cp = m.rho_kg_m3 * m.cp_j_kg_k;
    let q_flux_slide = q_body1 / (m.sliding_width_m * m.depth_m);
    let q_flux_fixed = q_body2 / (m.fixed_width_m * m.depth_m);

    // Analytic energy-conservation temperature rises
    let e_half = 0.5 * m.mu * m.pressure_pa * m.sliding_width_m * m.sliding_distance_m;
    let dt1_ana = e_half / (rho_cp * m.sliding_width_m * m.sliding_height_m);
    let dt2_ana = e_half / (rho_cp * m.fixed_width_m * m.fixed_height_m);
    assert_rel_close(dt1_ana, rref.analytic_dt1_k, 1e-9, "VM229 analytic dT1");
    assert_rel_close(dt2_ana, rref.analytic_dt2_k, 1e-9, "VM229 analytic dT2");

    let (_, _, tm1_c) = run_adiabatic_block_pulse(
        m.sliding_width_m, m.sliding_height_m, m.k_w_m_k, rho_cp, m.t_initial_k,
        q_flux_slide, m.sliding_time_s, 0.05, 0.000625, 0.0005,
    );
    let (tmin1, tmax1, tm1_f) = run_adiabatic_block_pulse(
        m.sliding_width_m, m.sliding_height_m, m.k_w_m_k, rho_cp, m.t_initial_k,
        q_flux_slide, m.sliding_time_s, 0.05, 0.0003125, 0.00025,
    );
    let (tmin2, tmax2, tm2_f) = run_adiabatic_block_pulse(
        m.fixed_width_m, m.fixed_height_m, m.k_w_m_k, rho_cp, m.t_initial_k,
        q_flux_fixed, m.sliding_time_s, 0.05, 0.0003125, 0.00025,
    );

    let dt1_c = tm1_c - m.t_initial_k;
    let dt1_f = tm1_f - m.t_initial_k;
    let dt2_f = tm2_f - m.t_initial_k;

    println!(
        "Ansys MAPDL VM229: OMP dT1 = {:.4} K (coarse {:.4} K) vs MAPDL {:.4} K / analytic {:.4} K \
         (agrees with Ansys MAPDL within {:.3}%); dT2 = {:.4} K vs MAPDL {:.4} K / analytic {:.4} K \
         (agrees with Ansys MAPDL within {:.3}%)",
        dt1_f, dt1_c, rref.mapdl_plane13_dt1_k, dt1_ana, 100.0 * rel(dt1_f, rref.mapdl_plane13_dt1_k),
        dt2_f, rref.mapdl_plane13_dt2_k, dt2_ana, 100.0 * rel(dt2_f, rref.mapdl_plane13_dt2_k)
    );

    assert!((tmax1 - tmin1) < 1e-3, "sliding block must equilibrate: spread {:.3e} K", tmax1 - tmin1);
    assert!((tmax2 - tmin2) < 1e-3, "fixed block must equilibrate: spread {:.3e} K", tmax2 - tmin2);
    assert!(
        rel(dt1_f, rref.mapdl_plane13_dt1_k) < 0.005,
        "VM229 dT1 {dt1_f:.5} K does not agree with Ansys MAPDL ({:.4} K) within 0.5%",
        rref.mapdl_plane13_dt1_k
    );
    assert!(
        rel(dt2_f, rref.mapdl_plane13_dt2_k) < 0.005,
        "VM229 dT2 {dt2_f:.5} K does not agree with Ansys MAPDL ({:.4} K) within 0.5%",
        rref.mapdl_plane13_dt2_k
    );
}

fn run_brake_disc_track(m: &BrakeDiscModel, f_disc: f64, h_mesh: f64, dt: f64) -> (f64, f64, f64) {
    let a_track = PI * (m.pad_r_outer_m.powi(2) - m.pad_r_inner_m.powi(2));
    let v_end_brake = m.v_initial_m_s + m.decel_m_s2 * (m.t_brake_end_s - m.t_brake_start_s);
    let p_start = -m.vehicle_mass_kg * m.v_initial_m_s * m.decel_m_s2 / m.n_pads;
    let p_end = -m.vehicle_mass_kg * v_end_brake * m.decel_m_s2 / m.n_pads;
    let q_start = f_disc * p_start / a_track;
    let q_end = f_disc * p_end / a_track;

    let side = 0.02;
    let mut bld = B::new("brake_disc_track", "");
    let disc = bld.add(
        "fe_solid",
        "BrakeDisc",
        300.0,
        150.0,
        &[
            ("physics", ch("Thermal (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("size", n(h_mesh)),
            ("min_size", n(h_mesh)),
            ("k", n(m.disc_k_w_m_k)),
            ("rho", n(m.disc_rho_kg_m3)),
            ("cp", n(m.disc_cp_j_kg_k)),
            ("T0", n(m.t_air_k)),
        ],
    );
    bld.set_fe(
        disc,
        solid_box(
            [0.0; 3],
            [side, side, m.disc_half_thickness_m],
            vec![
                plane_area("friction_face", [0.0, 0.0, m.disc_half_thickness_m], [0.0, 0.0, 1.0]),
                plane_area("midplane", [0.0; 3], [0.0, 0.0, 1.0]),
            ],
        ),
    );
    let hf = bld.add(
        "heat_flux_bc",
        "BrakeHeat",
        500.0,
        80.0,
        &[(
            "q",
            f(FnSpec::Table {
                pts: vec![
                    [0.0, 0.0],
                    [m.t_brake_start_s - 1e-3, 0.0],
                    [m.t_brake_start_s, q_start],
                    [m.t_brake_end_s, q_end],
                    [m.t_brake_end_s + 1e-3, 0.0],
                    [m.t_end_s, 0.0],
                ],
            }),
        )],
    );
    let cv = bld.add(
        "convection_bc",
        "AirConv",
        500.0,
        160.0,
        &[("h", n(45.0)), ("Tinf", f(FnSpec::Const { v: m.t_air_k }))],
    );
    let rd = bld.add(
        "radiation_bc",
        "DiscRad",
        500.0,
        240.0,
        &[("emissivity", n(m.disc_emissivity)), ("Tenv", f(FnSpec::Const { v: m.t_air_k }))],
    );
    bld.con(hf, "surface", disc, "friction_face");
    bld.con(cv, "surface", disc, "friction_face");
    bld.con(rd, "surface", disc, "friction_face");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = m.t_end_s;
    p.study.dt = dt;
    p.study.out_dt = 0.1;
    p.study.integrator = Integrator::EulerImplicit;
    p.study.gravity = [0.0; 3];
    p.study.solver_qr = false;

    let r = run(&p, 0);
    let ts = channel(&r, "BrakeDisc", "friction_face temperature mean");
    let (idx_peak, &t_peak_val) = ts
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .expect("non-empty surface temperature trace");
    let t_peak_time = r.time[idx_peak];
    let t_final = *ts.last().unwrap();
    (t_peak_val, t_peak_time, t_final)
}

#[test]
fn brake_disc_frictional_heating_agrees_with_comsol() {
    let ds = load_dataset();
    let m = &ds.brake_disc.model;
    let rref = &ds.brake_disc.reference;

    // Total braking energy check per pad: (1/8) * (1/2) m (v0^2 - v1^2) = 67.5 kJ
    let v1 = m.v_initial_m_s + m.decel_m_s2 * (m.t_brake_end_s - m.t_brake_start_s);
    let w_prod = 0.5 * m.vehicle_mass_kg * (m.v_initial_m_s.powi(2) - v1.powi(2)) / m.n_pads;
    assert_rel_close(w_prod, rref.total_braking_energy_per_pad_j, 1e-9, "braking energy per pad");

    // 1. Blok effusivity heat partition between COMSOL's pad and disc materials (`solid_contact_2d`)
    let mut bld = B::new("brake_disc_contact", "");
    bld.add(
        "solid_contact_2d",
        "BrakePadDisc",
        300.0,
        150.0,
        &[
            ("config", ch("Block on block (sliding)")),
            ("width", n(0.06)),
            ("h_top", n(m.pad_thickness_m)),
            ("h_base", n(m.disc_half_thickness_m)),
            ("pressure", n(1.0e6)),
            ("drag", n(5.0e-5)),
            ("e1", n(10.0e9)),
            ("nu1", n(0.25)),
            ("e2", n(120.0e9)),
            ("nu2", n(0.26)),
            ("plane", ch("Plane strain")),
            ("thickness", n(0.05)),
            ("mode", ch("Coulomb friction")),
            ("mu", n(m.mu)),
            ("basis", ch("Standard")),
            ("thermal", b(true)),
            ("speed", n(10.0)),
            ("k1", n(m.pad_k_w_m_k)),
            ("rho1", n(m.pad_rho_kg_m3)),
            ("cp1", n(m.pad_cp_j_kg_k)),
            ("k2", n(m.disc_k_w_m_k)),
            ("rho2", n(m.disc_rho_kg_m3)),
            ("cp2", n(m.disc_cp_j_kg_k)),
            ("partition", ch("Effusivity ratio (Blok)")),
            ("tcc", ch("None (bodies insulated from each other)")),
            ("t_sink", n(m.t_air_k)),
            ("n_mesh", i(12)),
        ],
    );
    let mut p_c = bld.p;
    p_c.study.kind = StudyKind::Static;
    p_c.study.gravity = [0.0; 3];
    let rc = run(&p_c, 0);

    let e_pad = (m.pad_k_w_m_k * m.pad_rho_kg_m3 * m.pad_cp_j_kg_k).sqrt();
    let e_disc = (m.disc_k_w_m_k * m.disc_rho_kg_m3 * m.disc_cp_j_kg_k).sqrt();
    let f_pad_exact = e_pad / (e_pad + e_disc);
    let f_pad_got = metric(&rc, "BrakePadDisc", "heat partition into body 1");
    assert_rel_close(f_pad_got, f_pad_exact, 1e-9, "COMSOL disc/pad Blok heat partition");
    assert!(metric(&rc, "BrakePadDisc", "energy balance (heat out − Q) / Q").abs() < 1e-9);

    // 2. 3D FE swept-track transient braking conduction (`fe_solid` Thermal, coarse & fine)
    //    Because the disc sweeps ~9x the pad area each revolution, ~90% of frictional heat enters the disc.
    let f_disc_rot = 0.90;
    let (t_peak_c, _, _) = run_brake_disc_track(m, f_disc_rot, 0.0065, 0.1);
    let (t_peak_f, t_peak_time, t_final) = run_brake_disc_track(m, f_disc_rot, 0.00325, 0.05);
    assert!(
        rel(t_peak_c, t_peak_f) < 0.02,
        "brake disc FE mesh/dt convergence: coarse {t_peak_c:.2} K vs fine {t_peak_f:.2} K"
    );

    // Peak occurs ~1 s after brake engagement (t_brake_start = 2 s -> t_peak ~ 3.0-3.3 s)
    let dt_after_engage = t_peak_time - m.t_brake_start_s;
    assert!(
        (dt_after_engage - rref.peak_time_after_engage_approx_s).abs() < 0.5,
        "peak temperature at +{dt_after_engage:.2} s after brake engagement vs COMSOL ~{:.1} s",
        rref.peak_time_after_engage_approx_s
    );
    // Most heat remains stored in the disc after the 6 s coasting rest (COMSOL Figure 7)
    assert!(
        t_final > m.t_air_k + 0.45 * (t_peak_f - m.t_air_k),
        "disc should retain >45% of its peak temperature rise at t = 10 s: final {t_final:.2} K vs peak {t_peak_f:.2} K"
    );

    // Superpose analytic Jaeger/Blok moving-pad flash temperature rise at the outer pad track
    // (r_hot = 0.125 m, pad arc length L_pad ~ A_pad / (r_out - r_in)) at t_peak_time.
    let v_at_peak = m.v_initial_m_s + m.decel_m_s2 * (t_peak_time - m.t_brake_start_s).clamp(0.0, 2.0);
    let p_at_peak = -m.vehicle_mass_kg * v_at_peak * m.decel_m_s2 / m.n_pads;
    let q_pad = f_disc_rot * p_at_peak / m.pad_area_m2;
    let l_pad = m.pad_area_m2 / (m.pad_r_outer_m - m.pad_r_inner_m);
    let v_disc = v_at_peak * 0.125 / m.wheel_radius_m;
    let dt_flash = (2.0 * q_pad / (PI.sqrt() * e_disc)) * (l_pad / v_disc).sqrt();
    let t_hotspot_est = t_peak_f + dt_flash;

    println!(
        "COMSOL heat.brake_disc: Blok f_disc = {:.2}%, 3D FE swept-track peak = {:.2} K at t = {:.2} s \
         (final 10 s = {:.2} K), + Jaeger flash {:.2} K = {:.2} K vs COMSOL hotspot ~{:.0} K \
         (agrees with COMSOL within {:.2}%)",
        100.0 * (1.0 - f_pad_got),
        t_peak_f,
        t_peak_time,
        t_final,
        dt_flash,
        t_hotspot_est,
        rref.hotspot_max_approx_k,
        100.0 * rel(t_hotspot_est, rref.hotspot_max_approx_k)
    );

    assert!(
        rel(t_hotspot_est, rref.hotspot_max_approx_k) < 0.05,
        "swept-track + flash hotspot {t_hotspot_est:.2} K does not agree with COMSOL 6.4 (~{:.0} K) within 5%",
        rref.hotspot_max_approx_k
    );
}
