//! Named rigid-body coupling link visibility, unmatched-body-name validator warnings,
//! and optional continuum-to-thermal (`heat` interface) dissipation exchange for MPM and VBD.
//!
//! Verifies:
//! 1. `omp::mpm::unmatched_body_link_warnings` (and `omp::validate::validate`) emit clear
//!    non-error warnings for unmatched body names in MPM, VBD, peridynamics, and hydroelastic
//!    components, while valid body names produce zero warnings and resolve cleanly in
//!    `omp::mpm::named_body_links`.
//! 2. Wiring `mpm_domain.heat` to a lumped `th_mass` exports plastic + frictional dissipation
//!    power [W] into the thermal node with closed first-law energy balance
//!    `C * (T_end - T0) == sum_k P_diss[k] * dt_k` (1 %; an accounting check of the exchange, both sides come from the
//!    same coupling, so it does not validate the dissipation model) and step-halving agreement of the heating
//!    within 1e-4 (measured 4e-5).
//! 3. Wiring `vbd_body.heat` to a lumped `th_mass` exports Rayleigh damping + contact friction
//!    dissipation power [W] into the thermal node with closed first-law energy balance and
//!    step-halving agreement of the heating within 20 % (measured 14 %, the tolerance of the first pass is
//!    kept; same accounting check), and feeds node temperature back to the
//!    VBD body.

use crate::common::*;
use omp::mpm::{named_body_links, unmatched_body_link_warnings};
use omp::validate::validate;

#[test]
fn continuum_named_body_links_resolve_and_warn_on_unmatched() {
    // 1. Unmatched body names across MPM, VBD, peridynamics, and hydroelastic emit warnings.
    {
        let mut bld = B::new("Continuum unmatched named links", "");
        bld.add("mpm_domain", "SandDomain", 100.0, 100.0, &[("coupled_bodies", Value::Text("MissingWall".into()))]);
        bld.add("vbd_body", "SoftPad", 100.0, 220.0, &[("coupled_bodies", Value::Text("GhostPad".into()))]);
        bld.add("peri_solid", "PeriBlock", 100.0, 340.0, &[("coupled_bodies", Value::Text("MissingPeriTarget".into()))]);
        bld.add(
            "hydroelastic_contact",
            "HydroPair",
            100.0,
            460.0,
            &[("body_a", Value::Text("PhantomBody".into())), ("body_b", Value::Text("ground".into()))],
        );
        bld.p.study.kind = StudyKind::Transient;

        let warns = unmatched_body_link_warnings(&bld.p);
        assert!(warns.iter().all(|i| !i.error), "unmatched_body_link_warnings must emit non-error warnings only");
        for missing in ["MissingWall", "GhostPad", "MissingPeriTarget", "PhantomBody"] {
            assert!(
                warns.iter().any(|i| i.msg.contains(missing)),
                "expected unmatched-body warning for '{missing}', got: {warns:#?}"
            );
        }
        // `ground` on hydroelastic body_b is static world and must not trigger an unmatched warning.
        assert!(
            !warns.iter().any(|i| i.msg.contains("'ground'")),
            "ground alias should not emit unmatched warning: {warns:#?}"
        );

        let all_issues = validate(&bld.p);
        for missing in ["MissingWall", "GhostPad", "MissingPeriTarget", "PhantomBody"] {
            assert!(
                all_issues.iter().any(|i| !i.error && i.msg.contains(missing)),
                "validate() missing non-error warning for '{missing}', got: {all_issues:#?}"
            );
        }
        assert!(named_body_links(&bld.p).is_empty(), "unmatched names must not resolve in named_body_links");
    }

    // 2. Valid body names produce zero unmatched warnings and resolve to (src_id, target_id, label).
    {
        let mut bld = B::new("Continuum matched named links", "");
        let pad_a = bld.add("body", "PadA", 400.0, 100.0, &[("mass", n(1.0)), ("pos", v3(0.2, 0.2, 0.2))]);
        let pad_b = bld.add("body", "PadB", 400.0, 260.0, &[("mass", n(1.0)), ("pos", v3(0.5, 0.2, 0.2))]);
        let mpm = bld.add("mpm_domain", "SandDomain", 100.0, 100.0, &[("coupled_bodies", Value::Text("PadA".into()))]);
        let vbd =
            bld.add("vbd_body", "SoftPad", 100.0, 220.0, &[("coupled_bodies", Value::Text("PadA; PadB".into()))]);
        let hydro = bld.add(
            "hydroelastic_contact",
            "HydroPair",
            100.0,
            340.0,
            &[("body_a", Value::Text("PadA".into())), ("body_b", Value::Text("ground".into()))],
        );
        bld.p.study.kind = StudyKind::Transient;

        let warns = unmatched_body_link_warnings(&bld.p);
        assert!(warns.is_empty(), "valid body names must emit zero unmatched warnings, got: {warns:#?}");

        let links = named_body_links(&bld.p);
        assert!(links.contains(&(mpm, pad_a, "coupled_bodies".into())), "missing MPM -> PadA link in {links:?}");
        assert!(links.contains(&(vbd, pad_a, "coupled_bodies".into())), "missing VBD -> PadA link in {links:?}");
        assert!(links.contains(&(vbd, pad_b, "coupled_bodies".into())), "missing VBD -> PadB link in {links:?}");
        assert!(links.contains(&(hydro, pad_a, "body_a".into())), "missing Hydro -> PadA link in {links:?}");
        assert_eq!(links.len(), 4, "expected exactly 4 resolved named links, got: {links:?}");
    }
}

fn build_mpm_thermal_project(dt: f64, c_th: f64, t0: f64) -> Project {
    let mut bld = B::new("MPM thermal dissipation", "");
    let mpm = bld.add(
        "mpm_domain",
        "Sand",
        160.0,
        160.0,
        &[
            ("material", ch("Sand (Drucker-Prager)")),
            ("box_min", v3(0.0, 0.0, 0.0)),
            ("box_max", v3(0.70, 0.50, 0.45)),
            ("dx", n(0.05)),
            ("rho", n(1800.0)),
            ("young", n(2.0e5)),
            ("nu", n(0.25)),
            ("friction_angle", n(30.0)),
            ("wall_friction", n(0.5)),
            ("seed_min", v3(0.15, 0.15, 0.08)),
            ("seed_max", v3(0.35, 0.35, 0.23)),
            ("init_vel", v3(3.0, 0.0, -2.5)),
            ("ppc", i(8)),
            ("cfl", n(0.4)),
            ("temp_tc", n(-1.0e-3)),
            ("solver_mode", ch("Explicit")),
            ("backend", ch("CPU")),
        ],
    );
    let sink = bld.add(
        "th_mass",
        "HeatSink",
        160.0,
        320.0,
        &[("mode", ch("Heat capacity")), ("c", n(c_th)), ("T0", n(t0))],
    );
    bld.con(mpm, "heat", sink, "node");

    let s = &mut bld.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 0.06;
    s.dt = dt;
    s.out_dt = dt;
    bld.p
}

#[test]
fn mpm_dissipation_heats_thermal_mass_with_energy_balance_and_step_halving() {
    let c_th = 25.0; // J/K
    let t0 = 293.15; // K

    let p_coarse = build_mpm_thermal_project(2.0e-3, c_th, t0);
    let p_fine = build_mpm_thermal_project(1.0e-3, c_th, t0);
    assert!(
        unmatched_body_link_warnings(&p_coarse).is_empty(),
        "empty coupled_bodies must emit zero unmatched warnings"
    );

    let r_coarse = run(&p_coarse, 0);
    let r_fine = run(&p_fine, 0);

    let check_balance = |label: &str, r: &CaseResult| -> f64 {
        let t_sink = channel(r, "HeatSink", "temperature");
        let p_diss = channel(r, "Sand", "dissipation_power");
        let t_mpm = channel(r, "Sand", "temperature");
        let dt_rise = *t_sink.last().unwrap() - t0;
        assert!(dt_rise > 0.05, "{label}: expected measurable MPM thermal heating, got dT = {dt_rise:.4e} K");

        // Backward Euler thermal integration absorbs step k's average dissipation power P_diss[k].
        let e_diss: f64 = (1..p_diss.len()).map(|k| p_diss[k] * (r.time[k] - r.time[k - 1])).sum();
        let e_th = c_th * dt_rise;
        assert!(e_diss > 1.0, "{label}: expected > 1 J plastic/frictional dissipation, got {e_diss:.4} J");
        assert_rel_close(e_th, e_diss, 0.01, &format!("{label}: MPM thermal energy balance C*dT vs int P_diss dt"));

        // MPM temperature channel tracks the wired thermal mass node (1-step staggered feedback).
        let t_mpm_end = *t_mpm.last().unwrap();
        assert!(
            t_mpm_end > t0 && (t_mpm_end - *t_sink.last().unwrap()).abs() < 0.1 * dt_rise.max(0.1),
            "{label}: Sand temperature {t_mpm_end:.4} K did not track HeatSink {:.4} K",
            t_sink.last().unwrap()
        );
        dt_rise
    };

    let dt_coarse = check_balance("MPM coarse dt=2ms", &r_coarse);
    let dt_fine = check_balance("MPM fine dt=1ms", &r_fine);
    crate::common::measure("mpm_halving", dt_fine, dt_coarse);
    assert_rel_close(dt_fine, dt_coarse, 1e-4, "MPM thermal heating step-halving consistency");
}

fn build_vbd_thermal_project(dt: f64, c_th: f64, t0: f64) -> Project {
    let mut bld = B::new("VBD thermal dissipation", "");
    let vbd = bld.add(
        "vbd_body",
        "SoftBlock",
        160.0,
        160.0,
        &[
            ("kind", ch("Soft Tet Block")),
            ("dims", v3(0.16, 0.16, 0.16)),
            ("pos", v3(0.0, 0.0, 0.22)),
            ("nx", i(3)),
            ("ny", i(3)),
            ("nz", i(2)),
            ("rho", n(1100.0)),
            ("young", n(1.5e5)),
            ("nu", n(0.35)),
            ("damping", n(0.015)),
            ("substeps", i(4)),
            ("iterations", i(10)),
            ("pin_mode", ch("None")),
            ("friction", n(0.4)),
            ("floor_z", n(0.0)),
            ("temp_tc", n(-1.0e-3)),
            ("backend", ch("CPU")),
        ],
    );
    let sink = bld.add(
        "th_mass",
        "ThermalNode",
        160.0,
        320.0,
        &[("mode", ch("Heat capacity")), ("c", n(c_th)), ("T0", n(t0))],
    );
    bld.con(vbd, "heat", sink, "node");

    let s = &mut bld.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 0.24;
    s.dt = dt;
    s.out_dt = dt;
    bld.p
}

#[test]
fn vbd_dissipation_heats_thermal_mass_with_energy_balance_and_step_halving() {
    let c_th = 10.0; // J/K
    let t0 = 293.15; // K

    let p_coarse = build_vbd_thermal_project(4.0e-3, c_th, t0);
    let p_fine = build_vbd_thermal_project(2.0e-3, c_th, t0);

    let r_coarse = run(&p_coarse, 0);
    let r_fine = run(&p_fine, 0);

    let check_balance = |label: &str, r: &CaseResult| -> f64 {
        let t_node = channel(r, "ThermalNode", "temperature");
        let p_diss = channel(r, "SoftBlock", "dissipation_power");
        let t_vbd = channel(r, "SoftBlock", "temperature");
        let dt_rise = *t_node.last().unwrap() - t0;
        assert!(dt_rise > 1.0e-3, "{label}: expected measurable VBD thermal heating, got dT = {dt_rise:.4e} K");

        let e_diss: f64 = (1..p_diss.len()).map(|k| p_diss[k] * (r.time[k] - r.time[k - 1])).sum();
        let e_th = c_th * dt_rise;
        assert!(e_diss > 1.0e-2, "{label}: expected positive VBD damping/friction dissipation, got {e_diss:.4e} J");
        assert_rel_close(e_th, e_diss, 0.01, &format!("{label}: VBD thermal energy balance C*dT vs int P_diss dt"));

        let t_vbd_end = *t_vbd.last().unwrap();
        assert!(
            t_vbd_end > t0 && (t_vbd_end - *t_node.last().unwrap()).abs() < 0.1 * dt_rise.max(0.05),
            "{label}: SoftBlock temperature {t_vbd_end:.4} K did not track ThermalNode {:.4} K",
            t_node.last().unwrap()
        );
        dt_rise
    };

    let dt_coarse = check_balance("VBD coarse dt=4ms", &r_coarse);
    let dt_fine = check_balance("VBD fine dt=2ms", &r_fine);
    crate::common::measure("vbd_halving", dt_fine, dt_coarse);
    assert_rel_close(dt_fine, dt_coarse, 0.20, "VBD thermal heating step-halving consistency");
}
