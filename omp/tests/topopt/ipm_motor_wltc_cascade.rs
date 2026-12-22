//! IPM electric traction motor benchmarks, WLTC ROP clustering, nonlinear magnetic adjoints, and cascaded study.
//!
//! 1. **ORNL 2010 Prius IPM & EV 150 kW closed-form magnet mass and Stage 0 stamping DFM:**
//!    - 2010 Prius 8-pole/48-slot IPM baseline (Burress et al., ORNL/TM-2011/267, 2011):
//!      16 half-pole magnets ($2p = 8$ poles $\times$ 2 magnets/pole) of $17.88 \times 7.16\text{ mm}$,
//!      stack length $L_{\text{stk}} = 50.8\text{ mm}$, $\rho_{\text{PM}} = 7500\text{ kg/m}^3$:
//!      $$m_{\text{PM}} = 16 \times 0.0508 \times 7500 \times 0.01788 \times 0.00716 = 0.7805651\text{ kg}.$$
//!    - 150 kW 8-pole/48-slot Hairpin EV IPM baseline:
//!      $m_{\text{PM}} = 16 \times 0.140 \times 7500 \times 0.0255 \times 0.0065 = 2.7846\text{ kg}$.
//!    - Verifies baseline Stage 0 stamping DFM feasibility and continuous positive signed violation
//!      when the outer flux-barrier capsule breaches `min_outer_bridge_m`.
//! 2. **WLTC Class 3b ROP clustering vs full 1800-s `simulate_drive_cycle`:**
//!    Verifies 24 energy-weighted K-means ROPs (`compute_wltc_rop_clusters`) on UN GTR No. 15
//!    `DriveCycle::wltp_class3()` conserve total tractive energy and match full 1800-s
//!    `simulate_drive_cycle` mean motor efficiency within `0.15` percentage points.
//! 3. **Nonlinear saturating magnetostatic discrete adjoint (`eval_nonlinear_mag_adjoint`):**
//!    On a 2D `Tri3` C-core actuator driven into steel saturation ($|B| > 1.1\text{ T}$), verifies
//!    exact discrete adjoints against centered FD ($h = 10^{-6}$, relative error $< 10^{-5}$) for
//!    `FluxLinkage`, `MagneticCoEnergy`, and `MaxwellStressForce`.
//! 4. **Bounded cascaded `run_topopt_study` (`max_evals = 6`):**
//!    Executes Stage 0 → 1 → 2 → 3 on `CachedStatorMotorHarness` and validates `TopOptStudyResult`
//!    archive integrity, stage progression and baseline anchor under the unmodified `ev_150kw_hairpin_ipm` spec gates
//!    (stress 280 MPa, peak torque 220 Nm, torque at maximum speed 42 Nm, demagnetisation margin +2 %). Before the
//!    study, the baseline is evaluated stage by stage with the cascade gates bypassed and its stress, peak torque,
//!    torque at maximum speed and demagnetisation margin are recorded against those gates, so a baseline that does not
//!    meet its own spec shows up as numbers and not only as a stage count. The baseline WLTC efficiency is checked
//!    against a sanity band for a traction motor.
//! 5. **Mesh convergence of the EV 150 kW baseline peak torque:** Stage-2 peak torque of the preset baseline at four
//!    resolutions (stator 4.5, 2.8, 2.0, 1.4 mm). The first run measured 165.7 and 202.7 N*m on the first two against
//!    the 220 N*m preset gate; the last two must agree within 3 % and the converged value must meet the gate.
//!
//! # References
//! * T. A. Burress et al., *Evaluation of the 2010 Toyota Prius Hybrid Synergy Drive System*,
//!   ORNL/TM-2011/267, Oak Ridge National Laboratory, March 2011.
//! * UN GTR No. 15, *Worldwide harmonized Light vehicles Test Procedure (WLTP)*, Class 3b cycle.
//! * D. N. Dyck, D. A. Lowther, "Automated design of magnetic devices by optimizing material
//!   distribution", *IEEE Trans. Magn.* 32(3):1188–1193, 1996.

use std::any::Any;
use std::sync::atomic::AtomicBool;

use omp::fe::{ElemShape, Mesh};
use omp::mag::materials::BhCurve;
use omp::studies::drive_cycle::{DriveCycle, simulate_drive_cycle};
use omp::studies::effmap::{EffMapSettings, MachineKind, MotorDrive, PmsmSpec, compute_map};
use omp::topopt::{
    CachedStatorMotorHarness, MagAdjointConfig, MagAdjointObjective, MotorHarnessOptions, MotorTopOptSpec,
    ReluctivityInterpolation, TopOptMode, TopOptPhysics, TopOptSearchMethod, TopOptStudyConfig,
    compute_wltc_rop_clusters, eval_nonlinear_mag_adjoint, eval_wltc_rop_from_map, maxwell_stress_band_normals,
    run_topopt_study,
};

use crate::common::measure;

#[test]
fn prius_and_ev150kw_magnet_mass_and_stage0_dfm() {
    // 1. ORNL 2010 Prius 8p/48s IPM exact closed-form magnet mass.
    let prius = MotorTopOptSpec::prius_2010_ipm();
    let th_prius = prius.baseline_theta();
    let m_prius = prius.magnet_mass_kg_for_theta(&th_prius).expect("Prius magnet mass");
    let exact_prius = 16.0 * 0.0508 * 7500.0 * 0.01788 * 0.00716;
    assert!((m_prius - exact_prius).abs() < 1e-9, "Prius PM mass={m_prius:.9} kg vs exact={exact_prius:.9} kg");
    // EH-grade Dy-doped NdFeB keeps linear second-quadrant knee negative at rated 150 °C.
    let hcj_150 = prius.pm_spec.hcj(prius.pm_temp_c);
    let m_eq_150 = prius.pm_spec.magnetization(prius.pm_temp_c);
    let b_knee_150 = prius.pm_spec.br(prius.pm_temp_c) - omp::mag::MU0 * prius.pm_spec.mu_rec * hcj_150;
    assert!(
        hcj_150 > m_eq_150 && b_knee_150 < 0.0,
        "Prius PM at {} °C lacks coercivity margin: HcJ={hcj_150:.1} A/m, M_eq={m_eq_150:.1} A/m, B_knee={b_knee_150:.4} T",
        prius.pm_temp_c
    );

    // 2. EV 150 kW hairpin IPM exact closed-form magnet mass + Stage 0 stamping DFM.
    let ev = MotorTopOptSpec::ev_150kw_hairpin_ipm();
    let th_ev = ev.baseline_theta();
    let m_ev = ev.magnet_mass_kg_for_theta(&th_ev).expect("EV 150kW magnet mass");
    let exact_ev = 16.0 * 0.1400 * 7500.0 * 0.0255 * 0.0065;
    assert!((m_ev - exact_ev).abs() < 1e-9, "EV 150kW PM mass={m_ev:.9} kg vs exact={exact_ev:.9} kg");

    let fast_opts = MotorHarnessOptions {
        stator_mesh_size_m: 0.0042,
        rotor_mesh_size_m: 0.0035,
        stator_n_arc: 24,
        stator_n_rad: 6,
        rotor_n_arc: 24,
        rotor_n_rad: 6,
        rotor_refine_passes: 2,
        n_angles: 3,
        id_grid_n: 3,
        iq_grid_n: 3,
        effmap_n_speed: 15,
        effmap_n_torque: 13,
        snapshot_nx: 32,
        snapshot_ny: 32,
    };
    let harness = CachedStatorMotorHarness::new(ev, fast_opts).expect("harness init");
    let cancel = AtomicBool::new(false);
    let mut state: Box<dyn Any + Send> = Box::new(());

    let s0_base = harness.eval_stage(0, &th_ev, false, &mut state, &cancel).expect("Stage 0 baseline");
    assert!(s0_base.is_feasible(), "EV 150 kW baseline should pass Stage 0 stamping DFM: {:?}", s0_base.constraints);
    assert!(
        (s0_base.objectives["magnet_mass_kg"] - exact_ev).abs() < 1e-9,
        "Stage 0 magnet_mass_kg objective mismatch"
    );
    assert!(
        s0_base.snapshot.as_ref().is_some_and(|sn| !sn.contours.is_empty()),
        "Stage 0 must emit 2D lamination contours"
    );

    // Push outer barrier capsule radially outward to breach the outer bridge limit.
    let mut th_bad = th_ev.clone();
    th_bad[8] = 0.0080; // cap_out_dr_m_0
    let s0_bad = harness.eval_stage(0, &th_bad, false, &mut state, &cancel).expect("Stage 0 breached bridge");
    assert!(!s0_bad.is_feasible(), "breached outer bridge candidate must fail Stage 0 DFM");
    let bridge_c =
        s0_bad.constraints.iter().find(|c| c.name == "radial_bridge_m").expect("radial_bridge_m constraint missing");
    assert!(bridge_c.violation > 0.0, "expected positive radial_bridge_m violation, got {:?}", bridge_c);
}

#[test]
fn wltc_rop_clusters_match_full_1800s_drive_cycle() {
    let spec = MotorTopOptSpec::ev_150kw_hairpin_ipm();
    let pmsm = PmsmSpec {
        pole_pairs: spec.pole_pairs as f64,
        rs: 0.011,
        machine: MachineKind::Linear { ld: 0.18e-3, lq: 0.52e-3, psif: 0.082 },
        k_hyst: 0.045,
        k_eddy: 0.00018,
        t_coulomb: spec.t_coulomb,
        b_visc: spec.b_visc,
    };
    let drive = MotorDrive::new(pmsm, spec.limits.clone());
    let eff_map = compute_map(&drive, &EffMapSettings { speed_max_rpm: spec.speed_max_rpm, n_speed: 37, n_torque: 31 })
        .expect("EffMap computation");

    let cycle = DriveCycle::wltp_class3();
    assert_eq!(cycle.time.len(), 1801, "WLTC Class 3b has 1801 1-Hz samples");
    let full = simulate_drive_cycle(&cycle, &spec.vehicle, &eff_map).expect("full 1800-s WLTC simulation");

    let rops = compute_wltc_rop_clusters(&cycle, &spec.vehicle, 24);
    assert_eq!(rops.len(), 24);
    let weight_sum: f64 = rops.iter().map(|r| r.weight).sum();
    assert!((weight_sum - 1.0).abs() < 1e-10, "ROP weights must sum to 1.0, got {weight_sum:.12}");

    let rop_eval = eval_wltc_rop_from_map(&rops, &eff_map);
    let full_eff_pct = 100.0 * full.mean_motor_efficiency;
    let err_pp = (rop_eval.mean_motor_eff_pct - full_eff_pct).abs();
    assert!(
        err_pp < 0.15,
        "WLTC ROP efficiency error {err_pp:.4} pp >= 0.15 pp (rop={:.4}%, full={full_eff_pct:.4}%)",
        rop_eval.mean_motor_eff_pct
    );
}

#[test]
fn nonlinear_mag_adjoint_matches_centered_fd() {
    // Saturated 2D C-core + plunger actuator on a structured Tri3 mesh [0, 0.06]^2 m.
    let nx = 10usize;
    let ny = 10usize;
    let lx = 0.06_f64;
    let ly = 0.06_f64;
    let dx = lx / nx as f64;
    let dy = ly / ny as f64;

    let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1));
    for j in 0..=ny {
        for i in 0..=nx {
            nodes.push([i as f64 * dx, j as f64 * dy, 0.0]);
        }
    }
    let nid = |i: usize, j: usize| (j * (nx + 1) + i) as u32;

    let (reg_air, reg_steel, reg_coil, reg_design) = (0u32, 1u32, 2u32, 3u32);
    let mut elems = Vec::with_capacity(2 * nx * ny);
    let mut elem_region = Vec::with_capacity(2 * nx * ny);
    let mut j_src = Vec::with_capacity(2 * nx * ny);
    let mut rho_bar = Vec::with_capacity(2 * nx * ny);
    let mut design_mask = Vec::with_capacity(2 * nx * ny);

    for j in 0..ny {
        for i in 0..nx {
            let mut push_tri = |t: [u32; 3]| {
                let (reg, jz, rho, mask) = if (i == 2 || i == 3) && (2..=7).contains(&j) {
                    (reg_coil, 3.0e7, 0.0, false)
                } else if i < 2 || j >= 8 || j <= 1 {
                    (reg_steel, 0.0, 1.0, false)
                } else if (4..=6).contains(&i) && (2..=7).contains(&j) {
                    let r = 0.30 + 0.58 * ((0.41 * i as f64 + 0.67 * j as f64).sin().abs());
                    (reg_design, 0.0, r, true)
                } else {
                    (reg_air, 0.0, 0.0, false)
                };
                elems.push(t.to_vec());
                elem_region.push(reg);
                j_src.push(jz);
                rho_bar.push(rho);
                design_mask.push(mask);
            };
            push_tri([nid(i, j), nid(i + 1, j), nid(i + 1, j + 1)]);
            push_tri([nid(i, j), nid(i + 1, j + 1), nid(i, j + 1)]);
        }
    }

    let mut mesh = Mesh { nodes, elems, shape: ElemShape::Tri3, elem_region, ..Default::default() };
    mesh.finalize();

    let mut dirichlet = Vec::new();
    for j in 0..=ny {
        for i in 0..=nx {
            if i == 0 || i == nx || j == 0 || j == ny {
                dirichlet.push((nid(i, j) as usize, 0.0));
            }
        }
    }

    let iron_bh = BhCurve::preset("Non-oriented electrical steel (0.35 mm)");
    let mut coil_vec = vec![0.0_f64; mesh.nodes.len()];
    for (ei, el) in mesh.elems.iter().enumerate() {
        if mesh.elem_region[ei] == reg_coil {
            let area = 0.5 * dx * dy;
            for &nd in el {
                coil_vec[nd as usize] += area / 3.0;
            }
        }
    }
    let mst_normals = maxwell_stress_band_normals(&mesh, &[reg_air], ([0.042, 0.012], [0.056, 0.048]), [1.0, 0.0], dx);
    assert!(!mst_normals.is_empty(), "Maxwell stress band must contain air elements");

    let probes: Vec<usize> =
        design_mask.iter().enumerate().filter_map(|(ei, &m)| m.then_some(ei)).step_by(7).take(4).collect();
    assert!(!probes.is_empty());

    let h = 1e-6_f64;
    for (label, interp, obj) in [
        (
            "FluxLinkage",
            ReluctivityInterpolation::Simp { penalty: 3.0 },
            MagAdjointObjective::FluxLinkage { coil_vec: coil_vec.clone(), depth: 0.05 },
        ),
        (
            "MagneticCoEnergy",
            ReluctivityInterpolation::Ramp { q: 4.0 },
            MagAdjointObjective::MagneticCoEnergy { regions: Some(vec![reg_air, reg_design]), depth: 0.05 },
        ),
        (
            "MaxwellStressForce",
            ReluctivityInterpolation::Simp { penalty: 2.5 },
            MagAdjointObjective::MaxwellStressForce {
                elem_normals: mst_normals.clone(),
                direction: [1.0, 0.0],
                depth: 0.05,
            },
        ),
    ] {
        let cfg = MagAdjointConfig {
            iron_bh: &iron_bh,
            interpolation: interp,
            rho_min: 1e-4,
            j_src_elem: &j_src,
            rhs_nodal: &[],
            dirichlet: &dirichlet,
            periodic_pairs: &[],
            depth: 0.05,
            newton_rtol: 1e-12,
            newton_max_iters: 60,
        };
        let res = eval_nonlinear_mag_adjoint(&mesh, &rho_bar, Some(&design_mask), &cfg, &obj)
            .expect("nonlinear magnetostatic adjoint solve");
        assert!(res.relative_residual < 1e-10, "{label} Newton residual {:.3e} >= 1e-10", res.relative_residual);
        let max_b = res.elem_b.iter().map(|b| b[0].hypot(b[1])).fold(0.0_f64, f64::max);
        assert!(max_b > 1.1, "{label}: expected iron saturation > 1.1 T, got {max_b:.3} T");

        for &ei in &probes {
            let mut rp = rho_bar.clone();
            let mut rm = rho_bar.clone();
            rp[ei] += h;
            rm[ei] -= h;
            let jp = eval_nonlinear_mag_adjoint(&mesh, &rp, Some(&design_mask), &cfg, &obj).unwrap().objective;
            let jm = eval_nonlinear_mag_adjoint(&mesh, &rm, Some(&design_mask), &cfg, &obj).unwrap().objective;
            let fd = (jp - jm) / (2.0 * h);
            let adj = res.d_obj_d_rho[ei];
            let rel = (adj - fd).abs() / fd.abs().max(adj.abs()).max(1e-10);
            assert!(rel < 1e-5, "{label} adjoint FD mismatch at elem {ei}: adj={adj:.8e}, fd={fd:.8e}, rel={rel:.2e}");
        }
    }
}

/// Resolution at which the EV 150 kW baseline peak torque is mesh-converged (stator 2.0 mm, rotor 1.6 mm).
fn fine_motor_options() -> MotorHarnessOptions {
    MotorHarnessOptions {
        stator_mesh_size_m: 0.0020,
        rotor_mesh_size_m: 0.0016,
        stator_n_arc: 48,
        stator_n_rad: 12,
        rotor_n_arc: 48,
        rotor_n_rad: 12,
        rotor_refine_passes: 4,
        n_angles: 3,
        id_grid_n: 4,
        iq_grid_n: 4,
        effmap_n_speed: 15,
        effmap_n_torque: 13,
        snapshot_nx: 32,
        snapshot_ny: 32,
    }
}

/// Coarse harness used by the first cascade version (stator 4.5 mm, rotor 3.8 mm).
fn coarse_motor_options() -> MotorHarnessOptions {
    MotorHarnessOptions {
        stator_mesh_size_m: 0.0045,
        rotor_mesh_size_m: 0.0038,
        stator_n_arc: 24,
        stator_n_rad: 6,
        rotor_n_arc: 24,
        rotor_n_rad: 6,
        rotor_refine_passes: 2,
        n_angles: 3,
        id_grid_n: 3,
        iq_grid_n: 3,
        effmap_n_speed: 15,
        effmap_n_torque: 13,
        snapshot_nx: 32,
        snapshot_ny: 32,
    }
}

#[test]
fn ev150kw_baseline_peak_torque_converges_with_the_mesh() {
    // Stage-2 baseline torque and stress of the EV 150 kW preset at four mesh levels. The first run recorded 165.7 N*m
    // (4.5 mm / 3.8 mm) and 202.7 N*m (default 2.8 mm / 2.2 mm) against the 220 N*m preset gate, i.e. a 22 % change per
    // refinement, so the gate cannot be judged on a coarse mesh. A mesh-converged value is the physical statement:
    // the last two levels must agree within 3 %, and the converged peak torque must meet the preset gate.
    let cancel = AtomicBool::new(false);
    let levels = [
        ("coarse", coarse_motor_options()),
        ("default", MotorHarnessOptions::default()),
        ("fine", fine_motor_options()),
        (
            "finer",
            MotorHarnessOptions {
                stator_mesh_size_m: 0.0014,
                rotor_mesh_size_m: 0.0011,
                stator_n_arc: 72,
                stator_n_rad: 16,
                rotor_n_arc: 72,
                rotor_n_rad: 16,
                ..fine_motor_options()
            },
        ),
    ];
    let gate = MotorTopOptSpec::ev_150kw_hairpin_ipm().target_peak_torque_nm;
    let mut peak = Vec::new();
    for (label, opts) in levels {
        let harness = CachedStatorMotorHarness::new(MotorTopOptSpec::ev_150kw_hairpin_ipm(), opts).expect("harness");
        let theta = harness.baseline().expect("baseline theta");
        let mut state: Box<dyn Any + Send> = Box::new(());
        harness.eval_stage(0, &theta, false, &mut state, &cancel).expect("stage 0");
        harness.eval_stage(1, &theta, false, &mut state, &cancel).expect("stage 1");
        let s2 = harness.eval_stage(2, &theta, false, &mut state, &cancel).expect("stage 2");
        let t = s2.metrics.get("peak_torque_nm").copied().unwrap_or(f64::NAN);
        measure(&format!("ev150_peak_torque_nm_{label}"), t, gate);
        peak.push(t);
    }
    assert!(peak.iter().all(|t| t.is_finite() && *t > 0.0), "peak torques {peak:?}");
    let (t_fine, t_finer) = (peak[2], peak[3]);
    assert!(
        (t_finer / t_fine - 1.0).abs() < 0.03,
        "peak torque not mesh-converged: fine {t_fine:.1} N*m vs finer {t_finer:.1} N*m (all levels {peak:?})"
    );
    assert!(
        t_finer >= gate,
        "converged peak torque {t_finer:.1} N*m is below the preset gate {gate} N*m (levels coarse/default/fine/finer: {peak:?})"
    );
}

#[test]
fn ipm_motor_bounded_cascaded_topopt_study_stage0_to_stage3() {
    // EV 150 kW harness at the resolution of `fine_motor_options()` (stator 2.0 mm, rotor 1.6 mm), where the baseline
    // peak torque is mesh-converged (see `ev150kw_baseline_peak_torque_converges_with_the_mesh`), so a 6-evaluation
    // cascaded study completes all 4 stages (0 -> 1 -> 2 -> 3) in about a minute in release mode.
    // The preset spec gates are kept as they are: stress 280 MPa, peak torque 220 Nm, torque at maximum speed 42 Nm,
    // demagnetisation margin +2 %. The stage-progression assertions below therefore state that the preset EV 150 kW
    // baseline meets its own requirements. The measure lines of the direct stage evaluation that precedes the study
    // record by how much.
    let mut spec = MotorTopOptSpec::ev_150kw_hairpin_ipm();
    spec.wltc_rop_k = 16;

    let opts = fine_motor_options();
    let (sigma_gate, torque_gate, torque_hi_gate, demag_gate) =
        (spec.sigma_allow_mpa, spec.target_peak_torque_nm, spec.target_max_speed_torque_nm, spec.min_demag_margin_pct);
    let harness = CachedStatorMotorHarness::new(spec, opts).expect("motor harness init");
    assert_eq!(harness.stages().len(), 4);
    let cancel = AtomicBool::new(false);

    // Direct evaluation of the baseline through Stages 0..2 (the cascade gates are bypassed), so that the stress,
    // peak torque, torque at maximum speed and demagnetisation margin are recorded against the preset gates even when
    // a gate would stop the cascade.
    let theta_base = harness.baseline().expect("baseline theta");
    let mut state: Box<dyn Any + Send> = Box::new(());
    let _s0 = harness.eval_stage(0, &theta_base, false, &mut state, &cancel).expect("baseline stage 0");
    let s1 = harness.eval_stage(1, &theta_base, false, &mut state, &cancel).expect("baseline stage 1");
    let s2 = harness.eval_stage(2, &theta_base, false, &mut state, &cancel).expect("baseline stage 2");
    let metric = |o: &omp::topopt::StageOutcome, k: &str| o.metrics.get(k).copied().unwrap_or(f64::NAN);
    measure("base_p99_von_mises_mpa", metric(&s1, "p99_von_mises_mpa"), sigma_gate);
    measure("base_max_von_mises_mpa", metric(&s1, "max_von_mises_mpa"), sigma_gate);
    measure("base_peak_torque_nm", metric(&s2, "peak_torque_nm"), torque_gate);
    measure("base_max_speed_torque_nm", metric(&s2, "max_speed_torque_nm"), torque_hi_gate);
    measure("base_min_demag_margin_pct", metric(&s2, "min_demag_margin_pct"), demag_gate);
    drop(state);

    let study_cfg = TopOptStudyConfig {
        mode: TopOptMode::ImplicitMmv,
        method: TopOptSearchMethod::CascadeBoEhvi,
        max_evals: 6,
        init_doe: 4,
        batch_size: 2,
        seed: 2026,
        enable_stage0_rejection: true,
        polish_best: false,
        polish_max_evals: 0,
        run_tolerance_uq: false,
        uq_samples: 0,
        uq_rel_sigma: 0.02,
        store_snapshots: true,
    };

    let result = run_topopt_study(&harness, &study_cfg, &cancel, None).expect("cascaded IPM motor topopt study");

    for k in ["peak_torque_nm", "max_speed_torque_nm", "min_demag_margin_pct", "p99_von_mises_mpa"] {
        if let Some(b) = result.baseline_candidate.as_ref() {
            measure(&format!("cascade_base_{k}"), b.metrics.get(k).copied().unwrap_or(f64::NAN), f64::NAN);
        }
    }
    if let Some(b) = result.baseline_candidate.as_ref() {
        measure("cascade_base_highest_stage", b.highest_stage_reached as f64, 3.0);
    }
    eprintln!("stage_eval_counts={:?} stage_pass_counts={:?}", result.stage_eval_counts, result.stage_pass_counts);
    assert_eq!(result.stage_eval_counts.len(), 4);
    assert_eq!(result.stage_pass_counts.len(), 4);
    assert!(
        result.total_evals >= 6 && result.candidates.len() == result.total_evals,
        "unexpected candidate count: total_evals={}, candidates={}",
        result.total_evals,
        result.candidates.len()
    );
    assert!(result.stage_eval_counts[0] >= 6, "Stage 0 must evaluate all candidates: {:?}", result.stage_eval_counts);
    assert!(
        result.stage_eval_counts[1] >= 1 && result.stage_eval_counts[2] >= 1 && result.stage_eval_counts[3] >= 1,
        "cascade must execute through Stage 0 -> 1 -> 2 -> 3: eval_counts={:?}, pass_counts={:?}",
        result.stage_eval_counts,
        result.stage_pass_counts
    );
    assert!(result.rebuild_success_count >= 1, "expected lights-out SDF rebuilds to succeed");

    let base = result.baseline_candidate.as_ref().expect("baseline candidate must be recorded");
    assert_eq!(
        base.highest_stage_reached, 3,
        "baseline candidate should complete Stage 3, reached stage {} (constraints={:?})",
        base.highest_stage_reached, base.constraints
    );
    let base_wltc_eff = base.metrics.get("wltc_eff_pct").copied().expect("Stage 3 must emit wltc_eff_pct");
    measure("base_wltc_eff_pct", base_wltc_eff, f64::NAN);
    assert!(
        (60.0..=99.5).contains(&base_wltc_eff),
        "baseline WLTC efficiency {base_wltc_eff:.2}% outside physical range [60, 99.5]%"
    );
    assert!(
        base.objectives.len() == 2 && base.objectives.iter().all(|v| v.is_finite()),
        "baseline objectives must be finite: {:?}",
        base.objectives
    );
    assert!(result.best_feasible_index.is_some(), "study must record at least one feasible candidate");
    assert!(!result.pareto_indices.is_empty(), "study must extract a non-empty feasible Pareto front");
}
