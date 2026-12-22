//! Model-map runners for `topopt_ipm_motor` and `topopt_implicit_housing` (plus TPMS benchmark).

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use rayon::prelude::*;

use crate::fe::implicit_mesh::mesh_implicit_multiregion_3d;
use crate::fe::{ElemShape, MeshParams};
use crate::geom::export_implicit::extract_surface_3d;
use crate::geom::implicit::{DomainRole, Implicit3D, ImplicitRegion3D, MultiRegionImplicit3D, TpmsKind};
use crate::opt::samplers::SobolSeq;
use crate::params::P;
use crate::run::CaseResult;
use crate::topopt::driver::count_inverted_tets;
use crate::topopt::eval_assembly::{
    AssemblyHighFidelityReport, CustomSolid3DBcSpec, CustomSolid3DLoadZone, CustomSolid3DParamMode,
    CustomSolid3DTopOpt, CustomSolid3DZone, GearboxHousingTopOpt, GradedTpmsPanelTopOpt,
    run_lights_out_rebuild_benchmark,
};
use crate::topopt::eval_motor::{CachedStatorMotorHarness, MotorHarnessOptions, MotorParamMode, MotorTopOptSpec};
use crate::topopt::map_extract::{
    eval_vec3, extract_implicit_3d_from_map, extract_ipm_motor_from_map, extract_solid_3d_from_map_case,
    find_connected_part, find_wired_bcs,
};
use crate::topopt::orchestrator::{TopOptCandidate, TopOptSearchMethod, TopOptStudyConfig, run_topopt_study};
use crate::topopt::{CadDomainSdf3D, TopOptMode, TopOptPhysics, TopologySnapshot, cad_assembly_to_multiregion_sdf_3d};

use super::helpers::{
    parse_search_method, push_curve, push_metric, push_scalar_channel, push_static_3d_visual, select_winner,
    snapshot_to_field,
};
use super::params::{TopoptImplicitHousingParams, TopoptIpmMotorParams, bool_or_num};

// ------------------------------------------------------------------------------------ 1. topopt_ipm_motor

pub(super) fn run_topopt_ipm_motor(
    p: &P<'_>,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: Option<&dyn Fn(f64, &str)>,
    log: &mut dyn FnMut(&str),
) -> Result<(), String> {
    let comp = p.comp.name.as_str();
    let tp = TopoptIpmMotorParams::try_read(p)?;
    let preset_str = tp.preset;
    let mode_str = tp.param_mode;
    let method_str = tp.search_method;
    let max_evals = tp.max_evals.clamp(4, 400) as usize;
    let init_doe = tp.init_doe.clamp(2, max_evals as i64) as usize;
    let overspeed_factor = tp.overspeed_factor;
    let pm_temp_c = tp.pm_temp_c;
    let min_bridge_mm = tp.min_bridge_mm;
    let sigma_allow_mpa = tp.sigma_allow_mpa;
    let run_uq = tp.run_uq != 0;

    let mut spec = if preset_str.contains("Prius") {
        MotorTopOptSpec::prius_2010_ipm()
    } else {
        MotorTopOptSpec::ev_150kw_hairpin_ipm()
    };
    if let Some(md) = find_connected_part(p.project, p.comp.id, "machine", &["mag_domain_2d"]) {
        let ext = extract_ipm_motor_from_map(p.project, p.case, md, p.comp);
        if let Some(lz) = ext.stack_length_m
            && lz.is_finite()
            && lz > 1e-4
        {
            spec.stack_length_m = lz;
        }
        if let Some(rpm) = ext.speed_max_rpm
            && rpm.is_finite()
            && rpm > 10.0
        {
            spec.speed_max_rpm = rpm;
        }
        let turns_str = ext.winding_turns.map(|t| format!(", turns = {t}")).unwrap_or_default();
        let i_str = ext.winding_peak_a.map(|a| format!(", I_pk = {a:.0} A")).unwrap_or_default();
        let pm_str = ext.magnet_material.as_deref().map(|m| format!(", PM = {m}")).unwrap_or_default();
        log(&format!(
            "{comp}: connected machine '{}' (L_stack = {:.1} mm, speed_max = {:.0} rpm{turns_str}{i_str}{pm_str})",
            ext.machine_name,
            spec.stack_length_m * 1e3,
            spec.speed_max_rpm,
        ));
    }
    let (param_mode, topopt_mode) = if mode_str.contains("B-Spline") {
        (MotorParamMode::BSplineVShape { nu: 3, nv: 3, theta_margin_rad: 0.015 }, TopOptMode::ImplicitLevelSet)
    } else {
        (MotorParamMode::MmvVShape { n_layers: 1 }, TopOptMode::ImplicitMmv)
    };
    spec = spec.with_mode(param_mode);
    spec.overspeed_rpm = spec.speed_max_rpm * overspeed_factor;
    spec.pm_temp_c = pm_temp_c;
    spec.dfm.min_outer_bridge_m = min_bridge_mm * 1e-3;
    spec.sigma_allow_mpa = sigma_allow_mpa;

    // Balanced fast options so default 24-eval studies complete in seconds in release builds.
    let opts = MotorHarnessOptions {
        stator_mesh_size_m: 0.0038,
        rotor_mesh_size_m: 0.0030,
        stator_n_arc: 24,
        stator_n_rad: 8,
        rotor_n_arc: 24,
        rotor_n_rad: 8,
        rotor_refine_passes: 2,
        n_angles: 3,
        id_grid_n: 4,
        iq_grid_n: 4,
        effmap_n_speed: 17,
        effmap_n_torque: 15,
        snapshot_nx: 48,
        snapshot_ny: 48,
    };

    if let Some(cb) = progress {
        cb(0.05, "Building cached IPM stator mesh & WLTC ROPs");
    }
    let harness = CachedStatorMotorHarness::new(spec, opts)?;
    let search_method = parse_search_method(&method_str);
    let cfg = TopOptStudyConfig {
        mode: topopt_mode,
        method: search_method,
        max_evals,
        init_doe,
        batch_size: 4,
        seed: 42,
        enable_stage0_rejection: true,
        polish_best: matches!(search_method, TopOptSearchMethod::HybridBoThenAdjoint),
        polish_max_evals: 12,
        run_tolerance_uq: run_uq,
        uq_samples: 12,
        uq_rel_sigma: 0.015,
        store_snapshots: true,
    };

    if let Some(cb) = progress {
        cb(0.15, "Running cascaded IPM motor topology optimization");
    }
    let mut study = run_topopt_study(&harness, &cfg, cancel, None)?;
    if let Some(cb) = progress {
        cb(0.92, "Extracting full 360-deg IPM motor geometry, 3D stack & KPIs");
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(crate::exec::STOPPED.into());
    }

    // Upgrade the winning candidate with the full 360-degree rotor + magnets + slotted stator +
    // hairpin windings snapshot and 3D extruded lamination stack for both TopOpt 3D and View3D.
    let winner_idx = study.best_feasible_index.or_else(|| {
        study
            .candidates
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                b.highest_stage_reached
                    .cmp(&a.highest_stage_reached)
                    .then_with(|| a.max_violation.total_cmp(&b.max_violation))
            })
            .map(|(idx, _)| idx)
    });
    if let Some(idx) = winner_idx {
        let theta = study.candidates[idx].theta.clone();
        if !theta.is_empty() {
            let snap = study.candidates[idx].snapshot.get_or_insert_with(TopologySnapshot::default);
            harness.render_full_motor_snapshot_and_3d(&theta, snap);
            if let Some(mesh_3d) = &snap.mesh_3d {
                push_static_3d_visual(res, p.comp.id, mesh_3d);
            }
        }
    } else if let Some(ref mut base) = study.baseline_candidate {
        let theta = base.theta.clone();
        if !theta.is_empty() {
            let snap = base.snapshot.get_or_insert_with(TopologySnapshot::default);
            harness.render_full_motor_snapshot_and_3d(&theta, snap);
            if let Some(mesh_3d) = &snap.mesh_3d {
                push_static_3d_visual(res, p.comp.id, mesh_3d);
            }
        }
    }

    let base_cand = study.baseline_candidate.as_ref();
    let best_cand = select_winner(&study);
    let feasible_count = study.candidates.iter().filter(|c| c.feasible).count();
    let pareto_count = study.pareto_indices.len();

    let baseline_mass = base_cand.and_then(|c| c.metrics.get("magnet_mass_kg").copied()).unwrap_or(f64::NAN);
    let best_mass = best_cand.and_then(|c| c.metrics.get("magnet_mass_kg").copied()).unwrap_or(f64::NAN);
    let mass_red_pct = if baseline_mass.is_finite() && best_mass.is_finite() && baseline_mass > 1e-12 {
        100.0 * (baseline_mass - best_mass) / baseline_mass
    } else {
        0.0
    };

    // Only report WLTC efficiency when Stage 3 actually executed and populated `wltc_eff_pct`.
    // Never fall back to `-objectives[0]`, which holds an infeasible gate penalty when Stage 3 is skipped.
    let cand_wltc_eff =
        |c: &TopOptCandidate| -> Option<f64> { c.metrics.get("wltc_eff_pct").copied().filter(|v| v.is_finite()) };
    let baseline_eff = base_cand.and_then(cand_wltc_eff).unwrap_or(f64::NAN);
    let best_eff = best_cand.and_then(cand_wltc_eff).unwrap_or(f64::NAN);
    let p99_vm_mpa = best_cand
        .and_then(|c| {
            c.metrics
                .get("p99_von_mises_mpa")
                .copied()
                .or_else(|| c.constraints.iter().find(|cm| cm.name == "p99_von_mises_mpa").map(|cm| cm.measured))
        })
        .unwrap_or(f64::NAN);
    let max_vm_mpa = best_cand.and_then(|c| c.metrics.get("max_von_mises_mpa").copied()).unwrap_or(f64::NAN);
    let min_demag_pct = best_cand.and_then(|c| c.metrics.get("min_demag_margin_pct").copied()).unwrap_or(f64::NAN);
    let rebuild_pct =
        if study.total_evals > 0 { 100.0 * study.rebuild_success_count as f64 / study.total_evals as f64 } else { 0.0 };

    if feasible_count == 0 {
        let stage_reached = best_cand.map(|c| c.highest_stage_reached).unwrap_or(0);
        let viol = best_cand.map(|c| c.max_violation).unwrap_or(f64::NAN);
        log(&format!(
            "{comp}: warning: 0 feasible candidates found in {} evals (best candidate reached stage {stage_reached}, max_violation = {viol:.3e})",
            study.total_evals
        ));
    }

    push_metric(res, comp, "baseline_magnet_mass_kg", baseline_mass, "kg");
    push_metric(res, comp, "best_magnet_mass_kg", best_mass, "kg");
    push_metric(res, comp, "magnet_mass_reduction_pct", mass_red_pct, "%");
    push_metric(res, comp, "baseline_wltc_eff_pct", baseline_eff, "%");
    push_metric(res, comp, "best_wltc_eff_pct", best_eff, "%");
    push_metric(res, comp, "p99_von_mises_mpa", p99_vm_mpa, "MPa");
    push_metric(res, comp, "max_von_mises_mpa", max_vm_mpa, "MPa");
    push_metric(res, comp, "min_demag_margin_pct", min_demag_pct, "%");
    push_metric(res, comp, "feasible_count", feasible_count as f64, "-");
    push_metric(res, comp, "pareto_count", pareto_count as f64, "-");
    push_metric(res, comp, "rebuild_success_pct", rebuild_pct, "%");

    push_scalar_channel(res, comp, "best_magnet_mass_kg", "kg", best_mass);
    push_scalar_channel(res, comp, "best_wltc_eff_pct", "%", best_eff);
    push_scalar_channel(res, comp, "magnet_mass_reduction_pct", "%", mass_red_pct);
    push_scalar_channel(res, comp, "p99_von_mises_mpa", "MPa", p99_vm_mpa);
    push_scalar_channel(res, comp, "max_von_mises_mpa", "MPa", max_vm_mpa);
    push_scalar_channel(res, comp, "min_demag_margin_pct", "%", min_demag_pct);

    if let Some(uq) = &study.uq_report {
        push_metric(res, comp, "uq_feasible_rate_pct", 100.0 * uq.feasible_rate, "%");
        push_metric(res, comp, "uq_reliability_beta", uq.reliability_beta, "-");
    }

    // Convergence curves
    if study.convergence_best_obj0.len() >= 2 {
        let evs: Vec<f64> = study.convergence_best_obj0.iter().map(|&(e, _)| e as f64).collect();
        let effs: Vec<f64> = study.convergence_best_obj0.iter().map(|&(_, v)| -v).collect();
        push_curve(res, comp, "best WLTC efficiency", "evaluation", "-", "%", evs, effs);
    }
    {
        let mut evs = Vec::new();
        let mut best_m = f64::INFINITY;
        let mut masses = Vec::new();
        for (i, c) in study.candidates.iter().enumerate() {
            if c.feasible && c.objectives.len() >= 2 && c.objectives[1] < best_m {
                best_m = c.objectives[1];
                evs.push((i + 1) as f64);
                masses.push(best_m);
            }
        }
        if let Some(&last_e) = evs.last()
            && (last_e as usize) < study.candidates.len()
        {
            evs.push(study.candidates.len() as f64);
            masses.push(best_m);
        }
        push_curve(res, comp, "best magnet mass", "evaluation", "-", "kg", evs, masses);
    }

    // Pareto front curve: WLTC efficiency [%] vs magnet mass [kg]
    if study.pareto_indices.len() >= 2 {
        let mut pts: Vec<(f64, f64)> = study
            .pareto_indices
            .iter()
            .filter_map(|&idx| {
                let c = &study.candidates[idx];
                if c.objectives.len() >= 2 { Some((c.objectives[1], -c.objectives[0])) } else { None }
            })
            .collect();
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (px, py): (Vec<f64>, Vec<f64>) = pts.into_iter().unzip();
        push_curve(res, comp, "Pareto front (WLTC eff vs magnet mass)", "magnet mass", "kg", "%", px, py);
    }

    // 2D rotor field visualization from winning (or baseline) snapshot
    if let Some(snap) =
        best_cand.and_then(|c| c.snapshot.as_ref()).or_else(|| base_cand.and_then(|c| c.snapshot.as_ref()))
    {
        let unit = if snap.primary_label.contains("mpa") {
            "MPa"
        } else if snap.primary_label.contains("_t") {
            "T"
        } else {
            "m"
        };
        if let Some(field) =
            snapshot_to_field(comp, format!("2D rotor field ({})", snap.primary_label), unit, snap, false)
        {
            res.pde_fields.push(field);
        }
    }

    let fmt_opt = |v: f64, prec: usize, suffix: &str| -> String {
        if v.is_finite() { format!("{v:.prec$}{suffix}") } else { "N/A".into() }
    };
    log(&format!(
        "{comp}: {preset_str} [{mode_str}] ({} evals, {feasible_count} feasible, {pareto_count} Pareto): PM mass {} -> {} ({mass_red_pct:+.1}%), WLTC eff {} -> {}, stress p99 {} / max {}, demag {}",
        study.total_evals,
        fmt_opt(baseline_mass, 3, " kg"),
        fmt_opt(best_mass, 3, " kg"),
        fmt_opt(baseline_eff, 2, "%"),
        fmt_opt(best_eff, 2, "%"),
        fmt_opt(p99_vm_mpa, 1, " MPa"),
        fmt_opt(max_vm_mpa, 1, " MPa"),
        fmt_opt(min_demag_pct, 1, "%"),
    ));
    res.topopt = Some(study);
    Ok(())
}

/// Runs a Sobol lights-out SDF rebuild, watertight surface, and zero-inverted `Tet4` benchmark
/// on a [`GradedTpmsPanelTopOpt`] instance so TPMS reports the same telemetry as the gearbox housing.
fn run_tpms_rebuild_benchmark(
    prob: &GradedTpmsPanelTopOpt,
    n_samples: usize,
    cancel: &AtomicBool,
) -> (usize, usize, usize, usize, f64, f64, f64) {
    let bounds = prob.var_bounds();
    let d = bounds.len();
    let n = n_samples.max(1);
    let mut sobol = SobolSeq::new(d, true, 0x51A9_2D07_48B3_1C77);
    let unit_pts = sobol.draw(n);

    let mesh_params = MeshParams {
        shape: ElemShape::Tet4,
        size: (prob.mesh_size_m * 1.25).clamp(0.0055, 0.009),
        min_size: (prob.mesh_min_size_m * 1.25).clamp(0.0045, 0.0075),
        growth: 1.4,
    };

    let eval_sample = |u: &Vec<f64>| -> Option<(bool, bool, bool, f64, f64, f64)> {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        let theta: Vec<f64> = bounds.iter().enumerate().map(|(j, (_, lo, hi))| lo + u[j] * (hi - lo)).collect();

        let tr = Instant::now();
        let built = prob.build_implicit(&theta);
        let rebuild_ms = tr.elapsed().as_secs_f64() * 1e3;

        let Ok((eff_sdf, bbox)) = built else {
            return Some((false, false, false, rebuild_ms, 0.0, 0.0));
        };
        let far_val = eff_sdf.eval(bbox[1]);
        let exact = far_val.is_finite() && far_val > 0.0;

        let ts = Instant::now();
        let surf = extract_surface_3d(&eff_sdf, bbox, 20, 12, 8, 0.0, 1);
        let surface_ms = ts.elapsed().as_secs_f64() * 1e3;
        let vol_m3 = surf.volume();
        let watertight = surf.is_watertight_manifold() && vol_m3.is_finite() && vol_m3 > 0.0;

        let tm = Instant::now();
        let sdf_fn = |pt: [f64; 3]| eff_sdf.eval(pt);
        let regs: [(u32, &(dyn Fn([f64; 3]) -> f64 + Sync)); 1] = [(1u32, &sdf_fn)];
        let mesh_res = mesh_implicit_multiregion_3d(&regs, (bbox[0], bbox[1]), &mesh_params, 0, None);
        let tet_ms = tm.elapsed().as_secs_f64() * 1e3;
        let zero_inv = mesh_res.ok().is_some_and(|mesh| !mesh.elems.is_empty() && count_inverted_tets(&mesh) == 0);

        Some((exact, watertight, zero_inv, rebuild_ms, surface_ms, tet_ms))
    };

    let sample_results: Vec<Option<(bool, bool, bool, f64, f64, f64)>> =
        if n > 1 && rayon::current_thread_index().is_none() {
            unit_pts.par_iter().map(eval_sample).collect()
        } else {
            unit_pts.iter().map(eval_sample).collect()
        };

    let mut done = 0usize;
    let mut exact_builds = 0usize;
    let mut watertight_surfaces = 0usize;
    let mut zero_inverted_tet_meshes = 0usize;
    let mut sum_rebuild_ms = 0.0_f64;
    let mut sum_surface_ms = 0.0_f64;
    let mut sum_tet_ms = 0.0_f64;

    for (exact, watertight, zero_inv, rebuild_ms, surface_ms, tet_ms) in sample_results.into_iter().flatten() {
        done += 1;
        if exact {
            exact_builds += 1;
        }
        if watertight {
            watertight_surfaces += 1;
        }
        if zero_inv {
            zero_inverted_tet_meshes += 1;
        }
        sum_rebuild_ms += rebuild_ms;
        sum_surface_ms += surface_ms;
        sum_tet_ms += tet_ms;
    }

    let denom = done.max(1) as f64;
    (
        done,
        exact_builds,
        watertight_surfaces,
        zero_inverted_tet_meshes,
        sum_rebuild_ms / denom,
        sum_surface_ms / denom,
        sum_tet_ms / denom,
    )
}

// ------------------------------------------------------------------------------------ 2. topopt_implicit_housing

pub(super) fn run_topopt_implicit_housing(
    p: &P<'_>,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: Option<&dyn Fn(f64, &str)>,
    log: &mut dyn FnMut(&str),
) -> Result<(), String> {
    let comp = p.comp.name.as_str();
    let tp = TopoptImplicitHousingParams::try_read(p)?;
    let kind_str = tp.assembly_kind;
    let custom_mode_str = tp.custom_param_mode;
    let method_str = tp.search_method;
    let max_evals = tp.max_evals.clamp(4, 300) as usize;
    let init_doe = tp.init_doe.clamp(2, max_evals as i64) as usize;
    let sigma_allow_mpa = tp.sigma_allow_mpa;
    let enable_modal = tp.enable_modal != 0;
    let f1_min_hz = tp.f1_min_hz;
    let mesh_size_mm = tp.mesh_size_mm;
    let rebuild_bench_samples = tp.rebuild_bench_samples.clamp(0, 200) as usize;
    let run_uq = bool_or_num(p, "run_uq", tp.run_uq);
    let verify_tet10 = bool_or_num(p, "verify_tet10", tp.verify_tet10);

    let is_gearbox = kind_str.starts_with("Ribbed Gearbox");
    let is_custom_cad = kind_str.starts_with("Custom CAD");
    let connected_part = find_connected_part(p.project, p.comp.id, "part", &["fe_solid"]);
    let ext_3d = connected_part.map(|pt| extract_implicit_3d_from_map(p.project, p.case, pt));
    let tpms_specific_load_n = connected_part.and_then(|pt| {
        let mut sum = 0.0_f64;
        for w in find_wired_bcs(p.project, pt.id) {
            if w.comp.kind == "force" {
                let tag = format!("{} {}", w.part_iface, w.comp.name).to_ascii_lowercase();
                if tag.contains("tip") || tag.contains("panel") || tag.contains("tpms") {
                    let d = eval_vec3(p.project, p.case, w.comp, "dir");
                    let mag = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    if mag.is_finite() && mag > 0.0 {
                        sum += mag;
                    }
                }
            }
        }
        (sum > 0.0).then_some(sum)
    });

    let search_method = parse_search_method(&method_str);
    let enable_polish = matches!(search_method, TopOptSearchMethod::HybridBoThenAdjoint);
    let cfg = TopOptStudyConfig {
        mode: if is_gearbox {
            TopOptMode::ImplicitMmv
        } else if is_custom_cad {
            if custom_mode_str.contains("TPMS") {
                TopOptMode::GradedTpms
            } else if custom_mode_str.contains("Capsules") {
                TopOptMode::ImplicitMmv
            } else {
                TopOptMode::ImplicitLevelSet
            }
        } else {
            TopOptMode::GradedTpms
        },
        method: search_method,
        max_evals,
        init_doe,
        batch_size: 4,
        seed: 73,
        enable_stage0_rejection: true,
        polish_best: enable_polish,
        polish_max_evals: if enable_polish { 8 } else { 0 },
        run_tolerance_uq: run_uq,
        uq_samples: if run_uq { 10 } else { 0 },
        uq_rel_sigma: 0.02,
        store_snapshots: true,
    };

    if let Some(cb) = progress {
        cb(0.10, "Running 3D implicit assembly topology optimization");
    }

    let mut gb_prob_opt: Option<GearboxHousingTopOpt> = None;
    let mut tpms_prob_opt: Option<GradedTpmsPanelTopOpt> = None;
    let mut custom_prob_opt: Option<CustomSolid3DTopOpt> = None;
    let mut study = if is_gearbox {
        let mut prob = GearboxHousingTopOpt::default();
        if let Some(ref ext) = ext_3d {
            if ext.e_pa.is_finite() && ext.e_pa > 0.0 {
                prob.e_pa = ext.e_pa;
            }
            if ext.nu.is_finite() && ext.nu > 0.0 && ext.nu < 0.499 {
                prob.nu = ext.nu;
            }
            if ext.rho_kg_m3.is_finite() && ext.rho_kg_m3 > 0.0 {
                prob.rho_kg_m3 = ext.rho_kg_m3;
            }
            if let Some(fr) = ext.bearing_radial_load_n
                && fr.is_finite()
                && fr > 0.0
            {
                prob.bearing_radial_load_n = fr;
            }
            if let Some(fa) = ext.bearing_axial_load_n
                && fa.is_finite()
                && fa > 0.0
            {
                prob.bearing_axial_load_n = fa;
            }
            log(&format!(
                "{comp}: connected part '{}' (E = {:.1} GPa, nu = {:.3}, rho = {:.0} kg/m^3, {} support(s), F_rad = {:.0} N, F_ax = {:.0} N)",
                ext.part_name,
                prob.e_pa * 1e-9,
                prob.nu,
                prob.rho_kg_m3,
                ext.support_count,
                prob.bearing_radial_load_n,
                prob.bearing_axial_load_n,
            ));
        }
        prob.sigma_allow_pa = sigma_allow_mpa * 1e6;
        prob.enable_modal_stage = enable_modal;
        prob.min_freq_hz = f1_min_hz;
        // Align with GearboxHousingTopOpt::run_stage1 effective clamps ([9, 16] mm size, [6, 0.72*size] mm min_size).
        prob.mesh_size_m = (mesh_size_mm * 1e-3).clamp(0.009, 0.016);
        prob.mesh_min_size_m = (0.72 * prob.mesh_size_m).clamp(0.0060, 0.72 * prob.mesh_size_m);
        prob.mesh_refine_passes = if prob.mesh_size_m <= 0.012 { 1 } else { 0 };
        let s = run_topopt_study(&prob, &cfg, cancel, None)?;
        gb_prob_opt = Some(prob);
        s
    } else if is_custom_cad {
        let ext_solid = extract_solid_3d_from_map_case(p.project, p.case, p.comp.id).ok();
        let cad_domain = ext_solid
            .as_ref()
            .and_then(|e| e.cad_sdf.clone())
            .or_else(|| {
                ext_solid
                    .as_ref()
                    .and_then(|e| e.cad_assembly_name.as_deref())
                    .and_then(|aid| cad_assembly_to_multiregion_sdf_3d(p.project, aid, [28, 24, 20]).ok())
            })
            .or_else(|| {
                p.project
                    .assemblies
                    .first()
                    .and_then(|a| cad_assembly_to_multiregion_sdf_3d(p.project, &a.name, [28, 24, 20]).ok())
            })
            .unwrap_or_else(|| {
                let (lo, hi) = ext_solid
                    .as_ref()
                    .map(|e| (e.bounds_lo, e.bounds_hi))
                    .unwrap_or(([0.0, 0.0, 0.0], [0.12, 0.04, 0.05]));
                let cen = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
                let he = [
                    0.5 * (hi[0] - lo[0]).abs().max(0.01),
                    0.5 * (hi[1] - lo[1]).abs().max(0.01),
                    0.5 * (hi[2] - lo[2]).abs().max(0.01),
                ];
                CadDomainSdf3D {
                    sdf: MultiRegionImplicit3D::new(vec![ImplicitRegion3D {
                        id: 1,
                        name: "design_envelope".into(),
                        role: DomainRole::DesignZone,
                        sdf: Implicit3D::Box { center: cen, half_extents: he },
                        bbox: [lo, hi],
                    }]),
                    bbox: [lo, hi],
                    volume_m3: 8.0 * he[0] * he[1] * he[2],
                    part_names: vec!["design_envelope".into()],
                }
            });
        let span = (cad_domain.bbox[1][0] - cad_domain.bbox[0][0])
            .max(cad_domain.bbox[1][1] - cad_domain.bbox[0][1])
            .max(cad_domain.bbox[1][2] - cad_domain.bbox[0][2])
            .max(0.02);
        let param_mode = if custom_mode_str.contains("TPMS") {
            let cell = (0.28 * span).clamp(0.012, 0.040);
            CustomSolid3DParamMode::GradedTpmsInfill {
                kind: TpmsKind::Gyroid,
                cell_size: [cell, cell, cell],
                shell_thickness_bounds: (0.0018, (0.06 * span).max(0.0045)),
                strut_thickness_bounds: (0.0018, (0.06 * span).max(0.0045)),
                blend_k: (0.015 * span).clamp(0.001, 0.004),
            }
        } else if custom_mode_str.contains("Capsules") {
            CustomSolid3DParamMode::ParametricCapsules {
                n_capsules: 2,
                radius_bounds: ((0.04 * span).max(0.003), (0.18 * span).max(0.012)),
                blend_k: (0.02 * span).clamp(0.001, 0.005),
            }
        } else {
            let b_amp = (0.12 * span).clamp(0.004, 0.03);
            CustomSolid3DParamMode::BSplineVoid {
                grid: [3, 2, 2],
                coeff_bounds: (-b_amp, b_amp),
                blend_k: (0.02 * span).clamp(0.001, 0.005),
            }
        };
        let bc_spec = ext_solid
            .as_ref()
            .map(|e| e.bc_spec.clone())
            .filter(|bc| !bc.fixed_zones.is_empty() || !bc.load_zones.is_empty())
            .unwrap_or_else(|| CustomSolid3DBcSpec {
                fixed_zones: vec![(
                    CustomSolid3DZone::PlaneSlice { axis: 0, coord: cad_domain.bbox[0][0], tol: 0.06 * span },
                    "Fixed Mount".into(),
                )],
                load_zones: vec![CustomSolid3DLoadZone {
                    zone: CustomSolid3DZone::PlaneSlice { axis: 0, coord: cad_domain.bbox[1][0], tol: 0.08 * span },
                    force_n: [0.0, 0.0, -1000.0],
                    label: "Tip Load".into(),
                }],
            });
        let mut prob = CustomSolid3DTopOpt::from_cad_domain(
            format!("Custom CAD 3D ({custom_mode_str})"),
            cad_domain,
            param_mode,
            bc_spec,
        );
        if let Some(ref es) = ext_solid {
            prob.e_pa = es.e0.max(1.0);
            prob.nu = es.nu.clamp(0.01, 0.49);
            prob.rho_kg_m3 = es.rho.max(1.0);
            log(&format!(
                "{comp}: connected 3D CAD part '{}' ({} support(s), {} load(s), E = {:.1} GPa, rho = {:.0} kg/m^3)",
                es.part_name,
                es.supports.len(),
                es.forces.len(),
                prob.e_pa * 1e-9,
                prob.rho_kg_m3
            ));
        }
        prob.sigma_allow_pa = sigma_allow_mpa * 1e6;
        if enable_modal {
            prob.min_freq_hz = Some(f1_min_hz);
        }
        prob.mesh_size_m = (mesh_size_mm * 1e-3).clamp(0.003, 0.025);
        prob.mesh_min_size_m = (0.72 * prob.mesh_size_m).clamp(0.002, 0.72 * prob.mesh_size_m);
        prob.mesh_refine_passes = 0;
        let s = run_topopt_study(&prob, &cfg, cancel, None)?;
        custom_prob_opt = Some(prob);
        s
    } else {
        let tpms_kind = if kind_str.contains("Schwarz") {
            TpmsKind::SchwarzP
        } else if kind_str.contains("Diamond") {
            TpmsKind::Diamond
        } else {
            TpmsKind::Gyroid
        };
        let mut prob = GradedTpmsPanelTopOpt::default();
        prob.name = kind_str.clone();
        prob.tpms_kind = tpms_kind;
        if let Some(ref ext) = ext_3d {
            if ext.e_pa.is_finite() && ext.e_pa > 0.0 {
                prob.e_pa = ext.e_pa;
            }
            if ext.nu.is_finite() && ext.nu > 0.0 && ext.nu < 0.499 {
                prob.nu = ext.nu;
            }
            if ext.rho_kg_m3.is_finite() && ext.rho_kg_m3 > 0.0 {
                prob.rho_kg_m3 = ext.rho_kg_m3;
            }
            if let Some(f_tpms) = tpms_specific_load_n {
                prob.load_n = f_tpms;
            } else if let Some(f_tot) = ext.total_load_n
                && f_tot.is_finite()
                && f_tot > 0.0
            {
                let has_bearing_tag = connected_part.is_some_and(|part| {
                    find_wired_bcs(p.project, part.id).iter().any(|w| {
                        w.comp.kind == "force"
                            && (w.comp.name.to_ascii_lowercase().contains("gear")
                                || w.comp.name.to_ascii_lowercase().contains("bearing")
                                || w.part_iface.to_ascii_lowercase().contains("bearing"))
                    })
                });
                if !has_bearing_tag {
                    prob.load_n = f_tot;
                } else {
                    log(&format!(
                        "{comp}: wired bearing/gear loads belong to the gearbox case; keeping TPMS cantilever panel load F_panel = {:.0} N",
                        prob.load_n
                    ));
                }
            }
            log(&format!(
                "{comp}: connected part '{}' (E = {:.1} GPa, nu = {:.3}, rho = {:.0} kg/m^3, {} support(s), F_panel = {:.0} N)",
                ext.part_name,
                prob.e_pa * 1e-9,
                prob.nu,
                prob.rho_kg_m3,
                ext.support_count,
                prob.load_n,
            ));
        }
        prob.sigma_allow_pa = sigma_allow_mpa * 1e6;
        // Scale gearbox-nominal mesh_size_mm (14 mm default -> 3.92 mm) into GradedTpmsPanelTopOpt::run_stage1
        // effective clamps ([2.8, 4.2] mm size, [2.0, 0.72*size] mm min_size).
        prob.mesh_size_m = (mesh_size_mm * 1e-3 * 0.28).clamp(0.0028, 0.0042);
        prob.mesh_min_size_m = (0.72 * prob.mesh_size_m).clamp(0.0020, 0.72 * prob.mesh_size_m);
        let s = run_topopt_study(&prob, &cfg, cancel, None)?;
        tpms_prob_opt = Some(prob);
        s
    };

    if cancel.load(Ordering::Relaxed) {
        return Err(crate::exec::STOPPED.into());
    }

    // Replace the coarse Stage-0 preview mesh on the winning candidate with the high-resolution
    // faired surface mesh and 3D von Mises stress vertex coloring, and link any project CAD assembly.
    let linked_cad_id = ext_3d
        .as_ref()
        .and_then(|e| e.cad_assembly_name.clone())
        .or_else(|| p.project.assemblies.first().map(|a| a.name.clone()));
    let winner_idx = study.best_feasible_index.or_else(|| {
        study
            .candidates
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                b.highest_stage_reached
                    .cmp(&a.highest_stage_reached)
                    .then_with(|| a.max_violation.total_cmp(&b.max_violation))
            })
            .map(|(idx, _)| idx)
    });
    let mut tet10_report: Option<AssemblyHighFidelityReport> = None;
    if let Some(idx) = winner_idx {
        let theta = study.candidates[idx].theta.clone();
        if !theta.is_empty() {
            if verify_tet10 {
                if let Some(cb) = progress {
                    cb(0.78, "Verifying winning 3D candidate with quadratic Tet10 FEA");
                }
                let hf_res = if let Some(ref gb) = gb_prob_opt {
                    gb.verify_candidate_high_fidelity_tet10(&theta, cancel)
                } else if let Some(ref tpms) = tpms_prob_opt {
                    tpms.verify_candidate_high_fidelity_tet10(&theta, cancel)
                } else if let Some(ref cust) = custom_prob_opt {
                    cust.verify_candidate_high_fidelity_tet10(&theta, cancel)
                } else {
                    Err("no 3D implicit evaluator available for Tet10 verification".into())
                };
                match hf_res {
                    Ok(rep) => {
                        if let Some(ref prev) = rep.surface_preview {
                            let snap = study.candidates[idx].snapshot.get_or_insert_with(TopologySnapshot::default);
                            snap.summary_metrics.insert("tet10_max_von_mises_mpa".into(), rep.max_von_mises_mpa);
                            snap.summary_metrics.insert("tet10_compliance_j".into(), rep.compliance_j);
                            snap.summary_metrics.insert("tet10_max_disp_mm".into(), rep.max_disp_mm);
                            snap.mesh_3d = Some(prev.clone());
                        }
                        tet10_report = Some(rep);
                    }
                    Err(e) => {
                        log(&format!("{comp}: Tet10 verification skipped/failed: {e}"));
                    }
                }
            }
            if tet10_report.is_none() {
                if let Some(cb) = progress {
                    cb(0.80, "Extracting high-resolution faired 3D mesh & stress overlay");
                }
                let hi_res = if let Some(ref gb) = gb_prob_opt {
                    gb.eval_winner_high_res_preview(&theta)
                } else if let Some(ref tpms) = tpms_prob_opt {
                    tpms.eval_winner_high_res_preview(&theta)
                } else {
                    None
                };
                if let Some((hi_mesh, extra_summary)) = hi_res {
                    let snap = study.candidates[idx].snapshot.get_or_insert_with(TopologySnapshot::default);
                    for (k, v) in extra_summary {
                        snap.summary_metrics.insert(k, v);
                    }
                    snap.mesh_3d = Some(hi_mesh);
                }
            }
        }
        if let Some(ref cad_id) = linked_cad_id
            && let Some(ref mut snap) = study.candidates[idx].snapshot
        {
            snap.cad_assembly_id = Some(cad_id.clone());
        }
    }
    if let Some(ref cad_id) = linked_cad_id
        && let Some(ref mut base) = study.baseline_candidate
        && let Some(ref mut snap) = base.snapshot
    {
        snap.cad_assembly_id = Some(cad_id.clone());
    }

    let base_cand = study.baseline_candidate.as_ref();
    let best_cand = select_winner(&study);
    let feasible_count = study.candidates.iter().filter(|c| c.feasible).count();
    let pareto_count = study.pareto_indices.len();

    // Read physical mass & compliance strictly from stage metrics (never from penalized fallback objectives).
    let baseline_mass = base_cand
        .and_then(|c| {
            c.objectives.first().copied().filter(|v| v.is_finite()).or_else(|| c.metrics.get("mass_kg").copied())
        })
        .unwrap_or(f64::NAN);
    let best_mass = best_cand
        .and_then(|c| {
            c.objectives.first().copied().filter(|v| v.is_finite()).or_else(|| c.metrics.get("mass_kg").copied())
        })
        .unwrap_or(f64::NAN);
    let mass_red_pct = if baseline_mass.is_finite() && best_mass.is_finite() && baseline_mass > 1e-12 {
        100.0 * (baseline_mass - best_mass) / baseline_mass
    } else {
        0.0
    };
    let best_comp = best_cand.and_then(|c| c.metrics.get("compliance_j").copied()).unwrap_or(f64::NAN);
    let max_vm_mpa = best_cand.and_then(|c| c.metrics.get("max_von_mises_mpa").copied()).unwrap_or(f64::NAN);

    if feasible_count == 0 {
        let stage_reached = best_cand.map(|c| c.highest_stage_reached).unwrap_or(0);
        let viol = best_cand.map(|c| c.max_violation).unwrap_or(f64::NAN);
        log(&format!(
            "{comp}: warning: 0 feasible candidates found in {} evals (best candidate reached stage {stage_reached}, max_violation = {viol:.3e})",
            study.total_evals
        ));
    }

    let (bench_n, exact_builds, watertight_surfaces, zero_inv_tets) = if rebuild_bench_samples > 0 {
        if let Some(cb) = progress {
            cb(0.85, "Running lights-out 3D SDF rebuild & watertightness benchmark");
        }
        if is_gearbox {
            let rep = run_lights_out_rebuild_benchmark(rebuild_bench_samples);
            push_metric(res, comp, "mean_rebuild_ms", rep.mean_rebuild_ms, "ms");
            push_metric(res, comp, "mean_surface_ms", rep.mean_surface_ms, "ms");
            push_metric(res, comp, "mean_tet_mesh_ms", rep.mean_tet_mesh_ms, "ms");
            (rep.n_samples, rep.exact_builds, rep.watertight_surfaces, rep.zero_inverted_tet_meshes)
        } else if let Some(tpms_prob) = &tpms_prob_opt {
            let (done, eb, wt, zit, mr, ms, mt) = run_tpms_rebuild_benchmark(tpms_prob, rebuild_bench_samples, cancel);
            push_metric(res, comp, "mean_rebuild_ms", mr, "ms");
            push_metric(res, comp, "mean_surface_ms", ms, "ms");
            push_metric(res, comp, "mean_tet_mesh_ms", mt, "ms");
            (done, eb, wt, zit)
        } else {
            (0, study.rebuild_success_count, study.rebuild_success_count, 0)
        }
    } else {
        let zit = study.candidates.iter().filter(|c| c.metrics.get("inverted_tets").copied() == Some(0.0)).count();
        (0, study.rebuild_success_count, study.rebuild_success_count, zit)
    };

    push_metric(res, comp, "rebuild_bench_samples", bench_n as f64, "-");
    push_metric(res, comp, "zero_inverted_tet_meshes", zero_inv_tets as f64, "-");
    push_metric(res, comp, "baseline_mass_kg", baseline_mass, "kg");
    push_metric(res, comp, "best_mass_kg", best_mass, "kg");
    push_metric(res, comp, "mass_reduction_pct", mass_red_pct, "%");
    push_metric(res, comp, "best_compliance_j", best_comp, "J");
    push_metric(res, comp, "max_von_mises_mpa", max_vm_mpa, "MPa");
    push_metric(res, comp, "feasible_count", feasible_count as f64, "-");
    push_metric(res, comp, "pareto_count", pareto_count as f64, "-");
    push_metric(res, comp, "exact_builds", exact_builds as f64, "-");
    push_metric(res, comp, "watertight_surfaces", watertight_surfaces as f64, "-");

    if let Some(f1) = best_cand.and_then(|c| c.metrics.get("f1_hz").copied()) {
        push_metric(res, comp, "f1_hz", f1, "Hz");
        push_scalar_channel(res, comp, "f1_hz", "Hz", f1);
    }
    if let Some(ref uq) = study.uq_report {
        push_metric(res, comp, "uq_feasibility_rate", uq.feasible_rate, "-");
        push_metric(res, comp, "uq_reliability_beta", uq.reliability_beta, "-");
        push_scalar_channel(res, comp, "uq_feasibility_rate", "-", uq.feasible_rate);
    }
    if let Some(ref rep) = tet10_report {
        push_metric(res, comp, "tet10_max_von_mises_mpa", rep.max_von_mises_mpa, "MPa");
        push_metric(res, comp, "tet10_compliance_j", rep.compliance_j, "J");
        push_metric(res, comp, "tet10_max_disp_mm", rep.max_disp_mm, "mm");
        push_scalar_channel(res, comp, "tet10_max_von_mises_mpa", "MPa", rep.max_von_mises_mpa);
        if let Some(&f1) = rep.modal_freqs_hz.first() {
            push_metric(res, comp, "tet10_f1_hz", f1, "Hz");
            push_scalar_channel(res, comp, "tet10_f1_hz", "Hz", f1);
        }
        log(&format!(
            "{comp}: Tet10 verification ({} elems, {} nodes, {} inv): compliance = {:.4e} J, max_vm = {:.1} MPa, max_disp = {:.3} mm",
            rep.n_elems, rep.n_nodes, rep.inverted_tets, rep.compliance_j, rep.max_von_mises_mpa, rep.max_disp_mm
        ));
    }

    push_scalar_channel(res, comp, "best_mass_kg", "kg", best_mass);
    push_scalar_channel(res, comp, "best_compliance_j", "J", best_comp);
    push_scalar_channel(res, comp, "max_von_mises_mpa", "MPa", max_vm_mpa);
    push_scalar_channel(res, comp, "exact_builds", "-", exact_builds as f64);
    push_scalar_channel(res, comp, "watertight_surfaces", "-", watertight_surfaces as f64);

    if study.convergence_best_obj0.len() >= 2 {
        let evs: Vec<f64> = study.convergence_best_obj0.iter().map(|&(e, _)| e as f64).collect();
        let ms: Vec<f64> = study.convergence_best_obj0.iter().map(|&(_, v)| v).collect();
        push_curve(res, comp, "best feasible mass", "evaluation", "-", "kg", evs, ms);
    }
    if study.pareto_indices.len() >= 2 {
        let mut pts: Vec<(f64, f64)> = study
            .pareto_indices
            .iter()
            .filter_map(|&idx| {
                let c = &study.candidates[idx];
                if c.objectives.len() >= 2 { Some((c.objectives[0], c.objectives[1])) } else { None }
            })
            .collect();
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (px, py): (Vec<f64>, Vec<f64>) = pts.into_iter().unzip();
        push_curve(res, comp, "Pareto front (compliance vs mass)", "mass", "kg", "J", px, py);
    }

    if let Some(snap) =
        best_cand.and_then(|c| c.snapshot.as_ref()).or_else(|| base_cand.and_then(|c| c.snapshot.as_ref()))
    {
        if let Some(field) =
            snapshot_to_field(comp, format!("2D mid-plane section ({})", snap.primary_label), "-", snap, false)
        {
            res.pde_fields.push(field);
        }
        if let Some(mesh_3d) = &snap.mesh_3d {
            push_static_3d_visual(res, p.comp.id, mesh_3d);
        }
    }

    let comp_str = if best_comp.is_finite() { format!("{best_comp:.4e} J") } else { "N/A".into() };
    let vm_str = if max_vm_mpa.is_finite() { format!("{max_vm_mpa:.1} MPa") } else { "N/A".into() };
    log(&format!(
        "{comp}: {kind_str} ({} evals, {feasible_count} feasible, {pareto_count} Pareto): mass {baseline_mass:.3} -> {best_mass:.3} kg ({mass_red_pct:+.1}%), compliance {comp_str}, stress {vm_str}, rebuilds {exact_builds} (watertight {watertight_surfaces}, zero_inv_tets {zero_inv_tets})",
        study.total_evals
    ));
    res.topopt = Some(study);
    Ok(())
}
