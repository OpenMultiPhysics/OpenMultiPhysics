//! Model-map runners for `topopt_wave` (RF/acoustic Helmholtz) and `topopt_solid_3d`.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::fe::{ElemShape, Mesh};
use crate::params::P;
use crate::pde::solid::mat::PlaneKind;
use crate::run::CaseResult;
use crate::topopt::eval_solid::{
    BucklingAggregation, SolidFemWorkspace, SolidSolverCache, SolidSolverOptions, StiffnessInterpolation,
    eval_buckling_unstructured,
};
use crate::topopt::eval_wave::{
    AcousticBoundaryConfig, AcousticTopOptProblem, RfTopOptProblem, SparseComplexCache, WaveFilterKind,
    eval_acoustic_objective, eval_rf_objective, solve_acoustic_topopt, solve_rf_topopt,
};
use crate::topopt::map_extract::{extract_solid_3d_from_map_case, extract_wave_from_map};
use crate::topopt::mma::{
    BetaSchedule, BuildDirection, DrawDirectionFilter, DrawMode, LangelaarAmFilter, LocalVolumeCapFilter,
    VirtualPoissonVoidConstraint,
};
use crate::topopt::{
    ConstraintMargin, DensityFilterHook, TopOptAnnotation3D, TopOptConfig, TopOptFilter, TopOptProblem, TopOptSolver,
    TopOptUpdater, TopologySnapshot, VolumeField3D, build_surface_mesh_preview_multi, extract_density_contours_2d,
    solve_topopt_with_config,
};

use super::fluid_cht::{
    extract_padded_voxel_surface_3d, parse_build_direction, parse_iso_method, sample_voxel_3d_trilinear,
};
use super::helpers::{
    acoustic_wave_annotations, attach_extruded_3d_preview, build_continuum_study_result, col_to_row_major,
    grid_row_major_to_field, push_curve, push_metric, push_scalar_channel, push_static_3d_visual, rf_wave_annotations,
    row_to_col_major, snapshot_to_field,
};
use super::params::{TopoptSolid3dParams, TopoptWaveParams, bool_or_num};

// ------------------------------------------------------------------------------------ 5. topopt_wave

pub(super) fn run_topopt_wave(
    p: &P<'_>,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: Option<&dyn Fn(f64, &str)>,
    log: &mut dyn FnMut(&str),
) -> Result<(), String> {
    let t0 = Instant::now();
    let comp = p.comp.name.as_str();
    let tp = TopoptWaveParams::try_read(p)?;
    let prob_str = tp.problem;
    let nx = tp.nx.clamp(12, 120) as usize;
    let ny = tp.ny.clamp(6, 80) as usize;
    let vol_frac = tp.vol_frac.clamp(0.05, 0.98);
    let max_iter = tp.max_iter.clamp(2, 200) as usize;

    if cancel.load(Ordering::Relaxed) {
        return Err(crate::exec::STOPPED.into());
    }
    if let Some(cb) = progress {
        cb(0.10, "Running complex-Helmholtz UPML wave inverse design");
    }

    let ext_wave = extract_wave_from_map(p.project, p.case, p.comp);

    if prob_str.starts_with("RF ") {
        let is_bend = prob_str.contains("Dielectric Bend");
        let mut prob = if prob_str.contains("Mode Converter") {
            RfTopOptProblem::wr90_mode_converter(&[15.0e9], 1, 2)
        } else if is_bend {
            let f_1550nm = 299_792_458.0 / 1.55e-6;
            RfTopOptProblem::dielectric_bend_90(&[f_1550nm], 12.0)
        } else {
            RfTopOptProblem::wr90_bandpass_filter(&[10.0e9], &[8.2e9, 11.5e9])
        };

        if let Some(ref rf) = ext_wave.rf {
            if is_bend {
                if rf.width_a.is_finite() && rf.width_a > 0.0 && rf.width_a <= 1e-3 {
                    prob.width = rf.width_a;
                    if rf.length_l.is_finite() && rf.length_l > 0.0 && rf.length_l <= 1e-3 {
                        prob.length = rf.length_l;
                    }
                    if rf.eps_r.is_finite() && rf.eps_r > 1.05 {
                        prob.eps_solid = rf.eps_r;
                        for reg in &mut prob.fixed_regions {
                            reg.eps_r = rf.eps_r;
                        }
                    }
                }
            } else {
                if rf.width_a.is_finite() && rf.width_a > 1e-6 {
                    prob.width = rf.width_a;
                }
                if rf.length_l.is_finite() && rf.length_l > 1e-6 {
                    prob.length = rf.length_l;
                }
                if rf.eps_r.is_finite() && rf.eps_r > 1.05 {
                    prob.eps_solid = rf.eps_r;
                }
            }
            log(&format!(
                "{comp}: connected RF waveguide '{}' (a = {:.3e} m, L = {:.3e} m, eps_r = {:.2}, mode = {}, pol = {})",
                rf.name, prob.width, prob.length, prob.eps_solid, rf.mode, rf.polarization,
            ));
        }

        if is_bend {
            let n_sq = nx.min(ny.max(16)).clamp(14, 48);
            prob.nx_phys = n_sq;
            prob.ny_phys = n_sq;
        } else {
            prob.nx_phys = nx;
            prob.ny_phys = ny;
            let dx = prob.length / nx as f64;
            let p1 = 3usize;
            let p2 = 3usize;
            prob.port1_offset_cells = p1;
            prob.port2_offset_cells = p2;
            let x0 = (4.0 * dx).max(0.20 * prob.length).min(0.40 * prob.length);
            let x1 = ((nx - 4) as f64 * dx).min(0.80 * prob.length).max(0.60 * prob.length);
            prob.design_box = [x0, x1, 0.0, prob.width];
        }
        let dx = prob.length / prob.nx_phys as f64;
        prob.opt.max_iter = max_iter;
        prob.opt.max_vol_frac = Some(vol_frac);
        prob.opt.init_rho = (0.85 * vol_frac).clamp(0.15, 0.85);
        prob.opt.filter = WaveFilterKind::Cone { r_min: 1.5 * dx };
        let wave_beta_max = if max_iter >= 35 { 24.0 } else { 16.0 };
        prob.opt.beta_schedule = BetaSchedule {
            beta_init: 1.0,
            beta_max: wave_beta_max,
            factor: 2.0,
            step_iters: (max_iter / 4).max(4),
            start_iter: (max_iter / 5).max(3),
        };

        let sol = solve_rf_topopt(&prob)?;
        if cancel.load(Ordering::Relaxed) {
            return Err(crate::exec::STOPPED.into());
        }
        let fallback_eval;
        let (init_samples, init_obj) = if !sol.initial_samples.is_empty() {
            (sol.initial_samples.as_slice(), sol.objective_history.first().copied().unwrap_or(sol.objective))
        } else {
            let mut cache = SparseComplexCache::new();
            let rho_init = vec![prob.opt.init_rho; sol.physical_rho.len()];
            fallback_eval = eval_rf_objective(&prob, &rho_init, false, &mut cache)?;
            (fallback_eval.samples.as_slice(), fallback_eval.objective)
        };

        let init_s21_sq = init_samples.first().map(|s| s.s21_sq).unwrap_or(0.0);
        let init_s11_sq = init_samples.first().map(|s| s.s11_sq).unwrap_or(0.0);
        let final_s21_sq = sol.samples.first().map(|s| s.s21_sq).unwrap_or(0.0);
        let final_s11_sq = sol.samples.first().map(|s| s.s11_sq).unwrap_or(0.0);

        let iters: Vec<f64> = (1..=sol.objective_history.len()).map(|i| i as f64).collect();
        push_curve(
            res,
            comp,
            "RF inverse-design objective",
            "iteration",
            "-",
            "-",
            iters,
            sol.objective_history.clone(),
        );

        push_metric(res, comp, "initial_s21_sq", init_s21_sq, "-");
        push_metric(res, comp, "final_s21_sq", final_s21_sq, "-");
        push_metric(res, comp, "initial_s11_sq", init_s11_sq, "-");
        push_metric(res, comp, "final_s11_sq", final_s11_sq, "-");
        push_metric(res, comp, "initial_objective", init_obj, "-");
        push_metric(res, comp, "final_objective", sol.objective, "-");
        push_metric(res, comp, "volume_fraction", sol.volume_fraction, "-");
        push_metric(res, comp, "iterations", sol.iterations as f64, "-");

        push_scalar_channel(res, comp, "final_s21_sq", "-", final_s21_sq);
        push_scalar_channel(res, comp, "final_s11_sq", "-", final_s11_sq);
        push_scalar_channel(res, comp, "final_objective", "-", sol.objective);

        // Reconstruct physical 2D relative permittivity grids (row-major: iy * nx_phys + ix).
        let nx_p = prob.nx_phys;
        let ny_p = prob.ny_phys;
        let mut base_eps = vec![prob.eps_void; nx_p * ny_p];
        let dy = prob.width / ny_p as f64;
        for iy in 0..ny_p {
            let yc = (iy as f64 + 0.5) * dy;
            for ix in 0..nx_p {
                let xc = (ix as f64 + 0.5) * dx;
                for reg in &prob.fixed_regions {
                    if xc >= reg.x_min && xc <= reg.x_max && yc >= reg.y_min && yc <= reg.y_max {
                        base_eps[iy * nx_p + ix] = reg.eps_r;
                    }
                }
            }
        }
        let build_rf_eps_grid = |rho_vec: &[f64]| -> Vec<f64> {
            let mut g = base_eps.clone();
            for (&(ix_tot, iy_tot), &rho) in sol.design_elem_indices.iter().zip(rho_vec) {
                if ix_tot >= prob.pml_x_cells && iy_tot >= prob.pml_y_cells {
                    let ix = ix_tot - prob.pml_x_cells;
                    let iy = iy_tot - prob.pml_y_cells;
                    if ix < nx_p && iy < ny_p {
                        g[iy * nx_p + ix] = prob.eps_void + rho * (prob.eps_solid - prob.eps_void);
                    }
                }
            }
            g
        };

        let eps_grid = build_rf_eps_grid(&sol.physical_rho);
        let bbox = ([0.0, 0.0], [prob.length, prob.width]);
        let iso_eps = 0.5 * (prob.eps_void + prob.eps_solid);
        let final_eps_col = row_to_col_major(nx_p, ny_p, &eps_grid);
        let final_contours =
            extract_density_contours_2d(bbox, nx_p, ny_p, &final_eps_col, iso_eps, "dielectric_structure");

        let mut overlays = BTreeMap::new();
        let mid_sample = sol.samples.get(sol.samples.len() / 2);
        let (emag_opt, re_ez_opt) = if let Some(ms) = mid_sample
            && ms.mag_field.len() == nx_p * ny_p
            && ms.re_field.len() == nx_p * ny_p
        {
            (Some(ms.mag_field.clone()), Some(ms.re_field.clone()))
        } else {
            let nny_tot = sol.ny_total + 1;
            if !sol.field.is_empty() && sol.field.len() == (sol.nx_total + 1) * nny_tot {
                let mut emag = vec![0.0_f64; nx_p * ny_p];
                let mut re_ez = vec![0.0_f64; nx_p * ny_p];
                for px in 0..nx_p {
                    let ix = px + prob.pml_x_cells;
                    for py in 0..ny_p {
                        let iy = py + prob.pml_y_cells;
                        if ix < sol.nx_total && iy < sol.ny_total {
                            let n00 = ix * nny_tot + iy;
                            let n10 = (ix + 1) * nny_tot + iy;
                            let n11 = (ix + 1) * nny_tot + (iy + 1);
                            let n01 = ix * nny_tot + (iy + 1);
                            emag[py * nx_p + px] = 0.25
                                * (sol.field[n00].norm()
                                    + sol.field[n10].norm()
                                    + sol.field[n11].norm()
                                    + sol.field[n01].norm());
                            re_ez[py * nx_p + px] =
                                0.25 * (sol.field[n00].re + sol.field[n10].re + sol.field[n11].re + sol.field[n01].re);
                        }
                    }
                }
                (Some(emag), Some(re_ez))
            } else {
                (None, None)
            }
        };
        if let Some(emag) = emag_opt {
            overlays.insert("field_mag".into(), emag);
        }
        if let Some(re_ez) = re_ez_opt {
            if let Some(f_re) =
                grid_row_major_to_field(comp, "2D Re(E_z) propagating wave", "V/m", bbox, nx_p, ny_p, &re_ez, vec![])
            {
                res.pde_fields.push(f_re);
            }
            overlays.insert("re_ez".into(), re_ez);
        }

        let rf_ann = rf_wave_annotations(&prob);
        let mut snap = TopologySnapshot {
            bbox_2d: bbox,
            grid_nx: nx_p,
            grid_ny: ny_p,
            primary_field: eps_grid,
            primary_label: "eps_r".into(),
            overlay_fields: overlays,
            contours: final_contours,
            summary_metrics: BTreeMap::from([
                ("final_s21_sq".into(), final_s21_sq),
                ("final_s11_sq".into(), final_s11_sq),
                ("volume_fraction".into(), sol.volume_fraction),
            ]),
            annotations_2d: rf_ann.clone(),
            ..Default::default()
        };
        // WR-90 narrow-wall height b = 10.16 mm; proportional slab thickness for photonic bends.
        let rf_extrude_t = if prob_str.contains("Dielectric Bend") { 0.25 * prob.width } else { 0.01016 };
        attach_extruded_3d_preview(
            &mut snap,
            rf_extrude_t,
            [214, 158, 72, 240],
            &prob_str,
            Some(("field_mag", "V/m")),
            res,
            p.comp.id,
        );
        if let Some(f_eps) = snapshot_to_field(comp, "2D relative permittivity eps_r", "-", &snap, false) {
            res.pde_fields.push(f_eps);
        }

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        let mut morph_steps: Vec<(usize, f64, TopologySnapshot)> = Vec::new();
        let n_m = sol.morph_snapshots.len();
        for (idx, (it_id, obj_val, rho_vec)) in sol.morph_snapshots.iter().enumerate() {
            if idx + 1 == n_m {
                break;
            }
            let eg = build_rf_eps_grid(rho_vec);
            let eg_col = row_to_col_major(nx_p, ny_p, &eg);
            let vf_m = rho_vec.iter().sum::<f64>() / rho_vec.len().max(1) as f64;
            let m_snap = TopologySnapshot {
                bbox_2d: bbox,
                grid_nx: nx_p,
                grid_ny: ny_p,
                primary_field: eg,
                primary_label: "eps_r".into(),
                overlay_fields: BTreeMap::new(),
                contours: extract_density_contours_2d(bbox, nx_p, ny_p, &eg_col, iso_eps, "dielectric_structure"),
                summary_metrics: BTreeMap::from([("volume_fraction".into(), vf_m)]),
                annotations_2d: rf_ann.clone(),
                ..Default::default()
            };
            morph_steps.push((*it_id, *obj_val, m_snap));
        }
        if morph_steps.is_empty() {
            let init_rho = vec![prob.opt.init_rho; sol.physical_rho.len()];
            let eg = build_rf_eps_grid(&init_rho);
            let eg_col = row_to_col_major(nx_p, ny_p, &eg);
            let init_snap = TopologySnapshot {
                bbox_2d: bbox,
                grid_nx: nx_p,
                grid_ny: ny_p,
                primary_field: eg,
                primary_label: "eps_r".into(),
                overlay_fields: BTreeMap::new(),
                contours: extract_density_contours_2d(bbox, nx_p, ny_p, &eg_col, iso_eps, "dielectric_structure"),
                summary_metrics: BTreeMap::from([
                    ("final_s21_sq".into(), init_s21_sq),
                    ("final_s11_sq".into(), init_s11_sq),
                    ("volume_fraction".into(), prob.opt.init_rho),
                ]),
                annotations_2d: rf_ann,
                ..Default::default()
            };
            morph_steps.push((0usize, init_obj, init_snap));
        }
        morph_steps.push((sol.iterations.max(1), sol.objective, snap));
        res.topopt = Some(build_continuum_study_result(
            prob_str.clone(),
            "rf_objective",
            "-",
            true,
            &sol.objective_history,
            vec![ConstraintMargin::le("volume_fraction", sol.volume_fraction, vol_frac + 1e-3, "-")],
            BTreeMap::from([("final_s21_sq".into(), final_s21_sq), ("final_s11_sq".into(), final_s11_sq)]),
            morph_steps,
            elapsed_ms,
        ));

        log(&format!(
            "{comp}: {prob_str} ({nx_p}x{ny_p}, Vf={vol_frac:.2}): |S21|^2 {init_s21_sq:.3} -> {final_s21_sq:.3}, |S11|^2 {init_s11_sq:.3} -> {final_s11_sq:.3}, {} iters",
            sol.iterations
        ));
    } else {
        // Acoustic inverse design (Reactive Muffler 2D or Sound Barrier 2D)
        let is_barrier = prob_str.contains("Barrier");
        let mut prob = if is_barrier {
            AcousticTopOptProblem::sound_barrier_2d(&[450.0], vol_frac)
        } else {
            AcousticTopOptProblem::duct_muffler_2d(&[600.0], vol_frac)
        };
        if let Some(ref ac) = ext_wave.acoustic {
            if ac.c_air.is_finite() && ac.c_air > 10.0 {
                prob.c_air = ac.c_air;
            }
            if ac.rho_air.is_finite() && ac.rho_air > 0.01 {
                prob.rho_air = ac.rho_air;
            }
            if !is_barrier {
                if let Some(l) = ac.length
                    && l.is_finite()
                    && (0.05..=20.0).contains(&l)
                {
                    prob.length = l;
                }
                if let Some(h) = ac.height
                    && h.is_finite()
                    && (0.05..=20.0).contains(&h)
                {
                    prob.height = h;
                }
            } else if let (Some(l), Some(h)) = (ac.length, ac.height)
                && l.is_finite()
                && h.is_finite()
                && (0.5..=20.0).contains(&l)
                && (0.5..=20.0).contains(&h)
            {
                let sx = l / prob.length;
                let sy = h / prob.height;
                prob.length = l;
                prob.height = h;
                if let AcousticBoundaryConfig::HalfSpaceBarrier { ref mut source_xy, ref mut listener_box, .. } =
                    prob.boundary
                {
                    source_xy[0] *= sx;
                    source_xy[1] *= sy;
                    listener_box[0] *= sx;
                    listener_box[1] *= sx;
                    listener_box[2] *= sy;
                    listener_box[3] *= sy;
                }
                for bx in &mut prob.design_boxes {
                    bx[0] *= sx;
                    bx[1] *= sx;
                    bx[2] *= sy;
                    bx[3] *= sy;
                }
            }
            log(&format!(
                "{comp}: connected acoustic domain '{}' (c = {:.1} m/s, rho = {:.3} kg/m^3, L = {:.3} m, H = {:.3} m, source = {}, mic = {})",
                ac.name, prob.c_air, prob.rho_air, prob.length, prob.height, ac.has_source, ac.has_mic,
            ));
        }
        prob.nx_phys = nx;
        prob.ny_phys = ny;
        let dx = prob.length / nx as f64;
        if !is_barrier {
            let x0 = (0.25 * prob.length).max(5.0 * dx);
            let x1 = (0.75 * prob.length).min(prob.length - 4.0 * dx);
            prob.design_boxes = vec![[x0, x1, 0.0, prob.height]];
            prob.passive_air_boxes = vec![[x0, x1, 0.30 * prob.height, 0.70 * prob.height]];
        }
        prob.opt.max_iter = max_iter;
        prob.opt.max_vol_frac = Some(vol_frac);
        prob.opt.filter = WaveFilterKind::Cone { r_min: 1.5 * dx };
        let wave_beta_max = if max_iter >= 35 { 24.0 } else { 16.0 };
        prob.opt.beta_schedule = BetaSchedule {
            beta_init: 1.0,
            beta_max: wave_beta_max,
            factor: 2.0,
            step_iters: (max_iter / 4).max(4),
            start_iter: (max_iter / 5).max(3),
        };

        let sol = solve_acoustic_topopt(&prob)?;
        if cancel.load(Ordering::Relaxed) {
            return Err(crate::exec::STOPPED.into());
        }
        let fallback_eval;
        let (init_samples, init_obj) = if !sol.initial_samples.is_empty() {
            (sol.initial_samples.as_slice(), sol.objective_history.first().copied().unwrap_or(sol.objective))
        } else {
            let mut cache = SparseComplexCache::new();
            let rho_init = vec![prob.opt.init_rho; sol.physical_rho.len()];
            fallback_eval = eval_acoustic_objective(&prob, &rho_init, false, &mut cache)?;
            (fallback_eval.samples.as_slice(), fallback_eval.objective)
        };

        let iters: Vec<f64> = (1..=sol.objective_history.len()).map(|i| i as f64).collect();
        push_curve(
            res,
            comp,
            "acoustic inverse-design objective",
            "iteration",
            "-",
            "-",
            iters,
            sol.objective_history.clone(),
        );

        let mut summary = BTreeMap::new();
        if is_barrier {
            let init_spl = init_samples.first().and_then(|s| s.zone_spl_db).unwrap_or(0.0);
            let final_spl = sol.samples.first().and_then(|s| s.zone_spl_db).unwrap_or(0.0);
            let atten_db = init_spl - final_spl;
            push_metric(res, comp, "initial_zone_spl_db", init_spl, "dB");
            push_metric(res, comp, "final_zone_spl_db", final_spl, "dB");
            push_metric(res, comp, "attenuation_db", atten_db, "dB");
            push_scalar_channel(res, comp, "attenuation_db", "dB", atten_db);
            summary.insert("attenuation_db".into(), atten_db);
            log(&format!(
                "{comp}: {prob_str} ({nx}x{ny}, Vf={vol_frac:.2}): zone SPL {init_spl:.2} -> {final_spl:.2} dB (attenuation {atten_db:+.2} dB), {} iters",
                sol.iterations
            ));
        } else {
            let init_tl = init_samples.first().and_then(|s| s.tl_db).unwrap_or(0.0);
            let final_tl = sol.samples.first().and_then(|s| s.tl_db).unwrap_or(0.0);
            push_metric(res, comp, "initial_tl_db", init_tl, "dB");
            push_metric(res, comp, "final_tl_db", final_tl, "dB");
            push_metric(res, comp, "tl_gain_db", final_tl - init_tl, "dB");
            push_scalar_channel(res, comp, "final_tl_db", "dB", final_tl);
            summary.insert("final_tl_db".into(), final_tl);
            log(&format!(
                "{comp}: {prob_str} ({nx}x{ny}, Vf={vol_frac:.2}): TL {init_tl:.2} -> {final_tl:.2} dB ({:+.2} dB gain), {} iters",
                final_tl - init_tl,
                sol.iterations
            ));
        }
        push_metric(res, comp, "volume_fraction", sol.volume_fraction, "-");
        push_metric(res, comp, "iterations", sol.iterations as f64, "-");

        let build_ac_rho_grid = |rho_vec: &[f64]| -> Vec<f64> {
            let mut g = vec![0.0_f64; nx * ny];
            for (&(ix_tot, iy_tot), &rho) in sol.design_elem_indices.iter().zip(rho_vec) {
                if ix_tot >= prob.pml_cells {
                    let ix = ix_tot - prob.pml_cells;
                    let iy = iy_tot;
                    if ix < nx && iy < ny {
                        g[iy * nx + ix] = rho;
                    }
                }
            }
            g
        };

        let rho_grid = build_ac_rho_grid(&sol.physical_rho);
        let bbox = ([0.0, 0.0], [prob.length, prob.height]);
        let final_col = row_to_col_major(nx, ny, &rho_grid);
        let final_contours = extract_density_contours_2d(bbox, nx, ny, &final_col, 0.5, "acoustic_obstacle");

        let mut overlays = BTreeMap::new();
        let mid_sample = sol.samples.get(sol.samples.len() / 2);
        let (pmag_opt, re_p_opt) = if let Some(ms) = mid_sample
            && ms.mag_field.len() == nx * ny
            && ms.re_field.len() == nx * ny
        {
            (Some(ms.mag_field.clone()), Some(ms.re_field.clone()))
        } else {
            let nny_tot = sol.ny_total + 1;
            if !sol.field.is_empty() && sol.field.len() == (sol.nx_total + 1) * nny_tot {
                let mut pmag = vec![0.0_f64; nx * ny];
                let mut re_p = vec![0.0_f64; nx * ny];
                for px in 0..nx {
                    let ix = px + prob.pml_cells;
                    for py in 0..ny {
                        let iy = py;
                        if ix < sol.nx_total && iy < sol.ny_total {
                            let n00 = ix * nny_tot + iy;
                            let n10 = (ix + 1) * nny_tot + iy;
                            let n11 = (ix + 1) * nny_tot + (iy + 1);
                            let n01 = ix * nny_tot + (iy + 1);
                            pmag[py * nx + px] = 0.25
                                * (sol.field[n00].norm()
                                    + sol.field[n10].norm()
                                    + sol.field[n11].norm()
                                    + sol.field[n01].norm());
                            re_p[py * nx + px] =
                                0.25 * (sol.field[n00].re + sol.field[n10].re + sol.field[n11].re + sol.field[n01].re);
                        }
                    }
                }
                (Some(pmag), Some(re_p))
            } else {
                (None, None)
            }
        };
        if let Some(pmag) = pmag_opt {
            overlays.insert("pressure_mag".into(), pmag);
        }
        if let Some(re_p) = re_p_opt {
            if let Some(f_re) =
                grid_row_major_to_field(comp, "2D Re(p) acoustic wave", "Pa", bbox, nx, ny, &re_p, vec![])
            {
                res.pde_fields.push(f_re);
            }
            overlays.insert("re_p".into(), re_p);
        }

        let ac_ann = acoustic_wave_annotations(&prob);
        let mut snap = TopologySnapshot {
            bbox_2d: bbox,
            grid_nx: nx,
            grid_ny: ny,
            primary_field: rho_grid,
            primary_label: "solid_density".into(),
            overlay_fields: overlays,
            contours: final_contours,
            summary_metrics: summary.clone(),
            annotations_2d: ac_ann.clone(),
            ..Default::default()
        };
        attach_extruded_3d_preview(
            &mut snap,
            0.15,
            [150, 162, 178, 240],
            &prob_str,
            Some(("pressure_mag", "Pa")),
            res,
            p.comp.id,
        );
        if let Some(f_rho) = snapshot_to_field(comp, "2D solid obstacle density", "-", &snap, false) {
            res.pde_fields.push(f_rho);
        }

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        let mut morph_steps: Vec<(usize, f64, TopologySnapshot)> = Vec::new();
        let n_m = sol.morph_snapshots.len();
        for (idx, (it_id, obj_val, rho_vec)) in sol.morph_snapshots.iter().enumerate() {
            if idx + 1 == n_m {
                break;
            }
            let rg = build_ac_rho_grid(rho_vec);
            let rg_col = row_to_col_major(nx, ny, &rg);
            let vf_m = rho_vec.iter().sum::<f64>() / rho_vec.len().max(1) as f64;
            let m_snap = TopologySnapshot {
                bbox_2d: bbox,
                grid_nx: nx,
                grid_ny: ny,
                primary_field: rg,
                primary_label: "solid_density".into(),
                overlay_fields: BTreeMap::new(),
                contours: extract_density_contours_2d(bbox, nx, ny, &rg_col, 0.5, "acoustic_obstacle"),
                summary_metrics: BTreeMap::from([("volume_fraction".into(), vf_m)]),
                annotations_2d: ac_ann.clone(),
                ..Default::default()
            };
            morph_steps.push((*it_id, *obj_val, m_snap));
        }
        if morph_steps.is_empty() {
            let init_rho = vec![prob.opt.init_rho; sol.physical_rho.len()];
            let rg = build_ac_rho_grid(&init_rho);
            let rg_col = row_to_col_major(nx, ny, &rg);
            let init_snap = TopologySnapshot {
                bbox_2d: bbox,
                grid_nx: nx,
                grid_ny: ny,
                primary_field: rg,
                primary_label: "solid_density".into(),
                overlay_fields: BTreeMap::new(),
                contours: extract_density_contours_2d(bbox, nx, ny, &rg_col, 0.5, "acoustic_obstacle"),
                summary_metrics: BTreeMap::from([("volume_fraction".into(), prob.opt.init_rho)]),
                annotations_2d: ac_ann,
                ..Default::default()
            };
            morph_steps.push((0usize, init_obj, init_snap));
        }
        morph_steps.push((sol.iterations.max(1), sol.objective, snap));
        res.topopt = Some(build_continuum_study_result(
            prob_str.clone(),
            "acoustic_objective",
            "-",
            true,
            &sol.objective_history,
            vec![ConstraintMargin::le("volume_fraction", sol.volume_fraction, vol_frac + 1e-3, "-")],
            summary,
            morph_steps,
            elapsed_ms,
        ));
    }

    Ok(())
}

// ------------------------------------------------------------------------------------ 5. topopt_solid_3d

/// Builds a 3D `Hex8` [`TopOptProblem`], origin `[x0, y0, z0]`, and 3D engineering annotations
/// for the built-in 3D structural benchmarks (`3D Cantilever Bracket`, `3D L-Bracket`,
/// `3D Aerospace Clevis`, `3D MBB Beam`).
fn build_solid_3d_preset_problem(
    prob_str: &str,
    nx: usize,
    ny: usize,
    nz: usize,
    vol_frac: f64,
    r_min: f64,
    e0: f64,
    nu: f64,
    load_n: f64,
) -> (TopOptProblem, [f64; 3], Vec<TopOptAnnotation3D>) {
    let ne = nx * ny * nz;
    let n_nodes = (nx + 1) * (ny + 1) * (nz + 1);
    let ndof = 3 * n_nodes;
    let nidx = |ix: usize, iy: usize, iz: usize| (ix * (ny + 1) + iy) * (nz + 1) + iz;
    let eidx = |ix: usize, iy: usize, iz: usize| (ix * ny + iy) * nz + iz;
    let f_tot = load_n.abs().max(100.0);

    let mut ann = Vec::new();

    if prob_str.contains("L-Bracket") {
        // 3D L-bracket: 0.14 x 0.05 x 0.14 m, upper-right quadrant void cutout, fixed top flange,
        // downward tip load along the right horizontal leg.
        let (lx, ly, lz) = (0.14, 0.05, 0.14);
        let h = [lx / nx as f64, ly / ny as f64, lz / nz as f64];
        let cut_x = ((0.42 * nx as f64).round() as usize).clamp(2, nx.saturating_sub(2).max(2));
        let cut_z = ((0.42 * nz as f64).round() as usize).clamp(2, nz.saturating_sub(2).max(2));
        let mut passive = vec![None; ne];
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    let e = eidx(ix, iy, iz);
                    if ix >= cut_x && iz >= cut_z {
                        passive[e] = Some(false);
                    } else if iz + 1 == nz && ix < cut_x {
                        passive[e] = Some(true);
                    } else if ix + 1 == nx && iz < cut_z && iz >= cut_z / 3 && iz <= (2 * cut_z) / 3 {
                        passive[e] = Some(true);
                    }
                }
            }
        }
        let mut fixed_dofs = Vec::new();
        for ix in 0..=cut_x {
            for iy in 0..=ny {
                let n = nidx(ix, iy, nz);
                fixed_dofs.extend([3 * n, 3 * n + 1, 3 * n + 2]);
            }
        }
        let mut loads = vec![0.0; ndof];
        let iz_mid = (cut_z / 2).min(nz);
        let f_node = -f_tot / (ny + 1) as f64;
        for iy in 0..=ny {
            let n = nidx(nx, iy, iz_mid);
            loads[3 * n + 2] = f_node;
        }
        let cx_m = cut_x as f64 * h[0];
        let cz_m = cut_z as f64 * h[2];
        ann.push(TopOptAnnotation3D::FixedSupport {
            center: [(0.5 * cx_m) as f32, (0.5 * ly) as f32, lz as f32],
            half_extents: [(0.5 * cx_m) as f32, (0.5 * ly) as f32, (0.5 * h[2]) as f32],
            label: "Fixed Top Flange".into(),
        });
        ann.push(TopOptAnnotation3D::ForceArrow {
            origin: [lx as f32, (0.5 * ly) as f32, (iz_mid as f64 * h[2]) as f32],
            dir: [0.0, 0.0, -1.0],
            label: format!("Tip Load ({:.1} kN)", f_tot * 1e-3),
        });
        ann.push(TopOptAnnotation3D::KeepZone {
            center: [(0.5 * (cx_m + lx)) as f32, (0.5 * ly) as f32, (0.5 * (cz_m + lz)) as f32],
            half_extents: [(0.5 * (lx - cx_m)) as f32, (0.5 * ly) as f32, (0.5 * (lz - cz_m)) as f32],
            is_void: true,
            label: "Cutout Keep-Out".into(),
        });
        let prob = TopOptProblem {
            nx,
            ny,
            nz,
            dim: 3,
            h,
            e0,
            e_min: 1e-9 * e0,
            nu,
            plane: crate::topopt::pde_kernel::PlaneMode::PlaneStress,
            vol_frac,
            penal: 3.0,
            r_min,
            filter: TopOptFilter::ConeDensity,
            updater: TopOptUpdater::Oc,
            solver: TopOptSolver::Auto,
            move_limit: 0.2,
            max_iter: 40,
            tol_change: 2e-3,
            fixed_dofs,
            loads,
            passive: Some(passive),
            heaviside_beta_max: Some(8.0),
            heaviside_eta: 0.5,
        };
        return (prob, [0.0; 3], ann);
    }

    if prob_str.contains("Clevis") {
        // 3D Aerospace Clevis: 0.16 x 0.06 x 0.08 m, bolted left flange with 2 bolt keep-in pads
        // and right loaded clevis pin boss with keep-out bore & keep-in collar.
        let (lx, ly, lz) = (0.16, 0.06, 0.08);
        let h = [lx / nx as f64, ly / ny as f64, lz / nz as f64];
        let pin_x = 0.84 * lx;
        let pin_z = 0.50 * lz;
        let r_bore = (0.14 * lz).max(0.8 * h[0].max(h[2]));
        let r_boss = (0.28 * lz).max(r_bore + 1.1 * h[0].max(h[2]));
        let mut passive = vec![None; ne];
        for ix in 0..nx {
            let x = (ix as f64 + 0.5) * h[0];
            for iy in 0..ny {
                for iz in 0..nz {
                    let z = (iz as f64 + 0.5) * h[2];
                    let e = eidx(ix, iy, iz);
                    let dp = (x - pin_x).hypot(z - pin_z);
                    if dp < r_bore {
                        passive[e] = Some(false);
                    } else if dp < r_boss || ix == 0 {
                        passive[e] = Some(true);
                    } else if x > pin_x && dp > r_boss + 0.5 * h[0] {
                        passive[e] = Some(false);
                    }
                }
            }
        }
        let mut fixed_dofs = Vec::new();
        for iy in 0..=ny {
            for iz in 0..=nz {
                let n = nidx(0, iy, iz);
                fixed_dofs.extend([3 * n, 3 * n + 1, 3 * n + 2]);
            }
        }
        let mut load_nodes = Vec::new();
        for ix in 1..=nx {
            let x = ix as f64 * h[0];
            for iy in 0..=ny {
                for iz in 0..=nz {
                    let z = iz as f64 * h[2];
                    let dp = (x - pin_x).hypot(z - pin_z);
                    if dp >= r_bore * 0.7 && dp <= r_boss && z <= pin_z + 0.25 * h[2] {
                        load_nodes.push(nidx(ix, iy, iz));
                    }
                }
            }
        }
        if load_nodes.is_empty() {
            for iy in 0..=ny {
                load_nodes.push(nidx(nx, iy, nz / 2));
            }
        }
        let mut loads = vec![0.0; ndof];
        let f_node = -f_tot / load_nodes.len() as f64;
        for n in load_nodes {
            loads[3 * n + 2] = f_node;
        }
        ann.push(TopOptAnnotation3D::FixedSupport {
            center: [0.0, (0.5 * ly) as f32, (0.5 * lz) as f32],
            half_extents: [(0.5 * h[0]) as f32, (0.5 * ly) as f32, (0.5 * lz) as f32],
            label: "Mount Flange".into(),
        });
        ann.push(TopOptAnnotation3D::CylinderAxis {
            origin: [pin_x as f32, 0.0, pin_z as f32],
            axis: [0.0, 1.0, 0.0],
            radius: r_bore as f32,
            length: ly as f32,
            label: "Clevis Pin Bore".into(),
        });
        ann.push(TopOptAnnotation3D::ForceArrow {
            origin: [pin_x as f32, (0.5 * ly) as f32, pin_z as f32],
            dir: [0.0, 0.0, -1.0],
            label: format!("Pin Load ({:.1} kN)", f_tot * 1e-3),
        });
        let prob = TopOptProblem {
            nx,
            ny,
            nz,
            dim: 3,
            h,
            e0,
            e_min: 1e-9 * e0,
            nu,
            plane: crate::topopt::pde_kernel::PlaneMode::PlaneStress,
            vol_frac,
            penal: 3.0,
            r_min,
            filter: TopOptFilter::ConeDensity,
            updater: TopOptUpdater::Oc,
            solver: TopOptSolver::Auto,
            move_limit: 0.2,
            max_iter: 40,
            tol_change: 2e-3,
            fixed_dofs,
            loads,
            passive: Some(passive),
            heaviside_beta_max: Some(8.0),
            heaviside_eta: 0.5,
        };
        return (prob, [0.0; 3], ann);
    }

    if prob_str.contains("MBB") {
        // 3D half-MBB beam: 0.20 x 0.05 x 0.08 m, left x=0 symmetry (ux=0), bottom-right roller (uz=0),
        // back symmetry plane uy=0 at y=0, downward line load along top-left edge (x=0, z=lz).
        let (lx, ly, lz) = (0.20, 0.05, 0.08);
        let h = [lx / nx as f64, ly / ny as f64, lz / nz as f64];
        let mut fixed_dofs = Vec::new();
        for iy in 0..=ny {
            for iz in 0..=nz {
                let n = nidx(0, iy, iz);
                fixed_dofs.push(3 * n); // ux = 0 symmetry
            }
        }
        for ix in 0..=nx {
            for iz in 0..=nz {
                let n = nidx(ix, 0, iz);
                fixed_dofs.push(3 * n + 1); // uy = 0 symmetry on y = 0
            }
        }
        for iy in 0..=ny {
            let n = nidx(nx, iy, 0);
            fixed_dofs.push(3 * n + 2); // uz = 0 roller at bottom-right
        }
        fixed_dofs.sort_unstable();
        fixed_dofs.dedup();
        let mut loads = vec![0.0; ndof];
        let f_node = -f_tot / (ny + 1) as f64;
        for iy in 0..=ny {
            let n = nidx(0, iy, nz);
            loads[3 * n + 2] = f_node;
        }
        ann.push(TopOptAnnotation3D::FixedSupport {
            center: [0.0, (0.5 * ly) as f32, (0.5 * lz) as f32],
            half_extents: [(0.5 * h[0]) as f32, (0.5 * ly) as f32, (0.5 * lz) as f32],
            label: "X=0 Symmetry".into(),
        });
        ann.push(TopOptAnnotation3D::FixedSupport {
            center: [lx as f32, (0.5 * ly) as f32, 0.0],
            half_extents: [(0.5 * h[0]) as f32, (0.5 * ly) as f32, (0.5 * h[2]) as f32],
            label: "Roller Support".into(),
        });
        ann.push(TopOptAnnotation3D::ForceArrow {
            origin: [0.0, (0.5 * ly) as f32, lz as f32],
            dir: [0.0, 0.0, -1.0],
            label: format!("Mid-Span Load ({:.1} kN)", f_tot * 1e-3),
        });
        let prob = TopOptProblem {
            nx,
            ny,
            nz,
            dim: 3,
            h,
            e0,
            e_min: 1e-9 * e0,
            nu,
            plane: crate::topopt::pde_kernel::PlaneMode::PlaneStress,
            vol_frac,
            penal: 3.0,
            r_min,
            filter: TopOptFilter::ConeDensity,
            updater: TopOptUpdater::Oc,
            solver: TopOptSolver::Auto,
            move_limit: 0.2,
            max_iter: 40,
            tol_change: 2e-3,
            fixed_dofs,
            loads,
            passive: None,
            heaviside_beta_max: Some(8.0),
            heaviside_eta: 0.5,
        };
        return (prob, [0.0; 3], ann);
    }

    // Default: 3D Cantilever Bracket (0.16 x 0.06 x 0.08 m, clamped x = 0 wall, downward tip load
    // distributed along x = lx, z = 0..2*hz or mid-height).
    let (lx, ly, lz) = (0.16, 0.06, 0.08);
    let h = [lx / nx as f64, ly / ny as f64, lz / nz as f64];
    let mut prob = TopOptProblem::cantilever_3d(nx, ny, nz, vol_frac, r_min);
    prob.h = h;
    prob.e0 = e0;
    prob.e_min = 1e-9 * e0;
    prob.nu = nu;
    // Scale unit loads to physical load_n
    for v in &mut prob.loads {
        *v *= f_tot;
    }
    ann.push(TopOptAnnotation3D::FixedSupport {
        center: [0.0, (0.5 * ly) as f32, (0.5 * lz) as f32],
        half_extents: [(0.5 * h[0]) as f32, (0.5 * ly) as f32, (0.5 * lz) as f32],
        label: "Clamped Root (X=0)".into(),
    });
    ann.push(TopOptAnnotation3D::ForceArrow {
        origin: [lx as f32, (0.5 * ly) as f32, 0.0],
        dir: [0.0, 0.0, -1.0],
        label: format!("Tip Shear ({:.1} kN)", f_tot * 1e-3),
    });
    (prob, [0.0; 3], ann)
}

pub(super) fn run_topopt_solid_3d(
    p: &P<'_>,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: Option<&dyn Fn(f64, &str)>,
    log: &mut dyn FnMut(&str),
) -> Result<(), String> {
    let comp = p.comp.name.as_str();
    let tp = TopoptSolid3dParams::try_read(p)?;
    let prob_str = tp.problem;
    let nx = tp.nx.clamp(4, 80) as usize;
    let ny = tp.ny.clamp(2, 60) as usize;
    let nz = tp.nz.clamp(2, 60) as usize;
    let vol_frac = tp.vol_frac.clamp(0.05, 0.95);
    let r_min = tp.r_min.max(0.5);
    let filter_str = tp.filter_type;
    let heaviside_beta = tp.heaviside_beta.max(0.0);
    let max_iter = tp.max_iter.clamp(2, 200) as usize;
    let am_overhang = bool_or_num(p, "am_overhang", tp.am_overhang);
    let build_dir = parse_build_direction(&tp.build_dir);
    let draw_str = tp.draw_mode;
    let max_member_vf = tp.max_member_vol_frac.max(0.0);
    let void_drain_factor = tp.void_drain_factor.max(0.0);
    let check_buckling = bool_or_num(p, "check_buckling", tp.check_buckling);
    let iso_method = parse_iso_method(&tp.iso_method);

    let t0 = Instant::now();
    if let Some(cb) = progress {
        cb(0.08, "Building 3D Hex8 SIMP structural domain & manufacturing filters");
    }

    let ext_opt = extract_solid_3d_from_map_case(p.project, p.case, p.comp.id).ok();
    let e0 = ext_opt.as_ref().map(|e| e.e0).unwrap_or(110.0e9);
    let nu = ext_opt.as_ref().map(|e| e.nu).unwrap_or(0.33);
    let rho_mat = ext_opt.as_ref().map(|e| e.rho).unwrap_or(4430.0);
    let map_load_n = ext_opt
        .as_ref()
        .and_then(|e| {
            let sum: f64 = e
                .forces
                .iter()
                .map(|f| (f.force_n[0].powi(2) + f.force_n[1].powi(2) + f.force_n[2].powi(2)).sqrt())
                .sum();
            (sum > 1e-6).then_some(sum)
        })
        .unwrap_or(5000.0);

    let (mut prob, orig, annotations_3d) = if prob_str.contains("Connected CAD") {
        if let Some(ref ext) = ext_opt {
            let pr = ext.to_topopt_problem_3d(nx, ny, nz, vol_frac, r_min)?;
            let o = ext.cad_sdf.as_ref().map(|c| c.bbox[0]).unwrap_or(ext.bounds_lo);
            log(&format!(
                "{comp}: connected 3D CAD part '{}' ({nx}x{ny}x{nz}, E={:.1} GPa, {} support(s), {} load(s))",
                ext.part_name,
                pr.e0 * 1e-9,
                ext.supports.len(),
                ext.forces.len()
            ));
            (pr, o, ext.annotations_3d.clone())
        } else {
            build_solid_3d_preset_problem(&prob_str, nx, ny, nz, vol_frac, r_min, e0, nu, map_load_n)
        }
    } else {
        if let Some(ref ext) = ext_opt {
            log(&format!(
                "{comp}: connected part '{}' (E={:.1} GPa, nu={:.3}, rho={:.0} kg/m^3, F={:.0} N)",
                ext.part_name,
                e0 * 1e-9,
                nu,
                rho_mat,
                map_load_n
            ));
        }
        build_solid_3d_preset_problem(&prob_str, nx, ny, nz, vol_frac, r_min, e0, nu, map_load_n)
    };

    prob.filter =
        if filter_str.contains("Helmholtz") { TopOptFilter::HelmholtzDensity } else { TopOptFilter::ConeDensity };
    prob.heaviside_beta_max = (heaviside_beta > 0.0).then_some(heaviside_beta);
    prob.max_iter = max_iter;
    prob.solver = TopOptSolver::Auto;

    let mut cfg = TopOptConfig::default();
    if am_overhang {
        cfg.filter_hooks.push(DensityFilterHook::LangelaarAm(LangelaarAmFilter::new_3d(nx, ny, nz, build_dir)?));
        prob.updater = TopOptUpdater::Mma;
    }
    if draw_str != "None" && !draw_str.is_empty() {
        let n_layers = match build_dir {
            BuildDirection::PosX | BuildDirection::NegX => nx,
            BuildDirection::PosY | BuildDirection::NegY => ny,
            BuildDirection::PosZ | BuildDirection::NegZ => nz,
        };
        let dmode = if draw_str.contains("Split") {
            DrawMode::CastingSplit { parting_layer: n_layers / 2 }
        } else if draw_str.contains("Extrusion") {
            DrawMode::Extrusion
        } else {
            DrawMode::CastingSingle
        };
        cfg.filter_hooks
            .push(DensityFilterHook::DrawDirection(DrawDirectionFilter::new_3d(nx, ny, nz, build_dir, dmode)?));
        prob.updater = TopOptUpdater::Mma;
    }
    if max_member_vf > 0.0 {
        let h_max = prob.h[0].max(prob.h[1]).max(prob.h[2]);
        let r_max = 2.4 * h_max;
        let act_mask: Option<Vec<bool>> = prob.passive.as_ref().map(|m| m.iter().map(|v| *v != Some(false)).collect());
        let cap = LocalVolumeCapFilter::from_grid_3d_with_mask(
            nx,
            ny,
            nz,
            prob.h[0],
            prob.h[1],
            prob.h[2],
            act_mask.as_deref(),
            r_max,
            max_member_vf.clamp(0.15, 0.99),
            12.0,
        )?;
        cfg.local_volume_cap = Some(cap);
        prob.updater = TopOptUpdater::Mma;
    }
    if void_drain_factor > 0.0 {
        let vp = VirtualPoissonVoidConstraint::from_grid_3d(nx, ny, nz, prob.h[0], prob.h[1], prob.h[2], None)?;
        let base_t = vp.eval_open_void_baseline()?.max(1e-9);
        cfg.virtual_void_cap = Some((vp, void_drain_factor * base_t));
        prob.updater = TopOptUpdater::Mma;
    }

    if cancel.load(Ordering::Relaxed) {
        return Err(crate::exec::STOPPED.into());
    }
    if let Some(cb) = progress {
        cb(0.18, "Solving 3D Hex8 SIMP topology optimization");
    }
    let sol = solve_topopt_with_config(&prob, &cfg)?;
    if cancel.load(Ordering::Relaxed) {
        return Err(crate::exec::STOPPED.into());
    }

    let ne = prob.n_elems();
    let n_nodes = prob.n_nodes();
    let vm_mpa: Vec<f64> = sol.vm_stress.iter().map(|&s| s * 1e-6).collect();
    let max_vm_mpa =
        vm_mpa.iter().zip(&sol.x_phys).filter(|&(_, &r)| r >= 0.45).map(|(&s, _)| s).fold(0.0_f64, f64::max);

    // Nodal displacement magnitudes [mm] and cell-averaged displacement magnitudes [mm]
    let mut node_disp_mm = vec![0.0_f64; n_nodes];
    let mut max_disp_mm = 0.0_f64;
    if sol.displacements.len() >= 3 * n_nodes {
        for ni in 0..n_nodes {
            let ux = sol.displacements[3 * ni];
            let uy = sol.displacements[3 * ni + 1];
            let uz = sol.displacements[3 * ni + 2];
            let d = (ux * ux + uy * uy + uz * uz).sqrt() * 1e3;
            node_disp_mm[ni] = d;
            if d > max_disp_mm {
                max_disp_mm = d;
            }
        }
    }
    let nidx = |ix: usize, iy: usize, iz: usize| (ix * (ny + 1) + iy) * (nz + 1) + iz;
    let mut cell_disp_mm = vec![0.0_f64; ne];
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                let c = (ix * ny + iy) * nz + iz;
                let sum = node_disp_mm[nidx(ix, iy, iz)]
                    + node_disp_mm[nidx(ix + 1, iy, iz)]
                    + node_disp_mm[nidx(ix + 1, iy + 1, iz)]
                    + node_disp_mm[nidx(ix, iy + 1, iz)]
                    + node_disp_mm[nidx(ix, iy, iz + 1)]
                    + node_disp_mm[nidx(ix + 1, iy, iz + 1)]
                    + node_disp_mm[nidx(ix + 1, iy + 1, iz + 1)]
                    + node_disp_mm[nidx(ix, iy + 1, iz + 1)];
                cell_disp_mm[c] = 0.125 * sum;
            }
        }
    }

    // Optional post-solve 3D Hex8 linearized buckling check via eval_buckling_unstructured.
    let buckling_lambda1: Option<f64> = if check_buckling {
        if let Some(cb) = progress {
            cb(0.84, "Evaluating 3D Hex8 critical buckling load factor");
        }
        let mut nodes_3d = Vec::with_capacity(n_nodes);
        for ix in 0..=nx {
            for iy in 0..=ny {
                for iz in 0..=nz {
                    nodes_3d.push([
                        orig[0] + ix as f64 * prob.h[0],
                        orig[1] + iy as f64 * prob.h[1],
                        orig[2] + iz as f64 * prob.h[2],
                    ]);
                }
            }
        }
        let mut elems_hex = Vec::with_capacity(ne);
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    elems_hex.push(vec![
                        nidx(ix, iy, iz) as u32,
                        nidx(ix + 1, iy, iz) as u32,
                        nidx(ix + 1, iy + 1, iz) as u32,
                        nidx(ix, iy + 1, iz) as u32,
                        nidx(ix, iy, iz + 1) as u32,
                        nidx(ix + 1, iy, iz + 1) as u32,
                        nidx(ix + 1, iy + 1, iz + 1) as u32,
                        nidx(ix, iy + 1, iz + 1) as u32,
                    ]);
                }
            }
        }
        let hex_mesh = Mesh { nodes: nodes_3d, elems: elems_hex, shape: ElemShape::Hex8, ..Default::default() };
        let fixed_pairs: Vec<(usize, f64)> = prob.fixed_dofs.iter().map(|&d| (d, 0.0)).collect();
        let mut bcache = SolidSolverCache::default();
        let bopts = SolidSolverOptions::default();
        SolidFemWorkspace::new_elastic_only(&hex_mesh, prob.nu, PlaneKind::Strain, 1.0)
            .and_then(|ws| {
                eval_buckling_unstructured(
                    &ws,
                    &sol.x_phys,
                    StiffnessInterpolation::Simp { p: prob.penal, e0: prob.e0, e_min: prob.e_min },
                    None,
                    &prob.loads,
                    &fixed_pairs,
                    None,
                    2,
                    BucklingAggregation::MinMode,
                    &bopts,
                    &mut bcache,
                )
            })
            .ok()
            .and_then(|br| br.load_factors.first().copied())
            .filter(|v| v.is_finite())
    } else {
        None
    };

    if let Some(cb) = progress {
        cb(0.90, "Extracting 3D iso-surface, multi-field vertex overlays & VolumeField3D");
    }

    let mesh_3d = extract_padded_voxel_surface_3d(orig, prob.h, nx, ny, nz, &sol.x_phys, 0.5, iso_method);
    let mut vfields: BTreeMap<String, (Vec<f32>, String)> = BTreeMap::new();
    if !mesh_3d.verts.is_empty() {
        let mut d_v = Vec::with_capacity(mesh_3d.verts.len());
        let mut s_v = Vec::with_capacity(mesh_3d.verts.len());
        let mut u_v = Vec::with_capacity(mesh_3d.verts.len());
        for &pt in &mesh_3d.verts {
            d_v.push(sample_voxel_3d_trilinear(orig, prob.h, nx, ny, nz, &sol.x_phys, pt));
            s_v.push(sample_voxel_3d_trilinear(orig, prob.h, nx, ny, nz, &vm_mpa, pt));
            u_v.push(sample_voxel_3d_trilinear(orig, prob.h, nx, ny, nz, &cell_disp_mm, pt));
        }
        vfields.insert("Density".into(), (d_v, "-".into()));
        vfields.insert("Von Mises Stress".into(), (s_v, "MPa".into()));
        vfields.insert("Displacement".into(), (u_v, "mm".into()));
    }
    let preview = build_surface_mesh_preview_multi(
        &mesh_3d,
        [176, 190, 208, 255],
        format!("{prob_str} ({nx}x{ny}x{nz})"),
        vfields,
        Some("Von Mises Stress"),
    );
    push_static_3d_visual(res, p.comp.id, &preview);

    // Structured 3D volumetric field for live iso-threshold slider & ParaView .vtu export.
    let mut extra_vol = BTreeMap::new();
    extra_vol.insert("von_mises_mpa".into(), (vm_mpa.iter().map(|&v| v as f32).collect(), "MPa".into()));
    extra_vol.insert("displacement_mm".into(), (cell_disp_mm.iter().map(|&v| v as f32).collect(), "mm".into()));
    let vol_field = VolumeField3D {
        nx,
        ny,
        nz,
        origin: [
            (orig[0] + 0.5 * prob.h[0]) as f32,
            (orig[1] + 0.5 * prob.h[1]) as f32,
            (orig[2] + 0.5 * prob.h[2]) as f32,
        ],
        spacing: [prob.h[0] as f32, prob.h[1] as f32, prob.h[2] as f32],
        density: sol.x_phys.iter().map(|&v| v as f32).collect(),
        extra_fields: extra_vol,
    };

    // XZ mid-Y 2D projection slice for PdeFieldViz & 2D contour view.
    let iy_mid = ny / 2;
    let slice_xz_col = |arr: &[f64]| -> Vec<f64> {
        let mut col = vec![0.0; nx * nz];
        for ix in 0..nx {
            for iz in 0..nz {
                col[ix * nz + iz] = arr[(ix * ny + iy_mid) * nz + iz];
            }
        }
        col
    };
    let lx = nx as f64 * prob.h[0];
    let lz = nz as f64 * prob.h[2];
    let bbox_xz = ([orig[0], orig[2]], [orig[0] + lx, orig[2] + lz]);
    let rho_xz_col = slice_xz_col(&sol.x_phys);
    let rho_xz_rm = col_to_row_major(nx, nz, &rho_xz_col);
    let vm_xz_rm = col_to_row_major(nx, nz, &slice_xz_col(&vm_mpa));
    let disp_xz_rm = col_to_row_major(nx, nz, &slice_xz_col(&cell_disp_mm));
    let contours_xz = extract_density_contours_2d(bbox_xz, nx, nz, &rho_xz_col, 0.5, "solid_3d");

    let solid_vol_m3 = sol.x_phys.iter().sum::<f64>() * prob.h[0] * prob.h[1] * prob.h[2];
    let mass_kg = solid_vol_m3 * rho_mat;
    let comp_red = if sol.initial_compliance.abs() > 1e-30 {
        (sol.initial_compliance - sol.compliance) / sol.initial_compliance.abs()
    } else {
        0.0
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    let iters: Vec<f64> = sol.history.iter().map(|&(it, _, _)| (it + 1) as f64).collect();
    let comps: Vec<f64> = sol.history.iter().map(|&(_, c, _)| c).collect();
    push_curve(res, comp, "compliance", "iteration", "-", "J", iters, comps.clone());

    push_metric(res, comp, "initial_compliance_j", sol.initial_compliance, "J");
    push_metric(res, comp, "final_compliance_j", sol.compliance, "J");
    push_metric(res, comp, "compliance_reduction_ratio", comp_red, "-");
    push_metric(res, comp, "max_von_mises_mpa", max_vm_mpa, "MPa");
    push_metric(res, comp, "max_disp_mm", max_disp_mm, "mm");
    push_metric(res, comp, "mass_kg", mass_kg, "kg");
    push_metric(res, comp, "volume_fraction", sol.volume_fraction, "-");
    push_metric(res, comp, "iterations", sol.iterations as f64, "-");
    if let Some(lam1) = buckling_lambda1 {
        push_metric(res, comp, "buckling_load_factor_1", lam1, "-");
        push_scalar_channel(res, comp, "buckling_load_factor_1", "-", lam1);
    }
    push_scalar_channel(res, comp, "final_compliance_j", "J", sol.compliance);
    push_scalar_channel(res, comp, "max_von_mises_mpa", "MPa", max_vm_mpa);
    push_scalar_channel(res, comp, "max_disp_mm", "mm", max_disp_mm);
    push_scalar_channel(res, comp, "mass_kg", "kg", mass_kg);

    let mut overlays = BTreeMap::new();
    overlays.insert("von_mises_mpa".into(), vm_xz_rm.clone());
    overlays.insert("displacement_mm".into(), disp_xz_rm);

    let mut summary_metrics = BTreeMap::from([
        ("compliance_j".into(), sol.compliance),
        ("max_von_mises_mpa".into(), max_vm_mpa),
        ("max_disp_mm".into(), max_disp_mm),
        ("mass_kg".into(), mass_kg),
        ("volume_fraction".into(), sol.volume_fraction),
        ("surface_area_m2".into(), mesh_3d.surface_area()),
        ("volume_m3".into(), mesh_3d.volume()),
    ]);
    if let Some(lam1) = buckling_lambda1 {
        summary_metrics.insert("buckling_load_factor_1".into(), lam1);
    }

    let snap = TopologySnapshot {
        bbox_2d: bbox_xz,
        grid_nx: nx,
        grid_ny: nz,
        primary_field: rho_xz_rm,
        primary_label: "solid_density".into(),
        overlay_fields: overlays,
        contours: contours_xz,
        summary_metrics: summary_metrics.clone(),
        mesh_3d: Some(preview),
        volume_field_3d: Some(vol_field),
        annotations_3d: annotations_3d.clone(),
        ..Default::default()
    };

    if let Some(f_rho) = snapshot_to_field(comp, "3D mid-Y solid density (XZ)", "-", &snap, false) {
        res.pde_fields.push(f_rho);
    }
    if let Some(f_vm) =
        grid_row_major_to_field(comp, "3D mid-Y von Mises stress (XZ)", "MPa", bbox_xz, nx, nz, &vm_xz_rm, vec![])
    {
        res.pde_fields.push(f_vm);
    }

    let mut constraints = vec![ConstraintMargin::le("volume_fraction", sol.volume_fraction, vol_frac + 5e-3, "-")];
    if let Some(ref cap) = cfg.local_volume_cap
        && let Ok((vp, _)) = cap.eval_pnorm(&sol.x_phys)
    {
        constraints.push(ConstraintMargin::le("local_volume_cap", vp, cap.max_vol_frac() + 1e-2, "-"));
    }
    if let Some((ref vp, t_lim)) = cfg.virtual_void_cap
        && let Ok(ev) = vp.eval(&sol.x_phys, false)
    {
        constraints.push(ConstraintMargin::le("virtual_void_temp", ev.t_agg, t_lim, "-"));
    }

    let mut morph_steps: Vec<(usize, f64, TopologySnapshot)> = Vec::new();
    let n_s = sol.snapshots.len();
    for (idx, (it_id, c_val, xp)) in sol.snapshots.iter().enumerate() {
        if idx + 1 == n_s {
            break;
        }
        let mc = slice_xz_col(xp);
        let vf_m = xp.iter().sum::<f64>() / ne.max(1) as f64;
        let m_snap = TopologySnapshot {
            bbox_2d: bbox_xz,
            grid_nx: nx,
            grid_ny: nz,
            primary_field: col_to_row_major(nx, nz, &mc),
            primary_label: "solid_density".into(),
            overlay_fields: BTreeMap::new(),
            contours: extract_density_contours_2d(bbox_xz, nx, nz, &mc, 0.5, "solid_3d"),
            summary_metrics: BTreeMap::from([("compliance_j".into(), *c_val), ("volume_fraction".into(), vf_m)]),
            annotations_3d: annotations_3d.clone(),
            ..Default::default()
        };
        morph_steps.push((*it_id, *c_val, m_snap));
    }
    morph_steps.push((sol.iterations.max(1), sol.compliance, snap));

    res.topopt = Some(build_continuum_study_result(
        format!("{prob_str} ({nx}x{ny}x{nz})"),
        "compliance_j",
        "J",
        true,
        &comps,
        constraints,
        summary_metrics,
        morph_steps,
        elapsed_ms,
    ));

    let am_tag = if am_overhang { ", Langelaar 45deg AM" } else { "" };
    let buck_tag = buckling_lambda1.map(|l| format!(", lambda_1={l:.2}")).unwrap_or_default();
    log(&format!(
        "{comp}: {prob_str} ({nx}x{ny}x{nz}, Vf={:.3}/{vol_frac:.2}{am_tag}): compliance {:.4e} -> {:.4e} J ({:.1}% reduction), max_vm={max_vm_mpa:.1} MPa, max_disp={max_disp_mm:.3} mm, mass={mass_kg:.3} kg{buck_tag}, {} iters",
        sol.volume_fraction,
        sol.initial_compliance,
        sol.compliance,
        100.0 * comp_red,
        sol.iterations
    ));
    Ok(())
}
