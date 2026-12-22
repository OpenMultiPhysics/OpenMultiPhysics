//! Model-map runners for 2D and 3D `topopt_fluid_cht` Darcy-Brinkman CHT topology optimization.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::geom::export_implicit::{
    IsoExtractMethod, SurfaceMesh3D, extract_surface_3d_with_method, fair_surface_taubin,
};
use crate::geom::implicit::Implicit3D;
use crate::params::P;
use crate::run::CaseResult;
use crate::topopt::eval_fluid_cht::{
    FluidChtFilter3D, FluidChtObjective, FluidChtProblem, FluidChtProblem3D, FluidChtSolverBackend3D,
    FluidChtTopOptConfig, ImplicitChannelChtPhysics, ThermalBoundaryBc, solve_fluid_cht_topopt,
    solve_fluid_cht_topopt_3d,
};
use crate::topopt::map_extract::{ExtractedFluidCht, extract_fluid_cht_from_map, find_connected_part};
use crate::topopt::mma::{BetaSchedule, BuildDirection};
use crate::topopt::orchestrator::{TopOptSearchMethod, TopOptStudyConfig, run_topopt_study};
use crate::topopt::{
    ConstraintMargin, TopOptAnnotation3D, TopOptMode, TopologySnapshot, build_surface_mesh_preview_multi,
    extract_density_contours_2d,
};

use super::helpers::{
    attach_extruded_3d_preview, build_continuum_study_result, col_to_row_major, fluid_cht_annotations,
    grid_row_major_to_field, push_curve, push_metric, push_scalar_channel, push_static_3d_visual, select_winner,
    sharp_beta_schedule, snapshot_to_field,
};
use super::params::TopoptFluidChtParams;

// ------------------------------------------------------------------------------------ 3. topopt_fluid_cht

/// Applies fluid thermophysical properties, inlet coolant temperature, and wired thermal power
/// scaling extracted from a connected `cfd_domain` (+ `cfd_inlet`, `cfd_body`, `th_heat_source`)
/// onto a [`FluidChtProblem`].
fn apply_fluid_cht_map_props(
    prob: &mut FluidChtProblem,
    ext: &ExtractedFluidCht,
    is_cht: bool,
    comp: &str,
    log: &mut dyn FnMut(&str),
) {
    let mut heat_scale_applied: Option<(f64, f64)> = None;
    if is_cht {
        if ext.fluid_rho.is_finite() && ext.fluid_rho > 0.0 {
            prob.rho_fluid_kg_m3 = ext.fluid_rho;
        }
        if ext.fluid_cp.is_finite() && ext.fluid_cp > 0.0 {
            prob.cp_j_kgk = ext.fluid_cp;
        }
        if ext.fluid_k.is_finite() && ext.fluid_k > 0.0 {
            prob.k_fluid_w_mk = ext.fluid_k;
        }
        if ext.t_inlet_k.is_finite() && ext.t_inlet_k > 100.0 {
            prob.t_inlet_ref_k = ext.t_inlet_k;
            for bc_list in [&mut prob.west_tbc, &mut prob.east_tbc, &mut prob.south_tbc, &mut prob.north_tbc] {
                for bc in bc_list.iter_mut() {
                    if let ThermalBoundaryBc::FixedTemp { temp_k } = bc {
                        *temp_k = ext.t_inlet_k;
                    }
                }
            }
            if let FluidChtObjective::WeightedPareto { ref mut t_ref_k, .. } = prob.objective {
                *t_ref_k = ext.t_inlet_k;
            }
        }
        let has_heat = !prob.heat_zones.is_empty() || prob.q_base_w_m2.iter().any(|&q| q.abs() > 0.0);
        if has_heat
            && let Some(pw) = ext.total_heat_w
            && pw.is_finite()
            && pw > 0.0
        {
            // Reference calibration power is 300 W so default cold-plate cases preserve calibrated
            // fluxes while scaling linearly with wired th_heat_source.P (e.g. 600 W -> 2x dT).
            let scale = pw / 300.0;
            if (scale - 1.0).abs() > 1e-6 {
                for q in &mut prob.q_base_w_m2 {
                    *q *= scale;
                }
                for (_, qf) in &mut prob.heat_zones {
                    *qf *= scale;
                }
            }
            heat_scale_applied = Some((pw, scale));
        }
    }

    let heat_str = match heat_scale_applied {
        Some((pw, sc)) => format!(", P_heat = {pw:.1} W ({sc:.3}x ref 300 W)"),
        None => ext.total_heat_w.map(|pw| format!(", P_heat = {pw:.1} W")).unwrap_or_default(),
    };
    let flow_str = ext.inlet_mass_flow_kg_s.map(|m| format!(", m_dot = {m:.4} kg/s")).unwrap_or_default();
    log(&format!(
        "{comp}: connected CFD domain '{}' (rho = {:.1} kg/m^3, cp = {:.0} J/(kg*K), k_f = {:.3} W/(m*K), T_in = {:.2} K{flow_str}{heat_str}, {} body/bodies)",
        ext.domain_name, ext.fluid_rho, ext.fluid_cp, ext.fluid_k, ext.t_inlet_k, ext.solid_body_count,
    ));
}

pub(super) fn parse_build_direction(s: &str) -> BuildDirection {
    match s.trim() {
        "-Z" | "-z" => BuildDirection::NegZ,
        "+Y" | "+y" => BuildDirection::PosY,
        "-Y" | "-y" => BuildDirection::NegY,
        "+X" | "+x" => BuildDirection::PosX,
        "-X" | "-x" => BuildDirection::NegX,
        _ => BuildDirection::PosZ,
    }
}

pub(super) fn parse_iso_method(s: &str) -> IsoExtractMethod {
    if s.to_ascii_lowercase().contains("dual") {
        IsoExtractMethod::DualContouring
    } else {
        IsoExtractMethod::MarchingTetrahedra
    }
}

/// Trilinearly interpolates a cell-centered 3D scalar field `vals` stored in
/// `(ix * ny + iy) * nz + iz` order over `[orig, orig + [nx*hx, ny*hy, nz*hz]]`.
pub(super) fn sample_voxel_3d_trilinear(
    orig: [f64; 3],
    h: [f64; 3],
    nx: usize,
    ny: usize,
    nz: usize,
    vals: &[f64],
    pt: [f64; 3],
) -> f32 {
    if nx == 0 || ny == 0 || nz == 0 || vals.len() < nx * ny * nz {
        return 0.0;
    }
    let ux = ((pt[0] - orig[0]) / h[0].max(1e-12) - 0.5).clamp(0.0, (nx - 1) as f64);
    let uy = ((pt[1] - orig[1]) / h[1].max(1e-12) - 0.5).clamp(0.0, (ny - 1) as f64);
    let uz = ((pt[2] - orig[2]) / h[2].max(1e-12) - 0.5).clamp(0.0, (nz - 1) as f64);
    let i0 = (ux.floor() as usize).min(nx - 1);
    let j0 = (uy.floor() as usize).min(ny - 1);
    let k0 = (uz.floor() as usize).min(nz - 1);
    let i1 = (i0 + 1).min(nx - 1);
    let j1 = (j0 + 1).min(ny - 1);
    let k1 = (k0 + 1).min(nz - 1);
    let fx = ux - i0 as f64;
    let fy = uy - j0 as f64;
    let fz = uz - k0 as f64;
    let idx = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;
    let c00 = vals[idx(i0, j0, k0)] * (1.0 - fx) + vals[idx(i1, j0, k0)] * fx;
    let c10 = vals[idx(i0, j1, k0)] * (1.0 - fx) + vals[idx(i1, j1, k0)] * fx;
    let c01 = vals[idx(i0, j0, k1)] * (1.0 - fx) + vals[idx(i1, j0, k1)] * fx;
    let c11 = vals[idx(i0, j1, k1)] * (1.0 - fx) + vals[idx(i1, j1, k1)] * fx;
    let c0 = c00 * (1.0 - fy) + c10 * fy;
    let c1 = c01 * (1.0 - fy) + c11 * fy;
    let v = c0 * (1.0 - fz) + c1 * fz;
    if v.is_finite() { v as f32 } else { 0.0 }
}

/// Extracts a closed watertight 3D iso-surface (`rho >= iso` solid) from a cell-centered 3D
/// density grid stored in `(ix * ny + iy) * nz + iz` order by padding a 1-voxel exterior void
/// halo around the domain so faces touching the bounding box cap cleanly.
pub(super) fn extract_padded_voxel_surface_3d(
    orig: [f64; 3],
    h: [f64; 3],
    nx: usize,
    ny: usize,
    nz: usize,
    rho: &[f64],
    iso: f64,
    method: IsoExtractMethod,
) -> SurfaceMesh3D {
    let pnx = nx + 2;
    let pny = ny + 2;
    let pnz = nz + 2;
    let mut padded = vec![0.0_f64; pnx * pny * pnz];
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                padded[((ix + 1) * pny + (iy + 1)) * pnz + (iz + 1)] = rho[(ix * ny + iy) * nz + iz].clamp(0.0, 1.0);
            }
        }
    }
    let sdf = Implicit3D::DensityGrid3D {
        origin: [orig[0] - 0.5 * h[0], orig[1] - 0.5 * h[1], orig[2] - 0.5 * h[2]],
        dx: h[0],
        dy: h[1],
        dz: h[2],
        nx: pnx,
        ny: pny,
        nz: pnz,
        rho: padded,
        iso,
    };
    let bbox = [
        [orig[0] - h[0], orig[1] - h[1], orig[2] - h[2]],
        [orig[0] + (nx + 1) as f64 * h[0], orig[1] + (ny + 1) as f64 * h[1], orig[2] + (nz + 1) as f64 * h[2]],
    ];
    let ex = (pnx * 2).clamp(16, 48);
    let ey = (pny * 2).clamp(12, 40);
    let ez = (pnz * 2).clamp(12, 40);
    let mut mesh = extract_surface_3d_with_method(&sdf, bbox, ex, ey, ez, 0.0, 1, method);
    if !mesh.tris.is_empty() {
        fair_surface_taubin(&mut mesh, 2, 0.25, -0.26, 0.65);
    }
    mesh
}

/// Runs 3D volumetric Darcy–Brinkman fluid flow / CHT topology optimization via
/// [`FluidChtProblem3D`] + [`solve_fluid_cht_topopt_3d`], emitting 3D Marching Tetrahedra
/// fluid-channel surfaces with multi-field `vertex_fields`, [`VolumeField3D`], and
/// [`TopOptAnnotation3D`].
fn run_topopt_fluid_cht_3d(
    p: &P<'_>,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: Option<&dyn Fn(f64, &str)>,
    log: &mut dyn FnMut(&str),
    ext_fluid: Option<&ExtractedFluidCht>,
) -> Result<(), String> {
    let comp = p.comp.name.as_str();
    let tp = TopoptFluidChtParams::try_read(p)?;
    let prob_str = tp.problem;
    let nx = tp.nx.clamp(4, 48) as usize;
    let ny = tp.ny.clamp(4, 40) as usize;
    let nz = tp.nz.clamp(3, 32) as usize;
    let vol_frac = tp.vol_frac.clamp(0.05, 0.95);
    let reynolds = tp.reynolds.max(0.0);
    let weight_p = tp.weight_pressure.clamp(0.0, 1.0);
    let max_iter = tp.max_iter.clamp(2, 150) as usize;

    let t0 = Instant::now();
    if let Some(cb) = progress {
        cb(0.10, "Running 3D volumetric Darcy-Brinkman fluid/CHT MMA optimization");
    }

    let is_pipe = prob_str.contains("Pipe Bend");
    let is_manifold = prob_str.contains("Manifold");
    let is_cht = !is_pipe && !is_manifold;
    let mut prob = if is_pipe {
        FluidChtProblem3D::pipe_bend_3d(nx, ny, nz, vol_frac)
    } else if is_manifold {
        FluidChtProblem3D::manifold_splitter_3d(nx, ny, nz, vol_frac)
    } else {
        FluidChtProblem3D::cold_plate_cht_3d(nx, ny, nz, vol_frac)
    };

    if let Some(ext) = ext_fluid {
        if is_cht {
            if ext.fluid_rho.is_finite() && ext.fluid_rho > 0.0 {
                prob.rho_fluid_kg_m3 = ext.fluid_rho;
            }
            if ext.fluid_cp.is_finite() && ext.fluid_cp > 0.0 {
                prob.cp_fluid_j_kgk = ext.fluid_cp;
            }
            if ext.fluid_k.is_finite() && ext.fluid_k > 0.0 {
                prob.k_fluid_w_mk = ext.fluid_k;
            }
            if ext.t_inlet_k.is_finite() && ext.t_inlet_k > 100.0 {
                prob.t_inlet_ref_k = ext.t_inlet_k;
                for bc_list in [
                    &mut prob.west_tbc,
                    &mut prob.east_tbc,
                    &mut prob.south_tbc,
                    &mut prob.north_tbc,
                    &mut prob.bottom_tbc,
                    &mut prob.top_tbc,
                ] {
                    for bc in bc_list.iter_mut() {
                        if let ThermalBoundaryBc::FixedTemp { temp_k } = bc {
                            *temp_k = ext.t_inlet_k;
                        }
                    }
                }
            }
            if let Some(pw) = ext.total_heat_w
                && pw.is_finite()
                && pw > 0.0
            {
                let base_area = (prob.lx_m * prob.ly_m).max(1e-6);
                let q_flux = pw / base_area;
                for bc in &mut prob.bottom_tbc {
                    if matches!(bc, ThermalBoundaryBc::HeatFlux { .. }) {
                        *bc = ThermalBoundaryBc::HeatFlux { q_in_w_m2: q_flux };
                    }
                }
            }
        }
        log(&format!(
            "{comp}: connected 3D CFD domain '{}' (rho = {:.1} kg/m^3, cp = {:.0} J/(kg*K), k_f = {:.3} W/(m*K), T_in = {:.2} K)",
            ext.domain_name, ext.fluid_rho, ext.fluid_cp, ext.fluid_k, ext.t_inlet_k
        ));
    }

    if is_cht {
        if reynolds > 1e-6 {
            prob.include_convection = true;
            let dh = (2.0 * 0.6 * prob.ly_m * 0.7 * prob.lz_m / (0.6 * prob.ly_m + 0.7 * prob.lz_m)).max(1e-3);
            let mu = (prob.rho_fluid_kg_m3 * 0.15 * dh / reynolds).clamp(1e-4, 1.0);
            let scale = (mu / prob.mu_pa_s).clamp(0.05, 50.0);
            prob.mu_pa_s = mu;
            prob.alpha_max = (prob.alpha_max * scale).clamp(1e5, 1e9);
        } else {
            prob.include_convection = false;
        }
        prob.objective = FluidChtObjective::WeightedPareto {
            w_dp: weight_p,
            w_tks: 1.0 - weight_p,
            dp_ref_pa: 0.0,
            dt_ref_k: 0.0,
            t_ref_k: prob.t_inlet_ref_k,
            w_phi: 0.0,
            phi_ref_w: 1.0,
            w_unif: 0.0,
            unif_ref: 1.0,
        };
    } else if is_manifold {
        if reynolds > 1e-6 {
            prob.include_convection = true;
            prob.rho_fluid_kg_m3 = (reynolds * prob.mu_pa_s / (0.5 * 0.02)).clamp(0.0, 1000.0);
        } else {
            prob.include_convection = false;
        }
    } else if reynolds > 1e-6 {
        prob.include_convection = true;
        prob.rho_fluid_kg_m3 = (reynolds / 0.25).clamp(0.0, 200.0);
    }

    prob.solver_backend = FluidChtSolverBackend3D::Auto;
    prob.filter_kind = FluidChtFilter3D::Cone;
    prob.topopt_cfg = FluidChtTopOptConfig {
        max_iter,
        use_heaviside: max_iter >= 12,
        beta_schedule: BetaSchedule {
            beta_init: 1.0,
            beta_max: 6.0,
            factor: 2.0,
            step_iters: (max_iter / 3).max(4),
            start_iter: (max_iter / 3).max(4),
        },
        q_brinkman_stages: vec![(0, 0.02), (max_iter / 2, 0.1)],
        mma_move_limit: 0.16,
        use_gcmma: true,
        gcmma_max_inner: 4,
        ..FluidChtTopOptConfig::default()
    };

    if cancel.load(Ordering::Relaxed) {
        return Err(crate::exec::STOPPED.into());
    }
    let sol = solve_fluid_cht_topopt_3d(&prob)?;
    if cancel.load(Ordering::Relaxed) {
        return Err(crate::exec::STOPPED.into());
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    let init_obj = sol.objective_history.first().copied().unwrap_or(sol.eval.objective_value);
    let final_obj = sol.objective_history.last().copied().unwrap_or(sol.eval.objective_value);
    let reduction = if init_obj.abs() > 1e-30 { (init_obj - final_obj) / init_obj.abs() } else { 0.0 };

    let iters: Vec<f64> = (1..=sol.objective_history.len()).map(|i| i as f64).collect();
    let obj_unit = if is_pipe { "W" } else { "-" };
    push_curve(res, comp, "objective", "iteration", "-", obj_unit, iters.clone(), sol.objective_history.clone());
    push_curve(res, comp, "fluid volume fraction", "iteration", "-", "-", iters, sol.vol_frac_history.clone());

    push_metric(res, comp, "initial_objective", init_obj, obj_unit);
    push_metric(res, comp, "final_objective", final_obj, obj_unit);
    push_metric(res, comp, "dissipation_reduction_ratio", reduction, "-");
    push_metric(res, comp, "pressure_drop_pa", sol.eval.pressure_drop_pa, "Pa");
    push_metric(res, comp, "power_dissipation_w", sol.eval.power_dissipation_w, "W");
    push_metric(res, comp, "peak_temp_k", sol.eval.max_heated_temp_k, "K");
    push_metric(res, comp, "mean_heated_temp_k", sol.eval.mean_heated_temp_k, "K");
    push_metric(res, comp, "final_vol_frac", sol.final_vol_frac, "-");
    push_metric(res, comp, "mass_imbalance_rel", sol.eval.mass_imbalance_rel, "-");
    push_metric(res, comp, "energy_imbalance_rel", sol.eval.energy_imbalance_rel, "-");
    push_metric(res, comp, "iterations", sol.iterations as f64, "-");

    push_scalar_channel(res, comp, "pressure_drop_pa", "Pa", sol.eval.pressure_drop_pa);
    push_scalar_channel(res, comp, "power_dissipation_w", "W", sol.eval.power_dissipation_w);
    push_scalar_channel(res, comp, "peak_temp_k", "K", sol.eval.max_heated_temp_k);
    push_scalar_channel(res, comp, "dissipation_reduction_ratio", "-", reduction);

    let h = [prob.dx(), prob.dy(), prob.dz()];
    let orig = [0.0, 0.0, 0.0];
    let nc = prob.n_cells();
    let vel_mag: Vec<f64> = (0..nc)
        .map(|c| {
            let (u, v, w) = (sol.eval.u_cell[c], sol.eval.v_cell[c], sol.eval.w_cell[c]);
            (u * u + v * v + w * w).sqrt()
        })
        .collect();

    // Extract closed 3D Marching Tetrahedra fluid-channel surface with multi-field vertex overlays.
    let mesh =
        extract_padded_voxel_surface_3d(orig, h, nx, ny, nz, &sol.rho_phys, 0.5, IsoExtractMethod::MarchingTetrahedra);
    let mut vfields: BTreeMap<String, (Vec<f32>, String)> = BTreeMap::new();
    if !mesh.verts.is_empty() {
        let mut t_v = Vec::with_capacity(mesh.verts.len());
        let mut v_v = Vec::with_capacity(mesh.verts.len());
        let mut r_v = Vec::with_capacity(mesh.verts.len());
        for &pt in &mesh.verts {
            t_v.push(sample_voxel_3d_trilinear(orig, h, nx, ny, nz, &sol.eval.t_cell, pt));
            v_v.push(sample_voxel_3d_trilinear(orig, h, nx, ny, nz, &vel_mag, pt));
            r_v.push(sample_voxel_3d_trilinear(orig, h, nx, ny, nz, &sol.rho_phys, pt));
        }
        vfields.insert("Temperature".into(), (t_v, "K".into()));
        vfields.insert("Velocity".into(), (v_v, "m/s".into()));
        vfields.insert("Fluid Density".into(), (r_v, "-".into()));
    }
    let primary_key = if is_cht { "Temperature" } else { "Velocity" };
    let preview = build_surface_mesh_preview_multi(
        &mesh,
        [68, 168, 236, 235],
        format!("{prob_str} 3D"),
        vfields,
        Some(primary_key),
    );
    push_static_3d_visual(res, p.comp.id, &preview);

    // 3D VolumeField3D for live iso-thresholding & ParaView VTU export.
    let vol_field = sol.to_volume_fields(&prob);

    // Build 3D engineering annotations (inlet/outlet ports + heated baseplate).
    let mut annotations_3d = Vec::new();
    let port_he_x = (0.04 * prob.lx_m).max(h[0]) as f32;
    let port_he_y = (0.25 * prob.ly_m) as f32;
    let port_he_z = (0.25 * prob.lz_m) as f32;
    annotations_3d.push(TopOptAnnotation3D::ForceArrow {
        origin: [0.0, (0.5 * prob.ly_m) as f32, (0.55 * prob.lz_m) as f32],
        dir: [1.0, 0.0, 0.0],
        label: "Coolant Inlet".into(),
    });
    if is_pipe {
        annotations_3d.push(TopOptAnnotation3D::ForceArrow {
            origin: [(0.77 * prob.lx_m) as f32, 0.0, (0.5 * prob.lz_m) as f32],
            dir: [0.0, -1.0, 0.0],
            label: "Outlet".into(),
        });
    } else if is_manifold {
        annotations_3d.push(TopOptAnnotation3D::ForceArrow {
            origin: [prob.lx_m as f32, (0.35 * prob.ly_m) as f32, (0.5 * prob.lz_m) as f32],
            dir: [1.0, 0.0, 0.0],
            label: "Outlet 1 (50%)".into(),
        });
        annotations_3d.push(TopOptAnnotation3D::ForceArrow {
            origin: [(0.70 * prob.lx_m) as f32, prob.ly_m as f32, (0.5 * prob.lz_m) as f32],
            dir: [0.0, 1.0, 0.0],
            label: "Outlet 2 (50%)".into(),
        });
    } else {
        annotations_3d.push(TopOptAnnotation3D::ForceArrow {
            origin: [prob.lx_m as f32, (0.5 * prob.ly_m) as f32, (0.55 * prob.lz_m) as f32],
            dir: [1.0, 0.0, 0.0],
            label: "Coolant Outlet".into(),
        });
        annotations_3d.push(TopOptAnnotation3D::KeepZone {
            center: [(0.5 * prob.lx_m) as f32, (0.5 * prob.ly_m) as f32, (0.5 * h[2]) as f32],
            half_extents: [(0.48 * prob.lx_m) as f32, (0.48 * prob.ly_m) as f32, (0.5 * h[2]) as f32],
            is_void: false,
            label: "Heated Baseplate".into(),
        });
    }
    annotations_3d.push(TopOptAnnotation3D::FixedSupport {
        center: [port_he_x, (0.5 * prob.ly_m) as f32, (0.5 * prob.lz_m) as f32],
        half_extents: [port_he_x, port_he_y, port_he_z],
        label: "Inlet Plenum".into(),
    });

    // Mid-Z 2D slice for PdeFieldViz & 2D contour overview.
    let kz_mid = nz / 2;
    let slice_col = |arr: &[f64]| -> Vec<f64> {
        let mut col = vec![0.0; nx * ny];
        for i in 0..nx {
            for j in 0..ny {
                col[i * ny + j] = arr[(i * ny + j) * nz + kz_mid];
            }
        }
        col
    };
    let bbox_2d = ([0.0, 0.0], [prob.lx_m, prob.ly_m]);
    let rho_mid_col = slice_col(&sol.rho_phys);
    let rho_mid_rm = col_to_row_major(nx, ny, &rho_mid_col);
    let vel_mid_rm = col_to_row_major(nx, ny, &slice_col(&vel_mag));
    let temp_mid_rm = col_to_row_major(nx, ny, &slice_col(&sol.eval.t_cell));
    let contours_mid = extract_density_contours_2d(bbox_2d, nx, ny, &rho_mid_col, 0.5, "fluid_channel");

    let mut overlays = BTreeMap::new();
    overlays.insert("velocity_mag_m_s".into(), vel_mid_rm.clone());
    if is_cht {
        overlays.insert("temperature_k".into(), temp_mid_rm.clone());
    }
    let snap = TopologySnapshot {
        bbox_2d,
        grid_nx: nx,
        grid_ny: ny,
        primary_field: rho_mid_rm,
        primary_label: "fluid_density".into(),
        overlay_fields: overlays,
        contours: contours_mid,
        summary_metrics: BTreeMap::from([
            ("pressure_drop_pa".into(), sol.eval.pressure_drop_pa),
            ("peak_temp_k".into(), sol.eval.max_heated_temp_k),
            ("final_vol_frac".into(), sol.final_vol_frac),
            ("surface_area_m2".into(), mesh.surface_area()),
            ("volume_m3".into(), mesh.volume()),
        ]),
        mesh_3d: Some(preview),
        volume_field_3d: Some(vol_field),
        annotations_3d: annotations_3d.clone(),
        ..Default::default()
    };

    if let Some(f_rho) = snapshot_to_field(comp, "3D mid-Z fluid density", "-", &snap, false) {
        res.pde_fields.push(f_rho);
    }
    if let Some(f_vel) =
        grid_row_major_to_field(comp, "3D mid-Z velocity magnitude", "m/s", bbox_2d, nx, ny, &vel_mid_rm, vec![])
    {
        res.pde_fields.push(f_vel);
    }
    if is_cht
        && let Some(f_t) =
            grid_row_major_to_field(comp, "3D mid-Z temperature field", "K", bbox_2d, nx, ny, &temp_mid_rm, vec![])
    {
        res.pde_fields.push(f_t);
    }

    let mut c_metrics = BTreeMap::new();
    c_metrics.insert("pressure_drop_pa".into(), sol.eval.pressure_drop_pa);
    c_metrics.insert("power_dissipation_w".into(), sol.eval.power_dissipation_w);
    c_metrics.insert("peak_temp_k".into(), sol.eval.max_heated_temp_k);
    c_metrics.insert("final_vol_frac".into(), sol.final_vol_frac);
    let constraints = vec![ConstraintMargin::le("fluid_vol_frac", sol.final_vol_frac, vol_frac + 1e-3, "-")];

    let mut morph_steps: Vec<(usize, f64, TopologySnapshot)> = Vec::new();
    let n_m = sol.morph_snapshots.len();
    for (idx, (it_id, obj_val, rho_3d)) in sol.morph_snapshots.iter().enumerate() {
        if idx + 1 == n_m {
            break;
        }
        let vf_m = rho_3d.iter().sum::<f64>() / nc.max(1) as f64;
        let mc = slice_col(rho_3d);
        let m_snap = TopologySnapshot {
            bbox_2d,
            grid_nx: nx,
            grid_ny: ny,
            primary_field: col_to_row_major(nx, ny, &mc),
            primary_label: "fluid_density".into(),
            overlay_fields: BTreeMap::new(),
            contours: extract_density_contours_2d(bbox_2d, nx, ny, &mc, 0.5, "fluid_channel"),
            summary_metrics: BTreeMap::from([("final_vol_frac".into(), vf_m)]),
            annotations_3d: annotations_3d.clone(),
            ..Default::default()
        };
        morph_steps.push((*it_id, *obj_val, m_snap));
    }
    morph_steps.push((sol.iterations.max(1), final_obj, snap));

    res.topopt = Some(build_continuum_study_result(
        format!("{prob_str} (3D {nx}x{ny}x{nz})"),
        "fluid_cht_3d_objective",
        obj_unit,
        true,
        &sol.objective_history,
        constraints,
        c_metrics,
        morph_steps,
        elapsed_ms,
    ));

    log(&format!(
        "{comp}: {prob_str} [3D {nx}x{ny}x{nz}, backend={}, Re={reynolds:.1}, Vf={vol_frac:.2}]: obj {init_obj:.4e} -> {final_obj:.4e} ({:.1}% reduction), dP={:.2} Pa, T_peak={:.2} K, {} iters",
        sol.eval.solver_backend_used,
        100.0 * reduction,
        sol.eval.pressure_drop_pa,
        sol.eval.max_heated_temp_k,
        sol.iterations
    ));
    Ok(())
}

pub(super) fn run_topopt_fluid_cht(
    p: &P<'_>,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: Option<&dyn Fn(f64, &str)>,
    log: &mut dyn FnMut(&str),
) -> Result<(), String> {
    let ext_fluid = find_connected_part(p.project, p.comp.id, "fluid", &["cfd_domain"])
        .map(|dom| extract_fluid_cht_from_map(p.project, p.case, dom, p.comp));
    let tp = TopoptFluidChtParams::try_read(p)?;
    if tp.dim_mode.contains("3D") {
        return run_topopt_fluid_cht_3d(p, res, cancel, progress, log, ext_fluid.as_ref());
    }

    let comp = p.comp.name.as_str();
    let prob_str = tp.problem;
    let nx = tp.nx.clamp(8, 120) as usize;
    let ny = tp.ny.clamp(6, 100) as usize;
    let vol_frac = tp.vol_frac.clamp(0.05, 0.95);
    let reynolds = tp.reynolds.max(0.0);
    let weight_p = tp.weight_pressure.clamp(0.0, 1.0);
    let max_iter = tp.max_iter.clamp(2, 300) as usize;

    if prob_str.contains("Implicit Channel") {
        let mut phys = ImplicitChannelChtPhysics::cold_plate_capsules(nx, ny, vol_frac, 2)?;
        if let Some(ref ext) = ext_fluid {
            apply_fluid_cht_map_props(&mut phys.problem, ext, true, comp, log);
        }
        if reynolds > 1e-6 {
            phys.problem.include_convection = true;
            // Characteristic inlet height 0.024 m, peak inlet speed 0.02 m/s, using connected rho.
            let mu = (phys.problem.rho_fluid_kg_m3 * 0.02 * 0.024 / reynolds).clamp(1e-5, 1.0);
            let scale = (mu / phys.problem.mu_pa_s).clamp(0.05, 50.0);
            phys.problem.mu_pa_s = mu;
            phys.problem.alpha_max = (phys.problem.alpha_max * scale).clamp(1e4, 1e8);
        } else {
            phys.problem.include_convection = false;
        }

        let max_evals = max_iter.clamp(8, 200);
        let init_doe = (max_evals / 2).clamp(4, 16).min(max_evals);
        let cfg = TopOptStudyConfig {
            mode: TopOptMode::ImplicitMmv,
            method: TopOptSearchMethod::Auto,
            max_evals,
            init_doe,
            batch_size: 4,
            seed: 51,
            enable_stage0_rejection: true,
            polish_best: false,
            polish_max_evals: 0,
            run_tolerance_uq: false,
            uq_samples: 0,
            uq_rel_sigma: 0.02,
            store_snapshots: true,
        };
        if let Some(cb) = progress {
            cb(0.15, "Evaluating implicit CHT channel candidates");
        }
        let mut study = run_topopt_study(&phys, &cfg, cancel, None)?;
        if cancel.load(Ordering::Relaxed) {
            return Err(crate::exec::STOPPED.into());
        }

        // ImplicitChannelChtPhysics stores primary/overlay arrays in MAC col-major order without
        // contours. Normalize every snapshot to row-major (`iy * nx + ix`) and extract smooth
        // `rho = 0.5` Marching-Squares fluid-channel contours for the Topology Morph Inspector.
        let normalize_cht_snap = |snap: &mut TopologySnapshot| {
            let snx = snap.grid_nx;
            let sny = snap.grid_ny;
            if snx < 2 || sny < 2 || snap.primary_field.len() != snx * sny {
                return;
            }
            if snap.contours.is_empty() {
                snap.contours =
                    extract_density_contours_2d(snap.bbox_2d, snx, sny, &snap.primary_field, 0.5, "fluid_channel");
            }
            snap.primary_field = col_to_row_major(snx, sny, &snap.primary_field);
            for arr in snap.overlay_fields.values_mut() {
                if arr.len() == snx * sny {
                    *arr = col_to_row_major(snx, sny, arr);
                }
            }
        };
        let ann_impl = fluid_cht_annotations(&phys.problem, false);
        if let Some(ref mut base) = study.baseline_candidate
            && let Some(ref mut snap) = base.snapshot
        {
            normalize_cht_snap(snap);
            snap.annotations_2d = ann_impl.clone();
        }
        for cand in &mut study.candidates {
            if let Some(ref mut snap) = cand.snapshot {
                normalize_cht_snap(snap);
                snap.annotations_2d = ann_impl.clone();
            }
        }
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
        if let Some(idx) = winner_idx
            && let Some(ref mut snap) = study.candidates[idx].snapshot
        {
            attach_extruded_3d_preview(
                snap,
                phys.problem.depth_m,
                [72, 164, 232, 235],
                &prob_str,
                Some(("temperature_k", "K")),
                res,
                p.comp.id,
            );
        }

        let base_cand = study.baseline_candidate.as_ref();
        let best_cand = select_winner(&study);
        let base_dp = base_cand
            .filter(|c| c.highest_stage_reached >= 1)
            .and_then(|c| c.objectives.first().copied())
            .unwrap_or(f64::NAN);
        let best_dp = best_cand
            .filter(|c| c.highest_stage_reached >= 1)
            .and_then(|c| c.objectives.first().copied())
            .unwrap_or(f64::NAN);
        let best_t = best_cand
            .filter(|c| c.highest_stage_reached >= 1)
            .and_then(|c| c.objectives.get(1).copied())
            .unwrap_or(f64::NAN);
        let dp_red = if base_dp.is_finite() && best_dp.is_finite() && base_dp.abs() > 1e-12 {
            (base_dp - best_dp) / base_dp.abs()
        } else {
            0.0
        };
        let feasible_count = study.candidates.iter().filter(|c| c.feasible).count();
        let pareto_count = study.pareto_indices.len();

        push_metric(res, comp, "pressure_drop_pa", best_dp, "Pa");
        push_metric(res, comp, "peak_temp_k", best_t, "K");
        push_metric(res, comp, "dissipation_reduction_ratio", dp_red, "-");
        push_metric(res, comp, "feasible_count", feasible_count as f64, "-");
        push_metric(res, comp, "pareto_count", pareto_count as f64, "-");
        push_scalar_channel(res, comp, "pressure_drop_pa", "Pa", best_dp);
        push_scalar_channel(res, comp, "peak_temp_k", "K", best_t);

        if study.convergence_best_obj0.len() >= 2 {
            let evs: Vec<f64> = study.convergence_best_obj0.iter().map(|&(e, _)| e as f64).collect();
            let dps: Vec<f64> = study.convergence_best_obj0.iter().map(|&(_, v)| v).collect();
            push_curve(res, comp, "best pressure drop", "evaluation", "-", "Pa", evs, dps);
        }
        if study.pareto_indices.len() >= 2 {
            let mut pts: Vec<(f64, f64)> = study
                .pareto_indices
                .iter()
                .filter_map(|&idx| {
                    let c = &study.candidates[idx];
                    (c.objectives.len() >= 2).then_some((c.objectives[0], c.objectives[1]))
                })
                .collect();
            pts.sort_by(|a, b| a.0.total_cmp(&b.0));
            let (px, py): (Vec<f64>, Vec<f64>) = pts.into_iter().unzip();
            push_curve(res, comp, "Pareto front (peak temp vs pressure drop)", "pressure drop", "Pa", "K", px, py);
        }

        if let Some(snap) = best_cand.and_then(|c| c.snapshot.as_ref()) {
            // Snapshots were normalized above to row-major (`iy * nx + ix`) with smooth contours.
            if let Some(f_rho) = snapshot_to_field(comp, "2D fluid density", "-", snap, false) {
                res.pde_fields.push(f_rho);
            }
            if let Some(t_arr) = snap.overlay_fields.get("temperature_k") {
                if let Some(f_t) = grid_row_major_to_field(
                    comp,
                    "2D temperature field",
                    "K",
                    snap.bbox_2d,
                    snap.grid_nx,
                    snap.grid_ny,
                    t_arr,
                    vec![],
                ) {
                    res.pde_fields.push(f_t);
                }
            }
            if let Some(v_arr) = snap.overlay_fields.get("velocity_mag_m_s") {
                if let Some(f_v) = grid_row_major_to_field(
                    comp,
                    "2D velocity magnitude",
                    "m/s",
                    snap.bbox_2d,
                    snap.grid_nx,
                    snap.grid_ny,
                    v_arr,
                    vec![],
                ) {
                    res.pde_fields.push(f_v);
                }
            }
        }

        log(&format!(
            "{comp}: {prob_str} ({nx}x{ny}, {} evals, {feasible_count} feasible): dP = {best_dp:.2} Pa, T_peak = {best_t:.2} K",
            study.total_evals
        ));
        res.topopt = Some(study);
        return Ok(());
    }

    // Mode C continuum Darcy-Brinkman MMA optimization
    let t0 = Instant::now();
    if let Some(cb) = progress {
        cb(0.10, "Running Darcy-Brinkman fluid/CHT MMA optimization");
    }
    let is_multi_die = prob_str.contains("Multi-Die");
    let is_cht = prob_str.contains("Cold Plate");
    let mut prob = if prob_str.contains("Pipe Bend") {
        FluidChtProblem::pipe_bend_2d(nx, ny, vol_frac)
    } else if prob_str.contains("Diffuser") {
        FluidChtProblem::diffuser_2d(nx, ny, vol_frac)
    } else if is_multi_die {
        FluidChtProblem::cold_plate_multi_die_cht_2d(nx, ny, vol_frac)
    } else {
        FluidChtProblem::cold_plate_cht_2d(nx, ny, vol_frac)
    };

    if let Some(ref ext) = ext_fluid {
        apply_fluid_cht_map_props(&mut prob, ext, is_cht, comp, log);
    }

    if is_cht {
        if reynolds > 1e-6 {
            prob.include_convection = true;
            let u_ref = if is_multi_die { 0.025 } else { 0.02 };
            let mu = (prob.rho_fluid_kg_m3 * u_ref * 0.024 / reynolds).clamp(1e-5, 1.0);
            let scale = (mu / prob.mu_pa_s).clamp(0.05, 50.0);
            prob.mu_pa_s = mu;
            prob.alpha_max = (prob.alpha_max * scale).clamp(1e4, 1e8);
        } else {
            prob.include_convection = false;
        }
        prob.objective = FluidChtObjective::WeightedPareto {
            w_dp: weight_p,
            w_tks: 1.0 - weight_p,
            dp_ref_pa: 0.0,
            dt_ref_k: 0.0,
            t_ref_k: prob.t_inlet_ref_k,
            w_phi: 0.0,
            phi_ref_w: 1.0,
            w_unif: 0.0,
            unif_ref: 1.0,
        };
    } else if reynolds > 1e-6 {
        prob.include_convection = true;
        // Characteristic inlet width 0.2 m, unit speed, mu = 1 Pa*s -> rho = Re / 0.2 (bounded for laminar stability).
        prob.rho_fluid_kg_m3 = (reynolds / 0.2).clamp(0.0, 400.0);
    }

    let beta_schedule = if is_multi_die {
        sharp_beta_schedule(max_iter)
    } else {
        BetaSchedule {
            beta_init: 1.0,
            beta_max: 8.0,
            factor: 2.0,
            step_iters: (max_iter / 3).max(5),
            start_iter: (max_iter / 3).max(5),
        }
    };
    prob.topopt_cfg = FluidChtTopOptConfig {
        max_iter,
        use_heaviside: true,
        beta_schedule,
        q_brinkman_stages: vec![(0, 0.01), (max_iter / 2, 0.1)],
        ..FluidChtTopOptConfig::default()
    };

    if cancel.load(Ordering::Relaxed) {
        return Err(crate::exec::STOPPED.into());
    }
    let sol = solve_fluid_cht_topopt(&prob)?;
    if cancel.load(Ordering::Relaxed) {
        return Err(crate::exec::STOPPED.into());
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    let init_obj = sol.objective_history.first().copied().unwrap_or(sol.eval.objective_value);
    let final_obj = sol.objective_history.last().copied().unwrap_or(sol.eval.objective_value);
    let reduction = if init_obj.abs() > 1e-30 { (init_obj - final_obj) / init_obj.abs() } else { 0.0 };

    let iters: Vec<f64> = (1..=sol.objective_history.len()).map(|i| i as f64).collect();
    let obj_unit = if is_cht { "-" } else { "W" };
    push_curve(res, comp, "objective", "iteration", "-", obj_unit, iters.clone(), sol.objective_history.clone());
    push_curve(res, comp, "fluid volume fraction", "iteration", "-", "-", iters, sol.vol_frac_history.clone());

    push_metric(res, comp, "initial_objective", init_obj, obj_unit);
    push_metric(res, comp, "final_objective", final_obj, obj_unit);
    push_metric(res, comp, "dissipation_reduction_ratio", reduction, "-");
    push_metric(res, comp, "pressure_drop_pa", sol.eval.pressure_drop_pa, "Pa");
    push_metric(res, comp, "power_dissipation_w", sol.eval.power_dissipation_w, "W");
    push_metric(res, comp, "peak_temp_k", sol.eval.max_heated_temp_k, "K");
    push_metric(res, comp, "mean_heated_temp_k", sol.eval.mean_heated_temp_k, "K");
    push_metric(res, comp, "final_vol_frac", sol.final_vol_frac, "-");
    push_metric(res, comp, "mass_imbalance_rel", sol.eval.mass_imbalance_rel, "-");
    push_metric(res, comp, "energy_imbalance_rel", sol.eval.energy_imbalance_rel, "-");
    push_metric(res, comp, "iterations", sol.iterations as f64, "-");

    push_scalar_channel(res, comp, "pressure_drop_pa", "Pa", sol.eval.pressure_drop_pa);
    push_scalar_channel(res, comp, "power_dissipation_w", "W", sol.eval.power_dissipation_w);
    push_scalar_channel(res, comp, "peak_temp_k", "K", sol.eval.max_heated_temp_k);
    push_scalar_channel(res, comp, "dissipation_reduction_ratio", "-", reduction);

    let bbox = ([0.0, 0.0], [prob.lx_m, prob.ly_m]);
    let rho_rm = col_to_row_major(nx, ny, &sol.rho_phys);
    let contours_final = extract_density_contours_2d(bbox, nx, ny, &sol.rho_phys, 0.5, "fluid_channel");
    let vel_col: Vec<f64> = sol.eval.u_cell.iter().zip(&sol.eval.v_cell).map(|(u, v)| u.hypot(*v)).collect();
    let vel_rm = col_to_row_major(nx, ny, &vel_col);
    let temp_rm = col_to_row_major(nx, ny, &sol.eval.t_cell);

    let mut overlays = BTreeMap::new();
    overlays.insert("velocity_mag_m_s".into(), vel_rm.clone());
    if is_cht {
        overlays.insert("temperature_k".into(), temp_rm.clone());
    }
    let annotations = fluid_cht_annotations(&prob, is_multi_die);
    let mut snap = TopologySnapshot {
        bbox_2d: bbox,
        grid_nx: nx,
        grid_ny: ny,
        primary_field: rho_rm,
        primary_label: "fluid_density".into(),
        overlay_fields: overlays,
        contours: contours_final,
        summary_metrics: BTreeMap::from([
            ("pressure_drop_pa".into(), sol.eval.pressure_drop_pa),
            ("peak_temp_k".into(), sol.eval.max_heated_temp_k),
            ("final_vol_frac".into(), sol.final_vol_frac),
        ]),
        annotations_2d: annotations.clone(),
        ..Default::default()
    };
    let extrude_t = if is_cht { prob.depth_m } else { (0.12 * prob.lx_m.min(prob.ly_m)).max(0.005) };
    let cht_ov = if is_cht { Some(("temperature_k", "K")) } else { Some(("velocity_mag_m_s", "m/s")) };
    attach_extruded_3d_preview(&mut snap, extrude_t, [72, 164, 232, 235], &prob_str, cht_ov, res, p.comp.id);
    if let Some(f_rho) = snapshot_to_field(comp, "2D fluid density", "-", &snap, false) {
        res.pde_fields.push(f_rho);
    }
    if let Some(f_vel) = grid_row_major_to_field(comp, "2D velocity magnitude", "m/s", bbox, nx, ny, &vel_rm, vec![]) {
        res.pde_fields.push(f_vel);
    }
    if is_cht
        && let Some(f_t) = grid_row_major_to_field(comp, "2D temperature field", "K", bbox, nx, ny, &temp_rm, vec![])
    {
        res.pde_fields.push(f_t);
    }

    let mut c_metrics = BTreeMap::new();
    c_metrics.insert("pressure_drop_pa".into(), sol.eval.pressure_drop_pa);
    c_metrics.insert("power_dissipation_w".into(), sol.eval.power_dissipation_w);
    c_metrics.insert("peak_temp_k".into(), sol.eval.max_heated_temp_k);
    c_metrics.insert("final_vol_frac".into(), sol.final_vol_frac);
    let constraints = vec![ConstraintMargin::le("fluid_vol_frac", sol.final_vol_frac, vol_frac + 1e-3, "-")];

    let mut morph_steps: Vec<(usize, f64, TopologySnapshot)> = Vec::new();
    let n_m = sol.morph_snapshots.len();
    for (idx, (it_id, obj_val, rho_col)) in sol.morph_snapshots.iter().enumerate() {
        if idx + 1 == n_m {
            break;
        }
        let vf_m = rho_col.iter().sum::<f64>() / (nx * ny).max(1) as f64;
        let m_snap = TopologySnapshot {
            bbox_2d: bbox,
            grid_nx: nx,
            grid_ny: ny,
            primary_field: col_to_row_major(nx, ny, rho_col),
            primary_label: "fluid_density".into(),
            overlay_fields: BTreeMap::new(),
            contours: extract_density_contours_2d(bbox, nx, ny, rho_col, 0.5, "fluid_channel"),
            summary_metrics: BTreeMap::from([("final_vol_frac".into(), vf_m)]),
            annotations_2d: annotations.clone(),
            ..Default::default()
        };
        morph_steps.push((*it_id, *obj_val, m_snap));
    }
    if morph_steps.is_empty() {
        let init_rho = vec![vol_frac; nx * ny];
        let init_snap = TopologySnapshot {
            bbox_2d: bbox,
            grid_nx: nx,
            grid_ny: ny,
            primary_field: init_rho.clone(),
            primary_label: "fluid_density".into(),
            overlay_fields: BTreeMap::new(),
            contours: extract_density_contours_2d(bbox, nx, ny, &init_rho, 0.5, "fluid_channel"),
            summary_metrics: BTreeMap::from([("final_vol_frac".into(), vol_frac)]),
            annotations_2d: annotations,
            ..Default::default()
        };
        morph_steps.push((0usize, init_obj, init_snap));
    }
    morph_steps.push((sol.iterations.max(1), final_obj, snap));
    res.topopt = Some(build_continuum_study_result(
        prob_str.clone(),
        "fluid_cht_objective",
        obj_unit,
        true,
        &sol.objective_history,
        constraints,
        c_metrics,
        morph_steps,
        elapsed_ms,
    ));

    log(&format!(
        "{comp}: {prob_str} ({nx}x{ny}, Re={reynolds:.1}, Vf={vol_frac:.2}): obj {init_obj:.4e} -> {final_obj:.4e} ({:.1}% reduction), dP={:.2} Pa, T_peak={:.2} K, {} iters",
        100.0 * reduction,
        sol.eval.pressure_drop_pa,
        sol.eval.max_heated_temp_k,
        sol.iterations
    ));
    Ok(())
}
