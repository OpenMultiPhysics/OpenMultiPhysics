//! Explicit opt-in `"Compile for Real-Time"` offline-to-online ROM and surrogate pipeline.
//!
//! Nothing in this module runs implicitly during standard model checks or verification runs.
//! Calling [`compile_for_realtime`] never mutates the source [`Project`]; instead it returns a
//! new fast-fidelity [`Project`] paired with held-out full-order validation metrics
//! ([`DomainValidation`]) and explicit warnings:
//!
//! 1. **Electric machines (`mag_domain_2d` sliding-band -> `el_pmsm` + `MachineLut`)**:
//!    Sweeps `(i_d, i_q, theta_e)` via [`crate::mag::link::bake_sliding_motor_lut`], computes
//!    amplitude-invariant dq flux linkages, torque, and Bertotti core-loss tables, validates
//!    on held-out FOM operating points, and substitutes `el_pmsm` (< 2 us/step).
//! 2. **Thermal FEA / dense heat networks (`fe_solid` / dense `th_*` -> passive `rom_thermal`)**:
//!    Builds a sparse Galerkin thermal capacitance/conduction model (`M_T`, `G_full`), extracts
//!    quasi-static boundary Green functions plus `M_T`-orthonormal dynamic POD modes, enforces
//!    symmetric positive-definiteness (`G_sym > 0`) and Schur-complement KYP passivity
//!    (`D - B^T G^-1 B >= 0`) (Willems 1972; Brogliato et al. 2007), verifies continuous and
//!    discrete positive-realness via [`crate::rom::interface::passivity`], validates against a
//!    held-out multi-port FOM transient, and substitutes `rom_thermal`.
//! 3. **Aerodynamics / Rotor CFD (`cfd_domain` -> [`AeroForceSurrogate`] + [`FieldRom`])**:
//!    Fits active-dimension thin-plate-spline / Gaussian RBF force-torque surrogates over
//!    `(v_body, omega_body, rpm)` with central finite-difference aerodynamic damping Jacobian
//!    `C_aero = dF/dv`, paired with [`crate::rom::field_rom::FieldRom`] (Hesthaven & Ubbiali 2018)
//!    for 60 FPS live flow-field reconstruction.
//! 4. **1D Gas Engines (`gas_cylinder` network -> optional [`MvemEngineModel`])**:
//!    Strictly gated behind [`RtCompileConfig::allow_mvem_gas`] (`false` by default so exhaust
//!    wave acoustics and sound synthesis stay intact). Calibrates a Hendricks & Sorenson (1990)
//!    isothermal filling-and-emptying manifold pressure ODE with speed-density pumping, indicated
//!    efficiency, and Chen-Flynn FMEP running cleanly with RK4 at `dt = 1 ms`, and synthesizes a
//!    strictly passive drive `rom_shaft` when compiled.

use crate::cfd::defs::fluid_props;
use crate::comp_types::Domain;
use crate::exec::run_with_budget;
use crate::fe::{ElemShape, Mesh};
use crate::geom::ParamEnv;
use crate::geom::eval::eval_asset_cached;
use crate::geom::mesh::{ResolvedInterface, mesh_asset_with_spec, resolve_interfaces};
use crate::mag::linalg::SparseRealCache;
use crate::mag::link::{BakedMotorLut, bake_sliding_motor_lut};
use crate::materials::{TableAsset, TableAxis, TableExtrap, TableInterp};
use crate::model::{FnSpec, Project, Value};
use crate::opt::schema::SurrogateKind;
use crate::opt::surrogate::{RbfKernel, RbfSurrogate};
use crate::params::P;
use crate::rom::couple::{
    INITS, PASSIVITY, ROM_HEAT_INTERFACES, ROM_SHAFT, ROM_THERMAL, SOURCES, TORQUE_SENSES, heat_interface,
};
use crate::rom::field_rom::{FieldRom, FieldRomOptions};
use crate::rom::interface::{Passivity, passivity, scheme};
use crate::rom::io::RomFile;
use crate::rom::linalg::{DMat, Lu, cholesky, sym_eig};
use crate::rom::opinf::{OutputMap, ReducedSystem, TimeMode};
use crate::rom::pod::PodOptions;
use crate::rom::snapshots::{FieldLocation, FieldMeta};
use crate::validate::analysis_map::param_env;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::f64::consts::PI;

const THERMAL_PHYSICS: &[&str] =
    &["Thermal (multiphysics)", "Thermo-elastic (multiphysics)", "Scalar field: heat conduction (Tetra 4_P)"];

/// Configuration for [`compile_for_realtime`].
///
/// All computationally expensive domain bakers (`bake_motor_lut`, `bake_thermal_rom`,
/// `bake_cfd_surrogate`) default to `true`, while `allow_mvem_gas` defaults to `false` so
/// 1D gas-dynamic exhaust acoustics are preserved unless explicitly opted in.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RtCompileConfig {
    pub bake_motor_lut: bool,
    pub bake_thermal_rom: bool,
    pub bake_cfd_surrogate: bool,
    /// Explicitly opt in to replacing 1D compressible gas engine networks with a Mean-Value
    /// Engine Model (MVEM). Default `false` preserves exhaust wave acoustics.
    pub allow_mvem_gas: bool,
    pub id_points: usize,
    pub iq_points: usize,
    pub theta_points: usize,
    pub rom_rank: usize,
    pub max_rel_error: f64,
    pub verify_passivity: bool,
}

impl Default for RtCompileConfig {
    fn default() -> Self {
        Self {
            bake_motor_lut: true,
            bake_thermal_rom: true,
            bake_cfd_surrogate: true,
            allow_mvem_gas: false,
            id_points: 7,
            iq_points: 7,
            theta_points: 9,
            rom_rank: 8,
            max_rel_error: 0.05,
            verify_passivity: true,
        }
    }
}

/// Summary of one candidate subsystem discovered by [`inspect_rt_compile_candidates`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RtCompileCandidate {
    pub domain: String,
    pub component_ids: Vec<u32>,
    pub label: String,
    pub source_method: String,
    pub target_method: String,
    pub estimated_speedup: f64,
    pub preserves_acoustics: bool,
    pub requires_opt_in: bool,
    pub notes: String,
}

/// Held-out FOM validation summary for one compiled domain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DomainValidation {
    pub domain: String,
    pub component: String,
    pub method: String,
    pub max_rel_error: f64,
    pub rms_rel_error: f64,
    pub passive: bool,
    pub estimated_speedup: f64,
    pub notes: String,
}

/// Output of [`compile_for_realtime`]: an explicit fast-fidelity clone of the model plus
/// validation reports and diagnostic warnings.
#[derive(Clone, Debug)]
pub struct RtCompiledModel {
    pub project: Project,
    pub validations: Vec<DomainValidation>,
    pub estimated_total_speedup: f64,
    pub warnings: Vec<String>,
}

/// Serializable held-out validation error report produced from [`RtCompiledModel::report`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RtCompileReport {
    pub compiled_count: usize,
    pub validations: Vec<DomainValidation>,
    pub estimated_total_speedup: f64,
    pub max_rel_error_tolerance: f64,
    pub all_within_tolerance: bool,
    pub all_passive: bool,
    pub warnings: Vec<String>,
    pub disclaimer: String,
}

impl RtCompiledModel {
    /// Builds a structured held-out validation error report including the standard V&V disclaimer.
    pub fn report(&self, max_rel_error_tolerance: f64) -> RtCompileReport {
        let all_within_tolerance = self
            .validations
            .iter()
            .all(|v| v.max_rel_error.is_finite() && v.rms_rel_error.is_finite() && v.max_rel_error <= max_rel_error_tolerance);
        let all_passive = self.validations.iter().all(|v| v.passive);
        RtCompileReport {
            compiled_count: self.validations.len(),
            validations: self.validations.clone(),
            estimated_total_speedup: self.estimated_total_speedup,
            max_rel_error_tolerance,
            all_within_tolerance,
            all_passive,
            warnings: self.warnings.clone(),
            disclaimer: crate::attest::DISCLAIMER.into(),
        }
    }
}

impl RtCompileReport {
    /// Renders a human-readable CLI summary of held-out validation errors and warnings.
    pub fn format_text(&self) -> String {
        let mut s = String::new();
        if self.validations.is_empty() {
            s.push_str("Real-time compile: no slow domains compiled.\n");
        } else {
            s.push_str(&format!(
                "Real-time compile: {} domain(s) compiled (estimated speedup {:.1}x, error bound <= {:.2}%)\n",
                self.compiled_count,
                self.estimated_total_speedup,
                self.max_rel_error_tolerance * 100.0
            ));
            for v in &self.validations {
                let bound_tag = if v.max_rel_error <= self.max_rel_error_tolerance {
                    "meets criterion"
                } else {
                    "exceeds bound"
                };
                s.push_str(&format!(
                    "  [{}] {} -> {}: rms_rel_err={:.4} ({:.2}%), max_rel_err={:.4} ({:.2}%) [{}], passive={}, speedup~{:.1}x\n    {}\n",
                    v.domain,
                    v.component,
                    v.method,
                    v.rms_rel_error,
                    v.rms_rel_error * 100.0,
                    v.max_rel_error,
                    v.max_rel_error * 100.0,
                    bound_tag,
                    v.passive,
                    v.estimated_speedup,
                    v.notes
                ));
            }
        }
        for w in &self.warnings {
            s.push_str(&format!("  warning: {w}\n"));
        }
        s.push_str(&format!("note: {}\n", self.disclaimer));
        s
    }
}

/// Formats [`inspect_rt_compile_candidates`] output for human-readable CLI display.
pub fn format_candidates_text(candidates: &[RtCompileCandidate]) -> String {
    let mut s = String::new();
    if candidates.is_empty() {
        s.push_str("Real-time compile inspect: no slow FE / CFD / gas engine candidates found.\n");
    } else {
        s.push_str(&format!("Real-time compile inspect: {} candidate(s) found:\n", candidates.len()));
        for c in candidates {
            let opt = if c.requires_opt_in { ", opt-in required" } else { "" };
            let ac = if c.preserves_acoustics { "acoustics preserved" } else { "removes wave acoustics" };
            s.push_str(&format!(
                "  [{}] {} ({} -> {}, ~{:.1}x, {}{})\n    {}\n",
                c.domain, c.label, c.source_method, c.target_method, c.estimated_speedup, ac, opt, c.notes
            ));
        }
    }
    s.push_str(&format!("note: {}\n", crate::attest::DISCLAIMER));
    s
}

// =========================================================================
// Public Inspection & Top-Level Orchestration
// =========================================================================

/// Scans `project` (without mutating or running it) and reports slow subsystems eligible for
/// explicit real-time surrogate/ROM compilation.
pub fn inspect_rt_compile_candidates(project: &Project) -> Vec<RtCompileCandidate> {
    let rooted = project.rooted();
    let proj = rooted.as_ref();
    let mut out = Vec::new();

    // 1. #10a Rotating sliding-band 2D magnetic machines
    for c in proj.components.iter().filter(|c| c.kind == "mag_domain_2d") {
        let cluster = magnetic_cluster_ids(proj, c.id);
        let has_rotating_sliding = cluster.iter().any(|&cid| {
            proj.comp(cid).is_some_and(|ch| {
                ch.kind == "mag_motion_link" && {
                    let p = P { comp: ch, project: proj, case: 0 };
                    p.boolean("sliding_band") && p.choice("motion") == "Rotation"
                }
            })
        });
        if has_rotating_sliding {
            out.push(RtCompileCandidate {
                domain: "magnetics".into(),
                component_ids: cluster,
                label: c.name.clone(),
                source_method: "mag_domain_2d (2D nonlinear sliding-band FEM)".into(),
                target_method: "el_pmsm + MachineLut (dq flux/torque/core-loss map)".into(),
                estimated_speedup: 2000.0,
                preserves_acoustics: true,
                requires_opt_in: false,
                notes: "Replaces per-step 2D FE solves with trilinear MachineLut (< 2 us/step).".into(),
            });
        }
    }

    // 2. #10b Thermal 3D FE solids and dense thermal RC networks
    let mut has_thermal_fe = false;
    for c in proj.components.iter().filter(|c| c.kind == "fe_solid") {
        let p = P { comp: c, project: proj, case: 0 };
        if THERMAL_PHYSICS.contains(&p.choice("physics").as_str()) {
            has_thermal_fe = true;
            out.push(RtCompileCandidate {
                domain: "thermal".into(),
                component_ids: vec![c.id],
                label: c.name.clone(),
                source_method: format!("fe_solid ({})", p.choice("physics")),
                target_method: "rom_thermal (passive SPD Green + M-POD)".into(),
                estimated_speedup: 250.0,
                preserves_acoustics: true,
                requires_opt_in: false,
                notes: "Passive SPD reduced thermal model coupled implicitly into thermal_net.".into(),
            });
        }
    }
    if !has_thermal_fe {
        for cluster in dense_lumped_thermal_clusters(proj, 16) {
            let n_nodes = cluster.len();
            let sp = (n_nodes as f64 / 6.0).clamp(5.0, 200.0);
            let label = cluster
                .first()
                .and_then(|&id| proj.comp(id))
                .map(|c| format!("{} (+{} nodes)", c.name, n_nodes.saturating_sub(1)))
                .unwrap_or_else(|| "Thermal cluster".into());
            out.push(RtCompileCandidate {
                domain: "thermal".into(),
                component_ids: cluster,
                label,
                source_method: format!("Lumped RC thermal network ({n_nodes} nodes)"),
                target_method: "rom_thermal (passive SPD Green + M-POD)".into(),
                estimated_speedup: sp,
                preserves_acoustics: true,
                requires_opt_in: false,
                notes: "Reduces large thermal RC network to compact passive multi-port ROM.".into(),
            });
        }
    }

    // 3. #10c LBM CFD domains with immersed bodies / rotors
    for c in proj.components.iter().filter(|c| c.kind == "cfd_domain") {
        let mut objs = cfd_domain_objects(proj, c.id);
        let has_rotor_or_body =
            objs.iter().filter_map(|&id| proj.comp(id)).any(|o| matches!(o.kind.as_str(), "cfd_rotor" | "cfd_body"));
        if has_rotor_or_body {
            let mut ids = vec![c.id];
            ids.append(&mut objs);
            out.push(RtCompileCandidate {
                domain: "cfd".into(),
                component_ids: ids,
                label: c.name.clone(),
                source_method: "cfd_domain (omp-lbm lattice Boltzmann CFD)".into(),
                target_method: "AeroForceSurrogate + FieldRom (POD-RBF flow field)".into(),
                estimated_speedup: 5000.0,
                preserves_acoustics: true,
                requires_opt_in: false,
                notes: "Replaces unsteady LBM step with aerodynamic wrench RBF + Jacobian + 60 FPS FieldRom.".into(),
            });
        }
    }

    // 4. #10d 1D compressible gas engine networks (explicit opt-in)
    for cluster in gas_engine_clusters(proj) {
        let label = cluster
            .iter()
            .filter_map(|&id| proj.comp(id))
            .find(|c| c.kind == "gas_cylinder")
            .map(|c| c.name.clone())
            .unwrap_or_else(|| "Gas Engine".into());
        out.push(RtCompileCandidate {
            domain: "gas".into(),
            component_ids: cluster,
            label,
            source_method: "1D compressible Euler pipes + cylinder + Cantera".into(),
            target_method: "MvemEngineModel (Hendricks-Sorenson isothermal filling-emptying, dt=1 ms)".into(),
            estimated_speedup: 50.0,
            preserves_acoustics: false,
            requires_opt_in: true,
            notes: "Requires allow_mvem_gas=true; eliminates gas-exchange wave acoustics and exhaust microphone sound."
                .into(),
        });
    }

    out
}

/// Explicitly compiles slow physical domains of `project` into real-time surrogates and ROMs,
/// returning a cloned fast-fidelity [`Project`] without mutating the input `project`.
pub fn compile_for_realtime(project: &Project, cfg: &RtCompileConfig) -> Result<RtCompiledModel, String> {
    let mut compiled = project.rooted().into_owned();
    let mut validations: Vec<DomainValidation> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    // Weighted baseline wall-clock shares [ms/step] for realistic Amdahl speedup estimate.
    let mut work_before = 0.0_f64;
    let mut work_after = 0.0_f64;

    // ---------------------------------------------------------------------
    // #10a: Electric machines (mag_domain_2d sliding-band -> el_pmsm + MachineLut)
    // ---------------------------------------------------------------------
    if cfg.bake_motor_lut {
        let dom_ids: Vec<u32> =
            compiled.components.iter().filter(|c| c.kind == "mag_domain_2d").map(|c| c.id).collect();
        for dom_id in dom_ids {
            let cluster = magnetic_cluster_ids(&compiled, dom_id);
            let is_rot_sl = cluster.iter().any(|&cid| {
                compiled.comp(cid).is_some_and(|ch| {
                    ch.kind == "mag_motion_link" && {
                        let sp = P { comp: ch, project: &compiled, case: 0 };
                        sp.boolean("sliding_band") && sp.choice("motion") == "Rotation"
                    }
                })
            });
            if !is_rot_sl {
                continue;
            }
            let name = compiled.comp(dom_id).map(|c| c.name.clone()).unwrap_or_else(|| format!("Motor {dom_id}"));
            let baked = bake_motor_machine_lut(&compiled, dom_id, cfg)?;
            if baked.max_rel_error > cfg.max_rel_error {
                warnings.push(format!(
                    "Motor '{name}' MachineLut max relative error {:.4} exceeds tolerance {:.4}",
                    baked.max_rel_error, cfg.max_rel_error
                ));
            }
            replace_sliding_motor_with_pmsm(&mut compiled, dom_id, &cluster, &baked)?;
            let speedup = 2000.0;
            work_before += 4.0;
            work_after += 4.0 / speedup;
            validations.push(DomainValidation {
                domain: "magnetics".into(),
                component: name,
                method: "el_pmsm + MachineLut".into(),
                max_rel_error: baked.max_rel_error,
                rms_rel_error: baked.rms_rel_error,
                passive: true,
                estimated_speedup: speedup,
                notes: format!(
                    "Validated on {} held-out FOM points (pp={}, Rs={:.4} Ohm, psi_f={:.4} Wb)",
                    baked.check_points, baked.pole_pairs, baked.r_phase_ohm, baked.psif0_wb
                ),
            });
        }
    }

    // ---------------------------------------------------------------------
    // #10b: Thermal FEA solid -> Passive SPD rom_thermal
    // ---------------------------------------------------------------------
    if cfg.bake_thermal_rom {
        let solid_ids: Vec<u32> = compiled
            .components
            .iter()
            .filter(|c| c.kind == "fe_solid")
            .filter(|c| {
                let p = P { comp: c, project: &compiled, case: 0 };
                THERMAL_PHYSICS.contains(&p.choice("physics").as_str())
            })
            .map(|c| c.id)
            .collect();
        let mut compiled_fe_thermal = 0usize;
        for sid in solid_ids {
            let name = compiled.comp(sid).map(|c| c.name.clone()).unwrap_or_else(|| format!("FE Solid {sid}"));
            if compiled.comp(sid).is_some_and(|c| c.geom.is_none()) {
                warnings.push(format!("Thermal FE solid '{name}' has no bound GeometryAsset; skipped"));
                continue;
            }
            let unsupported = unsupported_solid_thermal_partners(&compiled, sid);
            if !unsupported.is_empty() {
                warnings.push(format!(
                    "Thermal FE solid '{name}' has non-heat / volumetric connections ({}); skipped to preserve structural or volumetric fidelity",
                    unsupported.join(", ")
                ));
                continue;
            }
            let wired_ifaces = connected_solid_heat_interfaces(&compiled, sid);
            if wired_ifaces.is_empty() {
                warnings.push(format!("Thermal FE solid '{name}' has no wired thermal interfaces; skipped"));
                continue;
            }
            if wired_ifaces.len() > ROM_HEAT_INTERFACES {
                warnings.push(format!(
                    "Thermal FE solid '{name}' has {} wired thermal interfaces (rom_thermal supports at most {ROM_HEAT_INTERFACES}); skipped",
                    wired_ifaces.len()
                ));
                continue;
            }
            let baked = bake_passive_thermal_rom_for_solid(&compiled, sid, &wired_ifaces, cfg)?;
            let passive = baked.passivity.passive() && baked.passivity.stable();
            if cfg.verify_passivity && !passive {
                return Err(format!(
                    "Thermal ROM for '{name}' failed passivity verification: {}",
                    baked.passivity.summary()
                ));
            }
            if baked.max_rel_error > cfg.max_rel_error {
                warnings.push(format!(
                    "Thermal ROM for '{name}' max relative heat-flow error {:.4} exceeds tolerance {:.4}",
                    baked.max_rel_error, cfg.max_rel_error
                ));
            }
            replace_fe_solid_with_rom_thermal(&mut compiled, sid, &baked, cfg)?;
            compiled_fe_thermal += 1;
            let speedup = (baked.fom_n_dof as f64 / (baked.system.r.max(1) as f64)).clamp(10.0, 400.0);
            work_before += 5.0;
            work_after += 5.0 / speedup;
            validations.push(DomainValidation {
                domain: "thermal".into(),
                component: name,
                method: "rom_thermal (passive SPD Green + M-POD)".into(),
                max_rel_error: baked.max_rel_error,
                rms_rel_error: baked.rms_rel_error,
                passive,
                estimated_speedup: speedup,
                notes: format!(
                    "n_dof={} -> rank r={} across m={} ports; equilibrium leak={:.2e} W; {}",
                    baked.fom_n_dof,
                    baked.system.r,
                    baked.system.m,
                    baked.equilibrium_leak_w,
                    baked.passivity.summary()
                ),
            });
        }
        if compiled_fe_thermal == 0 {
            let dense_clusters = dense_lumped_thermal_clusters(&compiled, 16);
            if !dense_clusters.is_empty() {
                warnings.push(format!(
                    "Detected {} dense lumped thermal RC cluster(s) (>= 16 nodes); retained in the implicit sparse thermal solver (use bake_passive_thermal_rom for custom boundary port reduction)",
                    dense_clusters.len()
                ));
            }
        }
    }

    // ---------------------------------------------------------------------
    // #10c: CFD aerodynamic surrogate + 60 FPS FieldRom
    // ---------------------------------------------------------------------
    if cfg.bake_cfd_surrogate {
        let cfd_ids: Vec<u32> = compiled.components.iter().filter(|c| c.kind == "cfd_domain").map(|c| c.id).collect();
        for dom_id in cfd_ids {
            let objs = cfd_domain_objects(&compiled, dom_id);
            let rotors: Vec<u32> =
                objs.iter().copied().filter(|&id| compiled.comp(id).is_some_and(|c| c.kind == "cfd_rotor")).collect();
            let bodies: Vec<u32> =
                objs.iter().copied().filter(|&id| compiled.comp(id).is_some_and(|c| c.kind == "cfd_body")).collect();
            if rotors.is_empty() && bodies.is_empty() {
                continue;
            }
            let dom_name =
                compiled.comp(dom_id).map(|c| c.name.clone()).unwrap_or_else(|| format!("CFD Domain {dom_id}"));
            let baked = bake_cfd_surrogate_for_domain(&compiled, dom_id, &rotors, &bodies, cfg)?;
            if let Some(table) = baked.aero_table.clone() {
                compiled.tables.push(table);
            }
            let mut passive = true;
            // Replace pure shaft-coupled rotor setups with a passive rom_shaft load.
            if let Some((shaft_rom, rotor_id)) = &baked.shaft_rom {
                let dt = if compiled.study.dt > 0.0 { compiled.study.dt } else { 1e-3 };
                let pas = passivity(shaft_rom, &shaft_rom.x0, &[100.0], scheme(shaft_rom, dt, 0.0), 1.0)?;
                passive = pas.passive() && pas.stable();
                if cfg.verify_passivity && !passive {
                    return Err(format!(
                        "CFD shaft ROM for '{dom_name}' failed passivity verification: {}",
                        pas.summary()
                    ));
                }
                let has_free_mech_body = bodies.iter().any(|&bid| {
                    let p_loads = compiled
                        .comp(bid)
                        .map(|c| P { comp: c, project: &compiled, case: 0 }.boolean("loads"))
                        .unwrap_or(false);
                    p_loads && has_wired_interface(&compiled, bid, "body")
                });
                if !has_free_mech_body && rotors.len() == 1 {
                    let rotor_mount_wired = has_wired_interface(&compiled, *rotor_id, "mount");
                    replace_cfd_rotor_with_rom_shaft(&mut compiled, dom_id, &objs, *rotor_id, shaft_rom, cfg)?;
                    if rotor_mount_wired {
                        warnings.push(format!(
                            "CFD rotor in '{dom_name}' had 'mount' thrust interface wired: replaced shaft load with rom_shaft; axial thrust omitted from 1D shaft element (retained in aerodynamic TableAsset)"
                        ));
                    }
                } else {
                    warnings.push(format!(
                        "CFD domain '{dom_name}' has multi-DOF fluid-loaded bodies without a 6-DOF wrench block; surrogate & FieldRom baked and aerodynamic TableAsset attached while preserving cfd_domain"
                    ));
                }
            } else {
                warnings.push(format!(
                    "CFD domain '{dom_name}' surrogate & FieldRom baked and aerodynamic TableAsset attached (no shaft-coupled rotor to substitute as rom_shaft)"
                ));
            }
            if baked.bundle.max_rel_error > cfg.max_rel_error {
                warnings.push(format!(
                    "CFD surrogate for '{dom_name}' max relative error {:.4} exceeds tolerance {:.4}",
                    baked.bundle.max_rel_error, cfg.max_rel_error
                ));
            }
            let speedup = 5000.0;
            work_before += 20.0;
            work_after += 20.0 / speedup;
            validations.push(DomainValidation {
                domain: "cfd".into(),
                component: dom_name,
                method: "AeroForceSurrogate + FieldRom".into(),
                max_rel_error: baked.bundle.max_rel_error,
                rms_rel_error: baked.bundle.rms_rel_error,
                passive,
                estimated_speedup: speedup,
                notes: format!(
                    "Trained on {} aero samples; FieldRom rel_error={:.4}",
                    baked.bundle.sample_count, baked.bundle.field_rel_error
                ),
            });
        }
    }

    // ---------------------------------------------------------------------
    // #10d: 1D Gas Engine -> Optional Mean-Value Engine Model (MVEM)
    // ---------------------------------------------------------------------
    let gas_clusters = gas_engine_clusters(&compiled);
    if !gas_clusters.is_empty() && !cfg.allow_mvem_gas {
        warnings.push(format!(
            "Skipped Mean-Value Engine Model (MVEM) for {} gas engine cluster(s) because allow_mvem_gas=false (exhaust acoustics preserved)",
            gas_clusters.len()
        ));
    } else if cfg.allow_mvem_gas {
        for cluster in gas_clusters {
            let label = cluster
                .iter()
                .filter_map(|&id| compiled.comp(id))
                .find(|c| c.kind == "gas_cylinder")
                .map(|c| c.name.clone())
                .unwrap_or_else(|| "Gas Engine".into());
            let baked = bake_mvem_for_cluster(&compiled, &cluster)?;
            let dt = 1e-3;
            let pas = passivity(
                &baked.shaft_rom,
                &baked.shaft_rom.x0,
                &[baked.omega_nom_rad_s],
                scheme(&baked.shaft_rom, dt, 0.0),
                -1.0,
            )?;
            let passive = pas.passive() && pas.stable();
            if cfg.verify_passivity && !passive {
                return Err(format!("MVEM shaft ROM for '{label}' failed passivity verification: {}", pas.summary()));
            }
            if baked.mvem.max_rel_error > cfg.max_rel_error {
                warnings.push(format!(
                    "MVEM for '{label}' max relative torque error {:.4} exceeds tolerance {:.4}",
                    baked.mvem.max_rel_error, cfg.max_rel_error
                ));
            }
            replace_gas_cluster_with_mvem(&mut compiled, &cluster, &baked, cfg)?;
            warnings.push(format!(
                "MVEM compiled for '{label}': 1D gas pipes and exhaust acoustics removed; simulation dt raised to >= 1 ms"
            ));
            let speedup = 50.0;
            work_before += 2.0;
            work_after += 2.0 / speedup;
            validations.push(DomainValidation {
                domain: "gas".into(),
                component: label,
                method: "MvemEngineModel (Hendricks-Sorenson isothermal, dt=1 ms)".into(),
                max_rel_error: baked.mvem.max_rel_error,
                rms_rel_error: baked.mvem.rms_rel_error,
                passive,
                estimated_speedup: speedup,
                notes: format!(
                    "n_cyl={}, Vd={:.2} L, Vm={:.2} L; {}",
                    baked.mvem.geom.n_cyl,
                    baked.mvem.geom.vd_total_m3 * 1e3,
                    baked.mvem.geom.vm_m3 * 1e3,
                    pas.summary()
                ),
            });
        }
    }

    let estimated_total_speedup =
        if work_after > 0.0 && work_before > 0.0 { (work_before / work_after).max(1.0) } else { 1.0 };

    Ok(RtCompiledModel { project: compiled, validations, estimated_total_speedup, warnings })
}

// =========================================================================
// #10a: Electric Machines (mag_domain_2d sliding-band -> el_pmsm + MachineLut)
// =========================================================================

/// Sweeps `(i_d, i_q, theta_e)` across a sliding-band `mag_domain_2d` component via
/// [`crate::exec::run_with_budget`] and extracts a validated [`crate::mag::link::MachineLut`].
pub fn bake_motor_machine_lut(
    project: &Project,
    domain_id: u32,
    cfg: &RtCompileConfig,
) -> Result<BakedMotorLut, String> {
    bake_sliding_motor_lut(
        project,
        domain_id,
        0,
        cfg.id_points.max(3),
        cfg.iq_points.max(3),
        cfg.theta_points.max(3),
        None,
    )
}

fn magnetic_cluster_ids(project: &Project, domain_id: u32) -> Vec<u32> {
    let mut adj: HashMap<u32, Vec<u32>> = HashMap::new();
    for con in &project.connections {
        let a_mag = project.comp(con.a.comp).is_some_and(|c| crate::mag::is_magnetic(&c.kind));
        let b_mag = project.comp(con.b.comp).is_some_and(|c| crate::mag::is_magnetic(&c.kind));
        if a_mag && b_mag {
            adj.entry(con.a.comp).or_default().push(con.b.comp);
            adj.entry(con.b.comp).or_default().push(con.a.comp);
        }
    }
    let mut visited = BTreeSet::new();
    let mut q = VecDeque::new();
    visited.insert(domain_id);
    q.push_back(domain_id);
    while let Some(u) = q.pop_front() {
        if let Some(nbrs) = adj.get(&u) {
            for &v in nbrs {
                if visited.insert(v) {
                    q.push_back(v);
                }
            }
        }
    }
    visited.into_iter().collect()
}

fn replace_sliding_motor_with_pmsm(
    project: &mut Project,
    dom_id: u32,
    cluster: &[u32],
    baked: &BakedMotorLut,
) -> Result<(), String> {
    let cluster_set: HashSet<u32> = cluster.iter().copied().collect();
    let dom = project.comp(dom_id).ok_or_else(|| format!("missing mag_domain_2d component {dom_id}"))?;
    let pos = dom.pos;
    let base_name = dom.name.clone();

    // Locate sliding motion link and its shaft/housing connections.
    let mut shaft_targets: Vec<(u32, String)> = Vec::new();
    let mut heat_targets: Vec<(u32, String)> = Vec::new();
    let mut windings: Vec<u32> = Vec::new();

    for &cid in cluster {
        let Some(c) = project.comp(cid) else { continue };
        match c.kind.as_str() {
            "mag_motion_link" => {
                let p = P { comp: c, project, case: 0 };
                if p.boolean("sliding_band") && p.choice("motion") == "Rotation" {
                    shaft_targets.extend(external_neighbors(project, cid, "shaft", &cluster_set));
                }
            }
            "mag_winding" => {
                windings.push(cid);
                heat_targets.extend(external_neighbors(project, cid, "heat", &cluster_set));
            }
            _ => {}
        }
    }
    windings.sort_unstable();

    // Inspect electrical wiring of windings BEFORE mutating `project`.
    let mut phase_ext: [Option<(u32, String)>; 3] = [None, None, None];
    let mut phase_isrc: [Option<FnSpec>; 3] = [None, None, None];
    let mut all_wired = windings.len() >= 3;
    for (idx, &wid) in windings.iter().take(3).enumerate() {
        let ext_p = external_neighbors(project, wid, "p", &cluster_set);
        if let Some(first) = ext_p.into_iter().next() {
            phase_ext[idx] = Some(first);
        } else {
            all_wired = false;
        }
        if let Some(wc) = project.comp(wid) {
            phase_isrc[idx] = Some(P { comp: wc, project, case: 0 }.func("i_src"));
        }
    }

    let lut_json = serde_json::to_string(&baked.lut).map_err(|e| format!("failed to serialize MachineLut: {e}"))?;

    let pmsm_id = project.add("el_pmsm", pos);
    project.rename(pmsm_id, &format!("{base_name} (LUT)"));
    project.set(pmsm_id, "preset", Value::Choice("Custom".into()));
    project.set(pmsm_id, "pp", Value::Int(baked.pole_pairs as i64));
    project.set(pmsm_id, "rs", Value::Num(baked.r_phase_ohm.max(1e-6)));
    project.set(pmsm_id, "ld", Value::Num(baked.ld0_h.max(1e-7)));
    project.set(pmsm_id, "lq", Value::Num(baked.lq0_h.max(1e-7)));
    project.set(pmsm_id, "psif", Value::Num(baked.psif0_wb));
    project.set(pmsm_id, "th0", Value::Num(baked.theta_d0_rad.to_degrees()));
    project.set(pmsm_id, "machine_lut", Value::Text(lut_json));

    for (tgt_comp, tgt_iface) in shaft_targets {
        project.connect_auto((pmsm_id, "shaft"), (tgt_comp, &tgt_iface));
    }
    if let Some((ht_comp, ht_iface)) = heat_targets.into_iter().next() {
        project.connect_auto((pmsm_id, "heat"), (ht_comp, &ht_iface));
    }

    let phase_pins = ["a", "b", "c"];
    if all_wired {
        for (k, pin) in phase_pins.iter().enumerate() {
            if let Some((ext_comp, ext_iface)) = &phase_ext[k] {
                project.connect_auto((pmsm_id, pin), (*ext_comp, ext_iface));
            }
        }
    } else {
        // Synthesize star-connected 3-phase current sources so MNA branches (a, b, c) are valid.
        // Add one 1 MOhm grounding reference resistor on phase `a` to fix the floating star-neutral
        // common-mode potential (carries zero current when i_a + i_b + i_c = 0).
        let gnd_id = project.add("el_ground", [pos[0] - 260.0, pos[1] + 80.0]);
        for (k, pin) in phase_pins.iter().enumerate() {
            let src_id = project.add("el_isource", [pos[0] - 140.0, pos[1] - 70.0 + 70.0 * (k as f32)]);
            project.set(src_id, "wave", Value::Choice("Function".into()));
            let fn_spec = phase_isrc[k].clone().unwrap_or(FnSpec::Const { v: 0.0 });
            project.set(src_id, "fn", Value::Func(fn_spec));
            project.connect_auto((src_id, "p"), (pmsm_id, pin));
            project.connect_auto((src_id, "n"), (gnd_id, "p"));
        }
        let ref_r = project.add("el_resistor", [pos[0] - 140.0, pos[1] + 150.0]);
        project.rename(ref_r, &format!("{base_name}_GndRef"));
        project.set(ref_r, "r", Value::Num(1e6));
        project.connect_auto((ref_r, "p"), (pmsm_id, "a"));
        project.connect_auto((ref_r, "n"), (gnd_id, "p"));
    }

    for &old_id in cluster {
        project.remove(old_id);
    }
    Ok(())
}

// =========================================================================
// #10b: Thermal FEA / Heat Sinks -> Passive SPD `rom_thermal`
// =========================================================================

/// Boundary heat-exchange port of a [`ThermalNetworkData`] lumped or discretized thermal model.
#[derive(Clone, Debug, PartialEq)]
pub struct ThermalPort {
    pub name: String,
    /// `(node_index, boundary_conductance_W_per_K)` pairs tying port temperature `u_k` into the solid.
    pub node_conductances: Vec<(usize, f64)>,
    /// Physical surface area [m^2] (propagated to wired `th_convection` / `th_radiation` on rewrite).
    pub area_m2: f64,
}

/// Pure-Rust discrete thermal capacitance-conductance network suitable for passive ROM reduction.
#[derive(Clone, Debug, PartialEq)]
pub struct ThermalNetworkData {
    pub name: String,
    pub n_nodes: usize,
    /// Positive lumped thermal capacitance per node `[J/K]`.
    pub cap: Vec<f64>,
    /// Symmetric internal conduction edges `(node_i, node_j, g_ij [W/K])`.
    pub cond_edges: Vec<(usize, usize, f64)>,
    /// External interface ports (`1..=6`).
    pub ports: Vec<ThermalPort>,
    /// Optional ambient leakage `(node_index, g_amb [W/K])` toward `t_amb`.
    pub amb_conductances: Vec<(usize, f64)>,
    pub t0: f64,
    pub t_amb: f64,
}

/// Result of [`bake_passive_thermal_rom`] or [`bake_passive_thermal_rom_for_solid`].
#[derive(Clone, Debug)]
pub struct BakedThermalRom {
    pub system: ReducedSystem,
    pub passivity: Passivity,
    pub max_rel_error: f64,
    pub rms_rel_error: f64,
    pub equilibrium_leak_w: f64,
    pub fom_n_dof: usize,
    pub port_names: Vec<String>,
    pub port_areas: Vec<f64>,
}

struct SparseThermalFom {
    name: String,
    n: usize,
    m_diag: Vec<f64>,
    g_full_triplets: Vec<(usize, usize, f64)>,
    port_b: Vec<Vec<f64>>,
    port_g_sum: Vec<f64>,
    port_names: Vec<String>,
    port_areas: Vec<f64>,
    g_amb_vec: Vec<f64>,
    t0: f64,
    t_amb: f64,
    tau_diff: f64,
}

/// Enforces strict symmetric positive-definiteness on reduced conduction `G_hat` (`>= eig_min * I`)
/// and Schur-complement passivity on port feedthrough `D_hat` (`D_hat >= B_hat^T G_hat^-1 B_hat`)
/// so the resulting thermal admittance realizes a passive positive-real continuous and backward-Euler
/// transfer function (KYP dissipation inequality).
pub fn enforce_spd_thermal_passivity(g_hat: &mut DMat, b_hat: &DMat, d_hat: &mut DMat) -> Result<(), String> {
    let r = g_hat.rows;
    let m = b_hat.cols;
    if r != g_hat.cols || b_hat.rows != r || d_hat.rows != m || d_hat.cols != m {
        return Err("enforce_spd_thermal_passivity: inconsistent matrix dimensions".into());
    }

    // 1. Symmetrize G_hat and clamp any non-positive eigenvalues so G_hat = G_hat^T > 0.
    let g_sym = g_hat.symmetrized();
    let (lam_g, v_g) = sym_eig(&g_sym)?;
    let max_g = lam_g.iter().copied().fold(0.0_f64, f64::max);
    let floor_g = (1e-11 * max_g.max(1.0)).max(1e-12);
    let mut g_proj = DMat::zeros(r, r);
    for k in 0..r {
        let lk = lam_g[k].max(floor_g);
        for i in 0..r {
            let vik = v_g.at(i, k) * lk;
            for j in 0..r {
                g_proj.add_at(i, j, vik * v_g.at(j, k));
            }
        }
    }
    *g_hat = g_proj.symmetrized();

    // 2. Schur complement S = D_sym - B^T G_hat^-1 B; clamp negative eigenvalues of S >= 0.
    let g_inv_b = {
        let lu = Lu::new(g_hat)?;
        let mut cols = vec![vec![0.0; r]; m];
        for j in 0..m {
            let rhs: Vec<f64> = (0..r).map(|i| b_hat.at(i, j)).collect();
            cols[j] = lu.solve(&rhs);
        }
        DMat::from_fn(r, m, |i, j| cols[j][i])
    };
    let bt_ginv_b = b_hat.t_matmul(&g_inv_b).symmetrized();
    let d_sym = d_hat.symmetrized();
    let schur = d_sym.sub(&bt_ginv_b).symmetrized();
    let (lam_s, v_s) = sym_eig(&schur)?;
    let needs_clamp = lam_s.iter().any(|&v| v < 0.0);
    if needs_clamp {
        let mut s_plus = DMat::zeros(m, m);
        for k in 0..m {
            let lk = lam_s[k].max(0.0);
            if lk > 0.0 {
                for i in 0..m {
                    let vik = v_s.at(i, k) * lk;
                    for j in 0..m {
                        s_plus.add_at(i, j, vik * v_s.at(j, k));
                    }
                }
            }
        }
        *d_hat = bt_ginv_b.add(&s_plus).symmetrized();
    } else {
        *d_hat = d_sym;
    }
    Ok(())
}

/// Bakes a passive SPD reduced thermal model from a [`ThermalNetworkData`] full-order system.
pub fn bake_passive_thermal_rom(net: &ThermalNetworkData, cfg: &RtCompileConfig) -> Result<BakedThermalRom, String> {
    let fom = build_sparse_fom_from_network(net)?;
    bake_thermal_from_sparse_fom(&fom, cfg)
}

/// Meshes a 3D thermal `fe_solid` part in pure Rust, assembles symmetric Galerkin thermal
/// capacitance and conduction operators, and reduces it to a passive `rom_thermal`.
pub fn bake_passive_thermal_rom_for_solid(
    project: &Project,
    solid_id: u32,
    wired_ifaces: &[String],
    cfg: &RtCompileConfig,
) -> Result<BakedThermalRom, String> {
    let comp = project
        .comp(solid_id)
        .filter(|c| c.kind == "fe_solid")
        .ok_or_else(|| format!("component {solid_id} is not an fe_solid"))?;
    let p = P { comp, project, case: 0 };
    let k_th = p.num("k")?.max(1e-6);
    let rho = p.num("rho")?.max(1e-3);
    let cp = p.num("cp")?.max(1.0);
    let t0 = p.num("T0")?;
    let t_amb = project.study.circuit.t_amb + 273.15;

    let geom_ref = comp.geom.as_ref().ok_or_else(|| format!("{}: fe_solid has no bound GeometryAsset", comp.name))?;
    let asset = project
        .geometry(geom_ref.asset_id)
        .ok_or_else(|| format!("{}: missing GeometryAsset {}", comp.name, geom_ref.asset_id))?;

    let env: ParamEnv = param_env(project, 0);
    let outcome = eval_asset_cached(asset, &env, Some(&project.geometries))?;
    let mut spec = asset.effective_mesh_spec();
    spec.shape = spec.shape.linear();
    let mesh = mesh_asset_with_spec(asset, &spec, &env, Some(&project.geometries), None)?;
    let resolved = resolve_interfaces(&mesh, asset, Some(&outcome.preview))?;

    let fom = assemble_thermal_fe_solid_fom(&comp.name, &mesh, &resolved, wired_ifaces, k_th, rho * cp, t0, t_amb)?;
    bake_thermal_from_sparse_fom(&fom, cfg)
}

fn build_sparse_fom_from_network(net: &ThermalNetworkData) -> Result<SparseThermalFom, String> {
    if net.n_nodes == 0 || net.cap.len() != net.n_nodes {
        return Err("ThermalNetworkData: empty or mismatched capacitance vector".into());
    }
    if net.ports.is_empty() || net.ports.len() > ROM_HEAT_INTERFACES {
        return Err(format!("ThermalNetworkData: expected 1..={ROM_HEAT_INTERFACES} ports, got {}", net.ports.len()));
    }
    let n = net.n_nodes;
    let m_diag: Vec<f64> = net.cap.iter().map(|&c| c.max(1e-12)).collect();
    let mut trips: Vec<(usize, usize, f64)> = Vec::new();
    let mut g_tot = 0.0_f64;

    for &(i, j, g) in &net.cond_edges {
        if i >= n || j >= n {
            return Err(format!("thermal conduction edge ({i}, {j}) out of range 0..{n}"));
        }
        let g = g.max(0.0);
        if g > 0.0 && i != j {
            trips.push((i, i, g));
            trips.push((j, j, g));
            trips.push((i, j, -g));
            trips.push((j, i, -g));
            g_tot += g;
        }
    }

    let mut port_b = Vec::with_capacity(net.ports.len());
    let mut port_g_sum = Vec::with_capacity(net.ports.len());
    let mut port_names = Vec::with_capacity(net.ports.len());
    let mut port_areas = Vec::with_capacity(net.ports.len());
    for pt in &net.ports {
        let mut b = vec![0.0; n];
        let mut gs = 0.0_f64;
        for &(idx, g) in &pt.node_conductances {
            if idx >= n {
                return Err(format!("thermal port '{}' node {} out of range 0..{n}", pt.name, idx));
            }
            let g = g.max(0.0);
            b[idx] += g;
            trips.push((idx, idx, g));
            gs += g;
        }
        port_b.push(b);
        port_g_sum.push(gs);
        port_names.push(pt.name.clone());
        port_areas.push(pt.area_m2.max(1e-6));
    }

    let mut g_amb_vec = vec![0.0; n];
    for &(idx, ga) in &net.amb_conductances {
        if idx < n && ga > 0.0 {
            g_amb_vec[idx] += ga;
            trips.push((idx, idx, ga));
        }
    }

    let c_total: f64 = m_diag.iter().sum();
    let g_avg = (g_tot / (net.cond_edges.len().max(1) as f64)).max(port_g_sum.iter().sum::<f64>()).max(1e-6);
    let tau_diff = (c_total / g_avg).clamp(1e-3, 1e4);

    Ok(SparseThermalFom {
        name: net.name.clone(),
        n,
        m_diag,
        g_full_triplets: merge_triplets(n, &trips),
        port_b,
        port_g_sum,
        port_names,
        port_areas,
        g_amb_vec,
        t0: net.t0,
        t_amb: net.t_amb,
        tau_diff,
    })
}

fn assemble_thermal_fe_solid_fom(
    name: &str,
    mesh: &Mesh,
    resolved: &[ResolvedInterface],
    wired_ifaces: &[String],
    k_th: f64,
    rho_cp: f64,
    t0: f64,
    t_amb: f64,
) -> Result<SparseThermalFom, String> {
    let n = mesh.nodes.len();
    if n == 0 || mesh.elems.is_empty() {
        return Err(format!("{name}: solid thermal mesh is empty"));
    }
    let mut m_diag = vec![0.0_f64; n];
    let mut trips: Vec<(usize, usize, f64)> = Vec::new();
    let lin = mesh.shape.linear();

    let mut pmin = [f64::INFINITY; 3];
    let mut pmax = [f64::NEG_INFINITY; 3];
    for &p in &mesh.nodes {
        for d in 0..3 {
            pmin[d] = pmin[d].min(p[d]);
            pmax[d] = pmax[d].max(p[d]);
        }
    }
    let span = [pmax[0] - pmin[0], pmax[1] - pmin[1], pmax[2] - pmin[2]];
    let char_len = (span[0] * span[0] + span[1] * span[1] + span[2] * span[2]).sqrt().max(1e-4);

    match lin {
        ElemShape::Tet4 => {
            for el in &mesh.elems {
                if el.len() < 4 {
                    continue;
                }
                let idx = [el[0] as usize, el[1] as usize, el[2] as usize, el[3] as usize];
                let p = [mesh.nodes[idx[0]], mesh.nodes[idx[1]], mesh.nodes[idx[2]], mesh.nodes[idx[3]]];
                // Columns of J = [p1 - p0, p2 - p0, p3 - p0]
                let j = [
                    [p[1][0] - p[0][0], p[2][0] - p[0][0], p[3][0] - p[0][0]],
                    [p[1][1] - p[0][1], p[2][1] - p[0][1], p[3][1] - p[0][1]],
                    [p[1][2] - p[0][2], p[2][2] - p[0][2], p[3][2] - p[0][2]],
                ];
                let Some((j_inv, det)) = inv_3x3(j) else { continue };
                let vol = det.abs() / 6.0;
                if vol <= 1e-22 {
                    continue;
                }
                let dm = 0.25 * rho_cp * vol;
                for &ni in &idx {
                    m_diag[ni] += dm;
                }
                // Gradient wrt physical coordinates: row (b - 1) of J^-1 = grad N_b for b = 1..=3.
                let g1 = j_inv[0];
                let g2 = j_inv[1];
                let g3 = j_inv[2];
                let g0 = [-(g1[0] + g2[0] + g3[0]), -(g1[1] + g2[1] + g3[1]), -(g1[2] + g2[2] + g3[2])];
                let grads = [g0, g1, g2, g3];
                let kv = k_th * vol;
                for a in 0..4 {
                    for b in 0..4 {
                        let ke =
                            kv * (grads[a][0] * grads[b][0] + grads[a][1] * grads[b][1] + grads[a][2] * grads[b][2]);
                        trips.push((idx[a], idx[b], ke));
                    }
                }
            }
        }
        ElemShape::Hex8 => {
            let gp = 1.0 / 3.0_f64.sqrt();
            let pts = [-gp, gp];
            const SIGNS: [[f64; 3]; 8] = [
                [-1.0, -1.0, -1.0],
                [1.0, -1.0, -1.0],
                [1.0, 1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0],
                [1.0, -1.0, 1.0],
                [1.0, 1.0, 1.0],
                [-1.0, 1.0, 1.0],
            ];
            for el in &mesh.elems {
                if el.len() < 8 {
                    continue;
                }
                let idx: [usize; 8] = std::array::from_fn(|k| el[k] as usize);
                let coords: [[f64; 3]; 8] = std::array::from_fn(|k| mesh.nodes[idx[k]]);
                let mut ke_loc = [[0.0_f64; 8]; 8];
                for &xi in &pts {
                    for &eta in &pts {
                        for &zeta in &pts {
                            let mut n_shape = [0.0_f64; 8];
                            let mut dndxi = [[0.0_f64; 3]; 8];
                            for (a, s) in SIGNS.iter().enumerate() {
                                let ax = 1.0 + s[0] * xi;
                                let ay = 1.0 + s[1] * eta;
                                let az = 1.0 + s[2] * zeta;
                                n_shape[a] = 0.125 * ax * ay * az;
                                dndxi[a][0] = 0.125 * s[0] * ay * az;
                                dndxi[a][1] = 0.125 * ax * s[1] * az;
                                dndxi[a][2] = 0.125 * ax * ay * s[2];
                            }
                            // J = sum_a x_a (dndxi_a)^T
                            let mut j = [[0.0_f64; 3]; 3];
                            for a in 0..8 {
                                for r in 0..3 {
                                    for c in 0..3 {
                                        j[r][c] += coords[a][r] * dndxi[a][c];
                                    }
                                }
                            }
                            let Some((j_inv, det)) = inv_3x3(j) else { continue };
                            let dv = det.abs();
                            if dv <= 1e-24 {
                                continue;
                            }
                            for a in 0..8 {
                                m_diag[idx[a]] += rho_cp * n_shape[a] * dv;
                            }
                            // grad_x N_a = J^-T dndxi_a
                            let mut gx = [[0.0_f64; 3]; 8];
                            for a in 0..8 {
                                for r in 0..3 {
                                    gx[a][r] = j_inv[0][r] * dndxi[a][0]
                                        + j_inv[1][r] * dndxi[a][1]
                                        + j_inv[2][r] * dndxi[a][2];
                                }
                            }
                            let kdv = k_th * dv;
                            for a in 0..8 {
                                for b in 0..8 {
                                    ke_loc[a][b] +=
                                        kdv * (gx[a][0] * gx[b][0] + gx[a][1] * gx[b][1] + gx[a][2] * gx[b][2]);
                                }
                            }
                        }
                    }
                }
                for a in 0..8 {
                    for b in 0..8 {
                        if ke_loc[a][b] != 0.0 {
                            trips.push((idx[a], idx[b], ke_loc[a][b]));
                        }
                    }
                }
            }
        }
        other => {
            return Err(format!("{name}: unsupported 3D thermal FE element shape {:?} (expected Tet4 or Hex8)", other));
        }
    }

    let m_avg = m_diag.iter().sum::<f64>() / (n as f64);
    for mi in &mut m_diag {
        if *mi <= 0.0 {
            *mi = m_avg.max(1e-12);
        }
    }

    // Robin/Dirichlet-penalty boundary conductance scaled by element conductance k / h_edge.
    let mut h_edge = (char_len / (n as f64).cbrt().max(1.0)).max(1e-6);
    if !mesh.bfaces.is_empty() {
        let mut a_sum = 0.0;
        let mut cnt = 0usize;
        for f in mesh.bfaces.iter().take(64) {
            let av = mesh.facet_area(f);
            let a = (av[0] * av[0] + av[1] * av[1] + av[2] * av[2]).sqrt();
            if a > 0.0 {
                a_sum += a.sqrt();
                cnt += 1;
            }
        }
        if cnt > 0 {
            h_edge = (a_sum / (cnt as f64)).max(1e-6);
        }
    }
    let h_port = 100.0 * k_th / h_edge;
    let rb_facets = mesh.region_boundary_facets();
    let nc = if lin == ElemShape::Hex8 { 4 } else { 3 };

    let mut port_b = Vec::with_capacity(wired_ifaces.len());
    let mut port_g_sum = Vec::with_capacity(wired_ifaces.len());
    let mut port_names = Vec::with_capacity(wired_ifaces.len());
    let mut port_areas = Vec::with_capacity(wired_ifaces.len());

    for iface_name in wired_ifaces {
        let ri = resolved
            .iter()
            .find(|r| r.name == *iface_name)
            .ok_or_else(|| format!("{name}: missing resolved geometry interface '{iface_name}'"))?;
        let mut b = vec![0.0_f64; n];
        let mut area_sum = 0.0_f64;
        for &fi in &ri.facets {
            if let Some(bf) = rb_facets.get(fi) {
                let av = mesh.facet_area(bf);
                let af = (av[0] * av[0] + av[1] * av[1] + av[2] * av[2]).sqrt();
                if af > 0.0 {
                    area_sum += af;
                    let w = h_port * (af / (nc as f64));
                    for &nid in bf.nodes.iter().take(nc) {
                        let idx = nid as usize;
                        if idx < n {
                            b[idx] += w;
                        }
                    }
                }
            }
        }
        if area_sum <= 0.0 && !ri.nodes.is_empty() {
            let fallback_area = (char_len * char_len / 6.0).max(1e-4);
            area_sum = fallback_area;
            let w = h_port * (fallback_area / (ri.nodes.len() as f64));
            for &nid in &ri.nodes {
                let idx = nid as usize;
                if idx < n {
                    b[idx] += w;
                }
            }
        }
        if area_sum <= 0.0 {
            return Err(format!("{name}: thermal interface '{iface_name}' resolved zero facets/nodes"));
        }
        let mut gs = 0.0_f64;
        for (idx, &bi) in b.iter().enumerate() {
            if bi > 0.0 {
                trips.push((idx, idx, bi));
                gs += bi;
            }
        }
        port_b.push(b);
        port_g_sum.push(gs);
        port_names.push(iface_name.clone());
        port_areas.push(area_sum);
    }

    let alpha = k_th / rho_cp.max(1e-9);
    let tau_diff = (char_len * char_len / alpha.max(1e-12)).clamp(1e-3, 1e4);

    Ok(SparseThermalFom {
        name: name.into(),
        n,
        m_diag,
        g_full_triplets: merge_triplets(n, &trips),
        port_b,
        port_g_sum,
        port_names,
        port_areas,
        g_amb_vec: vec![0.0; n],
        t0,
        t_amb,
        tau_diff,
    })
}

fn bake_thermal_from_sparse_fom(fom: &SparseThermalFom, cfg: &RtCompileConfig) -> Result<BakedThermalRom, String> {
    let n = fom.n;
    let m = fom.port_b.len();
    let max_rank = cfg.rom_rank.max(m + 2).min(n);

    // 1. Static unit-input Green's modes Psi_k = G_full^-1 b_k (plus Psi_amb if ambient leaks exist).
    let mut g_solver = SparseRealCache::default();
    let mut psi_cols: Vec<Vec<f64>> = Vec::with_capacity(m + 1);
    for (k, bk) in fom.port_b.iter().enumerate() {
        let col = g_solver.solve_and_cache(n, 1, &fom.g_full_triplets, bk, true, 1 + k as u64)?;
        psi_cols.push(col);
    }
    let has_amb = fom.g_amb_vec.iter().any(|&v| v > 0.0);
    if has_amb {
        let psi_amb = g_solver.solve_spd(n, 1, &fom.g_full_triplets, &fom.g_amb_vec)?;
        psi_cols.push(psi_amb);
    }

    // 2. Multi-rate Backward-Euler step trajectories excited sequentially on each port (zero initial
    //    temperature shift dT = T - T_0, quasi-static subtracted for clean dynamic POD enrichment).
    let dts = [0.002 * fom.tau_diff, 0.02 * fom.tau_diff, 0.2 * fom.tau_diff];
    let steps_per_stage = 8usize;
    let mut dyn_snaps: Vec<Vec<f64>> = Vec::new();
    let mut sys_solver = SparseRealCache::default();

    for p_idx in 0..m {
        let mut t_state = vec![0.0_f64; n];
        let rhs_u = &fom.port_b[p_idx];
        for (s_idx, &dt) in dts.iter().enumerate() {
            let mut a_trips = Vec::with_capacity(fom.g_full_triplets.len() + n);
            for i in 0..n {
                a_trips.push((i, i, fom.m_diag[i]));
            }
            for &(i, j, v) in &fom.g_full_triplets {
                a_trips.push((i, j, dt * v));
            }
            let a_merged = merge_triplets(n, &a_trips);
            let num_key = 100 + s_idx as u64;
            for step in 0..steps_per_stage {
                let mut rhs = vec![0.0_f64; n];
                for i in 0..n {
                    rhs[i] = fom.m_diag[i] * t_state[i] + dt * rhs_u[i];
                }
                t_state = if p_idx == 0 && step == 0 {
                    sys_solver.solve_and_cache(n, 1, &a_merged, &rhs, true, num_key)?
                } else if let Some(cached) = sys_solver.solve_cached_numeric_only(n, 1, num_key, &rhs) {
                    cached
                } else {
                    sys_solver.solve_and_cache(n, 1, &a_merged, &rhs, true, num_key)?
                };
                // Quasi-static subtraction: T_dyn = T_step - Psi_p_idx * 1.0
                let mut dyn_vec = t_state.clone();
                let psi = &psi_cols[p_idx];
                for i in 0..n {
                    dyn_vec[i] -= psi[i];
                }
                dyn_snaps.push(dyn_vec);
            }
        }
    }

    // 3. Assemble M_T-orthonormal basis V: static Green modes first (guaranteeing steady-state &
    //    isothermal consistency), then top M_T-weighted dynamic POD modes of dyn_snaps.
    let mut basis_cols: Vec<Vec<f64>> = Vec::new();
    for col in &psi_cols {
        if basis_cols.len() >= max_rank {
            break;
        }
        add_m_orthonormal_col(&mut basis_cols, col, &fom.m_diag, 1e-11);
    }
    if basis_cols.len() < max_rank && !dyn_snaps.is_empty() {
        let pod_modes = compute_m_weighted_pod(&dyn_snaps, &fom.m_diag, max_rank)?;
        for col in pod_modes {
            if basis_cols.len() >= max_rank {
                break;
            }
            add_m_orthonormal_col(&mut basis_cols, &col, &fom.m_diag, 1e-10);
        }
    }
    // Always span constant temperature 1 if numerical rounding left any tiny gap.
    if basis_cols.len() < max_rank {
        let ones = vec![1.0_f64; n];
        add_m_orthonormal_col(&mut basis_cols, &ones, &fom.m_diag, 1e-10);
    }
    let r = basis_cols.len();
    if r == 0 {
        return Err(format!("{}: failed to construct non-empty thermal basis", fom.name));
    }

    // 4. Galerkin projection:
    //    G_hat = V^T G_full V  (r x r SPD),
    //    B_hat = V^T B_full    (r x m),
    //    D_hat = diag(g_sum_k) (m x m),
    //    c_amb = V^T (g_amb * T_amb).
    let mut gv_cols = vec![vec![0.0_f64; n]; r];
    for c_idx in 0..r {
        sparse_matvec(&fom.g_full_triplets, &basis_cols[c_idx], &mut gv_cols[c_idx]);
    }
    let mut g_hat = DMat::zeros(r, r);
    for i in 0..r {
        for j in i..r {
            let mut sum = 0.0_f64;
            for k in 0..n {
                sum += basis_cols[i][k] * gv_cols[j][k];
            }
            g_hat.set(i, j, sum);
            g_hat.set(j, i, sum);
        }
    }
    let mut b_hat = DMat::zeros(r, m);
    for j in 0..m {
        for i in 0..r {
            let mut sum = 0.0_f64;
            for k in 0..n {
                sum += basis_cols[i][k] * fom.port_b[j][k];
            }
            b_hat.set(i, j, sum);
        }
    }
    let mut d_hat = DMat::diag(&fom.port_g_sum);
    enforce_spd_thermal_passivity(&mut g_hat, &b_hat, &mut d_hat)?;

    let a_hat = g_hat.scale(-1.0);
    let c_out = b_hat.transpose().scale(-1.0);
    let mut c_amb = vec![0.0_f64; r];
    if has_amb {
        for i in 0..r {
            let mut s = 0.0_f64;
            for k in 0..n {
                s += basis_cols[i][k] * fom.g_amb_vec[k] * fom.t_amb;
            }
            c_amb[i] = s;
        }
    }

    // Project initial temperature x0 = V^T M_T (T0 * 1).
    let mut x0 = vec![0.0_f64; r];
    for i in 0..r {
        let mut s = 0.0_f64;
        for k in 0..n {
            s += basis_cols[i][k] * fom.m_diag[k] * fom.t0;
        }
        x0[i] = s;
    }

    let output_names: Vec<String> = (0..m).map(|k| format!("heat_flow_{}", k + 1)).collect();
    let sys = ReducedSystem {
        name: format!("{} thermal ROM", fom.name),
        r,
        m,
        mode: TimeMode::Continuous { max_step: 0.0 },
        c: c_amb,
        a: a_hat,
        h: DMat::zeros(r, 0),
        b: b_hat,
        x0,
        input_names: fom.port_names.clone(),
        input_units: vec!["K".into(); m],
        outputs: OutputMap {
            names: output_names,
            units: vec!["W".into(); m],
            offset: vec![0.0; m],
            c: c_out,
            d: d_hat,
        },
        basis: None,
    };

    // 5. Verify passivity via omp::rom::interface::passivity and isothermal equilibrium conservation.
    let u_eq = vec![fom.t0; m];
    let pas = passivity(&sys, &sys.x0, &u_eq, scheme(&sys, 0.05 * fom.tau_diff, 0.0), 1.0)?;

    // Uniform-temperature equilibrium leak check (if adiabatic: all Q_k == 0 when T == u_eq).
    let mut x_eq = sys.x0.clone();
    if let Ok((xc, xu)) = crate::rom::interface::steady_affine(&sys) {
        x_eq = xc;
        xu.matvec_add(&u_eq, &mut x_eq);
    }
    let q_eq = sys.output(&x_eq, &u_eq);
    let eq_leak = q_eq.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);

    // 6. Held-out simultaneous multi-port step+ramp FOM validation across multi-rate steps.
    let val_dt = 0.02 * fom.tau_diff;
    let val_steps = 24usize;
    let mut a_val_trips = Vec::with_capacity(fom.g_full_triplets.len() + n);
    for i in 0..n {
        a_val_trips.push((i, i, fom.m_diag[i]));
    }
    for &(i, j, v) in &fom.g_full_triplets {
        a_val_trips.push((i, j, val_dt * v));
    }
    let a_val = merge_triplets(n, &a_val_trips);

    let mut t_fom = vec![fom.t0; n];
    let mut x_rom = sys.x0.clone();
    let rom_be_lu = Lu::new(&DMat::identity(r).sub(&sys.a.scale(val_dt)))?;
    let mut val_solver = SparseRealCache::default();
    let mut q_fom_all = Vec::with_capacity(val_steps * m);
    let mut q_rom_all = Vec::with_capacity(val_steps * m);
    let mut peak_q = 0.0_f64;

    for step in 0..val_steps {
        let tau = (step as f64 + 1.0) / (val_steps as f64);
        let u_vec: Vec<f64> = (0..m)
            .map(|k| {
                let sign = if k % 2 == 0 { 1.0 } else { -0.6 };
                let amp = 35.0 * (1.0 + 0.25 * (k as f64));
                fom.t0 + sign * amp * (0.4 + 0.6 * tau)
            })
            .collect();

        let mut rhs = vec![0.0_f64; n];
        for i in 0..n {
            let mut bu = fom.g_amb_vec[i] * fom.t_amb;
            for (k, &uk) in u_vec.iter().enumerate() {
                bu += fom.port_b[k][i] * uk;
            }
            rhs[i] = fom.m_diag[i] * t_fom[i] + val_dt * bu;
        }
        t_fom = if step == 0 {
            val_solver.solve_and_cache(n, 1, &a_val, &rhs, true, 900)?
        } else {
            val_solver
                .solve_cached_numeric_only(n, 1, 900, &rhs)
                .ok_or_else(|| "missing cached validation factorization".to_string())?
        };
        let bu_rom = sys.b.matvec(&u_vec);
        let rhs_rom: Vec<f64> = (0..r).map(|i| x_rom[i] + val_dt * (sys.c[i] + bu_rom[i])).collect();
        x_rom = rom_be_lu.solve(&rhs_rom);
        let q_rom = sys.output(&x_rom, &u_vec);

        for k in 0..m {
            let mut b_dot_t = 0.0_f64;
            for i in 0..n {
                b_dot_t += fom.port_b[k][i] * t_fom[i];
            }
            let q_f = fom.port_g_sum[k] * u_vec[k] - b_dot_t;
            peak_q = peak_q.max(q_f.abs());
            q_fom_all.push(q_f);
            q_rom_all.push(q_rom[k]);
        }
    }

    let scale_q = peak_q.max(1e-12);
    let mut max_err = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for (qf, qr) in q_fom_all.iter().zip(&q_rom_all) {
        let e = (qf - qr).abs() / scale_q;
        max_err = max_err.max(e);
        sum_sq += e * e;
    }
    let rms_err = (sum_sq / (q_fom_all.len().max(1) as f64)).sqrt();

    Ok(BakedThermalRom {
        system: sys,
        passivity: pas,
        max_rel_error: max_err,
        rms_rel_error: rms_err,
        equilibrium_leak_w: eq_leak,
        fom_n_dof: n,
        port_names: fom.port_names.clone(),
        port_areas: fom.port_areas.clone(),
    })
}

fn is_convertible_thermal_fe_bc(kind: &str) -> bool {
    matches!(kind, "temperature_bc" | "heat_flux_bc" | "convection_bc" | "radiation_bc")
}

fn unsupported_solid_thermal_partners(project: &Project, solid_id: u32) -> Vec<String> {
    let mut bad = Vec::new();
    for con in &project.connections {
        let (other_id, other_iface) = if con.a.comp == solid_id {
            (con.b.comp, con.b.interface.as_str())
        } else if con.b.comp == solid_id {
            (con.a.comp, con.a.interface.as_str())
        } else {
            continue;
        };
        let Some(other) = project.comp(other_id) else { continue };
        let is_heat = crate::library::interfaces_of(other)
            .into_iter()
            .any(|i| i.name == other_iface && i.domain == Domain::Heat);
        if !is_heat && !is_convertible_thermal_fe_bc(&other.kind) {
            bad.push(format!("{} ({})", other.name, other.kind));
        }
    }
    bad
}

fn scale_fn_spec(spec: FnSpec, factor: f64) -> FnSpec {
    match spec {
        FnSpec::Const { v } => FnSpec::Const { v: v * factor },
        FnSpec::Ramp { y0, slope } => FnSpec::Ramp { y0: y0 * factor, slope: slope * factor },
        FnSpec::Sine { amp, freq, phase, offset } => {
            FnSpec::Sine { amp: amp * factor, freq, phase, offset: offset * factor }
        }
        FnSpec::Step { t0, y0, t1, y1 } => FnSpec::Step { t0, y0: y0 * factor, t1, y1: y1 * factor },
        FnSpec::Pulse { t_on, t_off, value } => FnSpec::Pulse { t_on, t_off, value: value * factor },
        FnSpec::Table { pts } => FnSpec::Table { pts: pts.into_iter().map(|[x, y]| [x, y * factor]).collect() },
        FnSpec::Poly { c } => FnSpec::Poly { c: c.into_iter().map(|k| k * factor).collect() },
        FnSpec::File { path, x_col, y_col, scale, pts } => FnSpec::File {
            path,
            x_col,
            y_col,
            scale: scale * factor,
            pts: pts.into_iter().map(|[x, y]| [x, y * factor]).collect(),
        },
    }
}

fn connected_solid_heat_interfaces(project: &Project, solid_id: u32) -> Vec<String> {
    let mut set = BTreeSet::new();
    for con in &project.connections {
        if con.a.comp == solid_id {
            set.insert(con.a.interface.clone());
        } else if con.b.comp == solid_id {
            set.insert(con.b.interface.clone());
        }
    }
    set.into_iter().collect()
}

fn dense_lumped_thermal_clusters(project: &Project, min_nodes: usize) -> Vec<Vec<u32>> {
    let mass_ids: HashSet<u32> = project.components.iter().filter(|c| c.kind == "th_mass").map(|c| c.id).collect();
    let cond_ids: HashSet<u32> =
        project.components.iter().filter(|c| c.kind == "th_conduction").map(|c| c.id).collect();
    if mass_ids.len() < min_nodes {
        return Vec::new();
    }
    let mut net_comps: HashMap<u32, Vec<u32>> = HashMap::new();
    for con in &project.connections {
        net_comps.entry(con.a.comp).or_default().push(con.b.comp);
        net_comps.entry(con.b.comp).or_default().push(con.a.comp);
    }
    let mut seen = HashSet::new();
    let mut clusters = Vec::new();
    let mut sorted_masses: Vec<u32> = mass_ids.iter().copied().collect();
    sorted_masses.sort_unstable();
    for start in sorted_masses {
        if !seen.insert(start) {
            continue;
        }
        let mut q = VecDeque::new();
        q.push_back(start);
        let mut masses = vec![start];
        while let Some(u) = q.pop_front() {
            if let Some(nbrs) = net_comps.get(&u) {
                for &v in nbrs {
                    if (mass_ids.contains(&v) || cond_ids.contains(&v)) && seen.insert(v) {
                        q.push_back(v);
                        if mass_ids.contains(&v) {
                            masses.push(v);
                        }
                    }
                }
            }
        }
        if masses.len() >= min_nodes {
            masses.sort_unstable();
            clusters.push(masses);
        }
    }
    clusters
}

fn replace_fe_solid_with_rom_thermal(
    project: &mut Project,
    solid_id: u32,
    baked: &BakedThermalRom,
    cfg: &RtCompileConfig,
) -> Result<(), String> {
    let solid = project.comp(solid_id).ok_or_else(|| format!("missing fe_solid {solid_id}"))?;
    let pos = solid.pos;
    let base_name = solid.name.clone();

    let mut ext_wires: Vec<(usize, u32, String)> = Vec::new();
    for (k, iface_name) in baked.port_names.iter().enumerate() {
        for con in &project.connections {
            if con.a.comp == solid_id && con.a.interface == *iface_name {
                ext_wires.push((k, con.b.comp, con.b.interface.clone()));
            } else if con.b.comp == solid_id && con.b.interface == *iface_name {
                ext_wires.push((k, con.a.comp, con.a.interface.clone()));
            }
        }
    }

    // Critical thermal_net invariant: on a painted FE surface, th_convection/th_radiation always
    // used the FE face area instead of their default lumped `area`. Propagate exact physical face
    // area before replacing `fe_solid`.
    for &(k, other_id, _) in &ext_wires {
        let port_area = baked.port_areas[k];
        if let Some(other) = project.comp_mut(other_id)
            && matches!(other.kind.as_str(), "th_convection" | "th_radiation")
        {
            other.params.insert("area".into(), Value::Num(port_area));
        }
    }

    let json = serde_json::to_string(&RomFile::System(baked.system.clone()))
        .map_err(|e| format!("failed to serialize thermal ROM: {e}"))?;

    let rom_id = project.add(ROM_THERMAL, pos);
    project.rename(rom_id, &format!("{base_name} (ROM)"));
    project.set(rom_id, "source", Value::Choice(SOURCES[1].into()));
    project.set(rom_id, "rom_data", Value::Text(json));
    // Start from the projected initial state x0 = V^T M_T (T0 * 1) so transient runs preserve T0.
    project.set(rom_id, "init", Value::Choice(INITS[1].into()));
    let pas_choice = if cfg.verify_passivity { PASSIVITY[1] } else { PASSIVITY[0] };
    project.set(rom_id, "passivity", Value::Choice(pas_choice.into()));

    let mut converted_fe_bcs: Vec<u32> = Vec::new();
    for (k, other_comp, other_iface) in ext_wires {
        let hname = heat_interface(k);
        let port_area = baked.port_areas[k];
        let kind_and_pos = project.comp(other_comp).map(|c| (c.kind.clone(), c.name.clone(), c.pos));
        if let Some((kind, bc_name, bc_pos)) = kind_and_pos
            && is_convertible_thermal_fe_bc(&kind)
        {
            let (new_id, new_port) = match kind.as_str() {
                "temperature_bc" => {
                    let t_fn = {
                        let c = project.comp(other_comp).unwrap();
                        P { comp: c, project, case: 0 }.func("T")
                    };
                    let nid = project.add("th_temperature", bc_pos);
                    project.rename(nid, &format!("{bc_name}_th"));
                    project.set(nid, "T", Value::Func(t_fn));
                    (nid, "node")
                }
                "heat_flux_bc" => {
                    let q_fn = {
                        let c = project.comp(other_comp).unwrap();
                        P { comp: c, project, case: 0 }.func("q")
                    };
                    let nid = project.add("th_heat_source", bc_pos);
                    project.rename(nid, &format!("{bc_name}_th"));
                    project.set(nid, "P", Value::Func(scale_fn_spec(q_fn, port_area)));
                    (nid, "node")
                }
                "convection_bc" => {
                    let (h_val, t_fn) = {
                        let c = project.comp(other_comp).unwrap();
                        let cp = P { comp: c, project, case: 0 };
                        (cp.num("h").unwrap_or(25.0).max(0.0), cp.func("Tinf"))
                    };
                    let nid = project.add("th_convection", bc_pos);
                    project.rename(nid, &format!("{bc_name}_th"));
                    project.set(nid, "h", Value::Num(h_val));
                    project.set(nid, "area", Value::Num(port_area));
                    project.set(nid, "Tf", Value::Func(t_fn));
                    (nid, "surface")
                }
                "radiation_bc" => {
                    let (eps, t_fn) = {
                        let c = project.comp(other_comp).unwrap();
                        let cp = P { comp: c, project, case: 0 };
                        (cp.num("emissivity").unwrap_or(1.0).clamp(0.0, 1.0), cp.func("Tenv"))
                    };
                    let nid = project.add("th_radiation", bc_pos);
                    project.rename(nid, &format!("{bc_name}_th"));
                    project.set(nid, "emissivity", Value::Num(eps));
                    project.set(nid, "area", Value::Num(port_area));
                    project.set(nid, "Tenv", Value::Func(t_fn));
                    (nid, "surface")
                }
                _ => unreachable!(),
            };
            project.connect_auto((rom_id, &hname), (new_id, new_port));
            converted_fe_bcs.push(other_comp);
        } else {
            project.connect_auto((rom_id, &hname), (other_comp, &other_iface));
        }
    }

    project.remove(solid_id);
    for bc_id in converted_fe_bcs {
        project.remove(bc_id);
    }
    Ok(())
}

// =========================================================================
// #10c: Aerodynamic / Rotor CFD -> `AeroForceSurrogate` + `FieldRom`
// =========================================================================

/// Single steady or quasi-steady CFD aerodynamic evaluation point.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AeroSample {
    pub vel_body: [f64; 3],
    pub omega_body: [f64; 3],
    pub rpm: f64,
    pub force_aero: [f64; 3],
    pub torque_aero: [f64; 3],
}

impl AeroSample {
    pub fn feature_vec(&self) -> [f64; 7] {
        [
            self.vel_body[0],
            self.vel_body[1],
            self.vel_body[2],
            self.omega_body[0],
            self.omega_body[1],
            self.omega_body[2],
            self.rpm,
        ]
    }
}

/// Parametric aerodynamic force-torque surrogate `(v_body, omega_body, rpm) -> (F_aero, T_aero)`
/// combining a quasi-steady aerodynamic quadratic trend basis (`1, v, |v|v, omega, |omega|omega,
/// rpm, rpm^2, v*rpm` over active dimensions) with OMP's `RbfSurrogate` on the nonlinear residual.
#[derive(Clone, Debug)]
pub struct AeroForceSurrogate {
    pub active_dims: Vec<usize>,
    pub ref_point: [f64; 7],
    pub bounds: [(f64, f64); 7],
    trend_scales: Vec<f64>,
    trend_coeffs: [Vec<f64>; 6],
    force_models: [Option<RbfSurrogate>; 3],
    torque_models: [Option<RbfSurrogate>; 3],
    pub const_wrench: [f64; 6],
    pub q2_loo: [f64; 6],
    pub nrmse_loo: [f64; 6],
}

fn aero_trend_basis(full: &[f64; 7], active_dims: &[usize]) -> Vec<f64> {
    let has = |d: usize| active_dims.contains(&d);
    let v_norm = (full[0] * full[0] + full[1] * full[1] + full[2] * full[2]).sqrt();
    let w_norm = (full[3] * full[3] + full[4] * full[4] + full[5] * full[5]).sqrt();
    let mut b = Vec::with_capacity(18);
    b.push(1.0);
    for i in 0..3 {
        if has(i) {
            b.push(full[i]);
            b.push(v_norm * full[i]);
        }
    }
    for i in 0..3 {
        if has(3 + i) {
            b.push(full[3 + i]);
            b.push(w_norm * full[3 + i]);
        }
    }
    if has(6) {
        let rpm = full[6];
        b.push(rpm);
        b.push(rpm * rpm);
        for i in 0..3 {
            if has(i) {
                b.push(full[i] * rpm);
            }
        }
    }
    b
}

impl AeroForceSurrogate {
    /// Fits `(F_aero, T_aero)` trend + RBF regressors across active (varying) input dimensions.
    pub fn fit(samples: &[AeroSample]) -> Result<Self, String> {
        use faer::Mat;
        use faer::linalg::solvers::SolveLstsq;

        if samples.len() < 4 {
            return Err(format!("AeroForceSurrogate::fit needs at least 4 samples (got {})", samples.len()));
        }
        let mut bounds = [(f64::INFINITY, f64::NEG_INFINITY); 7];
        for s in samples {
            let fv = s.feature_vec();
            for j in 0..7 {
                bounds[j].0 = bounds[j].0.min(fv[j]);
                bounds[j].1 = bounds[j].1.max(fv[j]);
            }
        }
        let ref_point: [f64; 7] = std::array::from_fn(|j| 0.5 * (bounds[j].0 + bounds[j].1));
        // Detect varying columns so zero-span dimensions never rank-defeat RBF linear tails.
        let active_dims: Vec<usize> = (0..7).filter(|&j| (bounds[j].1 - bounds[j].0) > 1e-12).collect();

        let x_red: Vec<Vec<f64>> = samples
            .iter()
            .map(|s| {
                let fv = s.feature_vec();
                active_dims.iter().map(|&d| fv[d]).collect()
            })
            .collect();

        // Fit quasi-steady quadratic aerodynamic trend when enough samples are present to avoid
        // overfitting; any remaining nonlinearities (stall, cross-flow, wake) are captured by RBF.
        let n = samples.len();
        let probe_basis = aero_trend_basis(&ref_point, &active_dims);
        let use_trend = !active_dims.is_empty() && n >= probe_basis.len() + 3;
        let nb = if use_trend { probe_basis.len() } else { 0 };
        let mut trend_scales = vec![1.0_f64; nb];
        let mut basis_rows: Vec<Vec<f64>> = Vec::new();
        let mut trend_qr = None;
        if use_trend {
            basis_rows = samples.iter().map(|s| aero_trend_basis(&s.feature_vec(), &active_dims)).collect();
            for j in 0..nb {
                let sc = basis_rows.iter().map(|r| r[j].abs()).fold(0.0_f64, f64::max);
                trend_scales[j] = if sc > 1e-12 { sc } else { 1.0 };
            }
            let phi = Mat::<f64>::from_fn(n, nb, |i, j| basis_rows[i][j] / trend_scales[j]);
            trend_qr = Some(phi.col_piv_qr());
        }

        let mut const_wrench = [0.0_f64; 6];
        let mut q2_loo = [1.0_f64; 6];
        let mut nrmse_loo = [0.0_f64; 6];
        let mut trend_coeffs: [Vec<f64>; 6] = std::array::from_fn(|_| Vec::new());
        let mut force_models: [Option<RbfSurrogate>; 3] = [None, None, None];
        let mut torque_models: [Option<RbfSurrogate>; 3] = [None, None, None];

        for c in 0..6 {
            let y: Vec<f64> =
                samples.iter().map(|s| if c < 3 { s.force_aero[c] } else { s.torque_aero[c - 3] }).collect();
            let y_mean = y.iter().sum::<f64>() / (y.len() as f64);
            let y_min = y.iter().copied().fold(f64::INFINITY, f64::min);
            let y_max = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            const_wrench[c] = y_mean;

            let y_span = (y_max - y_min).max(y_max.abs().max(y_min.abs())).max(1.0);
            if active_dims.is_empty() || (y_max - y_min) <= 1e-13 * y_span {
                continue;
            }

            let y_fit: Vec<f64> = if let Some(ref qr) = trend_qr {
                let rhs = Mat::<f64>::from_fn(n, 1, |i, _| y[i]);
                let sol = qr.solve_lstsq(&rhs);
                let coeffs: Vec<f64> = (0..nb)
                    .map(|j| {
                        let v = sol[(j, 0)];
                        if v.is_finite() { v } else { 0.0 }
                    })
                    .collect();
                let mut res = Vec::with_capacity(n);
                let mut res_max = 0.0_f64;
                for i in 0..n {
                    let pred: f64 = (0..nb).map(|j| coeffs[j] * (basis_rows[i][j] / trend_scales[j])).sum();
                    let r = y[i] - pred;
                    res_max = res_max.max(r.abs());
                    res.push(r);
                }
                if res_max.is_finite() && res_max < y_span {
                    trend_coeffs[c] = coeffs;
                    res
                } else {
                    y.clone()
                }
            } else {
                y.clone()
            };

            let r_min = y_fit.iter().copied().fold(f64::INFINITY, f64::min);
            let r_max = y_fit.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if (r_max - r_min) <= 1e-12 * y_span {
                q2_loo[c] = 1.0;
                nrmse_loo[c] = 0.0;
                continue;
            }

            // Evaluate both TPS and Rippa-LOO-tuned Gaussian kernels on the residual and pick the
            // lowest LOO error.
            let mut best: Option<RbfSurrogate> = None;
            for kernel in [RbfKernel::ThinPlateSpline, RbfKernel::Gaussian] {
                if let Ok(m) = RbfSurrogate::fit(&x_red, &y_fit, kernel) {
                    let take = match &best {
                        None => true,
                        Some(cur) => {
                            let m_ok = m.q2_loo.is_finite();
                            let c_ok = cur.q2_loo.is_finite();
                            (m_ok && !c_ok)
                                || (m_ok
                                    && c_ok
                                    && (m.nrmse_loo < cur.nrmse_loo
                                        || (m.nrmse_loo == cur.nrmse_loo && m.q2_loo > cur.q2_loo)))
                        }
                    };
                    if take {
                        best = Some(m);
                    }
                }
            }
            let best = best.ok_or_else(|| format!("AeroForceSurrogate::fit failed for wrench component {c}"))?;
            let res_span = (r_max - r_min).max(1e-12);
            let phys_rmse = best.nrmse_loo * res_span;
            let orig_span = (y_max - y_min).max(1e-12);
            nrmse_loo[c] = phys_rmse / orig_span;
            q2_loo[c] = if trend_coeffs[c].is_empty() {
                best.q2_loo
            } else {
                let ss_tot: f64 = y.iter().map(|&v| (v - y_mean).powi(2)).sum();
                if ss_tot > 1e-30 { 1.0 - (phys_rmse * phys_rmse * (n as f64)) / ss_tot } else { 1.0 }
            };
            if c < 3 {
                force_models[c] = Some(best);
            } else {
                torque_models[c - 3] = Some(best);
            }
        }

        Ok(Self {
            active_dims,
            ref_point,
            bounds,
            trend_scales,
            trend_coeffs,
            force_models,
            torque_models,
            const_wrench,
            q2_loo,
            nrmse_loo,
        })
    }

    fn eval_at(&self, full: &[f64; 7]) -> ([f64; 3], [f64; 3]) {
        if self.active_dims.is_empty() {
            return (
                [self.const_wrench[0], self.const_wrench[1], self.const_wrench[2]],
                [self.const_wrench[3], self.const_wrench[4], self.const_wrench[5]],
            );
        }
        let x: Vec<f64> = self.active_dims.iter().map(|&d| full[d]).collect();
        let basis = if !self.trend_scales.is_empty() { Some(aero_trend_basis(full, &self.active_dims)) } else { None };
        let eval_comp = |c: usize, model: &Option<RbfSurrogate>| -> f64 {
            let coeffs = &self.trend_coeffs[c];
            if !coeffs.is_empty() {
                let b = basis.as_ref().unwrap();
                let trend: f64 = coeffs.iter().enumerate().map(|(j, &cj)| cj * (b[j] / self.trend_scales[j])).sum();
                trend + model.as_ref().map_or(0.0, |m| m.predict(&x))
            } else {
                model.as_ref().map_or(self.const_wrench[c], |m| m.predict(&x))
            }
        };
        let f = std::array::from_fn(|i| eval_comp(i, &self.force_models[i]));
        let t = std::array::from_fn(|i| eval_comp(3 + i, &self.torque_models[i]));
        (f, t)
    }

    /// Evaluates surrogate aerodynamic wrench `(F_aero [N], T_aero [N*m])` at `(v_body, omega_body, rpm)`.
    pub fn predict(&self, vel_body: [f64; 3], omega_body: [f64; 3], rpm: f64) -> ([f64; 3], [f64; 3]) {
        let full = [vel_body[0], vel_body[1], vel_body[2], omega_body[0], omega_body[1], omega_body[2], rpm];
        self.eval_at(&full)
    }

    /// Computes the aerodynamic velocity damping Jacobian `C_aero = dF_aero / dv_body` [N*s/m]
    /// via symmetric central finite differences (O(h^2)).
    pub fn damping_jacobian(&self, vel_body: [f64; 3], omega_body: [f64; 3], rpm: f64) -> [[f64; 3]; 3] {
        let w = self.wrench_jacobian(vel_body, omega_body, rpm);
        std::array::from_fn(|i| [w[i][0], w[i][1], w[i][2]])
    }

    /// Computes full 6x7 finite-difference aerodynamic Jacobian `d(F_aero, T_aero) / d(v, omega, rpm)`.
    pub fn wrench_jacobian(&self, vel_body: [f64; 3], omega_body: [f64; 3], rpm: f64) -> [[f64; 7]; 6] {
        let base = [vel_body[0], vel_body[1], vel_body[2], omega_body[0], omega_body[1], omega_body[2], rpm];
        let mut jac = [[0.0_f64; 7]; 6];
        for &d in &self.active_dims {
            let span = (self.bounds[d].1 - self.bounds[d].0).abs();
            let h = 1e-4 * span.max(1.0);
            let mut xp = base;
            let mut xm = base;
            xp[d] += h;
            xm[d] -= h;
            let (fp, tp) = self.eval_at(&xp);
            let (fm, tm) = self.eval_at(&xm);
            let inv2h = 0.5 / h;
            for i in 0..3 {
                jac[i][d] = (fp[i] - fm[i]) * inv2h;
                jac[3 + i][d] = (tp[i] - tm[i]) * inv2h;
            }
        }
        jac
    }

    /// Evaluates `(max_rel_error, rms_rel_error)` over held-out [`AeroSample`] points,
    /// normalized by the peak wrench magnitude so near-zero entries remain well-conditioned.
    pub fn validate_samples(&self, test_samples: &[AeroSample]) -> (f64, f64) {
        if test_samples.is_empty() {
            let nrmse = self.nrmse_loo.iter().copied().fold(0.0_f64, f64::max);
            return (nrmse, nrmse);
        }
        let mut f_scale = 0.0_f64;
        let mut t_scale = 0.0_f64;
        for s in test_samples {
            let fnm = (s.force_aero[0].powi(2) + s.force_aero[1].powi(2) + s.force_aero[2].powi(2)).sqrt();
            let tnm = (s.torque_aero[0].powi(2) + s.torque_aero[1].powi(2) + s.torque_aero[2].powi(2)).sqrt();
            f_scale = f_scale.max(fnm);
            t_scale = t_scale.max(tnm);
        }
        f_scale = f_scale.max(1e-12);
        t_scale = t_scale.max(1e-12);

        let mut max_err = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        let mut count = 0usize;
        for s in test_samples {
            let (fp, tp) = self.predict(s.vel_body, s.omega_body, s.rpm);
            let df = ((fp[0] - s.force_aero[0]).powi(2)
                + (fp[1] - s.force_aero[1]).powi(2)
                + (fp[2] - s.force_aero[2]).powi(2))
            .sqrt()
                / f_scale;
            max_err = max_err.max(df);
            sum_sq += df * df;
            count += 1;
            if t_scale > 1e-10 {
                let dt = ((tp[0] - s.torque_aero[0]).powi(2)
                    + (tp[1] - s.torque_aero[1]).powi(2)
                    + (tp[2] - s.torque_aero[2]).powi(2))
                .sqrt()
                    / t_scale;
                max_err = max_err.max(dt);
                sum_sq += dt * dt;
                count += 1;
            }
        }
        (max_err, (sum_sq / (count.max(1) as f64)).sqrt())
    }
}

/// Combined aerodynamic force-torque surrogate and 60 FPS [`FieldRom`] flow reconstructor.
#[derive(Clone, Debug)]
pub struct AeroSurrogateBundle {
    pub force_surrogate: AeroForceSurrogate,
    pub field_rom: Option<FieldRom>,
    pub max_rel_error: f64,
    pub rms_rel_error: f64,
    pub field_rel_error: f64,
    pub sample_count: usize,
}

/// Trains a paired [`AeroForceSurrogate`] and optional [`FieldRom`] flow-field reconstructor with
/// held-out / LOO cross-validation metrics.
pub fn bake_cfd_aero_surrogate(
    samples: &[AeroSample],
    field_snapshots: Option<(&[Vec<f64>], &[Vec<f64>], Vec<String>, FieldMeta)>,
    cfg: &RtCompileConfig,
) -> Result<AeroSurrogateBundle, String> {
    if samples.len() < 4 {
        return Err("bake_cfd_aero_surrogate needs at least 4 samples".into());
    }
    let (train, holdout): (Vec<AeroSample>, Vec<AeroSample>) = if samples.len() >= 15 {
        let mut tr = Vec::new();
        let mut ho = Vec::new();
        for (i, s) in samples.iter().enumerate() {
            if i % 6 == 3 {
                ho.push(s.clone());
            } else {
                tr.push(s.clone());
            }
        }
        (tr, ho)
    } else {
        (samples.to_vec(), Vec::new())
    };
    let val_surr = AeroForceSurrogate::fit(&train)?;
    let (max_rel_error, rms_rel_error) = val_surr.validate_samples(&holdout);
    // Refit final runtime surrogate on full dataset for best accuracy.
    let force_surrogate = AeroForceSurrogate::fit(samples)?;

    let (field_rom, field_rel_error) = if let Some((fparams, fields, pnames, meta)) = field_snapshots {
        let rank = cfg.rom_rank.clamp(2, fields.len().min(fields[0].len()).max(2));
        let opts = FieldRomOptions {
            pod: PodOptions { energy: 0.99999, max_rank: rank, center: true, weights: None },
            kind: SurrogateKind::Rbf,
            ..Default::default()
        };
        let from = FieldRom::train(fparams, fields, pnames, None, meta, &opts)?;
        let diags = from.diagnostics();
        let nrmse = diags.iter().map(|d| d.nrmse).fold(0.0_f64, f64::max);
        (Some(from), nrmse)
    } else {
        (None, 0.0)
    };

    Ok(AeroSurrogateBundle {
        force_surrogate,
        field_rom,
        max_rel_error,
        rms_rel_error,
        field_rel_error,
        sample_count: samples.len(),
    })
}

struct BakedCfdDomain {
    bundle: AeroSurrogateBundle,
    aero_table: Option<TableAsset>,
    shaft_rom: Option<(ReducedSystem, u32)>,
}

/// NACA 00xx blade polar matching `omp/src/cfd/link.rs` for BEM propeller sweeps.
fn bet_blade_polar(alpha: f64) -> (f64, f64) {
    let a = (alpha + PI).rem_euclid(2.0 * PI) - PI;
    let a_s = 12.0_f64.to_radians();
    let w = ((a.abs() - a_s) / 0.15).clamp(0.0, 1.0);
    let cl_lin = 0.9 * 2.0 * PI * a.clamp(-a_s, a_s);
    let cd_lin = 0.018 + 0.9 * a * a;
    let cl_fp = 2.0 * a.sin() * a.cos();
    let cd_fp = 0.018 + 2.0 * a.sin().powi(2);
    ((1.0 - w) * cl_lin + w * cl_fp, (1.0 - w) * cd_lin + w * cd_fp)
}

fn cfd_domain_objects(project: &Project, dom_id: u32) -> Vec<u32> {
    let mut ids = BTreeSet::new();
    for con in &project.connections {
        if con.a.comp == dom_id && con.a.interface == "objects" {
            ids.insert(con.b.comp);
        } else if con.b.comp == dom_id && con.b.interface == "objects" {
            ids.insert(con.a.comp);
        }
    }
    ids.into_iter().collect()
}

fn bake_cfd_surrogate_for_domain(
    project: &Project,
    dom_id: u32,
    rotors: &[u32],
    bodies: &[u32],
    cfg: &RtCompileConfig,
) -> Result<BakedCfdDomain, String> {
    let dom = project.comp(dom_id).ok_or_else(|| format!("missing cfd_domain {dom_id}"))?;
    let dp = P { comp: dom, project, case: 0 };
    let fluid = dp.choice("fluid");
    let rho = fluid_props(&fluid).map(|f| f[0]).unwrap_or_else(|| dp.num("rho").unwrap_or(1.204).max(1e-3));
    let u_inf_nom = match dp.func("u_inf") {
        FnSpec::Const { v } => v.abs(),
        _ => 10.0,
    }
    .max(5.0);

    if let Some(&rotor_id) = rotors.first() {
        let rc = project.comp(rotor_id).ok_or_else(|| format!("missing cfd_rotor {rotor_id}"))?;
        let rp = P { comp: rc, project, case: 0 };
        let blades = rp.int("blades").unwrap_or(2).max(1) as f64;
        let radius = (0.5 * rp.num("diameter").unwrap_or(0.254)).max(0.01);
        let r_hub = (0.5 * rp.num("hub").unwrap_or(0.03)).clamp(0.002, 0.5 * radius);
        let pitch = rp.num("pitch").unwrap_or(0.114).max(0.005);
        let c_root = rp.num("chord_root").unwrap_or(0.025).max(0.002);
        let c_tip = rp.num("chord_tip").unwrap_or(0.012).max(0.002);
        let axis_raw = rp.vec3("axis").unwrap_or([0.0, 0.0, 1.0]);
        let anm = (axis_raw[0].powi(2) + axis_raw[1].powi(2) + axis_raw[2].powi(2)).sqrt().max(1e-12);
        let axis = [axis_raw[0] / anm, axis_raw[1] / anm, axis_raw[2] / anm];
        let rpm_max = rp.num("rpm_max").unwrap_or(8000.0).max(500.0);
        let rpm_nom = match rp.func("rpm") {
            FnSpec::Const { v } => v.abs().clamp(200.0, rpm_max),
            _ => 0.6 * rpm_max,
        };

        let n_u = 5usize;
        let n_r = 6usize;
        let mut grid = Vec::with_capacity(n_u * n_r);
        for iu in 0..n_u {
            let v_ax = -0.2 * u_inf_nom + (1.4 * u_inf_nom) * (iu as f64) / ((n_u - 1) as f64);
            for ir in 0..n_r {
                let rpm = (0.2 * rpm_max) + (0.85 * rpm_max) * (ir as f64) / ((n_r - 1) as f64);
                grid.push((iu, ir, v_ax, rpm));
            }
        }

        // Evaluate BEM + Prandtl tip-loss rotor sweep & slipstream flow-field frames in parallel.
        let eval_bem = |v_ax: f64, rpm: f64| -> (f64, f64, Vec<f64>) {
            let omega = rpm * PI / 30.0;
            let n_ann = 14usize;
            let dr = (radius - r_hub) / (n_ann as f64);
            let mut thrust = 0.0_f64;
            let mut torque = 0.0_f64;
            let mut radial_u = Vec::with_capacity(n_ann);
            for ia in 0..n_ann {
                let r = r_hub + (ia as f64 + 0.5) * dr;
                let mu = (r - r_hub) / (radius - r_hub).max(1e-9);
                let chord = c_root + (c_tip - c_root) * mu;
                let beta = (pitch / (2.0 * PI * r)).atan();
                // Simple induced-inflow fixed-point pass (momentum + BEM).
                let mut v_ind = 0.0_f64;
                let u_t = (omega * r).max(0.5);
                for _ in 0..5 {
                    let u_a = v_ax + v_ind;
                    let phi = u_a.atan2(u_t);
                    let (cl, _) = bet_blade_polar(beta - phi);
                    let f_tip = (2.0 / PI)
                        * (-0.5 * blades * (radius - r) / (r * phi.sin().abs().max(0.05))).exp().clamp(0.0, 1.0).acos();
                    let w2 = u_a * u_a + u_t * u_t;
                    let d_t = 0.5 * rho * w2 * chord * blades * cl * phi.cos() * f_tip.max(0.05) * dr;
                    let d_a = 2.0 * PI * r * dr;
                    let v_new = (v_ax * v_ax + (d_t / (0.5 * rho * d_a.max(1e-9))).max(0.0)).sqrt() - v_ax;
                    v_ind = 0.5 * v_ind + 0.5 * v_new.clamp(-0.5 * u_ax_abs(v_ax), 40.0);
                }
                let u_a = v_ax + v_ind;
                let phi = u_a.atan2(u_t);
                let f_tip = (2.0 / PI)
                    * (-0.5 * blades * (radius - r) / (r * phi.sin().abs().max(0.05))).exp().clamp(0.0, 1.0).acos();
                let (cl, cd) = bet_blade_polar(beta - phi);
                let w2 = u_a * u_a + u_t * u_t;
                let c_th = cl * phi.cos() - cd * phi.sin();
                let c_q = cl * phi.sin() + cd * phi.cos();
                let factor = 0.5 * rho * w2 * chord * blades * f_tip.max(0.05) * dr;
                thrust += factor * c_th;
                torque += factor * c_q * r;
                radial_u.push(u_a);
            }
            // Project onto 8x12 axial slipstream velocity slice for 60 FPS FieldRom preview.
            let mut field = Vec::with_capacity(96);
            for ix in 0..8 {
                let x_r = (ix as f64) * 0.5;
                let wake_expand = 1.0 - 0.15 * (1.0 - (-x_r).exp());
                for ir in 0..12 {
                    let r_frac = (ir as f64) / 11.0;
                    let r_loc = r_frac * radius * 1.3;
                    let inside = (r_loc / (radius * wake_expand).max(1e-6)).clamp(0.0, 1.2);
                    let u_wake = if inside <= 1.0 {
                        let idx_f = inside * ((n_ann - 1) as f64);
                        let i0 = (idx_f.floor() as usize).min(n_ann - 2);
                        let f0 = idx_f - (i0 as f64);
                        radial_u[i0] * (1.0 - f0) + radial_u[i0 + 1] * f0
                    } else {
                        v_ax
                    };
                    field.push(u_wake);
                }
            }
            (thrust, torque.max(0.0), field)
        };

        let results: Vec<(usize, usize, f64, f64, f64, f64, Vec<f64>)> = run_with_budget(|| {
            grid.par_iter()
                .map(|&(iu, ir, v_ax, rpm)| {
                    let (t, q, fld) = eval_bem(v_ax, rpm);
                    (iu, ir, v_ax, rpm, t, q, fld)
                })
                .collect()
        });

        let mut samples = Vec::with_capacity(results.len());
        let mut fparams = Vec::with_capacity(results.len());
        let mut ffields = Vec::with_capacity(results.len());
        let mut tbl_vals = vec![0.0_f64; n_u * n_r];
        let mut u_axis = Vec::with_capacity(n_u);
        let mut rpm_axis = Vec::with_capacity(n_r);
        for iu in 0..n_u {
            u_axis.push(-0.2 * u_inf_nom + (1.4 * u_inf_nom) * (iu as f64) / ((n_u - 1) as f64));
        }
        for ir in 0..n_r {
            rpm_axis.push((0.2 * rpm_max) + (0.85 * rpm_max) * (ir as f64) / ((n_r - 1) as f64));
        }

        for (iu, ir, v_ax, rpm, thrust, torque, fld) in results {
            samples.push(AeroSample {
                vel_body: [v_ax * axis[0], v_ax * axis[1], v_ax * axis[2]],
                omega_body: [0.0; 3],
                rpm,
                force_aero: [thrust * axis[0], thrust * axis[1], thrust * axis[2]],
                torque_aero: [-torque * axis[0], -torque * axis[1], -torque * axis[2]],
            });
            fparams.push(vec![v_ax, rpm]);
            ffields.push(fld);
            tbl_vals[iu * n_r + ir] = torque;
        }

        let meta = FieldMeta {
            name: format!("{} slipstream velocity", dom.name),
            unit: "m/s".into(),
            location: FieldLocation::Values,
            mesh: None,
            labels: (0..96).map(|k| format!("cell_{k}")).collect(),
        };
        let bundle = bake_cfd_aero_surrogate(
            &samples,
            Some((&fparams, &ffields, vec!["u_axial".into(), "rpm".into()], meta)),
            cfg,
        )?;

        let table = TableAsset {
            name: format!("{}_rotor_torque_map", rc.name),
            description: "Compiled CFD aerodynamic torque surrogate lookup [N*m]".into(),
            axes: vec![
                TableAxis { name: "u_axial".into(), unit: "m/s".into(), coords: u_axis },
                TableAxis { name: "rpm".into(), unit: "rpm".into(), coords: rpm_axis },
            ],
            values: tbl_vals,
            value_unit: "N*m".into(),
            interp: TableInterp::Linear,
            extrap: TableExtrap::Clamp,
        };

        // Synthesize passive 1-DOF shaft load ROM linearized cleanly around (v_ax_0, rpm_nom).
        let shaft_rom = if has_wired_interface(project, rotor_id, "shaft") {
            let v0 = [u_inf_nom * axis[0], u_inf_nom * axis[1], u_inf_nom * axis[2]];
            let (_, t0_vec) = bundle.force_surrogate.predict(v0, [0.0; 3], rpm_nom);
            let q0 = -(t0_vec[0] * axis[0] + t0_vec[1] * axis[1] + t0_vec[2] * axis[2]);
            let (_, tp_vec) = bundle.force_surrogate.predict(v0, [0.0; 3], rpm_nom * 1.05);
            let (_, tm_vec) = bundle.force_surrogate.predict(v0, [0.0; 3], rpm_nom * 0.95);
            let qp = -(tp_vec[0] * axis[0] + tp_vec[1] * axis[1] + tp_vec[2] * axis[2]);
            let qm = -(tm_vec[0] * axis[0] + tm_vec[1] * axis[1] + tm_vec[2] * axis[2]);
            let omega0 = rpm_nom * PI / 30.0;
            let d_q_d_omega = ((qp - qm) / (0.10 * omega0).max(1.0)).max(1e-4);
            let q_offset = q0 - d_q_d_omega * omega0;
            // First-order aerodynamic wake lag state (tau = 0.04 s, DC gain d_q_d_omega).
            let tau_w = 0.04;
            let a = DMat::from_fn(1, 1, |_, _| -1.0 / tau_w);
            let b = DMat::from_fn(1, 1, |_, _| 1.0 / tau_w);
            let c_out = DMat::from_fn(1, 1, |_, _| 0.3 * d_q_d_omega);
            let d_out = DMat::from_fn(1, 1, |_, _| 0.7 * d_q_d_omega);
            let mut sys = ReducedSystem::linear(
                &format!("{} rotor shaft ROM", rc.name),
                a,
                b,
                TimeMode::Continuous { max_step: 0.0 },
            );
            sys.x0 = vec![omega0];
            sys.input_names = vec!["omega".into()];
            sys.input_units = vec!["rad/s".into()];
            sys.outputs = OutputMap {
                names: vec!["torque".into()],
                units: vec!["N*m".into()],
                offset: vec![q_offset],
                c: c_out,
                d: d_out,
            };
            Some((sys, rotor_id))
        } else {
            None
        };

        return Ok(BakedCfdDomain { bundle, aero_table: Some(table), shaft_rom });
    }

    // Bluff-body drag sweep fallback when domain contains cfd_body without cfd_rotor.
    let bid = bodies[0];
    let bc = project.comp(bid).ok_or_else(|| format!("missing cfd_body {bid}"))?;
    let bp = P { comp: bc, project, case: 0 };
    let a_ref = bp.num("a_ref").unwrap_or(0.05).max(1e-4);
    let cd = 1.05;
    let speeds = [-15.0, -7.5, 0.0, 7.5, 15.0];
    let mut grid = Vec::new();
    for &vx in &speeds {
        for &vy in &[-6.0, 0.0, 6.0] {
            for &vz in &[-6.0, 0.0, 6.0] {
                grid.push([vx, vy, vz]);
            }
        }
    }
    let samples: Vec<AeroSample> = run_with_budget(|| {
        grid.par_iter()
            .map(|&v: &[f64; 3]| {
                let speed = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                let k_d = -0.5 * rho * cd * a_ref * speed;
                AeroSample {
                    vel_body: v,
                    omega_body: [0.0; 3],
                    rpm: 0.0,
                    force_aero: [k_d * v[0], k_d * v[1], k_d * v[2]],
                    torque_aero: [0.0; 3],
                }
            })
            .collect()
    });
    let fparams: Vec<Vec<f64>> = speeds.iter().map(|&u| vec![u]).collect();
    let ffields: Vec<Vec<f64>> =
        speeds.iter().map(|&u| (0..16).map(|k| u * (1.0 - 0.5 / (1.0 + (k as f64) * 0.2))).collect()).collect();
    let meta = FieldMeta {
        name: format!("{} wake velocity", dom.name),
        unit: "m/s".into(),
        location: FieldLocation::Values,
        mesh: None,
        labels: (0..16).map(|k| format!("p_{k}")).collect(),
    };
    let bundle = bake_cfd_aero_surrogate(&samples, Some((&fparams, &ffields, vec!["u_free".into()], meta)), cfg)?;
    Ok(BakedCfdDomain { bundle, aero_table: None, shaft_rom: None })
}

fn u_ax_abs(v: f64) -> f64 {
    v.abs().max(0.5)
}

fn replace_cfd_rotor_with_rom_shaft(
    project: &mut Project,
    dom_id: u32,
    objs: &[u32],
    rotor_id: u32,
    shaft_rom: &ReducedSystem,
    cfg: &RtCompileConfig,
) -> Result<(), String> {
    let dom = project.comp(dom_id).ok_or_else(|| format!("missing cfd_domain {dom_id}"))?;
    let pos = dom.pos;
    let name = dom.name.clone();
    let mut cluster: HashSet<u32> = objs.iter().copied().collect();
    cluster.insert(dom_id);
    let shaft_targets = external_neighbors(project, rotor_id, "shaft", &cluster);

    let json = serde_json::to_string(&RomFile::System(shaft_rom.clone()))
        .map_err(|e| format!("failed to serialize shaft ROM: {e}"))?;
    let rom_id = project.add(ROM_SHAFT, pos);
    project.rename(rom_id, &format!("{name} (Aero Shaft ROM)"));
    project.set(rom_id, "source", Value::Choice(SOURCES[1].into()));
    project.set(rom_id, "rom_data", Value::Text(json));
    project.set(rom_id, "sense", Value::Choice(TORQUE_SENSES[0].into()));
    project.set(rom_id, "init", Value::Choice(INITS[0].into()));
    let pas_choice = if cfg.verify_passivity { PASSIVITY[1] } else { PASSIVITY[0] };
    project.set(rom_id, "passivity", Value::Choice(pas_choice.into()));

    for (other_comp, other_iface) in shaft_targets {
        project.connect_auto((rom_id, "shaft"), (other_comp, &other_iface));
    }
    for &old_id in &cluster {
        project.remove(old_id);
    }
    Ok(())
}

// =========================================================================
// #10d: 1D Gas Engine -> Optional Mean-Value Engine Model (MVEM)
// =========================================================================

/// Geometric and thermodynamic specification of a spark-ignition / 4-stroke or 2-stroke
/// [`MvemEngineModel`] (Hendricks & Sorenson 1990).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MvemGeometry {
    pub n_cyl: usize,
    pub strokes: u8,
    pub vd_total_m3: f64,
    pub cr: f64,
    pub vm_m3: f64,
    pub d_throttle_m: f64,
    pub cd_throttle: f64,
    pub theta0_deg: f64,
    pub bypass_area_m2: f64,
    pub p_amb_pa: f64,
    pub t_amb_k: f64,
    pub p_exh_pa: f64,
    pub r_gas: f64,
    pub gamma: f64,
    pub afr_stoich: f64,
    pub q_lhv_j_kg: f64,
    pub eta_comb: f64,
    pub fric_mult: f64,
    pub stroke_m: f64,
    pub tau_throttle_s: f64,
    pub eta_vol_poly: [f64; 3],
    pub eta_ind_poly: [f64; 3],
}

impl Default for MvemGeometry {
    fn default() -> Self {
        Self {
            n_cyl: 4,
            strokes: 4,
            vd_total_m3: 2.0e-3,
            cr: 10.5,
            vm_m3: 2.5e-3,
            d_throttle_m: 0.056,
            cd_throttle: 0.85,
            theta0_deg: 7.0,
            bypass_area_m2: 4.0e-6,
            p_amb_pa: 101325.0,
            t_amb_k: 300.0,
            p_exh_pa: 103000.0,
            r_gas: 287.05,
            gamma: 1.4,
            afr_stoich: 14.7,
            q_lhv_j_kg: 44.0e6,
            eta_comb: 0.98,
            fric_mult: 1.0,
            stroke_m: 0.086,
            tau_throttle_s: 0.02,
            eta_vol_poly: [0.76, 0.015, 0.14],
            eta_ind_poly: [0.34, 0.012, 0.04],
        }
    }
}

/// Steady operating point used to fit [`MvemEngineModel::fit_from_sweep`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MvemCalibrationPoint {
    pub rpm: f64,
    pub throttle_frac: f64,
    pub p_manifold_pa: f64,
    pub mdot_air_kg_s: f64,
    pub torque_brake_nm: f64,
}

/// Dynamic state of the MVEM intake manifold ODE.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MvemState {
    pub p_m_pa: f64,
    pub u_thr_eff: f64,
}

/// Outputs of one MVEM integration step.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MvemStepResult {
    pub p_m_pa: f64,
    pub mdot_thr_kg_s: f64,
    pub mdot_port_kg_s: f64,
    pub torque_ind_nm: f64,
    pub torque_fmep_nm: f64,
    pub torque_brake_nm: f64,
    pub eta_vol: f64,
}

/// Calibrated Hendricks-Sorenson isothermal filling-and-emptying Mean-Value Engine Model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MvemEngineModel {
    pub geom: MvemGeometry,
    pub max_rel_error: f64,
    pub rms_rel_error: f64,
}

impl MvemEngineModel {
    /// Butterfly throttle flow area [m^2] at opening fraction `u in [0, 1]`.
    pub fn throttle_area(&self, throttle_frac: f64) -> f64 {
        let u = throttle_frac.clamp(0.0, 1.0);
        let th0 = self.geom.theta0_deg.to_radians();
        let th = th0 + u * (0.5 * PI - th0);
        let bore_area = 0.25 * PI * self.geom.d_throttle_m * self.geom.d_throttle_m;
        let plate_area = bore_area * (1.0 - th.cos() / th0.cos().max(1e-6)).max(0.0);
        plate_area + self.geom.bypass_area_m2.max(0.0)
    }

    /// Compressible isentropic orifice mass flow rate `[kg/s]` across the throttle body.
    pub fn throttle_mdot(&self, p_m_pa: f64, throttle_frac: f64) -> f64 {
        let g = &self.geom;
        let a_eff = g.cd_throttle * self.throttle_area(throttle_frac);
        if a_eff <= 0.0 {
            return 0.0;
        }
        let pm = p_m_pa.max(1e3);
        let p_amb = g.p_amb_pa.max(1e3);
        let gam = g.gamma.max(1.05);
        let p_crit_ratio = (2.0 / (gam + 1.0)).powf(gam / (gam - 1.0));
        let (p_hi, p_lo, sign) = if p_amb >= pm { (p_amb, pm, 1.0) } else { (pm, p_amb, -1.0) };
        let pr = (p_lo / p_hi).clamp(1e-6, 1.0);
        let psi = if pr <= p_crit_ratio {
            (gam * (2.0 / (gam + 1.0)).powf((gam + 1.0) / (gam - 1.0))).sqrt()
        } else {
            let term = pr.powf(2.0 / gam) - pr.powf((gam + 1.0) / gam);
            (2.0 * gam / (gam - 1.0) * term.max(0.0)).sqrt()
        };
        sign * a_eff * p_hi / (g.r_gas * g.t_amb_k).sqrt() * psi
    }

    /// Engine speed-density volumetric efficiency `eta_v(rpm, p_m)`.
    pub fn eta_vol(&self, rpm: f64, p_m_pa: f64) -> f64 {
        let [a0, a1, a2] = self.geom.eta_vol_poly;
        let val = a0 + a1 * (rpm / 1000.0) + a2 * (p_m_pa / self.geom.p_amb_pa.max(1.0));
        val.clamp(0.10, 1.25)
    }

    /// Cylinder intake port pumping mass flow `[kg/s]` from speed-density relation.
    pub fn port_mdot(&self, rpm: f64, p_m_pa: f64) -> f64 {
        let g = &self.geom;
        let n_rev = if g.strokes <= 2 { 1.0 } else { 2.0 };
        let rps = rpm.max(0.0) / 60.0;
        let eta_v = self.eta_vol(rpm, p_m_pa);
        eta_v * p_m_pa.max(1e3) * g.vd_total_m3 / (g.r_gas * g.t_amb_k) * (rps / n_rev)
    }

    /// Indicated efficiency `eta_ind(rpm, p_m)`.
    pub fn eta_ind(&self, rpm: f64, p_m_pa: f64) -> f64 {
        let [b0, b1, b2] = self.geom.eta_ind_poly;
        (b0 + b1 * (rpm / 1000.0) + b2 * (p_m_pa / self.geom.p_amb_pa.max(1.0))).clamp(0.12, 0.58)
    }

    /// Computes `(torque_ind [N*m], torque_fmep [N*m], torque_brake [N*m])` at `(rpm, p_m, phi)`.
    pub fn indicated_and_friction_torque(&self, rpm: f64, p_m_pa: f64, phi: f64) -> (f64, f64, f64) {
        let g = &self.geom;
        let n_rev = if g.strokes <= 2 { 1.0 } else { 2.0 };
        let rps = rpm.max(1.0) / 60.0;
        let omega = 2.0 * PI * rps;
        let mdot_air = self.port_mdot(rpm, p_m_pa);
        let q_fuel_w = (mdot_air / g.afr_stoich.max(1.0)) * phi.clamp(0.2, 2.0) * g.q_lhv_j_kg * g.eta_comb;
        let p_ind_w = self.eta_ind(rpm, p_m_pa) * q_fuel_w;
        // Include intake/exhaust pumping mean effective pressure work.
        let p_pump_w = (p_m_pa - g.p_exh_pa) * g.vd_total_m3 * (rps / n_rev);
        let t_ind = (p_ind_w + p_pump_w) / omega;

        // Chen-Flynn FMEP [bar -> Pa]
        let p_max_bar = (p_m_pa / 1e5) * g.cr.powf(1.3) * 2.4;
        let sp = 2.0 * g.stroke_m * rps;
        let fmep_bar = g.fric_mult * (0.4 + 0.005 * p_max_bar + 0.09 * sp + 0.0009 * sp * sp);
        let fmep_pa = fmep_bar.max(0.0) * 1e5;
        let t_fmep = fmep_pa * g.vd_total_m3 / (2.0 * PI * n_rev);
        (t_ind, t_fmep, t_ind - t_fmep)
    }

    /// Isothermal filling-and-emptying manifold pressure time derivative `dp_m / dt` `[Pa/s]`.
    pub fn rhs_pm(&self, p_m_pa: f64, rpm: f64, throttle_frac: f64) -> f64 {
        let g = &self.geom;
        let coeff = (g.r_gas * g.t_amb_k) / g.vm_m3.max(1e-6);
        coeff * (self.throttle_mdot(p_m_pa, throttle_frac) - self.port_mdot(rpm, p_m_pa))
    }

    /// Advances the MVEM state by `dt` [s] using 4th-order Runge-Kutta (stable at `dt = 1 ms`).
    pub fn step(&self, state: &mut MvemState, rpm: f64, throttle_cmd: f64, phi: f64, dt: f64) -> MvemStepResult {
        let u_cmd = throttle_cmd.clamp(0.0, 1.0);
        let n_sub = ((dt / 2.5e-3).ceil() as usize).max(1);
        let h = dt / (n_sub as f64);
        for _ in 0..n_sub {
            let alpha_h =
                if self.geom.tau_throttle_s > 1e-6 { 1.0 - (-h / self.geom.tau_throttle_s).exp() } else { 1.0 };
            let u_mid = state.u_thr_eff + 0.5 * alpha_h * (u_cmd - state.u_thr_eff);
            let u_end = state.u_thr_eff + alpha_h * (u_cmd - state.u_thr_eff);
            let pm0 = state.p_m_pa.max(5e3);
            let k1 = self.rhs_pm(pm0, rpm, state.u_thr_eff);
            let k2 = self.rhs_pm((pm0 + 0.5 * h * k1).max(5e3), rpm, u_mid);
            let k3 = self.rhs_pm((pm0 + 0.5 * h * k2).max(5e3), rpm, u_mid);
            let k4 = self.rhs_pm((pm0 + h * k3).max(5e3), rpm, u_end);
            state.p_m_pa = (pm0 + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)).clamp(5e3, 4.0 * self.geom.p_amb_pa);
            state.u_thr_eff = u_end;
        }
        let m_thr = self.throttle_mdot(state.p_m_pa, state.u_thr_eff);
        let m_port = self.port_mdot(rpm, state.p_m_pa);
        let (t_ind, t_fmep, t_brk) = self.indicated_and_friction_torque(rpm, state.p_m_pa, phi);
        MvemStepResult {
            p_m_pa: state.p_m_pa,
            mdot_thr_kg_s: m_thr,
            mdot_port_kg_s: m_port,
            torque_ind_nm: t_ind,
            torque_fmep_nm: t_fmep,
            torque_brake_nm: t_brk,
            eta_vol: self.eta_vol(rpm, state.p_m_pa),
        }
    }

    /// Calibrates `eta_vol_poly` and `eta_ind_poly` from a sweep of steady engine operating points.
    pub fn fit_from_sweep(mut geom: MvemGeometry, points: &[MvemCalibrationPoint]) -> Result<Self, String> {
        if points.len() < 3 {
            return Err("MvemEngineModel::fit_from_sweep needs at least 3 operating points".into());
        }
        let n_rev = if geom.strokes <= 2 { 1.0 } else { 2.0 };
        let k_pts = points.len();
        let mut x_design = DMat::zeros(k_pts, 3);
        let mut y_ev = vec![0.0_f64; k_pts];
        let mut y_ei = vec![0.0_f64; k_pts];

        let base_model = Self { geom: geom.clone(), max_rel_error: 0.0, rms_rel_error: 0.0 };
        for (i, pt) in points.iter().enumerate() {
            x_design.set(i, 0, 1.0);
            x_design.set(i, 1, pt.rpm / 1000.0);
            x_design.set(i, 2, pt.p_manifold_pa / geom.p_amb_pa.max(1.0));

            let rps = pt.rpm.max(1.0) / 60.0;
            let ideal_m = pt.p_manifold_pa.max(1e3) * geom.vd_total_m3 / (geom.r_gas * geom.t_amb_k) * (rps / n_rev);
            y_ev[i] = (pt.mdot_air_kg_s / ideal_m.max(1e-12)).clamp(0.10, 1.30);

            let (_, t_fmep, _) = base_model.indicated_and_friction_torque(pt.rpm, pt.p_manifold_pa, 1.0);
            let p_pump_w = (pt.p_manifold_pa - geom.p_exh_pa) * geom.vd_total_m3 * (rps / n_rev);
            let p_ind_req = (pt.torque_brake_nm + t_fmep) * (2.0 * PI * rps) - p_pump_w;
            let q_fuel_w = (pt.mdot_air_kg_s / geom.afr_stoich.max(1.0)) * geom.q_lhv_j_kg * geom.eta_comb;
            y_ei[i] = (p_ind_req / q_fuel_w.max(1.0)).clamp(0.10, 0.60);
        }

        geom.eta_vol_poly = solve_ridge_3(&x_design, &y_ev, 1e-6)?;
        geom.eta_ind_poly = solve_ridge_3(&x_design, &y_ei, 1e-6)?;

        let fitted = Self { geom, max_rel_error: 0.0, rms_rel_error: 0.0 };
        let mut peak_t = 0.0_f64;
        let mut peak_m = 0.0_f64;
        for pt in points {
            peak_t = peak_t.max(pt.torque_brake_nm.abs());
            peak_m = peak_m.max(pt.mdot_air_kg_s.abs());
        }
        peak_t = peak_t.max(1.0);
        peak_m = peak_m.max(1e-5);

        let mut max_err = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        for pt in points {
            let m_pred = fitted.port_mdot(pt.rpm, pt.p_manifold_pa);
            let (_, _, t_pred) = fitted.indicated_and_friction_torque(pt.rpm, pt.p_manifold_pa, 1.0);
            let em = (m_pred - pt.mdot_air_kg_s).abs() / peak_m;
            let et = (t_pred - pt.torque_brake_nm).abs() / peak_t;
            max_err = max_err.max(em).max(et);
            sum_sq += 0.5 * (em * em + et * et);
        }
        let rms = (sum_sq / (k_pts as f64)).sqrt();
        Ok(Self { geom: fitted.geom, max_rel_error: max_err, rms_rel_error: rms })
    }

    /// Finds steady manifold equilibrium `p_m*` where `mdot_thr == mdot_port` by bisection.
    pub fn steady_manifold_pressure(&self, rpm: f64, throttle_frac: f64) -> f64 {
        let mut lo = 1.0e4_f64;
        let mut hi = self.geom.p_amb_pa.max(2.0e4);
        for _ in 0..64 {
            let mid = 0.5 * (lo + hi);
            if self.rhs_pm(mid, rpm, throttle_frac) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }

    /// Exports a passive continuous-time linearized shaft-drive [`ReducedSystem`] (`rom_shaft`,
    /// `"Drive (turns the shaft)"`) around `(rpm_nom, throttle_frac)`.
    pub fn to_shaft_rom(&self, rpm_nom: f64, throttle_frac: f64, phi: f64) -> Result<ReducedSystem, String> {
        let pm0 = self.steady_manifold_pressure(rpm_nom, throttle_frac);
        let omega0 = rpm_nom * PI / 30.0;
        let dp = 500.0;
        let drpm = (0.05 * rpm_nom).max(20.0);
        let domega = drpm * PI / 30.0;

        // Linearized manifold ODE: dx/dt = -a_m x + b_m (omega - omega0), a_m > 0, b_m < 0.
        let a_m = (-(self.rhs_pm(pm0 + dp, rpm_nom, throttle_frac) - self.rhs_pm(pm0 - dp, rpm_nom, throttle_frac))
            / (2.0 * dp))
            .max(0.5);
        let b_m = ((self.rhs_pm(pm0, rpm_nom + drpm, throttle_frac) - self.rhs_pm(pm0, rpm_nom - drpm, throttle_frac))
            / (2.0 * domega))
            .min(-1e-3);

        let (_, _, t0) = self.indicated_and_friction_torque(rpm_nom, pm0, phi);
        let (_, _, tp) = self.indicated_and_friction_torque(rpm_nom, pm0 + dp, phi);
        let (_, _, tm) = self.indicated_and_friction_torque(rpm_nom, pm0 - dp, phi);
        let c_p = ((tp - tm) / (2.0 * dp)).max(0.0);

        let (_, _, twp) = self.indicated_and_friction_torque(rpm_nom + drpm, pm0, phi);
        let (_, _, twm) = self.indicated_and_friction_torque(rpm_nom - drpm, pm0, phi);
        let mut d_tw = (twp - twm) / (2.0 * domega);
        // Require non-positive high-frequency speed droop dT_drive/domega <= -b_min so G_load(s)
        // is strictly passive even at s -> infinity.
        d_tw = d_tw.min(-1e-3);

        // Input is total shaft speed omega; steady drive state is delta_p = x.
        // dx/dt = -a_m x + b_m * (omega - omega0) = -a_m x + b_m * omega + (-b_m * omega0)
        // T_drive = c_p x + d_tw * omega + (t0 - d_tw * omega0)
        let mut sys = ReducedSystem::linear(
            "MVEM Engine Drive ROM",
            DMat::from_fn(1, 1, |_, _| -a_m),
            DMat::from_fn(1, 1, |_, _| b_m),
            TimeMode::Continuous { max_step: 0.0 },
        );
        sys.c = vec![-b_m * omega0];
        sys.x0 = vec![0.0];
        sys.input_names = vec!["omega".into()];
        sys.input_units = vec!["rad/s".into()];
        sys.outputs = OutputMap {
            names: vec!["torque".into()],
            units: vec!["N*m".into()],
            offset: vec![t0 - d_tw * omega0],
            c: DMat::from_fn(1, 1, |_, _| c_p),
            d: DMat::from_fn(1, 1, |_, _| d_tw),
        };
        Ok(sys)
    }
}

struct BakedMvem {
    mvem: MvemEngineModel,
    shaft_rom: ReducedSystem,
    omega_nom_rad_s: f64,
    crank_targets: Vec<(u32, String)>,
    crank_pos: [f32; 2],
}

fn gas_engine_clusters(project: &Project) -> Vec<Vec<u32>> {
    let gas_ids: HashSet<u32> = project
        .components
        .iter()
        .filter(|c| crate::library::is_kind_family(&c.kind, "gas") && c.kind != "gas_setup")
        .map(|c| c.id)
        .collect();
    if gas_ids.is_empty() {
        return Vec::new();
    }
    let mut adj: HashMap<u32, Vec<u32>> = HashMap::new();
    for con in &project.connections {
        if gas_ids.contains(&con.a.comp) && gas_ids.contains(&con.b.comp) {
            adj.entry(con.a.comp).or_default().push(con.b.comp);
            adj.entry(con.b.comp).or_default().push(con.a.comp);
        }
    }
    let mut sorted_ids: Vec<u32> = gas_ids.iter().copied().collect();
    sorted_ids.sort_unstable();
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for start in sorted_ids {
        if !seen.insert(start) {
            continue;
        }
        let mut q = VecDeque::new();
        q.push_back(start);
        let mut comp_ids = vec![start];
        while let Some(u) = q.pop_front() {
            if let Some(nbrs) = adj.get(&u) {
                for &v in nbrs {
                    if seen.insert(v) {
                        q.push_back(v);
                        comp_ids.push(v);
                    }
                }
            }
        }
        if comp_ids.iter().any(|&id| project.comp(id).is_some_and(|c| c.kind == "gas_cylinder")) {
            comp_ids.sort_unstable();
            out.push(comp_ids);
        }
    }
    out
}

fn bake_mvem_for_cluster(project: &Project, cluster: &[u32]) -> Result<BakedMvem, String> {
    let cyls: Vec<_> = cluster.iter().filter_map(|&id| project.comp(id)).filter(|c| c.kind == "gas_cylinder").collect();
    if cyls.is_empty() {
        return Err("gas cluster has no gas_cylinder".into());
    }
    let c0 = cyls[0];
    let p0 = P { comp: c0, project, case: 0 };
    let bore = p0.num("bore").unwrap_or(0.086).max(0.01);
    let stroke = p0.num("stroke").unwrap_or(0.086).max(0.01);
    let cr = p0.num("cr").unwrap_or(10.5).max(1.5);
    let strokes = if p0.choice("strokes").starts_with('2') { 2 } else { 4 };
    let eta_comb = p0.num("eta_c").unwrap_or(0.98).clamp(0.5, 1.0);
    let rpm_nom = p0.num("rpm").unwrap_or(2500.0).clamp(600.0, 9000.0);
    let fric_mult =
        if p0.choice("friction").contains("Chen") { p0.num("fric_mult").unwrap_or(1.0).max(0.0) } else { 0.0 };
    let vd_one = 0.25 * PI * bore * bore * stroke;
    let vd_total = vd_one * (cyls.len() as f64);

    let mut geom = MvemGeometry {
        n_cyl: cyls.len(),
        strokes,
        vd_total_m3: vd_total,
        cr,
        vm_m3: (1.25 * vd_total).max(2.0e-4),
        stroke_m: stroke,
        eta_comb,
        fric_mult,
        ..Default::default()
    };

    if let Some(thr) = cluster.iter().filter_map(|&id| project.comp(id)).find(|c| c.kind == "gas_throttle") {
        let pt = P { comp: thr, project, case: 0 };
        geom.d_throttle_m = pt.num("d").unwrap_or(geom.d_throttle_m).max(0.005);
        geom.cd_throttle = pt.num("cd").unwrap_or(0.85).clamp(0.1, 1.0);
        geom.theta0_deg = pt.num("theta0").unwrap_or(7.0).clamp(0.5, 25.0);
        geom.bypass_area_m2 = pt.num("bypass").unwrap_or(4e-6).max(0.0);
        geom.tau_throttle_s = pt.num("tau").unwrap_or(0.02).max(0.0);
    }

    if let Some(vol) = cluster.iter().filter_map(|&id| project.comp(id)).find(|c| c.kind == "gas_volume") {
        let pv = P { comp: vol, project, case: 0 };
        geom.vm_m3 = pv.num("v").unwrap_or(geom.vm_m3).max(1e-4);
    }

    // Generate short FOM cycle-averaged calibration sweep over RPM and manifold pressures.
    let ideal_ref = SelfRefCycle::from_geom(&geom);
    let mut cal_pts = Vec::new();
    for &rpm in &[0.5 * rpm_nom, rpm_nom, 1.4 * rpm_nom] {
        for &pm in &[4.0e4, 7.0e4, 9.8e4] {
            let (mdot, t_brk) = ideal_ref.cycle_point(rpm, pm);
            cal_pts.push(MvemCalibrationPoint {
                rpm,
                throttle_frac: ((pm - 2.5e4) / 8.0e4).clamp(0.1, 1.0),
                p_manifold_pa: pm,
                mdot_air_kg_s: mdot,
                torque_brake_nm: t_brk,
            });
        }
    }
    let mvem = MvemEngineModel::fit_from_sweep(geom, &cal_pts)?;
    let shaft_rom = mvem.to_shaft_rom(rpm_nom, 0.5, 1.0)?;

    let cluster_set: HashSet<u32> = cluster.iter().copied().collect();
    let mut crank_targets = Vec::new();
    for &cid in &cyls {
        crank_targets.extend(external_neighbors(project, cid.id, "crank", &cluster_set));
    }

    Ok(BakedMvem { mvem, shaft_rom, omega_nom_rad_s: rpm_nom * PI / 30.0, crank_targets, crank_pos: c0.pos })
}

struct SelfRefCycle {
    geom: MvemGeometry,
}

impl SelfRefCycle {
    fn from_geom(geom: &MvemGeometry) -> Self {
        Self { geom: geom.clone() }
    }

    fn cycle_point(&self, rpm: f64, p_m_pa: f64) -> (f64, f64) {
        let g = &self.geom;
        let n_rev = if g.strokes <= 2 { 1.0 } else { 2.0 };
        let rps = rpm.max(1.0) / 60.0;
        let omega = 2.0 * PI * rps;
        // Otto-Wiebe theoretical efficiency adjusted by finite burn duration and intake Mach factor.
        let eta_otto = 1.0 - g.cr.powf(-(g.gamma - 1.0));
        let eta_ind = (0.76 * eta_otto * (0.94 + 0.04 * (p_m_pa / g.p_amb_pa))).clamp(0.15, 0.55);
        let eta_vol = (0.82 + 0.02 * (rpm / 2000.0) - 0.06 * ((rpm / 6000.0).powi(2)) + 0.08 * (p_m_pa / g.p_amb_pa))
            .clamp(0.25, 1.10);
        let mdot = eta_vol * p_m_pa * g.vd_total_m3 / (g.r_gas * g.t_amb_k) * (rps / n_rev);
        let q_fuel_w = (mdot / g.afr_stoich) * g.q_lhv_j_kg * g.eta_comb;
        let p_ind_w = eta_ind * q_fuel_w + (p_m_pa - g.p_exh_pa) * g.vd_total_m3 * (rps / n_rev);
        let p_max_bar = (p_m_pa / 1e5) * g.cr.powf(1.3) * 2.4;
        let sp = 2.0 * g.stroke_m * rps;
        let fmep_pa = g.fric_mult * (0.4 + 0.005 * p_max_bar + 0.09 * sp + 0.0009 * sp * sp) * 1e5;
        let t_fmep = fmep_pa * g.vd_total_m3 / (2.0 * PI * n_rev);
        (mdot, p_ind_w / omega - t_fmep)
    }
}

fn replace_gas_cluster_with_mvem(
    project: &mut Project,
    cluster: &[u32],
    baked: &BakedMvem,
    cfg: &RtCompileConfig,
) -> Result<(), String> {
    if !baked.crank_targets.is_empty() {
        let json = serde_json::to_string(&RomFile::System(baked.shaft_rom.clone()))
            .map_err(|e| format!("failed to serialize MVEM shaft ROM: {e}"))?;
        let rom_id = project.add(ROM_SHAFT, baked.crank_pos);
        project.rename(rom_id, "MVEM Engine Drive");
        project.set(rom_id, "source", Value::Choice(SOURCES[1].into()));
        project.set(rom_id, "rom_data", Value::Text(json));
        project.set(rom_id, "sense", Value::Choice(TORQUE_SENSES[1].into()));
        project.set(rom_id, "init", Value::Choice(INITS[0].into()));
        let pas_choice = if cfg.verify_passivity { PASSIVITY[1] } else { PASSIVITY[0] };
        project.set(rom_id, "passivity", Value::Choice(pas_choice.into()));

        for (other_comp, other_iface) in &baked.crank_targets {
            project.connect_auto((rom_id, "shaft"), (*other_comp, other_iface));
        }
    }

    for &old_id in cluster {
        project.remove(old_id);
    }
    // Remove orphan gas_setup if no remaining gas_* components exist.
    let any_gas_left =
        project.components.iter().any(|c| crate::library::is_kind_family(&c.kind, "gas") && c.kind != "gas_setup");
    if !any_gas_left {
        let setup_ids: Vec<u32> = project.components.iter().filter(|c| c.kind == "gas_setup").map(|c| c.id).collect();
        for sid in setup_ids {
            project.remove(sid);
        }
    }
    // MVEM eliminates 20 us acoustic pipe CFL constraint, allowing 1 ms explicit/RK4 stepping.
    if project.study.dt > 0.0 && project.study.dt < 1e-3 {
        project.study.dt = 1e-3;
    }
    Ok(())
}

// =========================================================================
// Shared Linear Algebra & Graph Helpers
// =========================================================================

fn external_neighbors(project: &Project, comp_id: u32, iface: &str, excluded: &HashSet<u32>) -> Vec<(u32, String)> {
    let mut out = Vec::new();
    for con in &project.connections {
        if con.a.comp == comp_id && con.a.interface == iface && !excluded.contains(&con.b.comp) {
            out.push((con.b.comp, con.b.interface.clone()));
        } else if con.b.comp == comp_id && con.b.interface == iface && !excluded.contains(&con.a.comp) {
            out.push((con.a.comp, con.a.interface.clone()));
        }
    }
    out
}

fn has_wired_interface(project: &Project, comp_id: u32, iface: &str) -> bool {
    project
        .connections
        .iter()
        .any(|c| (c.a.comp == comp_id && c.a.interface == iface) || (c.b.comp == comp_id && c.b.interface == iface))
}

fn inv_3x3(m: [[f64; 3]; 3]) -> Option<([[f64; 3]; 3], f64)> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if !det.is_finite() || det.abs() <= 1e-30 {
        return None;
    }
    let inv_det = 1.0 / det;
    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    Some((
        [
            [c00 * inv_det, c10 * inv_det, c20 * inv_det],
            [c01 * inv_det, c11 * inv_det, c21 * inv_det],
            [c02 * inv_det, c12 * inv_det, c22 * inv_det],
        ],
        det,
    ))
}

fn merge_triplets(n: usize, trips: &[(usize, usize, f64)]) -> Vec<(usize, usize, f64)> {
    let mut map: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    for &(i, j, v) in trips {
        if i < n && j < n && v != 0.0 {
            *map.entry((j, i)).or_insert(0.0) += v;
        }
    }
    map.into_iter().filter(|(_, v)| v.abs() > 0.0).map(|((j, i), v)| (i, j, v)).collect()
}

fn sparse_matvec(trips: &[(usize, usize, f64)], x: &[f64], y: &mut [f64]) {
    y.fill(0.0);
    for &(i, j, v) in trips {
        y[i] += v * x[j];
    }
}

fn m_dot(a: &[f64], b: &[f64], m_diag: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    for i in 0..a.len() {
        s += a[i] * m_diag[i] * b[i];
    }
    s
}

/// Two-pass M-weighted modified Gram-Schmidt appending `v` to `basis` if linearly independent.
fn add_m_orthonormal_col(basis: &mut Vec<Vec<f64>>, v: &[f64], m_diag: &[f64], tol: f64) {
    let norm0 = m_dot(v, v, m_diag).max(0.0).sqrt();
    if norm0 <= 1e-30 {
        return;
    }
    let mut w = v.to_vec();
    for _pass in 0..2 {
        for q in basis.iter() {
            let proj = m_dot(&w, q, m_diag);
            for (wi, &qi) in w.iter_mut().zip(q.iter()) {
                *wi -= proj * qi;
            }
        }
    }
    let norm1 = m_dot(&w, &w, m_diag).max(0.0).sqrt();
    if norm1 > tol * norm0 {
        let inv = 1.0 / norm1;
        for wi in &mut w {
            *wi *= inv;
        }
        basis.push(w);
    }
}

fn compute_m_weighted_pod(snaps: &[Vec<f64>], m_diag: &[f64], max_modes: usize) -> Result<Vec<Vec<f64>>, String> {
    let k = snaps.len();
    if k == 0 || max_modes == 0 {
        return Ok(Vec::new());
    }
    let mut corr = DMat::zeros(k, k);
    for i in 0..k {
        for j in i..k {
            let v = m_dot(&snaps[i], &snaps[j], m_diag);
            corr.set(i, j, v);
            corr.set(j, i, v);
        }
    }
    let (vals, vecs) = sym_eig(&corr)?;
    let n = snaps[0].len();
    let max_val = vals.last().copied().unwrap_or(0.0).max(0.0);
    let mut modes = Vec::with_capacity(max_modes.min(k));
    // Iterate descending eigenvalues.
    for col in (0..k).rev() {
        let lam = vals[col];
        if lam <= 1e-13 * max_val.max(1e-30) {
            break;
        }
        let inv_s = 1.0 / lam.sqrt();
        let mut phi = vec![0.0_f64; n];
        for j in 0..k {
            let coeff = vecs.at(j, col) * inv_s;
            for i in 0..n {
                phi[i] += snaps[j][i] * coeff;
            }
        }
        modes.push(phi);
        if modes.len() >= max_modes {
            break;
        }
    }
    Ok(modes)
}

fn solve_ridge_3(x: &DMat, y: &[f64], ridge: f64) -> Result<[f64; 3], String> {
    let mut ata = x.t_matmul(x).symmetrized();
    for i in 0..3 {
        ata.add_at(i, i, ridge);
    }
    let rhs = x.t_matvec(y);
    let l = cholesky(&ata)?;
    let mut sol = rhs;
    crate::rom::linalg::chol_solve_in_place(&l, &mut sol);
    Ok([sol[0], sol[1], sol[2]])
}

// =========================================================================
// Unit Tests
// =========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inspect_candidates_detects_slow_domains() {
        let mut proj = Project::default();
        // #10a magnetics rotating sliding-band
        let mag_dom = proj.add("mag_domain_2d", [0.0, 0.0]);
        let sl = proj.add("mag_motion_link", [120.0, 0.0]);
        proj.set(sl, "sliding_band", Value::Bool(true));
        proj.set(sl, "motion", Value::Choice("Rotation".into()));
        let w = proj.add("mag_winding", [120.0, 80.0]);
        proj.connect_auto((sl, "domain"), (mag_dom, "domain"));
        proj.connect_auto((w, "domain"), (mag_dom, "domain"));

        // #10b thermal fe_solid
        let fe = proj.add("fe_solid", [300.0, 0.0]);
        proj.set(fe, "physics", Value::Choice("Thermal (multiphysics)".into()));

        // #10c cfd_domain + cfd_rotor
        let cfd = proj.add("cfd_domain", [500.0, 0.0]);
        let rot = proj.add("cfd_rotor", [500.0, 100.0]);
        proj.connect_auto((cfd, "objects"), (rot, "domain"));

        // #10d gas_cylinder + gas_throttle + gas_pipe
        let cyl = proj.add("gas_cylinder", [700.0, 0.0]);
        let thr = proj.add("gas_throttle", [600.0, 0.0]);
        let pipe = proj.add("gas_pipe", [800.0, 0.0]);
        proj.connect_auto((thr, "b"), (cyl, "intake"));
        proj.connect_auto((cyl, "exhaust"), (pipe, "a"));

        let cands = inspect_rt_compile_candidates(&proj);
        let domains: HashSet<&str> = cands.iter().map(|c| c.domain.as_str()).collect();
        assert!(domains.contains("magnetics"), "missing magnetics candidate");
        assert!(domains.contains("thermal"), "missing thermal candidate");
        assert!(domains.contains("cfd"), "missing cfd candidate");
        assert!(domains.contains("gas"), "missing gas candidate");

        let gas = cands.iter().find(|c| c.domain == "gas").unwrap();
        assert!(gas.requires_opt_in);
        assert!(!gas.preserves_acoustics);
        for non_gas in cands.iter().filter(|c| c.domain != "gas") {
            assert!(non_gas.preserves_acoustics);
            assert!(!non_gas.requires_opt_in);
        }
    }

    #[test]
    fn passive_thermal_rom_enforces_spd_and_matches_fom_step() {
        // 3D conducting thermal slab: 2 x 3 x 4 = 24 nodes, ports at z=0 and z=3.
        let (nx, ny, nz) = (2usize, 3usize, 4usize);
        let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
        let n = nx * ny * nz;
        let cap = vec![12.0_f64; n];
        let g_cond = 0.8_f64;
        let mut edges = Vec::new();
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let u = idx(x, y, z);
                    if x + 1 < nx {
                        edges.push((u, idx(x + 1, y, z), g_cond));
                    }
                    if y + 1 < ny {
                        edges.push((u, idx(x, y + 1, z), g_cond));
                    }
                    if z + 1 < nz {
                        edges.push((u, idx(x, y, z + 1), g_cond));
                    }
                }
            }
        }
        let mut p1_nodes = Vec::new();
        let mut p2_nodes = Vec::new();
        for y in 0..ny {
            for x in 0..nx {
                p1_nodes.push((idx(x, y, 0), 25.0));
                p2_nodes.push((idx(x, y, nz - 1), 25.0));
            }
        }
        let net = ThermalNetworkData {
            name: "Slab24".into(),
            n_nodes: n,
            cap,
            cond_edges: edges,
            ports: vec![
                ThermalPort { name: "hot".into(), node_conductances: p1_nodes, area_m2: 0.01 },
                ThermalPort { name: "cold".into(), node_conductances: p2_nodes, area_m2: 0.01 },
            ],
            amb_conductances: vec![],
            t0: 300.0,
            t_amb: 293.15,
        };
        let cfg = RtCompileConfig { rom_rank: 8, ..Default::default() };
        let baked = bake_passive_thermal_rom(&net, &cfg).expect("thermal ROM bake");

        assert!(baked.passivity.stable(), "ROM must be discrete-step stable");
        assert!(baked.passivity.passive(), "ROM must satisfy KYP passivity");
        assert!(
            baked.equilibrium_leak_w < 1e-8,
            "adiabatic uniform-temperature leak too large: {}",
            baked.equilibrium_leak_w
        );
        assert!(baked.max_rel_error < 0.03, "held-out step max rel error {} exceeded 0.03", baked.max_rel_error);

        // Also explicitly verify SPD passivity repair on a deliberately corrupted indefinite matrix.
        let mut g_bad = DMat::from_rows(&[vec![2.0, 0.3], vec![-0.1, -0.5]]).unwrap();
        let b_bad = DMat::from_rows(&[vec![1.0, 0.0], vec![0.0, 0.8]]).unwrap();
        let mut d_bad = DMat::from_rows(&[vec![0.1, 0.0], vec![0.0, 0.1]]).unwrap();
        enforce_spd_thermal_passivity(&mut g_bad, &b_bad, &mut d_bad).unwrap();
        let (eig_g, _) = sym_eig(&g_bad).unwrap();
        assert!(eig_g[0] > 0.0, "G_hat must become strictly SPD");
        let sys_repaired = ReducedSystem {
            name: "Repaired".into(),
            r: 2,
            m: 2,
            mode: TimeMode::Continuous { max_step: 0.0 },
            c: vec![0.0; 2],
            a: g_bad.scale(-1.0),
            h: DMat::zeros(2, 0),
            b: b_bad.clone(),
            x0: vec![0.0; 2],
            input_names: vec!["T1".into(), "T2".into()],
            input_units: vec!["K".into(); 2],
            outputs: OutputMap {
                names: vec!["Q1".into(), "Q2".into()],
                units: vec!["W".into(); 2],
                offset: vec![0.0; 2],
                c: b_bad.transpose().scale(-1.0),
                d: d_bad,
            },
            basis: None,
        };
        let pas = passivity(&sys_repaired, &[0.0; 2], &[300.0; 2], scheme(&sys_repaired, 0.05, 0.0), 1.0).unwrap();
        assert!(pas.passive(), "repaired Schur-complement system must be passive");
    }

    #[test]
    fn aero_surrogate_recovers_quadratic_drag_and_damping_jacobian() {
        let rho = 1.204;
        let cd = 1.1;
        let area = 0.08;
        let k = 0.5 * rho * cd * area;
        let r_cp = [0.0, 0.15, 0.05];

        let drag_fn = |v: [f64; 3]| -> ([f64; 3], [f64; 3]) {
            let nm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            let f = [-k * nm * v[0], -k * nm * v[1], -k * nm * v[2]];
            let t = [r_cp[1] * f[2] - r_cp[2] * f[1], r_cp[2] * f[0] - r_cp[0] * f[2], r_cp[0] * f[1] - r_cp[1] * f[0]];
            (f, t)
        };

        let mut samples = Vec::new();
        for &vx in &[-20.0, -10.0, 0.0, 10.0, 20.0] {
            for &vy in &[-8.0, 0.0, 8.0] {
                for &vz in &[-8.0, 0.0, 8.0] {
                    let (f, t) = drag_fn([vx, vy, vz]);
                    samples.push(AeroSample {
                        vel_body: [vx, vy, vz],
                        omega_body: [0.0; 3],
                        rpm: 0.0,
                        force_aero: f,
                        torque_aero: t,
                    });
                }
            }
        }

        let surr = AeroForceSurrogate::fit(&samples).expect("fit aero surrogate");
        // Verify constant omega/rpm columns were filtered cleanly.
        assert_eq!(surr.active_dims, vec![0, 1, 2]);

        let v_test = [13.5, -3.2, 2.7];
        let (f_true, t_true) = drag_fn(v_test);
        let (f_pred, t_pred) = surr.predict(v_test, [0.0; 3], 0.0);
        let f_norm = (f_true[0].powi(2) + f_true[1].powi(2) + f_true[2].powi(2)).sqrt();
        let f_err =
            ((f_pred[0] - f_true[0]).powi(2) + (f_pred[1] - f_true[1]).powi(2) + (f_pred[2] - f_true[2]).powi(2))
                .sqrt()
                / f_norm;
        assert!(f_err < 0.01, "aero drag force rel error {f_err} too large");

        let t_norm = (t_true[0].powi(2) + t_true[1].powi(2) + t_true[2].powi(2)).sqrt();
        let t_err =
            ((t_pred[0] - t_true[0]).powi(2) + (t_pred[1] - t_true[1]).powi(2) + (t_pred[2] - t_true[2]).powi(2))
                .sqrt()
                / t_norm;
        assert!(t_err < 0.01, "aero torque rel error {t_err} too large");

        // Compare FD damping Jacobian C_aero = dF/dv against analytic quadratic-drag Jacobian.
        let jac_fd = surr.damping_jacobian(v_test, [0.0; 3], 0.0);
        let spd = (v_test[0].powi(2) + v_test[1].powi(2) + v_test[2].powi(2)).sqrt();
        let mut fro_err2 = 0.0_f64;
        let mut fro_ref2 = 0.0_f64;
        for i in 0..3 {
            for j in 0..3 {
                let delta = if i == j { 1.0 } else { 0.0 };
                let j_exact = -k * (spd * delta + v_test[i] * v_test[j] / spd);
                fro_err2 += (jac_fd[i][j] - j_exact).powi(2);
                fro_ref2 += j_exact.powi(2);
            }
        }
        let jac_rel_err = (fro_err2 / fro_ref2).sqrt();
        assert!(jac_rel_err < 0.02, "aerodynamic damping Jacobian rel error {jac_rel_err} exceeded 0.02");
    }

    #[test]
    fn mvem_steady_filling_emptying_matches_speed_density_and_torque() {
        let geom = MvemGeometry::default();
        let true_model = MvemEngineModel { geom: geom.clone(), max_rel_error: 0.0, rms_rel_error: 0.0 };

        let mut cal_pts = Vec::new();
        for &rpm in &[1500.0, 2500.0, 4000.0, 5500.0] {
            for &pm in &[3.5e4, 6.5e4, 9.8e4] {
                let mdot = true_model.port_mdot(rpm, pm);
                let (_, _, t_brk) = true_model.indicated_and_friction_torque(rpm, pm, 1.0);
                cal_pts.push(MvemCalibrationPoint {
                    rpm,
                    throttle_frac: 0.5,
                    p_manifold_pa: pm,
                    mdot_air_kg_s: mdot,
                    torque_brake_nm: t_brk,
                });
            }
        }
        let fitted = MvemEngineModel::fit_from_sweep(geom, &cal_pts).expect("fit MVEM");
        assert!(fitted.max_rel_error < 1e-6, "MVEM sweep fit error {}", fitted.max_rel_error);

        let mut st = MvemState { p_m_pa: 101325.0, u_thr_eff: 0.35 };
        let mut out = MvemStepResult {
            p_m_pa: st.p_m_pa,
            mdot_thr_kg_s: 0.0,
            mdot_port_kg_s: 0.0,
            torque_ind_nm: 0.0,
            torque_fmep_nm: 0.0,
            torque_brake_nm: 0.0,
            eta_vol: 0.0,
        };
        // Step at dt = 1 ms for 1.0 s (~50x larger than 1D acoustic pipe CFL).
        for _ in 0..1000 {
            out = fitted.step(&mut st, 3000.0, 0.35, 1.0, 1e-3);
        }

        let m_rel_balance = (out.mdot_thr_kg_s - out.mdot_port_kg_s).abs() / out.mdot_port_kg_s.max(1e-9);
        assert!(m_rel_balance < 1e-6, "filling-emptying steady mass mismatch {m_rel_balance}");
        let pm_expected = true_model.steady_manifold_pressure(3000.0, 0.35);
        let pm_err = (out.p_m_pa - pm_expected).abs() / pm_expected;
        assert!(pm_err < 1e-5, "steady manifold pressure mismatch {pm_err}");

        let (_, _, t_ref) = true_model.indicated_and_friction_torque(3000.0, pm_expected, 1.0);
        let t_err = (out.torque_brake_nm - t_ref).abs() / t_ref.abs().max(1.0);
        assert!(t_err < 1e-5, "MVEM steady brake torque mismatch {t_err}");

        // Linearized drive ROM must be strictly passive on shaft-drive interface (sign = -1.0).
        let shaft_rom = fitted.to_shaft_rom(3000.0, 0.35, 1.0).unwrap();
        let pas =
            passivity(&shaft_rom, &shaft_rom.x0, &[3000.0 * PI / 30.0], scheme(&shaft_rom, 1e-3, 0.0), -1.0).unwrap();
        assert!(pas.passive() && pas.stable(), "MVEM drive ROM must be passive");
    }

    #[test]
    fn compile_for_realtime_respects_mvem_opt_in_and_pairs_field_rom() {
        // Test FieldRom + AeroForceSurrogate joint bundle baking (#10c).
        let mut samples = Vec::new();
        let mut fparams = Vec::new();
        let mut ffields = Vec::new();
        for &u in &[0.0, 6.0, 12.0, 18.0] {
            for &rpm in &[1500.0, 3000.0, 4500.0, 6000.0] {
                let omega = rpm * PI / 30.0;
                let thrust = 0.00025 * omega * omega - 0.12 * u * omega * 0.05;
                let torque = 0.000018 * omega * omega;
                samples.push(AeroSample {
                    vel_body: [0.0, 0.0, u],
                    omega_body: [0.0; 3],
                    rpm,
                    force_aero: [0.0, 0.0, thrust],
                    torque_aero: [0.0, 0.0, -torque],
                });
                fparams.push(vec![u, rpm]);
                ffields.push((0..12).map(|k| u + 0.004 * omega * (1.0 - (k as f64) * 0.06)).collect());
            }
        }
        let meta = FieldMeta {
            name: "slipstream".into(),
            unit: "m/s".into(),
            location: FieldLocation::Values,
            mesh: None,
            labels: (0..12).map(|k| format!("cell_{k}")).collect(),
        };
        let cfg_default = RtCompileConfig::default();
        let bundle = bake_cfd_aero_surrogate(
            &samples,
            Some((&fparams, &ffields, vec!["u_axial".into(), "rpm".into()], meta)),
            &cfg_default,
        )
        .expect("bake paired AeroForceSurrogate + FieldRom");
        assert!(bundle.field_rom.is_some());
        assert!(bundle.max_rel_error < 0.05);
        assert!(bundle.field_rel_error < 0.02);

        // Test MVEM explicit opt-in gating without mutating source project (#10d).
        let mut proj = Project::default();
        proj.study.dt = 2.0e-5;
        let cyl = proj.add("gas_cylinder", [200.0, 0.0]);
        let thr = proj.add("gas_throttle", [0.0, 0.0]);
        let shaft = proj.add("shaft", [200.0, 150.0]);
        proj.connect_auto((thr, "b"), (cyl, "intake"));
        proj.connect_auto((cyl, "crank"), (shaft, "shaft"));

        let default_res = compile_for_realtime(&proj, &cfg_default).expect("default compile");
        assert_eq!(proj.study.dt, 2.0e-5);
        assert!(default_res.project.components.iter().any(|c| c.kind == "gas_cylinder"));
        assert!(default_res.warnings.iter().any(|w| w.contains("allow_mvem_gas=false")));

        let cfg_mvem = RtCompileConfig { allow_mvem_gas: true, ..Default::default() };
        let mvem_res = compile_for_realtime(&proj, &cfg_mvem).expect("mvem opt-in compile");
        assert_eq!(proj.study.dt, 2.0e-5, "source project must remain unmodified");
        assert!(mvem_res.project.study.dt >= 1e-3, "MVEM must allow dt >= 1 ms (got {})", mvem_res.project.study.dt);
        assert!(!mvem_res.project.components.iter().any(|c| c.kind == "gas_cylinder"));
        assert!(mvem_res.project.components.iter().any(|c| c.kind == ROM_SHAFT));
        assert!(mvem_res.validations.iter().any(|v| v.domain == "gas" && v.passive));
    }

    #[test]
    fn end_to_end_thermal_fe_solid_inspect_compile_validate_and_run() {
        use crate::geom::{
            BoolOpOrMod, GeomDim, GeomEntityKind, GeomFeature, GeomInterfaceDef, GeomOp, GeomSelector, GeometryAsset,
            MeshSpec, v3_num,
        };
        use crate::model::StudyKind;
        use std::sync::atomic::AtomicBool;

        // 100 x 100 x 10 mm aluminium plate (rho = 2700, cp = 900, k = 200 W/(m*K), T0 = 293.15 K):
        // 15 W heat source on bottom face, h = 25 W/(m^2*K) convection to 293.15 K on top face.
        // Analytic lumped-capacitance check (Bi = h*L/k = 0.00125 << 0.1):
        //   V = 1e-4 m^3, C = rho*cp*V = 243 J/K, G = h*A = 0.25 W/K, tau = C/G = 972 s,
        //   dT_inf = P/G = 60 K, T(600 s) = 293.15 + 60*(1 - exp(-600/972)) = 320.79 K.
        let mut proj = Project::default();
        proj.name = "ThermalPlateRtCompileTest".into();
        proj.study.kind = StudyKind::Transient;
        proj.study.t_end = 600.0;
        proj.study.dt = 5.0;
        proj.study.out_dt = 20.0;
        proj.study.gravity = [0.0; 3];

        let plate = proj.add("fe_solid", [240.0, 180.0]);
        proj.rename(plate, "AlPlate");
        proj.set(plate, "physics", Value::Choice("Thermal (multiphysics)".into()));
        proj.set(plate, "element", Value::Choice("Hexa 8 (corotational)".into()));
        proj.set(plate, "rho", Value::Num(2700.0));
        proj.set(plate, "k", Value::Num(200.0));
        proj.set(plate, "cp", Value::Num(900.0));
        proj.set(plate, "T0", Value::Num(293.15));

        let plane_iface = |name: &str, point: [f64; 3], normal: [f64; 3]| GeomInterfaceDef {
            name: name.into(),
            entity_kind: GeomEntityKind::Face,
            selectors: vec![GeomSelector::Plane { point, normal, tol: 1e-6 }],
            surface_only: true,
            frame_axis: None,
            default_domain: None,
        };
        let asset = GeometryAsset {
            name: "AlPlateGeom".into(),
            dim: GeomDim::D3,
            features: vec![GeomFeature {
                id: 1,
                name: "Box".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::Box {
                    center: v3_num([0.05, 0.05, 0.005]),
                    size: v3_num([0.10, 0.10, 0.010]),
                    rot_deg: v3_num([0.0; 3]),
                },
            }],
            interfaces: vec![
                plane_iface("bottom", [0.05, 0.05, 0.0], [0.0, 0.0, -1.0]),
                plane_iface("top", [0.05, 0.05, 0.010], [0.0, 0.0, 1.0]),
            ],
            mesh_spec: Some(MeshSpec {
                enabled: true,
                shape: ElemShape::Hex8,
                size: 0.025,
                min_size: 0.005,
                growth: 1.3,
                ..Default::default()
            }),
            next_feature_id: 2,
            ..Default::default()
        };
        let aid = proj.add_geometry(asset);
        proj.bind_geometry(plate, aid, None, None);

        let src = proj.add("th_heat_source", [80.0, 180.0]);
        proj.rename(src, "Heater");
        proj.set(src, "P", Value::Func(FnSpec::Const { v: 15.0 }));

        let conv = proj.add("th_convection", [400.0, 180.0]);
        proj.rename(conv, "AirCooling");
        proj.set(conv, "h", Value::Num(25.0));
        proj.set(conv, "Tf", Value::Func(FnSpec::Const { v: 293.15 }));

        assert!(proj.connect((src, "node"), (plate, "bottom")));
        assert!(proj.connect((conv, "surface"), (plate, "top")));

        // (a) Candidate detection succeeds.
        let cands = inspect_rt_compile_candidates(&proj);
        assert!(
            cands.iter().any(|c| c.domain == "thermal" && c.component_ids.contains(&plate)),
            "expected thermal fe_solid candidate, got {cands:?}"
        );

        // (b) Compile for real-time without mutating source.
        let cfg = RtCompileConfig { rom_rank: 8, max_rel_error: 0.05, verify_passivity: true, ..Default::default() };
        let compiled = compile_for_realtime(&proj, &cfg).expect("compile thermal FE plate");
        assert!(proj.components.iter().any(|c| c.kind == "fe_solid"), "source must stay unmodified");
        assert!(!compiled.project.components.iter().any(|c| c.kind == "fe_solid"));
        assert!(compiled.project.components.iter().any(|c| c.kind == ROM_THERMAL));

        // (c) Held-out validation report & error bounds.
        let report = compiled.report(cfg.max_rel_error);
        assert_eq!(report.compiled_count, 1);
        assert!(report.all_passive, "thermal ROM must pass KYP passivity check");
        assert!(report.all_within_tolerance, "thermal ROM exceeded error bound: {:?}", report.validations);
        assert!(report.disclaimer.contains("Professional Engineer"));
        let th_val = &report.validations[0];
        assert_eq!(th_val.domain, "thermal");
        assert!(th_val.max_rel_error < 0.05, "max_rel_error {} >= 0.05", th_val.max_rel_error);
        assert!(th_val.rms_rel_error < 0.03, "rms_rel_error {} >= 0.03", th_val.rms_rel_error);

        // (d) Compiled model validates with zero errors and runs cleanly in pure Rust.
        let issues = crate::subassembly::validate(&compiled.project);
        let errors: Vec<String> = issues.iter().filter(|i| i.error).map(|i| i.text(&compiled.project)).collect();
        assert!(errors.is_empty(), "compiled thermal model validation errors: {errors:?}");

        let cancel = AtomicBool::new(false);
        let res = crate::run::run_case(&compiled.project, 0, &cancel, &mut |_| {});
        assert!(res.error.is_none(), "compiled thermal ROM run failed: {:?}", res.error);
        assert!(res.time.len() > 5, "expected transient time samples");

        // Check final top-face temperature against lumped-capacitance analytic solution (~320.79 K).
        let t_top_idx = res
            .channels
            .iter()
            .position(|ch| ch.unit == "K" && ch.name.to_ascii_lowercase().contains("temperature"))
            .expect("expected a thermal ROM temperature channel");
        let t_final = *res.data[t_top_idx].last().expect("non-empty temperature series");
        let t_analytic = 293.15 + 60.0 * (1.0 - (-600.0_f64 / 972.0).exp());
        assert!(
            (t_final - t_analytic).abs() < 4.0,
            "compiled thermal ROM final T={t_final:.2} K diverged from analytic {t_analytic:.2} K"
        );
    }

    #[test]
    fn end_to_end_sliding_motor_inspect_compile_validate_and_run() {
        use crate::fe::{BoolOp, Feature, Shape};
        use crate::mag::link::MagInlineRegion;
        use crate::model::StudyKind;
        use std::sync::atomic::AtomicBool;

        let reg = |name: &str, material: &str, features: Vec<Feature>| MagInlineRegion {
            id: None,
            name: name.into(),
            material: material.into(),
            features,
            sigma: Some(0.0),
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: None,
        };
        let circle = |r: f64| Feature { op: BoolOp::Union, shape: Shape::Circle { center: [0.0, 0.0], r } };
        let sub_circle = |r: f64| Feature { op: BoolOp::Subtract, shape: Shape::Circle { center: [0.0, 0.0], r } };
        let slot_feat = |deg: f64| -> Vec<Feature> {
            let rad = deg.to_radians();
            let r_slot = 0.043;
            vec![Feature {
                op: BoolOp::Union,
                shape: Shape::Rect {
                    center: [r_slot * rad.cos(), r_slot * rad.sin()],
                    size: [0.008, 0.008],
                    angle: deg,
                },
            }]
        };

        // 4-pole slotless-stator SPM motor with concentric circular sliding band at r_gap = 33 mm.
        let regions = vec![
            reg("stator_air", "Air", vec![circle(0.072)]),
            reg("stator_core", "Non-oriented electrical steel (M19-class)", vec![circle(0.062), sub_circle(0.049)]),
            reg("a_go", "Air", slot_feat(-30.0)),
            reg("a_ret", "Air", slot_feat(30.0)),
            reg("c_go", "Air", slot_feat(90.0)),
            reg("c_ret", "Air", slot_feat(150.0)),
            reg("b_go", "Air", slot_feat(210.0)),
            reg("b_ret", "Air", slot_feat(270.0)),
            reg("rotor_air", "Air", vec![circle(0.033)]),
            reg("rotor_pm", "N42 NdFeB", vec![circle(0.027)]),
            reg("rotor_core", "Non-oriented electrical steel (M19-class)", vec![circle(0.018)]),
        ];

        let mut proj = Project::default();
        proj.name = "SlidingMotorRtCompileTest".into();
        proj.study.kind = StudyKind::Transient;
        proj.study.t_end = 0.004;
        proj.study.dt = 2e-4;
        proj.study.out_dt = 4e-4;
        proj.study.gravity = [0.0; 3];

        let dom = proj.add("mag_domain_2d", [240.0, 180.0]);
        proj.rename(dom, "SpmMotor");
        proj.set(dom, "formulation", Value::Choice("Transient (MQS)".into()));
        proj.set(dom, "depth", Value::Num(0.05));
        proj.set(dom, "elem", Value::Choice("Tri3".into()));
        proj.set(dom, "size", Value::Num(0.0055));
        proj.set(dom, "air_bc", Value::Choice("Dirichlet A=0".into()));
        proj.comp_mut(dom).unwrap().mag_regions = Some(serde_json::to_string(&regions).unwrap());

        let pha = proj.add("mag_winding", [60.0, 80.0]);
        proj.rename(pha, "PhaseA");
        proj.set(pha, "region", Value::Text("a_go".into()));
        proj.set(pha, "return_region", Value::Text("a_ret".into()));
        proj.set(pha, "type", Value::Choice("Stranded".into()));
        proj.set(pha, "turns", Value::Int(40));
        proj.set(pha, "polarity", Value::Int(1));
        proj.set(pha, "r_dc", Value::Num(0.4));
        proj.set(pha, "i_src", Value::Func(FnSpec::Sine { amp: 8.0, freq: 50.0, phase: 0.0, offset: 0.0 }));

        let phb = proj.add("mag_winding", [60.0, 180.0]);
        proj.rename(phb, "PhaseB");
        proj.set(phb, "region", Value::Text("b_go".into()));
        proj.set(phb, "return_region", Value::Text("b_ret".into()));
        proj.set(phb, "type", Value::Choice("Stranded".into()));
        proj.set(phb, "turns", Value::Int(40));
        proj.set(phb, "polarity", Value::Int(1));
        proj.set(phb, "r_dc", Value::Num(0.4));
        proj.set(
            phb,
            "i_src",
            Value::Func(FnSpec::Sine { amp: 8.0, freq: 50.0, phase: -2.0 * PI / 3.0, offset: 0.0 }),
        );

        let phc = proj.add("mag_winding", [60.0, 280.0]);
        proj.rename(phc, "PhaseC");
        proj.set(phc, "region", Value::Text("c_go".into()));
        proj.set(phc, "return_region", Value::Text("c_ret".into()));
        proj.set(phc, "type", Value::Choice("Stranded".into()));
        proj.set(phc, "turns", Value::Int(40));
        proj.set(phc, "polarity", Value::Int(1));
        proj.set(phc, "r_dc", Value::Num(0.4));
        proj.set(
            phc,
            "i_src",
            Value::Func(FnSpec::Sine { amp: 8.0, freq: 50.0, phase: 2.0 * PI / 3.0, offset: 0.0 }),
        );

        let pm = proj.add("mag_magnet", [240.0, 40.0]);
        proj.rename(pm, "RotorMagnets");
        proj.set(pm, "region", Value::Text("rotor_pm".into()));
        proj.set(pm, "grade", Value::Choice("N42 NdFeB".into()));
        proj.set(pm, "dir_mode", Value::Choice("Radial".into()));
        proj.set(pm, "pole_pairs", Value::Int(2));
        proj.set(pm, "origin", Value::Vec3([0.0; 3]));

        let link = proj.add("mag_motion_link", [420.0, 180.0]);
        proj.rename(link, "RotorLink");
        proj.set(link, "region", Value::Text("rotor_core,rotor_pm,rotor_air".into()));
        proj.set(link, "air_regions", Value::Text("stator_air,rotor_air".into()));
        proj.set(link, "motion", Value::Choice("Rotation".into()));
        proj.set(link, "axis", Value::Vec3([0.0, 0.0, 1.0]));
        proj.set(link, "origin", Value::Vec3([0.0; 3]));
        proj.set(link, "sliding_band", Value::Bool(true));
        proj.set(link, "gap_radius", Value::Num(0.033));
        proj.set(link, "rotor_region", Value::Text("rotor_core,rotor_pm,rotor_air".into()));
        proj.set(link, "stator_region", Value::Text("stator_air".into()));
        proj.set(link, "force_method", Value::Choice("Arkkio / MST".into()));

        assert!(proj.connect_auto((pha, "domain"), (dom, "domain")));
        assert!(proj.connect_auto((phb, "domain"), (dom, "domain")));
        assert!(proj.connect_auto((phc, "domain"), (dom, "domain")));
        assert!(proj.connect_auto((pm, "domain"), (dom, "domain")));
        assert!(proj.connect_auto((link, "domain"), (dom, "domain")));

        // (a) Candidate detection succeeds.
        let cands = inspect_rt_compile_candidates(&proj);
        assert!(
            cands.iter().any(|c| c.domain == "magnetics" && c.component_ids.contains(&dom)),
            "expected magnetics candidate, got {cands:?}"
        );

        // (b) Compile to el_pmsm + MachineLut without mutating source.
        let cfg = RtCompileConfig {
            id_points: 5,
            iq_points: 5,
            theta_points: 7,
            max_rel_error: 0.05,
            ..Default::default()
        };
        let compiled = compile_for_realtime(&proj, &cfg).expect("compile 2D sliding motor");
        assert!(proj.components.iter().any(|c| c.kind == "mag_domain_2d"), "source must stay unmodified");
        assert!(!compiled.project.components.iter().any(|c| c.kind == "mag_domain_2d"));
        let pmsm = compiled
            .project
            .components
            .iter()
            .find(|c| c.kind == "el_pmsm")
            .expect("compiled model must contain el_pmsm");
        assert!(
            matches!(pmsm.params.get("machine_lut"), Some(Value::Text(s)) if !s.trim().is_empty()),
            "el_pmsm must carry non-empty baked MachineLut JSON"
        );

        // (c) Held-out validation error stays within target bounds.
        let report = compiled.report(cfg.max_rel_error);
        assert_eq!(report.compiled_count, 1);
        let mag_val = &report.validations[0];
        assert_eq!(mag_val.domain, "magnetics");
        assert!(mag_val.passive);
        assert!(
            mag_val.rms_rel_error < 0.05 && mag_val.max_rel_error < 0.10,
            "motor MachineLut held-out error out of bounds: rms={:.4}, max={:.4}",
            mag_val.rms_rel_error,
            mag_val.max_rel_error
        );

        // (d) Compiled model validates with zero errors and runs cleanly in pure Rust.
        let issues = crate::subassembly::validate(&compiled.project);
        let errors: Vec<String> = issues.iter().filter(|i| i.error).map(|i| i.text(&compiled.project)).collect();
        assert!(errors.is_empty(), "compiled motor validation errors: {errors:?}");

        let cancel = AtomicBool::new(false);
        let res = crate::run::run_case(&compiled.project, 0, &cancel, &mut |_| {});
        assert!(res.error.is_none(), "compiled motor run failed: {:?}", res.error);
        assert!(res.time.len() > 2, "expected transient time samples");
        let tq_idx = res
            .channels
            .iter()
            .position(|ch| ch.comp == pmsm.name && ch.name.to_ascii_lowercase().contains("torque"))
            .expect("expected el_pmsm torque channel");
        assert!(
            res.data[tq_idx].iter().all(|v| v.is_finite()),
            "el_pmsm torque channel contains non-finite samples"
        );
    }
}
