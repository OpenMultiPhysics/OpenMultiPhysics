//! Phase 3A Electric Motor & Magnetics Topology Optimization (`omp::topopt::eval_motor`).
//!
//! Provides two tightly integrated capabilities:
//!
//! 1. **Cascaded Multi-Physics IPM Traction Motor Evaluator (`CachedStatorMotorHarness`)**
//!    implementing [`TopOptPhysics`] for parametric Moving Morphable Voids (Mode A:
//!    [`IpmBarrierMode::MmvCapsules`]) and free-form B-spline pocket level sets (Mode B:
//!    [`IpmBarrierMode::BSplinePocket`]) coupled with buried V-shaped permanent magnets:
//!    - Fixed 1-pole (`[0, pi/p]`) slotted stator mesh and prepared [`Fem2dModel`] built **once**
//!      at harness construction and reused across every candidate design.
//!    - **Stage 0 — SDF Stamping, DFM & Magnet Mass (`< 1 ms`, gate):** builds the smooth multi-region
//!      implicit stack via [`ipm_rotor_sector_implicit`], runs [`evaluate_dfm_multi_2d`] + radial
//!      bridge sampling ([`sample_radial_bridge_2d`]) + magnet containment / non-overlap checks, computes
//!      exact closed-form magnet mass $m_{\mathrm{PM}}$, and emits 2D contours in [`TopologySnapshot`].
//!    - **Stage 1 — 10% Overspeed Centrifugal Cyclic Stress (gate):** meshes only the 1-pole rotor
//!      sector via [`mesh_implicit_multiregion_2d`] with [`SectorPinSpec`], stores the rotor mesh
//!      and [`SectorBoundarySets`] in the per-candidate `state` slot, and solves static $k=0$ cyclic
//!      centrifugal stress via [`solve_rotor_centrifugal_stress`] with
//!      [`MagnetLoadModel::NoTensionRadialTransfer`].
//!    - **Stage 2 — Peak Torque-Speed Envelope & Hot Demagnetization (gate):** reuses the Stage 1
//!      rotor mesh with [`SlidingModel2D`] across `n_angles` positions (parallelized across Rayon),
//!      checking peak MTPA torque $T_{\mathrm{peak}}(I_{\max})$, high-speed field-weakening torque
//!      $T(\omega_{\max})$ within $|V| \le V_{\max} = k_u V_{\mathrm{dc}}/\sqrt{3}$, and worst-case
//!      hot demagnetization margin at $T_{\mathrm{PM,max}}$ under peak $-I_d$.
//!    - **Stage 3 — Adaptive `MachineLut` & WLTC Class 3b Efficiency (objective):** evaluates an
//!      adaptive $(I_d, I_q)$ nonlinear FEA grid across `n_angles` positions to populate
//!      [`MachineLut`] (flux linkages $\psi_d, \psi_q$, Arkkio torque, Bertotti core loss via
//!      `omp::mag::loss`, and Dowell AC hairpin copper loss), computes an [`EffMap`] via
//!      [`compute_map`], and evaluates either fast energy-weighted K-means ROP WLTC efficiency
//!      ([`compute_wltc_rop_clusters`]) or the full 1800-s [`simulate_drive_cycle`].
//!    - Also exposes [`CachedStatorMotorHarness::verify_candidate_high_fidelity`] (`Tri6` +
//!      [`MagnetLoadModel::ActiveSetGapContact`] + dense LUT + full 1800-s WLTC).
//!
//! 2. **Nonlinear 2D Magnetostatic Discrete Adjoint (`eval_nonlinear_mag_adjoint`)**
//!    for continuum SIMP/RAMP reluctivity topology optimization on 2D `Tri3` meshes (actuators,
//!    C-core solenoids, shields, and iron yokes) supporting flux-linkage, magnetic co-energy, and
//!    Maxwell stress force objectives with exact consistent tangent Newton-Raphson equilibrium and
//!    one symmetric adjoint solve per objective.
//!
//! # Open References
//! * T. A. Burress et al., *Evaluation of the 2010 Toyota Prius Hybrid Synergy Drive System*,
//!   ORNL/TM-2011/267, Oak Ridge National Laboratory, March 2011.
//! * UN GTR No. 15, *Worldwide harmonized Light vehicles Test Procedure (WLTP)*, Class 3b cycle.
//! * J. Pyrhönen, T. Jokinen, V. Hrabovcová, *Design of Rotating Electrical Machines*, 2nd ed.,
//!   Wiley, 2014.
//! * P. L. Dowell, "Effects of eddy currents in transformer windings", *Proc. IEE*, 113(8):1387–1394, 1966.
//! * G. Bertotti, "General properties of power losses in soft ferromagnetic materials", *IEEE Trans.
//!   Magn.*, 24(1):621–630, 1988.
//! * A. Arkkio, *Analysis of Induction Motors Based on the Numerical Solution of the Magnetic Field
//!   and Circuit Equations*, Acta Polytechnica Scandinavica El. 59, 1987.
//! * D. N. Dyck & D. A. Lowther, "Automated design of magnetic devices by optimizing material
//!   distribution", *IEEE Trans. Magn.*, 32(3):1188–1193, 1996.
//! * J. S. Choi & J. Yoo, "Design of a permanent magnet motor using topology optimization", *IEEE
//!   Trans. Magn.*, 45(5):2276–2279, 2009.

use std::any::Any;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::f64::consts::{PI, TAU};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use faer::linalg::solvers::Solve;
use faer::sparse::linalg::solvers::{Llt, Lu, SymbolicLlt, SymbolicLu};
use faer::sparse::{SparseColMat, Triplet};
use faer::{MatMut, Side};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::fe::implicit_mesh::{
    ImplicitMesh2dOpts, SectorBoundarySets, SectorPinSpec, extract_sector_boundary_sets,
    mesh_implicit_multiregion_2d,
};
use crate::fe::{ElemShape, Mesh, MeshParams};
use crate::geom::dfm::{
    DfmSpec, DfmViolationKind, RadialBridgeSpec, evaluate_dfm_multi_2d, sample_radial_bridge_2d,
};
use crate::geom::export_implicit::{
    Contour2D, extract_contours_2d, extrude_contours_2d_to_mesh,
};
use crate::geom::implicit::{
    DomainRole, Implicit2D, ImplicitRegion2D, IpmBarrierMode, IpmMagnetSpec, IpmRotorParams,
    MmvCapsule2D, MultiRegionImplicit2D, ipm_rotor_cooling_duct_circle,
    ipm_rotor_engineering_cutouts_2d, ipm_rotor_sector_implicit,
};
use crate::mag::fem2d::{Bc2D, DofMap, Fem2dModel, RegionProp2D, Winding2D};
use crate::mag::force::arkkio_torque_2d;
use crate::mag::link::MachineLut;
use crate::mag::loss::{bertotti_power_density, bertotti_waveform_power_density, lamination_kc};
use crate::mag::materials::{BhCurve, MagMaterial, PmSpec};
use crate::mag::sliding::{SlidingGeometry, SlidingInterface, SlidingModel2D, SlidingSolution};
use crate::mag::{MU0, NU0};
use crate::pde::solid::cyclic::CyclicSymmetry;
use crate::pde::solid::mat::PlaneKind;
use crate::studies::drive_cycle::{DriveCycle, DriveCycleResult, VehicleSpec, simulate_drive_cycle};
use crate::studies::effmap::{
    DriveLimits, EffMap, EffMapSettings, MachineKind, MappedMachine, MotorDrive, PmsmSpec,
    compute_map,
};
use crate::topopt::eval_solid::{
    MagnetLoadModel, MagnetMaterialSpec, RotorMaterialSpec, RotorStressConfig, RotorStressResult,
    ShaftBoreBc, SolidSolverOptions, solve_rotor_centrifugal_stress,
};
use crate::topopt::{
    ConstraintMargin, ContourPoly, EvalStageSpec, StageOutcome, TopOptAnnotation2D, TopOptPhysics,
    TopologySnapshot, build_surface_mesh_preview,
};

const RPM: f64 = TAU / 60.0;
const G_ACCEL: f64 = 9.80665;

// Rotor 1-pole mesh region IDs (painter's order: AirGap -> Iron -> Barriers -> Magnets).
const ROTOR_REG_IRON: u32 = 1;
const ROTOR_REG_BARRIER: u32 = 2;
const ROTOR_REG_MAGNET: u32 = 3;
const ROTOR_REG_AIRGAP: u32 = 4;

// Stator 1-pole mesh region IDs.
const STATOR_REG_AIR: u32 = 10;
const STATOR_REG_IRON: u32 = 11;
const STATOR_REG_PHASE_A: u32 = 12;
const STATOR_REG_PHASE_B: u32 = 13;
const STATOR_REG_PHASE_C: u32 = 14;

// =================================================================================================
// Part 1: Motor TopOpt Specification, Presets & Design-Vector Mapping
// =================================================================================================

/// Rectangular hairpin / distributed stator winding geometry and AC copper loss parameters.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HairpinSpec {
    /// Total series-connected conductors per slot side (divided by `parallel_paths` externally).
    pub conductors_per_slot: f64,
    /// Number of parallel winding paths per phase ($a \ge 1$).
    pub parallel_paths: f64,
    /// Number of radial hairpin conductor layers stacked in one slot ($m_l \ge 1$).
    pub n_layers: usize,
    /// Single conductor azimuthal width $b_c$ [m].
    pub bar_width_m: f64,
    /// Single conductor radial height $h_c$ [m].
    pub bar_height_m: f64,
    /// Average single-side end-turn length beyond active core stack [m].
    pub end_turn_len_m: f64,
    /// Radial slot depth as a fraction of `(r_stator_out - r_stator_in)`.
    pub slot_depth_frac: f64,
    /// Azimuthal slot width as a fraction of inner stator tooth pitch.
    pub slot_open_frac: f64,
    /// Tooth-tip radial height above the air gap [m] (0.0 = open rectangular slot).
    pub slot_lip_m: f64,
    /// Operating winding copper temperature [°C].
    pub winding_temp_c: f64,
    /// Reference copper electrical conductivity at 20 °C [S/m].
    pub copper_sigma_ref: f64,
    /// Copper resistivity linear temperature coefficient [1/K] relative to 20 °C.
    pub copper_alpha_r: f64,
}

impl HairpinSpec {
    /// Copper electrical conductivity [S/m] at `self.winding_temp_c`.
    pub fn sigma_at_temp(&self) -> f64 {
        let factor = (1.0 + self.copper_alpha_r * (self.winding_temp_c - 20.0)).max(0.1);
        self.copper_sigma_ref / factor
    }

    /// 1-pole winding belt effective series turns (`q * z_c / a`), matching [`Winding2D::turns`]
    /// so that 1-pole slot current density equals the physical slot ampere-turns.
    pub fn turns_per_pole_belt(&self, spec: &MotorTopOptSpec) -> f64 {
        let q_slots_per_pole_phase =
            (spec.n_slots as f64) / (6.0 * spec.pole_pairs.max(1) as f64);
        q_slots_per_pole_phase * self.conductors_per_slot / self.parallel_paths.max(1.0)
    }

    /// Active-slot portion of the stator DC phase resistance [Ω] at `self.winding_temp_c`.
    pub fn slot_active_dc_resistance_ohm(&self, spec: &MotorTopOptSpec) -> f64 {
        let sigma = self.sigma_at_temp();
        let a_cond = (self.bar_width_m * self.bar_height_m).max(1e-10);
        let slots_per_phase = (spec.n_slots as f64) / 3.0;
        let a_par = self.parallel_paths.max(1.0);
        let series_cond_per_branch = slots_per_phase * self.conductors_per_slot / a_par;
        series_cond_per_branch * spec.stack_length_m / (sigma * a_par * a_cond)
    }

    /// Total stator phase DC resistance (active slot + end-turn) [Ω] at `self.winding_temp_c`.
    pub fn dc_phase_resistance_ohm(&self, spec: &MotorTopOptSpec) -> f64 {
        let r_active = self.slot_active_dc_resistance_ohm(spec);
        let ratio = (spec.stack_length_m + self.end_turn_len_m) / spec.stack_length_m.max(1e-9);
        r_active * ratio
    }

    /// Dowell (1966) rectangular-conductor AC resistance factor $F_R(f_e, m_l) \ge 1.0$.
    ///
    /// Computed at fundamental electrical frequency `freq_hz` [Hz] and physical slot width
    /// `slot_width_m` [m] (Pyrhönen et al. 2014, Eq. 9.65).
    pub fn dowell_ac_factor(&self, freq_hz: f64, slot_width_m: f64) -> f64 {
        if freq_hz <= 0.0 || self.bar_height_m <= 0.0 || self.bar_width_m <= 0.0 {
            return 1.0;
        }
        let sigma = self.sigma_at_temp();
        let delta = 1.0 / (PI * MU0 * freq_hz * sigma).sqrt();
        let fill_w = (self.bar_width_m / slot_width_m.max(self.bar_width_m)).clamp(0.05, 1.0);
        let d = (self.bar_height_m / delta) * fill_w.sqrt();
        let m = (self.n_layers.max(1)) as f64;
        if d < 1e-3 {
            // Smooth quartic Maclaurin limit for d -> 0 avoiding 0/0 cancellation.
            let d4 = d.powi(4);
            return 1.0 + (4.0 / 45.0 + (m * m - 1.0) / 18.0) * d4;
        }
        if d > 20.0 {
            // Asymptotic limit: phi(d) -> 1, psi(d) -> 1.
            return (d * (1.0 + (m * m - 1.0) / 3.0)).max(1.0);
        }
        let two_d = 2.0 * d;
        let phi = (two_d.sinh() + two_d.sin()) / (two_d.cosh() - two_d.cos()).max(1e-30);
        let psi = (d.sinh() - d.sin()) / (d.cosh() + d.cos()).max(1e-30);
        (d * (phi + ((m * m - 1.0) / 3.0) * psi)).max(1.0)
    }
}

/// Stage 0 rotor lamination Design-for-Manufacturing (DFM) specification.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RotorDfmSpec {
    /// Minimum outer radial iron bridge thickness at `r_rotor_out_m` [m].
    pub min_outer_bridge_m: f64,
    /// Minimum inter-magnet d-axis center post bridge width across $\theta=0$ [m].
    pub min_center_post_m: f64,
    /// Minimum iron web thickness between barriers and inner shaft bore or adjacent q-axis [m].
    pub min_web_m: f64,
    /// Minimum boundary fillet radius of curvature [m].
    pub min_curvature_radius_m: f64,
    /// Minimum pairwise clearance between distinct magnet blocks [m].
    pub min_magnet_clearance_m: f64,
    /// Smooth boolean blend radius $k$ for `ipm_rotor_sector_implicit` [m].
    pub blend_k: f64,
    /// 2D background DFM evaluation resolution `[nx, ny]`.
    pub grid_res_2d: [usize; 2],
}

/// Geometry parametrization mode for rotor flux-barrier topology optimization.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum MotorParamMode {
    /// Mode A: parametric buried V-magnets + smooth rounded MMV barrier capsules
    /// (`IpmBarrierMode::MmvCapsules`). `n_layers` is 1 (single-V) or 2 (double-V).
    MmvVShape { n_layers: usize },
    /// Mode B: parametric buried V-magnets + free-form tensor-product cubic B-spline barrier field
    /// (`IpmBarrierMode::BSplinePocket`).
    BSplineVShape {
        nu: usize,
        nv: usize,
        theta_margin_rad: f64,
    },
}

/// Shaft bore mechanical boundary condition used in Stage 1 centrifugal stress.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum BoreBcKind {
    /// Suppresses rigid rotation on one bore node (`ShaftBoreBc::SuppressRigidRotation`), allowing
    /// free radial hoop expansion along the inner bore.
    SuppressRigidRotation,
    /// Zero radial/tangential displacement on all bore nodes (`ShaftBoreBc::Fixed`).
    Fixed,
    /// Uniform radial press-fit interference `interference_m` [m] (`ShaftBoreBc::ShrinkFitRadial`).
    ShrinkFitRadial { interference_m: f64 },
}

/// Complete multi-physics design, material, drive, and mission specification for IPM motor
/// topology optimization.
#[derive(Clone, Debug)]
pub struct MotorTopOptSpec {
    pub name: String,
    pub pole_pairs: usize,
    pub n_slots: usize,
    pub r_rotor_in_m: f64,
    pub r_rotor_out_m: f64,
    pub air_gap_m: f64,
    pub r_stator_in_m: f64,
    pub r_stator_out_m: f64,
    pub stack_length_m: f64,
    pub hairpin: HairpinSpec,
    /// Laminated electrical steel preset name passed to [`MagMaterial::preset`].
    pub steel_material: String,
    /// Stacking factor $k_{\text{stack}} \in (0, 1]$ for core loss & effective axial iron fill.
    pub steel_k_stack: f64,
    /// Lamination sheet thickness [m] for Bertotti eddy loss ($k_c = \pi^2\sigma d^2/6$).
    pub lamination_thickness_m: f64,
    /// Steel electrical conductivity [S/m] for Bertotti eddy term.
    pub steel_sigma_s_m: f64,
    /// Bertotti hysteresis coefficient $k_h$ [W/(m³·Hz·T^α)].
    pub core_kh: f64,
    /// Bertotti excess loss coefficient $k_e$ [W/(m³·(Hz·T)^1.5)].
    pub core_ke: f64,
    /// Bertotti flux-density exponent $\alpha$ (typically 1.8–2.0).
    pub core_alpha: f64,
    /// Temperature-dependent permanent magnet specification.
    pub pm_spec: PmSpec,
    /// PM bulk electrical conductivity [S/m] (e.g. `6.67e5` S/m for sintered NdFeB).
    pub pm_sigma_s_m: f64,
    /// Axial segmentation length / eddy width [m] used for 2D PM slot-harmonic eddy loss estimate.
    pub pm_eddy_width_m: f64,
    /// PM mass density $\rho_{\mathrm{PM}}$ [kg/m³].
    pub pm_rho_kg_m3: f64,
    /// Worst-case PM operating / demagnetization temperature [°C].
    pub pm_temp_c: f64,
    /// Required minimum hot demagnetization margin `100*(1 + H_par / HcJ(T))` [%].
    pub min_demag_margin_pct: f64,
    /// Rotor lamination Young's modulus [Pa].
    pub rotor_lam_e_pa: f64,
    /// Rotor lamination Poisson's ratio [-].
    pub rotor_lam_nu: f64,
    /// Rotor lamination density [kg/m³].
    pub rotor_lam_rho_kg_m3: f64,
    /// Rotor lamination yield strength [Pa].
    pub rotor_yield_pa: f64,
    /// Allowable peak von Mises stress at overspeed [MPa] (`sigma_yield / SF`).
    pub sigma_allow_mpa: f64,
    pub bore_bc: BoreBcKind,
    pub limits: DriveLimits,
    /// Rated maximum continuous mechanical speed $\omega_{\max}$ [rpm].
    pub speed_max_rpm: f64,
    /// Structural overspeed check speed [rpm] (typically $1.10\,\omega_{\max}$).
    pub overspeed_rpm: f64,
    /// Required peak MTPA shaft torque at $I_{\max}$ [N·m].
    pub target_peak_torque_nm: f64,
    /// Required continuous/field-weakening torque at $\omega_{\max}$ [N·m].
    pub target_max_speed_torque_nm: f64,
    /// Coulomb mechanical bearing/seal torque [N·m].
    pub t_coulomb: f64,
    /// Viscous drag coefficient [N·m·s/rad].
    pub b_visc: f64,
    pub vehicle: VehicleSpec,
    /// Number of energy-weighted K-means WLTC representative operating points (e.g. 24).
    pub wltc_rop_k: usize,
    /// If `true`, Stage 3 runs the full 1800-s [`simulate_drive_cycle`] instead of ROP clustering.
    pub use_full_wltc_in_stage3: bool,
    pub dfm: RotorDfmSpec,
    pub mode: MotorParamMode,
    /// Reference baseline rotor magnet layout used to anchor variable bounds and baseline `theta`.
    pub baseline_magnets: Vec<IpmMagnetSpec>,
    /// Reference baseline MMV end-pocket capsules `(in_dr, in_dth, in_r, out_dr, out_dth, out_r)`
    /// per V-layer for Mode A initialization.
    pub baseline_capsule_params: Vec<[f64; 6]>,
}

impl MotorTopOptSpec {
    /// Open-benchmark 2010 Prius 8-pole / 48-slot 60 kW IPM motor preset calibrated to public-domain
    /// ORNL/TM-2011/267 measurements (264 mm stator OD, 161.9 mm bore, 0.73 mm gap, 50.8 mm stack,
    /// $V_{\mathrm{dc}}=650\text{ V}$, $I_{\max}=210\text{ A}$, $\omega_{\max}=13500\text{ rpm}$).
    pub fn prius_2010_ipm() -> Self {
        let baseline_mags = vec![IpmMagnetSpec {
            center_r: 0.0675,
            center_theta_rad: 0.205,
            length: 0.01788,
            thickness: 0.00716,
            tilt_rad: 1.060,
            clearance: 0.0,
        }];
        // [in_dr_m, in_dth_rad, in_rad_scale, out_dr_m, out_dth_rad, out_rad_scale]
        let baseline_caps = vec![[0.0003, 0.015, 1.04, 0.0010, 0.012, 1.04]];
        Self {
            name: "ORNL 2010 Prius 8p/48s IPM".into(),
            pole_pairs: 4,
            n_slots: 48,
            r_rotor_in_m: 0.0553,
            r_rotor_out_m: 0.08022,
            air_gap_m: 0.00073,
            r_stator_in_m: 0.08095,
            r_stator_out_m: 0.1320,
            stack_length_m: 0.0508,
            hairpin: HairpinSpec {
                conductors_per_slot: 11.0,
                parallel_paths: 1.0,
                n_layers: 4,
                bar_width_m: 0.0026,
                bar_height_m: 0.0018,
                end_turn_len_m: 0.060,
                slot_depth_frac: 0.45,
                slot_open_frac: 0.50,
                slot_lip_m: 0.0010,
                winding_temp_c: 120.0,
                copper_sigma_ref: 5.8e7,
                copper_alpha_r: 0.00393,
            },
            steel_material: "Non-oriented electrical steel (0.35 mm)".into(),
            steel_k_stack: 0.96,
            lamination_thickness_m: 0.00035,
            steel_sigma_s_m: 1.92e6,
            core_kh: 165.0,
            core_ke: 0.45,
            core_alpha: 2.0,
            // High-coercivity traction-grade Dy-doped NdFeB appropriate for 150+ °C rotor operation.
            pm_spec: PmSpec {
                br0: 1.24,
                mu_rec: 1.05,
                hcj0: 1.85e6,
                alpha_br: -0.0011,
                alpha_hcj: -0.0050,
                t_ref: 25.0,
            },
            pm_sigma_s_m: 6.67e5,
            pm_eddy_width_m: 0.00716,
            pm_rho_kg_m3: 7500.0,
            pm_temp_c: 150.0,
            min_demag_margin_pct: 2.0,
            rotor_lam_e_pa: 200e9,
            rotor_lam_nu: 0.29,
            rotor_lam_rho_kg_m3: 7650.0,
            rotor_yield_pa: 420e6,
            sigma_allow_mpa: 280.0,
            bore_bc: BoreBcKind::Fixed,
            limits: DriveLimits {
                vdc: 650.0,
                k_u: 0.95,
                svpwm: true,
                i_max: 210.0,
            },
            speed_max_rpm: 13500.0,
            overspeed_rpm: 14850.0,
            target_peak_torque_nm: 112.0,
            target_max_speed_torque_nm: 24.0,
            t_coulomb: 0.08,
            b_visc: 1.2e-4,
            vehicle: VehicleSpec::default(),
            wltc_rop_k: 24,
            use_full_wltc_in_stage3: false,
            dfm: RotorDfmSpec {
                min_outer_bridge_m: 0.0010,
                min_center_post_m: 0.0018,
                min_web_m: 0.0012,
                min_curvature_radius_m: 0.0005,
                min_magnet_clearance_m: 0.0010,
                blend_k: 0.0008,
                grid_res_2d: [72, 72],
            },
            mode: MotorParamMode::MmvVShape { n_layers: 1 },
            baseline_magnets: baseline_mags,
            baseline_capsule_params: baseline_caps,
        }
    }

    /// Flagship 8-pole / 48-slot 150 kW EV traction IPM motor with rectangular hairpin stator,
    /// $V_{\mathrm{dc}} = 360\text{ V}$, $I_{\max} = 480\text{ A}$, $\omega_{\max} = 12000\text{ rpm}$,
    /// 10% structural overspeed = `13200 rpm`, hot PM temperature = `150 °C` (N42UH-class NdFeB),
    /// and mid-size EV powertrain spec for WLTC Class 3b drive-cycle efficiency optimization.
    pub fn ev_150kw_hairpin_ipm() -> Self {
        let baseline_mags = vec![IpmMagnetSpec {
            center_r: 0.0695,
            center_theta_rad: 0.218,
            length: 0.0220,
            thickness: 0.0065,
            tilt_rad: 0.980,
            clearance: 0.0,
        }];
        // [in_dr_m, in_dth_rad, in_rad_scale, out_dr_m, out_dth_rad, out_rad_scale]
        let baseline_caps = vec![[0.0004, 0.015, 1.04, 0.0010, 0.012, 1.04]];
        Self {
            name: "150 kW 8p/48s Hairpin EV IPM".into(),
            pole_pairs: 4,
            n_slots: 48,
            r_rotor_in_m: 0.0500,
            r_rotor_out_m: 0.0862,
            air_gap_m: 0.0008,
            r_stator_in_m: 0.0870,
            r_stator_out_m: 0.1350,
            stack_length_m: 0.1400,
            hairpin: HairpinSpec {
                conductors_per_slot: 8.0,
                parallel_paths: 4.0,
                n_layers: 8,
                bar_width_m: 0.0038,
                bar_height_m: 0.0018,
                end_turn_len_m: 0.055,
                slot_depth_frac: 0.46,
                slot_open_frac: 0.50,
                slot_lip_m: 0.0010,
                winding_temp_c: 120.0,
                copper_sigma_ref: 5.8e7,
                copper_alpha_r: 0.00393,
            },
            steel_material: "Non-oriented electrical steel (0.35 mm)".into(),
            steel_k_stack: 0.96,
            lamination_thickness_m: 0.00035,
            steel_sigma_s_m: 1.92e6,
            core_kh: 160.0,
            core_ke: 0.45,
            core_alpha: 2.0,
            // High-coercivity UH-grade sintered NdFeB appropriate for 150 °C traction rotor operation.
            pm_spec: PmSpec {
                br0: 1.28,
                mu_rec: 1.05,
                hcj0: 1.99e6,
                alpha_br: -0.0011,
                alpha_hcj: -0.0050,
                t_ref: 25.0,
            },
            pm_sigma_s_m: 6.67e5,
            pm_eddy_width_m: 0.0065,
            pm_rho_kg_m3: 7500.0,
            pm_temp_c: 150.0,
            min_demag_margin_pct: 2.0,
            rotor_lam_e_pa: 200e9,
            rotor_lam_nu: 0.29,
            rotor_lam_rho_kg_m3: 7650.0,
            rotor_yield_pa: 420e6,
            sigma_allow_mpa: 280.0,
            bore_bc: BoreBcKind::Fixed,
            limits: DriveLimits {
                vdc: 360.0,
                k_u: 0.95,
                svpwm: true,
                i_max: 480.0,
            },
            speed_max_rpm: 12000.0,
            overspeed_rpm: 13200.0,
            target_peak_torque_nm: 220.0,
            target_max_speed_torque_nm: 42.0,
            t_coulomb: 0.12,
            b_visc: 1.5e-4,
            vehicle: VehicleSpec::default(),
            wltc_rop_k: 24,
            use_full_wltc_in_stage3: false,
            dfm: RotorDfmSpec {
                min_outer_bridge_m: 0.0010,
                min_center_post_m: 0.0018,
                min_web_m: 0.0012,
                min_curvature_radius_m: 0.0005,
                min_magnet_clearance_m: 0.0010,
                blend_k: 0.0008,
                grid_res_2d: [72, 72],
            },
            mode: MotorParamMode::MmvVShape { n_layers: 1 },
            baseline_magnets: baseline_mags,
            baseline_capsule_params: baseline_caps,
        }
    }

    /// Returns a copy with a different barrier parametrization mode (`MmvVShape` vs `BSplineVShape`).
    pub fn with_mode(mut self, mode: MotorParamMode) -> Self {
        self.mode = mode;
        self
    }

    #[inline]
    pub fn n_poles(&self) -> usize {
        2 * self.pole_pairs.max(1)
    }

    #[inline]
    pub fn half_sector_rad(&self) -> f64 {
        PI / self.n_poles() as f64
    }

    #[inline]
    pub fn sector_span_rad(&self) -> f64 {
        PI / self.pole_pairs.max(1) as f64
    }

    #[inline]
    pub fn r_gap_mid_m(&self) -> f64 {
        self.r_rotor_out_m + 0.5 * self.air_gap_m
    }

    #[inline]
    pub fn slots_per_pole(&self) -> usize {
        (self.n_slots / self.n_poles()).max(3)
    }

    /// Physical `(name, lower_bound, upper_bound)` for the flat optimization vector `theta`.
    pub fn var_bounds(&self) -> Vec<(String, f64, f64)> {
        let hs = self.half_sector_rad();
        let dr = (self.r_rotor_out_m - self.r_rotor_in_m).max(0.01);
        let ref_m = self.baseline_magnets.first();
        let base_len = ref_m.map_or(0.58 * dr, |m| m.length);
        let base_thick = ref_m.map_or(0.18 * dr, |m| m.thickness);
        let base_tilt = ref_m.map_or(1.02, |m| m.tilt_rad);

        let len_min = (0.62 * base_len).max(0.006);
        let len_max = (1.06 * base_len).min(0.82 * dr);
        let thick_min = (0.65 * base_thick).max(0.0025);
        let thick_max = (1.10 * base_thick).min(0.32 * dr);
        let tilt_lo = (base_tilt - 0.10).max(0.86);
        let tilt_hi = (base_tilt + 0.14).min(1.22);

        let mut out = Vec::new();
        match self.mode {
            MotorParamMode::MmvVShape { n_layers } => {
                let n = n_layers.clamp(1, 3);
                for k in 0..n {
                    out.push((format!("pm_r_frac_{k}"), 0.44, 0.62));
                    out.push((format!("pm_theta_frac_{k}"), 0.44, 0.58));
                    out.push((format!("pm_len_m_{k}"), len_min, len_max));
                    out.push((format!("pm_thick_m_{k}"), thick_min, thick_max));
                    out.push((format!("pm_tilt_rad_{k}"), tilt_lo, tilt_hi));
                    out.push((format!("cap_in_dr_m_{k}"), -0.0010, 0.0020));
                    out.push((format!("cap_in_dth_rad_{k}"), -0.02 * hs, 0.06 * hs));
                    out.push((format!("cap_in_rad_scale_{k}"), 0.94, 1.12));
                    out.push((format!("cap_out_dr_m_{k}"), 0.0, 0.10 * dr));
                    out.push((format!("cap_out_dth_rad_{k}"), -0.03 * hs, 0.06 * hs));
                    out.push((format!("cap_out_rad_scale_{k}"), 0.94, 1.12));
                }
            }
            MotorParamMode::BSplineVShape { nu, nv, .. } => {
                out.push(("pm_r_frac_0".into(), 0.44, 0.62));
                out.push(("pm_theta_frac_0".into(), 0.44, 0.58));
                out.push(("pm_len_m_0".into(), len_min, len_max));
                out.push(("pm_thick_m_0".into(), thick_min, thick_max));
                out.push(("pm_tilt_rad_0".into(), tilt_lo, tilt_hi));
                let nc = nu.max(2) * nv.max(2);
                let b_amp = (0.20 * dr).max(0.005);
                for i in 0..nc {
                    out.push((format!("bsp_c_{i}"), -b_amp, b_amp));
                }
            }
        }
        out
    }

    /// Encodes the preset baseline geometry into the flat parameter vector `theta`.
    pub fn baseline_theta(&self) -> Vec<f64> {
        let hs = self.half_sector_rad();
        let dr = (self.r_rotor_out_m - self.r_rotor_in_m).max(1e-6);
        let m0 = self.baseline_magnets.first().cloned().unwrap_or(IpmMagnetSpec {
            center_r: self.r_rotor_in_m + 0.52 * dr,
            center_theta_rad: 0.52 * hs,
            length: 0.55 * dr,
            thickness: 0.16 * dr,
            tilt_rad: 1.02,
            clearance: 0.0,
        });
        let bounds = self.var_bounds();
        let mut theta = Vec::with_capacity(bounds.len());

        let push_mag = |m: &IpmMagnetSpec, out: &mut Vec<f64>| {
            let r_frac = ((m.center_r - self.r_rotor_in_m) / dr).clamp(0.45, 0.60);
            let th_frac = (m.center_theta_rad / hs).clamp(0.45, 0.57);
            out.push(r_frac);
            out.push(th_frac);
            out.push(m.length);
            out.push(m.thickness);
            out.push(m.tilt_rad);
        };

        match self.mode {
            MotorParamMode::MmvVShape { n_layers } => {
                let n = n_layers.clamp(1, 3);
                for k in 0..n {
                    let mk = if let Some(m) = self.baseline_magnets.get(k) {
                        m.clone()
                    } else {
                        let s = 1.0 - 0.25 * (k as f64);
                        IpmMagnetSpec {
                            center_r: (self.r_rotor_in_m + (0.45 + 0.16 * k as f64) * dr)
                                .min(self.r_rotor_out_m - 0.005),
                            center_theta_rad: m0.center_theta_rad * s,
                            length: m0.length * s,
                            thickness: m0.thickness * s.max(0.65),
                            tilt_rad: m0.tilt_rad,
                            clearance: 0.0,
                        }
                    };
                    push_mag(&mk, &mut theta);
                    let cap = self
                        .baseline_capsule_params
                        .get(k)
                        .copied()
                        .unwrap_or([0.0004, 0.015, 1.04, 0.0010, 0.012, 1.04]);
                    theta.extend_from_slice(&cap);
                }
            }
            MotorParamMode::BSplineVShape {
                nu,
                nv,
                theta_margin_rad,
            } => {
                push_mag(&m0, &mut theta);
                // Reconstruct the exact baseline magnet geometry after clamping `theta[0..5]`
                // so initial B-spline control points align precisely with both V-magnet tips.
                let r_c = self.r_rotor_in_m + theta[0] * dr;
                let th_c = theta[1] * hs;
                let len = theta[2].abs().max(0.001);
                let thick = theta[3].abs().max(0.0008);
                let tilt = theta[4];
                let (st_m, ct_m) = th_c.sin_cos();
                let c_mag = [r_c * ct_m, r_c * st_m];
                let (su_m, cu_m) = tilt.sin_cos();
                let hx = 0.5 * len;
                let hy = 0.5 * thick;

                // Build the exact baseline end-pocket capsules so the initial B-spline level-set
                // starts with real flux barriers blocking magnet-tip short-circuiting.
                let cap = self
                    .baseline_capsule_params
                    .first()
                    .copied()
                    .unwrap_or([0.0004, 0.015, 1.04, 0.0010, 0.012, 1.04]);
                let r_cap_in = (hy * cap[2].abs()).max(0.0005);
                let anchor_in = [
                    c_mag[0] - (hx - 0.15 * r_cap_in).max(0.0) * cu_m,
                    c_mag[1] - (hx - 0.15 * r_cap_in).max(0.0) * su_m,
                ];
                let r_ai = anchor_in[0].hypot(anchor_in[1]);
                let th_ai = anchor_in[1].atan2(anchor_in[0]);
                let end_in = [
                    (r_ai + cap[0]).max(0.002) * (th_ai + cap[1]).cos(),
                    (r_ai + cap[0]).max(0.002) * (th_ai + cap[1]).sin(),
                ];
                let r_cap_out = (hy * cap[5].abs()).max(0.0005);
                let anchor_out = [
                    c_mag[0] + (hx - 0.15 * r_cap_out).max(0.0) * cu_m,
                    c_mag[1] + (hx - 0.15 * r_cap_out).max(0.0) * su_m,
                ];
                let r_ao = anchor_out[0].hypot(anchor_out[1]);
                let th_ao = anchor_out[1].atan2(anchor_out[0]);
                let end_out = [
                    (r_ao + cap[3]).max(0.002) * (th_ao + cap[4]).cos(),
                    (r_ao + cap[3]).max(0.002) * (th_ao + cap[4]).sin(),
                ];
                let sd_cap = |p: [f64; 2], a: [f64; 2], b: [f64; 2], rad: f64| -> f64 {
                    let ab = [b[0] - a[0], b[1] - a[1]];
                    let ap = [p[0] - a[0], p[1] - a[1]];
                    let ab2 = (ab[0] * ab[0] + ab[1] * ab[1]).max(1e-18);
                    let t = ((ap[0] * ab[0] + ap[1] * ab[1]) / ab2).clamp(0.0, 1.0);
                    let q = [a[0] + t * ab[0], a[1] + t * ab[1]];
                    (p[0] - q[0]).hypot(p[1] - q[1]) - rad
                };

                // Match `ipm_rotor_sector_implicit` polar B-spline control grid coordinates.
                let nu_eff = nu.max(2);
                let nv_eff = nv.max(2);
                let bridge_pad = (self.dfm.blend_k / 3.0).max(0.00025);
                let r_safe_in = self.r_rotor_in_m + (self.dfm.min_web_m + bridge_pad).max(0.0002);
                let r_safe_out = (self.r_rotor_out_m
                    - (self.dfm.min_outer_bridge_m + bridge_pad).max(0.0002))
                    .max(r_safe_in + 1e-4);
                let margin = theta_margin_rad.abs().min(0.4 * hs);
                let t0 = margin;
                let t1 = (hs - margin).max(t0 + 1e-4);

                for i in 0..nu_eff {
                    let ui = i as f64 / (nu_eff - 1) as f64;
                    let r_ij = r_safe_in + ui * (r_safe_out - r_safe_in);
                    for j in 0..nv_eff {
                        let vj = j as f64 / (nv_eff - 1) as f64;
                        let th_ij = t0 + vj * (t1 - t0);
                        let p_ij = [r_ij * th_ij.cos(), r_ij * th_ij.sin()];

                        let d_in = sd_cap(p_ij, anchor_in, end_in, r_cap_in * 1.45);
                        let d_out = sd_cap(p_ij, anchor_out, end_out, r_cap_out * 1.65);
                        let mut c_val = (d_in.min(d_out) - 0.0018).clamp(-0.0045, 0.0025);

                        // Guarantee real inner-tip (near d-axis) and outer-tip (near q-axis rim)
                        // flux-barrier pockets even on coarse 3x3 / 4x3 B-spline control grids
                        // where cubic B-spline convex-hull averaging would otherwise wash out
                        // small negative control points.
                        if i == 1 && j == 0 {
                            c_val = c_val.min(-0.0042);
                        }
                        if i + 1 == nu_eff && j + 1 == nv_eff {
                            c_val = c_val.min(-0.0045);
                        }
                        if i + 2 == nu_eff && j + 1 == nv_eff {
                            c_val = c_val.min(-0.0025);
                        }

                        // Protect broad magnet faces (load-bearing iron along middle 45% of magnet)
                        // and inner shaft yoke row.
                        let dx_m = p_ij[0] - c_mag[0];
                        let dy_m = p_ij[1] - c_mag[1];
                        let along = dx_m * cu_m + dy_m * su_m;
                        if along.abs() < 0.45 * hx && j > 0 && j + 1 < nv_eff {
                            c_val = c_val.max(0.0018);
                        }
                        if i == 0 {
                            c_val = c_val.max(0.0024);
                        }
                        theta.push(c_val);
                    }
                }
            }
        }

        for (i, (_, lo, hi)) in bounds.iter().enumerate() {
            if let Some(v) = theta.get_mut(i) {
                *v = v.clamp(*lo, *hi);
            }
        }
        theta
    }

    /// Maps the flat optimization vector `theta` cleanly into [`IpmRotorParams`].
    ///
    /// Note: `outer_bridge_min` and `inner_bridge_min` on `IpmRotorParams` are kept at a minimal
    /// numerical floor (`0.2 mm`) so that invalid candidate perturbations propagate through to
    /// Stage 0 DFM (`radial_bridge_m`, `min_web_m`) with smooth continuous positive violations
    /// rather than being silently repaired during geometry generation.
    pub fn theta_to_rotor_params(&self, theta: &[f64]) -> Result<IpmRotorParams, String> {
        let bounds = self.var_bounds();
        if theta.len() != bounds.len() {
            return Err(format!(
                "expected design vector of length {} for {}, got {}",
                bounds.len(),
                self.name,
                theta.len()
            ));
        }
        if theta.iter().any(|v| !v.is_finite()) {
            return Err("design vector contains non-finite value".into());
        }
        let hs = self.half_sector_rad();
        let dr = (self.r_rotor_out_m - self.r_rotor_in_m).max(1e-6);

        let decode_mag = |slice: &[f64]| -> IpmMagnetSpec {
            let r_c = self.r_rotor_in_m + slice[0] * dr;
            let th_c = slice[1] * hs;
            let length = slice[2].abs().max(0.001);
            let thickness = slice[3].abs().max(0.0008);
            let tilt_rad = slice[4];
            IpmMagnetSpec {
                center_r: r_c,
                center_theta_rad: th_c,
                length,
                thickness,
                tilt_rad,
                // Zero side clearance so broad PM faces transfer centrifugal load directly
                // into rotor lamination iron under NoTensionRadialTransfer / ActiveSetGapContact;
                // corner stress relief is handled explicitly by end-pocket flux barriers.
                clearance: 0.0,
            }
        };

        match self.mode {
            MotorParamMode::MmvVShape { n_layers } => {
                let n = n_layers.clamp(1, 3);
                let mut magnets = Vec::with_capacity(n);
                let mut capsules = Vec::with_capacity(2 * n);
                for k in 0..n {
                    let s = &theta[k * 11..(k + 1) * 11];
                    let m = decode_mag(&s[0..5]);
                    let (st, ct) = m.center_theta_rad.sin_cos();
                    let center = [m.center_r * ct, m.center_r * st];
                    let (su, cu) = m.tilt_rad.sin_cos();
                    let hx = 0.5 * m.length;
                    let hy = 0.5 * m.thickness;

                    // Corner-enclosing smooth MMV barrier fillets scaled to magnet half-thickness
                    // hy so sharp 90-deg magnet corners never pinch iron notch singularities.
                    let r_cap_in = (hy * s[7].abs()).max(0.0005);
                    let anchor_in = [
                        center[0] - (hx - 0.15 * r_cap_in).max(0.0) * cu,
                        center[1] - (hx - 0.15 * r_cap_in).max(0.0) * su,
                    ];
                    let r_anchor_in = anchor_in[0].hypot(anchor_in[1]);
                    let th_anchor_in = anchor_in[1].atan2(anchor_in[0]);
                    let r_end_in = (r_anchor_in + s[5]).max(0.002);
                    let th_end_in = th_anchor_in + s[6];
                    let end_in = [r_end_in * th_end_in.cos(), r_end_in * th_end_in.sin()];
                    capsules.push(MmvCapsule2D {
                        a: anchor_in,
                        b: end_in,
                        radius: r_cap_in,
                    });

                    let r_cap_out = (hy * s[10].abs()).max(0.0005);
                    let anchor_out = [
                        center[0] + (hx - 0.15 * r_cap_out).max(0.0) * cu,
                        center[1] + (hx - 0.15 * r_cap_out).max(0.0) * su,
                    ];
                    let r_anchor_out = anchor_out[0].hypot(anchor_out[1]);
                    let th_anchor_out = anchor_out[1].atan2(anchor_out[0]);
                    let r_end_out = (r_anchor_out + s[8]).max(0.002);
                    let th_end_out = th_anchor_out + s[9];
                    let end_out = [r_end_out * th_end_out.cos(), r_end_out * th_end_out.sin()];
                    capsules.push(MmvCapsule2D {
                        a: anchor_out,
                        b: end_out,
                        radius: r_cap_out,
                    });

                    magnets.push(m);
                }
                Ok(IpmRotorParams {
                    n_poles: self.n_poles(),
                    r_inner: self.r_rotor_in_m,
                    r_outer: self.r_rotor_out_m,
                    outer_bridge_min: 0.0002,
                    inner_bridge_min: 0.0002,
                    magnets,
                    barrier_mode: IpmBarrierMode::MmvCapsules {
                        capsules,
                        blend_k: self.dfm.blend_k,
                    },
                    full_rotor: false,
                })
            }
            MotorParamMode::BSplineVShape {
                nu,
                nv,
                theta_margin_rad,
            } => {
                let m = decode_mag(&theta[0..5]);
                let coeffs = theta[5..].to_vec();
                Ok(IpmRotorParams {
                    n_poles: self.n_poles(),
                    r_inner: self.r_rotor_in_m,
                    r_outer: self.r_rotor_out_m,
                    // Add a small blend-fillet/quantization margin (`blend_k / 3`, >= 0.25 mm)
                    // above the hard DFM limits so smooth `BSplinePocket` intersections with the
                    // safe annulus do not clip just below `min_outer_bridge_m` by a few microns.
                    outer_bridge_min: (self.dfm.min_outer_bridge_m
                        + (self.dfm.blend_k / 3.0).max(0.00025))
                        .max(0.0002),
                    inner_bridge_min: (self.dfm.min_web_m
                        + (self.dfm.blend_k / 3.0).max(0.00025))
                        .max(0.0002),
                    magnets: vec![m],
                    barrier_mode: IpmBarrierMode::BSplinePocket {
                        nu: nu.max(2),
                        nv: nv.max(2),
                        coeffs,
                        theta_margin_rad,
                        blend_k: self.dfm.blend_k,
                    },
                    full_rotor: false,
                })
            }
        }
    }

    /// Exact closed-form total active magnet mass across all $2p$ poles [kg]:
    /// $$m_{\mathrm{PM}} = 2p \cdot L_{\mathrm{stk}} \cdot \rho_{\mathrm{PM}} \sum_{k \in \text{pole}} w_k h_k = 4p \cdot L_{\mathrm{stk}} \cdot \rho_{\mathrm{PM}} \sum_{k \in \text{half-pole}} w_k h_k,$$
    /// where `params.magnets` defines the non-overlapping magnets inside the upper half-pole
    /// $[0, \pi/(2p)]$ that are mirrored across the pole $d$-axis by `DihedralFold`.
    pub fn closed_form_magnet_mass_kg(&self, params: &IpmRotorParams) -> f64 {
        let half_pole_area: f64 = params
            .magnets
            .iter()
            .map(|m| m.length.abs() * m.thickness.abs())
            .sum();
        let n_poles = self.n_poles() as f64;
        n_poles * 2.0 * self.stack_length_m * self.pm_rho_kg_m3 * half_pole_area
    }

    /// Evaluates [`Self::closed_form_magnet_mass_kg`] directly from design vector `theta`.
    pub fn magnet_mass_kg_for_theta(&self, theta: &[f64]) -> Result<f64, String> {
        let params = self.theta_to_rotor_params(theta)?;
        Ok(self.closed_form_magnet_mass_kg(&params))
    }
}

// =================================================================================================
// Part 2: Energy-Weighted K-Means WLTC Representative Operating Points (ROPs)
// =================================================================================================

/// One energy-weighted representative operating point (ROP) of a drive cycle.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct WltcRopPoint {
    /// Duration-weighted cluster centroid shaft speed $\bar{\omega}_c$ [rad/s] for loss quadrature.
    pub omega_rad_s: f64,
    /// Duration-weighted cluster centroid required shaft torque $\bar{T}_c$ [N·m].
    pub torque_nm: f64,
    /// Energy-weighted cluster centroid shaft speed [rad/s].
    pub energy_omega_rad_s: f64,
    /// Energy-weighted cluster centroid shaft torque [N·m].
    pub energy_torque_nm: f64,
    /// Total time spent in this cluster over the drive cycle [s].
    pub duration_s: f64,
    /// Exact total positive tractive shaft energy in this cluster per machine [J].
    pub energy_j: f64,
    /// Normalized traction energy share $\sum_{\text{cluster}} E / \sum_{\text{cycle}} E \in [0, 1]$.
    pub weight: f64,
    /// Transmission efficiency factor preserved for wheel shortfall accounting [-].
    pub gear_eff: f64,
    /// Number of identical traction machines sharing total vehicle traction [-].
    pub n_motors: f64,
}

/// Summary metrics from fast ROP efficiency evaluation against an [`EffMap`] or [`MotorDrive`].
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct WltcRopEval {
    /// Energy-weighted mean traction motor efficiency across the drive cycle [%].
    pub mean_motor_eff_pct: f64,
    /// Total positive shaft traction energy across all machines [Wh].
    pub shaft_energy_wh: f64,
    /// Total traction motor loss energy across all machines [Wh].
    pub loss_energy_wh: f64,
    /// Unmet traction energy at the wheels when torque request exceeds map envelope [Wh].
    pub unmet_wheel_wh: f64,
    /// Total duration [s] during which traction request exceeded the map torque envelope.
    pub limited_s: f64,
}

/// Extracts per-interval positive tractive samples `(omega_rad_s, t_req_nm, dt_s, shaft_energy_j)`
/// matching `crate::studies::drive_cycle::simulate_drive_cycle` road-load mechanics identically.
fn extract_traction_samples(
    cycle: &DriveCycle,
    vehicle: &VehicleSpec,
) -> Vec<(f64, f64, f64, f64)> {
    let n = cycle.time.len();
    if n < 2 || cycle.speed_ms.len() != n {
        return Vec::new();
    }
    let rw = vehicle.wheel_radius_m.max(1e-6);
    let ig = vehicle.gear_ratio.max(1e-6);
    let nm = vehicle.n_motors.max(1e-6);
    let gear_eff = vehicle.gear_eff.max(1e-6);
    let m_eff =
        vehicle.mass_kg + vehicle.rotating_mass_kg + nm * vehicle.motor_inertia * ig * ig / (rw * rw);

    let mut samples = Vec::with_capacity(n);
    for k in 0..n - 1 {
        let dt = cycle.time[k + 1] - cycle.time[k];
        if !(dt > 0.0) {
            continue;
        }
        let v0 = cycle.speed_ms[k];
        let v1 = cycle.speed_ms[k + 1];
        let v = 0.5 * (v0 + v1);
        let a = (v1 - v0) / dt;
        let grade = if cycle.grade.len() == n {
            0.5 * (cycle.grade[k] + cycle.grade[k + 1])
        } else {
            0.0
        };
        let th = grade.atan();
        let (sin_t, cos_t) = (th.sin(), th.cos());
        let standstill = v < 0.01 && a.abs() < 1e-3;
        let f_roll = if v > 0.01 {
            vehicle.mass_kg * G_ACCEL * vehicle.c_rr * cos_t
        } else {
            0.0
        };
        let f_aero = 0.5 * vehicle.rho_air * vehicle.cd_a_m2 * v * v;
        let f_total = if standstill {
            0.0
        } else {
            m_eff * a + f_roll + f_aero + vehicle.mass_kg * G_ACCEL * sin_t
        };
        if !standstill && f_total > 0.0 {
            let omega = v * ig / rw;
            let t_req = f_total * rw / (ig * gear_eff * nm);
            let e_j = t_req * omega * dt;
            if e_j > 0.0 {
                samples.push((omega, t_req, dt, e_j));
            }
        }
    }
    samples
}

/// Deterministic energy-weighted K-means clustering of drive-cycle tractive operating points into
/// `k` Representative Operating Points (`WltcRopPoint`).
///
/// Uses deterministic weighted farthest-point seeding (seeded from the highest-energy interval)
/// followed by weighted Lloyd's iterations in normalized $(\omega/\omega_{\max}, T/T_{\max})$ space.
/// Each cluster stores exact cumulative shaft energy `E_c` and duration `dt_c` alongside its
/// duration-weighted centroid `(omega_rad_s, torque_nm)` for midpoint loss integration, matching
/// the full 1800-s [`simulate_drive_cycle`] within `< 0.1` percentage points for `k >= 20`.
pub fn compute_wltc_rop_clusters(
    cycle: &DriveCycle,
    vehicle: &VehicleSpec,
    k: usize,
) -> Vec<WltcRopPoint> {
    let samples = extract_traction_samples(cycle, vehicle);
    if samples.is_empty() || k == 0 {
        return Vec::new();
    }
    let n = samples.len();
    let k_eff = k.min(n);

    let w_scale = samples.iter().map(|s| s.0).fold(1.0_f64, f64::max);
    let t_scale = samples.iter().map(|s| s.1).fold(1.0_f64, f64::max);
    let total_e: f64 = samples.iter().map(|s| s.3).sum::<f64>().max(1e-30);

    let norm_pts: Vec<[f64; 2]> = samples
        .iter()
        .map(|s| [s.0 / w_scale, s.1 / t_scale])
        .collect();

    // Deterministic weighted farthest-point (K-means++ greedy analog) seed selection.
    let mut seed0 = 0usize;
    let mut best_e = -1.0_f64;
    for (i, s) in samples.iter().enumerate() {
        if s.3 > best_e {
            best_e = s.3;
            seed0 = i;
        }
    }
    let mut centers = Vec::with_capacity(k_eff);
    centers.push(norm_pts[seed0]);
    let mut min_d2: Vec<f64> = norm_pts
        .iter()
        .map(|p| {
            let dx = p[0] - centers[0][0];
            let dy = p[1] - centers[0][1];
            dx * dx + dy * dy
        })
        .collect();

    for _ in 1..k_eff {
        let mut nxt = 0usize;
        let mut best_score = -1.0_f64;
        for (i, (&d2, s)) in min_d2.iter().zip(samples.iter()).enumerate() {
            let sc = s.3 * d2;
            if sc > best_score {
                best_score = sc;
                nxt = i;
            }
        }
        let c_new = norm_pts[nxt];
        centers.push(c_new);
        for (i, p) in norm_pts.iter().enumerate() {
            let dx = p[0] - c_new[0];
            let dy = p[1] - c_new[1];
            let d2 = dx * dx + dy * dy;
            if d2 < min_d2[i] {
                min_d2[i] = d2;
            }
        }
    }

    // Weighted Lloyd's refinement weighted by interval mechanical energy.
    let mut labels = vec![usize::MAX; n];
    for iter in 0..60 {
        let mut changed = false;
        for (i, p) in norm_pts.iter().enumerate() {
            let mut best_c = 0usize;
            let mut best_d = f64::INFINITY;
            for (ci, c) in centers.iter().enumerate() {
                let dx = p[0] - c[0];
                let dy = p[1] - c[1];
                let d = dx * dx + dy * dy;
                if d < best_d {
                    best_d = d;
                    best_c = ci;
                }
            }
            if labels[i] != best_c {
                labels[i] = best_c;
                changed = true;
            }
        }
        if !changed && iter > 0 {
            break;
        }
        let mut sum_x = vec![0.0_f64; k_eff];
        let mut sum_y = vec![0.0_f64; k_eff];
        let mut sum_w = vec![0.0_f64; k_eff];
        for (i, &ci) in labels.iter().enumerate() {
            let w = samples[i].3;
            sum_x[ci] += w * norm_pts[i][0];
            sum_y[ci] += w * norm_pts[i][1];
            sum_w[ci] += w;
        }
        for ci in 0..k_eff {
            if sum_w[ci] > 0.0 {
                centers[ci] = [sum_x[ci] / sum_w[ci], sum_y[ci] / sum_w[ci]];
            }
        }
    }

    let mut rops = Vec::with_capacity(k_eff);
    for ci in 0..k_eff {
        let mut dt_sum = 0.0_f64;
        let mut e_sum = 0.0_f64;
        let mut dt_om = 0.0_f64;
        let mut dt_tq = 0.0_f64;
        let mut e_om = 0.0_f64;
        let mut e_tq = 0.0_f64;
        for (i, &lbl) in labels.iter().enumerate() {
            if lbl != ci {
                continue;
            }
            let (om, tq, dt, e) = samples[i];
            dt_sum += dt;
            e_sum += e;
            dt_om += dt * om;
            dt_tq += dt * tq;
            e_om += e * om;
            e_tq += e * tq;
        }
        if dt_sum <= 0.0 || e_sum <= 0.0 {
            continue;
        }
        rops.push(WltcRopPoint {
            omega_rad_s: dt_om / dt_sum,
            torque_nm: dt_tq / dt_sum,
            energy_omega_rad_s: e_om / e_sum,
            energy_torque_nm: e_tq / e_sum,
            duration_s: dt_sum,
            energy_j: e_sum,
            weight: e_sum / total_e,
            gear_eff: vehicle.gear_eff,
            n_motors: vehicle.n_motors,
        });
    }
    rops.sort_by(|a, b| a.omega_rad_s.total_cmp(&b.omega_rad_s));
    rops
}

/// Evaluates drive-cycle mean traction efficiency and unmet wheel energy on a precomputed
/// [`EffMap`] using K-means ROP clusters (`compute_wltc_rop_clusters`).
pub fn eval_wltc_rop_from_map(rops: &[WltcRopPoint], map: &EffMap) -> WltcRopEval {
    let mut shaft_pos_j = 0.0_f64;
    let mut loss_pos_j = 0.0_f64;
    let mut unmet_wh = 0.0_f64;
    let mut limited_s = 0.0_f64;

    for r in rops {
        let nm = r.n_motors.max(1e-9);
        let (_, tmax) = map.envelope_at(r.omega_rad_s);
        let t_lim = tmax.max(0.0);
        let t_sh = r.torque_nm.min(t_lim);
        if r.torque_nm > t_sh * (1.0 + 1e-9) + 1e-9 {
            limited_s += r.duration_s;
            unmet_wh +=
                (r.torque_nm - t_sh) * r.omega_rad_s * r.duration_s * nm * r.gear_eff / 3600.0;
        }
        let frac = if r.torque_nm > 1e-12 {
            (t_sh / r.torque_nm).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let loss_w = map.loss_at(r.omega_rad_s, t_sh).unwrap_or(0.0);
        shaft_pos_j += nm * r.energy_j * frac;
        loss_pos_j += nm * loss_w * r.duration_s;
    }

    let tot_j = shaft_pos_j + loss_pos_j;
    let eff_pct = if tot_j > 0.0 {
        100.0 * shaft_pos_j / tot_j
    } else {
        0.0
    };
    WltcRopEval {
        mean_motor_eff_pct: eff_pct,
        shaft_energy_wh: shaft_pos_j / 3600.0,
        loss_energy_wh: loss_pos_j / 3600.0,
        unmet_wheel_wh: unmet_wh,
        limited_s,
    }
}

/// Evaluates drive-cycle mean traction efficiency directly on a [`MotorDrive`] without
/// constructing a full `[speed x torque]` grid table.
pub fn eval_wltc_rop_from_drive(rops: &[WltcRopPoint], drive: &MotorDrive) -> WltcRopEval {
    let mut shaft_pos_j = 0.0_f64;
    let mut loss_pos_j = 0.0_f64;
    let mut unmet_wh = 0.0_f64;
    let mut limited_s = 0.0_f64;

    for r in rops {
        let nm = r.n_motors.max(1e-9);
        let (_, t_em_max) = drive.torque_envelope(r.omega_rad_s);
        let tmax = (t_em_max - drive.friction_torque(r.omega_rad_s)).max(0.0);
        let t_sh = r.torque_nm.min(tmax);
        if r.torque_nm > t_sh * (1.0 + 1e-9) + 1e-9 {
            limited_s += r.duration_s;
            unmet_wh +=
                (r.torque_nm - t_sh) * r.omega_rad_s * r.duration_s * nm * r.gear_eff / 3600.0;
        }
        let frac = if r.torque_nm > 1e-12 {
            (t_sh / r.torque_nm).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let loss_w = drive
            .operating_point(t_sh, r.omega_rad_s)
            .or_else(|| {
                if t_sh > 0.0 {
                    drive.operating_point(t_sh * (1.0 - 1e-5), r.omega_rad_s)
                } else {
                    None
                }
            })
            .map(|op| op.loss_w)
            .unwrap_or(0.0);
        shaft_pos_j += nm * r.energy_j * frac;
        loss_pos_j += nm * loss_w * r.duration_s;
    }

    let tot_j = shaft_pos_j + loss_pos_j;
    let eff_pct = if tot_j > 0.0 {
        100.0 * shaft_pos_j / tot_j
    } else {
        0.0
    };
    WltcRopEval {
        mean_motor_eff_pct: eff_pct,
        shaft_energy_wh: shaft_pos_j / 3600.0,
        loss_energy_wh: loss_pos_j / 3600.0,
        unmet_wheel_wh: unmet_wh,
        limited_s,
    }
}

// =================================================================================================
// Part 3: Cached-Stator 4-Stage Multi-Physics Harness (`TopOptPhysics`)
// =================================================================================================

/// Meshing, FEA sweep, and snapshot fidelity controls for [`CachedStatorMotorHarness`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MotorHarnessOptions {
    pub stator_mesh_size_m: f64,
    pub rotor_mesh_size_m: f64,
    pub stator_n_arc: usize,
    pub stator_n_rad: usize,
    pub rotor_n_arc: usize,
    pub rotor_n_rad: usize,
    pub rotor_refine_passes: usize,
    /// Number of rotor shifts swept over one stator slot pitch in Stages 2 & 3.
    pub n_angles: usize,
    /// Adaptive `id_grid` sample count (`>= 3`) for Stage 3 `MachineLut`.
    pub id_grid_n: usize,
    /// Positive `iq_grid` sample count (`>= 3`, mirrored symmetrically across `-i_max..i_max`).
    pub iq_grid_n: usize,
    pub effmap_n_speed: usize,
    pub effmap_n_torque: usize,
    pub snapshot_nx: usize,
    pub snapshot_ny: usize,
}

impl Default for MotorHarnessOptions {
    fn default() -> Self {
        Self {
            stator_mesh_size_m: 0.0028,
            rotor_mesh_size_m: 0.0022,
            stator_n_arc: 36,
            stator_n_rad: 10,
            rotor_n_arc: 36,
            rotor_n_rad: 10,
            rotor_refine_passes: 4,
            n_angles: 5,
            id_grid_n: 5,
            iq_grid_n: 5,
            effmap_n_speed: 25,
            effmap_n_torque: 21,
            snapshot_nx: 64,
            snapshot_ny: 64,
        }
    }
}

/// High-fidelity `Tri6` + `ActiveSetGapContact` + 1800-s WLTC verification report returned by
/// [`CachedStatorMotorHarness::verify_candidate_high_fidelity`].
#[derive(Clone, Debug)]
pub struct MotorHighFidelityReport {
    pub stage0: StageOutcome,
    pub stress: RotorStressResult,
    pub wltc_full: DriveCycleResult,
    pub eff_map: EffMap,
    pub magnet_mass_kg: f64,
    pub peak_torque_nm: f64,
    pub max_speed_torque_nm: f64,
    pub min_demag_margin_pct: f64,
    pub demag_area_frac: f64,
}

/// Cached per-element stator slot-symmetry pairing for accurate waveform-resolved Bertotti loss.
#[derive(Clone, Debug)]
struct StatorCanonicalSteelCell {
    #[allow(dead_code)]
    elem_idx: usize,
    /// Total stator iron cross-sectional area accumulated across matched slot equivalents [m²].
    area_sum_m2: f64,
    slot_equivalents: Vec<usize>,
}

/// Per-candidate mutable state carried through `eval_stage(0 -> 1 -> 2 -> 3)`.
#[derive(Default)]
struct CandidateEvalState {
    theta: Vec<f64>,
    rotor_params: Option<IpmRotorParams>,
    magnet_mass_kg: f64,
    rotor_mesh: Option<Arc<Mesh>>,
    rotor_sets: Option<SectorBoundarySets>,
    rotor_em: Option<Fem2dModel>,
    #[allow(dead_code)]
    stress: Option<RotorStressResult>,
    #[allow(dead_code)]
    sliding_sol_peak: Option<(f64, SlidingSolution)>,
    #[allow(dead_code)]
    peak_torque_nm: f64,
    #[allow(dead_code)]
    max_speed_torque_nm: f64,
    #[allow(dead_code)]
    min_demag_margin_pct: f64,
    #[allow(dead_code)]
    demag_area_frac: f64,
}

/// Cascaded 4-stage electric traction motor topology optimization evaluator.
///
/// Constructs and caches the fixed 1-pole (`[0, pi/p]`) slotted stator [`Fem2dModel`], inner
/// sliding-band boundary edges, slot-symmetric steel core-loss mapping, and WLTC Class 3b
/// representative operating points once at initialization.
pub struct CachedStatorMotorHarness {
    pub spec: MotorTopOptSpec,
    pub opts: MotorHarnessOptions,
    stator_fem: Fem2dModel,
    stator_gap_edges: Vec<[u32; 3]>,
    stator_canonical_cells: Vec<StatorCanonicalSteelCell>,
    stator_slot_sincos: Vec<(f64, f64)>,
    stator_slot_width_m: f64,
    wltc_rops: Vec<WltcRopPoint>,
    cached_wltc_cycle: DriveCycle,
}

impl CachedStatorMotorHarness {
    /// Builds the fixed stator 1-pole FEM mesh/model and precomputes WLTC Class 3b ROPs once.
    pub fn new(spec: MotorTopOptSpec, opts: MotorHarnessOptions) -> Result<Self, String> {
        if spec.pole_pairs == 0 || spec.n_slots % (6 * spec.pole_pairs) != 0 {
            return Err(format!(
                "integral-slot 3-phase symmetry requires n_slots ({}) divisible by 6*pole_pairs ({})",
                spec.n_slots,
                6 * spec.pole_pairs
            ));
        }
        if spec.r_stator_in_m <= spec.r_rotor_out_m + 1e-6
            || spec.r_rotor_out_m <= spec.r_rotor_in_m + 1e-3
            || spec.r_stator_out_m <= spec.r_stator_in_m + 1e-3
        {
            return Err("invalid concentric machine radii in MotorTopOptSpec".into());
        }

        let (stator_fem, stator_gap_edges, slot_width_m) = build_cached_stator_model(&spec, &opts)?;
        let q_slots = spec.slots_per_pole();
        let slot_pitch = spec.sector_span_rad() / q_slots as f64;
        let stator_slot_sincos: Vec<(f64, f64)> = (0..q_slots)
            .map(|s| ((s as f64) * slot_pitch).sin_cos())
            .collect();
        let stator_canonical_cells =
            build_stator_canonical_cells(&spec, &stator_fem, &stator_slot_sincos);
        let cycle = DriveCycle::wltp_class3();
        let wltc_rops = compute_wltc_rop_clusters(&cycle, &spec.vehicle, spec.wltc_rop_k.max(8));

        Ok(Self {
            spec,
            opts,
            stator_fem,
            stator_gap_edges,
            stator_canonical_cells,
            stator_slot_sincos,
            stator_slot_width_m: slot_width_m,
            wltc_rops,
            cached_wltc_cycle: cycle,
        })
    }

    pub fn cached_stator(&self) -> &Fem2dModel {
        &self.stator_fem
    }

    pub fn wltc_rops(&self) -> &[WltcRopPoint] {
        &self.wltc_rops
    }

    fn build_rotor_mesh_and_sets(
        &self,
        params: &IpmRotorParams,
        shape: ElemShape,
        mesh_size_m: f64,
        n_arc: usize,
        n_rad: usize,
        refine_passes: usize,
        cancel: &AtomicBool,
    ) -> Result<(Mesh, SectorBoundarySets), String> {
        let p = self.spec.pole_pairs;
        let sector_span = self.spec.sector_span_rad();
        let half_sector = self.spec.half_sector_rad();
        let r_in = self.spec.r_rotor_in_m;
        let r_out = self.spec.r_rotor_out_m;
        let r_gap_mid = self.spec.r_gap_mid_m();

        // Rotate the symmetric [-half_sector, +half_sector] IPM rotor implicit model by +half_sector
        // into the stator-aligned [0, PI/p] sector so Pole-0 d-axis sits at PI/(2p) (theta_e = PI/2).
        let unrotated = build_rotor_sdf_components(params);
        let annulus_air = Implicit2D::Annulus {
            center: [0.0, 0.0],
            inner_radius: r_in * 0.99,
            outer_radius: r_gap_mid * 1.01,
        };
        let iron_rot = Implicit2D::Rotate {
            inner: Box::new(unrotated.iron_annulus),
            angle_rad: half_sector,
        };
        let barriers_rot = Implicit2D::Rotate {
            inner: Box::new(unrotated.barriers),
            angle_rad: half_sector,
        };

        let eval_air = |pt: [f64; 2]| annulus_air.eval(pt);
        let eval_iron = |pt: [f64; 2]| iron_rot.eval(pt);
        let eval_barriers = |pt: [f64; 2]| barriers_rot.eval(pt);

        let magnets_rot_opt = unrotated.magnets.map(|m| Implicit2D::Rotate {
            inner: Box::new(m),
            angle_rad: half_sector,
        });

        let mut regions: Vec<(u32, &(dyn Fn([f64; 2]) -> f64 + Sync))> = Vec::with_capacity(4);
        regions.push((ROTOR_REG_AIRGAP, &eval_air));
        regions.push((ROTOR_REG_IRON, &eval_iron));
        regions.push((ROTOR_REG_BARRIER, &eval_barriers));
        let eval_mags_closure = |pt: [f64; 2]| {
            magnets_rot_opt
                .as_ref()
                .map_or(1.0, |m| m.eval(pt))
        };
        if magnets_rot_opt.is_some() {
            regions.push((ROTOR_REG_MAGNET, &eval_mags_closure));
        }

        let pin = SectorPinSpec {
            center: [0.0, 0.0],
            r_in,
            r_out: r_gap_mid,
            theta_start: 0.0,
            theta_end: sector_span,
            n_arc: n_arc.max(12),
            n_rad: n_rad.max(4),
        };
        let opts = ImplicitMesh2dOpts {
            refine_passes,
            thin_feature_size: Some(self.spec.dfm.min_outer_bridge_m.min(r_out - r_in)),
            sector_pin: Some(pin),
        };
        let mesh_params = MeshParams {
            shape,
            size: mesh_size_m,
            min_size: 0.25 * mesh_size_m,
            growth: 1.3,
        };
        let y_max = r_gap_mid * sector_span.sin();
        let x_min = (r_in * sector_span.cos()).min(r_gap_mid * sector_span.cos()).min(0.0);
        let bbox = ([x_min - 0.001, -0.001], [r_gap_mid + 0.001, y_max + 0.001]);

        let mesh = mesh_implicit_multiregion_2d(&regions, bbox, &mesh_params, &opts, Some(cancel))?;
        let tol = (0.05 * self.spec.air_gap_m).clamp(1e-6, 1e-4);
        let sets = extract_sector_boundary_sets(&mesh, &pin, tol);

        if sets.outer_arc_edges.is_empty() || sets.periodic_pairs.is_empty() || sets.inner_arc_nodes.is_empty()
        {
            return Err(format!(
                "rotor sector boundary extraction incomplete for {p}-pole mesh (arc_edges={}, pairs={}, bore={})",
                sets.outer_arc_edges.len(),
                sets.periodic_pairs.len(),
                sets.inner_arc_nodes.len()
            ));
        }
        Ok((mesh, sets))
    }

    fn run_stage0(&self, theta: &[f64]) -> Result<(StageOutcome, IpmRotorParams, f64), String> {
        let t0 = Instant::now();
        let params = self.spec.theta_to_rotor_params(theta)?;
        let half_sector = self.spec.half_sector_rad();

        // Build unclipped 2-region annular iron stack (excluding magnet solids so pocket voids
        // do not generate false DisconnectedIsland alerts and radial wedge cuts do not create
        // spurious 90-deg tip walls along theta = +/- half_sector).
        let unrot = build_rotor_sdf_components(&params);
        let lam_stack = MultiRegionImplicit2D {
            regions: vec![
                ImplicitRegion2D {
                    id: 1,
                    name: "rotor_lam_annulus".into(),
                    role: DomainRole::DesignZone,
                    sdf: unrot.iron_annulus.clone(),
                    bbox: unrot.bbox,
                },
                ImplicitRegion2D {
                    id: 2,
                    name: "flux_barriers".into(),
                    role: DomainRole::PassiveVoid,
                    sdf: unrot.barriers.clone(),
                    bbox: unrot.bbox,
                },
            ],
        };
        let eff_iron = lam_stack
            .to_effective_implicit(params_blend_k(&params))
            .ok_or_else(|| "empty rotor lamination SDF stack".to_string())?;

        let y_max = self.spec.r_rotor_out_m * half_sector.sin();
        let x_min = (self.spec.r_rotor_in_m * half_sector.cos())
            .min(self.spec.r_rotor_out_m * half_sector.cos());
        let pad = 0.0015;
        let eval_bbox = [
            [x_min - pad, -y_max - pad],
            [self.spec.r_rotor_out_m + pad, y_max + pad],
        ];

        let radial_spec = RadialBridgeSpec {
            center: [0.0, 0.0],
            r_outer: self.spec.r_rotor_out_m,
            theta_min: -half_sector * 0.98,
            theta_max: half_sector * 0.98,
            n_angles: 65,
            min_bridge_m: self.spec.dfm.min_outer_bridge_m,
            max_depth_m: (0.25 * (self.spec.r_rotor_out_m - self.spec.r_rotor_in_m))
                .max(2.0 * self.spec.dfm.min_outer_bridge_m),
        };
        let (meas_bridge_m, _) = sample_radial_bridge_2d(&eff_iron, radial_spec);

        // Pass `radial_bridge: None` so `evaluate_dfm_multi_2d` does not re-sample the outer
        // bridge or overwrite `report.min_wall_m` (checked separately against `min_web_m`).
        let dfm_spec = DfmSpec {
            min_wall_m: Some(self.spec.dfm.min_web_m),
            min_curvature_radius_m: Some(self.spec.dfm.min_curvature_radius_m),
            check_islands: true,
            check_trapped_voids: false,
            radial_bridge: None,
            grid_res_2d: self.spec.dfm.grid_res_2d,
            ..DfmSpec::default()
        };
        let report = evaluate_dfm_multi_2d(&lam_stack, eval_bbox, &dfm_spec, params_blend_k(&params));

        // Sampled SDF magnet containment + edge/corner clearances in [-hs, +hs].
        let geom_checks = check_magnet_containment_and_clearances(
            &params,
            &unrot,
            &eff_iron,
            self.spec.r_rotor_in_m,
            self.spec.r_rotor_out_m,
            half_sector,
            &self.spec.dfm,
        );

        let mag_mass_kg = self.spec.closed_form_magnet_mass_kg(&params);
        let island_violation = if report.disconnected_islands > 0 {
            report
                .violations
                .iter()
                .filter(|v| v.kind == DfmViolationKind::DisconnectedIsland)
                .map(|v| v.signed_violation)
                .fold(1.0, f64::max)
        } else {
            -(self.spec.dfm.min_web_m)
        };

        let constraints = vec![
            ConstraintMargin::ge(
                "radial_bridge_m",
                meas_bridge_m,
                self.spec.dfm.min_outer_bridge_m,
                "m",
            ),
            ConstraintMargin::ge(
                "center_post_m",
                geom_checks.min_center_post_m,
                self.spec.dfm.min_center_post_m,
                "m",
            ),
            ConstraintMargin::ge(
                "q_web_m",
                geom_checks.min_q_web_m,
                self.spec.dfm.min_web_m,
                "m",
            ),
            ConstraintMargin::ge(
                "inner_web_m",
                geom_checks.min_inner_clearance_m,
                self.spec.dfm.min_web_m,
                "m",
            ),
            ConstraintMargin::ge(
                "magnet_outer_margin_m",
                geom_checks.min_outer_pm_margin_m,
                self.spec.dfm.min_outer_bridge_m,
                "m",
            ),
            ConstraintMargin::ge(
                "magnet_pairwise_clearance_m",
                geom_checks.min_pair_clearance_m,
                self.spec.dfm.min_magnet_clearance_m,
                "m",
            ),
            ConstraintMargin::ge(
                "magnet_barrier_containment_m",
                geom_checks.min_sdf_containment_m,
                0.0,
                "m",
            ),
            ConstraintMargin::le("floating_islands", island_violation.max(0.0), 0.0, "m"),
            // Global minimum iron wall thickness across the lamination (includes the outer bridge,
            // which may be thinner than internal webs down to `min_outer_bridge_m`).
            ConstraintMargin::ge(
                "min_dfm_wall_m",
                report.min_wall_m.min(1.0),
                self.spec.dfm.min_outer_bridge_m.min(self.spec.dfm.min_web_m),
                "m",
            ),
        ];

        // Generate lightweight UI TopologySnapshot in [0, PI/p] stator-aligned coordinates.
        let snapshot = build_stage0_snapshot(&self.spec, &unrot, &eval_bbox, &self.opts, mag_mass_kg);

        let mut metrics = BTreeMap::new();
        metrics.insert("magnet_mass_kg".into(), mag_mass_kg);
        metrics.insert("radial_bridge_mm".into(), meas_bridge_m * 1e3);
        metrics.insert("center_post_mm".into(), geom_checks.min_center_post_m * 1e3);
        metrics.insert("q_web_mm".into(), geom_checks.min_q_web_m * 1e3);
        metrics.insert("magnet_containment_mm".into(), geom_checks.min_sdf_containment_m * 1e3);
        metrics.insert("min_wall_mm".into(), report.min_wall_m * 1e3);
        metrics.insert(
            "min_curvature_mm".into(),
            report.min_curvature_radius_m.min(1.0) * 1e3,
        );
        metrics.insert("disconnected_islands".into(), report.disconnected_islands as f64);

        let outcome = StageOutcome {
            objectives: BTreeMap::new(),
            objective_grads: BTreeMap::new(),
            constraints,
            constraint_grads: Vec::new(),
            metrics,
            snapshot: Some(snapshot),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        };
        Ok((outcome, params, mag_mass_kg))
    }

    fn run_stage1_stress(
        &self,
        mesh: &Mesh,
        sets: &SectorBoundarySets,
        load_model: MagnetLoadModel,
    ) -> Result<RotorStressResult, String> {
        let omega_over = self.spec.overspeed_rpm * RPM;
        let bore_bc = match self.spec.bore_bc {
            BoreBcKind::SuppressRigidRotation => ShaftBoreBc::SuppressRigidRotation {
                low_boundary_node: sets.inner_arc_nodes[0],
            },
            BoreBcKind::Fixed => ShaftBoreBc::Fixed {
                nodes: sets.inner_arc_nodes.clone(),
            },
            BoreBcKind::ShrinkFitRadial { interference_m } => ShaftBoreBc::ShrinkFitRadial {
                nodes: sets.inner_arc_nodes.clone(),
                radial_interference_m: interference_m,
            },
        };
        let cyc = CyclicSymmetry {
            n_sectors: self.spec.n_poles(),
            pairs: sets.periodic_pairs.clone(),
            dofs_per_node: 2,
        };
        let cfg = RotorStressConfig {
            iron_regions: &[ROTOR_REG_IRON],
            magnet_regions: &[ROTOR_REG_MAGNET],
            omega_rad_s: omega_over,
            lamination: RotorMaterialSpec {
                e_pa: self.spec.rotor_lam_e_pa,
                nu: self.spec.rotor_lam_nu,
                rho_kg_m3: self.spec.rotor_lam_rho_kg_m3,
                yield_pa: self.spec.rotor_yield_pa,
                thickness_m: self.spec.stack_length_m,
                plane: PlaneKind::Stress,
            },
            magnet: MagnetMaterialSpec {
                e_pa: 150e9,
                nu: 0.25,
                rho_kg_m3: self.spec.pm_rho_kg_m3,
            },
            bore_bc,
            cyclic: Some(&cyc),
            load_model,
            ks_rho: 12.0,
            solver: SolidSolverOptions::default(),
        };
        solve_rotor_centrifugal_stress(mesh, &cfg)
    }

    fn build_rotor_em_model(
        &self,
        mesh: &Mesh,
        sets: &SectorBoundarySets,
        params: &IpmRotorParams,
        pm_temp_c: f64,
    ) -> Result<Fem2dModel, String> {
        let mut model = Fem2dModel::new(mesh.clone(), self.spec.stack_length_m)?;
        let mut steel = MagMaterial::preset(&self.spec.steel_material);
        steel.k_stack = self.spec.steel_k_stack;
        model.set_region(
            ROTOR_REG_IRON,
            RegionProp2D {
                mat: steel,
                sigma_override: Some(0.0),
                temp_c: 80.0,
                pm_dir: None,
                j_src: 0.0,
            },
        );
        model.set_region(ROTOR_REG_BARRIER, RegionProp2D::default());
        model.set_region(ROTOR_REG_AIRGAP, RegionProp2D::default());

        let pm_mat = MagMaterial {
            name: "PM".into(),
            bh: BhCurve::linear(self.spec.pm_spec.mu_rec),
            sigma: self.spec.pm_sigma_s_m,
            alpha_r: 0.0,
            t_ref: self.spec.pm_spec.t_ref,
            k_stack: 1.0,
            pm: Some(self.spec.pm_spec.clone()),
        };
        model.set_region(
            ROTOR_REG_MAGNET,
            RegionProp2D {
                mat: pm_mat,
                sigma_override: Some(0.0),
                temp_c: pm_temp_c,
                pm_dir: None,
                j_src: 0.0,
            },
        );

        let dirs = compute_rotor_elem_pm_dirs(mesh, params, self.spec.half_sector_rad());
        model.set_elem_pm_dirs(dirs)?;

        // Bore flux-barrier Dirichlet A_z = 0 and radial anti-periodic symmetry across [0, PI/p].
        let bore_u32: Vec<u32> = sets.inner_arc_nodes.iter().map(|&n| n as u32).collect();
        let bore_vals = vec![0.0; bore_u32.len()];
        model.add_bc(Bc2D::Dirichlet {
            nodes: bore_u32,
            values: bore_vals,
        });
        let master: Vec<u32> = sets.periodic_pairs.iter().map(|&(m, _)| m as u32).collect();
        let slave: Vec<u32> = sets.periodic_pairs.iter().map(|&(_, s)| s as u32).collect();
        model.add_bc(Bc2D::Periodic {
            master,
            slave,
            anti: true,
        });
        model.prepare()?;
        Ok(model)
    }

    fn build_sliding_model(&self, rotor_em: Fem2dModel, rotor_sets: &SectorBoundarySets) -> SlidingModel2D {
        let iface = SlidingInterface {
            geom: SlidingGeometry::Circular {
                center: [0.0, 0.0],
                radius: self.spec.r_gap_mid_m(),
                period_rad: self.spec.sector_span_rad(),
                anti_periodic: true,
            },
            stator_edges: self.stator_gap_edges.clone(),
            rotor_edges: rotor_sets.outer_arc_edges.clone(),
        };
        let mut sm = SlidingModel2D::new(self.stator_fem.clone(), rotor_em, iface);
        let _ = sm.prepare();
        sm
    }

    fn eval_dq_point_averaged(
        &self,
        model: &mut SlidingModel2D,
        id: f64,
        iq: f64,
        angles: &[f64],
        compute_losses: bool,
        check_demag: bool,
    ) -> Result<DqSolveSummary, String> {
        let p = self.spec.pole_pairs as f64;
        let sym = self.spec.n_poles() as f64;
        let r_gap_mid = self.spec.r_gap_mid_m();
        let dr_r = r_gap_mid - self.spec.r_rotor_out_m;
        let dr_s = self.spec.r_stator_in_m - r_gap_mid;

        let n_ang = angles.len().max(1);
        let omega_ref = (self.spec.speed_max_rpm * RPM * 0.35).max(50.0);
        let mut psi_d_vec = Vec::with_capacity(n_ang);
        let mut psi_q_vec = Vec::with_capacity(n_ang);
        let mut t_vec = Vec::with_capacity(n_ang);
        let mut bx_r_hist: Vec<Vec<[f64; 2]>> = if compute_losses {
            Vec::with_capacity(n_ang)
        } else {
            Vec::new()
        };
        let mut last_sol: Option<(f64, SlidingSolution)> = None;
        let mut st_core_w = 0.0_f64;
        let mut min_demag_margin_pct = f64::INFINITY;
        let mut max_demag_area_frac = 0.0_f64;

        for (ang_idx, &shift) in angles.iter().enumerate() {
            // Pole-0 d-axis is aligned at theta_mech = PI/(2p) => theta_e0 = PI/2 + p * shift.
            let th_e = 0.5 * PI + p * shift;
            let mut cur = [0.0_f64; 3];
            for m in 0..3 {
                let ang = th_e - (m as f64) * (TAU / 3.0);
                cur[m] = id * ang.cos() - iq * ang.sin();
            }
            let sol = model.solve_static(shift, &cur, &[])?;

            // Full-motor phase flux linkages equal 2p * (1-pole belt flux linkage), transformed
            // via amplitude-invariant Clarke-Park at electrical angle th_e.
            let pa = sym * sol.stator.winding_flux_linkage[0];
            let pb = sym * sol.stator.winding_flux_linkage[1];
            let pc = sym * sol.stator.winding_flux_linkage[2];
            let alpha = (2.0 / 3.0) * (pa - 0.5 * pb - 0.5 * pc);
            let beta = (2.0 / 3.0) * (0.5 * 3.0_f64.sqrt() * (pb - pc));
            let (s, c) = th_e.sin_cos();
            psi_d_vec.push(alpha * c + beta * s);
            psi_q_vec.push(-alpha * s + beta * c);

            let tr = arkkio_torque_2d(
                &model.rotor,
                &sol.rotor,
                [0.0, 0.0],
                self.spec.r_rotor_out_m,
                r_gap_mid,
                Some(&[ROTOR_REG_AIRGAP]),
                sym,
            )?;
            let ts = arkkio_torque_2d(
                &model.stator,
                &sol.stator,
                [0.0, 0.0],
                r_gap_mid,
                self.spec.r_stator_in_m,
                Some(&[STATOR_REG_AIR]),
                sym,
            )?;
            let t_avg = (tr * dr_r + ts * dr_s) / (dr_r + dr_s).max(1e-12);
            t_vec.push(t_avg);

            if compute_losses {
                st_core_w += self.estimate_stator_core_loss_w(&sol.stator.elem_b, omega_ref);
                bx_r_hist.push(sol.rotor.elem_b.clone());
            }
            if check_demag {
                let (margin_pct, area_frac) = compute_pm_demag_metrics(
                    &model.rotor,
                    &sol.rotor.elem_h,
                    &self.spec.pm_spec,
                    self.spec.pm_temp_c,
                );
                min_demag_margin_pct = min_demag_margin_pct.min(margin_pct);
                max_demag_area_frac = max_demag_area_frac.max(area_frac);
            } else if ang_idx + 1 == n_ang {
                last_sol = Some((shift, sol));
            }
        }

        let (stator_core_loss_w, rotor_loss_w) = if compute_losses {
            (
                st_core_w / n_ang as f64,
                self.estimate_rotor_slot_harmonic_loss_w(
                    &model.rotor,
                    &bx_r_hist,
                    angles,
                    omega_ref,
                ),
            )
        } else {
            (0.0, 0.0)
        };
        if check_demag && !min_demag_margin_pct.is_finite() {
            min_demag_margin_pct = 100.0;
        }

        Ok(DqSolveSummary {
            psi_d_angles: psi_d_vec,
            psi_q_angles: psi_q_vec,
            torque_angles: t_vec,
            stator_core_loss_w,
            rotor_loss_w,
            omega_ref_rad_s: omega_ref,
            min_demag_margin_pct,
            max_demag_area_frac,
            last_sol,
        })
    }

    fn estimate_stator_core_loss_w(&self, elem_b: &[[f64; 2]], omega_mech: f64) -> f64 {
        let fe = self.spec.pole_pairs as f64 * omega_mech.abs() / TAU;
        if fe <= 0.0 || self.stator_canonical_cells.is_empty() {
            return 0.0;
        }
        let kc = lamination_kc(self.spec.steel_sigma_s_m, self.spec.lamination_thickness_m);
        let q_slots = self.spec.slots_per_pole();
        if self.stator_slot_sincos.len() < q_slots {
            return 0.0;
        }
        let n_wave = 2 * q_slots + 1;
        let t_period = 1.0 / fe;
        let t_wave: Vec<f64> = (0..n_wave)
            .map(|k| t_period * (k as f64) / (2 * q_slots) as f64)
            .collect();
        let sym_vol_scale =
            self.spec.n_poles() as f64 * self.spec.steel_k_stack * self.spec.stack_length_m;

        let mut bx_wave = vec![0.0; n_wave];
        let mut by_wave = vec![0.0; n_wave];
        let mut total_w = 0.0_f64;

        for cell in &self.stator_canonical_cells {
            if cell.slot_equivalents.len() < q_slots {
                continue;
            }
            for s in 0..q_slots {
                let b = elem_b[cell.slot_equivalents[s]];
                let (sin_s, cos_s) = self.stator_slot_sincos[s];
                // Rotate global Cartesian flux vector by -s * slot_pitch into the s = 0 local tooth frame.
                let bx_loc = b[0] * cos_s + b[1] * sin_s;
                let by_loc = -b[0] * sin_s + b[1] * cos_s;
                bx_wave[s] = bx_loc;
                by_wave[s] = by_loc;
                // Anti-periodic second half-cycle across pole pitch in the canonical local frame.
                bx_wave[q_slots + s] = -bx_loc;
                by_wave[q_slots + s] = -by_loc;
            }
            bx_wave[2 * q_slots] = bx_wave[0];
            by_wave[2 * q_slots] = by_wave[0];

            let (phx, pcx, pex) = bertotti_waveform_power_density(
                self.spec.core_kh,
                kc,
                self.spec.core_ke,
                self.spec.core_alpha,
                &t_wave,
                &bx_wave,
            );
            let (phy, pcy, pey) = bertotti_waveform_power_density(
                self.spec.core_kh,
                kc,
                self.spec.core_ke,
                self.spec.core_alpha,
                &t_wave,
                &by_wave,
            );
            let p_dens = phx + pcx + pex + phy + pcy + pey;
            total_w += p_dens * cell.area_sum_m2 * sym_vol_scale;
        }
        total_w
    }

    fn estimate_rotor_slot_harmonic_loss_w(
        &self,
        rotor: &Fem2dModel,
        elem_b_hist: &[Vec<[f64; 2]>],
        angles: &[f64],
        omega_mech: f64,
    ) -> f64 {
        if elem_b_hist.len() < 2 || elem_b_hist.len() != angles.len() || omega_mech.abs() <= 1e-6 {
            return 0.0;
        }
        let slot_pitch = TAU / self.spec.n_slots.max(1) as f64;
        let dt_slot = slot_pitch / omega_mech.abs();
        let n_hist = elem_b_hist.len();
        let mut t_grid = Vec::with_capacity(n_hist);
        for &ang in angles {
            t_grid.push(ang / omega_mech.abs());
        }
        if t_grid.windows(2).any(|w| w[1] <= w[0]) {
            return 0.0;
        }
        let mut intervals: Vec<(usize, usize, f64)> = Vec::with_capacity(n_hist);
        for k in 0..n_hist - 1 {
            let dt = t_grid[k + 1] - t_grid[k];
            if dt > 0.0 {
                intervals.push((k, k + 1, dt));
            }
        }
        let dt_wrap = (t_grid[0] + dt_slot) - t_grid[n_hist - 1];
        if dt_wrap > 1e-12 * dt_slot {
            intervals.push((n_hist - 1, 0, dt_wrap));
        }
        let t_span: f64 = intervals.iter().map(|&(_, _, dt)| dt).sum();

        let kc_steel = lamination_kc(self.spec.steel_sigma_s_m, self.spec.lamination_thickness_m);
        let sym_poles = self.spec.n_poles() as f64;
        let l_stk = self.spec.stack_length_m;
        let w_pm = self.spec.pm_eddy_width_m.max(1e-4);

        let mut total_w = 0.0_f64;
        for (ei, elem) in rotor.elems.iter().enumerate() {
            let rid = rotor.mesh.elem_region_of(ei);
            if rid != ROTOR_REG_IRON && rid != ROTOR_REG_MAGNET {
                continue;
            }
            let p0 = rotor.nodes[elem[0]];
            let p1 = rotor.nodes[elem[1]];
            let p2 = rotor.nodes[elem[2]];
            let area = 0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])).abs();
            if area <= 1e-18 {
                continue;
            }
            if rid == ROTOR_REG_IRON {
                // Slot-harmonic B ripple fluctuation in rotor surface/bridges.
                let b0 = elem_b_hist[0][ei];
                let mut bx_min = b0[0];
                let mut bx_max = b0[0];
                let mut by_min = b0[1];
                let mut by_max = b0[1];
                for hist in elem_b_hist.iter().skip(1) {
                    let b = hist[ei];
                    bx_min = bx_min.min(b[0]);
                    bx_max = bx_max.max(b[0]);
                    by_min = by_min.min(b[1]);
                    by_max = by_max.max(b[1]);
                }
                let d_amp = 0.5 * ((bx_max - bx_min).powi(2) + (by_max - by_min).powi(2)).sqrt();
                let f_slot = 1.0 / dt_slot;
                let p_dens = bertotti_power_density(
                    self.spec.core_kh * 0.25,
                    kc_steel,
                    self.spec.core_ke * 0.25,
                    self.spec.core_alpha,
                    f_slot,
                    d_amp,
                );
                total_w += p_dens * area * l_stk * self.spec.steel_k_stack * sym_poles;
            } else if t_span > 0.0 {
                // Classical resistance-limited rectangular block eddy loss (1/12) sigma w^2 <(dB/dt)^2>
                // integrated over all periodic intervals including the wrap segment (0 -> n_hist - 1).
                let mut dbdt2_acc = 0.0_f64;
                for &(ka, kb, dt) in &intervals {
                    let b_a = elem_b_hist[ka][ei];
                    let b_b = elem_b_hist[kb][ei];
                    let dbdt2 = ((b_b[0] - b_a[0]) / dt).powi(2) + ((b_b[1] - b_a[1]) / dt).powi(2);
                    dbdt2_acc += dbdt2 * dt;
                }
                let mean_dbdt2 = dbdt2_acc / t_span;
                let p_pm = (1.0 / 12.0) * self.spec.pm_sigma_s_m * w_pm * w_pm * mean_dbdt2;
                total_w += p_pm * area * l_stk * sym_poles;
            }
        }
        total_w
    }

    fn build_machine_lut(
        &self,
        rotor_em: &Fem2dModel,
        rotor_sets: &SectorBoundarySets,
        n_angles: usize,
        id_n: usize,
        iq_n: usize,
        cancel: &AtomicBool,
    ) -> Result<MachineLut, String> {
        let imax = self.spec.limits.i_max;
        let id_n = id_n.max(3);
        let iq_n = iq_n.max(3);
        let n_ang = n_angles.max(1);
        let slot_pitch = TAU / self.spec.n_slots.max(1) as f64;
        let angles: Vec<f64> = (0..n_ang)
            .map(|k| slot_pitch * (k as f64) / (n_ang as f64))
            .collect();

        // Adaptive id grid spanning [-I_max, +0.15*I_max] containing 0.0 near the interior.
        let mut id_grid: Vec<f64> = (0..id_n)
            .map(|i| -imax + (1.15 * imax) * (i as f64) / (id_n - 1) as f64)
            .collect();
        if !id_grid.iter().any(|&v| v.abs() < 1e-6 * imax) {
            id_grid.push(0.0);
            id_grid.sort_by(|a, b| a.total_cmp(b));
        }

        let iq_pos: Vec<f64> = (0..iq_n)
            .map(|j| imax * (j as f64) / (iq_n - 1) as f64)
            .collect();

        let base_sliding = self.build_sliding_model(rotor_em.clone(), rotor_sets);
        let jobs: Vec<(usize, usize)> = (0..id_grid.len())
            .flat_map(|ii| (0..iq_pos.len()).map(move |jj| (ii, jj)))
            .collect();

        let solved: Vec<Result<((usize, usize), DqSolveSummary), String>> = jobs
            .par_iter()
            .map_init(
                || base_sliding.clone(),
                |model, &(ii, jj)| {
                    if cancel.load(Ordering::Relaxed) {
                        return Err("cancelled during MachineLut FEA sweep".into());
                    }
                    let summ = self.eval_dq_point_averaged(
                        model,
                        id_grid[ii],
                        iq_pos[jj],
                        &angles,
                        true,
                        false,
                    )?;
                    Ok(((ii, jj), summ))
                },
            )
            .collect();

        let nd = id_grid.len();
        let nq_full = 2 * iq_n - 1;
        let mut iq_grid = Vec::with_capacity(nq_full);
        for j in (1..iq_n).rev() {
            iq_grid.push(-iq_pos[j]);
        }
        iq_grid.extend_from_slice(&iq_pos);

        let mut psi_d = vec![vec![vec![0.0; n_ang]; nq_full]; nd];
        let mut psi_q = vec![vec![vec![0.0; n_ang]; nq_full]; nd];
        let mut torque = vec![vec![vec![0.0; n_ang]; nq_full]; nd];
        let mut stator_core_loss_w = vec![vec![0.0; nq_full]; nd];
        let mut rotor_loss_w = vec![vec![0.0; nq_full]; nd];
        let mut winding_ac_loss_w = vec![vec![0.0; nq_full]; nd];

        let mut omega_ref = (self.spec.speed_max_rpm * RPM * 0.35).max(50.0);
        let r_slot_active = self.spec.hairpin.slot_active_dc_resistance_ohm(&self.spec);
        let fe_ref = self.spec.pole_pairs as f64 * omega_ref / TAU;
        let fr_ref = self
            .spec
            .hairpin
            .dowell_ac_factor(fe_ref, self.stator_slot_width_m);

        for item in solved {
            let ((ii, jj_pos), summ) = item?;
            omega_ref = summ.omega_ref_rad_s;
            let j_pos = (iq_n - 1) + jj_pos;
            let id_v = id_grid[ii];
            let iq_v = iq_pos[jj_pos];
            let i2 = id_v * id_v + iq_v * iq_v;
            // Excess AC winding loss only (DC copper loss 1.5*Rs*I^2 is added by MotorDrive).
            let p_ac = ((fr_ref - 1.0).max(0.0)) * 1.5 * r_slot_active * i2;

            psi_d[ii][j_pos] = summ.psi_d_angles.clone();
            psi_q[ii][j_pos] = summ.psi_q_angles.clone();
            torque[ii][j_pos] = summ.torque_angles.clone();
            stator_core_loss_w[ii][j_pos] = summ.stator_core_loss_w;
            rotor_loss_w[ii][j_pos] = summ.rotor_loss_w;
            winding_ac_loss_w[ii][j_pos] = p_ac;

            if jj_pos > 0 {
                // Odd-q / even-d mirror symmetry across pole d-axis for symmetric V-IPM rotors.
                let j_neg = (iq_n - 1) - jj_pos;
                psi_d[ii][j_neg] = summ.psi_d_angles;
                psi_q[ii][j_neg] = summ.psi_q_angles.into_iter().map(|v| -v).collect();
                torque[ii][j_neg] = summ.torque_angles.into_iter().map(|v| -v).collect();
                stator_core_loss_w[ii][j_neg] = summ.stator_core_loss_w;
                rotor_loss_w[ii][j_neg] = summ.rotor_loss_w;
                winding_ac_loss_w[ii][j_neg] = p_ac;
            }
        }

        let lut = MachineLut {
            domain: self.spec.name.clone(),
            pole_pairs: self.spec.pole_pairs as i32,
            angles_rad: angles,
            id_grid,
            iq_grid,
            psi_d,
            psi_q,
            torque,
            stator_core_loss_w,
            rotor_loss_w,
            winding_ac_loss_w,
            loss_ref_speed_rad_s: omega_ref,
            core_loss_speed_exp: 1.6,
        };
        lut.validate()?;
        Ok(lut)
    }

    fn run_stage2_checks(
        &self,
        rotor_em: &Fem2dModel,
        rotor_sets: &SectorBoundarySets,
        n_angles: usize,
        cancel: &AtomicBool,
    ) -> Result<Stage2Report, String> {
        let slot_pitch = TAU / self.spec.n_slots.max(1) as f64;
        let n_ang = n_angles.max(1);
        let angles: Vec<f64> = (0..n_ang)
            .map(|k| slot_pitch * (k as f64) / (n_ang as f64))
            .collect();
        let imax = self.spec.limits.i_max;
        let rs = self.spec.hairpin.dc_phase_resistance_ohm(&self.spec);
        let vmax = self.spec.limits.v_max();
        let we_max = self.spec.pole_pairs as f64 * self.spec.speed_max_rpm * RPM;

        let base_model = self.build_sliding_model(rotor_em.clone(), rotor_sets);

        // Build a compact 4x3 (id, iq) mini-grid plus worst-case (-I_max, 0) demagnetization point.
        // Using MappedMachine + MotorDrive::torque_envelope resolves narrow high-speed field-weakening
        // / MTPV voltage ellipses continuously without coarse ray-angle quantization errors.
        let id_sub = [-imax, -0.70 * imax, -0.35 * imax, 0.0];
        let iq_pos_sub = [0.15 * imax, 0.55 * imax, imax];
        let mut jobs: Vec<(usize, usize)> = Vec::with_capacity(13);
        for ii in 0..id_sub.len() {
            for jj in 0..iq_pos_sub.len() {
                jobs.push((ii, jj));
            }
        }
        // Sentinel index (usize::MAX, 0) represents pure -d-axis demagnetization at (-I_max, 0).
        jobs.push((usize::MAX, 0));

        let solved: Vec<Result<((usize, usize), DqSolveSummary), String>> = jobs
            .par_iter()
            .map_init(
                || base_model.clone(),
                |model, &(ii, jj)| {
                    if cancel.load(Ordering::Relaxed) {
                        return Err("cancelled in Stage 2 EM check".into());
                    }
                    let is_demag = ii == usize::MAX;
                    let (id, iq) = if is_demag {
                        (-imax, 0.0)
                    } else {
                        (id_sub[ii], iq_pos_sub[jj])
                    };
                    let summ =
                        self.eval_dq_point_averaged(model, id, iq, &angles, false, is_demag)?;
                    Ok(((ii, jj), summ))
                },
            )
            .collect();

        let mut mini_psi_d = vec![vec![vec![0.0; n_ang]; 6]; 4];
        let mut mini_psi_q = vec![vec![vec![0.0; n_ang]; 6]; 4];
        let mut mini_torque = vec![vec![vec![0.0; n_ang]; 6]; 4];
        let mut best_discrete_t = f64::NEG_INFINITY;
        let mut best_discrete_fw_t = 0.0_f64;
        let mut peak_sol: Option<(f64, SlidingSolution)> = None;
        let mut demag_summary: Option<DqSolveSummary> = None;

        for item in solved {
            let ((ii, jj_pos), summ) = item?;
            if ii == usize::MAX {
                demag_summary = Some(summ);
                continue;
            }
            let t_mean = summ.torque_angles.iter().sum::<f64>() / summ.torque_angles.len() as f64;
            let pd = summ.psi_d_angles.iter().sum::<f64>() / summ.psi_d_angles.len() as f64;
            let pq = summ.psi_q_angles.iter().sum::<f64>() / summ.psi_q_angles.len() as f64;
            let (id, iq) = (id_sub[ii], iq_pos_sub[jj_pos]);
            let i_amp = id.hypot(iq);
            let v_amp = (rs * id - we_max * pq).hypot(rs * iq + we_max * pd);

            if i_amp <= imax * 1.001 && t_mean > best_discrete_t {
                best_discrete_t = t_mean;
                peak_sol = summ.last_sol.clone();
            }
            if i_amp <= imax * 1.001 && v_amp <= vmax {
                best_discrete_fw_t = best_discrete_fw_t.max(t_mean);
            }

            let j_pos = 3 + jj_pos;
            let j_neg = 2 - jj_pos;
            mini_psi_d[ii][j_pos] = summ.psi_d_angles.clone();
            mini_psi_q[ii][j_pos] = summ.psi_q_angles.clone();
            mini_torque[ii][j_pos] = summ.torque_angles.clone();
            mini_psi_d[ii][j_neg] = summ.psi_d_angles;
            mini_psi_q[ii][j_neg] = summ.psi_q_angles.into_iter().map(|v| -v).collect();
            mini_torque[ii][j_neg] = summ.torque_angles.into_iter().map(|v| -v).collect();
        }

        let iq_sub = vec![
            -iq_pos_sub[2],
            -iq_pos_sub[1],
            -iq_pos_sub[0],
            iq_pos_sub[0],
            iq_pos_sub[1],
            iq_pos_sub[2],
        ];
        let mini_lut = MachineLut {
            domain: self.spec.name.clone(),
            pole_pairs: self.spec.pole_pairs as i32,
            angles_rad: angles,
            id_grid: id_sub.to_vec(),
            iq_grid: iq_sub,
            psi_d: mini_psi_d,
            psi_q: mini_psi_q,
            torque: mini_torque,
            stator_core_loss_w: Vec::new(),
            rotor_loss_w: Vec::new(),
            winding_ac_loss_w: Vec::new(),
            loss_ref_speed_rad_s: 0.0,
            core_loss_speed_exp: 1.6,
        };

        let (peak_torque_nm, max_speed_torque_nm) = if let Ok(mapped) = MappedMachine::from_lut(mini_lut) {
            let pmsm = PmsmSpec {
                pole_pairs: self.spec.pole_pairs as f64,
                rs,
                machine: MachineKind::Mapped(mapped),
                k_hyst: 0.0,
                k_eddy: 0.0,
                t_coulomb: self.spec.t_coulomb,
                b_visc: self.spec.b_visc,
            };
            let drive = MotorDrive::new(pmsm, self.spec.limits.clone());
            let t0 = (drive.torque_envelope(0.0).1 - drive.friction_torque(0.0)).max(0.0);
            let w_max = self.spec.speed_max_rpm * RPM;
            let tw = (drive.torque_envelope(w_max).1 - drive.friction_torque(w_max)).max(0.0);
            (t0.max(best_discrete_t), tw.max(best_discrete_fw_t))
        } else {
            (best_discrete_t, best_discrete_fw_t)
        };

        let demag_summ =
            demag_summary.ok_or_else(|| "missing hot demagnetization field solution".to_string())?;
        let min_demag_margin_pct = demag_summ.min_demag_margin_pct;
        let demag_area_frac = demag_summ.max_demag_area_frac;

        Ok(Stage2Report {
            peak_torque_nm,
            max_speed_torque_nm,
            min_demag_margin_pct,
            demag_area_frac,
            peak_sol,
        })
    }

    /// High-fidelity post-optimization candidate verification using quadratic `Tri6` rotor elements,
    /// active-set unilateral gap contact ([`MagnetLoadModel::ActiveSetGapContact`]), denser EM
    /// LUT sweep, and the complete 1800-s UN GTR No. 15 WLTC Class 3b [`simulate_drive_cycle`].
    pub fn verify_candidate_high_fidelity(
        &self,
        theta: &[f64],
        cancel: &AtomicBool,
    ) -> Result<MotorHighFidelityReport, String> {
        let (stage0, params, magnet_mass_kg) = self.run_stage0(theta)?;
        let h_fine = 0.75 * self.opts.rotor_mesh_size_m;
        let (rotor_tri6, rotor_sets) = self.build_rotor_mesh_and_sets(
            &params,
            ElemShape::Tri6,
            h_fine,
            (self.opts.rotor_n_arc * 3 / 2).max(48),
            (self.opts.rotor_n_rad * 3 / 2).max(12),
            (self.opts.rotor_refine_passes + 1).min(7),
            cancel,
        )?;
        let stress = self.run_stage1_stress(
            &rotor_tri6,
            &rotor_sets,
            MagnetLoadModel::ActiveSetGapContact {
                penalty_factor: 100.0,
                max_iters: 25,
            },
        )?;
        let rotor_em =
            self.build_rotor_em_model(&rotor_tri6, &rotor_sets, &params, self.spec.pm_temp_c)?;
        let stg2_angles = (self.opts.n_angles + 2).clamp(5, 6);
        let stg2 = self.run_stage2_checks(&rotor_em, &rotor_sets, stg2_angles, cancel)?;
        let lut = self.build_machine_lut(
            &rotor_em,
            &rotor_sets,
            (self.opts.n_angles + 2).max(7),
            (self.opts.id_grid_n + 2).max(7),
            (self.opts.iq_grid_n + 1).max(6),
            cancel,
        )?;
        let pmsm = PmsmSpec {
            pole_pairs: self.spec.pole_pairs as f64,
            rs: self.spec.hairpin.dc_phase_resistance_ohm(&self.spec),
            machine: MachineKind::Mapped(MappedMachine::from_lut(lut)?),
            k_hyst: 0.0,
            k_eddy: 0.0,
            t_coulomb: self.spec.t_coulomb,
            b_visc: self.spec.b_visc,
        };
        let drive = MotorDrive::new(pmsm, self.spec.limits.clone());
        let eff_map = compute_map(
            &drive,
            &EffMapSettings {
                speed_max_rpm: self.spec.speed_max_rpm,
                n_speed: 37,
                n_torque: 31,
            },
        )?;
        let wltc_full = simulate_drive_cycle(&self.cached_wltc_cycle, &self.spec.vehicle, &eff_map)?;

        Ok(MotorHighFidelityReport {
            stage0,
            stress,
            wltc_full,
            eff_map,
            magnet_mass_kg,
            peak_torque_nm: stg2.peak_torque_nm,
            max_speed_torque_nm: stg2.max_speed_torque_nm,
            min_demag_margin_pct: stg2.min_demag_margin_pct,
            demag_area_frac: stg2.demag_area_frac,
        })
    }

    /// Renders a full-360° (`2 * pole_pairs` poles) 2D cross-section [`TopologySnapshot`] at
    /// `128 x 128` resolution and a watertight 3D extruded rotor lamination stack
    /// [`crate::topopt::SurfaceMeshPreview`] for candidate `theta`.
    ///
    /// Populates:
    /// - Full-360° `primary_field` (`motor_cross_section_360`) showing rotor lamination iron
    ///   (with shaft bore, keyway notch, and safe axial cooling/lightening ducts), V-shaped
    ///   permanent magnets, flux barriers, air gap, slotted stator teeth/yoke, and hairpin
    ///   winding slots;
    /// - Full-360° replicated `overlay_fields`: `"rotor_stress_mpa"` (overspeed centrifugal von
    ///   Mises stress [MPa]) and `"b_mag_t"` (magnetic flux density magnitude `|B|` [T]);
    /// - Full-360° engineering `contours` (`rotor_iron`, `magnets`, `stator_iron`,
    ///   `stator_winding`) and `annotations_2d`;
    /// - Crisp watertight 3D rotor lamination stack `snap.mesh_3d` extruded over
    ///   `stack_length_m.min(0.06)` [m] with smooth vertex normals and mapped centrifugal von
    ///   Mises stress [MPa] vertex coloring, plus `snap.extrusion_thickness_m = Some(stack_length_m)`.
    pub fn render_full_motor_snapshot_and_3d(&self, theta: &[f64], snap: &mut TopologySnapshot) {
        let Ok(params) = self.spec.theta_to_rotor_params(theta) else {
            return;
        };
        let n_poles = self.spec.n_poles();
        let sector_span = self.spec.sector_span_rad();
        let half_sector = self.spec.half_sector_rad();
        let r_in = self.spec.r_rotor_in_m;
        let r_out = self.spec.r_rotor_out_m;
        let r_st_in = self.spec.r_stator_in_m;
        let r_st_out = self.spec.r_stator_out_m;
        let n_slots = self.spec.n_slots.max(6);
        let slot_pitch_full = TAU / n_slots as f64;

        // Preserve any existing 1-pole overlays before replacing `snap` dimensions with full 360°.
        let prev_bbox = snap.bbox_2d;
        let prev_nx = snap.grid_nx;
        let prev_ny = snap.grid_ny;
        let prev_b_mag = snap.overlay_fields.get("b_mag_t").cloned();
        let prev_vm = snap
            .overlay_fields
            .get("von_mises_mpa")
            .or_else(|| snap.overlay_fields.get("rotor_stress_mpa"))
            .cloned();

        // Stator slot dimensions matching `build_cached_stator_model`.
        let slot_depth = (r_st_out - r_st_in) * self.spec.hairpin.slot_depth_frac.clamp(0.25, 0.70);
        let r_yoke_in = r_st_in + slot_depth;
        let r_slot_in = r_st_in + self.spec.hairpin.slot_lip_m.clamp(0.0, 0.3 * slot_depth);
        let slot_w =
            (r_st_in * slot_pitch_full * self.spec.hairpin.slot_open_frac.clamp(0.25, 0.72))
                .max(0.001);
        let slot_open_w = (0.55 * slot_w).max(0.0008);
        let slot_h = (r_yoke_in - r_slot_in).max(0.002);
        let r_slot_mid = 0.5 * (r_slot_in + r_yoke_in);

        // Full-360° rotor implicit components rotated by `+half_sector` so Pole-0 sits on [0, PI/p].
        let unrot = build_rotor_sdf_components(&params);
        let cutouts_unrot = ipm_rotor_engineering_cutouts_2d(&params);
        let barriers_rot = Implicit2D::Rotate {
            inner: Box::new(unrot.barriers.clone()),
            angle_rad: half_sector,
        };
        let cutouts_rot = Implicit2D::Rotate {
            inner: Box::new(cutouts_unrot),
            angle_rad: half_sector,
        };
        let magnets_rot = unrot.magnets.as_ref().map(|m| Implicit2D::Rotate {
            inner: Box::new(m.clone()),
            angle_rad: half_sector,
        });

        // Full-360° slotted stator SDF via exact n_slots PolarArray.
        let slot_box_0 = Implicit2D::OrientedRect {
            center: [r_slot_mid, 0.0],
            half_extents: [0.5 * slot_h, 0.5 * slot_w],
            angle_rad: 0.0,
        };
        let stator_slots_360 = Implicit2D::Rotate {
            inner: Box::new(Implicit2D::PolarArray {
                inner: Box::new(slot_box_0),
                n: n_slots,
            }),
            angle_rad: 0.5 * slot_pitch_full,
        };
        let stator_openings_360 = if self.spec.hairpin.slot_lip_m > 1e-5 {
            let r_open_mid = 0.5 * (r_st_in + r_slot_in);
            let h_open = (r_slot_in - r_st_in) + 0.0004;
            let open_box_0 = Implicit2D::OrientedRect {
                center: [r_open_mid, 0.0],
                half_extents: [0.5 * h_open, 0.5 * slot_open_w],
                angle_rad: 0.0,
            };
            Some(Implicit2D::Rotate {
                inner: Box::new(Implicit2D::PolarArray {
                    inner: Box::new(open_box_0),
                    n: n_slots,
                }),
                angle_rad: 0.5 * slot_pitch_full,
            })
        } else {
            None
        };

        // Run a fast 1-pole rotor centrifugal stress solve (and optional no-load EM |B| solve)
        // so both the 2D overlays and the 3D rotor lamination stack carry physical field values.
        let cancel = AtomicBool::new(false);
        let rotor_mesh_and_sets = self
            .build_rotor_mesh_and_sets(
                &params,
                ElemShape::Tri3,
                self.opts.rotor_mesh_size_m,
                self.opts.rotor_n_arc,
                self.opts.rotor_n_rad,
                self.opts.rotor_refine_passes,
                &cancel,
            )
            .ok();

        let mut rotor_elem_vm_mpa: Option<Vec<f64>> = None;
        let mut rotor_node_vm_mpa: Option<Vec<f64>> = None;
        let mut rotor_elem_b_mag: Option<Vec<f64>> = None;
        let mut stator_elem_b_mag: Option<Vec<f64>> = None;

        if let Some((ref rmesh, ref rsets)) = rotor_mesh_and_sets {
            if let Ok(sres) =
                self.run_stage1_stress(rmesh, rsets, MagnetLoadModel::NoTensionRadialTransfer)
            {
                let elem_mpa: Vec<f64> = sres.elem_von_mises.iter().map(|&v| v * 1e-6).collect();
                rotor_node_vm_mpa = Some(average_tri_scalar_to_nodes_2d(rmesh, &elem_mpa));
                rotor_elem_vm_mpa = Some(elem_mpa);
                snap.summary_metrics
                    .insert("max_von_mises_mpa".into(), sres.max_von_mises_pa * 1e-6);
                snap.summary_metrics
                    .insert("p99_von_mises_mpa".into(), sres.p99_von_mises_pa * 1e-6);
            }
            if let Ok(rotor_em) =
                self.build_rotor_em_model(rmesh, rsets, &params, self.spec.pm_temp_c)
            {
                let mut sliding = self.build_sliding_model(rotor_em, rsets);
                if let Ok(sol) = sliding.solve_static(0.0, &[0.0, 0.0, 0.0], &[]) {
                    rotor_elem_b_mag = Some(
                        sol.rotor
                            .elem_b
                            .iter()
                            .map(|b| b[0].hypot(b[1]))
                            .collect(),
                    );
                    stator_elem_b_mag = Some(
                        sol.stator
                            .elem_b
                            .iter()
                            .map(|b| b[0].hypot(b[1]))
                            .collect(),
                    );
                }
            }
        }

        // Build compact 2D triangle spatial buckets over Pole-0 meshes for fast O(1) pixel lookup.
        let rotor_tri_lookup = rotor_mesh_and_sets
            .as_ref()
            .map(|(rmesh, _)| TriMeshLookup2D::new(rmesh));
        let stator_tri_lookup = stator_elem_b_mag
            .as_ref()
            .map(|_| TriMeshLookup2D::new(&self.stator_fem.mesh));

        // 1. Rasterize full-360° 128x128 cross-section primary_field and physics overlays.
        const NX: usize = 128;
        const NY: usize = 128;
        let bbox_full = ([-r_st_out, -r_st_out], [r_st_out, r_st_out]);
        let mut primary_field = vec![0.0_f64; NX * NY];
        let mut rotor_sdf_field = vec![r_st_out; NX * NY];
        let mut stress_field = vec![0.0_f64; NX * NY];
        let mut bmag_field = vec![0.0_f64; NX * NY];
        let mut has_stress_vals = false;
        let mut has_bmag_vals = false;

        let sample_prev_grid = |grid: &[f64], pt: [f64; 2]| -> Option<f64> {
            if prev_nx < 2 || prev_ny < 2 || grid.len() < prev_nx * prev_ny {
                return None;
            }
            let sx = prev_bbox.1[0] - prev_bbox.0[0];
            let sy = prev_bbox.1[1] - prev_bbox.0[1];
            if sx <= 1e-12 || sy <= 1e-12 {
                return None;
            }
            let u = (pt[0] - prev_bbox.0[0]) / sx;
            let v = (pt[1] - prev_bbox.0[1]) / sy;
            if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
                return None;
            }
            let fx = u * (prev_nx - 1) as f64;
            let fy = v * (prev_ny - 1) as f64;
            let i0 = (fx.floor() as usize).min(prev_nx - 2);
            let j0 = (fy.floor() as usize).min(prev_ny - 2);
            let tx = fx - i0 as f64;
            let ty = fy - j0 as f64;
            let g00 = grid[j0 * prev_nx + i0];
            let g10 = grid[j0 * prev_nx + (i0 + 1)];
            let g01 = grid[(j0 + 1) * prev_nx + i0];
            let g11 = grid[(j0 + 1) * prev_nx + (i0 + 1)];
            let val = (g00 * (1.0 - tx) + g10 * tx) * (1.0 - ty)
                + (g01 * (1.0 - tx) + g11 * tx) * ty;
            Some(val)
        };

        for j in 0..NY {
            let y = -r_st_out + (2.0 * r_st_out) * j as f64 / (NY - 1) as f64;
            let row = j * NX;
            for i in 0..NX {
                let x = -r_st_out + (2.0 * r_st_out) * i as f64 / (NX - 1) as f64;
                let idx = row + i;
                let r = x.hypot(y);
                if r > r_st_out {
                    continue;
                }
                let pt = [x, y];
                let th = y.atan2(x).rem_euclid(TAU);
                let th_pole = th.rem_euclid(sector_span);
                let (sp, cp) = th_pole.sin_cos();
                let p_pole = [r * cp, r * sp];

                // Full-360° rotor lamination iron signed distance [m] (< 0 inside rotor iron).
                let ann_sdf = (r - r_out).max(r_in - r);
                let bar_sdf = barriers_rot.eval(pt);
                let cut_sdf = cutouts_rot.eval(pt);
                rotor_sdf_field[idx] = ann_sdf.max(-bar_sdf).max(-cut_sdf);

                // Material cross-section classification
                if r >= r_in && r <= r_out {
                    let in_cutout = cutouts_rot.eval(pt) <= 0.0;
                    let in_mag = magnets_rot.as_ref().is_some_and(|m| m.eval(pt) <= 0.0);
                    let in_bar = barriers_rot.eval(pt) <= 0.0;
                    if in_mag {
                        primary_field[idx] = 1.00;
                    } else if !in_bar && !in_cutout {
                        primary_field[idx] = 0.70;
                    }
                    // Centrifugal von Mises stress [MPa] in rotor iron
                    if !in_bar && !in_cutout && !in_mag {
                        let vm_opt = if let (Some(lu), Some(ev)) =
                            (rotor_tri_lookup.as_ref(), rotor_elem_vm_mpa.as_ref())
                        {
                            lu.locate(p_pole).and_then(|ei| ev.get(ei).copied())
                        } else {
                            prev_vm
                                .as_ref()
                                .and_then(|g| sample_prev_grid(g, p_pole))
                        };
                        if let Some(vm) = vm_opt
                            && vm.is_finite()
                            && vm > 0.0
                        {
                            stress_field[idx] = vm;
                            has_stress_vals = true;
                        }
                    }
                    // Rotor |B| [T]
                    let b_opt = if let (Some(lu), Some(eb)) =
                        (rotor_tri_lookup.as_ref(), rotor_elem_b_mag.as_ref())
                    {
                        lu.locate(p_pole).and_then(|ei| eb.get(ei).copied())
                    } else {
                        prev_b_mag
                            .as_ref()
                            .and_then(|g| sample_prev_grid(g, p_pole))
                    };
                    if let Some(bv) = b_opt
                        && bv.is_finite()
                        && bv > 0.0
                    {
                        bmag_field[idx] = bv;
                        has_bmag_vals = true;
                    }
                } else if r >= r_st_in && r <= r_st_out {
                    let in_slot = stator_slots_360.eval(pt) <= 0.0;
                    let in_open = stator_openings_360
                        .as_ref()
                        .is_some_and(|o| o.eval(pt) <= 0.0);
                    if in_slot {
                        primary_field[idx] = 0.82;
                    } else if !in_open {
                        primary_field[idx] = 0.55;
                    }
                    if let (Some(lu), Some(sb)) =
                        (stator_tri_lookup.as_ref(), stator_elem_b_mag.as_ref())
                        && let Some(ei) = lu.locate(p_pole)
                        && let Some(&bv) = sb.get(ei)
                        && bv.is_finite()
                        && bv > 0.0
                    {
                        bmag_field[idx] = bv;
                        has_bmag_vals = true;
                    }
                } else if r > r_out && r < r_st_in {
                    // Air gap |B| [T]
                    if let (Some(lu), Some(eb)) =
                        (rotor_tri_lookup.as_ref(), rotor_elem_b_mag.as_ref())
                        && let Some(ei) = lu.locate(p_pole)
                        && let Some(&bv) = eb.get(ei)
                        && bv.is_finite()
                    {
                        bmag_field[idx] = bv;
                        has_bmag_vals = true;
                    } else if let (Some(lu), Some(sb)) =
                        (stator_tri_lookup.as_ref(), stator_elem_b_mag.as_ref())
                        && let Some(ei) = lu.locate(p_pole)
                        && let Some(&bv) = sb.get(ei)
                        && bv.is_finite()
                    {
                        bmag_field[idx] = bv;
                        has_bmag_vals = true;
                    }
                }
            }
        }

        // 2. Build exact full-360° 2D contours (for 2D inspector + watertight 3D stack extrusion).
        let mut contours: Vec<ContourPoly> = Vec::new();
        let mut rotor_contours_2d: Vec<Contour2D> = Vec::new();

        // 2a. Outer rotor rim (CCW circle, 128 segments)
        let n_rim = 128usize;
        let outer_rim_pts: Vec<[f64; 2]> = (0..n_rim)
            .map(|k| {
                let a = TAU * (k as f64) / (n_rim as f64);
                [r_out * a.cos(), r_out * a.sin()]
            })
            .collect();
        rotor_contours_2d.push(Contour2D {
            points: outer_rim_pts.clone(),
            closed: true,
        });
        contours.push(ContourPoly {
            region: "rotor_iron".into(),
            closed: true,
            pts: outer_rim_pts,
        });

        // 2b. Inner shaft bore with keyway notch (CW hole loop)
        let key_half_w = (0.095 * r_in).clamp(0.0018, 0.0065);
        let key_depth = (0.065 * r_in)
            .clamp(0.0012, 0.0042)
            .min(0.18 * (r_out - r_in));
        let dth_key = (key_half_w / r_in.max(1e-4)).clamp(0.02, 0.25);
        let th_key_c = half_sector;
        let n_bore = 96usize;
        let mut bore_pts: Vec<[f64; 2]> = Vec::with_capacity(n_bore + 4);
        // Trace clockwise from `th_key_c - dth_key` down by `TAU - 2*dth_key` to `th_key_c + dth_key`.
        let arc_span = TAU - 2.0 * dth_key;
        for k in 0..=n_bore {
            let a = (th_key_c - dth_key) - arc_span * (k as f64) / (n_bore as f64);
            bore_pts.push([r_in * a.cos(), r_in * a.sin()]);
        }
        // Step radially outward along keyway notch at `th_key_c + dth_key` -> `th_key_c - dth_key`.
        let r_key_top = r_in + key_depth;
        let (sp_hi, cp_hi) = (th_key_c + dth_key).sin_cos();
        let (sp_lo, cp_lo) = (th_key_c - dth_key).sin_cos();
        bore_pts.push([r_key_top * cp_hi, r_key_top * sp_hi]);
        bore_pts.push([r_key_top * cp_lo, r_key_top * sp_lo]);
        rotor_contours_2d.push(Contour2D {
            points: bore_pts.clone(),
            closed: true,
        });
        contours.push(ContourPoly {
            region: "rotor_iron".into(),
            closed: true,
            pts: bore_pts,
        });

        // 2c. Extract Pole-0 flux-barrier hole loops cleanly & replicate across all `2 * p` poles.
        let r_safe_clip = (r_out - 0.45 * self.spec.dfm.min_outer_bridge_m.max(0.0005))
            .max(r_in + 0.002);
        let clip_disk = Implicit2D::Annulus {
            center: [0.0, 0.0],
            inner_radius: r_in + 0.0006,
            outer_radius: r_safe_clip,
        };
        let lo_wedge = Implicit2D::HalfPlane {
            point: [0.0, 0.0],
            normal: [0.0, -1.0],
        };
        let (ss_sp, cs_sp) = sector_span.sin_cos();
        let hi_wedge = Implicit2D::HalfPlane {
            point: [0.0, 0.0],
            normal: [-ss_sp, cs_sp],
        };
        let bar_pole0 = barriers_rot
            .clone()
            .intersect(clip_disk)
            .intersect(lo_wedge)
            .intersect(hi_wedge);
        let pad_p = 0.0015;
        let p0_xmin = (r_in * cs_sp).min(r_out * cs_sp).min(0.0) - pad_p;
        let p0_ymax = if sector_span >= 0.5 * PI {
            r_out + pad_p
        } else {
            r_out * ss_sp.max(0.0) + pad_p
        };
        let p0_bbox = [[p0_xmin, -pad_p], [r_out + pad_p, p0_ymax]];
        let raw_bar_loops = extract_contours_2d(&bar_pole0, p0_bbox, 84, 84, 0.0, 2);
        let mut bar_pole0_cw: Vec<Vec<[f64; 2]>> = Vec::new();
        for mut loop_c in raw_bar_loops {
            if !loop_c.closed || loop_c.points.len() < 4 {
                continue;
            }
            let area = loop_c.signed_area();
            if area.abs() < 1e-9 {
                continue;
            }
            // Convert to CW hole orientation (`signed_area < 0`).
            if area > 0.0 {
                loop_c.points.reverse();
            }
            bar_pole0_cw.push(loop_c.points);
        }

        // Compute safe cooling/lightening duct hole parameters via shared helper
        // (includes BSplinePocket clearance guard so contours and SDF match identically).
        let duct_opt = ipm_rotor_cooling_duct_circle(&params);

        // Precompute exact 4-corner magnet rectangles in Pole 0 (both V-legs across d-axis).
        let mut mag_pole0_polys: Vec<Vec<[f64; 2]>> = Vec::with_capacity(2 * params.magnets.len());
        let (sh_s, ch_s) = half_sector.sin_cos();
        for m in &params.magnets {
            let (st, ct) = m.center_theta_rad.clamp(0.0, half_sector).sin_cos();
            let c_loc = [m.center_r * ct, m.center_r * st];
            let (su, cu) = m.tilt_rad.sin_cos();
            let hx = 0.5 * m.length.abs();
            let hy = 0.5 * m.thickness.abs();
            let corners_loc = [
                [c_loc[0] - hx * cu + hy * su, c_loc[1] - hx * su - hy * cu],
                [c_loc[0] + hx * cu + hy * su, c_loc[1] + hx * su - hy * cu],
                [c_loc[0] + hx * cu - hy * su, c_loc[1] + hx * su + hy * cu],
                [c_loc[0] - hx * cu - hy * su, c_loc[1] - hx * su + hy * cu],
            ];
            // Upper half-pole leg (+y_loc) rotated by +half_sector into Pole 0
            let upper: Vec<[f64; 2]> = corners_loc
                .iter()
                .map(|p| [p[0] * ch_s - p[1] * sh_s, p[0] * sh_s + p[1] * ch_s])
                .collect();
            mag_pole0_polys.push(upper);
            // Mirrored lower half-pole leg (-y_loc) rotated by +half_sector into Pole 0
            let mut lower: Vec<[f64; 2]> = corners_loc
                .iter()
                .map(|p| {
                    let q = [p[0], -p[1]];
                    [q[0] * ch_s - q[1] * sh_s, q[0] * sh_s + q[1] * ch_s]
                })
                .collect();
            lower.reverse();
            mag_pole0_polys.push(lower);
        }

        // Replicate flux barriers, cooling ducts, and permanent magnets across all `2 * pole_pairs` poles.
        for pole in 0..n_poles {
            let ang = (pole as f64) * sector_span;
            let (sa, ca) = ang.sin_cos();
            let rot_pts = |pts: &[[f64; 2]]| -> Vec<[f64; 2]> {
                pts.iter()
                    .map(|p| [p[0] * ca - p[1] * sa, p[0] * sa + p[1] * ca])
                    .collect()
            };
            for bar in &bar_pole0_cw {
                let rpts = rot_pts(bar);
                rotor_contours_2d.push(Contour2D {
                    points: rpts.clone(),
                    closed: true,
                });
                contours.push(ContourPoly {
                    region: "rotor_iron".into(),
                    closed: true,
                    pts: rpts,
                });
            }
            if let Some((r_dc, r_d)) = duct_opt {
                let th_d = half_sector + ang;
                let dc = [r_dc * th_d.cos(), r_dc * th_d.sin()];
                const N_DUCT: usize = 20;
                // CW circle for internal cooling duct hole
                let dpts: Vec<[f64; 2]> = (0..N_DUCT)
                    .map(|k| {
                        let a = -TAU * (k as f64) / (N_DUCT as f64);
                        [dc[0] + r_d * a.cos(), dc[1] + r_d * a.sin()]
                    })
                    .collect();
                rotor_contours_2d.push(Contour2D {
                    points: dpts.clone(),
                    closed: true,
                });
                contours.push(ContourPoly {
                    region: "rotor_iron".into(),
                    closed: true,
                    pts: dpts,
                });
            }
            for mp in &mag_pole0_polys {
                contours.push(ContourPoly {
                    region: "magnets".into(),
                    closed: true,
                    pts: rot_pts(mp),
                });
            }
        }

        // 2d. Full-360° slotted stator lamination & hairpin winding slot contours.
        let stator_od_pts: Vec<[f64; 2]> = (0..128)
            .map(|k| {
                let a = TAU * (k as f64) / 128.0;
                [r_st_out * a.cos(), r_st_out * a.sin()]
            })
            .collect();
        contours.push(ContourPoly {
            region: "stator_iron".into(),
            closed: true,
            pts: stator_od_pts,
        });

        // Inner slotted stator bore (CW loop tracing every tooth tip and hairpin slot cavity).
        let dth_open = (0.5 * slot_open_w / r_st_in.max(1e-4)).min(0.40 * slot_pitch_full);
        let dth_slot_in = (0.5 * slot_w / r_slot_in.max(1e-4)).min(0.45 * slot_pitch_full);
        let dth_slot_out = (0.5 * slot_w / r_yoke_in.max(1e-4)).min(0.45 * slot_pitch_full);
        let mut stator_bore_pts: Vec<[f64; 2]> = Vec::with_capacity(n_slots * 8);
        for k in (0..n_slots).rev() {
            let th_c = (k as f64 + 0.5) * slot_pitch_full;
            let th_tooth_hi = (k as f64 + 1.0) * slot_pitch_full;
            // Tooth face arc midpoint -> slot opening edge (descending angle = CW)
            let a_mid = 0.5 * (th_tooth_hi + (th_c + dth_open));
            stator_bore_pts.push([r_st_in * a_mid.cos(), r_st_in * a_mid.sin()]);
            let a_o_hi = th_c + dth_open;
            let a_o_lo = th_c - dth_open;
            let a_s_hi = th_c + dth_slot_in;
            let a_s_lo = th_c - dth_slot_in;
            let a_y_hi = th_c + dth_slot_out;
            let a_y_lo = th_c - dth_slot_out;
            stator_bore_pts.push([r_st_in * a_o_hi.cos(), r_st_in * a_o_hi.sin()]);
            if self.spec.hairpin.slot_lip_m > 1e-5 {
                stator_bore_pts.push([r_slot_in * a_o_hi.cos(), r_slot_in * a_o_hi.sin()]);
            }
            stator_bore_pts.push([r_slot_in * a_s_hi.cos(), r_slot_in * a_s_hi.sin()]);
            stator_bore_pts.push([r_yoke_in * a_y_hi.cos(), r_yoke_in * a_y_hi.sin()]);
            stator_bore_pts.push([r_yoke_in * a_y_lo.cos(), r_yoke_in * a_y_lo.sin()]);
            stator_bore_pts.push([r_slot_in * a_s_lo.cos(), r_slot_in * a_s_lo.sin()]);
            if self.spec.hairpin.slot_lip_m > 1e-5 {
                stator_bore_pts.push([r_slot_in * a_o_lo.cos(), r_slot_in * a_o_lo.sin()]);
            }
            stator_bore_pts.push([r_st_in * a_o_lo.cos(), r_st_in * a_o_lo.sin()]);
        }
        contours.push(ContourPoly {
            region: "stator_iron".into(),
            closed: true,
            pts: stator_bore_pts,
        });

        // Hairpin winding slot rectangles across all `n_slots`.
        for k in 0..n_slots {
            let ang = (k as f64 + 0.5) * slot_pitch_full;
            let (sa, ca) = ang.sin_cos();
            let cx = r_slot_mid * ca;
            let cy = r_slot_mid * sa;
            let hx = 0.46 * slot_h;
            let hy = 0.46 * slot_w;
            let pts = vec![
                [cx - hx * ca + hy * sa, cy - hx * sa - hy * ca],
                [cx + hx * ca + hy * sa, cy + hx * sa - hy * ca],
                [cx + hx * ca - hy * sa, cy + hx * sa + hy * ca],
                [cx - hx * ca - hy * sa, cy - hx * sa + hy * ca],
            ];
            contours.push(ContourPoly {
                region: "stator_winding".into(),
                closed: true,
                pts,
            });
        }

        // 3. Extrude full-360° rotor iron contours to the true physical `stack_length_m` into a
        //    crisp watertight 3D rotor lamination stack with smooth normals + mapped centrifugal
        //    von Mises stress vertex coloring (so STL/3MF/OBJ/GLB, STEP, and surface area match).
        let stack_len_m = self.spec.stack_length_m.abs().max(0.004);
        let rotor_mesh_3d =
            extrude_contours_2d_to_mesh(&rotor_contours_2d, -0.5 * stack_len_m, 0.5 * stack_len_m);
        if !rotor_mesh_3d.tris.is_empty() {
            let stress_scalars = if let (Some((rmesh, _)), Some(node_vm)) =
                (rotor_mesh_and_sets.as_ref(), rotor_node_vm_mpa.as_ref())
            {
                let verts_vm = map_pole_nodal_stress_to_3d_verts(
                    rmesh,
                    node_vm,
                    sector_span,
                    &rotor_mesh_3d.verts,
                );
                (!verts_vm.is_empty()).then_some((verts_vm, "Von Mises Stress", "MPa"))
            } else {
                None
            };
            let label = format!("{} — 3D Rotor Stack", self.spec.name);
            let preview = build_surface_mesh_preview(
                &rotor_mesh_3d,
                [156, 168, 184, 255],
                label,
                stress_scalars,
            );
            snap.summary_metrics
                .insert("surface_area_m2".into(), rotor_mesh_3d.surface_area());
            snap.summary_metrics.insert(
                "watertight".into(),
                if rotor_mesh_3d.is_watertight_manifold() {
                    1.0
                } else {
                    0.0
                },
            );
            snap.mesh_3d = Some(preview);
        }

        // 4. Assemble updated full-360° snapshot fields & engineering annotations.
        let mut overlay_fields = BTreeMap::new();
        overlay_fields.insert("rotor_sdf_m".into(), rotor_sdf_field);
        if has_stress_vals {
            overlay_fields.insert("von_mises_mpa".into(), stress_field);
        }
        if has_bmag_vals {
            overlay_fields.insert("b_mag_t".into(), bmag_field);
        }

        snap.bbox_2d = bbox_full;
        snap.grid_nx = NX;
        snap.grid_ny = NY;
        snap.primary_field = primary_field;
        snap.primary_label = "motor_cross_section_360".into();
        snap.overlay_fields = overlay_fields;
        snap.contours = contours;
        snap.extrusion_thickness_m = Some(self.spec.stack_length_m);
        snap.annotations_2d = vec![
            TopOptAnnotation2D::PinHole {
                center: [0.0, 0.0],
                radius: r_in,
                keep_in_radius: None,
                label: "Shaft Bore".into(),
            },
            TopOptAnnotation2D::SymmetryAxis {
                a: [0.0, 0.0],
                b: [r_st_out * half_sector.cos(), r_st_out * half_sector.sin()],
                label: "Pole-0 d-axis".into(),
            },
            TopOptAnnotation2D::SymmetryAxis {
                a: [0.0, 0.0],
                b: [r_st_out, 0.0],
                label: "q-axis".into(),
            },
        ];
        snap.summary_metrics
            .insert("n_poles".into(), n_poles as f64);
        snap.summary_metrics
            .insert("n_slots".into(), n_slots as f64);
        snap.summary_metrics
            .insert("stack_length_m".into(), self.spec.stack_length_m);
        snap.summary_metrics
            .insert("r_rotor_out_m".into(), r_out);
        snap.summary_metrics
            .insert("r_stator_out_m".into(), r_st_out);
    }
}

/// Convenience wrapper that constructs a [`CachedStatorMotorHarness`] from `spec` with default
/// options and executes high-fidelity `Tri6` + `ActiveSetGapContact` + full 1800-s WLTC
/// verification on candidate `theta`.
pub fn verify_candidate_high_fidelity_from_spec(
    spec: &MotorTopOptSpec,
    theta: &[f64],
) -> Result<MotorHighFidelityReport, String> {
    let harness = CachedStatorMotorHarness::new(spec.clone(), MotorHarnessOptions::default())?;
    let cancel = AtomicBool::new(false);
    harness.verify_candidate_high_fidelity(theta, &cancel)
}

struct DqSolveSummary {
    psi_d_angles: Vec<f64>,
    psi_q_angles: Vec<f64>,
    torque_angles: Vec<f64>,
    stator_core_loss_w: f64,
    rotor_loss_w: f64,
    omega_ref_rad_s: f64,
    min_demag_margin_pct: f64,
    max_demag_area_frac: f64,
    last_sol: Option<(f64, SlidingSolution)>,
}

struct Stage2Report {
    peak_torque_nm: f64,
    max_speed_torque_nm: f64,
    min_demag_margin_pct: f64,
    demag_area_frac: f64,
    peak_sol: Option<(f64, SlidingSolution)>,
}

impl TopOptPhysics for CachedStatorMotorHarness {
    fn name(&self) -> &str {
        &self.spec.name
    }

    fn stages(&self) -> Vec<EvalStageSpec> {
        vec![
            EvalStageSpec {
                name: "Stage 0: SDF Stamping DFM & Magnet Mass".into(),
                nominal_ms: 0.5,
                gate: true,
            },
            EvalStageSpec {
                name: "Stage 1: Overspeed Centrifugal Cyclic Stress".into(),
                nominal_ms: 40.0,
                gate: true,
            },
            EvalStageSpec {
                name: "Stage 2: Peak Envelope & Hot Demagnetization".into(),
                nominal_ms: 250.0,
                gate: true,
            },
            EvalStageSpec {
                name: "Stage 3: MachineLut & WLTC Class 3b Efficiency".into(),
                nominal_ms: 900.0,
                gate: false,
            },
        ]
    }

    fn objective_specs(&self) -> Vec<(String, bool, String)> {
        vec![
            ("neg_wltc_eff_pct".into(), true, "%".into()),
            ("magnet_mass_kg".into(), true, "kg".into()),
        ]
    }

    fn var_bounds(&self) -> Vec<(String, f64, f64)> {
        self.spec.var_bounds()
    }

    fn baseline(&self) -> Option<Vec<f64>> {
        Some(self.spec.baseline_theta())
    }

    fn eval_stage(
        &self,
        stage_idx: usize,
        theta: &[f64],
        _need_grads: bool,
        state: &mut Box<dyn Any + Send>,
        cancel: &AtomicBool,
    ) -> Result<StageOutcome, String> {
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        if !state.is::<CandidateEvalState>() {
            *state = Box::new(CandidateEvalState::default());
        }
        let cache = state
            .downcast_mut::<CandidateEvalState>()
            .ok_or_else(|| "internal state downcast failure".to_string())?;

        if cache.theta != theta {
            *cache = CandidateEvalState {
                theta: theta.to_vec(),
                ..CandidateEvalState::default()
            };
        }

        let ensure_stage0 = |cache: &mut CandidateEvalState| -> Result<(StageOutcome, IpmRotorParams, f64), String> {
            let (out, params, mass) = self.run_stage0(theta)?;
            cache.rotor_params = Some(params.clone());
            cache.magnet_mass_kg = mass;
            Ok((out, params, mass))
        };

        let ensure_rotor_mesh = |cache: &mut CandidateEvalState| -> Result<(IpmRotorParams, Arc<Mesh>, SectorBoundarySets), String> {
            let params = match &cache.rotor_params {
                Some(p) => p.clone(),
                None => {
                    let p = self.spec.theta_to_rotor_params(theta)?;
                    cache.magnet_mass_kg = self.spec.closed_form_magnet_mass_kg(&p);
                    cache.rotor_params = Some(p.clone());
                    p
                }
            };
            if let (Some(mesh), Some(sets)) = (&cache.rotor_mesh, &cache.rotor_sets) {
                return Ok((params, Arc::clone(mesh), sets.clone()));
            }
            let (mesh, sets) = self.build_rotor_mesh_and_sets(
                &params,
                ElemShape::Tri3,
                self.opts.rotor_mesh_size_m,
                self.opts.rotor_n_arc,
                self.opts.rotor_n_rad,
                self.opts.rotor_refine_passes,
                cancel,
            )?;
            let arc_mesh = Arc::new(mesh);
            cache.rotor_mesh = Some(Arc::clone(&arc_mesh));
            cache.rotor_sets = Some(sets.clone());
            Ok((params, arc_mesh, sets))
        };

        let ensure_rotor_em =
            |cache: &mut CandidateEvalState| -> Result<(Arc<Mesh>, SectorBoundarySets, Fem2dModel), String> {
                let (params, mesh, sets) = ensure_rotor_mesh(cache)?;
                if let Some(em) = &cache.rotor_em {
                    return Ok((mesh, sets, em.clone()));
                }
                let em = self.build_rotor_em_model(&mesh, &sets, &params, self.spec.pm_temp_c)?;
                cache.rotor_em = Some(em.clone());
                Ok((mesh, sets, em))
            };

        match stage_idx {
            0 => {
                let (mut outcome, _, mass) = ensure_stage0(cache)?;
                outcome.objectives.insert("magnet_mass_kg".into(), mass);
                Ok(outcome)
            }
            1 => {
                let t0 = Instant::now();
                let (_, mesh, sets) = ensure_rotor_mesh(cache)?;
                let res = self.run_stage1_stress(
                    &mesh,
                    &sets,
                    MagnetLoadModel::NoTensionRadialTransfer,
                )?;
                let max_vm_mpa = res.max_von_mises_pa * 1e-6;
                let p99_vm_mpa = res.p99_von_mises_pa * 1e-6;
                let ks_vm_mpa = res.ks_von_mises_pa * 1e-6;
                let rad_exp_mm = res.radial_expansion_m * 1e3;

                let mut metrics = BTreeMap::new();
                metrics.insert("max_von_mises_mpa".into(), max_vm_mpa);
                metrics.insert("p99_von_mises_mpa".into(), p99_vm_mpa);
                metrics.insert("ks_von_mises_mpa".into(), ks_vm_mpa);
                metrics.insert("stress_safety_factor".into(), res.safety_factor);
                metrics.insert("radial_expansion_mm".into(), rad_exp_mm);

                let mut snapshot =
                    rasterize_mesh_scalar_snapshot(&self.spec, &mesh, &res.elem_von_mises, "von_mises_mpa", 1e-6, &self.opts);
                snapshot.summary_metrics = metrics.clone();

                let mut objectives = BTreeMap::new();
                objectives.insert("magnet_mass_kg".into(), cache.magnet_mass_kg);

                cache.stress = Some(res);

                Ok(StageOutcome {
                    objectives,
                    objective_grads: BTreeMap::new(),
                    // Stage 1 coarse Tri3 screening gates on volume-weighted 99th-percentile von Mises
                    // stress (`p99_von_mises_mpa`) so isolated contact-edge cut-triangle stress
                    // singularities do not cause spurious rejections, while exact `max_von_mises_pa`
                    // is checked during quadratic `Tri6` `verify_candidate_high_fidelity`.
                    constraints: vec![ConstraintMargin::le(
                        "p99_von_mises_mpa",
                        p99_vm_mpa,
                        self.spec.sigma_allow_mpa,
                        "MPa",
                    )],
                    constraint_grads: Vec::new(),
                    metrics,
                    snapshot: Some(snapshot),
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                })
            }
            2 => {
                let t0 = Instant::now();
                let (mesh, sets, rotor_em) = ensure_rotor_em(cache)?;
                let stg2_angles = self.opts.n_angles.clamp(1, 2);
                let stg2 = self.run_stage2_checks(&rotor_em, &sets, stg2_angles, cancel)?;

                cache.peak_torque_nm = stg2.peak_torque_nm;
                cache.max_speed_torque_nm = stg2.max_speed_torque_nm;
                cache.min_demag_margin_pct = stg2.min_demag_margin_pct;
                cache.demag_area_frac = stg2.demag_area_frac;

                let mut metrics = BTreeMap::new();
                metrics.insert("peak_torque_nm".into(), stg2.peak_torque_nm);
                metrics.insert("max_speed_torque_nm".into(), stg2.max_speed_torque_nm);
                metrics.insert("min_demag_margin_pct".into(), stg2.min_demag_margin_pct);
                metrics.insert("demag_area_frac".into(), stg2.demag_area_frac);

                let snapshot = stg2.peak_sol.as_ref().map(|(_, sol)| {
                    let elem_b_mag: Vec<f64> =
                        sol.rotor.elem_b.iter().map(|b| b[0].hypot(b[1])).collect();
                    let mut snap = rasterize_mesh_scalar_snapshot(
                        &self.spec,
                        &mesh,
                        &elem_b_mag,
                        "b_mag_t",
                        1.0,
                        &self.opts,
                    );
                    snap.summary_metrics = metrics.clone();
                    snap
                });
                cache.sliding_sol_peak = stg2.peak_sol;

                let mut objectives = BTreeMap::new();
                objectives.insert("magnet_mass_kg".into(), cache.magnet_mass_kg);

                Ok(StageOutcome {
                    objectives,
                    objective_grads: BTreeMap::new(),
                    constraints: vec![
                        ConstraintMargin::ge(
                            "peak_torque_nm",
                            stg2.peak_torque_nm,
                            self.spec.target_peak_torque_nm,
                            "N*m",
                        ),
                        ConstraintMargin::ge(
                            "max_speed_torque_nm",
                            stg2.max_speed_torque_nm,
                            self.spec.target_max_speed_torque_nm,
                            "N*m",
                        ),
                        ConstraintMargin::ge(
                            "min_demag_margin_pct",
                            stg2.min_demag_margin_pct,
                            self.spec.min_demag_margin_pct,
                            "%",
                        ),
                    ],
                    constraint_grads: Vec::new(),
                    metrics,
                    snapshot,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                })
            }
            3 => {
                let t0 = Instant::now();
                let (_mesh, sets, rotor_em) = ensure_rotor_em(cache)?;
                let lut = self.build_machine_lut(
                    &rotor_em,
                    &sets,
                    self.opts.n_angles,
                    self.opts.id_grid_n,
                    self.opts.iq_grid_n,
                    cancel,
                )?;
                let rs = self.spec.hairpin.dc_phase_resistance_ohm(&self.spec);
                let pmsm = PmsmSpec {
                    pole_pairs: self.spec.pole_pairs as f64,
                    rs,
                    machine: MachineKind::Mapped(MappedMachine::from_lut(lut)?),
                    // Core and excess AC losses reside in MachineLut; zero here prevents double counting.
                    k_hyst: 0.0,
                    k_eddy: 0.0,
                    t_coulomb: self.spec.t_coulomb,
                    b_visc: self.spec.b_visc,
                };
                let drive = MotorDrive::new(pmsm, self.spec.limits.clone());

                let mut metrics = BTreeMap::new();
                let (wltc_eff_pct, unmet_wheel_wh, limited_s, motor_loss_wh) =
                    if self.spec.use_full_wltc_in_stage3 {
                        let eff_map = compute_map(
                            &drive,
                            &EffMapSettings {
                                speed_max_rpm: self.spec.speed_max_rpm,
                                n_speed: self.opts.effmap_n_speed,
                                n_torque: self.opts.effmap_n_torque,
                            },
                        )?;
                        metrics.insert("map_peak_torque_nm".into(), eff_map.peak_torque);
                        metrics.insert("map_peak_power_kw".into(), eff_map.peak_power_w * 1e-3);
                        metrics.insert("map_peak_eff_pct".into(), eff_map.peak_efficiency * 100.0);
                        let full = simulate_drive_cycle(
                            &self.cached_wltc_cycle,
                            &self.spec.vehicle,
                            &eff_map,
                        )?;
                        (
                            100.0 * full.mean_motor_efficiency,
                            full.unmet_wheel_wh,
                            full.limited_s,
                            full.motor_loss_wh,
                        )
                    } else {
                        let rop = eval_wltc_rop_from_drive(&self.wltc_rops, &drive);
                        let peak_torque_0 =
                            (drive.torque_envelope(0.0).1 - drive.friction_torque(0.0)).max(0.0);
                        metrics.insert("map_peak_torque_nm".into(), peak_torque_0);
                        (
                            rop.mean_motor_eff_pct,
                            rop.unmet_wheel_wh,
                            rop.limited_s,
                            rop.loss_energy_wh,
                        )
                    };

                let mut objectives = BTreeMap::new();
                objectives.insert("neg_wltc_eff_pct".into(), -wltc_eff_pct);
                objectives.insert("magnet_mass_kg".into(), cache.magnet_mass_kg);

                metrics.insert("wltc_eff_pct".into(), wltc_eff_pct);
                metrics.insert("unmet_wheel_wh".into(), unmet_wheel_wh);
                metrics.insert("limited_s".into(), limited_s);
                metrics.insert("motor_loss_wh".into(), motor_loss_wh);
                metrics.insert("magnet_mass_kg".into(), cache.magnet_mass_kg);

                Ok(StageOutcome {
                    objectives,
                    objective_grads: BTreeMap::new(),
                    constraints: vec![ConstraintMargin::le(
                        "unmet_wheel_wh",
                        unmet_wheel_wh,
                        0.0,
                        "Wh",
                    )],
                    constraint_grads: Vec::new(),
                    metrics,
                    snapshot: None,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                })
            }
            other => Err(format!("invalid MotorTopOpt stage index {other}")),
        }
    }
}

// =================================================================================================
// Rotor/Stator Geometry, Mesh Extraction & Diagnostic Helpers
// =================================================================================================

struct RotorSdfParts {
    iron_annulus: Implicit2D,
    barriers: Implicit2D,
    magnets: Option<Implicit2D>,
    bbox: [[f64; 2]; 2],
}

#[inline]
fn params_blend_k(params: &IpmRotorParams) -> f64 {
    match &params.barrier_mode {
        IpmBarrierMode::MmvCapsules { blend_k, .. } => blend_k.abs(),
        IpmBarrierMode::BSplinePocket { blend_k, .. } => blend_k.abs(),
    }
}

fn build_rotor_sdf_components(params: &IpmRotorParams) -> RotorSdfParts {
    let multi = ipm_rotor_sector_implicit(params);
    let iron_annulus = Implicit2D::Annulus {
        center: [0.0, 0.0],
        inner_radius: params.r_inner.abs().max(0.001),
        outer_radius: params.r_outer.abs().max(0.005),
    };
    let barriers = multi.regions[1].sdf.clone();
    let magnets = multi.regions.get(2).map(|r| r.sdf.clone());
    let bbox = multi.regions[0].bbox;
    RotorSdfParts {
        iron_annulus,
        barriers,
        magnets,
        bbox,
    }
}

struct GeomChecks {
    min_center_post_m: f64,
    min_q_web_m: f64,
    min_inner_clearance_m: f64,
    min_outer_pm_margin_m: f64,
    min_pair_clearance_m: f64,
    min_sdf_containment_m: f64,
}

fn check_magnet_containment_and_clearances(
    params: &IpmRotorParams,
    unrot: &RotorSdfParts,
    eff_iron: &Implicit2D,
    r_inner: f64,
    r_outer: f64,
    half_sector: f64,
    dfm: &RotorDfmSpec,
) -> GeomChecks {
    let mut min_center_post = f64::INFINITY;
    let mut min_q_web = f64::INFINITY;
    let mut min_inner_clr = f64::INFINITY;
    let mut min_outer_margin = f64::INFINITY;
    let mut min_pair_clr = dfm.min_magnet_clearance_m * 2.0;
    let mut min_sdf_contain = f64::INFINITY;

    let (sh_sec, ch_sec) = half_sector.sin_cos();
    let mut boxes: Vec<([f64; 2], f64, f64, f64)> = Vec::with_capacity(params.magnets.len());
    for m in &params.magnets {
        let (st, ct) = m.center_theta_rad.sin_cos();
        let c = [m.center_r * ct, m.center_r * st];
        let hx = 0.5 * m.length.abs();
        let hy = 0.5 * m.thickness.abs();
        let (su, cu) = m.tilt_rad.sin_cos();
        let u = [cu, su];
        let n = [-su, cu];

        // Sample magnet corners, edge midpoints, and interior (7x5 grid) so curved bore/rim
        // intersections and iron-magnet SDF overlaps (e.g. curved BSplineVShape pockets) are caught.
        const NX: usize = 7;
        const NY: usize = 5;
        for ix in 0..NX {
            let sx = -1.0 + 2.0 * (ix as f64) / ((NX - 1) as f64);
            for iy in 0..NY {
                let sy = -1.0 + 2.0 * (iy as f64) / ((NY - 1) as f64);
                let p = [
                    c[0] + sx * hx * u[0] + sy * hy * n[0],
                    c[1] + sx * hx * u[1] + sy * hy * n[1],
                ];
                let r = p[0].hypot(p[1]);
                min_inner_clr = min_inner_clr.min(r - r_inner);
                min_outer_margin = min_outer_margin.min(r_outer - r);
                // Distance across y = 0 pole symmetry plane to the mirrored V-leg.
                min_center_post = min_center_post.min(2.0 * p[1]);
                // Signed perpendicular clearance to pole boundary ray theta = +half_sector.
                let q_dist = p[0] * sh_sec - p[1] * ch_sec;
                min_q_web = min_q_web.min(2.0 * q_dist);

                let phi_bar = unrot.barriers.eval(p);
                let phi_iron = eff_iron.eval(p);
                let phi_ann = unrot.iron_annulus.eval(p);
                let contain_p = (-phi_bar).min(phi_iron).min(-phi_ann);
                min_sdf_contain = min_sdf_contain.min(contain_p);
            }
        }
        boxes.push((c, hx, hy, m.tilt_rad));
    }

    // Also include explicit MMV end-pocket capsules when checking center-post and q-axis webs.
    if let IpmBarrierMode::MmvCapsules { capsules, .. } = &params.barrier_mode {
        for cap in capsules {
            let r_c = cap.radius.abs();
            for p in [cap.a, cap.b] {
                min_center_post = min_center_post.min(2.0 * (p[1] - r_c));
                let q_dist = p[0] * sh_sec - p[1] * ch_sec - r_c;
                min_q_web = min_q_web.min(2.0 * q_dist);
            }
        }
    }

    for i in 0..boxes.len() {
        for j in (i + 1)..boxes.len() {
            let d = obb_conservative_gap_2d(boxes[i], boxes[j]);
            min_pair_clr = min_pair_clr.min(d);
        }
    }
    if boxes.is_empty() {
        min_center_post = 0.0;
        min_q_web = 0.0;
        min_inner_clr = 0.0;
        min_outer_margin = 0.0;
        min_sdf_contain = 0.0;
    } else if min_sdf_contain > -1e-9 && min_sdf_contain < 0.0 {
        // Snap floating-point roundoff on zero-clearance boundary faces cleanly to zero.
        min_sdf_contain = 0.0;
    }

    GeomChecks {
        min_center_post_m: min_center_post,
        min_q_web_m: min_q_web,
        min_inner_clearance_m: min_inner_clr,
        min_outer_pm_margin_m: min_outer_margin,
        min_pair_clearance_m: min_pair_clr,
        min_sdf_containment_m: min_sdf_contain,
    }
}

fn obb_conservative_gap_2d(a: ([f64; 2], f64, f64, f64), b: ([f64; 2], f64, f64, f64)) -> f64 {
    let mut axes = Vec::with_capacity(4);
    for &ang in &[a.3, b.3] {
        let (s, c) = ang.sin_cos();
        axes.push([c, s]);
        axes.push([-s, c]);
    }
    let d = [b.0[0] - a.0[0], b.0[1] - a.0[1]];
    let proj_r = |box_hx: f64, box_hy: f64, ang: f64, ax: [f64; 2]| {
        let (s, c) = ang.sin_cos();
        box_hx * (ax[0] * c + ax[1] * s).abs() + box_hy * (-ax[0] * s + ax[1] * c).abs()
    };
    let mut max_sep = f64::NEG_INFINITY;
    for ax in axes {
        let dist = (d[0] * ax[0] + d[1] * ax[1]).abs();
        let ra = proj_r(a.1, a.2, a.3, ax);
        let rb = proj_r(b.1, b.2, b.3, ax);
        max_sep = max_sep.max(dist - (ra + rb));
    }
    max_sep
}

fn build_stage0_snapshot(
    spec: &MotorTopOptSpec,
    unrot: &RotorSdfParts,
    unrot_bbox: &[[f64; 2]; 2],
    opts: &MotorHarnessOptions,
    mag_mass_kg: f64,
) -> TopologySnapshot {
    let hs = spec.half_sector_rad();
    let eff_iron = Implicit2D::Subtract {
        a: Box::new(unrot.iron_annulus.clone()),
        b: Box::new(unrot.barriers.clone()),
    };
    let iron_rot = Implicit2D::Rotate {
        inner: Box::new(eff_iron.clone()),
        angle_rad: hs,
    };
    let mut contours = Vec::new();
    for c in extract_contours_2d(&iron_rot, rotate_bbox(*unrot_bbox, hs), 56, 56, 0.0, 2) {
        contours.push(ContourPoly {
            region: "rotor_iron".into(),
            closed: c.closed,
            pts: c.points,
        });
    }
    if let Some(mags) = &unrot.magnets {
        let mags_rot = Implicit2D::Rotate {
            inner: Box::new(mags.clone()),
            angle_rad: hs,
        };
        for c in extract_contours_2d(&mags_rot, rotate_bbox(*unrot_bbox, hs), 48, 48, 0.0, 2) {
            contours.push(ContourPoly {
                region: "magnets".into(),
                closed: c.closed,
                pts: c.points,
            });
        }
    }

    let snap_bbox = ([0.0, 0.0], [spec.r_rotor_out_m, spec.r_rotor_out_m * spec.sector_span_rad().sin()]);
    let nx = opts.snapshot_nx.max(16);
    let ny = opts.snapshot_ny.max(16);
    let mut phi = Vec::with_capacity(nx * ny);
    for j in 0..ny {
        let y = snap_bbox.0[1] + (snap_bbox.1[1] - snap_bbox.0[1]) * j as f64 / (ny - 1) as f64;
        for i in 0..nx {
            let x = snap_bbox.0[0] + (snap_bbox.1[0] - snap_bbox.0[0]) * i as f64 / (nx - 1) as f64;
            phi.push(iron_rot.eval([x, y]));
        }
    }
    let mut summary_metrics = BTreeMap::new();
    summary_metrics.insert("magnet_mass_kg".into(), mag_mass_kg);

    TopologySnapshot {
        bbox_2d: snap_bbox,
        grid_nx: nx,
        grid_ny: ny,
        primary_field: phi,
        primary_label: "rotor_sdf_m".into(),
        overlay_fields: BTreeMap::new(),
        contours,
        summary_metrics,
        mesh_3d: None,
        annotations_2d: Vec::new(),
        extrusion_thickness_m: Some(spec.stack_length_m),
        cad_assembly_id: None,
        volume_field_3d: None,
        annotations_3d: Vec::new(),
    }
}

fn rotate_bbox(bb: [[f64; 2]; 2], ang: f64) -> [[f64; 2]; 2] {
    let (s, c) = ang.sin_cos();
    let corners = [
        [bb[0][0], bb[0][1]],
        [bb[1][0], bb[0][1]],
        [bb[1][0], bb[1][1]],
        [bb[0][0], bb[1][1]],
    ];
    let mut min_p = [f64::INFINITY; 2];
    let mut max_p = [f64::NEG_INFINITY; 2];
    for p in corners {
        let q = [p[0] * c - p[1] * s, p[0] * s + p[1] * c];
        min_p[0] = min_p[0].min(q[0]);
        min_p[1] = min_p[1].min(q[1]);
        max_p[0] = max_p[0].max(q[0]);
        max_p[1] = max_p[1].max(q[1]);
    }
    [min_p, max_p]
}

fn rasterize_mesh_scalar_snapshot(
    spec: &MotorTopOptSpec,
    mesh: &Mesh,
    elem_vals: &[f64],
    label: &str,
    scale: f64,
    opts: &MotorHarnessOptions,
) -> TopologySnapshot {
    let nx = opts.snapshot_nx.max(16);
    let ny = opts.snapshot_ny.max(16);
    let span = spec.sector_span_rad();
    let r_out = spec.r_rotor_out_m;
    let bbox = ([0.0, 0.0], [r_out, r_out * span.sin()]);
    let x0 = bbox.0[0];
    let x1 = bbox.1[0];
    let y0 = bbox.0[1];
    let y1 = bbox.1[1];
    let xs: Vec<f64> = (0..nx)
        .map(|i| x0 + (x1 - x0) * i as f64 / (nx - 1) as f64)
        .collect();
    let ys: Vec<f64> = (0..ny)
        .map(|j| y0 + (y1 - y0) * j as f64 / (ny - 1) as f64)
        .collect();
    let inv_dx = (nx - 1) as f64 / (x1 - x0).max(1e-12);
    let inv_dy = (ny - 1) as f64 / (y1 - y0).max(1e-12);

    let mut grid = vec![0.0_f64; nx * ny];
    let mut filled = vec![false; nx * ny];

    for (ei, el) in mesh.elems.iter().enumerate() {
        let p0 = mesh.nodes[el[0] as usize];
        let p1 = mesh.nodes[el[1] as usize];
        let p2 = mesh.nodes[el[2] as usize];
        let tx_min = p0[0].min(p1[0]).min(p2[0]);
        let tx_max = p0[0].max(p1[0]).max(p2[0]);
        let ty_min = p0[1].min(p1[1]).min(p2[1]);
        let ty_max = p0[1].max(p1[1]).max(p2[1]);

        let i_lo = (((tx_min - 1e-8 - x0) * inv_dx).floor() as isize).max(0);
        let i_hi = (((tx_max + 1e-8 - x0) * inv_dx).ceil() as isize).min((nx - 1) as isize);
        let j_lo = (((ty_min - 1e-8 - y0) * inv_dy).floor() as isize).max(0);
        let j_hi = (((ty_max + 1e-8 - y0) * inv_dy).ceil() as isize).min((ny - 1) as isize);
        if i_lo > i_hi || j_lo > j_hi {
            continue;
        }

        let val = elem_vals.get(ei).copied().unwrap_or(0.0) * scale;
        let a = [p0[0], p0[1]];
        let b = [p1[0], p1[1]];
        let c = [p2[0], p2[1]];
        for j in (j_lo as usize)..=(j_hi as usize) {
            let y = ys[j];
            let row = j * nx;
            for i in (i_lo as usize)..=(i_hi as usize) {
                let idx = row + i;
                if filled[idx] {
                    continue;
                }
                if point_in_tri([xs[i], y], a, b, c) {
                    grid[idx] = val;
                    filled[idx] = true;
                }
            }
        }
    }

    let mut overlay = BTreeMap::new();
    overlay.insert(label.into(), grid.clone());
    TopologySnapshot {
        bbox_2d: bbox,
        grid_nx: nx,
        grid_ny: ny,
        primary_field: grid,
        primary_label: label.into(),
        overlay_fields: overlay,
        contours: Vec::new(),
        summary_metrics: BTreeMap::new(),
        mesh_3d: None,
        annotations_2d: Vec::new(),
        extrusion_thickness_m: Some(spec.stack_length_m),
        cad_assembly_id: None,
        volume_field_3d: None,
        annotations_3d: Vec::new(),
    }
}

#[inline]
fn point_in_tri(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let d1 = (p[0] - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (p[1] - b[1]);
    let d2 = (p[0] - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (p[1] - c[1]);
    let d3 = (p[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (p[1] - a[1]);
    let has_neg = (d1 < -1e-12) || (d2 < -1e-12) || (d3 < -1e-12);
    let has_pos = (d1 > 1e-12) || (d2 > 1e-12) || (d3 > 1e-12);
    !(has_neg && has_pos)
}

/// Compact 2D uniform-grid triangle acceleration structure for fast point-in-element queries
/// over a 1-pole rotor or stator `Tri3`/`Tri6` mesh.
struct TriMeshLookup2D {
    origin: [f64; 2],
    inv_dx: f64,
    inv_dy: f64,
    nx: usize,
    ny: usize,
    cells: Vec<Vec<usize>>,
    tris: Vec<([f64; 2], [f64; 2], [f64; 2])>,
}

impl TriMeshLookup2D {
    fn new(mesh: &Mesh) -> Self {
        let mut x_min = f64::INFINITY;
        let mut x_max = f64::NEG_INFINITY;
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        let mut tris = Vec::with_capacity(mesh.elems.len());
        for el in &mesh.elems {
            if el.len() < 3 {
                tris.push(([0.0, 0.0], [0.0, 0.0], [0.0, 0.0]));
                continue;
            }
            let a = [mesh.nodes[el[0] as usize][0], mesh.nodes[el[0] as usize][1]];
            let b = [mesh.nodes[el[1] as usize][0], mesh.nodes[el[1] as usize][1]];
            let c = [mesh.nodes[el[2] as usize][0], mesh.nodes[el[2] as usize][1]];
            for p in [a, b, c] {
                x_min = x_min.min(p[0]);
                x_max = x_max.max(p[0]);
                y_min = y_min.min(p[1]);
                y_max = y_max.max(p[1]);
            }
            tris.push((a, b, c));
        }
        if !x_min.is_finite() {
            return Self {
                origin: [0.0, 0.0],
                inv_dx: 1.0,
                inv_dy: 1.0,
                nx: 1,
                ny: 1,
                cells: vec![Vec::new()],
                tris,
            };
        }
        let nx = 24usize;
        let ny = 24usize;
        let dx = ((x_max - x_min).max(1e-9)) / nx as f64;
        let dy = ((y_max - y_min).max(1e-9)) / ny as f64;
        let inv_dx = 1.0 / dx;
        let inv_dy = 1.0 / dy;
        let mut cells = vec![Vec::new(); nx * ny];
        for (ei, &(a, b, c)) in tris.iter().enumerate() {
            let tx0 = a[0].min(b[0]).min(c[0]);
            let tx1 = a[0].max(b[0]).max(c[0]);
            let ty0 = a[1].min(b[1]).min(c[1]);
            let ty1 = a[1].max(b[1]).max(c[1]);
            let i0 = (((tx0 - x_min) * inv_dx).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
            let i1 = (((tx1 - x_min) * inv_dx).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
            let j0 = (((ty0 - y_min) * inv_dy).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
            let j1 = (((ty1 - y_min) * inv_dy).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
            for j in j0..=j1 {
                for i in i0..=i1 {
                    cells[j * nx + i].push(ei);
                }
            }
        }
        Self {
            origin: [x_min, y_min],
            inv_dx,
            inv_dy,
            nx,
            ny,
            cells,
            tris,
        }
    }

    fn locate(&self, p: [f64; 2]) -> Option<usize> {
        let fx = (p[0] - self.origin[0]) * self.inv_dx;
        let fy = (p[1] - self.origin[1]) * self.inv_dy;
        if fx < -1e-6 || fy < -1e-6 || fx > self.nx as f64 + 1e-6 || fy > self.ny as f64 + 1e-6 {
            return None;
        }
        let ix = (fx.floor() as isize).clamp(0, (self.nx - 1) as isize) as usize;
        let iy = (fy.floor() as isize).clamp(0, (self.ny - 1) as isize) as usize;
        for &ei in &self.cells[iy * self.nx + ix] {
            let (a, b, c) = self.tris[ei];
            if point_in_tri(p, a, b, c) {
                return Some(ei);
            }
        }
        None
    }
}

/// Area-weighted averaging of per-element 2D scalar values (e.g. rotor iron von Mises stress
/// [MPa]) onto mesh nodes, skipping non-iron/zero-stress elements when iron elements are present.
fn average_tri_scalar_to_nodes_2d(mesh: &Mesh, elem_vals: &[f64]) -> Vec<f64> {
    let n_nodes = mesh.nodes.len();
    let mut sum = vec![0.0_f64; n_nodes];
    let mut wsum = vec![0.0_f64; n_nodes];
    let n_el = mesh.elems.len().min(elem_vals.len());
    for ei in 0..n_el {
        if mesh.elem_region_of(ei) != ROTOR_REG_IRON {
            continue;
        }
        let el = &mesh.elems[ei];
        if el.len() < 3 {
            continue;
        }
        let val = elem_vals[ei];
        if !val.is_finite() {
            continue;
        }
        let p0 = mesh.nodes[el[0] as usize];
        let p1 = mesh.nodes[el[1] as usize];
        let p2 = mesh.nodes[el[2] as usize];
        let area =
            0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])).abs();
        let w = area.max(1e-18);
        for &nd in el.iter().take(3) {
            let ni = nd as usize;
            if ni < n_nodes {
                sum[ni] += w * val;
                wsum[ni] += w;
            }
        }
    }
    (0..n_nodes)
        .map(|ni| if wsum[ni] > 0.0 { sum[ni] / wsum[ni] } else { 0.0 })
        .collect()
}

/// Maps 1-pole nodal von Mises stress [MPa] onto full-360° 3D extruded rotor stack vertices by
/// folding each `(x, y)` into `[0, sector_span]` and performing 2D spatial-hash IDW interpolation.
fn map_pole_nodal_stress_to_3d_verts(
    rotor_mesh: &Mesh,
    node_vm_mpa: &[f64],
    sector_span: f64,
    verts_3d: &[[f64; 3]],
) -> Vec<f32> {
    if verts_3d.is_empty() || rotor_mesh.nodes.is_empty() || node_vm_mpa.is_empty() {
        return Vec::new();
    }
    let mut valid: Vec<([f64; 2], f64)> = Vec::new();
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    for (ni, &s) in node_vm_mpa.iter().enumerate().take(rotor_mesh.nodes.len()) {
        if s > 0.0 && s.is_finite() {
            let p = [rotor_mesh.nodes[ni][0], rotor_mesh.nodes[ni][1]];
            lo[0] = lo[0].min(p[0]);
            lo[1] = lo[1].min(p[1]);
            hi[0] = hi[0].max(p[0]);
            hi[1] = hi[1].max(p[1]);
            valid.push((p, s));
        }
    }
    if valid.is_empty() {
        return Vec::new();
    }
    let span = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(1e-4);
    let cell_h = (span / 20.0).max(1e-4);
    let inv_h = 1.0 / cell_h;
    let key = |p: [f64; 2]| -> (i32, i32) {
        (
            ((p[0] - lo[0]) * inv_h).floor() as i32,
            ((p[1] - lo[1]) * inv_h).floor() as i32,
        )
    };
    let mut buckets: HashMap<(i32, i32), Vec<usize>> = HashMap::with_capacity(valid.len());
    for (vi, &(p, _)) in valid.iter().enumerate() {
        buckets.entry(key(p)).or_default().push(vi);
    }

    let mut out = Vec::with_capacity(verts_3d.len());
    let mut cands: Vec<(f64, f64)> = Vec::with_capacity(24);
    for &v in verts_3d {
        let r = v[0].hypot(v[1]);
        let th = v[1].atan2(v[0]).rem_euclid(TAU).rem_euclid(sector_span);
        let p = [r * th.cos(), r * th.sin()];
        let (cx, cy) = key(p);
        cands.clear();
        for rad in [1i32, 2i32] {
            for ix in (cx - rad)..=(cx + rad) {
                for iy in (cy - rad)..=(cy + rad) {
                    if let Some(list) = buckets.get(&(ix, iy)) {
                        for &vi in list {
                            let (np, ns) = valid[vi];
                            let d2 = (p[0] - np[0]).powi(2) + (p[1] - np[1]).powi(2);
                            cands.push((d2, ns));
                        }
                    }
                }
            }
            if !cands.is_empty() {
                break;
            }
        }
        if cands.is_empty() {
            let mut best_d2 = f64::INFINITY;
            let mut best_s = 0.0_f64;
            for &(np, ns) in &valid {
                let d2 = (p[0] - np[0]).powi(2) + (p[1] - np[1]).powi(2);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_s = ns;
                }
            }
            out.push(best_s as f32);
            continue;
        }
        cands.sort_by(|a, b| a.0.total_cmp(&b.0));
        if cands[0].0 < 1e-22 {
            out.push(cands[0].1 as f32);
        } else {
            let mut w_sum = 0.0_f64;
            let mut ws_sum = 0.0_f64;
            for &(d2, s) in cands.iter().take(4) {
                let w = 1.0 / (d2 + 1e-18);
                w_sum += w;
                ws_sum += w * s;
            }
            out.push((ws_sum / w_sum.max(1e-30)).max(0.0) as f32);
        }
    }
    out
}

fn compute_rotor_elem_pm_dirs(
    mesh: &Mesh,
    params: &IpmRotorParams,
    half_sector: f64,
) -> Vec<Option<[f64; 2]>> {
    let (sh, ch) = half_sector.sin_cos();
    let mut dirs = vec![None; mesh.elems.len()];

    for (ei, elem) in mesh.elems.iter().enumerate() {
        if mesh.elem_region_of(ei) != ROTOR_REG_MAGNET {
            continue;
        }
        let cx = (mesh.nodes[elem[0] as usize][0]
            + mesh.nodes[elem[1] as usize][0]
            + mesh.nodes[elem[2] as usize][0])
            / 3.0;
        let cy = (mesh.nodes[elem[0] as usize][1]
            + mesh.nodes[elem[1] as usize][1]
            + mesh.nodes[elem[2] as usize][1])
            / 3.0;
        // Rotate back into centered local frame [-half_sector, +half_sector].
        let lx = cx * ch + cy * sh;
        let ly = -cx * sh + cy * ch;

        // Match closest prototype magnet spec in upper half-pole [0, +half_sector].
        let query_abs = [lx, ly.abs()];
        let best_m = params.magnets.iter().min_by(|a, b| {
            let da = {
                let (sa, ca) = a.center_theta_rad.sin_cos();
                (a.center_r * ca - query_abs[0]).hypot(a.center_r * sa - query_abs[1])
            };
            let db = {
                let (sb, cb) = b.center_theta_rad.sin_cos();
                (b.center_r * cb - query_abs[0]).hypot(b.center_r * sb - query_abs[1])
            };
            da.total_cmp(&db)
        });
        let Some(m) = best_m else {
            continue;
        };

        // Magnetization points across thickness toward the North pole d-axis crown (+x in local).
        let (st, ct) = m.tilt_rad.sin_cos();
        let mut ml = [st, -ct];
        if ml[0] < -1e-6 || (ml[0].abs() <= 1e-6 && ml[1] > 0.0) {
            ml[0] = -ml[0];
            ml[1] = -ml[1];
        }
        // Dihedral reflection across local theta = 0 preserves radial/d-axis component and flips y.
        if ly < 0.0 {
            ml[1] = -ml[1];
        }
        // Rotate magnetized vector forward into [0, PI/p] mesh frame.
        dirs[ei] = Some([ml[0] * ch - ml[1] * sh, ml[0] * sh + ml[1] * ch]);
    }
    dirs
}

fn compute_pm_demag_metrics(
    rotor_model: &Fem2dModel,
    elem_h: &[[f64; 2]],
    pm: &PmSpec,
    temp_c: f64,
) -> (f64, f64) {
    let mut min_margin = f64::INFINITY;
    let mut demag_area = 0.0_f64;
    let mut total_pm_area = 0.0_f64;

    for (ei, elem) in rotor_model.elems.iter().enumerate() {
        if rotor_model.mesh.elem_region_of(ei) != ROTOR_REG_MAGNET {
            continue;
        }
        let Some(m_dir) = rotor_model.elem_pm_dir.get(ei).copied().flatten() else {
            continue;
        };
        let p0 = rotor_model.nodes[elem[0]];
        let p1 = rotor_model.nodes[elem[1]];
        let p2 = rotor_model.nodes[elem[2]];
        let area =
            0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])).abs();
        total_pm_area += area;

        let h = elem_h.get(ei).copied().unwrap_or([0.0, 0.0]);
        let h_par = h[0] * m_dir[0] + h[1] * m_dir[1];
        let (margin_pct, is_demag) = pm.demag_margin(h_par, temp_c);
        min_margin = min_margin.min(margin_pct);
        if is_demag {
            demag_area += area;
        }
    }

    let frac = if total_pm_area > 0.0 {
        demag_area / total_pm_area
    } else {
        0.0
    };
    let margin = if min_margin.is_finite() { min_margin } else { 100.0 };
    (margin, frac)
}

fn build_cached_stator_model(
    spec: &MotorTopOptSpec,
    opts: &MotorHarnessOptions,
) -> Result<(Fem2dModel, Vec<[u32; 3]>, f64), String> {
    let q_slots = spec.slots_per_pole();
    let sector_span = spec.sector_span_rad();
    let r_gap_mid = spec.r_gap_mid_m();
    let r_st_in = spec.r_stator_in_m;
    let r_st_out = spec.r_stator_out_m;

    let slot_depth = (r_st_out - r_st_in) * spec.hairpin.slot_depth_frac.clamp(0.25, 0.70);
    let r_yoke_in = r_st_in + slot_depth;
    let r_slot_in = r_st_in + spec.hairpin.slot_lip_m.clamp(0.0, 0.3 * slot_depth);
    let slot_pitch = sector_span / q_slots as f64;
    let slot_w = (r_st_in * slot_pitch * spec.hairpin.slot_open_frac.clamp(0.25, 0.72)).max(0.001);
    let slot_open_w = (0.55 * slot_w).max(0.0008);
    let slot_h = (r_yoke_in - r_slot_in).max(0.002);
    let r_slot_mid = 0.5 * (r_slot_in + r_yoke_in);

    let bg_air = Implicit2D::Annulus {
        center: [0.0, 0.0],
        inner_radius: r_gap_mid * 0.99,
        outer_radius: r_st_out * 1.01,
    };

    let mut openings = Vec::with_capacity(q_slots);
    let mut belt_a = Vec::new();
    let mut belt_b = Vec::new();
    let mut belt_c = Vec::new();

    for k in 0..q_slots {
        let ang = (k as f64 + 0.5) * slot_pitch;
        let (sa, ca) = ang.sin_cos();
        if spec.hairpin.slot_lip_m > 1e-5 {
            let r_open_mid = 0.5 * (r_st_in + r_slot_in);
            let h_open = (r_slot_in - r_st_in) + 0.0004;
            openings.push(Implicit2D::OrientedRect {
                center: [r_open_mid * ca, r_open_mid * sa],
                half_extents: [0.5 * h_open, 0.5 * slot_open_w],
                angle_rad: ang,
            });
        }
        let slot_rect = Implicit2D::OrientedRect {
            center: [r_slot_mid * ca, r_slot_mid * sa],
            half_extents: [0.5 * slot_h, 0.5 * slot_w],
            angle_rad: ang,
        };
        // Pole-0 phase belt sequence: [0, pi/(3p)) = -B, [pi/(3p), 2pi/(3p)) = +A, [2pi/(3p), pi/p] = -C.
        let belt = ((3 * k) / q_slots).min(2);
        match belt {
            0 => belt_b.push(slot_rect),
            1 => belt_a.push(slot_rect),
            _ => belt_c.push(slot_rect),
        }
    }

    let stator_annulus = Implicit2D::Annulus {
        center: [0.0, 0.0],
        inner_radius: r_st_in,
        outer_radius: r_st_out,
    };
    let stator_iron_sdf = if openings.is_empty() {
        stator_annulus
    } else {
        Implicit2D::Subtract {
            a: Box::new(stator_annulus),
            b: Box::new(Implicit2D::SmoothUnionAll {
                items: openings,
                k: 0.0,
            }),
        }
    };
    let phase_a_sdf = Implicit2D::SmoothUnionAll {
        items: belt_a,
        k: 0.0,
    };
    let phase_b_sdf = Implicit2D::SmoothUnionAll {
        items: belt_b,
        k: 0.0,
    };
    let phase_c_sdf = Implicit2D::SmoothUnionAll {
        items: belt_c,
        k: 0.0,
    };

    let f_air = |pt: [f64; 2]| bg_air.eval(pt);
    let f_iron = |pt: [f64; 2]| stator_iron_sdf.eval(pt);
    let f_a = |pt: [f64; 2]| phase_a_sdf.eval(pt);
    let f_b = |pt: [f64; 2]| phase_b_sdf.eval(pt);
    let f_c = |pt: [f64; 2]| phase_c_sdf.eval(pt);

    let regs: &[(u32, &(dyn Fn([f64; 2]) -> f64 + Sync))] = &[
        (STATOR_REG_AIR, &f_air),
        (STATOR_REG_IRON, &f_iron),
        (STATOR_REG_PHASE_A, &f_a),
        (STATOR_REG_PHASE_B, &f_b),
        (STATOR_REG_PHASE_C, &f_c),
    ];

    let pin = SectorPinSpec {
        center: [0.0, 0.0],
        r_in: r_gap_mid,
        r_out: r_st_out,
        theta_start: 0.0,
        theta_end: sector_span,
        n_arc: opts.stator_n_arc.max(12),
        n_rad: opts.stator_n_rad.max(4),
    };
    let mesh_opts = ImplicitMesh2dOpts {
        refine_passes: 3,
        thin_feature_size: Some(slot_w.min(0.8 * (r_st_in - r_gap_mid).max(0.0005))),
        sector_pin: Some(pin),
    };
    let mesh_params = MeshParams {
        shape: ElemShape::Tri3,
        size: opts.stator_mesh_size_m,
        min_size: 0.25 * opts.stator_mesh_size_m,
        growth: 1.3,
    };
    let y_max = r_st_out * sector_span.sin();
    let x_min = (r_gap_mid * sector_span.cos()).min(r_st_out * sector_span.cos()).min(0.0);
    let bbox = ([x_min - 0.001, -0.001], [r_st_out + 0.001, y_max + 0.001]);

    let stator_mesh = mesh_implicit_multiregion_2d(regs, bbox, &mesh_params, &mesh_opts, None)?;
    let tol = (0.05 * spec.air_gap_m).clamp(1e-6, 1e-4);
    let sets = extract_sector_boundary_sets(&stator_mesh, &pin, tol);
    let stator_gap_edges = extract_inner_arc_edges(&stator_mesh, r_gap_mid, [0.0, 0.0], tol);

    if stator_gap_edges.is_empty() || sets.outer_arc_nodes.is_empty() || sets.periodic_pairs.is_empty()
    {
        return Err("cached stator sector boundary extraction incomplete".into());
    }

    let mut model = Fem2dModel::new(stator_mesh, spec.stack_length_m)?;
    let mut steel = MagMaterial::preset(&spec.steel_material);
    steel.k_stack = spec.steel_k_stack;
    model.set_region(STATOR_REG_AIR, RegionProp2D::default());
    model.set_region(
        STATOR_REG_IRON,
        RegionProp2D {
            mat: steel,
            sigma_override: Some(0.0),
            temp_c: 90.0,
            pm_dir: None,
            j_src: 0.0,
        },
    );
    let cu_mat = MagMaterial::air();
    for reg in [STATOR_REG_PHASE_A, STATOR_REG_PHASE_B, STATOR_REG_PHASE_C] {
        model.set_region(
            reg,
            RegionProp2D {
                mat: cu_mat.clone(),
                sigma_override: Some(0.0),
                temp_c: spec.hairpin.winding_temp_c,
                pm_dir: None,
                j_src: 0.0,
            },
        );
    }

    let od_u32: Vec<u32> = sets.outer_arc_nodes.iter().map(|&n| n as u32).collect();
    let od_vals = vec![0.0; od_u32.len()];
    model.add_bc(Bc2D::Dirichlet {
        nodes: od_u32,
        values: od_vals,
    });
    let master: Vec<u32> = sets.periodic_pairs.iter().map(|&(m, _)| m as u32).collect();
    let slave: Vec<u32> = sets.periodic_pairs.iter().map(|&(_, s)| s as u32).collect();
    model.add_bc(Bc2D::Periodic {
        master,
        slave,
        anti: true,
    });

    let turns = spec.hairpin.turns_per_pole_belt(spec);
    let r_phase = spec.hairpin.dc_phase_resistance_ohm(spec);
    for (name, reg, pol) in [
        ("PhaseA", STATOR_REG_PHASE_A, 1.0),
        ("PhaseB", STATOR_REG_PHASE_B, -1.0),
        ("PhaseC", STATOR_REG_PHASE_C, -1.0),
    ] {
        model.add_winding(Winding2D {
            name: name.into(),
            arms: vec![(reg, pol)],
            turns,
            solid: false,
            sigma: spec.hairpin.copper_sigma_ref,
            r_dc: r_phase,
            r_end: 0.0,
            l_end: 0.0,
            alpha_r: spec.hairpin.copper_alpha_r,
            t_ref: 20.0,
            temp_c: spec.hairpin.winding_temp_c,
        });
    }
    model.prepare()?;
    Ok((model, stator_gap_edges, slot_w))
}

fn extract_inner_arc_edges(mesh: &Mesh, r_in: f64, center: [f64; 2], tol: f64) -> Vec<[u32; 3]> {
    let is_tri6 = mesh.shape == ElemShape::Tri6;
    let lin_faces = mesh.shape.linear().faces();
    let mut edge_owners: HashMap<(u32, u32), Vec<[u32; 3]>> = HashMap::new();

    for elem in &mesh.elems {
        for (fi, f) in lin_faces.iter().enumerate() {
            let n0 = elem[f[0]];
            let n1 = elem[f[1]];
            let mid = if is_tri6 { elem[3 + fi] } else { u32::MAX };
            let key = (n0.min(n1), n0.max(n1));
            edge_owners.entry(key).or_default().push([n0, n1, mid]);
        }
    }

    let mut arc_edges: Vec<(f64, [u32; 3])> = Vec::new();
    for owners in edge_owners.into_values() {
        if owners.len() != 1 {
            continue;
        }
        let ed = owners[0];
        let p0 = mesh.nodes[ed[0] as usize];
        let p1 = mesh.nodes[ed[1] as usize];
        let r0 = (p0[0] - center[0]).hypot(p0[1] - center[1]);
        let r1 = (p1[0] - center[0]).hypot(p1[1] - center[1]);
        if (r0 - r_in).abs() <= tol && (r1 - r_in).abs() <= tol {
            let mid = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
            let th = (mid[1] - center[1]).atan2(mid[0] - center[0]).rem_euclid(TAU);
            arc_edges.push((th, ed));
        }
    }
    arc_edges.sort_by(|a, b| a.0.total_cmp(&b.0));
    arc_edges.into_iter().map(|(_, ed)| ed).collect()
}

fn build_stator_canonical_cells(
    spec: &MotorTopOptSpec,
    stator: &Fem2dModel,
    slot_sincos: &[(f64, f64)],
) -> Vec<StatorCanonicalSteelCell> {
    let q_slots = spec.slots_per_pole();
    let slot_pitch = spec.sector_span_rad() / q_slots as f64;
    let mut steel_elems: Vec<(usize, f64, f64, f64, f64)> = Vec::new();

    for (ei, elem) in stator.elems.iter().enumerate() {
        if stator.mesh.elem_region_of(ei) != STATOR_REG_IRON {
            continue;
        }
        let p0 = stator.nodes[elem[0]];
        let p1 = stator.nodes[elem[1]];
        let p2 = stator.nodes[elem[2]];
        let cx = (p0[0] + p1[0] + p2[0]) / 3.0;
        let cy = (p0[1] + p1[1] + p2[1]) / 3.0;
        let mut th = cy.atan2(cx);
        if th < 0.0 && th > -1e-6 {
            th = 0.0;
        } else if th < 0.0 {
            th += TAU;
        }
        th = th.clamp(0.0, spec.sector_span_rad());
        let area = 0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])).abs();
        steel_elems.push((ei, cx, cy, th, area));
    }

    let mut out = Vec::new();
    for &(ei, cx_e, cy_e, th_e, area_e) in &steel_elems {
        if th_e >= slot_pitch {
            continue;
        }
        let mut eq = Vec::with_capacity(q_slots);
        eq.push(ei);
        let mut area_sum_m2 = area_e;
        for &(sin_s, cos_s) in slot_sincos.iter().take(q_slots).skip(1) {
            let tx = cx_e * cos_s - cy_e * sin_s;
            let ty = cx_e * sin_s + cy_e * cos_s;
            let mut best = ei;
            let mut best_area = area_e;
            let mut best_d2 = f64::INFINITY;
            for &(ej, cx_j, cy_j, _, area_j) in &steel_elems {
                let dx = cx_j - tx;
                let dy = cy_j - ty;
                let d2 = dx * dx + dy * dy;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = ej;
                    best_area = area_j;
                }
            }
            eq.push(best);
            area_sum_m2 += best_area;
        }
        out.push(StatorCanonicalSteelCell {
            elem_idx: ei,
            area_sum_m2,
            slot_equivalents: eq,
        });
    }
    out
}

// =================================================================================================
// Part 4: Nonlinear 2D Magnetostatic Discrete Adjoint (`eval_nonlinear_mag_adjoint`)
// =================================================================================================

/// Density interpolation law mapping filtered element density $\bar{\rho}_e \in [\rho_{\min}, 1]$
/// between vacuum reluctivity $\nu_0$ and saturating ferromagnetic iron $\nu_{\text{iron}}(B^2)$.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ReluctivityInterpolation {
    /// Power-law SIMP: $f(\bar{\rho}) = \bar{\rho}^p$ ($p \ge 1$).
    Simp { penalty: f64 },
    /// Rational Approximation of Material Properties (Stolpe & Svanberg 2001):
    /// $f(\bar{\rho}) = \bar{\rho} / (1 + q(1 - \bar{\rho}))$ ($q \ge 0$).
    Ramp { q: f64 },
}

impl ReluctivityInterpolation {
    #[inline]
    pub fn eval_and_deriv(self, rho: f64) -> (f64, f64) {
        let r = rho.clamp(1e-9, 1.0);
        match self {
            ReluctivityInterpolation::Simp { penalty } => {
                let p = penalty.max(1e-6);
                let val = r.powf(p);
                let deriv = p * r.powf(p - 1.0);
                (val, deriv)
            }
            ReluctivityInterpolation::Ramp { q } => {
                let q = q.max(0.0);
                let den = 1.0 + q * (1.0 - r);
                let val = r / den;
                let deriv = (1.0 + q) / (den * den);
                (val, deriv)
            }
        }
    }
}

/// Differentiable electromagnetic objective evaluated by [`eval_nonlinear_mag_adjoint`].
#[derive(Clone, Debug)]
pub enum MagAdjointObjective {
    /// Winding / coil flux linkage $J(\mathbf{a}) = \text{depth}\,\mathbf{c}^T \mathbf{a}$ [Wb].
    FluxLinkage { coil_vec: Vec<f64>, depth: f64 },
    /// Magnetic co-energy $J(\mathbf{a}, \bar{\rho}) = \text{depth}\sum_{e \in \Omega_{\text{obj}}} \Omega_e w'_e(B_e, \bar{\rho}_e)$ [J].
    /// `regions = None` integrates over all mesh elements.
    MagneticCoEnergy {
        regions: Option<Vec<u32>>,
        depth: f64,
    },
    /// Force projection $F = \mathbf{d} \cdot \int \mathbf{T}_{\mathrm{MST}}(\mathbf{B}) \cdot \mathbf{n}\,ds$ [N]
    /// over an air-gap element strip where each `(elem_idx, [nx * ds, ny * ds])` entry carries
    /// the unit outward normal scaled by contour strip arc-length-per-element $\Omega_e / \delta_{\text{band}}$.
    MaxwellStressForce {
        elem_normals: Vec<(usize, [f64; 2])>,
        direction: [f64; 2],
        depth: f64,
    },
}

/// Configuration for [`eval_nonlinear_mag_adjoint`].
pub struct MagAdjointConfig<'a> {
    pub iron_bh: &'a BhCurve,
    pub interpolation: ReluctivityInterpolation,
    pub rho_min: f64,
    /// Element-wise free axial current density $J_{z,e}$ [A/m²] (empty or `len == mesh.elems.len()`).
    pub j_src_elem: &'a [f64],
    /// Optional extra nodal load vector (per unit depth) summed into RHS [A].
    pub rhs_nodal: &'a [f64],
    pub dirichlet: &'a [(usize, f64)],
    pub periodic_pairs: &'a [(usize, usize, f64)],
    pub depth: f64,
    pub newton_rtol: f64,
    pub newton_max_iters: usize,
}

/// Converged nonlinear $A_z$ field, objective value $J$, and exact discrete adjoint sensitivity
/// $dJ / d\bar{\rho}_e$ for all mesh elements.
#[derive(Clone, Debug)]
pub struct MagAdjointResult {
    pub objective: f64,
    pub d_obj_d_rho: Vec<f64>,
    pub az: Vec<f64>,
    pub elem_b: Vec<[f64; 2]>,
    pub newton_iters: usize,
    pub relative_residual: f64,
}

/// Builds weighted contour normals `(elem_idx, [nx * area / thickness, ny * area / thickness])`
/// for all `Tri3` elements in `air_regions` whose centroids lie inside `band_box`.
pub fn maxwell_stress_band_normals(
    mesh: &Mesh,
    air_regions: &[u32],
    band_box: ([f64; 2], [f64; 2]),
    normal: [f64; 2],
    band_thickness_m: f64,
) -> Vec<(usize, [f64; 2])> {
    let reg_set: HashSet<u32> = air_regions.iter().copied().collect();
    let nlen = normal[0].hypot(normal[1]).max(1e-18);
    let nu = [normal[0] / nlen, normal[1] / nlen];
    let thick = band_thickness_m.abs().max(1e-12);
    let mut out = Vec::new();
    for (ei, elem) in mesh.elems.iter().enumerate() {
        if !reg_set.is_empty() && !reg_set.contains(&mesh.elem_region_of(ei)) {
            continue;
        }
        let p0 = mesh.nodes[elem[0] as usize];
        let p1 = mesh.nodes[elem[1] as usize];
        let p2 = mesh.nodes[elem[2] as usize];
        let cx = (p0[0] + p1[0] + p2[0]) / 3.0;
        let cy = (p0[1] + p1[1] + p2[1]) / 3.0;
        if cx < band_box.0[0]
            || cx > band_box.1[0]
            || cy < band_box.0[1]
            || cy > band_box.1[1]
        {
            continue;
        }
        let area = 0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])).abs();
        let ds = area / thick;
        out.push((ei, [nu[0] * ds, nu[1] * ds]));
    }
    out
}

#[derive(Clone, Copy)]
struct Tri3Kinematics {
    nodes: [usize; 3],
    area: f64,
    /// Shape gradients `[dN_a/dx, dN_a/dy]` constant on `Tri3`.
    dn: [[f64; 2]; 3],
    /// Unit-reluctivity element stiffness matrix $\int_{\Omega_e} \nabla N^T \nabla N\, d\Omega$.
    k0: [[f64; 3]; 3],
}

/// Reusable CSC value buffer and symbolic Cholesky / LU cache for repeated calls to
/// [`eval_nonlinear_mag_adjoint_cached`] on a fixed mesh topology and boundary condition pattern.
#[derive(Default)]
pub struct MagAdjointCache {
    n_free: usize,
    csc: Option<SparseColMat<usize, f64>>,
    slot_map: Vec<usize>,
    slot_coords: Vec<(usize, usize)>,
    sym_llt: Option<SymbolicLlt<usize>>,
    sym_lu: Option<SymbolicLu<usize>>,
}

impl MagAdjointCache {
    pub fn invalidate(&mut self) {
        self.csc = None;
        self.slot_map.clear();
        self.slot_coords.clear();
        self.sym_llt = None;
        self.sym_lu = None;
    }
}

/// Solves nonlinear 2D magnetostatic Newton-Raphson equilibrium $\mathbf{R}(\mathbf{a}, \bar{\rho}) = \mathbf{0}$
/// on a `Tri3` mesh and evaluates $(J, dJ/d\bar{\rho}_e)$ via exact discrete adjoint
/// $\mathbf{K}_t^T \boldsymbol{\lambda} = (\partial J/\partial \mathbf{a}_{\mathrm{free}})^T$.
pub fn eval_nonlinear_mag_adjoint(
    mesh: &Mesh,
    rho_bar: &[f64],
    design_mask: Option<&[bool]>,
    cfg: &MagAdjointConfig<'_>,
    obj: &MagAdjointObjective,
) -> Result<MagAdjointResult, String> {
    let mut cache = MagAdjointCache::default();
    eval_nonlinear_mag_adjoint_cached(mesh, rho_bar, design_mask, cfg, obj, &mut cache)
}

/// Variant of [`eval_nonlinear_mag_adjoint`] that persists CSC storage, triplet value-slot indices,
/// and symbolic Cholesky / LU factorizations across repeated topology optimization iterations.
pub fn eval_nonlinear_mag_adjoint_cached(
    mesh: &Mesh,
    rho_bar: &[f64],
    design_mask: Option<&[bool]>,
    cfg: &MagAdjointConfig<'_>,
    obj: &MagAdjointObjective,
    cache: &mut MagAdjointCache,
) -> Result<MagAdjointResult, String> {
    if mesh.shape != ElemShape::Tri3 {
        return Err(format!(
            "eval_nonlinear_mag_adjoint currently requires Tri3 mesh (got {:?})",
            mesh.shape
        ));
    }
    let ne = mesh.elems.len();
    let nn = mesh.nodes.len();
    if rho_bar.len() != ne {
        return Err(format!("rho_bar len {} != elem count {ne}", rho_bar.len()));
    }
    if let Some(mask) = design_mask
        && mask.len() != ne
    {
        return Err(format!("design_mask len {} != elem count {ne}", mask.len()));
    }
    if !cfg.j_src_elem.is_empty() && cfg.j_src_elem.len() != ne {
        return Err(format!(
            "j_src_elem len {} != elem count {ne}",
            cfg.j_src_elem.len()
        ));
    }
    if !cfg.rhs_nodal.is_empty() && cfg.rhs_nodal.len() != nn {
        return Err(format!(
            "rhs_nodal len {} != node count {nn}",
            cfg.rhs_nodal.len()
        ));
    }

    let dof_map = DofMap::build(nn, cfg.dirichlet, cfg.periodic_pairs)?;
    let n_free = dof_map.n_free;

    // Precompute exact Tri3 kinematics and unit-reluctivity stiffness matrices.
    let mut tris = Vec::with_capacity(ne);
    for (ei, el) in mesh.elems.iter().enumerate() {
        if el.len() != 3 {
            return Err(format!("element {ei} is not Tri3"));
        }
        let n0 = el[0] as usize;
        let n1 = el[1] as usize;
        let n2 = el[2] as usize;
        let p0 = [mesh.nodes[n0][0], mesh.nodes[n0][1]];
        let p1 = [mesh.nodes[n1][0], mesh.nodes[n1][1]];
        let p2 = [mesh.nodes[n2][0], mesh.nodes[n2][1]];
        let det = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        let area = 0.5 * det.abs();
        if area <= 1e-24 {
            return Err(format!("degenerate Tri3 element {ei}"));
        }
        // det = 2 * A_signed, so 1 / det yields exact Tri3 shape gradients dN_a/dx, dN_a/dy.
        let inv2a = 1.0 / det;
        // Gradients dN_a/dx, dN_a/dy matching det sign cleanly:
        let dn = [
            [(p1[1] - p2[1]) * inv2a, (p2[0] - p1[0]) * inv2a],
            [(p2[1] - p0[1]) * inv2a, (p0[0] - p2[0]) * inv2a],
            [(p0[1] - p1[1]) * inv2a, (p1[0] - p0[0]) * inv2a],
        ];
        let mut k0 = [[0.0_f64; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                k0[a][b] = area * (dn[a][0] * dn[b][0] + dn[a][1] * dn[b][1]);
            }
        }
        tris.push(Tri3Kinematics {
            nodes: [n0, n1, n2],
            area,
            dn,
            k0,
        });
    }

    // Density interpolation weights f_e and df_e/d(rho_e).
    let rho_min = cfg.rho_min.clamp(1e-9, 0.99);
    let mut f_rho = vec![0.0_f64; ne];
    let mut df_rho = vec![0.0_f64; ne];
    for ei in 0..ne {
        let is_des = design_mask.is_none_or(|m| m[ei]);
        if is_des {
            let r_eff = rho_bar[ei].clamp(rho_min, 1.0);
            let (f, df) = cfg.interpolation.eval_and_deriv(r_eff);
            f_rho[ei] = f;
            df_rho[ei] = if rho_bar[ei] >= rho_min && rho_bar[ei] <= 1.0 {
                df
            } else {
                0.0
            };
        } else {
            // Passive elements carry clamped constant density (rho_bar > 0.5 => steel, else air)
            // with zero sensitivity to design variables.
            let r_pas = rho_bar[ei].clamp(0.0, 1.0);
            let (f, _) = cfg.interpolation.eval_and_deriv(r_pas);
            f_rho[ei] = if rho_bar[ei] <= 1e-12 { 0.0 } else { f };
            df_rho[ei] = 0.0;
        }
    }

    // Fixed per-unit-depth RHS load vector mapped to free DOFs.
    let mut f_free = vec![0.0_f64; n_free];
    for (ei, tri) in tris.iter().enumerate() {
        let jz = cfg.j_src_elem.get(ei).copied().unwrap_or(0.0);
        if jz == 0.0 {
            continue;
        }
        let share = jz * tri.area / 3.0;
        for &na in &tri.nodes {
            if let Some(da) = dof_map.dof[na] {
                f_free[da] += dof_map.sgn[na] * share;
            }
        }
    }
    if !cfg.rhs_nodal.is_empty() {
        for (ni, &val) in cfg.rhs_nodal.iter().enumerate() {
            if val != 0.0
                && let Some(da) = dof_map.dof[ni]
            {
                f_free[da] += dof_map.sgn[ni] * val;
            }
        }
    }

    let scatter_az = |a_free: &[f64]| -> Vec<f64> {
        let mut a = vec![0.0_f64; nn];
        for i in 0..nn {
            a[i] = match dof_map.dof[i] {
                Some(d) => dof_map.sgn[i] * a_free[d],
                None => dof_map.fixed_val[i],
            };
        }
        a
    };

    // Evaluates total energy Pi(a) [J/m], residual R(a) = K(a)a - f, and optionally tangent triplets.
    let assemble_state = |a_free: &[f64], need_kt: bool| -> (f64, Vec<f64>, Vec<Triplet<usize, usize, f64>>) {
        let az = scatter_az(a_free);
        let mut res_full = vec![0.0_f64; nn];
        let mut energy = 0.0_f64;
        let mut trips = if need_kt {
            Vec::with_capacity(ne * 9)
        } else {
            Vec::new()
        };

        for (ei, tri) in tris.iter().enumerate() {
            let ae = [az[tri.nodes[0]], az[tri.nodes[1]], az[tri.nodes[2]]];
            let mut gx = 0.0_f64;
            let mut gy = 0.0_f64;
            for l in 0..3 {
                gx += tri.dn[l][0] * ae[l];
                gy += tri.dn[l][1] * ae[l];
            }
            let b2 = gx * gx + gy * gy;
            let b = b2.sqrt();
            let fe = f_rho[ei];
            let (nu_iron, dnu_iron) = cfg.iron_bh.eval_nu_dnu(b2);
            let w_iron = cfg.iron_bh.energy_density(b);

            let nu_e = NU0 + fe * (nu_iron - NU0);
            let dnu_e = fe * dnu_iron;
            energy += tri.area * ((1.0 - fe) * 0.5 * NU0 * b2 + fe * w_iron);

            // Element residual: g_e = nu_e * K_0 * a_e
            let mut k0a = [0.0_f64; 3];
            for r in 0..3 {
                let s = tri.k0[r][0] * ae[0] + tri.k0[r][1] * ae[1] + tri.k0[r][2] * ae[2];
                k0a[r] = s;
                res_full[tri.nodes[r]] += nu_e * s;
            }

            if need_kt {
                // Consistent symmetric tangent:
                // K_t,e = nu_e * K_0 + 2 * (dnu_e / area) * (K_0 a_e)(K_0 a_e)^T.
                let rank_coef = 2.0 * dnu_e / tri.area;
                for r in 0..3 {
                    let nr = tri.nodes[r];
                    let Some(dr) = dof_map.dof[nr] else {
                        continue;
                    };
                    let sr = dof_map.sgn[nr];
                    for c in 0..3 {
                        let nc = tri.nodes[c];
                        let Some(dc) = dof_map.dof[nc] else {
                            continue;
                        };
                        let sc = dof_map.sgn[nc];
                        let val = nu_e * tri.k0[r][c] + rank_coef * k0a[r] * k0a[c];
                        trips.push(Triplet::new(dr, dc, sr * sc * val));
                    }
                }
            }
        }

        let mut r_free = vec![0.0_f64; n_free];
        for i in 0..nn {
            if let Some(d) = dof_map.dof[i] {
                r_free[d] += dof_map.sgn[i] * res_full[i];
            }
        }
        for d in 0..n_free {
            energy -= f_free[d] * a_free[d];
            r_free[d] -= f_free[d];
        }
        (energy, r_free, trips)
    };

    enum FactorizedKt {
        Chol(Llt<usize, f64>),
        GenLu(Lu<usize, f64>),
    }
    impl FactorizedKt {
        fn solve_vec(&self, rhs: &[f64]) -> Vec<f64> {
            let n = rhs.len();
            if n == 0 {
                return Vec::new();
            }
            let mut x = rhs.to_vec();
            let view = MatMut::from_column_major_slice_mut(&mut x, n, 1);
            match self {
                FactorizedKt::Chol(f) => f.solve_in_place(view),
                FactorizedKt::GenLu(f) => f.solve_in_place(view),
            }
            x
        }
    }

    let mut factorize_kt = |trips: &[Triplet<usize, usize, f64>]| -> Result<FactorizedKt, String> {
        let mut reused = false;
        if cache.n_free == n_free
            && let Some(csc) = cache.csc.as_mut()
        {
            let (symbolic, vals) = csc.parts_mut();
            vals.fill(0.0);
            let mut fallback_from = 0usize;
            if trips.len() == cache.slot_map.len() {
                let mut matched = true;
                for (k, t) in trips.iter().enumerate() {
                    if (t.row, t.col) == cache.slot_coords[k] {
                        vals[cache.slot_map[k]] += t.val;
                    } else {
                        fallback_from = k;
                        matched = false;
                        break;
                    }
                }
                if matched {
                    reused = true;
                }
            }
            if !reused {
                let mut ok = true;
                for t in &trips[fallback_from..] {
                    if t.row >= n_free || t.col >= n_free {
                        ok = false;
                        break;
                    }
                    let range = symbolic.col_range(t.col);
                    let rows = &symbolic.row_idx()[range.clone()];
                    if let Ok(pos) = rows.binary_search(&t.row) {
                        vals[range.start + pos] += t.val;
                    } else {
                        ok = false;
                        break;
                    }
                }
                reused = ok;
            }
        }
        if !reused {
            let mat = SparseColMat::<usize, f64>::try_new_from_triplets(n_free, n_free, trips)
                .map_err(|e| format!("mag adjoint matrix assembly failed: {e:?}"))?;
            let symbolic = mat.symbolic();
            let mut slot_map = Vec::with_capacity(trips.len());
            let mut slot_coords = Vec::with_capacity(trips.len());
            for t in trips {
                let range = symbolic.col_range(t.col);
                let rows = &symbolic.row_idx()[range.clone()];
                let pos = rows.binary_search(&t.row).expect("triplet present in freshly built CSC");
                slot_map.push(range.start + pos);
                slot_coords.push((t.row, t.col));
            }
            let sym_llt = SymbolicLlt::try_new(mat.symbolic(), Side::Lower)
                .map_err(|e| format!("symbolic Cholesky failed: {e:?}"))?;
            cache.n_free = n_free;
            cache.csc = Some(mat);
            cache.slot_map = slot_map;
            cache.slot_coords = slot_coords;
            cache.sym_llt = Some(sym_llt);
            cache.sym_lu = None;
        }
        let mat = cache.csc.as_ref().unwrap();
        let sym = cache.sym_llt.as_ref().unwrap().clone();
        if let Ok(llt) = Llt::try_new_with_symbolic(sym, mat.as_ref(), Side::Lower) {
            return Ok(FactorizedKt::Chol(llt));
        }
        // Fallback to sparse LU in case strong saturation tangent slightly perturbs numerical PD.
        if cache.sym_lu.is_none() {
            cache.sym_lu = Some(
                SymbolicLu::try_new(mat.symbolic())
                    .map_err(|e| format!("symbolic LU failed: {e:?}"))?,
            );
        }
        let sym_lu = cache.sym_lu.as_ref().unwrap().clone();
        let lu = Lu::try_new_with_symbolic(sym_lu, mat.as_ref())
            .map_err(|e| format!("sparse LU failed: {e:?}"))?;
        Ok(FactorizedKt::GenLu(lu))
    };

    // Scale normalization for residual convergence: initial free RHS norm.
    let f_norm = f_free.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut a_free = vec![0.0_f64; n_free];
    let (_, r0, _) = assemble_state(&a_free, false);
    let r0_norm = r0.iter().map(|v| v * v).sum::<f64>().sqrt();
    let r_ref = r0_norm.max(f_norm).max(1e-12);
    let rtol = cfg.newton_rtol.clamp(1e-14, 1e-8);
    let max_it = cfg.newton_max_iters.max(10);

    let mut iters = 0usize;
    let mut rel_res = 1.0_f64;
    let mut converged_factor: Option<FactorizedKt> = None;

    for it in 0..max_it {
        let (pi, r, trips) = assemble_state(&a_free, true);
        let r_norm = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        rel_res = r_norm / r_ref;
        iters = it;
        let kt_fac = factorize_kt(&trips)?;
        if rel_res <= rtol {
            converged_factor = Some(kt_fac);
            break;
        }
        let neg_r: Vec<f64> = r.iter().map(|&v| -v).collect();
        let da = kt_fac.solve_vec(&neg_r);
        let slope: f64 = r.iter().zip(da.iter()).map(|(&ri, &di)| ri * di).sum();

        // Inside the quadratic convergence basin (rel_res <= 1e-6), energy Armijo stalls against
        // machine-epsilon quadratic rounding (~1e-16), so switch to direct/residual-monotone steps
        // to drive ||R|| down to ~1e-13 for ultra-accurate finite-difference adjoint agreement.
        let mut alpha = 1.0_f64;
        if rel_res > 1e-6 {
            for _ in 0..24 {
                let cand: Vec<f64> = a_free
                    .iter()
                    .zip(da.iter())
                    .map(|(&a, &d)| a + alpha * d)
                    .collect();
                let (pi_try, _, _) = assemble_state(&cand, false);
                if pi_try <= pi + 1e-4 * alpha * slope {
                    break;
                }
                alpha *= 0.5;
            }
        } else {
            for _ in 0..8 {
                let cand: Vec<f64> = a_free
                    .iter()
                    .zip(da.iter())
                    .map(|(&a, &d)| a + alpha * d)
                    .collect();
                let (_, r_try, _) = assemble_state(&cand, false);
                let rn_try = r_try.iter().map(|v| v * v).sum::<f64>().sqrt();
                if rn_try <= r_norm * (1.0 + 1e-6) {
                    break;
                }
                alpha *= 0.5;
            }
        }

        for d in 0..n_free {
            a_free[d] += alpha * da[d];
        }
    }

    // Reuse the already-assembled & factored tangent when Newton broke at converged a_free.
    let kt_final = match converged_factor {
        Some(kt) => kt,
        None => {
            let (_, r_final, trips_final) = assemble_state(&a_free, true);
            let rn_final = r_final.iter().map(|v| v * v).sum::<f64>().sqrt();
            rel_res = rn_final / r_ref;
            iters = max_it;
            factorize_kt(&trips_final)?
        }
    };

    let az = scatter_az(&a_free);
    let mut elem_b = Vec::with_capacity(ne);
    for tri in &tris {
        let ae = [az[tri.nodes[0]], az[tri.nodes[1]], az[tri.nodes[2]]];
        let mut gx = 0.0;
        let mut gy = 0.0;
        for l in 0..3 {
            gx += tri.dn[l][0] * ae[l];
            gy += tri.dn[l][1] * ae[l];
        }
        elem_b.push([gy, -gx]);
    }

    // Objective evaluation J, nodal partial derivative dJ/da_full, and explicit dJ/drho_e|a.
    let mut j_val = 0.0_f64;
    let mut dj_da_full = vec![0.0_f64; nn];
    let mut dj_drho_explicit = vec![0.0_f64; ne];

    match obj {
        MagAdjointObjective::FluxLinkage { coil_vec, depth } => {
            if coil_vec.len() != nn {
                return Err(format!(
                    "FluxLinkage coil_vec len {} != node count {nn}",
                    coil_vec.len()
                ));
            }
            for i in 0..nn {
                j_val += depth * coil_vec[i] * az[i];
                dj_da_full[i] = depth * coil_vec[i];
            }
        }
        MagAdjointObjective::MagneticCoEnergy { regions, depth } => {
            let reg_filter: Option<HashSet<u32>> =
                regions.as_ref().map(|v| v.iter().copied().collect());
            for (ei, tri) in tris.iter().enumerate() {
                if let Some(rf) = &reg_filter
                    && !rf.contains(&mesh.elem_region_of(ei))
                {
                    continue;
                }
                let ae = [az[tri.nodes[0]], az[tri.nodes[1]], az[tri.nodes[2]]];
                let b = elem_b[ei];
                let b2 = b[0] * b[0] + b[1] * b[1];
                let b_mag = b2.sqrt();
                let fe = f_rho[ei];
                let (nu_iron, dnu_iron) = cfg.iron_bh.eval_nu_dnu(b2);
                let w_iron = cfg.iron_bh.energy_density(b_mag);
                let w_co_iron = nu_iron * b2 - w_iron;
                let w_co_air = 0.5 * NU0 * b2;

                let nu_e = NU0 + fe * (nu_iron - NU0);
                let dnu_e = fe * dnu_iron;
                let w_co_e = (1.0 - fe) * w_co_air + fe * w_co_iron;
                j_val += depth * tri.area * w_co_e;
                dj_drho_explicit[ei] += depth * tri.area * df_rho[ei] * (w_co_iron - w_co_air);

                // d(Omega_e * w_co_e)/d(a_e) = (nu_e + 2 * B^2 * dnu_e) * K_0 * a_e
                let coef = depth * (nu_e + 2.0 * b2 * dnu_e);
                for r in 0..3 {
                    let s = tri.k0[r][0] * ae[0] + tri.k0[r][1] * ae[1] + tri.k0[r][2] * ae[2];
                    dj_da_full[tri.nodes[r]] += coef * s;
                }
            }
        }
        MagAdjointObjective::MaxwellStressForce {
            elem_normals,
            direction,
            depth,
        } => {
            let dl = direction[0].hypot(direction[1]).max(1e-18);
            let dir = [direction[0] / dl, direction[1] / dl];
            for &(ei, svec) in elem_normals {
                if ei >= ne {
                    return Err(format!("MaxwellStressForce element index {ei} out of range"));
                }
                let tri = &tris[ei];
                let b = elem_b[ei];
                let c1 = dir[0] * svec[0] - dir[1] * svec[1];
                let c2 = dir[0] * svec[1] + dir[1] * svec[0];
                j_val += depth * NU0 * (0.5 * c1 * (b[0] * b[0] - b[1] * b[1]) + c2 * b[0] * b[1]);

                let dj_dbx = depth * NU0 * (c1 * b[0] + c2 * b[1]);
                let dj_dby = depth * NU0 * (c2 * b[0] - c1 * b[1]);
                // Bx = dAz/dy, By = -dAz/dx => dJ/da_k = dJ/dBx * dN_k/dy - dJ/dBy * dN_k/dx.
                for l in 0..3 {
                    dj_da_full[tri.nodes[l]] += dj_dbx * tri.dn[l][1] - dj_dby * tri.dn[l][0];
                }
            }
        }
    }

    // Reduce dJ/da onto free DOFs (respecting periodic parity) and solve symmetric K_t * lambda = rhs.
    let mut dj_da_free = vec![0.0_f64; n_free];
    for i in 0..nn {
        if let Some(d) = dof_map.dof[i] {
            dj_da_free[d] += dof_map.sgn[i] * dj_da_full[i];
        }
    }
    let lambda_free = kt_final.solve_vec(&dj_da_free);
    let mut lambda_full = vec![0.0_f64; nn];
    for i in 0..nn {
        if let Some(d) = dof_map.dof[i] {
            lambda_full[i] = dof_map.sgn[i] * lambda_free[d];
        }
    }

    // Total sensitivity: dJ/drho_e = dJ/drho_e|a - lambda_e^T * (df/drho_e * (nu_iron - nu_0) * K_0 * a_e).
    let mut d_obj_d_rho = vec![0.0_f64; ne];
    for (ei, tri) in tris.iter().enumerate() {
        let df = df_rho[ei];
        if df == 0.0 {
            continue;
        }
        let ae = [az[tri.nodes[0]], az[tri.nodes[1]], az[tri.nodes[2]]];
        let le = [
            lambda_full[tri.nodes[0]],
            lambda_full[tri.nodes[1]],
            lambda_full[tri.nodes[2]],
        ];
        let b2 = elem_b[ei][0].powi(2) + elem_b[ei][1].powi(2);
        let (nu_iron, _) = cfg.iron_bh.eval_nu_dnu(b2);
        let mut lka = 0.0_f64;
        for r in 0..3 {
            let s = tri.k0[r][0] * ae[0] + tri.k0[r][1] * ae[1] + tri.k0[r][2] * ae[2];
            lka += le[r] * s;
        }
        let dr_e = df * (nu_iron - NU0) * lka;
        d_obj_d_rho[ei] = dj_drho_explicit[ei] - dr_e;
    }

    Ok(MagAdjointResult {
        objective: j_val,
        d_obj_d_rho,
        az,
        elem_b,
        newton_iters: iters,
        relative_residual: rel_res,
    })
}

// =================================================================================================
// Unit Tests
// =================================================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn prius_and_ev_baseline_magnet_mass_and_stage0_dfm() {
        // 1. Verify exact closed-form magnet mass against ORNL 2010 Prius dimensions:
        //    8 poles * 2 legs/pole * 50.8 mm * 7500 kg/m^3 * (17.88 mm * 7.16 mm) = 0.780415 kg.
        let prius = MotorTopOptSpec::prius_2010_ipm();
        let th_prius = prius.baseline_theta();
        let params_prius = prius.theta_to_rotor_params(&th_prius).unwrap();
        let mass_prius = prius.closed_form_magnet_mass_kg(&params_prius);
        let expected_prius = 16.0 * 0.0508 * 7500.0 * 0.01788 * 0.00716;
        assert!(
            (mass_prius - expected_prius).abs() < 1e-6,
            "Prius PM mass {mass_prius} != {expected_prius}"
        );

        // 2. Verify Mode A EV 150 kW hairpin & ORNL Prius baselines pass Stage 0 DFM cleanly
        //    and Mode B B-spline pocket maps cleanly.
        let prius_harness =
            CachedStatorMotorHarness::new(prius.clone(), MotorHarnessOptions::default())
                .expect("prius harness init");
        let cancel = AtomicBool::new(false);
        let mut p_state: Box<dyn Any + Send> = Box::new(());
        let st0_prius = prius_harness
            .eval_stage(0, &th_prius, false, &mut p_state, &cancel)
            .expect("prius stage 0");
        assert!(
            st0_prius.is_feasible(),
            "Prius baseline Stage 0 failed DFM constraints: {:?}",
            st0_prius.constraints
        );

        let ev_spec = MotorTopOptSpec::ev_150kw_hairpin_ipm();
        let harness =
            CachedStatorMotorHarness::new(ev_spec.clone(), MotorHarnessOptions::default())
                .expect("cached stator harness init");
        let th_base = harness.baseline().expect("baseline theta");
        let mut state: Box<dyn Any + Send> = Box::new(());
        let st0_base = harness
            .eval_stage(0, &th_base, false, &mut state, &cancel)
            .expect("stage 0 baseline");
        assert!(
            st0_base.is_feasible(),
            "baseline Stage 0 failed DFM constraints: {:?}",
            st0_base.constraints
        );
        assert!(st0_base.metrics["magnet_mass_kg"] > 1.5);
        assert!(st0_base.snapshot.is_some());

        // Mode B parameter mapping sanity check + Stage 0 containment check.
        let ev_mode_b = MotorTopOptSpec::ev_150kw_hairpin_ipm().with_mode(
            MotorParamMode::BSplineVShape {
                nu: 4,
                nv: 4,
                theta_margin_rad: 0.02,
            },
        );
        let th_b = ev_mode_b.baseline_theta();
        assert_eq!(th_b.len(), 5 + 16);
        let p_b = ev_mode_b.theta_to_rotor_params(&th_b).unwrap();
        assert!(matches!(p_b.barrier_mode, IpmBarrierMode::BSplinePocket { .. }));
        let b_harness =
            CachedStatorMotorHarness::new(ev_mode_b.clone(), MotorHarnessOptions::default())
                .expect("mode b harness init");
        let mut b_state: Box<dyn Any + Send> = Box::new(());
        let st0_b = b_harness
            .eval_stage(0, &th_b, false, &mut b_state, &cancel)
            .expect("mode b stage 0");
        assert!(
            st0_b.is_feasible(),
            "Mode B baseline Stage 0 failed: {:?}",
            st0_b.constraints
        );
        assert!(st0_b.metrics.contains_key("magnet_containment_mm"));

        // Push Mode B magnet past the inner rotor bore so SDF containment + inner web catch it in Stage 0.
        let mut th_b_bad = th_b.clone();
        th_b_bad[0] = 0.02; // pm_r_frac_0 near inner bore
        th_b_bad[2] = 0.030; // long magnet crossing inner bore
        let st0_b_bad = b_harness
            .eval_stage(0, &th_b_bad, false, &mut b_state, &cancel)
            .expect("mode b invalid stage 0");
        assert!(!st0_b_bad.is_feasible(), "bore-crossing magnet must fail Stage 0");
        let contain_c = st0_b_bad
            .constraints
            .iter()
            .find(|c| c.name == "magnet_barrier_containment_m")
            .expect("magnet_barrier_containment_m constraint");
        assert!(
            contain_c.violation > 0.0,
            "expected positive magnet_barrier_containment_m violation, got {:?}",
            contain_c
        );

        // 3. Perturb Mode A outer barrier capsule radially outward to breach min_outer_bridge_m
        //    and assert Stage 0 catches the thin-bridge violation continuously.
        let mut th_bad = th_base.clone();
        // cap_out_dr_m_0 sits at index 8 -> push outward into the outer bridge zone.
        th_bad[8] = 0.0080;
        let st0_bad = harness
            .eval_stage(0, &th_bad, false, &mut state, &cancel)
            .expect("stage 0 invalid");
        assert!(!st0_bad.is_feasible(), "thin-bridge candidate must fail Stage 0");
        let bridge_c = st0_bad
            .constraints
            .iter()
            .find(|c| c.name == "radial_bridge_m")
            .expect("radial_bridge_m constraint");
        assert!(
            bridge_c.violation > 0.0,
            "expected positive radial_bridge_m violation, got {:?}",
            bridge_c
        );

        // 4. Verify radial_bridge_m is decoupled from min_dfm_wall_m when bridge sits between
        //    min_outer_bridge_m (1.0 mm) and min_web_m (1.2 mm).
        let mut th_mid_bridge = th_base.clone();
        // Baseline EV outer bridge is ~4.4 mm; push outward by ~3.3 mm -> ~1.1 mm bridge.
        th_mid_bridge[8] = 0.0043;
        let st0_mid = harness
            .eval_stage(0, &th_mid_bridge, false, &mut state, &cancel)
            .expect("stage 0 mid bridge");
        let rb_mm = st0_mid.metrics["radial_bridge_mm"];
        assert!(
            rb_mm < 1.25 && rb_mm > 0.85,
            "test setup expected ~1.1 mm bridge, got {rb_mm:.3} mm"
        );
        let wall_mm = st0_mid.metrics["min_wall_mm"];
        // When evaluated independently on the DFM grid, min_wall_mm is not forced equal to rb_mm
        // by DfmSpec::radial_bridge overwriting it.
        assert!(
            (wall_mm - rb_mm).abs() > 1e-6 || wall_mm >= 1.2,
            "min_wall_mm ({wall_mm:.4}) should remain decoupled from radial_bridge_mm ({rb_mm:.4})"
        );
    }

    #[test]
    fn wltc_rop_matches_full_1800s_drive_cycle() {
        let spec = MotorTopOptSpec::ev_150kw_hairpin_ipm();
        // Analytic realistic EV IPM parameter set matching 150 kW envelope.
        let pmsm = PmsmSpec {
            pole_pairs: spec.pole_pairs as f64,
            rs: 0.011,
            machine: MachineKind::Linear {
                ld: 0.18e-3,
                lq: 0.52e-3,
                psif: 0.082,
            },
            k_hyst: 0.045,
            k_eddy: 0.00018,
            t_coulomb: spec.t_coulomb,
            b_visc: spec.b_visc,
        };
        let drive = MotorDrive::new(pmsm, spec.limits.clone());
        let map = compute_map(
            &drive,
            &EffMapSettings {
                speed_max_rpm: spec.speed_max_rpm,
                n_speed: 37,
                n_torque: 31,
            },
        )
        .expect("compute_map");

        let cycle = DriveCycle::wltp_class3();
        let full = simulate_drive_cycle(&cycle, &spec.vehicle, &map).expect("simulate_drive_cycle");
        let rops = compute_wltc_rop_clusters(&cycle, &spec.vehicle, 24);
        assert_eq!(rops.len(), 24);
        let w_sum: f64 = rops.iter().map(|r| r.weight).sum();
        assert!((w_sum - 1.0).abs() < 1e-9, "ROP weight sum {w_sum} != 1");

        let rop_eval = eval_wltc_rop_from_map(&rops, &map);
        let err_pp = (rop_eval.mean_motor_eff_pct - 100.0 * full.mean_motor_efficiency).abs();
        assert!(
            err_pp < 0.1,
            "WLTC ROP error {err_pp:.4} pp >= 0.1 pp (rop={:.4}%, full={:.4}%)",
            rop_eval.mean_motor_eff_pct,
            100.0 * full.mean_motor_efficiency
        );
        assert!(
            (rop_eval.unmet_wheel_wh - full.unmet_wheel_wh).abs() < 1.0,
            "unmet wheel shortfall mismatch"
        );

        let rop_drive = eval_wltc_rop_from_drive(&rops, &drive);
        let err_drive_pp =
            (rop_drive.mean_motor_eff_pct - 100.0 * full.mean_motor_efficiency).abs();
        // Exact drive operating points vs 37x31 bilinearly interpolated map differ by ~0.12 pp.
        assert!(
            err_drive_pp < 0.2,
            "WLTC drive ROP error {err_drive_pp:.4} pp >= 0.2 pp"
        );
    }

    #[test]
    fn nonlinear_mag_adjoint_matches_centered_fd() {
        // Structured Tri3 2D mesh [0, 0.06] x [0, 0.06] m representing a saturated C-core + plunger
        // actuator: C-core steel frame (passive saturated BH), coil window carrying high Jz
        // (driving peak |B| > 1.3 T), design iron region with intermediate rho_bar in [0.25, 0.90],
        // and narrow air gap strip for MaxwellStressForce evaluation.
        let nx = 12usize;
        let ny = 12usize;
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

        let mut elems = Vec::with_capacity(2 * nx * ny);
        let mut elem_region = Vec::with_capacity(2 * nx * ny);
        let mut j_src = Vec::with_capacity(2 * nx * ny);
        let mut rho_bar = Vec::with_capacity(2 * nx * ny);
        let mut design_mask = Vec::with_capacity(2 * nx * ny);

        let reg_air = 0u32;
        let reg_steel = 1u32;
        let reg_coil = 2u32;
        let reg_design = 3u32;

        for j in 0..ny {
            for i in 0..nx {
                let mut push_tri = |t: [u32; 3]| {
                    let (reg, jz, rho, mask) = if (i >= 3 && i <= 4) && (j >= 3 && j <= 7) {
                        (reg_coil, 3.0e7, 0.0, false)
                    } else if i < 2 || j >= 9 || j <= 1 {
                        (reg_steel, 0.0, 1.0, false)
                    } else if i >= 5 && i <= 8 && j >= 2 && j <= 8 {
                        let r = 0.30 + 0.60 * ((0.3 * i as f64 + 0.5 * j as f64).sin().abs());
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

        let mut mesh = Mesh {
            nodes,
            elems,
            shape: ElemShape::Tri3,
            elem_region,
            ..Default::default()
        };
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
        let coil_vec: Vec<f64> = {
            let mut v = vec![0.0_f64; mesh.nodes.len()];
            for (ei, el) in mesh.elems.iter().enumerate() {
                if mesh.elem_region_of(ei) == reg_coil {
                    let area = 0.5 * dx * dy;
                    for &nd in el {
                        v[nd as usize] += area / 3.0;
                    }
                }
            }
            v
        };
        let mst_normals = maxwell_stress_band_normals(
            &mesh,
            &[reg_air],
            ([0.044, 0.012], [0.056, 0.048]),
            [1.0, 0.0],
            dx,
        );
        assert!(!mst_normals.is_empty());

        let probe_elems: Vec<usize> = design_mask
            .iter()
            .enumerate()
            .filter_map(|(ei, &m)| m.then_some(ei))
            .step_by(9)
            .take(5)
            .collect();
        assert!(!probe_elems.is_empty());

        for (interp, obj) in [
            (
                ReluctivityInterpolation::Simp { penalty: 3.0 },
                MagAdjointObjective::FluxLinkage {
                    coil_vec: coil_vec.clone(),
                    depth: 0.05,
                },
            ),
            (
                ReluctivityInterpolation::Ramp { q: 4.0 },
                MagAdjointObjective::MagneticCoEnergy {
                    regions: Some(vec![reg_air, reg_design]),
                    depth: 0.05,
                },
            ),
            (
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
                .expect("nonlinear mag adjoint solve");
            assert!(
                res.relative_residual < 1e-10,
                "Newton failed to reach tight tolerance: rel_res={:.3e}",
                res.relative_residual
            );
            let max_b = res
                .elem_b
                .iter()
                .map(|b| b[0].hypot(b[1]))
                .fold(0.0_f64, f64::max);
            assert!(max_b > 1.1, "C-core should saturate above 1.1 T, got {max_b:.3} T");

            let eps = 1e-6;
            for &ei in &probe_elems {
                let mut rp = rho_bar.clone();
                let mut rm = rho_bar.clone();
                rp[ei] += eps;
                rm[ei] -= eps;
                let jp = eval_nonlinear_mag_adjoint(&mesh, &rp, Some(&design_mask), &cfg, &obj)
                    .unwrap()
                    .objective;
                let jm = eval_nonlinear_mag_adjoint(&mesh, &rm, Some(&design_mask), &cfg, &obj)
                    .unwrap()
                    .objective;
                let fd = (jp - jm) / (2.0 * eps);
                let adj = res.d_obj_d_rho[ei];
                let rel_err = (adj - fd).abs() / fd.abs().max(1e-10);
                assert!(
                    rel_err < 1e-5,
                    "adjoint FD mismatch at elem {ei} ({interp:?}): adj={adj:.8e}, fd={fd:.8e}, rel_err={rel_err:.2e}"
                );
            }
        }
    }

    #[test]
    fn nonlinear_mag_adjoint_matches_fem2d_solve_static_and_analytic() {
        // 1. Exact 1D magnetostatic slab benchmark:
        //    -nu0 d^2(Az)/dx^2 = Jz on [0, Lx] x [0, Ly] with Az(0) = Az(Lx) = 0, dAz/dy|_{y=0,Ly} = 0.
        //    Exact: Az(x) = (Jz / (2*nu0)) * x * (Lx - x), By(x) = -(Jz / nu0) * (x - Lx/2).
        let nx = 16usize;
        let ny = 4usize;
        let lx = 0.04_f64;
        let ly = 0.02_f64;
        let dx = lx / nx as f64;
        let dy = ly / ny as f64;
        let jz_val = 2.0e6_f64;

        let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1));
        for j in 0..=ny {
            for i in 0..=nx {
                nodes.push([i as f64 * dx, j as f64 * dy, 0.0]);
            }
        }
        let nid = |i: usize, j: usize| (j * (nx + 1) + i) as u32;
        let mut elems = Vec::with_capacity(2 * nx * ny);
        let mut elem_region = Vec::with_capacity(2 * nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                elems.push(vec![nid(i, j), nid(i + 1, j), nid(i + 1, j + 1)]);
                elem_region.push(0);
                elems.push(vec![nid(i, j), nid(i + 1, j + 1), nid(i, j + 1)]);
                elem_region.push(0);
            }
        }
        let mut slab_mesh = Mesh {
            nodes,
            elems,
            shape: ElemShape::Tri3,
            elem_region,
            ..Default::default()
        };
        slab_mesh.finalize();
        let mut dirichlet = Vec::new();
        for j in 0..=ny {
            dirichlet.push((nid(0, j) as usize, 0.0));
            dirichlet.push((nid(nx, j) as usize, 0.0));
        }
        let ne = slab_mesh.elems.len();
        let air_bh = BhCurve::linear(1.0);
        let rho_zero = vec![0.0; ne];
        let j_src = vec![jz_val; ne];
        let obj = MagAdjointObjective::MagneticCoEnergy {
            regions: None,
            depth: 1.0,
        };
        let cfg = MagAdjointConfig {
            iron_bh: &air_bh,
            interpolation: ReluctivityInterpolation::Simp { penalty: 1.0 },
            rho_min: 1e-6,
            j_src_elem: &j_src,
            rhs_nodal: &[],
            dirichlet: &dirichlet,
            periodic_pairs: &[],
            depth: 1.0,
            newton_rtol: 1e-12,
            newton_max_iters: 30,
        };
        let slab_res = eval_nonlinear_mag_adjoint(&slab_mesh, &rho_zero, None, &cfg, &obj)
            .expect("slab solve");
        let az_peak_exact = (jz_val / (2.0 * NU0)) * (0.5 * lx) * (0.5 * lx);
        for (ni, pt) in slab_mesh.nodes.iter().enumerate() {
            let x = pt[0];
            let az_exact = (jz_val / (2.0 * NU0)) * x * (lx - x);
            assert!(
                (slab_res.az[ni] - az_exact).abs() <= 5e-3 * az_peak_exact,
                "slab Az mismatch at x={x}: got {}, exact {az_exact}",
                slab_res.az[ni]
            );
        }
        for (ei, el) in slab_mesh.elems.iter().enumerate() {
            let xc = (slab_mesh.nodes[el[0] as usize][0]
                + slab_mesh.nodes[el[1] as usize][0]
                + slab_mesh.nodes[el[2] as usize][0])
                / 3.0;
            // Az(x) = (Jz / (2*nu0)) * x * (lx - x) => By = -dAz/dx = +(Jz / nu0) * (x - lx/2).
            let by_exact = (jz_val / NU0) * (xc - 0.5 * lx);
            assert!(
                (slab_res.elem_b[ei][1] - by_exact).abs() <= 2e-2 * (jz_val * lx / NU0),
                "slab By mismatch at xc={xc}: got {}, exact {by_exact}",
                slab_res.elem_b[ei][1]
            );
        }

        // 2. Direct cross-check against `mag::fem2d::Fem2dModel::solve_static` on nonlinear iron + coil.
        let nx2 = 8usize;
        let ny2 = 8usize;
        let dx2 = 0.06 / nx2 as f64;
        let dy2 = 0.06 / ny2 as f64;
        let mut nodes2 = Vec::new();
        for j in 0..=ny2 {
            for i in 0..=nx2 {
                nodes2.push([i as f64 * dx2, j as f64 * dy2, 0.0]);
            }
        }
        let nid2 = |i: usize, j: usize| (j * (nx2 + 1) + i) as u32;
        let (reg_air, reg_steel, reg_coil) = (0u32, 1u32, 2u32);
        let mut elems2 = Vec::new();
        let mut reg2 = Vec::new();
        let mut j_src2 = Vec::new();
        let mut rho2 = Vec::new();
        for j in 0..ny2 {
            for i in 0..nx2 {
                for tri in [
                    [nid2(i, j), nid2(i + 1, j), nid2(i + 1, j + 1)],
                    [nid2(i, j), nid2(i + 1, j + 1), nid2(i, j + 1)],
                ] {
                    let (rg, jz, rh) = if (i == 2 || i == 3) && (2..=5).contains(&j) {
                        (reg_coil, 2.5e7, 0.0)
                    } else if i < 2 || j >= 6 || j <= 1 {
                        (reg_steel, 0.0, 1.0)
                    } else {
                        (reg_air, 0.0, 0.0)
                    };
                    elems2.push(tri.to_vec());
                    reg2.push(rg);
                    j_src2.push(jz);
                    rho2.push(rh);
                }
            }
        }
        let mut mesh2 = Mesh {
            nodes: nodes2,
            elems: elems2,
            shape: ElemShape::Tri3,
            elem_region: reg2,
            ..Default::default()
        };
        mesh2.finalize();
        let mut dir2 = Vec::new();
        let mut dir2_nodes = Vec::new();
        for j in 0..=ny2 {
            for i in 0..=nx2 {
                if i == 0 || i == nx2 || j == 0 || j == ny2 {
                    let id = nid2(i, j);
                    dir2.push((id as usize, 0.0));
                    dir2_nodes.push(id);
                }
            }
        }
        let steel_bh = BhCurve::preset("Non-oriented electrical steel (0.35 mm)");
        let mask2 = vec![false; mesh2.elems.len()];
        let cfg2 = MagAdjointConfig {
            iron_bh: &steel_bh,
            interpolation: ReluctivityInterpolation::Simp { penalty: 3.0 },
            rho_min: 1e-4,
            j_src_elem: &j_src2,
            rhs_nodal: &[],
            dirichlet: &dir2,
            periodic_pairs: &[],
            depth: 0.05,
            newton_rtol: 1e-12,
            newton_max_iters: 60,
        };
        let adj_res = eval_nonlinear_mag_adjoint(
            &mesh2,
            &rho2,
            Some(&mask2),
            &cfg2,
            &MagAdjointObjective::MagneticCoEnergy {
                regions: None,
                depth: 0.05,
            },
        )
        .expect("adjoint nonlinear c-core");

        let mut fem = Fem2dModel::new(mesh2.clone(), 0.05).expect("Fem2dModel");
        fem.set_region(
            reg_air,
            RegionProp2D {
                mat: MagMaterial::air(),
                sigma_override: Some(0.0),
                temp_c: 25.0,
                pm_dir: None,
                j_src: 0.0,
            },
        );
        fem.set_region(
            reg_coil,
            RegionProp2D {
                mat: MagMaterial::air(),
                sigma_override: Some(0.0),
                temp_c: 25.0,
                pm_dir: None,
                j_src: 2.5e7,
            },
        );
        let mut steel_mat = MagMaterial::preset("Non-oriented electrical steel (0.35 mm)");
        steel_mat.k_stack = 1.0;
        fem.set_region(
            reg_steel,
            RegionProp2D {
                mat: steel_mat,
                sigma_override: Some(0.0),
                temp_c: 25.0,
                pm_dir: None,
                j_src: 0.0,
            },
        );
        let dir2_vals = vec![0.0; dir2_nodes.len()];
        fem.add_bc(Bc2D::Dirichlet {
            nodes: dir2_nodes,
            values: dir2_vals,
        });
        fem.prepare().expect("fem prepare");
        let fem_sol = fem.solve_static(&[]).expect("fem solve_static");

        for (i, (&a_adj, &a_fem)) in adj_res.az.iter().zip(fem_sol.az.iter()).enumerate() {
            assert!(
                (a_adj - a_fem).abs() < 1e-9,
                "Az mismatch vs Fem2dModel at node {i}: adj={a_adj:.6e}, fem={a_fem:.6e}"
            );
        }
        for (ei, (&b_adj, &b_fem)) in adj_res.elem_b.iter().zip(fem_sol.elem_b.iter()).enumerate() {
            let db = (b_adj[0] - b_fem[0]).hypot(b_adj[1] - b_fem[1]);
            assert!(
                db < 1e-7,
                "elem_b mismatch vs Fem2dModel at elem {ei}: adj={b_adj:?}, fem={b_fem:?}"
            );
        }
    }

    #[test]
    fn stator_core_loss_rotation_pm_eddy_wrap_and_rasterizer() {
        let spec = MotorTopOptSpec::ev_150kw_hairpin_ipm();
        let fast_opts = MotorHarnessOptions {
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
        };
        let harness = CachedStatorMotorHarness::new(spec.clone(), fast_opts.clone())
            .expect("harness init");

        // 1. Check stator canonical cell area_sum_m2 covers 1-pole stator iron closely.
        let mut total_iron_area = 0.0_f64;
        for (ei, elem) in harness.stator_fem.elems.iter().enumerate() {
            if harness.stator_fem.mesh.elem_region_of(ei) == STATOR_REG_IRON {
                let p0 = harness.stator_fem.nodes[elem[0]];
                let p1 = harness.stator_fem.nodes[elem[1]];
                let p2 = harness.stator_fem.nodes[elem[2]];
                total_iron_area +=
                    0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])).abs();
            }
        }
        let canonical_area_sum: f64 = harness
            .stator_canonical_cells
            .iter()
            .map(|c| c.area_sum_m2)
            .sum();
        assert!(
            (canonical_area_sum - total_iron_area).abs() / total_iron_area < 0.05,
            "canonical area sum {canonical_area_sum:.6e} differs from stator iron area {total_iron_area:.6e}"
        );

        // 2. Feed a rotating fundamental field B(theta) = B0*(cos(p*(th - phi)) r_hat + sin(...) th_hat)
        //    and verify rotational slot-shift invariance in local canonical tooth frame.
        let p = spec.pole_pairs as f64;
        let slot_pitch = spec.sector_span_rad() / spec.slots_per_pole() as f64;
        let eval_rot_wave = |phi: f64| -> Vec<[f64; 2]> {
            harness
                .stator_fem
                .elems
                .iter()
                .map(|elem| {
                    let cx = (harness.stator_fem.nodes[elem[0]][0]
                        + harness.stator_fem.nodes[elem[1]][0]
                        + harness.stator_fem.nodes[elem[2]][0])
                        / 3.0;
                    let cy = (harness.stator_fem.nodes[elem[0]][1]
                        + harness.stator_fem.nodes[elem[1]][1]
                        + harness.stator_fem.nodes[elem[2]][1])
                        / 3.0;
                    let th = cy.atan2(cx);
                    let br = 1.2 * (p * (th - phi)).cos();
                    let bt = 0.4 * (p * (th - phi)).sin();
                    let (st, ct) = th.sin_cos();
                    [br * ct - bt * st, br * st + bt * ct]
                })
                .collect()
        };
        let omega = 400.0;
        let w0 = harness.estimate_stator_core_loss_w(&eval_rot_wave(0.0), omega);
        let w1 = harness.estimate_stator_core_loss_w(&eval_rot_wave(slot_pitch), omega);
        assert!(w0 > 10.0, "expected physical stator core loss > 10 W, got {w0}");
        let slot_rel = (w0 - w1).abs() / w0;
        assert!(
            slot_rel < 0.05,
            "stator core loss should be slot-shift invariant after local-frame rotation: w0={w0:.2}, w1={w1:.2}, rel={slot_rel:.4}"
        );
        let fe = p * omega / TAU;
        let kc = lamination_kc(spec.steel_sigma_s_m, spec.lamination_thickness_m);
        let p_cont = bertotti_power_density(spec.core_kh, kc, spec.core_ke, spec.core_alpha, fe, 1.2)
            + bertotti_power_density(spec.core_kh, kc, spec.core_ke, spec.core_alpha, fe, 0.4);
        let v_eff_iron =
            (spec.n_poles() as f64) * canonical_area_sum * spec.steel_k_stack * spec.stack_length_m;
        let p_ratio = (w0 / v_eff_iron) / p_cont;
        assert!(
            (0.88..=1.05).contains(&p_ratio),
            "rotated stator core loss density ratio {p_ratio:.4} outside expected [0.88, 1.05] of continuous Bertotti"
        );

        // 3. Check PM eddy loss periodic wrap interval gives phase-invariant loss for harmonic ripple.
        let mut mag_mesh = Mesh {
            nodes: vec![
                [0.06, 0.0, 0.0],
                [0.07, 0.0, 0.0],
                [0.065, 0.01, 0.0],
            ],
            elems: vec![vec![0, 1, 2]],
            shape: ElemShape::Tri3,
            elem_region: vec![ROTOR_REG_MAGNET],
            ..Default::default()
        };
        mag_mesh.finalize();
        let mut rotor_dummy = Fem2dModel::new(mag_mesh, spec.stack_length_m).unwrap();
        rotor_dummy.set_region(ROTOR_REG_MAGNET, RegionProp2D::default());
        let n_ang = 5usize;
        let angles: Vec<f64> = (0..n_ang)
            .map(|k| slot_pitch * (k as f64) / (n_ang as f64))
            .collect();
        let eval_pm_loss = |phase: f64| -> f64 {
            let hist: Vec<Vec<[f64; 2]>> = angles
                .iter()
                .map(|&a| vec![[0.08 * (TAU * a / slot_pitch + phase).sin(), 0.0]])
                .collect();
            harness.estimate_rotor_slot_harmonic_loss_w(&rotor_dummy, &hist, &angles, omega)
        };
        let pm0 = eval_pm_loss(0.0);
        let pm1 = eval_pm_loss(0.37);
        let pm2 = eval_pm_loss(1.25);
        assert!(pm0 > 0.0);
        assert!(
            (pm0 - pm1).abs() / pm0 < 1e-12 && (pm0 - pm2).abs() / pm0 < 1e-12,
            "PM eddy loss wrap must make pure harmonic loss phase-invariant: {pm0:.6e}, {pm1:.6e}, {pm2:.6e}"
        );

        // 4. Verify triangle-first rasterizer matches brute-force pixel-first scan bit-for-bit.
        let params = spec.theta_to_rotor_params(&spec.baseline_theta()).unwrap();
        let cancel = AtomicBool::new(false);
        let (rotor_mesh, _) = harness
            .build_rotor_mesh_and_sets(
                &params,
                ElemShape::Tri3,
                fast_opts.rotor_mesh_size_m,
                fast_opts.rotor_n_arc,
                fast_opts.rotor_n_rad,
                fast_opts.rotor_refine_passes,
                &cancel,
            )
            .unwrap();
        let vals: Vec<f64> = (0..rotor_mesh.elems.len())
            .map(|i| 10.0 + (i as f64) * 0.25)
            .collect();
        let snap_fast =
            rasterize_mesh_scalar_snapshot(&spec, &rotor_mesh, &vals, "test", 2.5, &fast_opts);
        let nx = fast_opts.snapshot_nx;
        let ny = fast_opts.snapshot_ny;
        let bbox = snap_fast.bbox_2d;
        let mut expected = vec![0.0_f64; nx * ny];
        for j in 0..ny {
            let y = bbox.0[1] + (bbox.1[1] - bbox.0[1]) * j as f64 / (ny - 1) as f64;
            for i in 0..nx {
                let x = bbox.0[0] + (bbox.1[0] - bbox.0[0]) * i as f64 / (nx - 1) as f64;
                for (ei, el) in rotor_mesh.elems.iter().enumerate() {
                    let p0 = rotor_mesh.nodes[el[0] as usize];
                    let p1 = rotor_mesh.nodes[el[1] as usize];
                    let p2 = rotor_mesh.nodes[el[2] as usize];
                    if point_in_tri([x, y], [p0[0], p0[1]], [p1[0], p1[1]], [p2[0], p2[1]]) {
                        expected[j * nx + i] = vals[ei] * 2.5;
                        break;
                    }
                }
            }
        }
        assert_eq!(
            snap_fast.primary_field, expected,
            "triangle-first rasterizer must match pixel-first scan bit-for-bit"
        );
    }
}
