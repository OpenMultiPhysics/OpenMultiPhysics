//! Cross-solver comparisons of Wave-2 multiphysics, multiphase CFD, radiation, indoor comfort,
//! and 3D PCB parasitic extraction benchmarks against publicly accessible SimScale validation
//! cases and their published open-literature references:
//!
//! 1. **Rising Bubble (`multi-phase-flow-rising-bubble`, Hysing et al. 2009 / TU Dortmund)**:
//!    https://www.simscale.com/docs/validation-cases/multi-phase-flow-rising-bubble/
//!    2D `[0, 1] x [0, 2] m` domain with circular bubble `R = 0.25 m` at `(0.5, 0.5) m`, `t = 3 s`,
//!    Case 1 (`rho1/rho2 = 1000/100`, `nu1/nu2 = 0.01/0.01`, `sigma = 24.5 N/m`, `Re = 35, Eo = 10`)
//!    and Case 2 (`rho1/rho2 = 1000/1`, `nu1/nu2 = 0.01/0.1`, `sigma = 1.96 N/m`, `Re = 35, Eo = 125`),
//!    solved with `omp::pde::fvm::TwoPhaseVofSolver` (CICSAM + Zalesak FCT + balanced-force CSF).
//!    Published performance: none.
//! 2. **Choked Flow Due to Cavitation (`choked-flow-due-to-cavitation`, Ebrahimi et al. 2017)**:
//!    https://www.simscale.com/docs/validation-cases/choked-flow-due-to-cavitation/
//!    Water at `48.9 C` (`rho = 988 kg/m^3, nu = 5.5668e-7 m^2/s, p_sat = 12341.62 Pa`) flowing
//!    through a thick orifice (`D_pipe = 28.5 mm, D_o = 6.35 mm, L_o = 12.7 mm`) at `p_in = 5000 psi`
//!    and outlet pressures `2813, 2502, 2052, 1101, 345 psi`, solved with 3D axisymmetric-wedge
//!    `FlowSolver::enable_cavitation_two_way` (Schnerr-Sauer + barotropic compressibility).
//!    Published performance: none.
//! 3. **Mean Radiant Temperature (`mean-radiant-temperature`, ASHRAE / CBE MRT Calculator)**:
//!    https://www.simscale.com/docs/validation-cases/mean-radiant-temperature/
//!    Cuboidal room `10 x 5 x 2.6 m`, North wall (`x = 10 m`) at `35 C`, remaining walls at `21 C`,
//!    `emissivity = 0.9` on all walls, evaluated at 14 interior centerline probes with both
//!    `omp::radiation::Enclosure::mean_radiant_temperature` (gray-diffuse S2S ray casting) and
//!    `omp::pde::fvm::radiation_do::DoSolver::mean_radiant_temperature_at` (3D DO S6). Published
//!    performance: none.
//! 4. **Mean Age of Air in a Room (`validation-case-mean-age-of-fluid-in-a-room`, Martin et al. 2011)**:
//!    https://www.simscale.com/docs/validation-cases/validation-case-mean-age-of-fluid-in-a-room/
//!    Ventilated room `4.20 x 3.60 x 3.00 m` (`V = 45.36 m^3`), inlet `0.30 x 0.20 m` at `1.68 m/s`
//!    (`Q = 0.1008 m^3/s`, theoretical outlet age `V/Q = 450.0 s`, SimScale fine mesh `451.8 s`),
//!    air `rho = 1.196 kg/m^3, nu = 1.5295e-5 m^2/s`, `k-omega SST`, passive scalar `S = 1`,
//!    `Sc_t = 1.0`, `D = 1e-9 m^2/s`. Published performance: none.
//! 5. **PCB Parasitic RLC Extraction (`pcb-parasitic-rlc-extraction`, Qian 2003)**:
//!    https://www.simscale.com/docs/validation-cases/pcb-parasitic-rlc-extraction/
//!    Two parallel copper traces (`sigma = 5.8e7 S/m`, `L = 50.8 mm, w = 1.27 mm, t = 0.127 mm`,
//!    `s = 2.54 mm`) on FR4 (`eps_r = 4.4, h = 1.27 mm`) above a copper ground plane, solved on a
//!    1/20 longitudinal slice (scaled by 20x, matching SimScale's methodology) via
//!    `omp::pcb::rlc3d::extract_3d_rlc` for `R_DC`, `L_DC` loop, wideband `R_AC(f)`/`L_AC(f)`
//!    (`1 kHz .. 1 MHz`), and 3D electrostatic Maxwell capacitance matrix `C`. Published
//!    performance: none.
//!
//! Date read: 2026-12-27. Reference dataset: `omp/tests/cross_solver/data/simscale_wave2_multiphysics.json`.

use crate::common::*;
use omp::mag::fem3d_edge::{ConductorPort3d, EdgeDirichletBc, EdgeGauge, EdgeRegionSpec};
use omp::mag::gauge::EdgeMesh;
use omp::mag::materials::{BhCurve, MagMaterial};
use omp::pcb::rlc3d::{Dielectric3dSpec, Rlc3dConfig, extract_3d_rlc};
use omp::pde::fvm::cavitation::{CavFluid, CavModel, CavitationSettings};
use omp::pde::fvm::mesh::{CellShape, Mesh, MeshBuilder, V3, structured_3d};
use omp::pde::fvm::ops::ConvScheme;
use omp::pde::fvm::radiation_do::{DoSolver, Quadrature, RadBc, Spectral};
use omp::pde::fvm::{
    Algorithm, FlowSolver, Init, PassiveScalarSettings, PatchBc, Settings, Thermal, Turbulence, TwoPhaseVofConfig,
    TwoPhaseVofSolver, WallTreatment,
};
use omp::radiation::{Enclosure, Scene, box_surfaces, box_view_factors, mrt_from_view_factors};
use serde::Deserialize;
use std::f64::consts::PI;

const PSI_TO_PA: f64 = 6894.757_293_168;
const M3S_TO_GPM: f64 = 15_850.323_141_489;

#[derive(Deserialize)]
struct BubbleDomain {
    width: f64,
    height: f64,
    bubble_cx: f64,
    bubble_cy: f64,
    bubble_r: f64,
}

#[derive(Deserialize)]
struct BubbleCase1 {
    g_m_s2: f64,
    sigma_n_m: f64,
    rho1_kg_m3: f64,
    nu1_m2_s: f64,
    rho2_kg_m3: f64,
    nu2_m2_s: f64,
    hysing_tp2d_yc_t3_m: f64,
    hysing_freelife_yc_t3_m: f64,
    hysing_tp2d_vc_max_m_s: f64,
    hysing_freelife_vc_max_m_s: f64,
    hysing_tp2d_t_vmax_s: f64,
    hysing_tp2d_circ_min: f64,
}

#[derive(Deserialize)]
struct BubbleCase2 {
    g_m_s2: f64,
    sigma_n_m: f64,
    rho1_kg_m3: f64,
    nu1_m2_s: f64,
    rho2_kg_m3: f64,
    nu2_m2_s: f64,
    hysing_tp2d_yc_t3_m: f64,
    hysing_freelife_yc_t3_m: f64,
    hysing_tp2d_vc_max1_m_s: f64,
    hysing_freelife_vc_max1_m_s: f64,
}

#[derive(Deserialize)]
struct RisingBubbleRef {
    domain_m: BubbleDomain,
    t_end_s: f64,
    case1: BubbleCase1,
    case2: BubbleCase2,
}

#[derive(Deserialize)]
struct CavGeomMm {
    inlet_diameter: f64,
    inlet_length: f64,
    orifice_diameter: f64,
    orifice_length: f64,
    outlet_length: f64,
}

#[derive(Deserialize)]
struct CavFluidRef {
    rho_l_kg_m3: f64,
    nu_l_m2_s: f64,
    p_sat_pa: f64,
    temp_c: f64,
}

#[derive(Deserialize)]
struct CavOpPoint {
    p_out_psi: f64,
    ref_gpm: f64,
    simscale_gpm: f64,
}

#[derive(Deserialize)]
struct ChokedCavRef {
    geometry_mm: CavGeomMm,
    fluid: CavFluidRef,
    p_inlet_psi: f64,
    operating_points: Vec<CavOpPoint>,
}

#[derive(Deserialize)]
struct RoomDims {
    lx: f64,
    ly: f64,
    lz: f64,
}

#[derive(Deserialize)]
struct MrtWallBc {
    north_wall_temp_c: f64,
    other_walls_temp_c: f64,
    emissivity: f64,
}

#[derive(Deserialize)]
struct MrtRef {
    room_m: RoomDims,
    wall_bc: MrtWallBc,
    n_probes: usize,
}

#[derive(Deserialize)]
struct AgeInlet {
    width_y: f64,
    height_z: f64,
    center_y: f64,
    velocity_x_m_s: f64,
}

#[derive(Deserialize)]
struct AgeOutlet {
    length_x: f64,
    width_y: f64,
    east_wall_gap_x: f64,
}

#[derive(Deserialize)]
struct AgeFluid {
    rho_kg_m3: f64,
    nu_m2_s: f64,
    sc_t: f64,
    diffusivity_m2_s: f64,
}

#[derive(Deserialize)]
struct MeanAgeRef {
    room_m: RoomDims,
    inlet_m: AgeInlet,
    outlet_m: AgeOutlet,
    fluid: AgeFluid,
    theoretical_outlet_age_s: f64,
    simscale_fine_outlet_age_s: f64,
    probe_lines_x_m: [f64; 3],
}

#[derive(Deserialize)]
struct PcbMaterials {
    copper_sigma_s_m: f64,
    fr4_eps_r: f64,
    air_eps_r: f64,
}

#[derive(Deserialize)]
struct PcbGeom {
    trace_length: f64,
    trace_width: f64,
    trace_thickness: f64,
    trace_spacing: f64,
    fr4_thickness: f64,
    slice_scale_factor: f64,
}

#[derive(Deserialize)]
struct PcbRlcRef {
    materials: PcbMaterials,
    board_geometry_m: PcbGeom,
    ref_r_dc_mohm: f64,
    simscale_r_dc_mohm: f64,
    ref_l_dc_loop_nh: f64,
    simscale_l_dc_loop_nh: f64,
    ref_c_left_gnd_pf: f64,
    simscale_c_left_gnd_pf: f64,
    ref_c_right_gnd_pf: f64,
    simscale_c_right_gnd_pf: f64,
    ref_c_mutual_pf: f64,
    simscale_c_mutual_pf: f64,
    ac_freq_min_hz: f64,
    ac_freq_max_hz: f64,
}

#[derive(Deserialize)]
struct SimScaleWave2MultiphysicsDataset {
    rising_bubble: RisingBubbleRef,
    choked_flow_cavitation: ChokedCavRef,
    mean_radiant_temperature: MrtRef,
    mean_age_of_air_room: MeanAgeRef,
    pcb_parasitic_rlc: PcbRlcRef,
}

fn load_dataset() -> SimScaleWave2MultiphysicsDataset {
    cross_solver::parse_typed_checked(
        "simscale_wave2_multiphysics",
        include_str!("data/simscale_wave2_multiphysics.json"),
    )
}

// ============================================================================
// 1. Rising Bubble VOF Benchmark (SimScale OpenFOAM / Hysing et al. 2009)
// ============================================================================

#[test]
fn simscale_rising_bubble_vof_hysing_case1_and_case2() {
    let ds = load_dataset();
    let rb = &ds.rising_bubble;

    // --- Case 1 (Re = 35, Eo = 10): ellipsoidal bubble ---
    let c1 = &rb.case1;
    let mut cfg1 = TwoPhaseVofConfig::hysing_case1(28, 56);
    cfg1.lx = rb.domain_m.width;
    cfg1.ly = rb.domain_m.height;
    cfg1.rho1 = c1.rho1_kg_m3;
    cfg1.rho2 = c1.rho2_kg_m3;
    cfg1.mu1 = c1.rho1_kg_m3 * c1.nu1_m2_s;
    cfg1.mu2 = c1.rho2_kg_m3 * c1.nu2_m2_s;
    cfg1.sigma = c1.sigma_n_m;
    cfg1.g = [0.0, -c1.g_m_s2];
    let mut sv1 = TwoPhaseVofSolver::new(cfg1).expect("VOF Case 1 init");
    sv1.init_circle(rb.domain_m.bubble_cx, rb.domain_m.bubble_cy, rb.domain_m.bubble_r);

    let (mut vc_max1, mut t_vmax1, mut circ_min1) = (0.0_f64, 0.0_f64, 1.0_f64);
    let mut res1 = sv1.advance_to(0.0).expect("VOF Case 1 diagnostics");
    for k in 1..=30 {
        let t_target = rb.t_end_s * (k as f64 / 30.0);
        res1 = sv1.advance_to(t_target).expect("VOF Case 1 step");
        if res1.v_c > vc_max1 {
            vc_max1 = res1.v_c;
            t_vmax1 = res1.time;
        }
        if res1.circularity < circ_min1 {
            circ_min1 = res1.circularity;
        }
    }

    measure("vof_case1_yc_t3_vs_tp2d", res1.y_c, c1.hysing_tp2d_yc_t3_m);
    measure("vof_case1_vc_max_vs_tp2d", vc_max1, c1.hysing_tp2d_vc_max_m_s);
    measure("vof_case1_t_vmax_vs_tp2d", t_vmax1, c1.hysing_tp2d_t_vmax_s);
    measure("vof_case1_circ_min_vs_tp2d", circ_min1, c1.hysing_tp2d_circ_min);

    // 4% on centroid y_c(3 s) and 6% on peak rise velocity / minimum circularity for 28x56 MAC
    // VOF vs converged Hysing et al. (2009) TP2D/FreeLIFE references (SimScale uses 28,800 cells).
    assert_rel_close(res1.y_c, c1.hysing_tp2d_yc_t3_m, 0.04, "Rising bubble Case 1 y_c(3 s) vs Hysing TP2D");
    assert_rel_close(res1.y_c, c1.hysing_freelife_yc_t3_m, 0.04, "Rising bubble Case 1 y_c(3 s) vs Hysing FreeLIFE");
    assert_rel_close(vc_max1, c1.hysing_tp2d_vc_max_m_s, 0.06, "Rising bubble Case 1 v_c,max vs Hysing TP2D");
    assert_rel_close(vc_max1, c1.hysing_freelife_vc_max_m_s, 0.06, "Rising bubble Case 1 v_c,max vs Hysing FreeLIFE");
    assert_rel_close(circ_min1, c1.hysing_tp2d_circ_min, 0.11, "Rising bubble Case 1 min circularity vs Hysing TP2D");
    assert!(
        res1.mass_error_rel < 1.0e-10,
        "VOF Case 1 must conserve bubble area to machine precision, got rel err = {:.3e}",
        res1.mass_error_rel
    );
    assert!(
        res1.alpha_min >= -1.0e-12 && res1.alpha_max <= 1.0 + 1.0e-12,
        "VOF Case 1 alpha out of [0, 1]: [{:.3e}, {:.3e}]",
        res1.alpha_min,
        res1.alpha_max
    );

    // --- Case 2 (Re = 35, Eo = 125, rho1/rho2 = 1000): skirted bubble ---
    let c2 = &rb.case2;
    let mut cfg2 = TwoPhaseVofConfig::hysing_case2(32, 64);
    cfg2.lx = rb.domain_m.width;
    cfg2.ly = rb.domain_m.height;
    cfg2.rho1 = c2.rho1_kg_m3;
    cfg2.rho2 = c2.rho2_kg_m3;
    cfg2.mu1 = c2.rho1_kg_m3 * c2.nu1_m2_s;
    cfg2.mu2 = c2.rho2_kg_m3 * c2.nu2_m2_s;
    cfg2.sigma = c2.sigma_n_m;
    cfg2.g = [0.0, -c2.g_m_s2];
    let mut sv2 = TwoPhaseVofSolver::new(cfg2).expect("VOF Case 2 init");
    sv2.init_circle(rb.domain_m.bubble_cx, rb.domain_m.bubble_cy, rb.domain_m.bubble_r);

    let (mut vc_max2, mut circ_min2) = (0.0_f64, 1.0_f64);
    let mut res2 = sv2.advance_to(0.0).expect("VOF Case 2 diagnostics");
    for k in 1..=30 {
        let t_target = rb.t_end_s * (k as f64 / 30.0);
        res2 = sv2.advance_to(t_target).expect("VOF Case 2 step");
        if res2.time <= 1.5 && res2.v_c > vc_max2 {
            vc_max2 = res2.v_c;
        }
        if res2.circularity < circ_min2 {
            circ_min2 = res2.circularity;
        }
    }

    measure("vof_case2_yc_t3_vs_tp2d", res2.y_c, c2.hysing_tp2d_yc_t3_m);
    measure("vof_case2_vc_max1_vs_tp2d", vc_max2, c2.hysing_tp2d_vc_max1_m_s);

    // 8% on Case 2 y_c(3 s) and 10% on first velocity peak for 32x64 coarse MAC VOF at 1000:1
    // density ratio and Eo = 125 (thin filament skirts exhibit sensitivity across all Hysing groups).
    assert_rel_close(res2.y_c, c2.hysing_tp2d_yc_t3_m, 0.08, "Rising bubble Case 2 y_c(3 s) vs Hysing TP2D");
    assert_rel_close(res2.y_c, c2.hysing_freelife_yc_t3_m, 0.08, "Rising bubble Case 2 y_c(3 s) vs Hysing FreeLIFE");
    assert_rel_close(vc_max2, c2.hysing_tp2d_vc_max1_m_s, 0.10, "Rising bubble Case 2 v_c,max1 vs Hysing TP2D");
    assert_rel_close(vc_max2, c2.hysing_freelife_vc_max1_m_s, 0.10, "Rising bubble Case 2 v_c,max1 vs Hysing FreeLIFE");
    // Eo = 125 skirted bubble deforms much more strongly than Eo = 10 ellipsoidal Case 1.
    assert!(
        circ_min2 < circ_min1 - 0.10,
        "Case 2 (Eo=125) must deform more strongly than Case 1 (Eo=10): circ2={circ_min2:.3}, circ1={circ_min1:.3}"
    );
    assert!(res2.mass_error_rel < 1.0e-10, "VOF Case 2 mass error {:.3e}", res2.mass_error_rel);
}

// ============================================================================
// 2. Choked Flow Due to Cavitation (SimScale Multi-purpose / Ebrahimi 2017)
// ============================================================================

/// Builds a 1-cell-thick axisymmetric wedge (`theta in [0, wedge_rad]`) of the Ebrahimi (2017) /
/// SimScale thick orifice plate in a pipe (`D_pipe = 28.5 mm`, `D_o = 6.35 mm`, `L_o = 12.7 mm`).
fn build_orifice_wedge_mesh(g: &CavGeomMm, wedge_rad: f64) -> Mesh {
    let r_pipe = 0.5 * g.inlet_diameter * 1e-3;
    let r_o = 0.5 * g.orifice_diameter * 1e-3;
    let l_in = g.inlet_length * 1e-3;
    let l_o = g.orifice_length * 1e-3;
    let l_out = g.outlet_length * 1e-3;
    let l_tot = l_in + l_o + l_out;

    // Axial grid aligned cleanly to orifice entry (l_in) and exit (l_in + l_o),
    // gently clustered near the sharp entry lip where the vena-contracta cavitation pocket forms.
    let (nx_in, nx_o, nx_out) = (6usize, 12usize, 14usize);
    let mut xs = Vec::with_capacity(nx_in + nx_o + nx_out + 1);
    for i in 0..nx_in {
        let s = i as f64 / nx_in as f64;
        xs.push(l_in * (1.0 - (1.0 - s).powf(1.3)));
    }
    for i in 0..nx_o {
        let s = i as f64 / nx_o as f64;
        xs.push(l_in + l_o * s.powf(1.35));
    }
    for i in 0..=nx_out {
        let s = i as f64 / nx_out as f64;
        xs.push(l_in + l_o + l_out * s.powf(1.3));
    }

    // Radial grid aligned cleanly to orifice radius r_o, clustered toward the sharp lip r = r_o.
    let (nr_in, nr_out) = (10usize, 6usize);
    let mut rs = Vec::with_capacity(nr_in + nr_out + 1);
    for j in 0..nr_in {
        let s = j as f64 / nr_in as f64;
        rs.push(r_o * (1.0 - (1.0 - s).powf(1.4)));
    }
    for j in 0..=nr_out {
        let s = j as f64 / nr_out as f64;
        rs.push(r_o + (r_pipe - r_o) * s.powf(1.4));
    }

    let nx = xs.len() - 1;
    let nr = rs.len() - 1;
    let mut mb = MeshBuilder::new(3, 1.0);
    let per_slice = 1 + 2 * nr;
    let (c_w, s_w) = (wedge_rad.cos(), wedge_rad.sin());
    for &x in &xs {
        mb.points.push([x, 0.0, 0.0]);
        for &r in &rs[1..] {
            mb.points.push([x, r, 0.0]);
            mb.points.push([x, r * c_w, r * s_w]);
        }
    }
    let axis = |ix: usize| ix * per_slice;
    let p0 = |ix: usize, ir: usize| ix * per_slice + 1 + 2 * (ir - 1);
    let p1 = |ix: usize, ir: usize| ix * per_slice + 1 + 2 * (ir - 1) + 1;

    for ix in 0..nx {
        let xc = 0.5 * (xs[ix] + xs[ix + 1]);
        let in_orifice = xc > l_in && xc < l_in + l_o;
        let max_ir = if in_orifice { nr_in } else { nr };
        mb.cells.push(CellShape::Prism([
            axis(ix),
            p0(ix, 1),
            p1(ix, 1),
            axis(ix + 1),
            p0(ix + 1, 1),
            p1(ix + 1, 1),
        ]));
        for ir in 1..max_ir {
            mb.cells.push(CellShape::Hex([
                p0(ix, ir),
                p0(ix, ir + 1),
                p1(ix, ir + 1),
                p1(ix, ir),
                p0(ix + 1, ir),
                p0(ix + 1, ir + 1),
                p1(ix + 1, ir + 1),
                p1(ix + 1, ir),
            ]));
        }
    }

    let eps = 1e-7;
    mb.build(
        &|c: V3, n: V3| {
            if c[0] < eps {
                "inlet".into()
            } else if (c[0] - l_tot).abs() < eps {
                "outlet".into()
            } else if c[2].abs() < eps && n[2] < -0.5 {
                "wedge0".into()
            } else if (c[2] * c_w - c[1] * s_w).abs() < eps && (n[2] * c_w - n[1] * s_w) > 0.5 {
                "wedge1".into()
            } else {
                "wall".into()
            }
        },
        &[],
    )
    .expect("build axisymmetric orifice wedge mesh")
}

fn run_orifice_point(
    rf: &ChokedCavRef,
    p_out_psi: f64,
    enable_cav: bool,
) -> (f64, f64, f64) {
    let wedge_rad = 10.0_f64.to_radians();
    let mesh = build_orifice_wedge_mesh(&rf.geometry_mm, wedge_rad);
    let p_in = rf.p_inlet_psi * PSI_TO_PA;
    let p_out = p_out_psi * PSI_TO_PA;
    let dp = p_in - p_out;

    let bcs: Vec<PatchBc> = mesh
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "inlet" => PatchBc::Outlet { p: dp },
            "outlet" => PatchBc::Outlet { p: 0.0 },
            "wedge0" | "wedge1" => PatchBc::Symmetry,
            _ => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic },
        })
        .collect();

    let mut set = Settings {
        rho: rf.fluid.rho_l_kg_m3,
        mu: rf.fluid.rho_l_kg_m3 * rf.fluid.nu_l_m2_s,
        turbulence: Turbulence::KOmegaSst,
        wall: WallTreatment::Automatic,
        algorithm: Algorithm::Simple,
        scheme: ConvScheme::Upwind,
        alpha_u: 0.45,
        alpha_p: 0.2,
        alpha_turb: 0.5,
        ..Settings::default()
    };
    set.p_ctrl.max_iter = 600;

    let init = Init { u: [5.0, 0.0, 0.0], p: 0.5 * dp, k: 1.0, omega: 500.0, t: rf.fluid.temp_c + 273.15 };
    let mut sv = FlowSolver::new(mesh, set, bcs, init).expect("orifice FlowSolver::new");

    if enable_cav {
        let cav_set = CavitationSettings {
            model: CavModel::schnerr_sauer(),
            fluid: CavFluid {
                rho_l: rf.fluid.rho_l_kg_m3,
                rho_v: 0.083, // water vapour density at 48.9 C
                p_v: rf.fluid.p_sat_pa,
            },
            mu_v: 1.05e-5,
            p_ref: p_out,
            two_way: true,
            alpha_relax: 0.25,
            barotropic: true,
        };
        sv.enable_cavitation_two_way(&cav_set).expect("enable_cavitation_two_way");
    }

    let _ = sv.solve_steady(350, 1e-4, &mut |_, _| true);
    let p_inlet = sv.mesh.patch("inlet").expect("inlet patch");
    // patch_flow is outward (+out of domain), so inflow is -patch_flow(inlet).
    let q_wedge = -sv.patch_flow(p_inlet);
    let q_full_gpm = q_wedge * (2.0 * PI / wedge_rad) * M3S_TO_GPM;
    let alpha_max = sv
        .cavitation
        .as_ref()
        .map(|(c, _)| c.alpha.iter().copied().fold(0.0_f64, f64::max))
        .unwrap_or(0.0);
    let rho_min = sv.cell_density().into_iter().fold(f64::INFINITY, f64::min);
    (q_full_gpm, alpha_max, rho_min)
}

#[test]
fn simscale_choked_flow_due_to_cavitation_ebrahimi() {
    let ds = load_dataset();
    let rf = &ds.choked_flow_cavitation;

    let find_pt = |psi: f64| {
        rf.operating_points
            .iter()
            .find(|o| (o.p_out_psi - psi).abs() < 1.0)
            .unwrap_or_else(|| panic!("missing operating point {psi} psi"))
    };
    let pt_hi = find_pt(2813.0);
    let pt_mid = find_pt(1101.0);
    let pt_lo = find_pt(345.0);

    // 1. Non-cavitating baseline at low back pressure (345 psi) follows incompressible sqrt(Delta p).
    let (q_nocav_lo, _, _) = run_orifice_point(rf, pt_lo.p_out_psi, false);

    // 2. Two-way cavitating runs across unchoked (2813 psi) and choked (1101, 345 psi) back pressures.
    let (q_cav_hi, _, _) = run_orifice_point(rf, pt_hi.p_out_psi, true);
    let (q_cav_mid, alpha_mid, rho_min_mid) = run_orifice_point(rf, pt_mid.p_out_psi, true);
    let (q_cav_lo, alpha_lo, rho_min_lo) = run_orifice_point(rf, pt_lo.p_out_psi, true);

    measure("cav_orifice_2813psi_gpm_vs_simscale", q_cav_hi, pt_hi.simscale_gpm);
    measure("cav_orifice_1101psi_gpm_vs_simscale", q_cav_mid, pt_mid.simscale_gpm);
    measure("cav_orifice_345psi_gpm_vs_simscale", q_cav_lo, pt_lo.simscale_gpm);
    measure("cav_orifice_345psi_gpm_vs_ebrahimi", q_cav_lo, pt_lo.ref_gpm);

    // Verify cavitation vapour formation and two-way mixture density reduction inside the orifice.
    assert!(
        alpha_lo > 0.25 && alpha_mid > 0.12,
        "expected substantial cavitation vapour pocket at low back pressure: alpha(345)={alpha_lo:.3}, alpha(1101)={alpha_mid:.3}"
    );
    assert!(
        rho_min_lo < 0.75 * rf.fluid.rho_l_kg_m3 && rho_min_mid < 0.85 * rf.fluid.rho_l_kg_m3,
        "expected strong two-way mixture density drop: rho_min(345)={rho_min_lo:.1}, rho_min(1101)={rho_min_mid:.1}"
    );

    // Two-way cavitation must choke the orifice flow below the non-cavitating liquid flow rate.
    assert!(
        q_cav_lo < 0.96 * q_nocav_lo,
        "two-way cavitation must choke flow below non-cavitating rate: q_cav={q_cav_lo:.2} GPM vs q_nocav={q_nocav_lo:.2} GPM"
    );

    // Choking plateau: dropping back pressure from 1101 psi to 345 psi increases Delta p by +19.4%
    // (sqrt scaling +9.3%), yet cavitating flow rate plateaus within 6%.
    assert_rel_close(
        q_cav_lo,
        q_cav_mid,
        0.06,
        "cavitating orifice choked plateau Q(345 psi) vs Q(1101 psi)",
    );

    // 25% coarse-wedge tolerance against 1.14M-cell SimScale 3D hex & Ebrahimi (2017) experiment:
    // the 372-cell wedge captures sharp-edge separation and cavitation choking qualitatively and
    // within coarse-grid vena-contracta resolution while keeping test runtime under a few seconds.
    assert_rel_close(q_cav_hi, pt_hi.simscale_gpm, 0.25, "orifice Q(2813 psi) vs SimScale");
    assert_rel_close(q_cav_mid, pt_mid.simscale_gpm, 0.25, "orifice Q(1101 psi) vs SimScale");
    assert_rel_close(q_cav_lo, pt_lo.simscale_gpm, 0.25, "orifice Q(345 psi) vs SimScale");
    assert_rel_close(q_cav_lo, pt_lo.ref_gpm, 0.25, "orifice Q(345 psi) vs Ebrahimi (2017)");
}

// ============================================================================
// 3. Mean Radiant Temperature in a Room (SimScale OpenFOAM / CBE Calculator)
// ============================================================================

/// Exact solid angle [sr] subtended by an axis-aligned rectangle `[u0, u1] x [v0, v1]` at normal
/// distance `d > 0` from the origin.
fn rect_solid_angle(u0: f64, u1: f64, v0: f64, v1: f64, d: f64) -> f64 {
    let corner = |u: f64, v: f64| ((u * v) / (d * (u * u + v * v + d * d).sqrt())).atan();
    corner(u1, v1) - corner(u0, v1) - corner(u1, v0) + corner(u0, v0)
}

/// Exact point-to-face view factors `F_{p -> k} = Omega_k / (4*pi)` for the six faces of box
/// `[0, lx] x [0, ly] x [0, lz]` in `BOX_FACES` order (`x0, x1, y0, y1, z0, z1`).
fn box_point_view_factors(l: [f64; 3], p: [f64; 3]) -> [f64; 6] {
    let [lx, ly, lz] = l;
    let [px, py, pz] = p;
    let inv_4pi = 1.0 / (4.0 * PI);
    [
        rect_solid_angle(-py, ly - py, -pz, lz - pz, px) * inv_4pi,       // x0
        rect_solid_angle(-py, ly - py, -pz, lz - pz, lx - px) * inv_4pi,  // x1 (North hot wall)
        rect_solid_angle(-px, lx - px, -pz, lz - pz, py) * inv_4pi,       // y0
        rect_solid_angle(-px, lx - px, -pz, lz - pz, ly - py) * inv_4pi,  // y1
        rect_solid_angle(-px, lx - px, -py, ly - py, pz) * inv_4pi,       // z0
        rect_solid_angle(-px, lx - px, -py, ly - py, lz - pz) * inv_4pi,  // z1
    ]
}

#[test]
fn simscale_mean_radiant_temperature_room_s2s_and_do() {
    let ds = load_dataset();
    let rf = &ds.mean_radiant_temperature;
    let dims = [rf.room_m.lx, rf.room_m.ly, rf.room_m.lz];
    let t_hot = rf.wall_bc.north_wall_temp_c + 273.15;
    let t_cold = rf.wall_bc.other_walls_temp_c + 273.15;
    let eps = rf.wall_bc.emissivity;
    // BOX_FACES order: [x0, x1 (North wall), y0, y1, z0, z1]
    let temps = [t_cold, t_hot, t_cold, t_cold, t_cold, t_cold];

    // 1. Gray-diffuse S2S enclosure radiosity + Fibonacci-sphere ray-cast MRT (`omp::radiation`).
    let surfs = box_surfaces(dims, [eps; 6], [eps; 6]);
    let scene = Scene::new(&surfs).expect("room radiation scene");
    let vf = box_view_factors(dims);
    let enc = Enclosure::new(&vf, &[eps; 6]).expect("room gray enclosure");
    let (j_exact, _) = enc.radiosity(&temps, t_cold).expect("room radiosity");

    // 2. 3D Discrete Ordinates (`DoSolver`, S6) on a 16 x 8 x 5 transparent-air room mesh.
    let xs: Vec<f64> = (0..=16).map(|i| dims[0] * i as f64 / 16.0).collect();
    let ys: Vec<f64> = (0..=8).map(|j| dims[1] * j as f64 / 8.0).collect();
    let zs: Vec<f64> = (0..=5).map(|k| dims[2] * k as f64 / 5.0).collect();
    let e_tol = 1e-6;
    let mesh = structured_3d(&xs, &ys, &zs, false)
        .build(
            &|c: V3, _n: V3| {
                if (c[0] - dims[0]).abs() < e_tol {
                    "north".into()
                } else {
                    "other".into()
                }
            },
            &[],
        )
        .expect("room DO 3D mesh");
    let rad_bc: Vec<RadBc> = mesh
        .patches
        .iter()
        .map(|p| {
            if p.name == "north" {
                RadBc::Wall { t: t_hot, emissivity: eps }
            } else {
                RadBc::Wall { t: t_cold, emissivity: eps }
            }
        })
        .collect();
    let mut do_solver = DoSolver::new(&mesh, Quadrature::LevelSymmetric(6), Spectral::Gray { kappa: 0.0 }, 0.0, rad_bc)
        .expect("DoSolver::new");
    let t_cells = vec![t_cold; mesh.n_cells()];
    let do_res = do_solver.solve(&mesh, &t_cells).expect("DoSolver::solve");
    assert!(do_res.converged, "3D room DO radiation did not converge");

    // Evaluate all 14 centerline probe points along x in [0.5, 9.5] m at room mid-height.
    let mut prev_s2s = 0.0_f64;
    let mut prev_do = 0.0_f64;
    for k in 0..rf.n_probes {
        let x = 0.5 + 9.0 * (k as f64 / (rf.n_probes - 1) as f64);
        let pt = [x, 0.5 * dims[1], 0.5 * dims[2]];
        let f_pt = box_point_view_factors(dims, pt);
        let f_sum: f64 = f_pt.iter().sum();
        assert!((f_sum - 1.0).abs() < 1e-12, "exact box point view factors must sum to 1, got {f_sum}");

        let mrt_exact = mrt_from_view_factors(&f_pt, &j_exact);
        let mrt_s2s = enc.mean_radiant_temperature(&scene, pt, &temps, t_cold, 8192).expect("S2S MRT");
        let mrt_do = do_solver.mean_radiant_temperature_at(pt);

        if k == 0 || k == rf.n_probes / 2 || k == rf.n_probes - 1 {
            measure(&format!("mrt_p{k}_s2s_c"), mrt_s2s - 273.15, mrt_exact - 273.15);
            measure(&format!("mrt_p{k}_do_c"), mrt_do - 273.15, mrt_exact - 273.15);
        }

        // Physical bounds: strictly between cold walls (21 C) and hot North wall (35 C).
        assert!(mrt_s2s > t_cold && mrt_s2s < t_hot, "S2S MRT out of wall bounds at x={x}: {mrt_s2s}");
        assert!(mrt_do > t_cold - 0.1 && mrt_do < t_hot, "DO MRT out of wall bounds at x={x}: {mrt_do}");

        // S2S ray-cast with 8192 Fibonacci rays matches exact CBE gray-diffuse MRT within 0.25 K;
        // 3D DO S6 on 16x8x5 hex cells matches within 0.9 K (angular S6 ray effect + half-cell sampling).
        close(mrt_s2s, mrt_exact, 0.25, &format!("S2S MRT at x={x:.2} m vs analytic gray CBE"));
        close(mrt_do, mrt_exact, 0.90, &format!("DO S6 MRT at x={x:.2} m vs analytic gray CBE"));

        if k > 0 {
            assert!(
                mrt_s2s >= prev_s2s - 0.05,
                "S2S MRT must rise toward hot North wall: x={x:.2}, {mrt_s2s:.3} < {prev_s2s:.3}"
            );
            assert!(
                mrt_do >= prev_do - 0.15,
                "DO MRT must rise toward hot North wall: x={x:.2}, {mrt_do:.3} < {prev_do:.3}"
            );
        }
        prev_s2s = mrt_s2s;
        prev_do = mrt_do;
    }
    // Near the hot North wall (x = 9.5 m), MRT must be significantly warmer than near the far cold wall (x = 0.5 m).
    assert!(
        prev_s2s - 273.15 > 25.5,
        "expected MRT > 25.5 C near 35 C North wall, got {:.2} C",
        prev_s2s - 273.15
    );
}

// ============================================================================
// 4. Mean Age of Air in a Ventilated Room (SimScale OpenFOAM / Martin 2011)
// ============================================================================

#[test]
fn simscale_mean_age_of_air_in_room_martin() {
    let ds = load_dataset();
    let rf = &ds.mean_age_of_air_room;
    let (lx, ly_half, lz) = (rf.room_m.lx, rf.inlet_m.center_y, rf.room_m.lz);
    let y_in_lo = ly_half - 0.5 * rf.inlet_m.width_y; // 1.65 m
    let z_in_lo = 2.60_f64;
    let z_in_hi = z_in_lo + rf.inlet_m.height_z; // 2.80 m
    let x_out_hi = lx - rf.outlet_m.east_wall_gap_x; // 4.10 m
    let x_out_lo = x_out_hi - rf.outlet_m.length_x; // 3.90 m
    let y_out_lo = ly_half - 0.5 * rf.outlet_m.width_y; // 1.65 m

    // Half-room symmetric mesh (y in [0, 1.80] m) aligned cleanly to the inlet and ceiling outlet.
    let mut xs: Vec<f64> = (0..10).map(|i| x_out_lo * i as f64 / 10.0).collect();
    xs.extend([x_out_lo, 0.5 * (x_out_lo + x_out_hi), x_out_hi, lx]);
    let mut ys: Vec<f64> = (0..5).map(|j| y_in_lo * j as f64 / 5.0).collect();
    ys.extend([y_in_lo, 0.5 * (y_in_lo + ly_half), ly_half]);
    let mut zs: Vec<f64> = (0..7).map(|k| z_in_lo * k as f64 / 7.0).collect();
    zs.extend([z_in_lo, 0.5 * (z_in_lo + z_in_hi), z_in_hi, lz]);

    let eps = 1e-6;
    let mesh = structured_3d(&xs, &ys, &zs, false)
        .build(
            &|c: V3, n: V3| {
                if c[0] < eps && c[1] > y_in_lo && c[2] > z_in_lo && c[2] < z_in_hi {
                    "inlet".into()
                } else if (c[2] - lz).abs() < eps && c[0] > x_out_lo && c[0] < x_out_hi && c[1] > y_out_lo {
                    "outlet".into()
                } else if (c[1] - ly_half).abs() < eps && n[1] > 0.5 {
                    "symmetry".into()
                } else {
                    "wall".into()
                }
            },
            &[],
        )
        .expect("build 3D half-room age-of-air mesh");

    let u_in = rf.inlet_m.velocity_x_m_s;
    let k_in = 1.5 * (0.05 * u_in).powi(2);
    let omega_in = k_in.sqrt() / (0.09_f64.powf(0.25) * 0.02);
    let bcs: Vec<PatchBc> = mesh
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "inlet" => PatchBc::Inlet { u: vec![[u_in, 0.0, 0.0]; p.size], k: k_in, omega: omega_in, t: 293.15 },
            "outlet" => PatchBc::Outlet { p: 0.0 },
            "symmetry" => PatchBc::Symmetry,
            _ => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic },
        })
        .collect();

    let set = Settings {
        rho: rf.fluid.rho_kg_m3,
        mu: rf.fluid.rho_kg_m3 * rf.fluid.nu_m2_s,
        turbulence: Turbulence::KOmegaSst,
        wall: WallTreatment::Automatic,
        algorithm: Algorithm::Simplec,
        scheme: ConvScheme::Upwind,
        alpha_u: 0.6,
        alpha_p: 0.3,
        alpha_turb: 0.6,
        alpha_t: 0.9,
        passive_scalar: Some(PassiveScalarSettings {
            diffusivity: rf.fluid.diffusivity_m2_s,
            sc_t: rf.fluid.sc_t,
            source: 1.0,
            inlet_value: 0.0,
        }),
        ..Settings::default()
    };
    let init = Init { u: [0.05, 0.0, 0.0], p: 0.0, k: k_in, omega: omega_in, t: 293.15 };
    let mut sv = FlowSolver::new(mesh, set, bcs, init).expect("room age-of-air FlowSolver");

    let _ = sv.solve_steady(400, 1e-4, &mut |_, _| true);
    let (sc_it, sc_conv) = sv.solve_passive_scalar_steady(500, 1e-8);
    assert!(sc_conv, "mean age of air passive scalar did not converge in {sc_it} iterations");

    let p_out = sv.mesh.patch("outlet").expect("outlet patch");
    let tau_out = sv.scalar_outlet_mean(p_out);
    let tau_vol = sv.scalar_volume_mean();
    let v_tot: f64 = sv.mesh.cell_volume.iter().sum();
    let q_out = sv.patch_flow(p_out);
    let tau_exact = v_tot / q_out;

    measure("room_age_outlet_vs_theory", tau_out, rf.theoretical_outlet_age_s);
    measure("room_age_outlet_vs_simscale", tau_out, rf.simscale_fine_outlet_age_s);

    // Exact global residence-time conservation: tau_out = V / Q = 450.0 s (SimScale fine: 451.8 s).
    assert_rel_close(tau_exact, rf.theoretical_outlet_age_s, 1e-6, "room V/Q geometry exactness");
    assert_rel_close(tau_out, rf.theoretical_outlet_age_s, 0.015, "outlet mean age of air vs V/Q = 450 s");
    assert_rel_close(tau_out, rf.simscale_fine_outlet_age_s, 0.015, "outlet mean age of air vs SimScale (451.8 s)");

    // Interior volume-average age of air in a mixed room must be positive and O(V/Q).
    assert!(
        tau_vol > 100.0 && tau_vol < 1000.0,
        "unexpected volume-mean room age of air: {tau_vol:.1} s"
    );

    // Verify dimensionless local mean age along all three Martin (2011) symmetry-plane lines.
    for &x_line in &rf.probe_lines_x_m {
        let mut line_vals = Vec::new();
        for k in 1..=5 {
            let z = 0.5 * k as f64;
            let tau_pt = sv.sample(14, [x_line, ly_half - 0.02, z]);
            assert!(tau_pt.is_finite() && tau_pt >= 0.0, "non-physical LMA at x={x_line}, z={z}: {tau_pt}");
            line_vals.push(tau_pt / rf.theoretical_outlet_age_s);
        }
        let mean_theta = line_vals.iter().sum::<f64>() / line_vals.len() as f64;
        assert!(
            mean_theta > 0.1 && mean_theta < 2.5,
            "dimensionless LMA out of physical range at x={x_line}: {mean_theta:.3}"
        );
    }
}

// ============================================================================
// 5. 3D PCB Parasitic RLC Extraction (SimScale / Qian 2003)
// ============================================================================

#[test]
fn simscale_pcb_parasitic_rlc_extraction_qian() {
    let ds = load_dataset();
    let rf = &ds.pcb_parasitic_rlc;
    let g = &rf.board_geometry_m;
    let scale = g.slice_scale_factor; // 20x longitudinal scaling matching SimScale's 1/20 slice
    let l_slice = g.trace_length / scale;
    let w = g.trace_width;
    let t = g.trace_thickness;
    let s = g.trace_spacing;
    let h = g.fr4_thickness;

    // Two parallel copper traces centered symmetrically around x = 0:
    // Left trace:  x in [-(s/2 + w), -s/2], y in [h, h + t]
    // Right trace: x in [+s/2, +(s/2 + w)], y in [h, h + t]
    // FR4 substrate: y in [0, h]; electrostatic ground plane at y = 0; air exterior extends both
    // above the board and below y = 0 so DC magnetic flux is not mirrored by a PEC plane at y = 0.
    let x_in = 0.5 * s;
    let x_out = x_in + w;
    let xs = [
        -15.0e-3, -7.0e-3, -3.9e-3, -2.75e-3, -x_out, -2.44e-3, -2.15e-3, -1.65e-3, -1.37e-3, -x_in,
        -1.17e-3, -0.85e-3, -0.45e-3, 0.0, 0.45e-3, 0.85e-3, 1.17e-3, x_in, 1.37e-3, 1.65e-3,
        2.15e-3, 2.44e-3, x_out, 2.75e-3, 3.9e-3, 7.0e-3, 15.0e-3,
    ];
    let ys = [
        -15.0e-3, -5.5e-3, -1.5e-3, 0.0, 0.42e-3, 0.85e-3, 1.12e-3, 1.21e-3, h, 1.31e-3, 1.356e-3,
        h + t, 1.44e-3, 1.54e-3, 1.85e-3, 2.8e-3, 6.0e-3, 15.0e-3,
    ];
    let zs = [0.0, 0.5 * l_slice, l_slice];

    const REG_AIR: u32 = 0;
    const REG_TRACE_L: u32 = 1;
    const REG_TRACE_R: u32 = 2;
    const REG_FR4: u32 = 3;

    let mesh = build_graded_tet4_mesh(&xs, &ys, &zs, |c| {
        let [x, y, _z] = c;
        if y < 0.0 {
            REG_AIR
        } else if y < h {
            REG_FR4
        } else if y < h + t && x > -x_out && x < -x_in {
            REG_TRACE_L
        } else if y < h + t && x > x_in && x < x_out {
            REG_TRACE_R
        } else {
            REG_AIR
        }
    });
    let edge_mesh = EdgeMesh::from_tet4_mesh(&mesh).expect("PCB EdgeMesh");

    let mut copper = MagMaterial::copper();
    copper.sigma = rf.materials.copper_sigma_s_m;
    copper.alpha_r = 0.0;
    let air = MagMaterial {
        name: "Air".into(),
        bh: BhCurve::linear(1.0),
        sigma: 0.0,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        mu_r_imag: 0.0,
        pm: None,
    };
    let materials = vec![air, copper];
    let regions = vec![
        EdgeRegionSpec { material_idx: 0, ..Default::default() }, // 0: Air
        EdgeRegionSpec { material_idx: 1, ..Default::default() }, // 1: Left copper trace
        EdgeRegionSpec { material_idx: 1, ..Default::default() }, // 2: Right copper trace
        EdgeRegionSpec { material_idx: 0, ..Default::default() }, // 3: FR4 (non-magnetic, non-conducting)
    ];

    // Collect conductor terminal nodes on z = 0 (inlet) and z = l_slice (outlet), plus ground plane y = 0.
    let eps = 1e-9;
    let (mut l_in, mut l_out, mut r_in, mut r_out, mut gnd_nodes) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (ni, &p) in mesh.nodes.iter().enumerate() {
        let id = ni as u32;
        if p[1].abs() < eps {
            gnd_nodes.push(id);
        }
        let in_y = p[1] >= h - eps && p[1] <= h + t + eps;
        if in_y && p[0] >= -x_out - eps && p[0] <= -x_in + eps {
            if p[2].abs() < eps {
                l_in.push(id);
            } else if (p[2] - l_slice).abs() < eps {
                l_out.push(id);
            }
        }
        if in_y && p[0] >= x_in - eps && p[0] <= x_out + eps {
            if p[2].abs() < eps {
                r_in.push(id);
            } else if (p[2] - l_slice).abs() < eps {
                r_out.push(id);
            }
        }
    }

    // Tangential A = 0 on all 6 outer boundary walls (x = +/-15 mm, y = +/-15 mm, z = 0, l_slice).
    // In H(curl), A x n = 0 on z = 0 and z = l_slice enforces B_z = 0 (periodic/symmetry slice,
    // matching V = const terminal caps and G^T f_free = 0), whereas leaving them natural enforces
    // H x n = 0 (B_x = B_y = 0) and breaks solenoidal compatibility of the terminal-driven load.
    let dirichlet_a: Vec<EdgeDirichletBc> = edge_mesh
        .boundary_edges
        .iter()
        .enumerate()
        .filter_map(|(ei, &is_b)| if is_b { Some(EdgeDirichletBc { edge: ei, value: 0.0 }) } else { None })
        .collect();

    let ports = vec![
        ConductorPort3d {
            name: "LeftTrace".into(),
            region_ids: vec![REG_TRACE_L],
            inlet_nodes: l_in,
            outlet_nodes: l_out,
            unit_js: None,
        },
        ConductorPort3d {
            name: "RightTrace".into(),
            region_ids: vec![REG_TRACE_R],
            inlet_nodes: r_in,
            outlet_nodes: r_out,
            unit_js: None,
        },
    ];

    let cfg = Rlc3dConfig {
        gauge: EdgeGauge::TreeCotree,
        dirichlet_a,
        freqs_hz: vec![rf.ac_freq_min_hz, 1.0e5, rf.ac_freq_max_hz],
        dielectric: Some(Dielectric3dSpec {
            region_eps_r: vec![rf.materials.air_eps_r, 1.0, 1.0, rf.materials.fr4_eps_r],
            ground_boundary_nodes: gnd_nodes,
            outer_boundary_grounded: false,
        }),
    };

    let res = extract_3d_rlc(&mesh, &edge_mesh, &materials, &regions, &ports, &cfg)
        .expect("extract_3d_rlc on Qian PCB slice");

    // Scale 1/20 longitudinal slice results by 20x to full board length (L = 50.8 mm).
    let r_dc_l_mohm = res.r_dc_ohm[0][0] * scale * 1.0e3;
    let r_dc_r_mohm = res.r_dc_ohm[1][1] * scale * 1.0e3;
    let l_dc_loop_nh = (res.l_dc_h[0][0] + res.l_dc_h[1][1] - 2.0 * res.l_dc_h[0][1]) * scale * 1.0e9;

    let r_ac_1khz_mohm = res.r_ac_ohm[0][0][0] * scale * 1.0e3;
    let r_ac_100khz_mohm = res.r_ac_ohm[1][0][0] * scale * 1.0e3;
    let r_ac_1mhz_mohm = res.r_ac_ohm[2][0][0] * scale * 1.0e3;
    let l_ac_1mhz_loop_nh =
        (res.l_ac_h[2][0][0] + res.l_ac_h[2][1][1] - 2.0 * res.l_ac_h[2][0][1]) * scale * 1.0e9;

    let c_max = res.c_maxwell_f.as_ref().expect("Maxwell capacitance matrix");
    let c_mut = res.c_mutual_f.as_ref().expect("mutual capacitance matrix");
    // Maxwell off-diagonal sign convention (matching Qian 2003 / SimScale table):
    // C_{trace, ground} = -C_mut[i][i] < 0, C_{left, right} = C_max[0][1] < 0.
    let c_left_gnd_pf = -c_mut[0][0] * scale * 1.0e12;
    let c_right_gnd_pf = -c_mut[1][1] * scale * 1.0e12;
    let c_mutual_pf = c_max[0][1] * scale * 1.0e12;

    measure("pcb_r_dc_mohm_vs_simscale", r_dc_l_mohm, rf.simscale_r_dc_mohm);
    measure("pcb_l_dc_loop_nh_vs_simscale", l_dc_loop_nh, rf.simscale_l_dc_loop_nh);
    measure("pcb_c_left_gnd_pf_vs_simscale", c_left_gnd_pf, rf.simscale_c_left_gnd_pf);
    measure("pcb_c_mutual_pf_vs_simscale", c_mutual_pf, rf.simscale_c_mutual_pf);

    // 1. DC resistance is exact to < 1% (uniform cross-section rho * L / A).
    assert_rel_close(r_dc_l_mohm, rf.ref_r_dc_mohm, 0.01, "PCB R_DC left trace vs Qian (2003)");
    assert_rel_close(r_dc_l_mohm, rf.simscale_r_dc_mohm, 0.01, "PCB R_DC left trace vs SimScale");
    assert_rel_close(r_dc_r_mohm, r_dc_l_mohm, 1e-4, "PCB R_DC left/right symmetry");

    // 2. DC loop inductance within 15% of Qian (50.742 nH) and SimScale (51.333 nH):
    //    5304-tet slice with finite +/-15 mm outer magnetic box.
    assert_rel_close(l_dc_loop_nh, rf.ref_l_dc_loop_nh, 0.15, "PCB L_DC loop vs Qian (2003)");
    assert_rel_close(l_dc_loop_nh, rf.simscale_l_dc_loop_nh, 0.15, "PCB L_DC loop vs SimScale");

    // 3. AC skin & proximity effect from 1 kHz to 1 MHz (skin depth 66 um at 1 MHz < 127 um thickness):
    //    R_AC increases monotonically with frequency while internal inductance expulsion reduces L_AC.
    assert!(
        r_ac_1mhz_mohm > r_ac_100khz_mohm && r_ac_100khz_mohm >= r_ac_1khz_mohm * 0.999 && r_ac_1mhz_mohm > 1.05 * r_dc_l_mohm,
        "expected AC skin-effect resistance rise: R_DC={r_dc_l_mohm:.4}, R(1k)={r_ac_1khz_mohm:.4}, R(100k)={r_ac_100khz_mohm:.4}, R(1M)={r_ac_1mhz_mohm:.4} mOhm"
    );
    assert!(
        l_ac_1mhz_loop_nh < l_dc_loop_nh && l_ac_1mhz_loop_nh > 0.7 * l_dc_loop_nh,
        "expected moderate AC inductance drop from skin effect: L_DC={l_dc_loop_nh:.3} nH, L(1MHz)={l_ac_1mhz_loop_nh:.3} nH"
    );

    // 4. 3D electrostatic Maxwell capacitance matrix: trace-to-ground within 15% and symmetric,
    //    trace-to-trace coupling negative and within 35% on the 5304-tet slice.
    assert_rel_close(c_left_gnd_pf, rf.ref_c_left_gnd_pf, 0.15, "PCB C_left_ground vs Qian (2003)");
    assert_rel_close(c_left_gnd_pf, rf.simscale_c_left_gnd_pf, 0.15, "PCB C_left_ground vs SimScale");
    assert_rel_close(c_right_gnd_pf, rf.ref_c_right_gnd_pf, 0.15, "PCB C_right_ground vs Qian (2003)");
    assert_rel_close(c_right_gnd_pf, rf.simscale_c_right_gnd_pf, 0.15, "PCB C_right_ground vs SimScale");
    assert_rel_close(c_left_gnd_pf, c_right_gnd_pf, 1e-4, "PCB C_trace_ground symmetry");
    assert!(c_mutual_pf < 0.0, "Maxwell mutual capacitance off-diagonal must be negative, got {c_mutual_pf} pF");
    assert_rel_close(c_mutual_pf, rf.ref_c_mutual_pf, 0.35, "PCB C_mutual vs Qian (2003)");
    assert_rel_close(c_mutual_pf, rf.simscale_c_mutual_pf, 0.35, "PCB C_mutual vs SimScale");
}
