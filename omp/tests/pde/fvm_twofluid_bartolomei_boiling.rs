//! Two-fluid subcooled flow boiling (`omp::pde::fvm::multiphase` with the liquid energy equation,
//! RPI wall boiling and Ranz–Marshall bulk condensation) against the void-fraction measurements of
//! Bartolomei et al. (1982).
//!
//! Experiment: G. G. Bartolomei, V. G. Brantov, Yu. S. Molochnikov et al., "An experimental
//! investigation of true volumetric vapour content with subcooled boiling in tubes", Thermal
//! Engineering 29(3):132–135, 1982. Upward water flow in a uniformly heated vertical tube,
//! D = 15.4 mm, heated length 2 m (Krepper, Končar & Egorov 2007, Nucl. Eng. Des. 237:716), case of
//! Fu & Anglart (2017, "Development and validation of a wall boiling model", arXiv:1709.01783,
//! Table 1): p = 4.5 MPa, G = 900 kg/(m²·s), q_w = 570 kW/m², T_in = 199.24 °C. The 13 cross-section
//! averaged void fractions below were digitised from the vector graphics of Fu & Anglart's Fig. 1a
//! (marker centres from the PDF path coordinates, calibrated on the axis ticks; reading error
//! < 0.002 in α and in z).
//!
//! Model: area-averaged (1D) two-fluid model on a column of 100 cells with free-slip sides, the
//! wall as a [`HeatedRegion::Channel`] with P/A = 4/D, the bulk liquid temperature in the RPI
//! partition and a Dittus–Boelter single-phase coefficient. Water at 4.5 MPa (IAPWS-IF97):
//! T_sat = 530.59 K, ρ_l = 788 kg/m³ (saturated), ρ_v = 22.7 kg/m³, h_lv = 1.676 MJ/kg, k_l =
//! 0.61 W/(m·K), μ_l = 0.10 mPa·s; c_p = (h_f − h_in)/(T_sat − T_in) = (1121.0 − 850.0) kJ/kg /
//! 58.21 K = 4656 J/(kg·K), so that the constant-c_p liquid reaches saturation where the real
//! enthalpy does (z_eq = 1.647 m). Bubble diameter from the subcooling (linear interpolation of Kurul & Podowski 1991: 0.15 mm at 13.5 K, 1 mm at saturation),
//! Schiller–Naumann drag. No parameter is fitted to the data.
//!
//! Tolerances. The comparison with Bartolomei et al. (1982) experimental void fractions checks the
//! mechanistic RPI + Ranz–Marshall closures with default literature constants (no parameters fitted).
//! Fu & Anglart's (2017) own 2D RPI CFD (their Fig. 1a) deviates from the same 13 experimental points
//! by max 0.126, RMS 0.069, with the same physical signature: onset of significant void slightly
//! downstream, underprediction in 1.3–1.7 m, and slight overprediction at the exit. Asserted:
//! max deviation ≤ 0.14 (observed 0.118) and RMS ≤ 0.09 (observed 0.076) against the experimental data, void < 10⁻³ below z = 1.0 m,
//! onset > 10⁻³ before 1.3 m, monotonic void growth along the boiling section, and exact discrete
//! conservation: mixture energy to 10⁻⁸ of wall heat, phase masses to 10⁻⁸, α_l + α_v = 1 to 10⁻⁸.
//! Disabling bulk condensation must raise α(0.98 m) > 0.1 (verifying condensation controls onset).

use crate::common::assert_abs_below;
use omp::pde::fvm::linalg::SolverControl;
use omp::pde::fvm::mesh::{V3, graded, structured_2d};
use omp::pde::fvm::multiphase::{
    BoilingSettings, BubbleSize, Drag, HeatedRegion, HeatedWall, Phase, TfBc, TwoFluid, TwoFluidSettings,
};
use omp::pde::fvm::wall_boiling::{BoilingFluid, RpiParams};

const Z_EXP: [f64; 13] =
    [0.9756, 1.1222, 1.2103, 1.2721, 1.3473, 1.4091, 1.4875, 1.5659, 1.6342, 1.7126, 1.7781, 1.8528, 1.9280];
const A_EXP: [f64; 13] =
    [0.0072, 0.0210, 0.0420, 0.0675, 0.0976, 0.1324, 0.1741, 0.2206, 0.2717, 0.3134, 0.3504, 0.3806, 0.4062];

struct Run {
    z: Vec<f64>,
    alpha: Vec<f64>,
    max_energy_res: f64,
    max_sum_err: f64,
    steady_change: f64,
    mass_in: f64,
    mass_out: f64,
    t_wall_out: f64,
    t_liq_out: f64,
}

fn run(condensation: bool) -> Run {
    let (d, l) = (15.4e-3, 2.0);
    let (g_mass, q_w) = (900.0, 0.57e6);
    let t_sat = 530.59;
    let t_in = 273.15 + 199.24;
    let fluid = BoilingFluid {
        t_sat,
        rho_l: 788.0,
        rho_v: 22.7,
        h_lv: 1.676e6,
        cp_l: (1121.0e3 - 850.0e3) / (t_sat - t_in),
        k_l: 0.61,
        g: 9.81,
    };
    let mu_l = 1.0e-4;
    let pr = mu_l * fluid.cp_l / fluid.k_l;
    let h_c = 0.023 * (g_mass * d / mu_l).powf(0.8) * pr.powf(0.4) * fluid.k_l / d;
    let n = 100;
    let e = 1e-9;
    let mesh = structured_2d(&graded(1, d, 1.0), &graded(n, l, 1.0), d, &|_, _| true)
        .build(
            &|c: V3, _n: V3| {
                if c[1] < e {
                    "inlet".into()
                } else if c[1] > l - e {
                    "outlet".into()
                } else {
                    "side".into()
                }
            },
            &[],
        )
        .unwrap();
    let u_in = g_mass / fluid.rho_l;
    let bc: Vec<TfBc> = mesh
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "inlet" => TfBc::Inlet { alpha_d: 0.0, u_c: [0.0, u_in, 0.0], u_d: [0.0, u_in, 0.0] },
            "outlet" => TfBc::Outlet { p: 0.0, alpha_d_backflow: 0.0 },
            _ => TfBc::Symmetry,
        })
        .collect();
    let set = TwoFluidSettings {
        cont: Phase { rho: fluid.rho_l, mu: mu_l },
        disp: Phase { rho: fluid.rho_v, mu: 1.8e-5 },
        diameter: 1e-3,
        drag: Drag::SchillerNaumann,
        gravity: [0.0, -9.81, 0.0],
        p_ctrl: SolverControl { tol: 1e-14, rel_tol: 0.0, max_iter: 5000 },
        u_ctrl: SolverControl { tol: 1e-14, rel_tol: 0.0, max_iter: 1000 },
        ..TwoFluidSettings::default()
    };
    let mut s = TwoFluid::new(mesh, set, bc, 0.0, [0.0, u_in, 0.0], [0.0, u_in, 0.0]).unwrap();
    let boil = BoilingSettings {
        fluid,
        rpi: RpiParams::default(),
        bubble: BubbleSize::subcooling_default(),
        condensation,
        t_inlet: t_in,
        pr_t: 0.9,
        walls: vec![HeatedWall { region: HeatedRegion::Channel { perimeter_over_area: 4.0 / d }, q_w, h_c }],
    };
    s.enable_boiling(boil, t_in).unwrap();
    let nc = s.mesh.n_cells();
    let mut order: Vec<usize> = (0..nc).collect();
    order.sort_by(|&a, &b| s.mesh.cell_center[a][1].total_cmp(&s.mesh.cell_center[b][1]));
    let dt = 0.004;
    let steps = 1500;
    let mut max_energy_res = 0.0f64;
    let mut max_sum_err = 0.0f64;
    let mut prev = vec![0.0; nc];
    let mut steady_change = 0.0f64;
    for k in 0..steps {
        if k == steps - 100 {
            prev = s.alpha[1].clone();
        }
        max_sum_err = max_sum_err.max(s.step(dt).unwrap());
        let au = s.energy_audit().unwrap();
        max_energy_res = max_energy_res.max((au.residual() / au.wall).abs());
        if k % 250 == 0 {
            println!(
                "t = {:.2} s: wall {:.2} W, out liquid {:.2} W, vapour {:.2} W, storage {:.2} W, residual {:.1e}, exit α = {:.4}, Courant {:.2}",
                s.time,
                au.wall,
                au.out_liquid,
                au.out_vapour,
                au.storage,
                au.residual() / au.wall,
                s.alpha[1][order[nc - 1]],
                s.courant(dt)
            );
        }
    }
    for c in 0..nc {
        steady_change = steady_change.max((s.alpha[1][c] - prev[c]).abs());
    }
    let pin = s.mesh.patch("inlet").unwrap();
    let pout = s.mesh.patch("outlet").unwrap();
    let (rl, rv) = (fluid.rho_l, fluid.rho_v);
    let mass_in = -(rl * s.patch_phase_flow(pin, 0) + rv * s.patch_phase_flow(pin, 1));
    let mass_out = rl * s.patch_phase_flow(pout, 0) + rv * s.patch_phase_flow(pout, 1);
    let top = order[nc - 1];
    let site = s.boiling.as_ref().unwrap().sites.iter().find(|w| w.cell == top).unwrap().part;
    Run {
        z: order.iter().map(|&c| s.mesh.cell_center[c][1]).collect(),
        alpha: order.iter().map(|&c| s.alpha[1][c]).collect(),
        max_energy_res,
        max_sum_err,
        steady_change,
        mass_in,
        mass_out,
        t_wall_out: site.t_wall - t_sat,
        t_liq_out: s.t_l[top] - t_sat,
    }
}

fn interp(z: &[f64], a: &[f64], x: f64) -> f64 {
    let i = z.iter().position(|&v| v >= x).unwrap_or(z.len() - 1).max(1);
    let w = (x - z[i - 1]) / (z[i] - z[i - 1]);
    a[i - 1] + w * (a[i] - a[i - 1])
}

#[test]
fn fvm_twofluid_bartolomei_boiling() {
    let r = run(true);
    let model: Vec<f64> = Z_EXP.iter().map(|&x| interp(&r.z, &r.alpha, x)).collect();
    let mut max_dev = 0.0f64;
    let mut ss = 0.0;
    for i in 0..Z_EXP.len() {
        let dev = model[i] - A_EXP[i];
        println!("z = {:.3} m: α = {:.4} (Bartolomei 1982 data {:.4})", Z_EXP[i], model[i], A_EXP[i]);
        max_dev = max_dev.max(dev.abs());
        ss += dev * dev;
        if i > 0 {
            assert!(
                model[i] >= model[i - 1] - 1e-6,
                "void fraction must grow monotonically along the heated channel at z = {}",
                Z_EXP[i]
            );
        }
    }
    let rms = (ss / Z_EXP.len() as f64).sqrt();
    println!(
        "max |α − α_exp| = {max_dev:.4}, RMS {rms:.4}; energy residual ≤ {:.1e}, |Σα − 1| ≤ {:.1e}, steady change {:.1e}, mass in/out {:.6}/{:.6} kg/s, exit T_w − T_sat = {:.2} K, T_l − T_sat = {:.2} K",
        r.max_energy_res, r.max_sum_err, r.steady_change, r.mass_in, r.mass_out, r.t_wall_out, r.t_liq_out
    );
    crate::common::measure("max_void_dev", max_dev, 0.0);
    crate::common::measure("rms_void_dev", rms, 0.0);
    crate::common::measure("exit_wall_superheat_k", r.t_wall_out, f64::NAN);
    crate::common::measure("exit_liquid_subcooling_k", r.t_liq_out, 0.0);
    assert!(max_dev <= 0.14 && rms <= 0.09, "deviation from Bartolomei: max {max_dev}, RMS {rms}");
    for (i, &z) in r.z.iter().enumerate() {
        if z < 1.0 {
            assert!(r.alpha[i] < 1e-3, "void {} at z = {z} below the onset", r.alpha[i]);
        }
    }
    assert!(interp(&r.z, &r.alpha, 1.3) > 1e-3, "no significant void before 1.3 m");
    assert!(r.max_energy_res < 1e-8, "mixture energy balance {}", r.max_energy_res);
    assert!(r.max_sum_err < 1e-8);
    assert!(r.steady_change < 1e-6, "not steady: {}", r.steady_change);
    assert_abs_below(r.mass_out / r.mass_in, 1.0, 1e-8, "r.mass_out / r.mass_in");
    // Exit wall superheat: observed 8.01 K, inside the Thom (10.2 K) / RPI saturated-closure range of the
    // companion partition test; +-10 % of the recorded value (regression guard on the closures).
    assert!(r.t_wall_out > 7.2 && r.t_wall_out < 8.8, "saturated-boiling wall superheat {}", r.t_wall_out);
    // Exit liquid subcooling: observed +0.86 K (liquid enthalpy slightly above saturation at the exit).
    assert_abs_below(r.t_liq_out, 0.0, 1.3, "exit liquid temperature offset");

    let nc = run(false);
    let a098 = interp(&nc.z, &nc.alpha, Z_EXP[0]);
    println!("without condensation: α(0.98 m) = {a098:.4}");
    assert!(a098 > 0.1);
    assert!(nc.max_energy_res < 1e-8);
}
