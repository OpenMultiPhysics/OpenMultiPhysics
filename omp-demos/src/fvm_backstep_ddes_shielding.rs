#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Scale-resolving DDES-shielded hybrid RANS-LES versus unsteady RANS behind a backward-facing step (Driver & Seegmiller
/// geometry, shortened outlet): two transient `fvm_flow_2d` components with k-ω SST, one in RANS mode
/// and one with DDES shielding (WALE subgrid model).
///
/// Hand estimates (U = 44.2 m/s, h = 12.7 mm, Re_h = 37 400):
/// * shielding f_s = tanh[(20 r_d)³], r_d = (ν_t + ν)/(κ² y² √((S² + Ω²)/2)): in the free shear layer at
///   x = 3 h, y = h, ν_t ≈ 0.01 U h, S ≈ 2 U/h, y ≈ h give r_d ≈ 0.03 and f_s ≈ 0.2 (LES mode); in the
///   inner part of the attached boundary layer ν_t ≫ κ² y² S and f_s → 1 (validation test
///   `fvm_ddes_shielding`);
/// * eddy viscosity in the shear layer: RANS ν_t ≈ 0.01 U h ≈ 5.6·10⁻³ m²/s; WALE vanishes in pure shear
///   and stays far below it, so the hybrid model leaves the Kelvin-Helmholtz instability of the shear layer
///   undamped while URANS of this flow settles to a steady state;
/// * time step: Δt = 5 μs with the shortest streamwise cells (≈ 0.75 mm behind the step) gives a
///   convective Courant number of about 0.3; 1 200 steps per component.
pub fn build() -> Project {
    let mut bld = B::new(
        "Backward-facing step - DDES-shielded hybrid RANS-LES versus unsteady RANS (k-omega SST)",
        "Air at 44.2 m/s over a 12.7 mm step (Driver & Seegmiller geometry, Re_h = 37 400, outlet shortened to 20 h), 6 ms of transient \
PISO on the same 2 670-cell mesh with bounded central convection: k-omega SST in RANS mode (URANS) and SST with DDES shielding (WALE \
subgrid model). Check: (1) the field 'DDES shielding f_s (1 RANS, 0 LES)' is close to 1 in the attached boundary layers upstream of the \
step and drops below 0.5 in the separated shear layer behind the step edge (hand estimate from the DDES r_d at x = 3 h, y = h: f_s about \
0.2); (2) the eddy viscosity field nu_t of the DDES-shielded run in the shear layer is far below the URANS value of about 0.01 U h = 5.6e-3 m2/s \
(WALE vanishes in pure shear); (3) the probe at x = 3 h, y = h ('u probe', 'v probe') settles in the URANS run, while in the DDES-shielded run the \
shear layer rolls up into resolved vortices and the probe velocity keeps fluctuating. The 'Courant number max' channel should stay \
below about 1 (hand estimate 0.3 from U dt / dx with dx = 0.75 mm). A 2D model resolves only 2D vortices: use it to see how the shielding and the subgrid model behave, not for the \
reattachment length or turbulence statistics, which need a 3D mesh and synthetic inflow turbulence.",
    );
    let params = |hybrid: &str| -> Vec<(&'static str, Value)> {
        vec![
            ("shape", ch("Backward-facing step")),
            ("step_h", n(0.0127)),
            ("chan_h", n(0.1143)),
            ("l_up", n(0.0508)),
            ("l_down", n(0.254)),
            ("n_step", i(15)),
            ("rho", n(1.2)),
            ("mu", n(1.8011e-5)),
            ("turbulence", ch("k-ω SST")),
            ("wall_treat", ch("Automatic (wall functions)")),
            ("hybrid", ch(hybrid)),
            ("sgs", ch("WALE")),
            ("u_in", n(44.2)),
            ("profile", ch("Power law 1/7 (turbulent)")),
            ("delta_in", n(0.01905)),
            ("tu", n(0.02)),
            ("l_turb", n(0.00127)),
            ("p_out", n(0.0)),
            ("scheme", ch("Bounded central (Gamma)")),
            ("time_scheme", ch("BDF2 (2nd order)")),
            ("n_corr", i(2)),
            ("init_rest", b(false)),
            ("probe", v3(0.0381, 0.0127, 0.0)),
            ("profile_x", n(0.0508)),
            ("store_fields", b(true)),
        ]
    };
    let dom = bld.add(
        "cfd_domain",
        "StepDomain",
        240.0,
        200.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("fluid", ch("Custom")),
            ("rho", n(1.2)),
            ("nu", n(1.8011e-5 / 1.2)),
            ("u_inf", f(FnSpec::Const { v: 44.2 })),
            ("bc_x", ch("Far field (free stream)")),
            ("bc_y", ch("No-slip walls")),
        ],
    );
    bld.set_geom(dom, rect_asset("StepDomain", [0.1016, 0.05715], [0.3048, 0.1143], 0.0));
    let inlet = bld.add(
        "cfd_inlet",
        "StepInlet",
        80.0,
        200.0,
        &[
            ("mode", ch("Gas jet")),
            ("flow", f(FnSpec::Const { v: 1.2 * 44.2 * (0.1143 - 0.0127) })),
            ("T", f(FnSpec::Const { v: 293.15 })),
        ],
    );
    let urans = bld.add("fvm_flow_2d", "Step URANS", 480.0, 120.0, &params("RANS"));
    let ddes = bld.add("fvm_flow_2d", "Step DDES", 480.0, 280.0, &params("DDES shielding"));
    bld.con(inlet, "domain", dom, "objects");
    bld.con(urans, "fluid", dom, "objects");
    bld.con(ddes, "fluid", dom, "objects");
    bld.note(280.0, 40.0, "Same step, mesh and time step; compare f_s, nu_t and the probe velocity of URANS and the DDES-shielded run.");
    let s = &mut bld.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 6e-3;
    s.dt = 5e-6;
    s.out_dt = 1.5e-4;
    s.gravity = [0.0, 0.0, 0.0];
    bld.p
}
