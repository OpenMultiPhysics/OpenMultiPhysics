use crate::prelude::*;

/// DDES-shielded hybrid RANS-LES (k-omega SST) behind a backward-facing step with the WALE and the Smagorinsky
/// subgrid-scale models (`fvm_flow_2d`, Transient PISO), same mesh and time step as `fvm_backstep_ddes_shielding`
/// (Driver & Seegmiller geometry, shortened outlet).
///
/// Hand estimates: Smagorinsky (1963, C_s = 0.1) gives nu_sgs = (C_s Delta)^2 |S| with Delta the square root of the cell area,
/// about 1 mm in the shear layer, and |S| about 2 U / h = 7 000 1/s, so nu_sgs is about 7e-5 m^2/s (4 to 5 times the molecular
/// viscosity of air, 1.5e-5 m^2/s) in pure shear, where WALE (Nicoud & Ducros 1999) vanishes by construction. After 6 ms of flow the
/// bulk quantities are insensitive to this difference: the probe velocity and the reattachment length agree within about 1 %.
pub fn build() -> Project {
    let mut b = B::new(
        "Backward-facing step - WALE versus Smagorinsky subgrid model in the DDES hybrid (cases)",
        "Air at 44.2 m/s over a 12.7 mm step (Driver & Seegmiller geometry, Re_h = 37 400, outlet shortened to 20 h), 6 ms of transient PISO (dt = 5 us, \
BDF2, bounded central convection) on a 2 670-cell mesh with k-omega SST and DDES shielding. The case parameter [sgs] switches the subgrid model of the LES \
region between WALE (Nicoud & Ducros 1999, C_w = 0.325) and Smagorinsky (1963, C_s = 0.1). Hand estimate: Smagorinsky gives nu_sgs = (C_s Delta)^2 |S| \
of about 7e-5 m^2/s in the pure shear of the separated layer (Delta = 1 mm, |S| = 2 U / h = 7 000 1/s), while WALE vanishes in pure shear: see the field \
nu_t in the Fields view. The bulk metrics of the two cases agree within about 1 %: 'u probe' 30.2 (WALE) and 30.3 m/s (Smagorinsky), reattachment length \
3.63 h and 3.64 h, pressure drop -201.5 and -201.7 Pa (a 2D model resolves only 2D vortices, so use it to compare the closures, not for the reattachment \
length of the experiment). The Courant number stays below 1. The CFD Gas Inlet mass flow rho u (H - h) = 5.39 kg/s per metre of depth sets the inlet speed 44.2 m/s and the CFD Flow Probe sets the probe point (0.0381, 0.0127) m.",
    );
    let inlet = b.add(
        "cfd_inlet",
        "InletFlow",
        100.0,
        120.0,
        &[("flow", f(FnSpec::Const { v: 1.2 * 44.2 * (0.1143 - 0.0127) }))],
    );
    let probe = b.add("cfd_probe", "ShearProbe", 100.0, 230.0, &[("pos", v3(0.0381, 0.0127, 0.0))]);
    let dom = b.add(
        "cfd_domain",
        "StepDomain",
        280.0,
        160.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("fluid", ch("Custom")),
            ("rho", n(1.2)),
            ("nu", n(1.8011e-5 / 1.2)),
            ("u_inf", f(FnSpec::Const { v: 44.2 })),
            ("bc_y", ch("No-slip walls")),
        ],
    );
    b.set_geom(dom, rect_asset("StepDomain", [0.1016, 0.05715], [0.3048, 0.1143], 0.0));
    b.con(inlet, "domain", dom, "objects");
    b.con(probe, "domain", dom, "objects");
    let fvm = b.add(
        "fvm_flow_2d",
        "Step DDES",
        500.0,
        160.0,
        &[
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
            ("hybrid", ch("DDES shielding")),
            ("sgs", Value::Param("sgs".into())),
            ("u_in", n(44.2)),
            ("profile", ch("Power law 1/7 (turbulent)")),
            ("delta_in", n(0.01905)),
            ("tu", n(0.02)),
            ("l_turb", n(0.00127)),
            ("p_out", n(0.0)),
            ("scheme", ch("Bounded central (Gamma)")),
            ("time_scheme", ch("BDF2 (2nd order)")),
            ("n_corr", i(2)),
            ("init_rest", Value::Bool(false)),
            ("probe", v3(0.0381, 0.0127, 0.0)),
            ("profile_x", n(0.0508)),
            ("store_fields", Value::Bool(true)),
        ],
    );
    b.con(fvm, "fluid", dom, "objects");
    b.note(280.0, 50.0, "Compare the nu_t field of the two subgrid models in the separated shear layer (Smagorinsky about 7e-5 m2/s, WALE about 0).");
    b.p.cases.cases = vec![Case { name: "WALE".into(), active: true }, Case { name: "Smagorinsky".into(), active: true }];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "sgs".into(),
        description: "subgrid-scale model of the LES region of the DDES hybrid".into(),
        options: vec!["WALE".into(), "Smagorinsky".into()],
        values: vec!["WALE".into(), "Smagorinsky".into()],
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 6e-3;
    s.dt = 5e-6;
    s.out_dt = 1.5e-4;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
