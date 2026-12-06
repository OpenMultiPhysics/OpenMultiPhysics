//! Reactions in the lattice with two fuels that compete for too little oxygen: methane and hydrogen in a lean-O2 stream
//! (mole fractions CH4 1 %, H2 3 %, O2 1 %, rest N2: Y_CH4 = 5.908·10⁻³, Y_H2 = 2.227·10⁻³, Y_O2 = 1.178·10⁻²; the
//! stoichiometric need, 3.989·Y_CH4 + 7.936·Y_H2 = 0.0412, is 3.5 × the O2) flows at 0.8 m/s through the periodic 2D
//! channel of `cfd_reaction_plug_flow` (0.2 m, 1 mm cells), isothermal at 1100 K. Hydrogen burns within a few cells
//! (k ≈ 10³ 1/s), methane slowly (k ≈ 1.5 1/s), so the O2 is used up near the inlet, where both reactions want more of
//! it within a chemistry substep than the cell holds.
//!
//! Two channels in one run differ only in the order of the fuels ('CH4, H2' and 'H2, CH4'). The kernel shares a reactant
//! that several reactions demand in proportion to their demand (`omp_ch_apply` in omp/cfd/omp_ibm.cl), so the result does
//! not depend on that order: the burned CH4 and H2 of the two channels agree to round-off (tolerance 0.2 %: the device may
//! contract the sums differently, and the work-group sums of the burned fuel are float atomics). The former sequential
//! update gave the O2 to whichever fuel came first (kernel replica: the burned CH4 differed by a factor of 1.1 to 9).
//! Balances (both channels, steady means over the last 0.4 s, 2 % unless noted):
//!   all O2 that enters burns: 3.989·CH4 burned + 7.936·H2 burned = minus the net O2 mass flow out of the box, and the
//!     exit probe sees no O2 (Y_O2 ≥ 0 and below 10⁻³ of the inflow). What enters is the convected ṁ·Y_O2
//!     (ṁ = ρ·u·H·span = 4.816·10⁻⁴ kg/s), 2 %: the far-field links carry the convective flux only (Danckwerts inflow
//!     condition). The H2 front sits on the inflow face (Y_O2 halves within the first millimetre); with the former
//!     Dirichlet link, diffusion D·ΔY/Δx (D = ν/Sc = 2.14·10⁻⁴ m²/s) added 13.4 % to the supply;
//!   mass: net O2 out of the box = −(3.989·CH4 + 7.936·H2 burned); H2O out = 2.246·CH4 + 8.936·H2 burned;
//!     CO2 out = 2.743·CH4 burned (3 %: a small flow).
//! Skipped without the FluidX3D helper or an OpenCL device.

use crate::common::*;

#[test]
fn competing_fuels_share_the_oxygen_independent_of_their_order() {
    if omp::cfd::helper::locate("omp-fluidx3d-2d").is_none() || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true) {
        eprintln!("skipped: no FluidX3D helper or no OpenCL device");
        return;
    }
    let mut b = B::new("Two fuels competing for O2 in the lattice", "");
    b.add("gas_setup", "Gas Setup", 0.0, -100.0, &[]);
    for (k, (name, list)) in [("CH4 first", "CH4, H2"), ("H2 first", "H2, CH4")].into_iter().enumerate() {
        let attrs = vec![
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("depth", n(0.1)),
            ("cells", i(200)),
            ("fluid", ch("Custom")),
            ("rho", n(0.301)),
            ("nu", n(1.5e-4)),
            ("k", n(0.072)),
            ("cp", n(1160.0)),
            ("beta", n(1.0 / 1100.0)),
            ("gravity", Value::Bool(false)),
            ("u_inf", f(FnSpec::Const { v: 0.8 })),
            ("bc_x", ch("Far field (free stream)")),
            ("bc_y", ch("Periodic")),
            ("T0", n(1100.0)),
            ("y_amb", Value::Text("CH4:0.01, H2:0.03, O2:0.01, N2:0.95".into())),
            ("reaction", ch("Global one-step (Westbrook–Dryer)")),
            ("r_fuels", Value::Text(list.into())),
            ("frame_px", i(64)),
        ];
        let dom = b.add("cfd_domain", name, 0.0, 200.0 * k as f32, &attrs);
        b.set_geom(dom, rect_asset(name, [0.0, 0.0], [0.2, 0.02], 0.0));
        let probe = b.add("cfd_probe", &format!("{name} exit"), 200.0, 200.0 * k as f32, &[("pos", v3(0.09, 0.0, 0.0))]);
        b.con(probe, "domain", dom, "objects");
    }
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.8;
    p.study.dt = 0.01;
    p.study.out_dt = 0.01;
    let r = run(&p, 0);
    let mean = |comp: &str, name: &str| {
        let v = channel(&r, comp, name);
        let n0 = r.time.iter().position(|t| *t >= 0.4).unwrap();
        v[n0..].iter().sum::<f64>() / (v.len() - n0) as f64
    };
    let (y_o2, mdot) = (1.178e-2, 0.301 * 0.8 * 0.02 * 0.1);
    let mut burned = vec![];
    for dom in ["CH4 first", "H2 first"] {
        let (b_ch4, b_h2) = (mean(dom, "CH4 burned"), mean(dom, "H2 burned"));
        assert!(b_ch4 > 0.0 && b_h2 > 0.0, "{dom}: both fuels burn (CH4 {b_ch4}, H2 {b_h2} kg/s)");
        let o2_used = 3.989 * b_ch4 + 7.936 * b_h2;
        // Danckwerts inflow: the face supplies the convected O2 only, also with the front next to it
        assert!(rel(o2_used, mdot * y_o2) < 0.02, "{dom}: O2 burned {o2_used} kg/s vs convected ṁ·Y_O2 = {} kg/s", mdot * y_o2);
        let o2_out = mean(dom, "O2 mass flow out of the box");
        assert!(rel(-o2_out, o2_used) < 0.02, "{dom}: net O2 out of the box {o2_out} kg/s vs burned {o2_used} kg/s");
        let h2o_out = mean(dom, "H2O mass flow out of the box");
        assert!(rel(h2o_out, 2.246 * b_ch4 + 8.936 * b_h2) < 0.02, "{dom}: H2O out {h2o_out} kg/s vs {} kg/s", 2.246 * b_ch4 + 8.936 * b_h2);
        let co2_out = mean(dom, "CO2 mass flow out of the box");
        assert!(rel(co2_out, 2.743 * b_ch4) < 0.03, "{dom}: CO2 out {co2_out} kg/s vs 2.743 × CH4 burned {b_ch4} kg/s");
        let y_exit = last(&r, &format!("{dom} exit"), "Y_O2");
        assert!((0.0..1e-3 * y_o2).contains(&y_exit), "{dom}: Y_O2 at the exit {y_exit}");
        burned.push((b_ch4, b_h2));
    }
    let ((c1, h1), (c2, h2)) = (burned[0], burned[1]);
    assert!(rel(c1, c2) < 2e-3, "CH4 burned depends on the order of the fuels: {c1} vs {c2} kg/s");
    assert!(rel(h1, h2) < 2e-3, "H2 burned depends on the order of the fuels: {h1} vs {h2} kg/s");
}
