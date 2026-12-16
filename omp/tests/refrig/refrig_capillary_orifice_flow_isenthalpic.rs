//! Fixed orifice / capillary expansion device of an R-134a cycle (Static study): the mass flow follows the orifice
//! equation ṁ = C_d·A·sqrt(2·ρ_in·(p_h − p_l)) with the density of the liquid at the valve inlet, and the expansion is
//! isenthalpic.
//!
//! Source: orifice (Bernoulli) flow of an incompressible liquid, as in ASHRAE Handbook, Refrigeration, "Refrigerant
//! control devices"; isenthalpic throttling (adiabatic, no work, negligible kinetic energy change) h_in = h_out.
//! Model: 10 cm³ compressor at 3000 rpm, condenser (air 308.15 K, 0.25 kg/s), evaporator (air 300 K, 0.15 kg/s), a
//! 0.2 mm² orifice and 3 K condenser subcooling closure. A run of the model gives ṁ = 9.29 g/s at p_h = 14.27 bar,
//! p_l = 4.49 bar, valve inlet 323.3 K (ρ ≈ 1.1·10³ kg/m³: ṁ ≈ 9.2 g/s by hand).
//! * ṁ of the compressor, of the valve and the orifice equation (with ρ_in, p_h, p_l from the channels and the property
//!   table) agree within 1 % (the table density of the subcooled liquid is a linear interpolation of the nodes);
//! * the flow area channel returns the set 0.2 mm² (the Newton solve enforces the orifice equation);
//! * h_in = h(p_h, T_in) equals h_l(p_l) + x·(h_v − h_l)(p_l) with the outlet quality x, to 1e-3 of the latent heat.

use crate::common::*;
use omp::refrig::fluid::fluid;

const R134A: &str = "R-134a (Tillner-Roth EOS)";
const CDA_MM2: f64 = 0.2;

#[test]
fn orifice_flow_and_isenthalpic_expansion() {
    let mut b = B::new("capillary cycle", "");
    let comp = b.add(
        "ref_compressor",
        "Compressor",
        0.0,
        0.0,
        &[
            ("fluid", ch(R134A)),
            ("disp", n(10.0)),
            ("eta_is", n(0.7)),
            ("f_loss", n(0.0)),
            ("eta_motor", n(1.0)),
            ("subcool", n(3.0)),
            ("rpm", f(FnSpec::Const { v: 3000.0 })),
        ],
    );
    let cond = b.add(
        "ref_condenser",
        "Condenser",
        200.0,
        0.0,
        &[("ua", n(120.0)), ("flow", n(0.25)), ("cp", n(1006.0)), ("T_in", f(FnSpec::Const { v: 308.15 }))],
    );
    let valve = b.add(
        "ref_valve",
        "Capillary",
        400.0,
        0.0,
        &[("mode", ch("Fixed orifice / capillary tube")), ("cda", n(CDA_MM2))],
    );
    let evap = b.add(
        "ref_evaporator",
        "Evaporator",
        200.0,
        200.0,
        &[("ua", n(150.0)), ("flow", n(0.15)), ("cp", n(1006.0)), ("T_in", f(FnSpec::Const { v: 300.0 }))],
    );
    b.con(comp, "out", cond, "in");
    b.con(cond, "out", valve, "in");
    b.con(valve, "out", evap, "in");
    b.con(evap, "out", comp, "in");
    b.p.study.kind = StudyKind::Static;
    b.p.study.gravity = [0.0; 3];
    let r = run(&b.p, 0);
    let fl = fluid(R134A).unwrap();
    let c = |n: &str| last(&r, "Compressor", n);
    let (md, ph, pl) = (c("mass flow"), c("discharge pressure"), c("suction pressure"));
    assert!(md > 1e-3 && ph > pl, "ṁ {md} kg/s, p_h {ph} Pa, p_l {pl} Pa");
    assert!(rel(last(&r, "Capillary", "mass flow"), md) < 1e-6);

    // orifice equation with the liquid density at the valve inlet
    let t_in = last(&r, "Capillary", "inlet temperature");
    let h_in = fl.h_pt(ph, t_in);
    let rho = fl.state(ph, h_in).rho();
    assert!(rho > 900.0 && rho < 1300.0, "liquid density {rho} kg/m³");
    let md_orifice = CDA_MM2 * 1e-6 * (2.0 * rho * (ph - pl)).sqrt();
    assert!(rel(md, md_orifice) < 0.01, "ṁ {md} kg/s vs C_d·A·sqrt(2ρΔp) = {md_orifice} kg/s");
    assert!(
        (last(&r, "Capillary", "flow area C_d·A") - CDA_MM2).abs() < 1e-3 * CDA_MM2,
        "flow area {} mm²",
        last(&r, "Capillary", "flow area C_d·A")
    );

    // isenthalpic expansion
    let sat = fl.sat(pl);
    let x = last(&r, "Capillary", "outlet quality");
    assert!(x > 0.05 && x < 0.95, "outlet quality {x}");
    let h_out = sat.hl + x * (sat.hv - sat.hl);
    assert!((h_in - h_out).abs() < 1e-3 * (sat.hv - sat.hl), "h_in {h_in} vs h_out {h_out} J/kg");
}
