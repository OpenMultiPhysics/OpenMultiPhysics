//! Liquid choices of the hydraulic tank: the glycol solutions (30 and 50 % by mass) and the diesel calibration oil.
//!
//! A laminar flow of 1 L/min through 2 m of 10 mm pipe (Re below 600 for every liquid) has the Hagen-Poiseuille pressure
//! drop dp = 128 mu L Q / (pi D^4) (Hagen 1839, Poiseuille 1840; Bird, Stewart, Lightfoot, Transport Phenomena, 2.3-21),
//! with the viscosity mu of the selected liquid at 20 C. The pressure drop of the run must follow the viscosity of the
//! liquid named on the tank, and the Reynolds number rho v D / mu its density and viscosity.
//!
//! The liquids are anchored independently of the model correlations:
//! * glycol solutions: the density at 20 C exceeds that of water (998.2 kg/m3) and lies above the ideal-volume mixing
//!   value 1 / (w / rho_g + (1 - w) / rho_w) (mixing the pure liquids contracts the volume; for 50 % propylene glycol
//!   this excess density actually exceeds pure PG 1036.0 kg/m3, reaching ~1039 kg/m3 per Melinder 2010), within 3 % of
//!   the ideal-mixing value. The viscosity increases with the glycol content and, at the same content, from the ethylene
//!   to the propylene glycol; the specific heat falls with the glycol content and stays below that of water
//!   (4182 J/(kg K));
//! * diesel calibration oil: the density at 15 C is 820 to 845 kg/m3 and the kinematic viscosity at 40 C 2.0 to
//!   2.75 mm2/s (the specification band of the calibration oil of fuel injection equipment).

use crate::common::*;
use omp::hyd::fluid::{P_ATM, fluid};
use std::f64::consts::PI;

const Q_LPM: f64 = 1.0;
const LEN: f64 = 2.0;
const DIA: f64 = 0.010;

fn laminar_pipe(option: &str) -> CaseResult {
    let mut b = B::new("tank liquid", "laminar pipe between a flow source and a tank");
    let src = b.add(
        "hyd_ambient",
        "Source",
        0.0,
        0.0,
        &[("mode", ch("Flow source")), ("fluid", ch(option)), ("q", f(FnSpec::Const { v: Q_LPM })), ("T", f(FnSpec::Const { v: 293.15 }))],
    );
    let pipe = b.add("hyd_pipe", "Pipe", 200.0, 0.0, &[("len", n(LEN)), ("d", n(DIA * 1e3)), ("rough", n(1.0)), ("k_minor", n(0.0))]);
    let tank = b.add("hyd_tank", "Tank", 400.0, 0.0, &[("fluid", ch(option)), ("T0", n(293.15))]);
    b.con(src, "node", pipe, "in");
    b.con(pipe, "out", tank, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.5;
    s.dt = 0.01;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    run(&b.p, 0)
}

#[test]
fn tank_liquid_choice_sets_the_laminar_pressure_drop_and_reynolds_number() {
    // (kind, key, option): glycol mass fraction, density of the pure glycol [kg/m3]
    let rows: [(&str, &str, &str, f64, f64); 5] = [
        ("hyd_tank", "fluid", "Diesel fuel (ISO 4113 test oil)", 0.0, 0.0),
        ("hyd_tank", "fluid", "Ethylene glycol 30 %", 0.30, 1113.2),
        ("hyd_tank", "fluid", "Ethylene glycol 50 %", 0.50, 1113.2),
        ("hyd_tank", "fluid", "Propylene glycol 30 %", 0.30, 1036.0),
        ("hyd_tank", "fluid", "Propylene glycol 50 %", 0.50, 1036.0),
    ];
    let q = Q_LPM / 60_000.0;
    let rho_w = 998.2;
    let mut mu_of = std::collections::HashMap::new();
    for (kind, key, option, w, rho_g) in rows {
        assert_eq!((kind, key), ("hyd_tank", "fluid"));
        let props = fluid(option).expect("liquid").props(293.15, P_ATM);
        let r = laminar_pipe(option);
        // pressure drop and Reynolds number of the run against the closed forms with the viscosity of the liquid
        let dp = last(&r, "Pipe", "pressure drop");
        let dp_exact = 128.0 * props.mu * LEN * q / (PI * DIA.powi(4));
        let re = last(&r, "Pipe", "Reynolds number");
        let re_exact = 4.0 * props.rho * q / (PI * DIA * props.mu);
        let tag = option.replace([' ', '%', '(', ')'], "_");
        measure(&format!("tank_liquid_dp_{tag}"), dp, dp_exact);
        measure(&format!("tank_liquid_re_{tag}"), re, re_exact);
        // laminar branch of the friction law: Re below the critical value 2300, with margin (EG 30 % reads 1017)
        assert!(re_exact < 2000.0, "{option}: Re {re_exact} is not laminar");
        // laminar friction factor 64 / Re is exact; the volume flow of the source is imposed at the density of the
        // inlet node (Tait compressibility 4e-10 1/Pa) and the pipe model has no entrance loss: -2.8e-7 (dp) and
        // +3.0e-7 (Re) observed for the diesel oil, -1.1e-7 and +1.2e-7 for ethylene glycol 30 %, so 1e-5
        assert!(rel(dp, dp_exact) < 1e-5, "{option}: pressure drop {dp} Pa against {dp_exact} Pa");
        assert!(rel(re, re_exact) < 1e-5, "{option}: Reynolds number {re} against {re_exact}");
        mu_of.insert(option, (props.mu, props.rho, props.cp, dp));
        if w > 0.0 {
            // glycol solution against the mixing bounds of the pure liquids (PG 50% contracts slightly past pure PG 1036 kg/m3)
            let ideal = 1.0 / (w / rho_g + (1.0 - w) / rho_w);
            measure(&format!("tank_liquid_rho_{tag}"), props.rho, ideal);
            assert!(props.rho > rho_w && props.rho < rho_g * 1.01, "{option}: density {} outside expected range above water", props.rho);
            assert!(props.rho > ideal * 0.999 && props.rho < ideal * 1.03, "{option}: density {} against ideal mixing {ideal}", props.rho);
            assert!(props.cp < 4182.0, "{option}: specific heat {} above water", props.cp);
        } else {
            // calibration oil band at its reference temperatures
            let rho15 = fluid(option).unwrap().props(288.15, P_ATM).rho;
            let nu40 = fluid(option).unwrap().props(313.15, P_ATM).nu;
            measure("tank_liquid_diesel_rho15", rho15, 832.5);
            measure("tank_liquid_diesel_nu40", nu40, 2.375e-6);
            assert!((820.0..=845.0).contains(&rho15), "diesel density {rho15} kg/m3 at 15 C");
            assert!((2.0e-6..=2.75e-6).contains(&nu40), "diesel viscosity {nu40} m2/s at 40 C");
        }
    }
    // ordering of the solutions, seen in the pressure drop of the runs
    let key = |name: &str| mu_of[name];
    let (eg30, eg50, pg30, pg50) =
        (key("Ethylene glycol 30 %"), key("Ethylene glycol 50 %"), key("Propylene glycol 30 %"), key("Propylene glycol 50 %"));
    let dp_water = {
        let r = laminar_pipe("Water");
        last(&r, "Pipe", "pressure drop")
    };
    assert!(dp_water < eg30.3 && eg30.3 < eg50.3, "dp: water {dp_water}, EG30 {}, EG50 {}", eg30.3, eg50.3);
    assert!(dp_water < pg30.3 && pg30.3 < pg50.3, "dp: water {dp_water}, PG30 {}, PG50 {}", pg30.3, pg50.3);
    assert!(eg30.3 < pg30.3 && eg50.3 < pg50.3, "propylene glycol is more viscous than ethylene glycol at equal content");
    assert!(eg30.1 < eg50.1 && pg30.1 < pg50.1 && pg30.1 < eg30.1, "density rises with glycol content and EG > PG");
    assert!(eg30.2 > eg50.2 && pg30.2 > pg50.2, "specific heat falls with the glycol content");
    // diesel flows with the lowest viscosity of the set at 20 C
    let diesel = key("Diesel fuel (ISO 4113 test oil)");
    assert!(diesel.3 < pg50.3, "diesel pressure drop {} Pa against PG50 {} Pa", diesel.3, pg50.3);
}

#[test]
fn dielectric_oil_on_ambient_and_tank_matches_hagen_poiseuille() {
    // Explicitly exercise ("hyd_ambient", "fluid", "Dielectric oil") and ("hyd_tank", "fluid", "Dielectric oil").
    let mut b = B::new("dielectric_oil", "laminar pipe with PMS1 dielectric silicone oil");
    let (src_kind, src_key, src_fluid) = ("hyd_ambient", "fluid", "Dielectric oil");
    let src = b.add(
        src_kind,
        "Source",
        0.0,
        0.0,
        &[
            ("mode", ch("Flow source")),
            (src_key, ch(src_fluid)),
            ("q", f(FnSpec::Const { v: Q_LPM })),
            ("T", f(FnSpec::Const { v: 293.15 })),
        ],
    );
    let pipe = b.add("hyd_pipe", "Pipe", 200.0, 0.0, &[("len", n(LEN)), ("d", n(DIA * 1e3)), ("rough", n(1.0)), ("k_minor", n(0.0))]);
    let (tank_kind, tank_key, tank_fluid) = ("hyd_tank", "fluid", "Dielectric oil");
    let tank = b.add(tank_kind, "Tank", 400.0, 0.0, &[(tank_key, ch(tank_fluid)), ("T0", n(293.15))]);
    b.con(src, "node", pipe, "in");
    b.con(pipe, "out", tank, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.5;
    s.dt = 0.01;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    let r = run(&b.p, 0);
    let props = fluid("Dielectric oil").expect("Dielectric oil").props(293.15, P_ATM);
    let q = Q_LPM / 60_000.0;
    let dp = last(&r, "Pipe", "pressure drop");
    let dp_exact = 128.0 * props.mu * LEN * q / (PI * DIA.powi(4));
    let re = last(&r, "Pipe", "Reynolds number");
    let re_exact = 4.0 * props.rho * q / (PI * DIA * props.mu);
    assert!(re_exact < 2000.0, "Dielectric oil Re {re_exact} must be laminar");
    assert!(rel(dp, dp_exact) < 1e-4, "Dielectric oil dp {dp} Pa vs exact {dp_exact} Pa");
    assert!(rel(re, re_exact) < 1e-4, "Dielectric oil Re {re} vs exact {re_exact}");
}
