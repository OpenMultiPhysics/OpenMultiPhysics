#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};

/// Laminar channel flow whose wall condition comes from the heat boundary wired to the `thermal` interface of the finite-volume flow
/// component: a Fixed Temperature sets the wall temperature (350 K and 250 K cases), a Heat Flow Source sets the wall heat flux.
/// Closed forms: flux wall Q = q 2 L; isothermal wall (fully developed estimate) Q = m_dot c_p (T_w - T_in) (1 - exp(-Nu k 2 L / (D_h m_dot c_p))).
pub fn build() -> Project {
    let mut b = B::new(
        "Channel flow with the wall condition imported from the heat network - fixed temperature and heat flux (cases)",
        "Laminar flow (rho = 1 kg/m^3, mu = 1e-3 Pa s, c_p = 1000 J/(kg K), k = 1 W/(m K), Pr = 1, parabolic inlet at 1 m/s and 300 K) in a 2 m long, 0.1 m high channel, 1 m deep \
(Flow 2D, Static, 60 x 16 cells), solved twice. 'Fixed wall' has the wall condition 'Fixed temperature', and its wall temperature is taken from the Fixed Temperature wired to its 'thermal' \
interface: case 'Hot wall' 350 K, case 'Cold wall' 250 K (the attribute t_wall is not set, so the wired value is used). 'Heated wall' has 'Heat flux' and takes the flux density from the Heat \
Flow Source wired to its interface (the source value in W is read as W/m^2: 500). Analytic check: the energy equation is linear and the flow does not depend on temperature, so the wall heat flow \
into the fluid is odd in the wall temperature difference: +4.03 kW for T_w - T_in = +50 K and -4.03 kW for -50 K (the thermal entrance region puts it 3.5 % above the fully developed estimate \
m_dot c_p (T_w - T_in) (1 - exp(-Nu k 2 L / (D_h m_dot c_p))) = 3.89 kW with Nu = 7.54 and D_h = 0.2 m). The heat-flux wall delivers exactly q 2 L = 500 x 4 m^2 = 2 kW, raising the bulk \
temperature by 2 kW / (m_dot c_p) = 20 K, in both cases. If the wired temperature were ignored, the default wall temperature 323.15 K would give the same heat flow in both cases.",
    );
    let common = |wall: &str| -> Vec<(&'static str, Value)> {
        vec![
            ("shape", ch("Channel")),
            ("length", n(2.0)),
            ("height", n(0.1)),
            ("nx", i(60)),
            ("ny", i(16)),
            ("rho", n(1.0)),
            ("mu", n(1e-3)),
            ("cp", n(1000.0)),
            ("k_th", n(1.0)),
            ("energy", yes()),
            ("u_in", n(1.0)),
            ("profile", ch("Parabolic (laminar, fully developed)")),
            ("p_out", n(0.0)),
            ("t_in", n(300.0)),
            ("wall_thermal", ch(wall)),
            ("max_iter", i(3000)),
            ("tol", n(1e-8)),
        ]
    };
    let fixed = b.add("fvm_flow_2d", "Fixed wall", 400.0, 120.0, &common("Fixed temperature"));
    let heated = b.add("fvm_flow_2d", "Heated wall", 400.0, 320.0, &common("Heat flux"));
    let tw = b.add("th_temperature", "WallTemp", 120.0, 120.0, &[("T", Value::Param("t_wall".into()))]);
    let q = b.add("th_heat_source", "WallFlux", 120.0, 320.0, &[("P", f(FnSpec::Const { v: 500.0 }))]);
    // Wired thermal boundaries take precedence over default t_wall / q_wall attributes stored by B::add.
    b.con(tw, "node", fixed, "thermal");
    b.con(q, "node", heated, "thermal");
    b.note(400.0, 20.0, "Wall heat flow: +/-4.03 kW for +/-50 K (odd in T_w - T_in); heat-flux wall q 2 L = 2 kW.");
    b.p.cases.cases = vec![Case { name: "Hot wall".into(), active: true }, Case { name: "Cold wall".into(), active: true }];
    b.p.cases.params = vec![CaseParam { name: "t_wall".into(), unit: "K".into(), description: "wall temperature taken from the wired Fixed Temperature".into(), values: vec![350.0, 250.0] }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
