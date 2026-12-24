//! Gas pipe wall heat through the heat interface (example `gas_pipe_heat_interface_wall_node`): air flows from a
//! 1.03 bar, 300 K supply through a 1.5 m, 20 mm pipe to a 1.0 bar exhaust; the pipe's 'heat' interface is wired to a
//! fixed-temperature node. The wire alone switches on the Dittus-Boelter wall heat transfer to the node temperature.
//! Run with a hot wall (400 K) and with the mirrored cold wall (250 K).
//!
//! References (Incropera and DeWitt, internal flow with a constant wall temperature):
//! * The stagnation temperature approaches the wall temperature exponentially, T_w − T0_out = (T_w − T_in)·exp(−NTU),
//!   NTU = h π D L/(ṁ c_p), h = Nu k/D, Nu = 0.023 Re^0.8 Pr^0.4 (Pr = 0.7 as in the component), k = μ c_p/Pr,
//!   Re = 4ṁ/(π D μ). ṁ comes from the result, μ from Sutherland's law of air (1.458·10⁻⁶ T^1.5/(T + 110.4)) and c_p
//!   from the gas mixture at the film temperature. Comparing stagnation temperature T0_out (Exhaust | outflow temperature)
//!   removes the ~1.15 K dynamic-head offset u_b²/(2 c_p) and matches the exponential reference within 1.0 K; the
//!   exit static temperature satisfies T_b + u_b²/(2 c_p) = T0_out within 0.2 K.
//! * Energy: the heat the wall node gives to the network ('heat flow in' of the fixed temperature, negative when it
//!   takes heat) is the gain of total enthalpy flux, ṁ (h(T0_out) − h(T_in)), with the stagnation temperature of the
//!   outflow of the exhaust boundary. Tolerance 0.5 % of the heat flow.
//! * Direction: the hot wall heats the gas (heat flow in > 0, T_out > T_in), the cold wall cools it (< 0, T_out < T_in)
//!   and the temperature stays between the inlet and the wall temperature.
//! * Steady state: the mass flow is the same at both ends within 1 % and the exit temperature varies by less than 0.5 K
//!   over the last quarter of the run.

use crate::common::*;

const D: f64 = 0.02;
const L: f64 = 1.5;
const T_IN: f64 = 300.0;

fn case(t_wall: f64) {
    let mut p = demo_id("gas_pipe_heat_interface_wall_node");
    set_attr(&mut p, "th_temperature", "T", f(FnSpec::Const { v: t_wall }));
    let r = run(&p, 0);
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let air = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap());

    let (ma, mb) = (last(&r, "Pipe", "mass flow a"), last(&r, "Pipe", "mass flow b"));
    assert!(ma > 5e-3 && rel(ma, mb) < 0.01, "T_w = {t_wall} K: mass flows {ma} / {mb} kg/s");
    let tb = channel(&r, "Pipe", "temperature b");
    let k = tb.len() - 1;
    assert!(
        tb[k - k / 4..].iter().all(|x| (x - tb[k]).abs() < 0.5),
        "T_w = {t_wall} K: exit temperature not settled, {:?}",
        &tb[k - k / 4..]
    );
    let (ta_out, tb_out) = (last(&r, "Pipe", "temperature a"), tb[k]);

    // exponential approach of the stagnation temperature to the wall temperature
    let t0_out = last(&r, "Exhaust", "outflow temperature");
    let ub = last(&r, "Pipe", "velocity b");
    let t_film = 0.5 * (T_IN + t0_out);
    let mu = 1.458e-6 * t_film.powf(1.5) / (t_film + 110.4);
    let cp = air.cp(t_film);
    let re = 4.0 * mb / (std::f64::consts::PI * D * mu);
    let pr: f64 = 0.7;
    let nu = 0.023 * re.powf(0.8) * pr.powf(0.4);
    let h = nu * (mu * cp / pr) / D;
    let ntu = h * std::f64::consts::PI * D * L / (mb * cp);
    let t_ref = t_wall - (t_wall - T_IN) * (-ntu).exp();
    assert!(re > 4000.0, "T_w = {t_wall} K: Re = {re} (turbulent correlation)");
    assert!(
        (t0_out - t_ref).abs() < 1.0,
        "T_w = {t_wall} K: stagnation exit {t0_out} K vs T_w − (T_w − T_in) e^−NTU = {t_ref} K (NTU = {ntu}, Re = {re}, h = {h} W/(m² K))"
    );
    let t0_from_static = tb_out + 0.5 * ub * ub / air.cp(tb_out);
    assert!(
        (t0_from_static - t0_out).abs() < 0.2,
        "T_w = {t_wall} K: T_b + u_b²/(2 cp) = {t0_from_static} K vs T0_out = {t0_out} K"
    );
    // between the inlet and the wall temperature
    let (lo, hi) = (T_IN.min(t_wall), T_IN.max(t_wall));
    assert!(
        tb_out > lo && tb_out < hi && ta_out > lo - 5.0 && ta_out < hi,
        "T_w = {t_wall} K: inlet {ta_out} K, exit {tb_out} K"
    );

    // energy balance across the interface
    let q_node = last(&r, "Wall", "heat flow in");
    let q_gas = mb * (air.h(t0_out) - air.h(T_IN));
    assert_rel_below(
        q_node,
        q_gas,
        5e-3,
        &format!("T_w = {t_wall} K: wall node heat vs gas heat gain [W] (T0_out = {t0_out} K)"),
    );
    assert_eq!(q_node > 0.0, t_wall > T_IN, "T_w = {t_wall} K: direction of the heat flow {q_node} W");
    assert_rel_below(last(&r, "Wall", "heat flow out"), -q_node, 1e-9, "heat flow out and in of the wall node");
}

#[test]
fn heated_pipe_outlet_temperature_and_wall_heat_balance_hot_wall() {
    case(400.0);
}

#[test]
fn cooled_pipe_outlet_temperature_and_wall_heat_balance_cold_wall() {
    case(250.0);
}
