//! Gas network → CFD box link (the `gas` interface of a CFD Gas Inlet): a hot CO2 / N2 gas fed by a gas injector
//! (0.2 g/s of 30 % CO2 / 70 % N2 by mole, 600 K) into a small plenum and through an orifice (d = 3 mm, C_d = 0.7)
//! to the inlet in the floor of a 3D duct with a cross-flow of 1 m/s of 20 °C air (the geometry, lattice and averaging
//! window of `cfd_species_inlet_balance`, whose inlet has its own flow). At the steady state the network's mass flow,
//! enthalpy and composition must arrive in the box unchanged ("mass flow, total enthalpy and composition conserved
//! exactly"), and the lattice must give them back through the outlet face:
//!   mass flow into the box                = injector flow ṁ (the plenum no longer stores mass),
//!   gas temperature                       = 600 K (total enthalpy of the plenum gas, steady flow),
//!   sensible heat flow into the box       = ṁ (h(Y, 600 K) − h(Y, T0)), the enthalpy above the fluid temperature
//!                                           T0 = 293.15 K at the gas's composition (NASA polynomials of gri30),
//!   Y_CO2 of the gas                      = 0.3 M_CO2 / (0.3 M_CO2 + 0.7 M_N2) = 0.4024,
//!   CO2 mass flow out of the box          = ṁ Y_CO2,   heat flow out of the box = sensible heat flow in.
//! Plenum: V = 0.2 L, the pressure rises by ≈ 1.3 kPa above the box (ṁ = C_d A √(2 ρ Δp)) with a time constant of
//! ≈ 20 ms, so the mean over the last 0.4 s of the 1.2 s run is the steady state.
//! Tolerances: 1 % on the mass flow, temperature (0.5 %) and enthalpy (the lattice's pressure fluctuations at the
//! opening modulate the orifice flow around the injector's value), 0.1 % on the composition (pure transport through
//! the network), 2 % on what leaves the box (the unsteady jet in the cross-flow; `cfd_species_inlet_balance` measures
//! 3·10⁻⁵ of the scalar balance with the same lattice).
//! Skipped without `omp-lbm` or a compute device.

use crate::common::*;
use omp::geom::convert::box_face_interfaces;
use omp::library::Domain;

#[test]
fn inlet_gas_network_mass_enthalpy_and_species_arrive_in_the_box() {
    if !crate::common::require_lbm() {
        return;
    }
    let (mdot_in, t_gas, t0) = (2e-4f64, 600.0f64, 293.15f64);
    let mut b = B::new("Gas network inlet balance", "");
    let dom = b.add(
        "cfd_domain",
        "Duct",
        0.0,
        200.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(60)),
            ("u_inf", f(FnSpec::Const { v: 1.0 })),
            ("bc_y", ch("No-slip walls")),
            ("bc_z", ch("No-slip walls")),
            ("T0", n(t0)),
            ("passive_t", Value::Bool(true)),
            ("species", Value::Text("CO2".into())),
            ("frame_px", i(32)),
            ("vol_cells", i(2000)),
        ],
    );
    let mut dom_asset = box_asset("Duct", [0.0; 3], [0.2, 0.06, 0.06], [0.0; 3]);
    dom_asset.interfaces = box_face_interfaces(
        [0.0; 3],
        [0.2, 0.06, 0.06],
        ["face x0", "face x1", "face y0", "face y1", "face z0", "face z1"],
        Some(Domain::Fluid),
    );
    b.set_geom(dom, dom_asset);
    // gas network: injector → plenum → orifice → inlet (the inlet is the network's reservoir at the box's pressure)
    let x_gas = "CO2:0.3, N2:0.7";
    let inj = b.add(
        "gas_injector",
        "Feed",
        0.0,
        0.0,
        &[("species", Value::Text(x_gas.into())), ("flow", f(FnSpec::Const { v: mdot_in })), ("T", n(t_gas))],
    );
    let plenum = b.add(
        "gas_volume",
        "Plenum",
        150.0,
        0.0,
        &[
            ("v", n(2e-4)),
            ("p0", n(1.0275e5)),
            ("T0", n(t_gas)),
            ("comp", ch("Mole fractions")),
            ("x", Value::Text(x_gas.into())),
        ],
    );
    let ori = b.add("gas_orifice", "Orifice", 300.0, 0.0, &[("d", n(0.003)), ("cd", n(0.7))]);
    let inlet = b.add("cfd_inlet", "Hot gas", 450.0, 0.0, &[]);
    b.set_geom(inlet, circle_asset("Hot gas opening", [-0.05, 0.0], 0.01));
    b.add("gas_setup", "GasSetup", 150.0, -110.0, &[("species_out", Value::Text(String::new()))]);
    let probe = b.add("cfd_probe", "Outlet probe", 200.0, 200.0, &[("pos", v3(0.08, -0.01, 0.0))]);
    b.con(inj, "node", plenum, "a");
    b.con(plenum, "b", ori, "a");
    b.con(ori, "b", inlet, "gas");
    b.con(inlet, "domain", dom, "face y0");
    b.con(probe, "domain", dom, "objects");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.2;
    p.study.dt = 0.005;
    p.study.out_dt = 0.02;
    let r = run(&p, 0);
    let mean = |comp: &str, name: &str| {
        let v = channel(&r, comp, name);
        let n0 = r.time.iter().position(|t| *t >= 0.8).unwrap();
        v[n0..].iter().sum::<f64>() / (v.len() - n0) as f64
    };
    // what the network delivers
    let mdot = mean("Hot gas", "mass flow into the box");
    assert!(rel(mdot, mdot_in) < 0.01, "mass flow into the box {mdot} kg/s vs injector {mdot_in} kg/s");
    let tg = mean("Hot gas", "gas temperature");
    assert!(rel(tg, t_gas) < 0.005, "gas temperature {tg} K vs {t_gas} K");
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let y = mech.y_of_x(x_gas).unwrap();
    let mix = mech.mix(&y);
    let q_expect = mdot_in * (mix.h(t_gas) - mix.h(t0));
    let q_in = mean("Hot gas", "sensible heat flow into the box");
    assert!(q_expect > 50.0 && q_expect < 90.0, "reference heat flow {q_expect} W");
    assert!(
        rel(q_in, q_expect) < 0.01,
        "sensible heat flow into the box {q_in} W vs ṁ (h(600 K) − h(T0)) = {q_expect} W"
    );
    let m_co2 = 44.009;
    let m_n2 = 28.0134;
    let y_co2 = 0.3 * m_co2 / (0.3 * m_co2 + 0.7 * m_n2);
    let y_got = mean("Hot gas", "Y_CO2 of the gas");
    assert!(rel(y_got, y_co2) < 1e-3, "Y_CO2 of the gas {y_got} vs {y_co2}");
    // what the lattice gives back through the outlet face
    let out = mean("Duct", "CO2 mass flow out of the box");
    assert!(rel(out, mdot * y_got) < 0.02, "CO2 out of the box {out} kg/s vs ṁ·Y = {} kg/s", mdot * y_got);
    let q_out = mean("Duct", "heat flow out of the box");
    assert!(rel(q_out, q_in) < 0.02, "heat out of the box {q_out} W vs in {q_in} W");
}
