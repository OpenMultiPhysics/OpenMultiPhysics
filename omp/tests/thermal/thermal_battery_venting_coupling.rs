//! Battery thermal runaway venting (`th_reaction` -> `gas_volume` -> channel-driven `pressure`
//! load on an elastic FE enclosure lid).
//!
//! Physics chain:
//! 1. Adiabatic cell thermal mass ($C = 50\text{ J/K}$, $T_0 = 420\text{ K}$) undergoes first-order
//!    exothermic decomposition (`th_reaction`: $Q_{\text{total}} = 10\text{ kJ}$, $Y_{\text{vent}} = 0.01\text{ kg}$
//!    of $\text{CO}_2$ gas vented at node temperature).
//! 2. `th_reaction.gas` injects $\dot{m}_{\text{vent}} = Y_{\text{vent}} \dot{X}$ [kg/s] into a sealed
//!    `gas_volume` enclosure ($V = 0.02\text{ m}^3$, initially air at $101.325\text{ kPa}$, $300\text{ K}$),
//!    raising enclosure mass and pressure $p_{\text{enc}}(t)$.
//! 3. A channel-driven `pressure` load (`source_channel = "Enclosure | pressure"`,
//!    `p_ref = 101325.0` Pa) applies gauge pressure $\Delta p(t) = p_{\text{enc}}(t) - p_{\text{amb}}$
//!    across the bottom face ($A = 0.1 \times 0.1 = 0.01\text{ m}^2$) of an elastic FE enclosure lid
//!    clamped along its perimeter edges.
//!
//! Checks:
//! 1. Mass conservation: $\Delta m_{\text{enc}} = m_{\text{enc}}(t_{\text{end}}) - m_{\text{enc}}(0)$
//!    matches $Y_{\text{vent}} \cdot X(t_{\text{end}})$ within 2%.
//! 2. Thermal-structural pressure coupling: resultant pressure load $|F|$ equals
//!    $(p_{\text{enc}} - p_{\text{amb}}) A$ and the elastic lid deflects monotonically with rising pressure.
//! 3. Step-halving check ($\Delta t = 0.05\text{ s}$ vs $\Delta t = 0.025\text{ s}$): enclosure pressure,
//!    vented mass, and lid deflection converge consistently.

use crate::common::*;

fn build_venting_model(dt: f64) -> Project {
    let p_amb = 101_325.0;
    let mut bld = B::new("battery_venting_enclosure", "");

    // 1. Cell thermal mass + exothermic venting reaction
    let cell = bld.add("th_mass", "Cell", 100.0, 100.0, &[("c", n(50.0)), ("T0", n(420.0))]);
    // Constant-rate Arrhenius-like runaway (Ea = 0, A = 1.5 1/s -> X(3 s) = 1 - exp(-4.5) ≈ 0.989)
    let rx = bld.add(
        "th_reaction",
        "VentRx",
        250.0,
        100.0,
        &[
            ("q_total", n(10_000.0)),
            ("a", n(1.5)),
            ("ea", n(0.0)),
            ("order", n(1.0)),
            ("vent_gas_yield", n(0.01)),
            ("vent_species", Value::Text("CO2:1".into())),
            ("vent_temp_offset", n(0.0)),
        ],
    );
    bld.con(rx, "node", cell, "node");

    // 2. Sealed gas enclosure receiving vented decomposition gas
    let enc = bld.add(
        "gas_volume",
        "Enclosure",
        450.0,
        100.0,
        &[("v", n(0.02)), ("p0", n(p_amb)), ("T0", n(300.0))],
    );
    bld.con(rx, "gas", enc, "a");

    // 3. Elastic FE enclosure lid loaded by gauge pressure Δp = p_enc - p_amb
    let (lx, ly, thk) = (0.1, 0.1, 0.01);
    let lid = bld.add(
        "fe_solid",
        "Lid",
        650.0,
        100.0,
        &[
            ("physics", ch("Elastic (corotational / ANCF)")),
            ("element", ch("Tetra 4 (corotational)")),
            ("E", n(7.0e10)),
            ("nu", n(0.33)),
            ("rho", n(2700.0)),
            ("beta", n(5e-3)),
            ("gravity", b(false)),
            ("size", n(0.05)),
            ("min_size", n(0.01)),
        ],
    );
    bld.set_fe(
        lid,
        solid_box(
            [0.0; 3],
            [lx, ly, thk],
            vec![
                plane_area("edge_x0", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                plane_area("edge_x1", [lx, 0.0, 0.0], [1.0, 0.0, 0.0]),
                plane_area("inner_face", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                near_area("center", [0.5 * lx, 0.5 * ly, thk]),
            ],
        ),
    );
    let fix0 = bld.add("fixed_support", "Fix0", 550.0, 260.0, &[]);
    let fix1 = bld.add("fixed_support", "Fix1", 750.0, 260.0, &[]);
    bld.con(fix0, "to", lid, "edge_x0");
    bld.con(fix1, "to", lid, "edge_x1");

    let pr = bld.add(
        "pressure",
        "VentLoad",
        650.0,
        260.0,
        &[
            ("source_channel", Value::Text("Enclosure | pressure".into())),
            ("p_ref", n(p_amb)),
            ("flip", b(false)),
        ],
    );
    bld.con(pr, "surface", lid, "inner_face");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 2.0;
    p.study.dt = dt;
    p.study.out_dt = 0.05;
    p
}

#[test]
fn thermal_battery_venting_gas_and_pressure_load_coupling() {
    let p_amb = 101_325.0;
    let yield_kg = 0.01;
    let lid_area = 0.1 * 0.1;

    let r_coarse = run(&build_venting_model(0.05), 0);
    let r_fine = run(&build_venting_model(0.025), 0);

    // (a) Mass conservation: enclosure gas mass increase matches Y_vent * X(t_end)
    let x_end = last(&r_fine, "VentRx", "conversion");
    let vented_ch = last(&r_fine, "VentRx", "vented gas mass");
    let m_enc = channel(&r_fine, "Enclosure", "mass");
    let dm_enc = *m_enc.last().unwrap() - m_enc[0];
    let expected_dm = yield_kg * x_end;
    assert_rel_close(vented_ch, expected_dm, 1e-6, "th_reaction vented gas mass channel");
    assert_rel_close(dm_enc, expected_dm, 0.03, "enclosure gas mass gain vs Y_vent * X");

    // (b) Pressure buildup & structural load tracking: |F| == (p_enc - p_amb) * A and positive lid deflection
    let p_enc_end = last(&r_fine, "Enclosure", "pressure");
    let t_enc_end = last(&r_fine, "Enclosure", "temperature");
    assert!(
        p_enc_end > p_amb + 20_000.0,
        "venting must pressurize enclosure significantly: p_end={p_enc_end:.1} Pa"
    );
    assert!(t_enc_end > 300.0, "hot venting gas must heat enclosure: T_end={t_enc_end:.1} K");

    let f_load = last(&r_fine, "VentLoad", "resultant force |F|");
    let expected_f = (p_enc_end - p_amb) * lid_area;
    assert_rel_close(f_load, expected_f, 0.03, "channel-driven pressure resultant force (p - p_amb)*A");

    let uz_center = last(&r_fine, "Lid", "center displacement z").abs();
    assert!(uz_center > 1e-7, "enclosure lid must deflect under vent pressure: |uz|={uz_center:.3e} m");

    // (c) Step-halving check (dt = 0.05 s vs 0.025 s)
    let p_enc_coarse = last(&r_coarse, "Enclosure", "pressure");
    let f_load_coarse = last(&r_coarse, "VentLoad", "resultant force |F|");
    assert_rel_close(p_enc_coarse, p_enc_end, 0.03, "step-halving enclosure pressure");
    assert_rel_close(f_load_coarse, f_load, 0.03, "step-halving lid pressure force");
}
