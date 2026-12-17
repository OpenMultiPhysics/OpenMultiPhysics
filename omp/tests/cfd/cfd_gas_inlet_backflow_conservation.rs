//! Gas-network to CFD inlet backflow conservation across a pressure reversal (J4 / J26).
//!
//! A closed, adiabatic 3D CFD box (`40 × 24 × 24` cells, all no-slip adiabatic walls, thermal
//! lattice enabled at `T0 = 300 K`, `p_amb = 101325 Pa`) is coupled via a `gas_orifice` and
//! `cfd_inlet` to a closed adiabatic gas network consisting of a pressurized hot `Plenum`
//! (`V = 2 L`, `p0 = 1.04 bar`, `T0 = 450 K`) and a low-pressure receiver `LowP`
//! (`V = 5 L`, `p0 = 0.80 bar`, `T0 = 300 K`) separated by a timed `DumpValve`:
//!
//! * Phase 1 (`t ∈ [0, 0.15] s`, `DumpValve` closed): `p_plenum > p_cfd`, so hot air flows from
//!   `Plenum` through `Orifice` into the CFD box (`ṁ > 0`), raising the box fluid mass and thermal
//!   heat content `Q_cfd = Σ ρ c_p (T − T0) dV`.
//! * Phase 2 (`t ∈ [0.16, 0.35] s`, `DumpValve` opens): `Plenum` vents into `LowP`, dropping
//!   `p_plenum` more than `10 kPa` below `p_cfd` (strong pressure reversal across `cfd_inlet`).
//!   Because `omp-lbm` `SOURCE` is a mass source only (`m ≥ 0`), the gas-network boundary closes
//!   cleanly for reverse flow (`ṁ = 0`, `ḣ = 0`) and emits a diagnostic warning, so neither phantom
//!   mass nor phantom enthalpy enters the gas network.
//!
//! Governing invariants for the closed adiabatic system `{Plenum, LowP, CFD box}` (same oxidizer
//! composition, constant volume plenums, reference enthalpy `h(T0)`):
//!
//!   M_tot(t) = M_plenum(t) + M_lowp(t) + M_cfd(t) = M_tot(0)
//!   E_tot(t) = [U_plenum(t) − M_plenum(t)·h(T0)] + [U_lowp(t) − M_lowp(t)·h(T0)] + Q_cfd(t)
//!            = E_tot(0)
//!
//! because `dU_plenum = −ṁ h(T_plenum) dt`, `dM_plenum = −ṁ dt`, and `dQ_cfd = ṁ (h(T_plenum) − h(T0)) dt`.
//! Skipped without `omp-lbm` or a compute device.

use crate::common::*;
use omp::geom::convert::box_face_interfaces;
use omp::library::Domain;

#[test]
fn cfd_gas_inlet_conserves_mass_and_enthalpy_across_backflow_reversal() {
    if !crate::common::require_lbm() {
        return;
    }

    let t0 = 300.0_f64;
    let mut bld = B::new("CFD gas inlet backflow conservation", "");
    let dom = bld.add(
        "cfd_domain",
        "Box",
        0.0,
        220.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("precision", ch("FP32")),
            ("cells", i(40)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("init_flow", b(false)),
            ("u_ref", n(2.0)),
            ("u_lat", n(0.05)),
            ("gravity", b(false)),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
            ("bc_z", ch("No-slip walls")),
            ("thermal", b(true)),
            ("T0", n(t0)),
            ("t_span", n(200.0)),
            ("frame_px", i(40)),
            ("vol_cells", i(30_000)),
        ],
    );
    let mut dom_asset = box_asset("Box", [0.0; 3], [0.20, 0.12, 0.12], [0.0; 3]);
    dom_asset.interfaces = box_face_interfaces(
        [0.0; 3],
        [0.20, 0.12, 0.12],
        ["face x0", "face x1", "face y0", "face y1", "face z0", "face z1"],
        Some(Domain::Fluid),
    );
    bld.set_geom(dom, dom_asset);

    let plenum = bld.add(
        "gas_volume",
        "Plenum",
        150.0,
        0.0,
        &[("v", n(2.0e-3)), ("p0", n(1.04e5)), ("T0", n(450.0)), ("wall", ch("Adiabatic"))],
    );
    let lowp = bld.add(
        "gas_volume",
        "LowP",
        -150.0,
        0.0,
        &[("v", n(5.0e-3)), ("p0", n(0.80e5)), ("T0", n(t0)), ("wall", ch("Adiabatic"))],
    );
    let dump = bld.add(
        "gas_valve",
        "DumpValve",
        0.0,
        0.0,
        &[
            ("d", n(0.015)),
            ("cd", n(0.7)),
            ("control", ch("Time function")),
            ("f", f(FnSpec::Step { t0: 0.15, y0: 0.0, t1: 0.16, y1: 1.0 })),
            ("check", b(false)),
        ],
    );
    let ori = bld.add("gas_orifice", "Orifice", 300.0, 0.0, &[("d", n(0.002)), ("cd", n(0.7))]);
    let inlet = bld.add("cfd_inlet", "Inlet", 450.0, 0.0, &[]);
    bld.set_geom(inlet, circle_asset("Inlet opening", [0.0, 0.0], 0.015));
    bld.add("gas_setup", "GasSetup", 150.0, -120.0, &[("species_out", Value::Text(String::new()))]);

    bld.con(plenum, "a", dump, "a");
    bld.con(dump, "b", lowp, "a");
    bld.con(plenum, "b", ori, "a");
    bld.con(ori, "b", inlet, "gas");
    bld.con(inlet, "domain", dom, "face y0");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.35;
    p.study.dt = 0.005;
    p.study.out_dt = 0.01;
    let r = run(&p, 0);

    let m_plenum = channel(&r, "Plenum", "mass");
    let t_plenum = channel(&r, "Plenum", "temperature");
    let p_plenum = channel(&r, "Plenum", "pressure");
    let m_lowp = channel(&r, "LowP", "mass");
    let t_lowp = channel(&r, "LowP", "temperature");
    let m_cfd = channel(&r, "Box", "total fluid mass");
    let q_cfd = channel(&r, "Box", "heat content of the fluid");
    let mdot_in = channel(&r, "Inlet", "mass flow into the box");
    let backflow = channel(&r, "Inlet", "backflow not taken from the box");

    let i_fwd = r.time.iter().position(|&t| t >= 0.14 - 1e-9).expect("forward sample");
    let i_rev0 = r.time.iter().position(|&t| t >= 0.20 - 1e-9).expect("reversal start sample");
    let i_end = r.time.len() - 1;

    // 1. Forward phase transferred measurable mass & sensible enthalpy into the CFD box
    //    (evaluated at i_rev0 once forward inflow has ceased, avoiding the 1-step staggered in-flight lag).
    let dm_gas_fwd = (m_plenum[0] + m_lowp[0]) - (m_plenum[i_rev0] + m_lowp[i_rev0]);
    let dm_cfd_fwd = m_cfd[i_rev0] - m_cfd[0];
    assert!(dm_gas_fwd > 1.0e-5, "forward phase transferred too little gas mass: {dm_gas_fwd:.3e} kg");
    let dm_inlet_int: f64 = (1..=i_rev0).map(|k| mdot_in[k] * (r.time[k] - r.time[k - 1])).sum();
    assert!(
        rel(dm_cfd_fwd, dm_gas_fwd) < 0.05,
        "forward mass mismatch: dM_cfd = {dm_cfd_fwd:.6e} kg vs dM_gas = {dm_gas_fwd:.6e} kg (int_mdot_in = {dm_inlet_int:.6e}, m_cfd0 = {:.6e}, m_cfd1 = {:.6e}, m_cfd_end = {:.6e})",
        m_cfd[0],
        m_cfd[1],
        m_cfd[i_end],
    );
    assert!(q_cfd[i_fwd] > 1.0, "forward phase transferred too little heat into CFD box: {} J", q_cfd[i_fwd]);

    // 2. Pressure actually reversed strongly across the opening in Phase 2 (p_plenum << 101325 Pa).
    assert!(
        p_plenum[i_rev0] < 9.5e4 && p_plenum[i_end] < 9.5e4,
        "plenum pressure failed to reverse below box pressure: p_rev0 = {:.1} Pa, p_end = {:.1} Pa",
        p_plenum[i_rev0],
        p_plenum[i_end]
    );

    // 3. Reverse flow is cleanly closed: zero backflow mass, zero inlet mass flow during reversal,
    //    and zero drift in gas-network total mass across the reversal window.
    assert!(
        backflow[i_end].abs() < 1e-12,
        "uncompensated backflow mass must stay zero, got {:.3e} kg",
        backflow[i_end]
    );
    for k in i_rev0..=i_end {
        assert!(
            mdot_in[k].abs() < 1e-12,
            "inlet mass flow during reversal at t = {:.3} s must be zero, got {:.3e} kg/s",
            r.time[k],
            mdot_in[k]
        );
    }
    let m_gas_rev0 = m_plenum[i_rev0] + m_lowp[i_rev0];
    let m_gas_end = m_plenum[i_end] + m_lowp[i_end];
    assert!(
        (m_gas_end - m_gas_rev0).abs() < 1e-9 * m_gas_rev0,
        "gas network mass drifted during backflow reversal: {m_gas_rev0:.9e} -> {m_gas_end:.9e} kg"
    );

    // 4. Total system mass (CFD + gas network) conserved across forward + reversal phases.
    let m_tot0 = m_plenum[0] + m_lowp[0] + m_cfd[0];
    let m_tot_end = m_plenum[i_end] + m_lowp[i_end] + m_cfd[i_end];
    assert!(
        (m_tot_end - m_tot0).abs() < 0.05 * dm_gas_fwd,
        "total mass (CFD + gas) drift {:.3e} kg exceeds 5% of transferred mass {:.3e} kg",
        m_tot_end - m_tot0,
        dm_gas_fwd
    );

    // 5. Total enthalpy / internal-energy invariant conserved across forward + reversal phases.
    let mech = omp::gas::thermo::load("gri30.yaml", "").expect("gri30 mechanism");
    let y_air = mech.y_of_x("O2:1, N2:3.76").expect("air oxidizer");
    let mix = mech.mix(&y_air);
    let h_ref = mix.h(t0);
    let e_tot = |k: usize| {
        let u_p = m_plenum[k] * mix.e(t_plenum[k]);
        let u_l = m_lowp[k] * mix.e(t_lowp[k]);
        (u_p - m_plenum[k] * h_ref) + (u_l - m_lowp[k] * h_ref) + q_cfd[k]
    };
    let e0 = e_tot(0);
    let e_rev0 = e_tot(i_rev0);
    let e_end = e_tot(i_end);
    let dq_transferred = q_cfd[i_end];
    assert!(
        (e_end - e0).abs() < 0.06 * dq_transferred.abs().max(1.0),
        "total enthalpy/energy drift across run {:.4} J vs transferred {:.4} J (e0={e0:.4}, e_rev0={e_rev0:.4}, e_end={e_end:.4})",
        e_end - e0,
        dq_transferred
    );
    assert!(
        (e_end - e_rev0).abs() < 0.02 * dq_transferred.abs().max(1.0),
        "total enthalpy/energy drifted during backflow reversal: {:.4} J (e_rev0={e_rev0:.4}, e_end={e_end:.4})",
        e_end - e_rev0
    );

    // 6. Diagnostic warning emitted when pressure reversed across the opening.
    assert!(
        r.log.iter().any(|l| l.contains("reverse flow is blocked")),
        "expected reverse-flow-blocked diagnostic warning in run log; got: {:?}",
        r.log
    );
}
