//! Cross-solver comparison of OpenMultiPhysics's 2D quasi-TEM electrostatic field solver
//! (`omp::pcb::xsec`) and MNA circuit engine (`el_*`) against Ansys Mechanical APDL 2026 R1
//! verification cases `VM120`, `VM294`, `VM238`, and `VM208`.
//!
//! Reference provenance (all Ansys Mechanical APDL 2026 R1; date read: 2026-12-17; published
//! performance: none published for all four pages):
//! 1. **`VM120` (Shielded Microstrip Transmission Line Capacitance)**:
//!    - Source: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM120.html
//!    - Substrate $b = 1\text{ cm}$, $\varepsilon_r = 10$, strip $w = 1\text{ cm}$, shield width
//!      $a = 10\text{ cm}$.
//!    - Reference: Ansys MAPDL $179.2\text{ pF/m}$ vs Beren & Kaires target $178.1\text{ pF/m}$.
//! 2. **`VM294` (Fourier Series Analysis of a Diode Rectified Circuit)**:
//!    - Source: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM294.html
//!    - $V_{\text{peak}} = 135\text{ V}$ at $60\text{ Hz}$, $R = 2500\,\Omega$, ideal diode,
//!      $C \in \{0, 1, 10\}\,\mu\text{F}$ ($\tau = RC \in \{0, 0.0025, 0.025\}\text{ s}$).
//!    - Reference Fourier terms $(A_0/2, A_1, B_1)$:
//!      - $\tau = 0$: Ansys $(42.9823, 0.0151, 67.4937)$ vs target $(42.9718, 0, 67.5)$ V.
//!      - $\tau = 0.0025\text{ s}$: Ansys $(51.0394, 61.5299, 10.5730)$ vs target $(50.7897, 61.7634, 10.3468)$ V.
//!      - $\tau = 0.025\text{ s}$: Ansys $(105.5013, 13.8367, 16.4712)$ vs target $(105.4741, 13.8584, 16.4932)$ V.
//! 3. **`VM238` (Wheatstone Bridge Connection of Piezoresistors)**:
//!    - Source: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM238.html
//!    - `<110>` p-type Si ($\pi_{11} = 6.5\times 10^{-5}$, $\pi_{12} = -1.1\times 10^{-5}$,
//!      $\pi_{44} = 138.1\times 10^{-5}\text{ MPa}^{-1}$), $p = 1\text{ MPa}$, $V_s = 5\text{ V}$.
//!    - Reference: Ansys MAPDL $3.4524\text{ mV}$ vs Bao analytic $3.4524\text{ mV}$.
//! 4. **`VM208` (RL Circuit with Controlled Source)**:
//!    - Source: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM208.html
//!    - $R_1 = 3\,\Omega$, $R_2 = 2\,\Omega$, $L_1 = 4\text{ H}$ at $f = 1/(2\pi)\text{ Hz}$,
//!      $V = 15\angle 30^\circ\text{ V}$, $I = 5\angle -45^\circ\text{ A}$, CCCS gain $\beta = 3$.
//!    - Reference @ Node 4: Ansys MAPDL $16.46 - j\,1.41\text{ V}$ vs Schaum target $16.44 - j\,1.41\text{ V}$.

use crate::common::*;
use omp::model::SteppingMode;
use omp::pcb::xsec::{
    RoughnessModel, XsecConductor, XsecDielectric, XsecGeometry, solve_xsec_quasi_tem,
};
use serde::Deserialize;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct Vm120Model {
    shield_width_m: f64,
    substrate_height_m: f64,
    strip_width_m: f64,
    eps_r_substrate: f64,
}

#[derive(Deserialize)]
struct Vm120Ref {
    ansys_c_pf_m: f64,
    target_c_pf_m: f64,
}

#[derive(Deserialize)]
struct Vm120Case {
    model: Vm120Model,
    reference: Vm120Ref,
}

#[derive(Deserialize)]
struct Vm294Row {
    ansys_a0_half: f64,
    target_a0_half: f64,
    ansys_a1: f64,
    target_a1: f64,
    ansys_b1: f64,
    target_b1: f64,
}

#[derive(Deserialize)]
struct Vm294Ref {
    tau_0: Vm294Row,
    tau_0_0025: Vm294Row,
    tau_0_025: Vm294Row,
}

#[derive(Deserialize)]
struct Vm294Model {
    v_peak_v: f64,
    freq_hz: f64,
    r_load_ohm: f64,
    c1_f: f64,
    c2_f: f64,
}

#[derive(Deserialize)]
struct Vm294Case {
    model: Vm294Model,
    reference: Vm294Ref,
}

#[derive(Deserialize)]
struct Vm238Model {
    supply_v: f64,
    pressure_mpa: f64,
    pi11_per_mpa: f64,
    pi12_per_mpa: f64,
    pi44_per_mpa: f64,
    r_nominal_ohm: f64,
}

#[derive(Deserialize)]
struct Vm238Ref {
    ansys_v_out_mv: f64,
    target_v_out_mv: f64,
}

#[derive(Deserialize)]
struct Vm238Case {
    model: Vm238Model,
    reference: Vm238Ref,
}

#[derive(Deserialize)]
struct Vm208Model {
    r1_ohm: f64,
    r2_ohm: f64,
    l1_h: f64,
    cccs_gain: f64,
    v_mag_v: f64,
    v_phase_deg: f64,
    i_mag_a: f64,
    i_phase_deg: f64,
    omega_rad_s: f64,
}

#[derive(Deserialize)]
struct Vm208Ref {
    ansys_v4_re_v: f64,
    target_v4_re_v: f64,
    ansys_v4_im_v: f64,
    target_v4_im_v: f64,
}

#[derive(Deserialize)]
struct Vm208Case {
    model: Vm208Model,
    reference: Vm208Ref,
}

#[derive(Deserialize)]
struct Dataset {
    vm120: Vm120Case,
    vm294: Vm294Case,
    vm238: Vm238Case,
    vm208: Vm208Case,
}

fn load_dataset() -> Dataset {
    serde_json::from_str(include_str!("data/capacitance_and_circuits.json"))
        .expect("parse data/capacitance_and_circuits.json")
}

#[test]
fn mapdl_vm120_shielded_microstrip_capacitance() {
    let ds = load_dataset();
    let m = &ds.vm120.model;
    let r = &ds.vm120.reference;

    // 2D shielded microstrip cross section: bottom and top shields at y = 0 and y = 50 mm
    // (shield width a = 100 mm, substrate b = 10 mm with eps_r = 10, strip w = 10 mm, thin strip).
    let geom = XsecGeometry {
        box_width_mm: m.shield_width_m * 1e3,
        box_height_mm: 5.0 * m.substrate_height_m * 1e3,
        bottom_ground: true,
        top_ground: true,
        dielectrics: vec![XsecDielectric {
            y_min_mm: 0.0,
            y_max_mm: m.substrate_height_m * 1e3,
            eps_r: m.eps_r_substrate,
            tan_d: 0.0,
            f_ref_hz: 1.0e9,
        }],
        conductors: vec![XsecConductor {
            x_center_mm: 0.0,
            y_bottom_mm: m.substrate_height_m * 1e3,
            width_mm: m.strip_width_m * 1e3,
            thickness_mm: 0.05,
            conductivity_s_m: 5.8e7,
            roughness: RoughnessModel::Smooth,
        }],
    };

    let c_coarse_pf = solve_xsec_quasi_tem(&geom, 4).expect("VM120 coarse").c_mat[0] * 1e12;
    let c_fine_pf = solve_xsec_quasi_tem(&geom, 8).expect("VM120 fine").c_mat[0] * 1e12;

    // Refinement convergence check (< 2% change from refine=4 to refine=8).
    assert!(
        rel(c_fine_pf, c_coarse_pf) < 0.02,
        "VM120 capacitance mesh sensitivity too large: coarse={c_coarse_pf:.2}, fine={c_fine_pf:.2} pF/m"
    );
    // 2.5% tolerance covers finite strip thickness (0.05 mm vs zero-thickness sheet) and Neumann vs
    // grounded far side walls at +/- 5*b.
    assert_rel_close(c_fine_pf, r.ansys_c_pf_m, 0.025, "VM120 C vs Ansys MAPDL 2026 R1");
    assert_rel_close(c_fine_pf, r.target_c_pf_m, 0.025, "VM120 C vs Beren & Kaires target");
}

/// Runs the VM294 half-wave rectifier transient over `n_cycles` periods with fixed step `T / n_per_cyc`
/// and computes the last-cycle Fourier coefficients `(a0/2, a1, b1)`.
fn solve_vm294_case(
    m: &Vm294Model,
    cap_f: f64,
    phase_deg: f64,
    n_cycles: usize,
    n_per_cyc: usize,
) -> (f64, f64, f64) {
    let mut bld = B::new("vm294_rectifier", "");
    let g = bld.add("el_ground", "GND", 0.0, 200.0, &[]);
    let vs = bld.add(
        "el_vsource",
        "Vs",
        0.0,
        100.0,
        &[
            ("wave", ch("Sine")),
            ("amp", n(m.v_peak_v)),
            ("freq", n(m.freq_hz)),
            ("phase", n(phase_deg)),
            ("offset", n(0.0)),
        ],
    );
    let d1 = bld.add(
        "el_diode",
        "D1",
        150.0,
        50.0,
        &[("preset", ch("Custom")), ("vf", n(1e-4)), ("rd", n(1e-3)), ("thermal", b(false))],
    );
    let rl = bld.add("el_resistor", "R1", 300.0, 100.0, &[("r", n(m.r_load_ohm))]);
    bld.con(vs, "p", d1, "p");
    bld.con(d1, "n", rl, "p");
    bld.con(rl, "n", g, "p");
    bld.con(vs, "n", g, "p");

    if cap_f > 0.0 {
        let c1 = bld.add("el_capacitor", "C1", 225.0, 100.0, &[("c", n(cap_f))]);
        bld.con(d1, "n", c1, "p");
        bld.con(c1, "n", g, "p");
    }

    let period_s = 1.0 / m.freq_hz;
    let dt = period_s / n_per_cyc as f64;
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.t_end = n_cycles as f64 * period_s;
    p.study.dt = dt;
    p.study.out_dt = dt;
    p.study.gravity = [0.0; 3];

    let res = run(&p, 0);
    let vr = channel(&res, "R1", "voltage");
    let t_start = (n_cycles - 1) as f64 * period_s;
    let omega = 2.0 * PI * m.freq_hz;

    // Trapezoidal Fourier integration over the final steady-state cycle [t_start, t_end].
    let mut a0_half = 0.0;
    let mut a1 = 0.0;
    let mut b1 = 0.0;
    for w in res.time.windows(2).zip(vr.windows(2)) {
        let (t0, t1) = (w.0[0], w.0[1]);
        if t1 <= t_start + 1e-12 {
            continue;
        }
        let h = t1 - t0;
        let (v0, v1) = (w.1[0], w.1[1]);
        a0_half += 0.5 * (v0 + v1) * h / period_s;
        a1 += (v0 * (omega * t0).cos() + v1 * (omega * t1).cos()) * h / period_s;
        b1 += (v0 * (omega * t0).sin() + v1 * (omega * t1).sin()) * h / period_s;
    }
    (a0_half, a1, b1)
}

#[test]
fn mapdl_vm294_diode_rectifier_fourier_terms() {
    let ds = load_dataset();
    let m = &ds.vm294.model;
    let r = &ds.vm294.reference;

    // Case 1: tau = 0 (no capacitor), sine input -> A0/2 = Vm/pi, A1 = 0, B1 = Vm/2.
    let (a0_0, a1_0, b1_0) = solve_vm294_case(m, 0.0, 0.0, 3, 240);
    assert_rel_close(a0_0, r.tau_0.target_a0_half, 0.005, "VM294 tau=0 A0/2 vs target");
    assert_rel_close(a0_0, r.tau_0.ansys_a0_half, 0.005, "VM294 tau=0 A0/2 vs Ansys");
    close(a1_0, r.tau_0.target_a1, 0.1, "VM294 tau=0 A1 vs target");
    assert_rel_close(b1_0, r.tau_0.target_b1, 0.005, "VM294 tau=0 B1 vs target");
    assert_rel_close(b1_0, r.tau_0.ansys_b1, 0.005, "VM294 tau=0 B1 vs Ansys");

    // Case 2: tau = 0.0025 s (C = 1 uF), cosine input (phase = 90 deg), verify dt refinement.
    let (a0_c, a1_c, b1_c) = solve_vm294_case(m, m.c1_f, 90.0, 6, 120);
    let (a0_f, a1_f, b1_f) = solve_vm294_case(m, m.c1_f, 90.0, 6, 360);
    assert!(rel(a0_f, a0_c) < 0.005 && rel(a1_f, a1_c) < 0.01 && rel(b1_f, b1_c) < 0.02);
    assert_rel_close(a0_f, r.tau_0_0025.target_a0_half, 0.01, "VM294 tau=0.0025 A0/2 vs target");
    assert_rel_close(a0_f, r.tau_0_0025.ansys_a0_half, 0.01, "VM294 tau=0.0025 A0/2 vs Ansys");
    assert_rel_close(a1_f, r.tau_0_0025.target_a1, 0.01, "VM294 tau=0.0025 A1 vs target");
    assert_rel_close(a1_f, r.tau_0_0025.ansys_a1, 0.01, "VM294 tau=0.0025 A1 vs Ansys");
    assert_rel_close(b1_f, r.tau_0_0025.target_b1, 0.02, "VM294 tau=0.0025 B1 vs target");
    assert_rel_close(b1_f, r.tau_0_0025.ansys_b1, 0.03, "VM294 tau=0.0025 B1 vs Ansys");

    // Case 3: tau = 0.025 s (C = 10 uF), cosine input, 15 cycles to reach periodic steady state.
    let (a0_2, a1_2, b1_2) = solve_vm294_case(m, m.c2_f, 90.0, 15, 360);
    assert_rel_close(a0_2, r.tau_0_025.target_a0_half, 0.01, "VM294 tau=0.025 A0/2 vs target");
    assert_rel_close(a0_2, r.tau_0_025.ansys_a0_half, 0.01, "VM294 tau=0.025 A0/2 vs Ansys");
    assert_rel_close(a1_2, r.tau_0_025.target_a1, 0.015, "VM294 tau=0.025 A1 vs target");
    assert_rel_close(a1_2, r.tau_0_025.ansys_a1, 0.015, "VM294 tau=0.025 A1 vs Ansys");
    assert_rel_close(b1_2, r.tau_0_025.target_b1, 0.015, "VM294 tau=0.025 B1 vs target");
    assert_rel_close(b1_2, r.tau_0_025.ansys_b1, 0.015, "VM294 tau=0.025 B1 vs Ansys");
}

#[test]
fn mapdl_vm238_piezoresistive_wheatstone_bridge() {
    let ds = load_dataset();
    let m = &ds.vm238.model;
    let r = &ds.vm238.reference;

    // Longitudinal and transverse piezoresistive coefficients along <110> in (100) silicon (Bao).
    let pi_l = 0.5 * (m.pi11_per_mpa + m.pi12_per_mpa + m.pi44_per_mpa);
    let pi_t = 0.5 * (m.pi11_per_mpa + m.pi12_per_mpa - m.pi44_per_mpa);
    let r_long = m.r_nominal_ohm * (1.0 + pi_l * m.pressure_mpa);
    let r_tran = m.r_nominal_ohm * (1.0 + pi_t * m.pressure_mpa);

    // Assemble the 4-resistor Wheatstone bridge: R1, R4 transverse; R2, R3 longitudinal.
    // Top node = Vs, bottom node = GND; left bridge node between R1 (top) and R2 (bottom);
    // right bridge node between R3 (top) and R4 (bottom).
    let mut bld = B::new("vm238_wheatstone", "");
    let g = bld.add("el_ground", "GND", 200.0, 300.0, &[]);
    let vs = bld.add("el_vsource", "Vs", 50.0, 150.0, &[("dc", n(m.supply_v))]);
    let r1 = bld.add("el_resistor", "R1", 150.0, 80.0, &[("r", n(r_tran))]);
    let r2 = bld.add("el_resistor", "R2", 150.0, 220.0, &[("r", n(r_long))]);
    let r3 = bld.add("el_resistor", "R3", 300.0, 80.0, &[("r", n(r_long))]);
    let r4 = bld.add("el_resistor", "R4", 300.0, 220.0, &[("r", n(r_tran))]);
    let vm = bld.add("el_voltmeter", "Vout", 225.0, 150.0, &[]);

    bld.con(vs, "p", r1, "p");
    bld.con(vs, "p", r3, "p");
    bld.con(r1, "n", r2, "p");
    bld.con(r3, "n", r4, "p");
    bld.con(r2, "n", g, "p");
    bld.con(r4, "n", g, "p");
    bld.con(vs, "n", g, "p");
    bld.con(vm, "p", r1, "n");
    bld.con(vm, "n", r3, "n");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.t_end = 1e-4;
    p.study.dt = 1e-5;
    p.study.out_dt = 1e-5;
    p.study.gravity = [0.0; 3];

    let res = run(&p, 0);
    let v_out_mv = last(&res, "Vout", "voltage") * 1e3;
    assert_rel_close(v_out_mv, r.ansys_v_out_mv, 1e-4, "VM238 bridge Vo vs Ansys MAPDL");
    assert_rel_close(v_out_mv, r.target_v_out_mv, 1e-4, "VM238 bridge Vo vs Bao analytic");
}

#[test]
fn mapdl_vm208_rl_circuit_with_cccs() {
    let ds = load_dataset();
    let m = &ds.vm208.model;
    let r = &ds.vm208.reference;

    // Harmonic circuit at omega = 1 rad/s (f = 1 / (2*pi) Hz):
    // Vs (15 < 30 deg) -> CCCS sense (cp->cn) -> R1 (3 ohm) -> Node A.
    // L1 (4 H -> j4 ohm) from Node A to GND.
    // R2 (2 ohm) from Node A to Node 4.
    // CCCS (beta = 3) delivers 3*I_R1 from Node A into Node 4 (p -> Node 4, n -> Node A).
    // Is (5 < -45 deg) injects into Node 4 from GND (p -> Node 4, n -> GND).
    let mut bld = B::new("vm208_cccs_rl", "");
    let g = bld.add("el_ground", "GND", 200.0, 300.0, &[]);
    let vs = bld.add(
        "el_vsource",
        "Vs",
        50.0,
        150.0,
        &[("dc", n(0.0)), ("ac_mag", n(m.v_mag_v)), ("ac_phase", n(m.v_phase_deg))],
    );
    let f1 = bld.add("el_cccs", "F1", 250.0, 150.0, &[("beta", n(m.cccs_gain))]);
    let r1 = bld.add("el_resistor", "R1", 120.0, 80.0, &[("r", n(m.r1_ohm))]);
    let l1 = bld.add("el_inductor", "L1", 200.0, 200.0, &[("l", n(m.l1_h))]);
    let r2 = bld.add("el_resistor", "R2", 280.0, 80.0, &[("r", n(m.r2_ohm))]);
    let is = bld.add(
        "el_isource",
        "Is",
        380.0,
        200.0,
        &[("dc", n(0.0)), ("ac_mag", n(m.i_mag_a)), ("ac_phase", n(m.i_phase_deg))],
    );
    let vm4 = bld.add("el_voltmeter", "V4", 460.0, 200.0, &[]);

    bld.con(vs, "p", f1, "cp");
    bld.con(f1, "cn", r1, "p");
    bld.con(r1, "n", l1, "p");
    bld.con(l1, "n", g, "p");
    bld.con(r1, "n", r2, "p");
    bld.con(r1, "n", f1, "n");
    bld.con(f1, "p", r2, "n");
    bld.con(is, "p", r2, "n");
    bld.con(is, "n", g, "p");
    bld.con(vs, "n", g, "p");
    bld.con(vm4, "p", r2, "n");
    bld.con(vm4, "n", g, "p");

    let freq_hz = m.omega_rad_s / (2.0 * PI);
    let mut p = bld.p;
    p.study.kind = StudyKind::Frequency;
    p.study.f_min = freq_hz;
    p.study.f_max = freq_hz;
    p.study.n_freq = 1;
    p.study.freq_log = false;
    p.study.gravity = [0.0; 3];

    let res = run(&p, 0);
    let amp = res
        .spectra
        .iter()
        .find(|s| s.comp == "V4" && s.name == "voltage amplitude")
        .expect("V4 voltage amplitude spectrum")
        .data[0];
    let phase_deg = res
        .spectra
        .iter()
        .find(|s| s.comp == "V4" && s.name == "voltage phase")
        .expect("V4 voltage phase spectrum")
        .data[0];

    let v4_re = amp * phase_deg.to_radians().cos();
    let v4_im = amp * phase_deg.to_radians().sin();

    // Exact linear complex nodal solution: 16.4586 - j 1.4094 V (Ansys: 16.46 - j 1.41 V).
    assert_rel_close(v4_re, r.ansys_v4_re_v, 1e-3, "VM208 Re(V4) vs Ansys MAPDL");
    assert_rel_close(v4_re, r.target_v4_re_v, 2e-3, "VM208 Re(V4) vs Schaum target");
    assert_rel_close(v4_im, r.ansys_v4_im_v, 5e-3, "VM208 Im(V4) vs Ansys MAPDL");
    assert_rel_close(v4_im, r.target_v4_im_v, 5e-3, "VM208 Im(V4) vs Schaum target");
}
