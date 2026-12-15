#![allow(unused_imports)]
use super::*;
use omp_core::circuit::stdcells;
use omp_core::model::{FnSpec, Project, StudyKind, Value};
use omp_core::subassembly as sub;

/// 5-stage 180 nm CMOS ring oscillator built from `cmos_inv` standard-cell subassemblies.
///
/// With `V_DD = 1.8 V`, `W_n = 1 um`, `W_p = 2 um`, `L = 180 nm`, and `C_L = 10 fF` per stage,
/// stage propagation delay is `t_pd ~ 50 ps`, yielding oscillation frequency
/// `f_osc = 1 / (2 * N * t_pd) ~ 2.0 GHz` (`T ~ 500 ps`). A brief `200 uA / 50 ps` current pulse
/// on `Inv1.in` breaks DC metastability cleanly into self-sustained rail-to-rail oscillation.
pub fn build() -> Project {
    let mut b = B::new(
        "CMOS ring oscillator - 5-stage GHz limit cycle",
        "5-stage 180 nm CMOS ring oscillator using five cmos_inv standard-cell subassemblies (W_n = 1 µm, W_p = 2 µm, L = 180 nm) at V_DD = 1.8 V with C_L = 10 fF per stage. A 50 ps, 200 µA startup pulse breaks the metastable DC operating point into a clean limit cycle. Analytic check: stage delay t_pd ≈ 50 ps gives f_osc = 1/(2·N·t_pd) ≈ 2.0 GHz (period ≈ 500 ps); average dynamic supply power P ≈ N·C_tot·V_DD²·f_osc.",
    );

    stdcells::ensure_stdcell(&mut b.p, "cmos_inv").expect("cmos_inv stdcell");

    let vdd = b.add("el_vsource", "Vdd", 80.0, 80.0, &[("wave", ch("DC")), ("dc", n(1.8))]);
    let idd = b.add("el_ammeter", "Idd", 240.0, 80.0, &[]);
    let istart = b.add(
        "el_isource",
        "Istart",
        80.0,
        240.0,
        &[
            ("wave", ch("Pulse")),
            ("v1", n(0.0)),
            ("v2", n(2e-4)),
            ("rise", n(5e-12)),
            ("fall", n(5e-12)),
            ("width", n(50e-12)),
            ("period", n(0.0)),
        ],
    );
    let gnd1 = b.add("el_ground", "GND1", 80.0, 380.0, &[]);

    let mut invs = Vec::with_capacity(5);
    let mut caps = Vec::with_capacity(5);
    for k in 0..5 {
        let x = 260.0 + 180.0 * k as f32;
        let inv = sub::add_instance(&mut b.p, "cmos_inv", [x, 220.0], Some(&format!("Inv{}", k + 1))).expect("add cmos_inv");
        let cap = b.add("el_capacitor", &format!("C{}", k + 1), x + 80.0, 340.0, &[("c", n(10e-15))]);
        invs.push(inv);
        caps.push(cap);
    }

    let vout = b.add("el_voltmeter", "Vout", 1180.0, 220.0, &[]);
    let gnd2 = b.add("el_ground", "GND2", 620.0, 460.0, &[]);

    b.con(vdd, "p", idd, "p");
    b.con(vdd, "n", gnd1, "p");
    b.con(istart, "n", gnd1, "p");
    b.con(istart, "p", invs[0], "in");

    for k in 0..5 {
        b.con(idd, "n", invs[k], "vdd");
        b.con(invs[k], "vss", gnd2, "p");
        b.con(invs[k], "out", caps[k], "p");
        b.con(caps[k], "n", gnd2, "p");
        let next = (k + 1) % 5;
        b.con(invs[k], "out", invs[next], "in");
    }

    b.con(invs[4], "out", vout, "p");
    b.con(vout, "n", gnd2, "p");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 5e-9;
    s.dt = 5e-12;
    s.out_dt = 5e-12;
    s.gravity = [0.0; 3];
    b.p
}
