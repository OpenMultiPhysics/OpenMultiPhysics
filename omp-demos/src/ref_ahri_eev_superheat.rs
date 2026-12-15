#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// R-134a loop with an AHRI 540 map compressor, tube-and-fin heat exchangers and a stepper-motor electronic
/// expansion valve whose superheat setpoint steps from 11.1 K (the map's rated superheat) to 5 K and to 8 K.
pub fn build() -> Project {
    let mut b = B::new(
        "AHRI 540 compressor map with electronic expansion valve - superheat setpoint steps",
        "R-134a air-conditioning loop in the dynamic model. Compressor: the default AHRI 540 map (10-coefficient polynomials of the saturated suction and discharge temperatures for a 10 cm³ compressor at 3000 rpm and 11.1 K (20 F) return-gas superheat), driven at the map speed. Air-cooled condenser (UA = 120 W/K, 0.25 kg/s of air at 35 °C) and evaporator (UA = 60 W/K, 0.1 kg/s of air at 27 °C) given by their tube-and-fin geometry (refrigerant volume 0.51 L and 0.77 L, pressure drops from the Müller-Steinhagen-Heck correlation at the design flow). The expansion device is an electronic valve: C_d·A = 0.3 mm² fully open, 500 steps at 50 steps/s (10 % of the stroke per second at most), linear characteristic, a PI controller on the measured superheat (K_p = 0.03 per K, T_i = 60 s, 10 s sensor lag) drives the stepper. The superheat setpoint is 11.1 K until 900 s, then 5 K until 1800 s, then 8 K. Checks: (1) while the superheat is held at the map's 11.1 K (t < 900 s after the start-up transient) the density correction is 1 and the compressor mass flow and shaft power are the polynomials at the evaporating and condensing temperature of the run: the default coefficients give 5.68 g/s and 301.7 W at (0 °C, 45 °C) and 3.59 g/s and 257.8 W at (-10 °C, 50 °C), so at about (2 °C, 49 °C) the flow is about 6 g/s at about 320 W (compare Compressor | mass flow and shaft power with the polynomials of the evaporating and condensing temperatures; tolerance about 3 % as the superheat settles); (2) the valve flow follows the orifice law ṁ = C_d·A·√(2·ρ·Δp): with Valve | flow area C_d·A, mass flow and pressure drop the equivalent liquid density ρ = ṁ²/(2·(C_d·A)²·Δp) is that of subcooled R-134a, 1050-1250 kg/m³; (3) the area is C_d·A_max times the stroke fraction (linear characteristic) and the stroke is quantized to 1/500; (4) the measured superheat (Evaporator | outlet superheat) follows the setpoint steps (about 11, 5 and 8 K at the end of each phase, within 1.5 K) and the stepper limits how fast the stroke can move (at most 10 % of the stroke per second). In steady state the valve passes the compressor flow, so the stroke is set by ṁ/√(2ρΔp), not by the superheat: it changes by only a few percentage points between the phases (lower superheat: a little more flow and a smaller pressure difference, a slightly larger stroke). Measured with this model: the superheat is 11.09 K at the end of the first phase, 5.05 K at the end of the second and 7.84 K at the end of the third (still settling toward 8 K at the end of the run), the compressor gives 6.3 g/s and 336 W at an evaporating temperature of about 3 °C and a condensing temperature of about 49 °C.",
    );
    // ---------------------------------------------------------------- refrigerant loop (one row)
    let comp = b.add(
        "ref_compressor",
        "Compressor",
        0.0,
        0.0,
        &[
            ("fluid", ch("R-134a (HFC-134a)")),
            ("perf", ch(omp_core::refrig::PERF[1])),
            ("disp", n(10.0)),
            ("eta_motor", n(0.9)),
            ("drive", ch("Speed over time")),
            ("rpm", f(FnSpec::Const { v: 3000.0 })),
            ("ahri_rpm", n(3000.0)),
            ("start", ch(omp_core::refrig::STARTS[1])),
            ("subcool", n(3.0)),
        ],
    );
    let geom = |circuits: i64, len: f64, d: f64| vec![("geometry", ch(omp_core::refrig::GEOMETRY[1])), ("circuits", i(circuits)), ("tube_len", n(len)), ("tube_id", n(d)), ("bends", n(8.0)), ("bend_k", n(1.0))];
    let mut cp = vec![("ua", n(120.0)), ("ua1", n(0.45)), ("flow", n(0.25)), ("cp", n(1006.0)), ("T_in", f(FnSpec::Const { v: 308.15 }))];
    cp.extend(geom(2, 9.0, 6.0));
    let cond = b.add("ref_condenser", "Condenser", 220.0, 0.0, &cp);
    let eev = b.add(
        "ref_valve",
        "EEV",
        440.0,
        0.0,
        &[
            ("mode", ch(omp_core::refrig::VALVES[3])),
            ("sh_set", f(FnSpec::Table { pts: vec![[0.0, 11.1], [900.0, 11.1], [960.0, 5.0], [1800.0, 5.0], [1860.0, 8.0], [2400.0, 8.0]] })),
            ("cda_max", n(0.3)),
            ("steps", n(500.0)),
            ("step_rate", n(50.0)),
        ],
    );
    let mut ep = vec![("ua", n(60.0)), ("ua1", n(0.4)), ("flow", n(0.1)), ("cp", n(1006.0)), ("T_in", f(FnSpec::Const { v: 300.15 }))];
    ep.extend(geom(2, 10.0, 7.0));
    let evap = b.add("ref_evaporator", "Evaporator", 660.0, 0.0, &ep);
    b.con(comp, "out", cond, "in");
    b.con(cond, "out", eev, "in");
    b.con(eev, "out", evap, "in");
    b.con(evap, "out", comp, "in");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 2400.0;
    s.dt = 2.0;
    s.out_dt = 5.0;
    s.gravity = [0.0; 3];
    b.p
}
