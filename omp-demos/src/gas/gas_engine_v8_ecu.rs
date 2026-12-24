use crate::engine_kit::{self as ek, Engine};
use crate::prelude::*;

/// Cross-plane V8 with an ECU, two exhaust banks, a throttle blip and a loaded full-throttle pull: the uneven firing
/// of each bank gives the V8 burble.
///
/// Reference checks: firing frequency 4 n / 60 (46.7 Hz at 700 rpm, 266.7 Hz at 4000 rpm), displacement 5.733 L, and
/// the speed-density air flow eta_v p V_d n / (2 R T 60) with R = 287.05 J/(kg K) and T = 300 K (10.25 g/s at 700 rpm,
/// 0.30 bar, eta_v = 0.88; 204.2 g/s at 4000 rpm, 1.00 bar, eta_v = 0.92), so 0.60 and 11.9 g/s of methane at the
/// stoichiometric air-fuel ratio 17.2.
///
/// The pull case raises the dynamometer torque from 25 to 300 N m between 0.6 and 1.2 s, after the throttle is open:
/// a constant braking torque that is larger than the idle torque would turn the crank backwards.
pub fn build() -> Project {
    let mut b = B::new(
        "Cross-plane V8 with ECU - dual exhaust burble and throttle blip",
        "How does a cross-plane V8 under engine control respond to a throttle blip and to a full-throttle pull against \
a dynamometer, and what does each tail pipe sound like? The plots show engine speed, manifold pressure, lambda, the \
cylinder pressures and the two tail-pipe microphones.\n\n\
Model: 5.7 L 90° V8 (101.6 × 88.4 mm, compression ratio 10, firing order 1-8-4-3-6-5-7-2) on methane with a 75 mm \
drive-by-wire throttle, 5 L plenum, port injectors and spark plugs on all eight cylinders, speed-density fueling with \
closed-loop λ on the left bank, spark map and 700 rpm idle control. Each bank has its own 4-into-1 collector, muffler, \
tail pipe and microphone; within a bank the cylinders fire 90° / 180° / 270° apart, which is the V8 burble. The crank \
drives a 0.35 kg·m² flywheel and a dynamometer.\n\n\
Cases and results (3 s): (1) Tip-in: 55 % pedal from 0.3 to 0.55 s against 25 N·m. The engine reaches about 1960 rpm, \
drops to about 530 rpm after the deceleration fuel cut and is back at about 660 rpm at 3 s with λ ≈ 0.99. (2) Pull: \
full throttle from 0.35 s, dynamometer raised from 25 to 300 N·m between 0.6 and 1.2 s. The engine passes 6000 rpm at \
1 s and settles at about 6280 rpm, IMEP about 11.5 bar, λ ≈ 1.00. The first cycles misfire (the runners start full of \
air), and λ reads lean while the fuel is cut. During the throttle transients the knock integral of the end gas reaches \
about 2.4 (knock is predicted above 1) and the pressure rise rate exceeds 100 bar/deg: the spark map is not \
calibrated for transients. The knock integral does not change the combustion.\n\n\
Checks: firing frequency 4 n / 60 (46.7 Hz at 700 rpm idle); speed-density air flow η_v p V_d n / (2 R T 60), \
10.25 g/s at idle (0.30 bar) and 204 g/s at 4000 rpm full load, with 0.60 and 11.9 g/s of methane at the \
stoichiometric air-fuel ratio 17.2.",
    );
    let eng = Engine { bore: 0.1016, stroke: 0.0884, rod: 0.145, cr: 10.0, valves: [(0.050, 0.012), (0.040, 0.011)], runner: (0.35, 0.045), primary: (0.45, 0.040), inj_rate: 8e-3, fuel: "CH4", burn_dur: 45.0 };
    let (thr, plen) = ek::intake(&mut b, 60.0, 1320.0, 0.075, 5e-3);
    let pedal = FnSpec::Table { pts: vec![[0.0, 0.0], [0.3, 0.0], [0.35, 55.0], [0.5, 55.0], [0.55, 0.0], [3.0, 0.0]] };
    // the VE table is that of the big-valve V8 at idle and part load
    let ve = FnSpec::Table { pts: vec![[800.0, 0.88], [1500.0, 0.88], [2000.0, 0.85], [4000.0, 0.92], [6500.0, 0.87]] };
    let ecu = ek::ecu(&mut b, 520.0, 120.0, thr, plen, pedal, &[("idle_rpm", n(700.0)), ("idle_base", n(3.0)), ("ve", f(ve))]);
    if let Some(c) = b.p.comp_mut(ecu) {
        c.fn_exprs.insert("pedal.table.2.y".into(), "pedal_hi".into());
        c.fn_exprs.insert("pedal.table.3.y".into(), "pedal_hi".into());
        c.fn_exprs.insert("pedal.table.4.y".into(), "pedal_end".into());
        c.fn_exprs.insert("pedal.table.5.y".into(), "pedal_end".into());
    }
    // the load comes on after the pedal has opened; the case sets the torque that it rises to
    let load = FnSpec::Table { pts: vec![[0.0, -25.0], [0.6, -25.0], [1.2, -25.0], [3.0, -25.0]] };
    let shaft = ek::flywheel(&mut b, 900.0, 2900.0, 0.35, 750.0, load);
    if let Some(dyno) = b.p.components.iter_mut().find(|c| c.name == "Dyno") {
        dyno.fn_exprs.insert("torque.table.2.y".into(), "dyno_torque".into());
        dyno.fn_exprs.insert("torque.table.3.y".into(), "dyno_torque".into());
    }
    // firing angles of cylinders 1..8 (order 1-8-4-3-6-5-7-2)
    let fire: [f64; 8] = [0.0, 630.0, 270.0, 180.0, 450.0, 360.0, 540.0, 90.0];
    let (mut left, mut right) = (vec![], vec![]);
    // a cylinder is at firing TDC when the crank angle is −(its offset): offset = −(firing angle)
    for (k, ph) in fire.iter().map(|a| (720.0 - a) % 720.0).enumerate() {
        let ph = &ph;
        let n_ = k + 1;
        let bank_right = n_ % 2 == 0;
        let row = (k / 2) as f32;
        let y = if bank_right { 1500.0 + 320.0 * row } else { 180.0 + 320.0 * row };
        let (_, p) = ek::cylinder(&mut b, &eng, n_, *ph, 560.0, y, plen, ecu, Some(shaft));
        if bank_right { right.push(p) } else { left.push(p) }
    }
    ek::exhaust(&mut b, "L", 1100.0, 660.0, &left, Some(ecu), 0.055, eng.fuel);
    ek::exhaust(&mut b, "R", 1100.0, 1980.0, &right, None, 0.055, eng.fuel);
    ek::finish(&mut b, 3.0, 3e-4);
    // coarse pipe grid (half the run time); the manifold starts at its idle pressure
    for c in b.p.components.iter_mut() {
        if c.kind == "gas_pipe" {
            c.params.insert("dx".into(), n(0.05));
        }
        if c.kind == "gas_muffler" {
            c.params.insert("dx".into(), n(0.025));
        }
        if c.name == "Plenum" || c.name.starts_with("Runner") {
            c.params.insert("p0".into(), n(0.3e5));
        }
    }
    b.p.cases.cases = vec![
        Case::new("Throttle tip-in transient (55% blip, 25 N·m dyno)"),
        Case::new("High-load WOT pull (100% throttle, 300 N·m dyno)"),
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "pedal_hi".into(),
            unit: "%".into(),
            description: "peak accelerator pedal position during tip-in/pull (t = 0.35..0.50 s)".into(),
            values: vec![55.0, 100.0],
        },
        CaseParam {
            name: "pedal_end".into(),
            unit: "%".into(),
            description: "post-blip accelerator pedal position (t >= 0.55 s)".into(),
            values: vec![0.0, 100.0],
        },
        CaseParam {
            name: "dyno_torque".into(),
            unit: "N·m".into(),
            description: "dynamometer torque on the flywheel from 1.2 s on (negative = braking)".into(),
            values: vec![-25.0, -300.0],
        },
    ];
    b.p
}
