//! Reaction torques of shaft drives on their housing (the 'housing' interface): a free body (no gravity, no joints) carries
//! a DC motor whose shaft spins a flywheel J_f, the motor's housing wired to the body (J_b about the shaft axis). The
//! motor torque acts between the rotor and the stator, so the angular momentum about the axis stays zero:
//! ω_body = −J_f·ω_f/J_b. The same for a turbo compressor braking a spinning flywheel with its casing on a free body:
//! J_f·ω_f + J_b·ω_b = J_f·ω_f0. Unwired housings react on the ground (the body would not turn).

use crate::common::*;

const JF: f64 = 1e-3;
const JB: f64 = 0.1;

fn free_body(b: &mut B) -> u32 {
    let id = b.add(
        "body",
        "Frame",
        0.0,
        0.0,
        &[("mass_mode", ch("Given mass and inertia")), ("mass", n(2.0)), ("inertia", v3(JB, JB, JB))],
    );
    b.set_geom(id, box_asset("Frame", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    id
}

fn study(p: &mut Project, t_end: f64) {
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = t_end;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.01;
}

#[test]
fn housing_reaction_conserves_angular_momentum() {
    // DC motor on a free frame
    let mut b = B::new("Motor on a free frame", "");
    let frame = free_body(&mut b);
    let v = b.add("el_vsource", "Battery", 0.0, 100.0, &[("dc", n(12.0))]);
    let g = b.add("el_ground", "GND", 0.0, 200.0, &[]);
    let m = b.add(
        "el_dc_motor",
        "Motor",
        100.0,
        100.0,
        &[
            ("preset", ch("Custom")),
            ("ra", n(1.0)),
            ("la", n(1e-3)),
            ("k", n(0.05)),
            ("housing_axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    let sh = b.add("shaft", "Flywheel", 200.0, 100.0, &[("inertia", n(JF))]);
    b.con(v, "p", m, "p");
    b.con(m, "n", g, "p");
    b.con(v, "n", g, "p");
    b.con(m, "shaft", sh, "shaft");
    b.con(m, "housing", frame, "frame");
    let mut p = b.p;
    study(&mut p, 1.0);
    let r = run(&p, 0);
    let wf = channel(&r, "Flywheel", "speed");
    let wb = channel(&r, "Frame", "angular velocity z");
    let wmax = wf.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    assert!(wmax > 50.0, "the flywheel did not spin up: {wmax} rad/s");
    for (a, c) in wf.iter().zip(&wb) {
        // total angular momentum about the axis (the frame also carries the 1e-6 kg·m² reaction shaft)
        let l = JF * a + JB * c;
        assert!(l.abs() < 1e-3 * JF * wmax, "angular momentum {l} (flywheel {a} rad/s, frame {c} rad/s)");
    }
    let (a, c) = (*wf.last().unwrap(), *wb.last().unwrap());
    assert!(rel(c, -JF * a / JB) < 1e-3, "frame {c} rad/s vs −J_f·ω_f/J_b = {}", -JF * a / JB);

    // turbo compressor braking a flywheel, casing on a free frame
    let mut b = B::new("Compressor on a free frame", "");
    let frame = free_body(&mut b);
    let w0 = 5000.0;
    let sh = b.add("shaft", "Flywheel", 200.0, 100.0, &[("inertia", n(JF)), ("speed0", n(w0))]);
    let c = b.add("gas_compressor", "Compressor", 100.0, 100.0, &[("housing_axis", v3(0.0, 0.0, 1.0))]);
    b.con(c, "shaft", sh, "shaft");
    b.con(c, "housing", frame, "frame");
    let mut p = b.p;
    study(&mut p, 0.2);
    let r = run(&p, 0);
    let wf = channel(&r, "Flywheel", "speed");
    let wb = channel(&r, "Frame", "angular velocity z");
    let dw = w0 - wf.last().unwrap();
    assert!(dw > 1.0, "the compressor does not load the shaft: Δω = {dw} rad/s");
    let wb_end = *wb.last().unwrap();
    assert!(rel(wb_end, JF * dw / JB) < 1e-3, "casing {wb_end} rad/s vs J_f·Δω/J_b = {}", JF * dw / JB);
}
