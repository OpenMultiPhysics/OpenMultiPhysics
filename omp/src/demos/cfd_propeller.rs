#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Project, StudyKind, Value};

/// Propeller on a thrust stand: 3D CFD rotor driven by a Chrono shaft, load cell, tonal noise to WBM acoustics.
pub fn build() -> Project {
    let mut b = B::new(
        "Propeller on a thrust stand: thrust, torque, figure of merit and rotor noise (3D CFD + Chrono + acoustics)",
        "A 10 × 4.5 in two-blade propeller (D = 0.254 m, constant geometric pitch, NACA 0010 sections) in a 3D FluidX3D lattice (D3Q19 with LES, ≈ 30 cells across the diameter) as an actuator disk: every annulus of the disk gets the thrust and swirl force of blade element theory from the inflow the lattice computes at the disk, and the air gets the opposite force, so the slipstream, the induced inflow and the recirculation of the test cell are part of the flow solution. A speed-controlled motor (ChShaftsMotorSpeed) spins the propeller shaft up to 6000 rpm; the aerodynamic torque loads the shaft (motor torque channel), and the thrust pushes the stand body against a stiff spring load cell on a rail (spring force = thrust). Expected for this blade geometry: thrust ≈ 2.8 N (the load cell force), torque ≈ 0.032 N·m (≈ 20 W), C_T ≈ 0.055, C_P ≈ 0.016, figure of merit ≈ 0.65, a disk inflow of ≈ 4.4 m/s (momentum theory √(T/(2ρA)) = 4.8 m/s) and a slipstream of ≈ 10 m/s behind the disk; a commercial 10 × 4.5 in propeller with its wider, twisted blades gives about twice the thrust. The rotor reports C_T, C_P, the figure of merit and the tonal noise of the blade passing harmonics (Gutin) at 1 m, 100° from the thrust axis. Its sound pressure channel is the source of an acoustic model: a monopole at the hub next to a rigid wall (the stand's back plate), solved with the wave based method at the first four blade passing harmonics (200–800 Hz) from the Fourier transform of the steady part of the run. Switch the rotor to 'Resolved blades' to voxelize the turning propeller instead (needs a much finer lattice).",
    );
    let gnd = b.add("ground", "Ground", 80.0, 420.0, &[]);
    let stand = b.add("body", "Stand", 380.0, 260.0, &[("size", v3(0.08, 0.06, 0.06)), ("mass", n(0.6)), ("pos", v3(0.35, 0.0, 0.0))]);
    let rail = b.add("prismatic", "Rail", 240.0, 420.0, &[("pos", v3(0.35, 0.0, 0.0)), ("axis", v3(1.0, 0.0, 0.0))]);
    let cell = b.add("tsda", "Load cell", 520.0, 420.0, &[("pa", v3(0.35, 0.0, 0.0)), ("pb", v3(0.45, 0.0, 0.0)), ("k", n(2.0e4)), ("c", n(150.0))]);
    let sh = b.add("shaft", "Prop shaft", 120.0, 100.0, &[("inertia", n(2.0e-4))]);
    let mot = b.add("motor_speed", "Motor", 120.0, 240.0, &[("speed", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.06, y1: 6000.0 * std::f64::consts::PI / 30.0 }))]);
    let dom = b.add(
        "cfd_domain",
        "Test cell",
        640.0,
        260.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("center", v3(-0.2, 0.0, 0.0)),
            ("size", v3(1.6, 0.6, 0.6)),
            ("cells", i(192)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("slice", ch("y (x–z plane)")),
            ("u_ref", n(0.0)),
        ],
    );
    let prop = b.add(
        "cfd_rotor",
        "Prop",
        380.0,
        100.0,
        &[
            ("blades", i(2)),
            ("diameter", n(0.254)),
            ("pitch", n(0.114)),
            ("pos", v3(-0.05, 0.0, 0.0)),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("rpm_max", n(7000.0)),
            ("mic_dist", n(1.0)),
            ("mic_angle", n(100.0)),
        ],
    );
    let probe = b.add("cfd_probe", "Slipstream probe", 640.0, 100.0, &[("pos", v3(0.1, 0.0, 0.06))]);
    b.con(rail, "A", stand, "frame");
    b.con(rail, "B", gnd, "frame");
    b.con(cell, "A", stand, "frame");
    b.con(cell, "B", gnd, "frame");
    b.con(mot, "out", sh, "shaft");
    b.con(prop, "shaft", sh, "shaft");
    b.con(prop, "mount", stand, "frame");
    b.con(prop, "domain", dom, "objects");
    b.con(probe, "domain", dom, "objects");
    // acoustic model: rotor tones radiated next to the stand's back plate
    let ad = b.add("ac_domain", "Room air", 900.0, 420.0, &[("adim", ch("3D")), ("region", ch("Unbounded (radiation / scattering)")), ("c", n(343.0)), ("rho", n(1.204))]);
    let src = b.add(
        "ac_source",
        "Rotor tones",
        800.0,
        560.0,
        &[("pos", v3(0.3, 0.0, 0.0)), ("skind", ch("Amplitude (Pa at 1 m)")), ("s_src", ch("Study output channel (Fourier transform)")), ("s_ch", Value::Text("Prop | sound pressure".into()))],
    );
    let wall = b.add("ac_obstacle", "Back plate", 940.0, 560.0, &[("shape", ch("Rectangle / box")), ("center", v3(0.6, 0.0, 0.0)), ("size", v3(0.02, 0.6, 0.6)), ("bc", ch("Rigid"))]);
    let mic = b.add("ac_mic", "Microphones", 1080.0, 560.0, &[("layout", ch("Arc array")), ("center", v3(0.3, 0.0, 0.0)), ("radius", n(1.0)), ("normal", v3(0.0, 0.0, 1.0)), ("a0", n(0.0)), ("a1", n(180.0)), ("count", i(7))]);
    let ac = b.add(
        "wbm_acoustics",
        "Rotor noise",
        1080.0,
        420.0,
        &[("mode", ch("Acoustic model built on the map")), ("f_min", n(200.0)), ("f_max", n(800.0)), ("n_freq", i(4)), ("t_from", n(0.12)), ("window", ch("Hann"))],
    );
    for c in [src, wall, mic] {
        b.con(c, "domain", ad, "boundaries");
    }
    b.con(ac, "model", ad, "boundaries");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 0.3;
    s.dt = 1e-4;
    s.out_dt = 2e-3;
    b.p
}
