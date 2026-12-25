use crate::prelude::*;

/// Inline-four 2.0 L spark-ignition engine with a 4-into-1 exhaust manifold, muffler, Helmholtz resonator and tail pipe.
pub fn build() -> Project {
    let mut b = B::new(
        "Inline-four engine - 4-into-1 exhaust manifold and muffler noise",
        "How loud is the exhaust of a small four-cylinder engine, and what does the expansion-chamber muffler take off? Two cases, with the 0.16 m muffler and with a straight 48 mm pipe in its place; compare the microphone pressure and its spectrum. Results: the engine settles near 3017 rpm with an IMEP of 12.6 bar (about 63 kW indicated); 0.5 m from the tail pipe mouth the level is 118 dB with the muffler and 126 dB with the straight pipe, so the chamber takes off 8 dB at almost the same speed (3022 rpm without it). Model: a four-stroke 2.0 L spark-ignition engine (86 × 86 mm, compression ratio 10, firing order 1-3-4-2, crank offsets 0 / 180 / 540 / 360°) at about 3000 rpm on a premixed methane–air charge (Wiebe combustion). Intake: ambient → 0.25 m inlet pipe → 2 L plenum → four 0.28 m runners. Exhaust: four 0.35 m primaries joined in a junction (4-into-1 collector) → 0.5 m downpipe → expansion chamber muffler → Helmholtz side-branch resonator → 0.8 m tail pipe → ambient, with a microphone 0.5 m from the tail pipe mouth. All four crank interfaces are wired to the same Chrono flywheel shaft (0.35 kg·m²) with a constant 190 N·m dynamometer torque; the exhaust pulses of the four cylinders, the engine firing order (2nd engine order = 100 Hz at 3000 rpm), the manifold tuning and the muffler shape the radiated noise (open the FFT view of the microphone).",
    );
    let air = b.add("gas_ambient", "IntakeAir", 60.0, 100.0, &[("comp", ch("Fuel–air mixture")), ("fuel", Value::Text("CH4".into())), ("phi", n(1.0))]);
    let inlet = b.add("gas_pipe", "InletPipe", 200.0, 100.0, &[("length", n(0.25)), ("d_a", n(0.05)), ("d_b", n(0.05)), ("dx", n(0.025)), ("comp", ch("Fuel–air mixture")), ("fuel", Value::Text("CH4".into())), ("phi", n(1.0))]);
    let plenum = b.add("gas_volume", "Plenum", 340.0, 100.0, &[("v", n(2e-3)), ("comp", ch("Fuel–air mixture")), ("fuel", Value::Text("CH4".into())), ("phi", n(1.0))]);
    b.con(air, "node", inlet, "a");
    b.con(inlet, "b", plenum, "a");
    let shaft = b.add("shaft", "Flywheel", 700.0, 700.0, &[("inertia", n(0.35)), ("angle0", n(-2.0 * std::f64::consts::PI)), ("speed0", n(314.16))]);
    let load = b.add("applied_torque", "Dyno", 520.0, 700.0, &[("torque", f(FnSpec::Const { v: -190.0 }))]);
    b.con(load, "shaft", shaft, "shaft");
    // crank offsets of cylinders 1..4 for the firing order 1-3-4-2
    let phases = [0.0, 180.0, 540.0, 360.0];
    let mut prim = vec![];
    for (k, ph) in phases.iter().enumerate() {
        let y = 100.0 + 140.0 * k as f32;
        let run = b.add("gas_pipe", &format!("Runner{}", k + 1), 480.0, y, &[("length", n(0.28)), ("d_a", n(0.034)), ("d_b", n(0.034)), ("dx", n(0.02)), ("comp", ch("Fuel–air mixture")), ("fuel", Value::Text("CH4".into())), ("phi", n(1.0))]);
        let cyl = b.add(
            "gas_cylinder",
            &format!("Cylinder{}", k + 1),
            640.0,
            y,
            &[
                ("bore", n(0.086)),
                ("stroke", n(0.086)),
                ("rod", n(0.145)),
                ("cr", n(10.0)),
                ("phase", n(*ph)),
                ("comb", ch("Wiebe (prescribed burn rate)")),
                ("soc", n(-22.0)),
                ("dur", n(50.0)),
                ("ht", ch("Woschni")),
                ("T_wall", n(450.0)),
                ("p0", n(1.0e5)),
                ("T0", n(600.0)),
                ("comp", ch("Fuel–air mixture")),
                ("fuel", Value::Text("CH4".into())),
                ("phi", n(1.0)),
            ],
        );
        let p = b.add(
            "gas_pipe",
            &format!("Primary{}", k + 1),
            800.0,
            y,
            &[("length", n(0.35)), ("d_a", n(0.032)), ("d_b", n(0.032)), ("dx", n(0.02)), ("p0", n(1.05e5)), ("T0", n(800.0)), ("comp", ch("Burned fuel–air mixture")), ("fuel", Value::Text("CH4".into())), ("phi", n(1.0))],
        );
        b.con(plenum, "b", run, "a");
        b.con(run, "b", cyl, "intake");
        b.con(cyl, "exhaust", p, "a");
        b.con(cyl, "crank", shaft, "shaft");
        prim.push(p);
    }
    // 4-into-1 collector: the four primary ends and the downpipe meet in a junction
    let down = b.add("gas_pipe", "Downpipe", 960.0, 300.0, &[("length", n(0.5)), ("d_a", n(0.048)), ("d_b", n(0.048)), ("dx", n(0.025)), ("p0", n(1.05e5)), ("T0", n(800.0)), ("comp", ch("Burned fuel–air mixture")), ("fuel", Value::Text("CH4".into())), ("phi", n(1.0)), ("probes", Value::Text("0.25".into()))]);
    for p in &prim {
        b.con(*p, "b", down, "a");
    }
    let muf = b.add("gas_muffler", "Muffler", 1100.0, 300.0, &[("length", n(0.35)), ("d", Value::Param("d_muffler".into())), ("T0", n(700.0))]);
    let helm = b.add("gas_helmholtz", "Resonator", 1240.0, 460.0, &[("v", n(1.5e-3)), ("neck_l", n(0.06)), ("neck_d", n(0.03)), ("T0", n(550.0))]);
    let tail = b.add("gas_pipe", "TailPipe", 1240.0, 300.0, &[("length", n(0.8)), ("d_a", n(0.048)), ("d_b", n(0.048)), ("dx", n(0.025)), ("T0", n(450.0)), ("comp", ch("Air (Gas Setup oxidizer)")), ("probes", Value::Text("0.4".into()))]);
    let out = b.add("gas_ambient", "Atmosphere", 1400.0, 300.0, &[]);
    let mic = b.add("gas_mic", "TailMic", 1400.0, 460.0, &[("r", n(0.5)), ("half_space", Value::Bool(true))]);
    b.con(down, "b", muf, "in");
    b.con(muf, "out", tail, "a");
    b.con(helm, "node", tail, "a");
    b.con(tail, "b", out, "node");
    b.con(mic, "node", out, "node");
    b.add("gas_setup", "GasSetup", 600.0, 800.0, &[("species_out", Value::Text("O2, CO2, H2O".into()))]);
    b.p.cases.cases = vec![Case::new("Expansion-chamber muffler (0.16 m)"), Case::new("Straight pipe (0.048 m)")];
    b.p.cases.params = vec![CaseParam {
        name: "d_muffler".into(),
        unit: "m".into(),
        description: "muffler chamber diameter".into(),
        values: vec![0.16, 0.048],
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.3;
    s.dt = 2e-5;
    s.out_dt = 1e-4;
    b.p
}
