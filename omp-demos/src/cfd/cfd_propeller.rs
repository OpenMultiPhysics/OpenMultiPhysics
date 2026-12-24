use crate::prelude::*;

/// Propeller on a thrust stand: 3D CFD rotor driven by a Chrono shaft, load cell, tonal rotor noise at a microphone
/// (Ffowcs Williams–Hawkings) and the same tones through a wave based acoustic model with a floor and a dome
/// (the rotor's equivalent point sources at the blade passing harmonics, solved at those frequencies only).
///
/// Case 1 puts a rigid dome (R 0.45 m) on the floor near the reflection point of the observer, case 2 shrinks it to
/// 0.03 m, which leaves the floor alone: its wave based levels at observer A (the rotor's own microphone) must equal
/// the rotor's own FW-H channels 'SPL BPF1…4'.
///
/// The hub is at x = 0.30 m: the rotor's 'pos' is an offset in the frame of its mount body (the Stand at x = 0.35 m).
/// The observers and the dome are placed relative to it.
///
/// Expected levels, BPF1…4: the numpy prototype (the same equivalent sources, mirror sources for the floor and the
/// exact rigid-sphere series for the dome) with a load distribution fitted to the run's own channels (the actuator
/// disk loads more inboard than the first illustrative guess), ±0.5 dB (±1 dB with the dome):
///   floor (case 2)  A 58.50 / 32.22 / 17.04 / −5.61 dB (the channels),  B 61.4 / 38.6 / 17.3 / −3.7 dB
///   dome  (case 1)  A 57.6 / 36.0 / 17.4 / −6.6 dB,  B 62.1 / 37.4 / 17.2 / −3.5 dB
pub fn build() -> Project {
    let mut b = B::new(
        "Propeller on a thrust stand - thrust, torque, figure of merit and rotor noise (3D CFD + Chrono)",
        "What thrust, torque and tone noise does a small propeller give on a static stand? The stand is a motor nacelle on a pylon (only its 0.6 kg and its travel on the rail enter the solution); the rigid dome on the floor is not part of a real stand but a scatterer that tests the wave based acoustics. A 10 × 4.5 in two-blade propeller (D = 0.254 m, constant geometric pitch, NACA 0010 sections) in a 3D `omp-lbm` lattice (D3Q19 with LES, ≈ 30 cells across the diameter) as an actuator disk: every annulus of the disk gets the thrust and swirl force of blade element theory from the inflow the lattice computes at the disk, and the air gets the opposite force, so the slipstream, the induced inflow and the recirculation of the test cell are part of the flow solution. A speed-controlled motor (ChShaftsMotorSpeed) spins the propeller shaft up to 6000 rpm; the aerodynamic torque loads the shaft (motor torque channel), and the thrust pushes the stand against a stiff spring load cell on a rail (spring force = thrust). Expected for this blade geometry: thrust ≈ 2.8 N (the load cell force), torque ≈ 0.032 N·m (≈ 20 W), C_T ≈ 0.055, C_P ≈ 0.016, a disk inflow of ≈ 4.4 m/s (momentum theory √(T/(2ρA)) = 4.8 m/s) and a slipstream of ≈ 10 m/s behind the disk; a commercial 10 × 4.5 in propeller with its wider, twisted blades gives about twice the thrust. On a stand the air does not move towards the rotor (advance ratio J = 0), so the propulsive efficiency T·V/P is zero by definition; the static measures are the figure of merit T^1.5/(P·√(2ρA)) ≈ 0.66 (momentum theory: 1 for an ideal rotor) and the power loading T/P ≈ 0.14 N/W.\n\nRotor noise: the tones of a propeller are aerodynamic, not structural: the blade loads and the displaced volume of the blades, turning with the rotor, radiate at the blade passing frequency B·n = 200 Hz and its harmonics. The rotor computes them at a microphone 1 m from the hub, 100° from the thrust axis at hub height, with the floor 1 m below the hub as a rigid reflecting plane: every annulus of each blade is a compact source of the Ffowcs Williams–Hawkings equation (loading and thickness noise, near field included). Check against Gutin's far-field formula, p_m = m·B·Ω/(2√2·π·c·r)·|−T·cos θ + Q·c/(Ω·R_e²)|·J_mB(m·B·Ω·R_e·sin θ/c) with R_e = 0.8 R: with T = 2.81 N, Q = 0.0324 N·m, Ω = 628 rad/s it gives 0.0151 Pa at BPF1, 57.6 dB (channel 'SPL BPF1 Gutin'), and 36.5 dB at BPF2. The blade element model is 0.5 to 1 dB above it at BPF1: the load sits inboard of 0.8 R (−0.5 dB), the near field adds 10 % at 1 m (kr = 3.7), the thickness noise adds about 0.3 dB, and the floor reflection changes the level by a few tenths of a dB at BPF1 (several dB at the higher harmonics). The tip Mach number is only 0.23, so the steady tones are weak and fall by about 20 dB per harmonic; a real propeller on a stand is louder, from unsteady loading (stand blockage, inflow turbulence) and broadband noise, which this model does not include. Wave based acoustics with a scatterer: the rotor's 'acoustic' interface is wired to an Acoustic Fluid Domain with a rigid floor (Acoustic Baffle at z = −1 m, the plane of the rotor's own floor) and a rigid dome (a hemisphere on the floor, radius from the case parameter a_dome) at the reflection point of the floor path to the observer. At the end of the CFD run every blade passing harmonic (200, 400, 600 and 800 Hz, all inside the analysis band 100 to 1000 Hz) becomes a set of equivalent point sources, built from the Ffowcs Williams–Hawkings model with the loads and speed averaged over the second half of the run (so the amplitudes are those of the model, not of the 2 ms output samples, which cannot hold 400 to 800 Hz): per annulus a ring of monopoles for the thickness noise and of monopole pairs for the blade force, with the azimuthal phase e^(−i·m·B·φ) of the rotating source (about 500 to 1000 sources). The wave based model is solved at those four frequencies only, with the speed of sound and density of the acoustic domain (343 m/s, 1.204 kg/m³: the same as the CFD), and reports the SPL at the observers per tone ('SPL at …, rotor tones'), the level of the rotor alone from the Ffowcs Williams–Hawkings model with the floor as a mirror plane for comparison ('FW-H direct SPL at …') and the pressure field per tone (Fields tab). The hub is at x = 0.30 m (the rotor's position −0.05 m is an offset in the frame of the Stand at x = 0.35 m). Observer A is the rotor's own microphone (1 m from the hub, 100° from the thrust axis, on the +y side: the side of z × thrust axis), (0.126, 0.985, 0) m; observer B is its mirror image on the −y side. Case 2 shrinks the dome to 0.03 m, which leaves the floor alone: its wave based levels at A equal the rotor's own channels 'SPL BPF1…4' (58.5 / 32.2 / 17.0 / −5.6 dB, steady to 0.02 dB over the second half of the run; a free-field cross-check of the whole chain, expected within 0.1 dB). Expected levels for BPF1 to BPF4 (an independent numpy model of the same equivalent sources, mirror sources and the exact rigid-sphere series, with a load distribution fitted to the run's channels, so ±0.5 dB, ±1 dB with the dome): floor only (case 2) A 58.5 / 32.2 / 17.0 / −5.6 dB, B 61.4 / 38.6 / 17.3 / −3.7 dB; with the dome (case 1) A 57.6 / 36.0 / 17.4 / −6.6 dB, B 62.1 / 37.4 / 17.2 / −3.5 dB (the dome changes the second tone at A by about 4 dB). The two sides differ because the floor image of a rotating source adds to the direct sound with a phase that depends on the azimuth of the observer. Tones 2 to 4 are 26 to 64 dB below tone 1 and depend on the radial distribution of the blade loads (changing it between plausible shapes moves them by about 1 dB, tone 1 by 0.3 dB): treat them as ±1 dB, and as steady loading and thickness tones only. Audio: the Audio tab lists the tonal sound pressure at the rotor's microphone, synthesized at 48 kHz from the harmonic amplitudes and phases of the model (the phase integrated over the run, so the spin-up sweeps the tones): steady loading and thickness noise only, without the broadband and unsteady-load noise of a real propeller. Switch the rotor to 'Resolved blades' to voxelize the turning propeller instead (needs a much finer lattice).",
    );
    let gnd = b.add("ground", "Ground", 80.0, 420.0, &[]);
    // moving mass of the stand: 0.6 kg with the inertia of an 80 x 60 x 60 mm block about the reference point
    let stand = b.add(
        "body",
        "Stand",
        380.0,
        260.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(0.6)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(3.6e-4, 5.0e-4, 5.0e-4)),
            ("pos", v3(0.35, 0.0, 0.0)),
        ],
    );
    import_step(&mut b, stand, "thrust_stand_nacelle");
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
            ("cells", i(192)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("u_ref", n(0.0)),
        ],
    );
    b.set_geom(dom, box_asset("Test cell", [-0.2, 0.0, 0.0], [1.6, 0.6, 0.6], [0.0; 3]));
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
            ("floor", Value::Bool(true)),
            ("floor_z", n(-1.0)),
        ],
    );
    let probe = b.add("cfd_probe", "Slipstream probe", 640.0, 100.0, &[("pos", v3(0.1, 0.0, 0.06))]);
    // wave based acoustics: the rotor tones above a rigid floor and around a rigid dome on it
    // the hub: the rotor's 'pos' (−0.05 m) is an offset in the frame of the Stand (x = 0.35 m)
    let hub = [0.30, 0.0, 0.0];
    let (ax, ay) = (hub[0] + 100f64.to_radians().cos(), 100f64.to_radians().sin());
    // the rotor's own microphone (1 m, 100° from the thrust axis, +y side) is observer A; B is its mirror image in y
    let obs = format!("{ax:.5} {ay:.5} 0; {ax:.5} {:.5} 0", -ay);
    // the dome stands at the reflection point of the floor path to A
    let dome_pos = [0.5 * (hub[0] + ax), 0.5 * ay, -1.0];
    let dome_c = v3(dome_pos[0], dome_pos[1], dome_pos[2]);
    let air = b.add("ac_domain", "Air (acoustic)", 900.0, 260.0, &[("adim", ch("3D")), ("center", dome_c), ("c", n(343.0)), ("rho", n(1.204))]);
    let floor = b.add("ac_baffle", "Floor", 900.0, 400.0, &[("offset", n(-1.0))]);
    let dome = b.add("ac_obstacle", "Dome", 1060.0, 400.0, &[]);
    b.set_geom(
        dome,
        GeometryAsset {
            name: "Dome".into(),
            dim: GeomDim::D3,
            features: vec![geom_union(GeomOp::Sphere {
                center: pv3(dome_pos),
                radius: ParamNum::Expr("a_dome".into()),
            })],
            ..Default::default()
        },
    );
    let mics = b.add("ac_mic", "Observers", 760.0, 400.0, &[("layout", ch("Point list")), ("points", Value::Text(obs))]);
    let wbm = b.add("wbm_acoustics", "Rotor acoustics", 1060.0, 260.0, &[("mode", ch("Acoustic model built on the map")), ("f_min", n(100.0)), ("f_max", n(1000.0)), ("n_trunc", n(2.0)), ("field_res", i(60))]);
    b.con(prop, "acoustic", air, "boundaries");
    b.con(floor, "domain", air, "boundaries");
    b.con(dome, "domain", air, "boundaries");
    b.con(mics, "domain", air, "boundaries");
    b.con(wbm, "model", air, "boundaries");
    b.con(rail, "A", stand, "frame");
    b.con(rail, "B", gnd, "frame");
    b.con(cell, "A", stand, "frame");
    b.con(cell, "B", gnd, "frame");
    b.con(mot, "out", sh, "shaft");
    b.con(prop, "shaft", sh, "shaft");
    b.con(prop, "mount", stand, "frame");
    b.con(prop, "domain", dom, "objects");
    b.con(probe, "domain", dom, "objects");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 0.3;
    s.dt = 1e-4;
    s.out_dt = 2e-3;
    // case 1: a dome of 0.45 m radius; case 2: 0.03 m, which leaves the floor alone (the free-field check of the chain)
    b.p.cases.cases = vec![Case::new("Dome R 0.45 m"), Case::new("Floor only (dome 0.03 m)")];
    b.p.cases.params = vec![CaseParam { name: "a_dome".into(), unit: "m".into(), description: "radius of the rigid dome on the floor".into(), values: vec![0.45, 0.03] }];
    b.p
}
