use crate::prelude::*;

/// Turbocharged 2.0 L four-cylinder engine at constant 3000 rpm: tip-in (turbo lag), boost control by a
/// wastegate PID, recirculation-valve anti-surge control, tip-out; cases vary the turbine size and the
/// anti-surge controller.
pub fn build() -> Project {
    let mut b = B::new(
        "Turbocharged engine - turbo lag, wastegate boost control and compressor surge margin (cases)",
        "2.0 L four-cylinder spark-ignition engine on methane (86 × 86 mm, compression ratio 9, firing order 1-3-4-2, ECU speed-density fueling with λ trim) held at 3000 rpm, with a turbocharger: air → filter → radial compressor (Moore–Greitzer map, tip radius 28 mm, flow area 3.3 cm², shut-off ψ₀ = 0.3, H = W = 0.25, η_max 0.76) → charge-air cooler (2.5 L volume, wall heat to a 1.2 kJ/K core cooled by 305 K air, h·A = 300 W/K) → throttle → plenum → runners → cylinders → four primaries → turbine-inlet collector → radial turbine (swallowing area 3.8 cm², peak efficiency 0.78 at U/c_s = 0.7) → outlet → downpipe. Compressor and turbine share one rotor (J = 6·10⁻⁵ kg·m²) with a bearing drag torque c·ω² (turbine attribute c_drag = 1.7·10⁻¹⁰ N·m·s², 0.28 kW at 113 000 rpm). A wastegate orifice (30 mm) bypasses the turbine and is commanded by a PID that holds the plenum at 1.7 bar absolute; a recirculation valve (25 mm) from the compressor outlet back to its inlet is commanded by a second PID that keeps the compressor flow coefficient Φ at 0.6, above the surge line Φ = 2·W = 0.5 of the characteristic. Pedal: 15 % cruise, tip-in to 100 % at 1.0 s, tip-out to 15 % at 5.0 s. Cases: reference, no anti-surge control, small turbine (2.9 cm²), large turbine (5.0 cm²). Expected (reference): spool-up from about 65 000 to 113 000 rpm with the boost reaching 50 % of its rise after about 0.2 s and 90 % after about 0.5 s (turbo lag: the kinetic energy to supply is ½·J·(ω₂² − ω₁²) ≈ 2.8 kJ at a net turbine power of 5–6 kW; the lag grows with the turbine area: 0.32 s / 0.52 s / 0.82 s to 90 % for 2.9 / 3.8 / 5.0 cm²). Steady full load: plenum 1.70 bar, rotor 113 000 rpm (tip speed U = 332 m/s), compressor flow coefficient 0.645 on the characteristic Ψ = ψ₀ + H·(1 + 1.5 s − 0.5 s³), s = Φ/W − 1 = 1.58, so Δp = ρ·U²·Ψ − ¼ρv² ≈ 0.69 bar and the pressure ratio is 1.69; compressor power ṁ·c_p·ΔT = 0.0825 kg/s · 1005 J/(kg·K) · 64 K = 5.3 kW; turbine gas power 5.6 kW = compressor power + bearing loss c_drag·ω³ (0.28 kW, the Turbine 'mechanical loss' channel), i.e. the shaft power P_t − loss equals P_c. Turbo time constant τ ≈ J·ω/ΔT_net with the net torque ≈ 0.6 N·m: about 1.2 s, the measured spool-up is faster because the net torque is larger early on. Without the anti-surge valve the compressor flow reverses (Φ < 0) at light load and at the tip-out; with it Φ stays at 0.59–0.6. Channels to watch: Compressor flow coefficient, surge margin SM = (Φ − 2W)/(2W) (+29 % at full load: Φ = 0.645 against Φ_surge = 0.5; negative means the operating point lies left of the peak), pressure ratio, mass flow, corrected mass flow ṁ·√(T01/288.15 K)/(p01/101 325 Pa) and corrected speed N/√(T01/288.15 K) (Turbine too: blade-speed ratio U/c_s and mechanical loss), and the Compressor map curves (pressure ratio against corrected flow on the speed lines of the characteristic, the surge line Φ = 2W and the operating trajectory of the run: the reference trajectory stays right of the surge line, the no-anti-surge case crosses it at tip-out), TurboRotor speed (rpm), Turbine and Compressor power, Plenum pressure, Wastegate and RecircValve mass flow, BoostPID and AntiSurgePID outputs, cylinder IMEP (7 bar at cruise, 19 bar at full load).",
    );
    let fuel = "CH4";
    let p_man0 = 0.68e5;
    let air = b.add("gas_ambient", "AirIntake", 60.0, 300.0, &[("T", fc(300.0))]);
    let filt = b.add(
        "gas_pipe",
        "AirFilter",
        200.0,
        300.0,
        &[("length", n(0.3)), ("d_a", n(0.06)), ("d_b", n(0.06)), ("dx", n(0.05))],
    );
    let comp = b.add(
        "gas_compressor",
        "Compressor",
        360.0,
        300.0,
        &[
            ("r_tip", n(0.028)),
            ("area", n(3.3e-4)),
            ("len", n(0.1)),
            ("psi0", n(0.3)),
            ("H", n(0.25)),
            ("W", n(0.25)),
            ("eta_max", n(0.76)),
            ("phi_opt", n(0.65)),
            ("phi_w", n(0.4)),
        ],
    );
    let ic = b.add(
        "gas_volume",
        "Intercooler",
        520.0,
        300.0,
        &[
            ("v", n(2.5e-3)),
            ("p0", n(1.28e5)),
            ("T0", n(320.0)),
            ("wall", ch("Heat transfer (h·A)")),
            ("h_wall", n(100.0)),
            ("a_wall", n(2.0)),
        ],
    );
    let thr = b.add(
        "gas_throttle",
        "Throttle",
        680.0,
        300.0,
        &[("d", n(0.055)), ("control", ch("ECU (cmd interface)")), ("bypass", n(6.6e-6))],
    );
    let plen = b.add("gas_volume", "Plenum", 840.0, 300.0, &[("v", n(2.5e-3)), ("p0", n(p_man0)), ("T0", n(320.0))]);
    b.con(air, "node", filt, "a");
    b.con(filt, "b", comp, "in");
    b.con(comp, "out", ic, "a");
    b.con(ic, "b", thr, "a");
    b.con(thr, "b", plen, "a");
    // charge-air cooler: core (thermal mass) cooled by ambient air
    let core = b.add("th_mass", "CoolerCore", 520.0, 440.0, &[("c", n(1200.0)), ("T0", n(320.0))]);
    let cool =
        b.add("th_convection", "CoolerAir", 520.0, 540.0, &[("h", n(300.0)), ("area", n(1.0)), ("Tf", fc(305.0))]);
    b.con(ic, "heat", core, "node");
    b.con(cool, "surface", core, "node");
    // ECU: pedal, throttle, MAP, injection, ignition, lambda
    let pedal =
        FnSpec::Table { pts: vec![[0.0, 15.0], [1.0, 15.0], [1.1, 100.0], [5.0, 100.0], [5.1, 15.0], [8.0, 15.0]] };
    let ve = FnSpec::Table { pts: vec![[800.0, 0.93], [6500.0, 0.93]] };
    let ecu = b.add(
        "gas_ecu",
        "ECU",
        840.0,
        120.0,
        &[("pedal", f(pedal)), ("idle_base", n(2.8)), ("cl_gain", n(1.5)), ("ve", f(ve)), ("ve_load", n(0.0))],
    );
    b.con(ecu, "throttle", thr, "cmd");
    b.con(ecu, "map", plen, "c");
    let mut prims = vec![];
    for (k, ph) in [0.0, 180.0, 540.0, 360.0].iter().enumerate() {
        let y = 100.0 + 140.0 * k as f32;
        let run = b.add(
            "gas_pipe",
            &format!("Runner{}", k + 1),
            1000.0,
            y,
            &[("length", n(0.3)), ("d_a", n(0.034)), ("d_b", n(0.034)), ("dx", n(0.025)), ("p0", n(p_man0))],
        );
        let inj = b.add(
            "gas_fuel_injector",
            &format!("Injector{}", k + 1),
            1000.0,
            y - 60.0,
            &[("species", txt(fuel)), ("rate", n(8e-3))],
        );
        let cyl = b.add(
            "gas_cylinder",
            &format!("Cylinder{}", k + 1),
            1160.0,
            y,
            &[
                ("bore", n(0.086)),
                ("stroke", n(0.086)),
                ("rod", n(0.145)),
                ("cr", n(9.0)),
                ("phase", n(*ph)),
                ("rpm", n(3000.0)),
                ("comb", ch("Spark ignition (spark plug / ECU)")),
                ("burn_dur", n(42.0)),
                ("octane", n(120.0)),
                ("friction", ch("Chen–Flynn (FMEP)")),
                ("ht", ch("Woschni")),
                ("T_wall", n(450.0)),
                ("p0", n(0.9e5)),
                ("T0", n(500.0)),
                ("iv_d", n(0.032)),
                ("iv_lift", n(0.009)),
                ("ev_d", n(0.028)),
                ("ev_lift", n(0.0085)),
                ("comp", ch("Fuel–air mixture")),
                ("fuel", txt(fuel)),
                ("phi", n(1.0)),
            ],
        );
        let plug = b.add("gas_spark_plug", &format!("SparkPlug{}", k + 1), 1240.0, y - 60.0, &[]);
        let pr = b.add(
            "gas_pipe",
            &format!("Primary{}", k + 1),
            1320.0,
            y,
            &[
                ("length", n(0.35)),
                ("d_a", n(0.032)),
                ("d_b", n(0.032)),
                ("dx", n(0.025)),
                ("p0", n(1.05e5)),
                ("T0", n(800.0)),
                ("comp", ch("Burned fuel–air mixture")),
                ("fuel", txt(fuel)),
                ("phi", n(1.0)),
            ],
        );
        b.con(plen, "b", run, "a");
        b.con(run, "b", cyl, "intake");
        b.con(inj, "node", run, "b");
        b.con(inj, "cyl", cyl, "inj");
        b.con(ecu, "injection", inj, "ecu");
        b.con(plug, "cyl", cyl, "spark");
        b.con(ecu, "ignition", plug, "ecu");
        b.con(cyl, "exhaust", pr, "a");
        prims.push(pr);
    }
    let burned = |t0: f64, p0: f64| {
        vec![
            ("p0", n(p0)),
            ("T0", n(t0)),
            ("comp", ch("Burned fuel–air mixture")),
            ("fuel", txt(fuel)),
            ("phi", n(1.0)),
        ]
    };
    let mut p = vec![("v", n(0.8e-3))];
    p.extend(burned(800.0, 1.1e5));
    let col = b.add("gas_volume", "TurbineInlet", 1480.0, 300.0, &p);
    for pr in &prims {
        b.con(*pr, "b", col, "a");
    }
    b.con(ecu, "lambda", col, "c");
    let tur = b.add(
        "gas_turbine",
        "Turbine",
        1640.0,
        300.0,
        &[
            ("area", Value::Param("a_turbine".into())),
            ("cd", n(1.0)),
            ("r_tip", n(0.032)),
            ("eta_max", n(0.78)),
            ("bsr_opt", n(0.7)),
            ("c_drag", n(1.7e-10)),
        ],
    );
    let wg = b.add("gas_orifice", "Wastegate", 1640.0, 160.0, &[("d", n(0.03)), ("cd", n(0.7)), ("open", fc(0.0))]);
    let mut p = vec![("v", n(1.0e-3))];
    p.extend(burned(700.0, 1.05e5));
    let outv = b.add("gas_volume", "TurbineOutlet", 1800.0, 300.0, &p);
    let mut p = vec![("length", n(0.8)), ("d_a", n(0.06)), ("d_b", n(0.06)), ("dx", n(0.05))];
    p.extend(burned(600.0, 1.05e5));
    let down = b.add("gas_pipe", "Downpipe", 1960.0, 300.0, &p);
    let atm = b.add("gas_ambient", "Atmosphere", 2100.0, 300.0, &[]);
    b.con(col, "b", tur, "in");
    b.con(col, "c", wg, "a");
    b.con(tur, "out", outv, "a");
    b.con(wg, "b", outv, "b");
    b.con(outv, "c", down, "a");
    b.con(down, "b", atm, "node");
    // recirculation (anti-surge) valve from the compressor outlet back to its inlet
    let rc = b.add("gas_orifice", "RecircValve", 440.0, 160.0, &[("d", n(0.025)), ("cd", n(0.7)), ("open", fc(0.0))]);
    b.con(rc, "a", ic, "c");
    b.con(rc, "b", filt, "b");
    // turbocharger rotor (bearing drag is the turbine's own c_drag attribute)
    let rot = b.add(
        "shaft",
        "TurboRotor",
        1000.0,
        600.0,
        &[("inertia", n(6e-5)), ("angle0", n(0.0)), ("speed0", n(65000.0 * std::f64::consts::PI / 30.0))],
    );
    b.con(comp, "shaft", rot, "shaft");
    b.con(tur, "shaft", rot, "shaft");
    // controllers
    b.add(
        "ctl_pid",
        "BoostPID",
        1400.0,
        100.0,
        &[
            ("meas", txt("Plenum | pressure (bar)")),
            ("sp", fc(1.7)),
            ("target", txt("Wastegate | open")),
            ("action", ch("Reverse (more output lowers the measurement)")),
            ("kp", n(4.0)),
            ("ki", n(6.0)),
            ("u_min", n(0.0)),
            ("u_max", n(1.0)),
        ],
    );
    b.add(
        "ctl_pid",
        "AntiSurgePID",
        440.0,
        60.0,
        &[
            ("meas", txt("Compressor | flow coefficient")),
            ("sp", fc(0.6)),
            ("target", txt("RecircValve | open")),
            ("action", ch("Direct (more output raises the measurement)")),
            ("kp", Value::Param("as_kp".into())),
            ("ki", Value::Param("as_ki".into())),
            ("u_min", n(0.0)),
            ("u_max", n(1.0)),
        ],
    );
    b.add("gas_setup", "GasSetup", 60.0, 800.0, &[("species_out", txt("O2, CO2, H2O"))]);
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 7.0;
    s.dt = 2e-5;
    s.out_dt = 2.5e-4;
    b.p.cases.cases = vec![
        Case { name: "Reference - boost control and anti-surge valve".into(), active: true },
        Case { name: "No anti-surge control - compressor surges at light load and tip-out".into(), active: true },
        Case { name: "Small turbine (2.9 cm²) - less lag".into(), active: true },
        Case { name: "Large turbine (5.0 cm²) - more lag".into(), active: true },
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "a_turbine".into(),
            unit: "m^2".into(),
            description: "turbine equivalent nozzle area".into(),
            values: vec![3.8e-4, 3.8e-4, 2.9e-4, 5.0e-4],
        },
        CaseParam {
            name: "as_kp".into(),
            unit: "-".into(),
            description: "anti-surge PID proportional gain (0: valve stays closed)".into(),
            values: vec![10.0, 0.0, 10.0, 10.0],
        },
        CaseParam {
            name: "as_ki".into(),
            unit: "-".into(),
            description: "anti-surge PID integral gain".into(),
            values: vec![20.0, 0.0, 20.0, 20.0],
        },
    ];
    b.p
}
