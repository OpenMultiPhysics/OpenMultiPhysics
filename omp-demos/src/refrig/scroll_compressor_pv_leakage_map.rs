//! Variable-speed inverter-driven scroll compressor cycle with EEV superheat control and bearing L10 life.
use crate::prelude::*;

/// Full coupled electro-mechanical-refrigeration-reliability model of a `32 cm^3/rev` variable-speed
/// R-134a scroll compressor driven by a 540 V DC-link inverter-fed 4-pole PMSM under Field-Oriented
/// Control (FOC), an electronic expansion valve (EEV) holding 5 K evaporator superheat, a chilled-water
/// thermal load, and an ISO 281 bearing L10 monitor on the orbiting-scroll eccentric roller bearing.
///
/// Cases map compressor performance across three shaft speeds (`1800 / 3600 / 5400 RPM`):
/// - Electrical drive: 4-pole PMSM (`p = 2`, `psi_f = 0.20 Wb`, `K_T = 0.60 N*m/A`, `R_s = 0.45 Ohm`,
///   `L_d = 4.5 mH`, `L_q = 6.0 mH`); at 5400 RPM (`omega_e = 1131 rad/s`), peak phase back-EMF is
///   `226 V < 296 V` SVPWM linear limit on the 540 V bus.
/// - Refrigeration cycle: `32 cm^3` scroll (`eta_is = 0.68`, `c = 0.02`), dynamic storage + pressure drops,
///   EEV (`Cd*A_max = 2.5 mm^2`, equal-percentage, 5 K superheat setpoint). Mass flow scales roughly
///   linearly with speed (`~13 -> 27 -> 40 g/s`), cooling capacity rises with speed while temperature
///   lift widens and COP peaks at part-load 1800 RPM (`COP ~ 4.5 -> 3.3 -> 2.6`).
/// - Orbiting-scroll eccentric bearing (`e_orbit = 4.5 mm`, `C_dyn = 18.5 kN`, roller `p = 10/3`):
///   radial gas load `F_r = T_shaft / e_orbit + 150 N`, i.e. the tangential gas force of the crank pin
///   (`T = F e`, from the `ScrollCompressor | torque` channel scaled by `1 / e_orbit`) plus an assumed
///   constant 150 N axial-compliance / preload term (not derived); higher pressure-ratio torque and
///   speed at 5400 RPM reduce L10h substantially relative to 1800 RPM.
/// - Scope: the compressor is the volumetric + isentropic-efficiency model (`disp`, `eta_is`, clearance
///   `c`); internal leakage is lumped into those and there is no p-V diagram or leakage-flow output.
pub fn build() -> Project {
    let mut b = B::new(
        "Variable-speed scroll compressor - PMSM FOC drive, R-134a EEV loop and bearing L10",
        "Four-domain variable-speed R-134a scroll compressor map coupling (1) a 540 V DC bus, averaged \
three-phase inverter, Field-Oriented Controller (MTPA + field weakening), and 4-pole salient PMSM \
(p = 2, psi_f = 0.20 Wb, K_T = 0.60 N*m/A, R_s = 0.45 Ohm, L_d = 4.5 mH, L_q = 6.0 mH), (2) a mechanical \
drive shaft (J = 0.015 kg*m^2), (3) a dynamic 32 cm^3/rev R-134a vapor-compression loop (scroll compressor \
eta_is = 0.68, c = 0.02; 35 C air-cooled condenser UA = 550 W/K; liquid receiver; stepper-motor electronic \
expansion valve EEV holding 5 K superheat with Cd*A_max = 2.5 mm^2; water-chiller evaporator UA = 420 W/K \
cooling a 60 kJ/K fluid mass under 3.0 kW load), and (4) an ISO 281 rolling-bearing life monitor tracking \
the orbiting-scroll eccentric needle bearing (e_orbit = 4.5 mm, C_dyn = 18.5 kN, p = 10/3). Cases sweep \
shaft speed across 1800, 3600, and 5400 RPM. Analytic checks: at 5400 RPM peak phase back-EMF is \
p*omega*psi_f = 226.2 V < 296.2 V SVPWM limit; refrigerant mass flow scales near-linearly with RPM \
(~13 to ~40 g/s), COP is highest at part-load 1800 RPM (smallest condenser-evaporator lift) and falls \
toward 5400 RPM, and orbiting-scroll bearing L10h scales as (C_dyn / F_r)^(10/3) / n. Inspect shaft \
speed/torque, motor dq currents, suction/discharge pressures, superheat/subcooling, COP, and bearing L10h. \
Scope: bearing radial load F_r = T_shaft/e_orbit + 150 N (the T/e crank-pin gas force from the shaft torque channel plus an \
assumed constant 150 N preload); the compressor is a volumetric + isentropic-efficiency model, so internal leakage is \
lumped into eta_is and clearance and there is no p-V diagram or leakage output channel.",
    );

    // ------------------------------------------------------------------ electrical drive (top lane)
    let vdc = b.add("el_vsource", "DcBus540V", 60.0, 120.0, &[("dc", n(540.0))]);
    let gnd = b.add("el_ground", "GND", 60.0, 240.0, &[]);
    let inv = b.add(
        "el_inverter3",
        "DriveInverter",
        220.0,
        120.0,
        &[("fsw", n(2000.0)), ("vdc_nom", n(540.0))],
    );
    let foc = b.add(
        "el_foc",
        "SpeedFOC",
        310.0,
        20.0,
        &[
            ("mode", ch("Speed")),
            ("ref", Value::Param("speed_rpm".into())),
            ("alpha_c", n(150.0)),
            ("alpha_s", n(12.0)),
            ("j_est", n(0.015)),
            ("i_max", n(25.0)),
            ("mtpa", Value::Bool(true)),
            ("fw", Value::Bool(true)),
        ],
    );
    let mot = b.add(
        "el_pmsm",
        "ScrollMotor",
        400.0,
        120.0,
        &[
            ("preset", ch("Custom")),
            ("pp", i(2)),
            ("rs", n(0.45)),
            ("ld", n(4.5e-3)),
            ("lq", n(6.0e-3)),
            ("psif", n(0.20)),
        ],
    );
    let shaft = b.add(
        "shaft",
        "ScrollShaft",
        560.0,
        120.0,
        &[("inertia", n(0.015)), ("speed0", Value::Param("omega0".into()))],
    );

    b.con(vdc, "p", inv, "dcp");
    b.con(vdc, "n", gnd, "p");
    b.con(inv, "dcn", gnd, "p");
    b.con(inv, "a", mot, "a");
    b.con(inv, "b", mot, "b");
    b.con(inv, "c", mot, "c");
    b.con(foc, "meas", mot, "sense");
    b.con(foc, "cmd", inv, "cmd");
    b.con(mot, "shaft", shaft, "shaft");

    // ------------------------------------------------------------------ R-134a vapor-compression loop (middle)
    let comp = b.add(
        "ref_compressor",
        "ScrollCompressor",
        560.0,
        300.0,
        &[
            ("fluid", ch("R-134a (HFC-134a)")),
            ("model", ch("Dynamic (storage and pressure drops)")),
            ("start", ch("Running (steady cycle at t = 0)")),
            ("disp", n(32.0)),
            ("eta_is", n(0.68)),
            ("clearance", n(0.02)),
            ("drive", ch("Shaft (shaft interface)")),
            ("rpm_static", Value::Param("speed_rpm".into())),
        ],
    );
    b.con(comp, "shaft", shaft, "shaft");

    let cond = b.add(
        "ref_condenser",
        "Condenser",
        780.0,
        240.0,
        &[
            ("ua", n(550.0)),
            ("ua1", n(0.45)),
            ("vol", n(0.8)),
            ("flow", n(0.8)),
            ("cp", n(1006.0)),
        ],
    );
    let rec = b.add(
        "ref_receiver",
        "Receiver",
        980.0,
        240.0,
        &[("vol", n(1.0)), ("fill", n(0.35))],
    );
    let eev = b.add(
        "ref_valve",
        "EEV",
        980.0,
        420.0,
        &[
            ("mode", ch("Electronic (stepper motor, superheat controller)")),
            ("sh_set", f(FnSpec::Const { v: 5.0 })),
            ("cda_max", n(2.5)),
            ("steps", n(500.0)),
            ("step_rate", n(100.0)),
            ("charact", ch("Equal percentage")),
            ("rangeability", n(30.0)),
            ("tau_s", n(4.0)),
            ("kp", n(0.04)),
            ("ti", n(30.0)),
        ],
    );
    let evap = b.add(
        "ref_evaporator",
        "Evaporator",
        780.0,
        420.0,
        &[
            ("ua", n(420.0)),
            ("ua1", n(0.40)),
            ("vol", n(0.7)),
            ("flow", n(0.35)),
            ("cp", n(4184.0)),
        ],
    );

    b.con(comp, "out", cond, "in");
    b.con(cond, "out", rec, "in");
    b.con(rec, "out", eev, "in");
    b.con(eev, "out", evap, "in");
    b.con(evap, "out", comp, "in");

    // ------------------------------------------------------------------ thermal boundary & chiller load
    let ambient = b.add("th_temperature", "Ambient35C", 780.0, 100.0, &[("T", fc(308.15))]);
    let chiller = b.add("th_mass", "ChillerFluid", 780.0, 560.0, &[("c", n(6.0e4)), ("T0", n(288.15))]);
    let heat_in = b.add("th_heat_source", "ThermalLoad", 980.0, 560.0, &[("P", fc(3000.0))]);
    b.con(cond, "heat", ambient, "node");
    b.con(evap, "heat", chiller, "node");
    b.con(heat_in, "node", chiller, "node");

    // ------------------------------------------------------------------ orbiting-scroll bearing L10 monitor
    // F_r = T_shaft / e_orbit (tangential gas force on the crank pin) + 150 N assumed constant preload
    let e_orbit = 0.0045;
    b.add(
        "ctl_life_bearing",
        "OrbitingScrollBearing",
        320.0,
        420.0,
        &[
            ("meas", txt("ScrollCompressor | torque")),
            ("scale", n(1.0 / e_orbit)),
            ("offset", n(150.0)),
            ("speed_meas", txt("ScrollCompressor | speed")),
            ("speed_scale", n(1.0)),
            ("t_skip", n(1.0)),
            ("type", ch("Roller (cylindrical, tapered, spherical)")),
            ("c_dyn", n(18_500.0)),
            ("life_mod", ch("Modified L10m (a1 · a_life)")),
            ("reliability", n(90.0)),
            ("a_life", n(1.0)),
        ],
    );

    b.note(
        480.0,
        560.0,
        "PMSM+FOC -> 32 cm^3 R-134a scroll + EEV (5 K SH) + L10 monitor across 1800 / 3600 / 5400 RPM.",
    );

    let rpm_to_rad = std::f64::consts::PI / 30.0;
    b.p.cases.cases = vec![
        Case {
            name: "1800 RPM (part-load high COP)".into(),
            active: true,
        },
        Case {
            name: "3600 RPM (rated design speed)".into(),
            active: true,
        },
        Case {
            name: "5400 RPM (high-capacity speed)".into(),
            active: true,
        },
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "speed_rpm".into(),
            unit: "".into(),
            description: "FOC compressor shaft speed setpoint [rpm]".into(),
            values: vec![1800.0, 3600.0, 5400.0],
        },
        CaseParam {
            name: "omega0".into(),
            unit: "rad/s".into(),
            description: "initial shaft angular speed matching operating point".into(),
            values: vec![1800.0 * rpm_to_rad, 3600.0 * rpm_to_rad, 5400.0 * rpm_to_rad],
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 15.0;
    s.dt = 0.01;
    s.out_dt = 0.1;
    s.gravity = [0.0; 3];
    b.p
}
