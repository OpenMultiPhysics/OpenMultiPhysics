#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};

/// R-290 (propane) variable-speed monobloc air-to-water heat pump with an AHRI 540 10-coefficient
/// compressor map, tube-and-fin evaporator geometry (for charge minimization), moist-air frost growth
/// and demand defrost (`th_moist_coil`), brazed plate condenser coupled to a full hydronic water
/// floor-heating loop (`hyd_tank`, `hyd_pump`, `hyd_cold_plate`, `hyd_junction`), electronic expansion
/// valve (EEV), PID speed control, and a 4-point outdoor temperature sweep (`T_out`) for EN 14825 SCOP
/// and R-290 leak-to-LFL safety screening.
///
/// Analytic / reference checks:
/// - R-290 properties come from the multiparameter Helmholtz EOS (Lemmon et al. 2009).
/// - AHRI 540 polynomial coefficients represent a 35 cm³ R-290 scroll compressor at 3600 rpm, 11.1 K
///   superheat: at (0 °C evap, 40 °C cond) -> mdot = 17.9 g/s, P_shaft = 1212 W, heating ~6.3 kW, COP_h ~ 5.2.
/// - Evaporator tube-and-fin geometry (4 circuits × 6 m × 5 mm ID + 0.15 L headers -> 0.62 L) plus
///   compact brazed-plate condenser (0.35 L) keeps total R-290 charge near ~0.35–0.45 kg; check against
///   LFL (0.038 kg/m³) with `omp_core::refrig::safety::screen_leak_scenario`.
/// - Hydronic indoor water loop (150 L `HydronicBuffer`, `CirculatorPump`, `CondWaterSide` and
///   `FloorHeatingEmitter`) transfers condenser heat into `BuildingMass` against a 220 W/K envelope
///   loss to `OutdoorAir` (`T_out`), conserving water mass and thermal energy.
/// - Four cases sweep outdoor air `T_out` = -7, +2, +7, +12 °C (EN 14825 rating temperatures) ready for
///   `omp_core::refrig::scop::compute_scop` and `omp-cli attest --check en14825`.
pub fn build() -> Project {
    let mut b = B::new(
        "R-290 monobloc heat pump - AHRI 540 map, EEV, frosting defrost and EN 14825 SCOP sweep",
        "Variable-speed residential R-290 (propane, GWP = 3, A3) monobloc air-to-water heat pump \
coupled to a closed hydronic water floor-heating loop and swept across four EN 14825 outdoor rating \
temperatures [T_out] = -7, +2, +7, +12 °C. \
Compressor: AHRI 540 ten-coefficient bicubic map calibrated for a 35 cm³ R-290 compressor at \
3600 rpm and 11.1 K superheat, modulated between 1500 and 4800 rpm by SupplyPID to hold the 150 L \
HydronicBuffer (Water, hyd_tank) at 35 °C (308.15 K). \
Condenser & hydronic loop: compact brazed-plate exchanger (UA = 1200 W/K, internal volume 0.35 L) \
transfers heat through CondWall into CondWaterSide, circulated by CirculatorPump (hyd_pump) to \
FloorHeatingEmitter (hyd_cold_plate) warming BuildingMass against a 220 W/K building conductance. \
Expansion: Electronic expansion valve (EEV, 500 steps, 5 K superheat). \
Evaporator: small-bore 5 mm tube-and-fin outdoor coil (4 circuits × 6 m, 0.62 L total volume) with \
FrostCoil (th_moist_coil, 85 % RH, Hayashi frost density, Lee conductivity, demand defrost at 78 % \
airflow ratio). Checks: (1) compressor map at (0 °C, 40 °C) yields 17.9 g/s and 1212 W shaft power \
(COP_h ~ 5.2 before motor efficiency); (2) at +2 °C / 85 % RH the outdoor coil accumulates frost \
and triggers demand defrost; (3) the 4-point COP and capacity sweep integrates directly into \
EN 14825 SCOP (typically 3.8–4.4 in Average climate) and R-290 0D leak-to-LFL screening (LFL = 0.038 kg/m³).",
    );

    // R-290 35 cm³ @ 3600 rpm, 11.1 K superheat AHRI 540 SI coefficients (°C -> kg/s, W)
    let r290_mdot = "1.950000e-02, 6.100000e-04, -4.000000e-05, 7.500000e-06, -1.200000e-06, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00";
    let r290_pow = "2.200000e+02, -1.800000e+01, 2.400000e+01, -3.000000e-01, 7.200000e-01, 2.000000e-02, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00";

    // ------------------------------------------------------------------ R-290 refrigerant loop
    let comp = b.add(
        "ref_compressor",
        "Compressor",
        100.0,
        360.0,
        &[
            ("fluid", ch("R-290 (propane)")),
            ("model", ch("Quasi-steady cycle")),
            ("perf", ch(omp_core::refrig::PERF[1])),
            ("ahri_units", ch(omp_core::refrig::AHRI_UNITS[0])),
            ("ahri_m", txt(r290_mdot)),
            ("ahri_p", txt(r290_pow)),
            ("ahri_rpm", n(3600.0)),
            ("ahri_sh", n(11.1)),
            ("ahri_corr", yes()),
            ("ahri_scale", n(1.0)),
            ("disp", n(35.0)),
            ("eta_is", n(0.70)),
            ("eta_motor", n(0.90)),
            ("closure", ch("Condenser subcooling")),
            ("subcool", n(4.0)),
            ("drive", ch("Speed over time")),
            ("rpm", fc(3200.0)),
        ],
    );
    let cond = b.add(
        "ref_condenser",
        "BrazedPlateCond",
        380.0,
        260.0,
        &[
            ("secondary", ch(omp_core::refrig::SECONDARY[1])),
            ("ua", n(1200.0)),
            ("ua1", n(0.45)),
            ("vol", n(0.35)),
        ],
    );
    let eev = b.add(
        "ref_valve",
        "EEV",
        660.0,
        360.0,
        &[
            ("mode", ch(omp_core::refrig::VALVES[3])),
            ("sh_set", fc(5.0)),
            ("cda_max", n(0.8)),
            ("steps", n(500.0)),
            ("step_rate", n(60.0)),
        ],
    );
    let evap = b.add(
        "ref_evaporator",
        "OutdoorCoil",
        380.0,
        480.0,
        &[
            ("ua", n(650.0)),
            ("ua1", n(0.40)),
            ("flow", n(0.90)),
            ("cp", n(1006.0)),
            ("geometry", ch(omp_core::refrig::GEOMETRY[1])),
            ("circuits", i(4)),
            ("tube_len", n(6.0)),
            ("tube_id", n(5.0)),
            ("bends", n(8.0)),
            ("bend_k", n(0.9)),
            ("header_vol", n(0.15)),
        ],
    );

    b.con(comp, "out", cond, "in");
    b.con(cond, "out", eev, "in");
    b.con(eev, "out", evap, "in");
    b.con(evap, "out", comp, "in");

    // ------------------------------------------------------------------ Hydronic indoor water floor-heating loop & building load
    let cond_wall = b.add("th_mass", "CondWall", 380.0, 140.0, &[("c", n(8000.0)), ("T0", n(308.15))]);
    let hyd_tank = b.add(
        "hyd_tank",
        "HydronicBuffer",
        100.0,
        20.0,
        &[("fluid", ch("Water")), ("T0", n(308.15)), ("v_tank", n(150.0)), ("p", n(1.5))],
    );
    let circ_pump = b.add(
        "hyd_pump",
        "CirculatorPump",
        240.0,
        20.0,
        &[
            ("speed", fc(2400.0)),
            ("h0", n(6.0)),
            ("q_max", n(45.0)),
            ("q_bep", n(22.0)),
            ("eta_peak", n(0.65)),
            ("eta_motor", n(0.88)),
        ],
    );
    let cond_water = b.add(
        "hyd_cold_plate",
        "CondWaterSide",
        420.0,
        20.0,
        &[
            ("mode", ch("Bench (rated conductance)")),
            ("ua", n(1800.0)),
            ("q_rated", n(20.0)),
            ("dp_rated", n(12.0)),
            ("vol", n(1200.0)),
            ("T0", n(308.15)),
        ],
    );
    let floor_hx = b.add(
        "hyd_cold_plate",
        "FloorHeatingEmitter",
        640.0,
        20.0,
        &[
            ("mode", ch("Bench (rated conductance)")),
            ("ua", n(1400.0)),
            ("q_rated", n(20.0)),
            ("dp_rated", n(18.0)),
            ("vol", n(8000.0)),
            ("T0", n(306.15)),
        ],
    );
    let hyd_ret = b.add("hyd_junction", "HydronicReturn", 840.0, 20.0, &[("vol", n(1.0)), ("T0", n(305.15))]);

    let bldg_mass = b.add("th_mass", "BuildingMass", 640.0, -120.0, &[("c", n(4.5e6)), ("T0", n(294.15))]);
    let bldg_loss = b.add("th_conduction", "BuildingLoad", 860.0, -120.0, &[("mode", ch("Thermal conductance")), ("g", n(220.0))]);
    let outdoor = b.add("th_temperature", "OutdoorAir", 640.0, 620.0, &[("T", Value::Param("T_out".into()))]);

    b.con(hyd_tank, "node", circ_pump, "in");
    b.con(circ_pump, "out", cond_water, "in");
    b.con(cond_water, "out", floor_hx, "in");
    b.con(floor_hx, "out", hyd_ret, "node");
    b.con(hyd_ret, "node", hyd_tank, "node");

    b.con(cond, "heat", cond_wall, "node");
    b.con(cond_water, "heat", cond_wall, "node");
    b.con(floor_hx, "heat", bldg_mass, "node");
    b.con(bldg_mass, "node", bldg_loss, "a");
    b.con(bldg_loss, "b", outdoor, "node");

    // ------------------------------------------------------------------ moist-air frost / defrost coil
    let frost = b.add(
        "th_moist_coil",
        "FrostCoil",
        380.0,
        620.0,
        &[
            ("rh", fc(0.85)),
            ("area", n(18.0)),
            ("gap", n(2.2)),
            ("defrost", ch(omp_core::thermal_net::DEFROST[2])),
            ("flow_min", n(0.78)),
            ("p_heater", n(2800.0)),
            ("eta_heater", n(0.70)),
            ("t_max", n(480.0)),
        ],
    );
    b.con(evap, "heat", outdoor, "node");
    b.con(frost, "air", outdoor, "node");

    // ------------------------------------------------------------------ variable-speed PID controller
    b.add(
        "ctl_pid",
        "SupplyPID",
        100.0,
        -120.0,
        &[
            ("meas", txt("HydronicBuffer | temperature")),
            ("sp", fc(308.15)),
            ("target", txt("Compressor | rpm")),
            ("action", ch(omp_core::control::ACTIONS[0])),
            ("kp", n(400.0)),
            ("ki", n(1.5)),
            ("u_min", n(1500.0)),
            ("u_max", n(4800.0)),
        ],
    );

    // EN 14825 rating points: -7 °C, +2 °C, +7 °C, +12 °C
    let temps_c = [-7.0, 2.0, 7.0, 12.0];
    b.p.cases.cases = temps_c
        .iter()
        .map(|tc| Case { name: format!("T_out = {tc:+.0} C"), active: true })
        .collect();
    b.p.cases.params = vec![CaseParam {
        name: "T_out".into(),
        unit: "K".into(),
        description: "outdoor dry-bulb temperature (EN 14825 rating point)".into(),
        values: temps_c.iter().map(|tc| tc + 273.15).collect(),
    }];

    b.note(100.0, -200.0, "R-290 Monobloc Heat Pump (AHRI 540 + EEV + FrostCoil) Coupled to Hydronic Floor-Heating Loop");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 7200.0;
    s.dt = 10.0;
    s.out_dt = 60.0;
    s.gravity = [0.0; 3];
    b.p
}
