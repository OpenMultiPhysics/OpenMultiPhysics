#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// EV battery module (12s4p of 5 A·h 21700 cells) under a repeated urban/highway drive-cycle current, with a
/// liquid cold plate, a coolant loop and a radiator; a PID controller sets the pump speed from the module temperature.
pub fn build() -> Project {
    let mut b = B::new(
        "EV battery module - drive-cycle heating and PID-controlled liquid cooling",
        "Electric-vehicle battery thermal management. A module of 48 cylindrical 21700 cells (12s4p, 5 A·h each: 20 A·h, ≈ 44 V) is an equivalent-circuit battery (generic NMC OCV table, R0 = 18 mΩ and two RC pairs, τ1 = 30 s and τ2 = 320 s, per cell) driven by a drive-cycle current: a 150 s pattern of accelerations (up to 99 A), cruising and regenerative braking (down to −44 A) repeated 12 times. Its heat (I²·R0 plus the RC dissipation) warms the module mass (48 × 70 g × 1000 J/(kg·K) = 3.36 kJ/K), which a liquid cold plate (0.02 K/W) cools into a water–glycol loop: plate coolant → return hose → radiator coolant → pump (10 L/min at full speed, 15 W of pump heat) → plate. The radiator rejects heat to 30 °C air (h·A = 200 W/K). A PID controller (reverse action, K_p = 0.3 /K, K_i = 0.003 /(K·s)) sets the pump speed between 10 % and 100 % to hold the module at 35 °C. Temperature feedback: the module temperature of ModuleMass (a thermal node: T0 and the temperature channel are in kelvin, 25 °C = 298.15 K) is passed back to the cells, whose resistances R0, R1 and R2 follow R(T) = R(25 °C)·(1 + α·(T − 25 °C)) with α = −1.5 %/K, and the entropic heat −I·T·dU/dT with dU/dT = −0.1 mV/K per cell is added (the heat interface is wired, so the module has no internal heat capacity: the 3.36 kJ/K of ModuleMass is the only one). With R0 = 54 mΩ, R1 = 36 mΩ and R2 = 24 mΩ per module at 25 °C (R·n_s/n_p), the DC resistance falls from 114 mΩ at 25 °C to 97 mΩ at 35 °C (factor 0.85): at the 99 A peak the resistive drop shrinks from 11.3 V to 9.6 V, and the heat I²·R0 shrinks by the same 15 %, so the module heats and cools itself less than with a constant resistance (≈ 156 W average and 589 W peak without feedback, ≈ 146 W with it; the entropic term adds ≈ n_s·I_mean·T·0.1 mV/K ≈ 9 W for the mean discharge current of 25 A). Check by energy balance over the run: the heat generation of the module (Module | heat generation, time integral) plus the 15 W of pump heat equals the stored heat C·ΔT (C = 3360 + 0.5·3300 + 1·3300 = 8310 J/K for module, plate coolant and radiator coolant, for a few kelvin rise) plus the heat rejected by the radiator ∫ h·A·(T_RadiatorCoolant − 303.15 K) dt (h·A = 200 W/K), i.e. about 85–90 % of the generated heat leaves through the radiator in the 30 min. Expected: SOC 90 % → ≈ 27 %, ≈ 12.6 A·h and 0.50 kW·h delivered; the module warms from 25 °C, overshoots by about 1 K and is then held near 35 °C by the pump (≈ 3 L/min), and the terminal voltage is a few tenths of a volt higher than without feedback once the module is warm. Look at Module | state of charge, terminal voltage and heat generation, ModuleMass | temperature (K), PumpController | output and Pump | flow rate.",
    );
    // drive-cycle current of the module (discharge positive): accelerations, cruising, regenerative braking, repeated
    let pattern: [[f64; 2]; 17] = [
        [0.0, 0.0], [3.0, 120.0], [20.0, 120.0], [25.0, 40.0], [55.0, 40.0], [58.0, -60.0], [70.0, -60.0], [73.0, 0.0], [80.0, 0.0],
        [83.0, 180.0], [95.0, 180.0], [100.0, 60.0], [130.0, 60.0], [133.0, -80.0], [143.0, -80.0], [146.0, 0.0], [150.0, 0.0],
    ];
    let mut pts = vec![];
    for k in 0..12 {
        for p in pattern.iter().skip(if k == 0 { 0 } else { 1 }) {
            pts.push([p[0] + 150.0 * k as f64, 0.55 * p[1]]);
        }
    }
    let drive = b.add("el_isource", "DriveCycle", 0.0, 0.0, &[("wave", ch("Function")), ("fn", f(FnSpec::Table { pts }))]);
    let module = b.add(
        "el_battery",
        "Module",
        150.0,
        0.0,
        &[
            ("capacity", n(5.0)),
            ("r0", n(0.018)),
            ("r1", n(0.012)),
            ("c1", n(2500.0)),
            ("r2", n(0.008)),
            ("c2", n(40000.0)),
            ("ns", n(12.0)),
            ("np", n(4.0)),
            ("soc0", n(90.0)),
            // the cell resistances follow the module temperature of the wired ModuleMass: R(T) = R(25 °C)·(1 + α·(T − 25 °C)),
            // α = −1.5 %/K (cold cells are stiffer); the wired ModuleMass is the only heat capacity
            ("alpha_r", n(-0.015)),
            ("T_ref", n(25.0)),
            // reversible (entropic) heat of NMC / graphite cells, ≈ −0.1 mV/K per cell
            ("dudt", n(-0.1)),
        ],
    );
    let gnd = b.add("el_ground", "GND", 75.0, 120.0, &[]);
    b.con(drive, "n", module, "p");
    b.con(drive, "p", gnd, "p");
    b.con(module, "n", gnd, "p");
    // thermal: 48 cells × 70 g × 1000 J/(kg·K); cold plate with thermal pad; water–glycol loop and radiator
    let t0 = 298.15;
    let cells = b.add("th_mass", "ModuleMass", 300.0, 0.0, &[("c", n(48.0 * 0.07 * 1000.0)), ("T0", n(t0))]);
    let plate = b.add("th_conduction", "ColdPlate", 450.0, 0.0, &[("r", n(0.02))]);
    let plate_cool = b.add("th_mass", "PlateCoolant", 600.0, 0.0, &[("mode", ch("Mass × specific heat")), ("m", n(0.5)), ("cp", n(3300.0)), ("T0", n(t0))]);
    let pump = b.add("th_flow", "Pump", 600.0, 120.0, &[("q", n(10.0)), ("rho", n(1070.0)), ("cp", n(3300.0)), ("p_heat", n(15.0))]);
    let ret = b.add("th_flow", "ReturnHose", 750.0, -120.0, &[("same_as", Value::Text("Pump".into())), ("rho", n(1070.0)), ("cp", n(3300.0))]);
    let rad_cool = b.add("th_mass", "RadiatorCoolant", 750.0, 0.0, &[("mode", ch("Mass × specific heat")), ("m", n(1.0)), ("cp", n(3300.0)), ("T0", n(t0))]);
    let rad = b.add("th_convection", "Radiator", 900.0, 0.0, &[("h", n(50.0)), ("area", n(4.0)), ("Tf", f(FnSpec::Const { v: 303.15 }))]);
    b.con(module, "heat", cells, "node");
    b.con(plate, "a", cells, "node");
    b.con(plate, "b", plate_cool, "node");
    b.con(pump, "in", rad_cool, "node");
    b.con(pump, "out", plate_cool, "node");
    b.con(ret, "in", plate_cool, "node");
    b.con(ret, "out", rad_cool, "node");
    b.con(rad, "surface", rad_cool, "node");
    b.add(
        "ctl_pid",
        "PumpController",
        450.0,
        120.0,
        &[
            ("meas", Value::Text("ModuleMass | temperature".into())),
            ("sp", f(FnSpec::Const { v: 308.15 })),
            ("target", Value::Text("Pump | speed".into())),
            ("action", ch(omp_core::control::ACTIONS[1])),
            ("kp", n(0.3)),
            ("ki", n(0.003)),
            ("u_min", n(0.1)),
            ("u_max", n(1.0)),
        ],
    );
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1800.0;
    s.dt = 0.1;
    s.out_dt = 2.0;
    b.p
}
