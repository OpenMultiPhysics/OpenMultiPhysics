use crate::prelude::*;

/// Electric A/C compressor: DC motor (circuit) → Chrono shaft → R-134a cycle → cabin cool-down.
pub fn build() -> Project {
    let mut b = B::new(
        "Electric AC compressor - DC motor, shaft and R-134a cycle cooling a cabin",
        "Vehicle air conditioning with an electrically driven compressor, coupling four physics: a circuit (48 V supply with a soft-start ramp and a step down to 36 V at 240 s for part load, a permanent-magnet DC motor with R_a = 40 mΩ, α_r = +0.0039 /K, L_a = 0.15 mH, k = 0.115 N·m/A whose stator reaction is mounted on CompressorMount via `housing` and whose armature copper loss flows via `heat` into MotorCase cooled to the 35 °C Ambient), Chrono (the shaft with the rotor and the compressor inertia, 2.5 g·m²), the R-134a cycle (24 cm³ scroll compressor driven by that shaft, η_is = 0.68; air-cooled condenser (UA = 350 W/K) with a liquid receiver at 35 °C ambient; thermostatic valve at 6 K superheat; evaporator with a 0.12 kg/s blower) and the lumped thermal network of the cabin (air and interior trim 60 kJ/K starting at a soaked 50 °C, 30 W/K through the body to the ambient, 500 W of solar load). The compressor loads the shaft with ṁ·(h_2s − h_1)/(η_is·ω), so the motor speed (and with it the refrigerant flow) settles where the motor torque k·i = k·(V − k·ω)/R_a(T) meets that load: a higher head pressure slows the motor down. The refrigerant loop is dynamic: it starts at rest with equal pressures (≈ 10.9 bar), pulls them apart in the first seconds, and the thermostatic valve then holds about 5 K of superheat (settling on the 6 K setpoint slowly, as the loop keeps drifting). At 48 V the motor settles near 3900 rpm (shaft torque ≈ 2.7 N·m), giving up to ≈ 3.7 kW of cooling, falling as the cabin cools, with the condenser (UA = 350 W/K, 0.6 kg/s of air) condensing near 54 °C; at 240 s the 36 V supply slows it to ≈ 2900 rpm (≈ 2.3 N·m), the capacity drops to ≈ 2.5 kW and the COP rises to ≈ 3.5 (evaporating near 5 °C, condensing near 48 °C: a smaller temperature lift). The mean COP over the run is ≈ 3.3. The cabin falls from 50 °C to ≈ 32 °C in 400 s. The condenser and evaporator pressure drops are about 20 and 15 kPa at full speed. Co-simulation step: the back-EMF damping of the motor (k²/R_a = 0.33 N·m·s, electromechanical time constant τ_em = J·R_a/k² = 2.5·10⁻³ kg·m² × 0.04 Ω / (0.115 N·m/A)² = 7.6 ms) is given to Chrono implicitly with the direct solver, so the 5 ms step is not limited by τ_em (the explicit limit dt < τ_em applies only to the iterative BB, APGD and PSOR solvers; 5 ms would be 0.66 τ_em there). Read the motor current, speed, and winding temperature, the shaft torque, the suction / discharge pressures, the evaporating temperature, the cooling capacity, the COP (per shaft power) and the cabin and evaporator outlet air temperatures. R-134a is kept as a well-documented fluid; new vehicle systems use low-GWP refrigerants such as R-1234yf or CO2.",
    );
    let t_amb = 308.15;
    // ------------------------------------------------------------------ circuit: supply and DC motor
    let supply = b.add("el_vsource", "Supply48V", 0.0, 120.0, &[("wave", ch("Function")), ("fn", f(FnSpec::Table { pts: vec![[0.0, 0.0], [2.0, 48.0], [240.0, 48.0], [242.0, 36.0], [400.0, 36.0]] }))]);
    let gnd = b.add("el_ground", "GND", 0.0, 300.0, &[]);
    let motor = b.add(
        "el_dc_motor",
        "Motor",
        200.0,
        120.0,
        &[
            ("preset", ch("Custom")),
            ("ra", n(0.04)),
            ("la", n(1.5e-4)),
            ("k", n(0.115)),
            ("alpha_r", n(0.0039)),
            ("T_ref", n(25.0)),
            ("housing_axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    let mount = b.add("ground", "CompressorMount", 400.0, 200.0, &[]);
    let mot_case = b.add("th_mass", "MotorCase", 200.0, 480.0, &[("c", n(2500.0)), ("T0", n(t_amb))]);
    let mot_cool = b.add("th_conduction", "MotorCooling", 400.0, 480.0, &[("mode", ch("Thermal conductance")), ("g", n(12.0))]);
    let am = b.add("el_ammeter", "MotorCurrent", 100.0, 40.0, &[]);
    b.con(supply, "p", am, "p");
    b.con(am, "n", motor, "p");
    b.con(motor, "n", gnd, "p");
    b.con(supply, "n", gnd, "p");
    b.con(motor, "housing", mount, "frame");
    b.con(motor, "heat", mot_case, "node");
    // ------------------------------------------------------------------ Chrono shaft
    let shaft = b.add("shaft", "CompressorShaft", 400.0, 120.0, &[("inertia", n(2.5e-3))]);
    b.con(motor, "shaft", shaft, "shaft");
    // ------------------------------------------------------------------ refrigerant loop
    let comp = b.add(
        "ref_compressor",
        "Compressor",
        400.0,
        360.0,
        &[
            ("fluid", ch("R-134a (HFC-134a)")),
            ("disp", n(24.0)),
            ("eta_is", n(0.68)),
            ("clearance", n(0.02)),
            ("drive", ch("Shaft (shaft interface)")),
            ("rpm_static", n(3500.0)),
        ],
    );
    b.con(comp, "shaft", shaft, "shaft");
    let cond = b.add("ref_condenser", "Condenser", 700.0, 240.0, &[("ua", n(350.0)), ("ua1", n(0.45)), ("vol", n(0.6)), ("flow", n(0.6)), ("cp", n(1006.0))]);
    let rec = b.add("ref_receiver", "ReceiverDrier", 1000.0, 240.0, &[]);
    let txv = b.add("ref_valve", "TXV", 1000.0, 480.0, &[("mode", ch("Thermostatic (superheat setpoint)")), ("superheat", n(6.0))]);
    let evap = b.add("ref_evaporator", "Evaporator", 700.0, 480.0, &[("ua", n(200.0)), ("ua1", n(0.4)), ("vol", n(0.5)), ("flow", n(0.12)), ("cp", n(1006.0))]);
    b.con(comp, "out", cond, "in");
    b.con(cond, "out", rec, "in");
    b.con(rec, "out", txv, "in");
    b.con(txv, "out", evap, "in");
    b.con(evap, "out", comp, "in");
    // ------------------------------------------------------------------ cabin
    let cabin = b.add("th_mass", "Cabin", 700.0, 720.0, &[("c", n(60e3)), ("T0", n(323.15))]);
    let ambient = b.add("th_temperature", "Ambient", 1000.0, 720.0, &[("T", f(FnSpec::Const { v: t_amb }))]);
    let body = b.add("th_conduction", "BodyShell", 850.0, 840.0, &[("mode", ch("Thermal conductance")), ("g", n(30.0))]);
    let sun = b.add("th_heat_source", "SolarLoad", 550.0, 840.0, &[("P", f(FnSpec::Const { v: 500.0 }))]);
    b.con(evap, "heat", cabin, "node");
    b.con(body, "a", cabin, "node");
    b.con(body, "b", ambient, "node");
    // condenser air enters at the ambient temperature node (single source for the 35 C ambient)
    b.con(cond, "heat", ambient, "node");
    b.con(sun, "node", cabin, "node");
    b.con(mot_cool, "a", mot_case, "node");
    b.con(mot_cool, "b", ambient, "node");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 400.0;
    // the back-EMF damping (k²/R_a, τ_em = J·R_a/k² = 7.6 ms) is implicit on the direct solver, so dt is not limited by τ_em
    s.dt = 5e-3;
    s.out_dt = 0.5;
    s.gravity = [0.0; 3];
    b.p
}
