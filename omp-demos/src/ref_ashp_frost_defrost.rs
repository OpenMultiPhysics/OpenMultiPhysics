#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Air-source heat pump at 1 °C and 90 % relative humidity: the outdoor coil frosts, the air flow falls, and an
/// electric defrost (compressor and fan off) clears it.
pub fn build() -> Project {
    let mut b = B::new(
        "Air-source heat pump - outdoor coil frosting and defrost",
        "R-134a heat pump heating a 100 kg water buffer (4.0e5 J/K, leaks 250 W/K to a 20 °C room) from outdoor air at 1 °C and 90 % relative humidity (dew point -0.6 °C, humidity ratio 3.65 g/kg). Compressor 30 cm³ at 2900 rpm, quasi-steady cycle with a 5 K superheat valve. The outdoor coil (UA = 300 W/K, 0.6 kg/s of air, 10 m² of fin surface, 2 mm fin gap) carries a Moist-Air Coil: its surface runs at about -5 °C, below the frost point, so it removes sensible and latent heat (the latent part is about 30 % of the load) and the moisture deposits as frost, which grows in thickness (Hayashi density about 175 kg/m³, Lee conductivity), adds a conductive resistance (UA falls) and closes the fin gap (air flow falls along the fan curve). The coil starts a defrost when the air flow has fallen to 75 % of the clean flow: a 3 kW electric heater (70 % of it melting frost) with the compressor and fan stopped, until the frost has melted. Measured with this model: 0.072 kg of frost after 300 s (about 0.9 kg/h at the start), the air flow ratio reaches the 0.75 limit at about 2190 s, the defrost cycle period is about 37 min, with 6 defrosts of about 90 s in 4 h; the frost peaks at 0.51 kg, 0.31 mm thick, just before each defrost; each defrost takes about 0.27 MJ of heater energy; the evaporating temperature falls by about 0.6 K and the heating capacity from 2760 W to about 2710 W (-1.8 %) before the defrost. Checks that hold exactly: mass balance of the moisture, 'moisture removed' = frost mass + 'condensate drained'; at every defrost the heater energy times 70 % equals the melted frost times (333.55 kJ/kg + c_ice·ΔT to 0 °C); the heat the refrigerant takes at the evaporator is the sensible heat the outdoor node gives up plus the latent heat of the condensing moisture. Look at FrostCoil | frost mass, air flow ratio, UA ratio, latent heat, defrosting, defrost heater energy, Evaporator | heat absorbed and Compressor | evaporating temperature, heating capacity, COP heating.",
    );
    // ---------------------------------------------------------------- refrigerant loop (row 1)
    let comp = b.add(
        "ref_compressor",
        "Compressor",
        0.0,
        0.0,
        &[
            ("fluid", ch("R-134a (HFC-134a)")),
            ("model", ch("Quasi-steady cycle")),
            ("disp", n(30.0)),
            ("eta_is", n(0.7)),
            ("eta_motor", n(0.9)),
            ("drive", ch("Speed over time")),
            ("rpm", f(FnSpec::Const { v: 2900.0 })),
            ("subcool", n(3.0)),
        ],
    );
    let cond = b.add("ref_condenser", "Condenser", 200.0, 0.0, &[("secondary", ch(omp_core::refrig::SECONDARY[1])), ("ua", n(600.0)), ("ua1", n(0.45)), ("vol", n(0.5))]);
    let txv = b.add("ref_valve", "TXV", 400.0, 0.0, &[("mode", ch("Thermostatic (superheat setpoint)")), ("superheat", n(5.0))]);
    let evap = b.add("ref_evaporator", "Evaporator", 600.0, 0.0, &[("ua", n(300.0)), ("ua1", n(0.4)), ("vol", n(1.0)), ("flow", n(0.6)), ("cp", n(1006.0))]);
    b.con(comp, "out", cond, "in");
    b.con(cond, "out", txv, "in");
    b.con(txv, "out", evap, "in");
    b.con(evap, "out", comp, "in");
    // ---------------------------------------------------------------- indoor side (row 2, below the condenser)
    let buffer = b.add("th_mass", "Buffer", 200.0, 220.0, &[("c", n(4.0e5)), ("T0", n(305.15))]);
    let load = b.add("th_conduction", "Load", 200.0, 340.0, &[("mode", ch("Thermal conductance")), ("g", n(250.0))]);
    let room = b.add("th_temperature", "Room", 200.0, 460.0, &[("T", f(FnSpec::Const { v: 293.15 }))]);
    b.con(cond, "heat", buffer, "node");
    b.con(buffer, "node", load, "a");
    b.con(load, "b", room, "node");
    // ---------------------------------------------------------------- outdoor air and the moist-air coil (above the evaporator)
    let outdoor = b.add("th_temperature", "Outdoor", 600.0, -240.0, &[("T", f(FnSpec::Const { v: 274.15 }))]);
    let coil = b.add(
        "th_moist_coil",
        "FrostCoil",
        800.0,
        -240.0,
        &[
            ("rh", f(FnSpec::Const { v: 0.9 })),
            ("area", n(10.0)),
            ("gap", n(2.0)),
            ("defrost", ch(omp_core::thermal_net::DEFROST[2])),
            ("flow_min", n(0.75)),
            ("p_heater", n(3000.0)),
            ("eta_heater", n(0.7)),
            ("t_max", n(600.0)),
        ],
    );
    b.con(evap, "heat", outdoor, "node");
    b.con(coil, "air", outdoor, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 4.0 * 3600.0;
    s.dt = 10.0;
    s.out_dt = 30.0;
    s.gravity = [0.0; 3];
    b.p
}
