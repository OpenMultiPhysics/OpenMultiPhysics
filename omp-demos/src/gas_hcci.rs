#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// HCCI engine: lean premixed charge auto-ignites by compression, GRI-Mech 3.0 kinetics (Cantera) in the cylinder.
pub fn build() -> Project {
    let mut b = B::new(
        "HCCI engine with detailed Cantera chemistry",
        "Homogeneous-charge compression-ignition engine (0.5 L, 86 × 86 mm, compression ratio 18, 1500 rpm): a lean (φ = 0.35) premixed propane–air charge from a 450 K intake with intake and exhaust valves open to the ambient is compressed until it auto-ignites near TDC. There is no spark and no combustion model: the chemistry of the whole cylinder charge is integrated with the GRI-Mech 3.0 mechanism of Cantera (needs scripts/build_cantera.sh), at constant volume in every step. The crank is not connected: the engine turns at the 'rpm' of the cylinder. The charge ignites about 1° after TDC with an explosive pressure rise (peak ≈ 80 bar); a few degrees less compression or a colder intake and it misfires. Watch the pressure, the temperature, the heat release rate and the species; the cycle metrics give IMEP, peak pressure and the combustion phasing CA50.",
    );
    let air = b.add("gas_ambient", "IntakeAir", 80.0, 120.0, &[("T", f(FnSpec::Const { v: 450.0 })), ("comp", ch("Fuel–air mixture")), ("fuel", Value::Text("C3H8".into())), ("phi", n(0.35))]);
    let cyl = b.add(
        "gas_cylinder",
        "Cylinder",
        300.0,
        200.0,
        &[
            ("bore", n(0.086)),
            ("stroke", n(0.086)),
            ("rod", n(0.145)),
            ("cr", n(18.0)),
            ("rpm", n(1500.0)),
            ("phase", n(-360.0)),
            ("comb", ch("Detailed kinetics (Cantera)")),
            ("ht", ch("Woschni")),
            ("T_wall", n(450.0)),
            ("p0", n(1.0e5)),
            ("T0", n(600.0)),
            ("comp", ch("Fuel–air mixture")),
            ("fuel", Value::Text("C3H8".into())),
            ("phi", n(0.35)),
        ],
    );
    let exh = b.add("gas_ambient", "ExhaustOut", 500.0, 200.0, &[]);
    b.con(air, "node", cyl, "intake");
    b.con(cyl, "exhaust", exh, "node");
    b.add("gas_setup", "GasSetup", 300.0, 380.0, &[("mech", ch("gri30.yaml (natural gas, propane, hydrogen: 53 species)")), ("chem_tmin", n(800.0)), ("species_out", Value::Text("C3H8, O2, CO2, H2O, CO".into()))]);
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.2;
    s.dt = 2e-5;
    s.out_dt = 1e-4;
    b.p
}
