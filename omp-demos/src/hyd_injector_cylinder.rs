#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Hydraulic injector spraying into an engine cylinder: liquid line to gas network coupling.
pub fn build() -> Project {
    let mut b = B::new(
        "Injector into an engine cylinder - liquid fuel line coupled to the cylinder charge",
        "A diesel injector at the end of a 1000 bar rail line (0.2 m, 3 mm) sprays into a motored single cylinder (0.5 L, 86 × 86 mm, compression ratio 16, 1500 rpm, nDodecane_Reitz.yaml species, no combustion) around firing TDC: the needle lifts to 60 µm from 39.0 to 40.0 ms (TDC at 40 ms, −9° to 0° crank angle; 0.1 ms ramps, 0.8 ms plateau). The injector's 'cyl' interface is wired to the cylinder's 'inj': the nozzle sprays against the cylinder pressure (Injector | back pressure follows Cylinder pressure, one study step behind), and the mean mass flow of each hydraulic step enters the cylinder charge in the next gas step as n-dodecane vapour at 400 K less its heat of vaporization of 250 kJ/kg. Checks: mass conservation between the two domains — the time integral of the cylinder's fuel inflow (Injector | fuel to the gas, gas network) equals the injected mass of the nozzle (Injector | injected mass) at the end of the run; Bernoulli on the plateau: the seat (C_d·π·d_s·sin α·x = 0.16 mm²) in series with the holes (0.061 mm²) gives A_eff = 0.057 mm² and ṁ = A_eff·√(2·Δp·ρ) ≈ 23 mg/ms at Δp ≈ 955 bar and ρ ≈ 839 kg/m³, about 21 mg per shot over the 0.8 ms plateau and the ramps (an overall equivalence ratio of about 0.6 with the 0.55 g of trapped air); and the evaporating spray cools the compressed charge, the cylinder temperature falling below the motored trace by several tens of kelvin around TDC.",
    );
    b.add("gas_setup", "GasSetup", 350.0, 380.0, &[("mech", ch("nDodecane_Reitz.yaml (diesel surrogate: 100 species)"))]);
    let air = b.add("gas_ambient", "IntakeAir", 80.0, 120.0, &[("T", f(FnSpec::Const { v: 320.0 }))]);
    let cyl = b.add(
        "gas_cylinder",
        "Cylinder",
        300.0,
        200.0,
        &[
            ("bore", n(0.086)),
            ("stroke", n(0.086)),
            ("rod", n(0.145)),
            ("cr", n(16.0)),
            ("rpm", n(1500.0)),
            ("phase", n(-360.0)),
            ("comb", ch("Motored (no combustion)")),
            ("ht", ch("Woschni")),
            ("T_wall", n(450.0)),
            ("p0", n(1.0e5)),
            ("T0", n(320.0)),
        ],
    );
    let exh = b.add("gas_ambient", "ExhaustOut", 520.0, 200.0, &[]);
    b.con(air, "node", cyl, "intake");
    b.con(cyl, "exhaust", exh, "node");
    let rail = b.add("hyd_ambient", "Rail", 0.0, 420.0, &[("fluid", ch("Diesel fuel (ISO 4113 test oil)")), ("p", f(FnSpec::Const { v: 1000.0 })), ("T", f(FnSpec::Const { v: 313.15 }))]);
    let line = b.add("hyd_pipe", "InjectorLine", 150.0, 420.0, &[("len", n(0.2)), ("d", n(3.0)), ("rough", n(1.5))]);
    let inj = b.add(
        "hyd_injector",
        "Injector",
        300.0,
        420.0,
        &[
            ("drive", ch("Needle lift over time")),
            ("lift", f(FnSpec::Table { pts: vec![[0.0, 0.0], [0.039, 0.0], [0.0391, 60.0], [0.0399, 60.0], [0.04, 0.0], [1.0, 0.0]] })),
            ("x_max", n(80.0)),
            ("d_seat", n(1.5)),
            ("seat_angle", n(45.0)),
            ("cd_seat", n(0.8)),
            ("n_holes", i(8)),
            ("d_hole", n(110.0)),
            ("cd_hole", n(0.8)),
            ("species", Value::Text("C12H26".into())),
            ("T_vap", n(400.0)),
            ("h_fg", n(250.0)),
        ],
    );
    b.con(rail, "node", line, "in");
    b.con(line, "out", inj, "in");
    b.con(inj, "cyl", cyl, "inj");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.06;
    s.dt = 1e-5;
    s.out_dt = 1e-4;
    b.p
}
