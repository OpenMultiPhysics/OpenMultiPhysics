use crate::prelude::*;

/// Compression-ignition cylinder with a direct fuel injector and the global one-step (Westbrook-Dryer) burn: heat released per injected mass is the heating value, burn rate follows injection for late timing (cases).
pub fn build() -> Project {
    let mut b = B::new(
        "Compression-ignition engine - direct fuel injector and Westbrook-Dryer one-step burn, injection timing (cases)",
        "How does injection timing change heat release, peak pressure and indicated work of a direct-injection engine? The one-step rate has no ignition delay, so the premixed pressure spike that a diesel shows at late injection is missing. A single-cylinder compression-ignition engine (86 × 86 mm, rod 145 mm, compression ratio 20, 1500 rpm, air from a 1 bar, 350 K intake, 0.5 L) burns propane with the global one-step (Westbrook-Dryer) rate of the cylinder (C3H8 + 5 O2 -> 3 CO2 + 4 H2O, Westbrook and Dryer 1981, Combust. Sci. Technol. 27) instead of a Wiebe function or detailed kinetics. The fuel is not premixed: a Fuel Injector in 'Direct injection (into the cylinder)' mode, wired to the injection interface of the cylinder, sprays 20 mg per cycle (propane at 300 K, 0.02 kg/s, so a 1 ms pulse of 9° crank angle) ending at an end-of-injection angle set by the cases, -40° to 0° of the cycle crank angle (0 = firing TDC). One four-stroke cycle (80 ms) per case. Mass and energy balance, which hold for every case: the injector delivers 20.0 mg per cycle (channel 'fuel per cycle'); all of it burns (X_C3H8 falls to 1e-20 and X_O2 to 0.0775 from 0.2101 at φ = 0.61, a lean charge); the heat released per mass injected is the lower heating value of propane, 46.35 MJ/kg (NIST value 46.35 MJ/kg): the integral of the cylinder 'heat release rate' over the 20 µs output samples is 899.2 J for the 19.4 mg that the samples of the injector flow integrate to, a ratio of 46.352 MJ/kg in all five cases (927 J for the 20 mg). Timing: the charge is hot enough that the first heat release begins at -22.5° and -22.7° for end of injection -40° and -30° (the fuel is all in before ignition, so it burns premixed: peak heat release rate 28.7 and 30.5 MW, CA50 at -17.5°), at -26.6° for -20° (ignition during the pulse), and for -10° and 0° it ignites with the first fuel at the start of injection (-18.7° and -8.6°): the later the injection the slower and later the burn. For end of injection 0° the fuel burns as it enters (mixing-controlled), so the peak heat release rate equals the injection rate times the heating value: 0.02 kg/s × 46.35 MJ/kg = 927 kW (simulated 927.0 kW) and CA50 is at -4.5°; the peak cylinder pressure rises from 135.5 bar at -2.7° (burn before TDC, constant-volume-like) to 143.4 bar at TDC, and the indicated work of the cycle (closed integral of p dV) from 200 J to 326 J.",
    );
    let intakeair = b.add(
        "gas_ambient",
        "IntakeAir",
        80.0,
        120.0,
        &[
            ("p", fc(100000.0)),
            ("T", fc(350.0)),
            ("comp", ch("Air (Gas Setup oxidizer)")),
        ],
    );
    let cylinder = b.add(
        "gas_cylinder",
        "Cylinder",
        320.0,
        200.0,
        &[
            ("bore", n(0.086)),
            ("stroke", n(0.086)),
            ("rod", n(0.145)),
            ("cr", n(20.0)),
            ("rpm", n(1500.0)),
            ("phase", n(-360.0)),
            ("comb", ch("Global one-step (Westbrook–Dryer)")),
            ("ht", ch("Woschni")),
            ("T_wall", n(450.0)),
            ("p0", n(100000.0)),
            ("T0", n(350.0)),
            ("comp", ch("Air (Gas Setup oxidizer)")),
            ("fueling", ch("Premixed (fuel in the intake charge)")),
        ],
    );
    let injector = b.add(
        "gas_fuel_injector",
        "Injector",
        320.0,
        40.0,
        &[
            ("mode", ch("Direct injection (into the cylinder)")),
            ("species", txt("C3H8")),
            ("rate", n(0.02)),
            ("mass", n(2e-05)),
            ("eoi", Value::Param("eoi".into())),
        ],
    );
    let exhaustout = b.add("gas_ambient", "ExhaustOut", 560.0, 200.0, &[]);
    b.add(
        "gas_setup",
        "GasSetup",
        320.0,
        380.0,
        &[
            (
                "mech",
                ch("gri30.yaml (natural gas, propane, hydrogen: 53 species)"),
            ),
            ("chem_tmin", n(800.0)),
            ("species_out", txt("C3H8, O2, CO2, H2O, CO")),
        ],
    );
    b.con(intakeair, "node", cylinder, "intake");
    b.con(cylinder, "exhaust", exhaustout, "node");
    b.con(injector, "cyl", cylinder, "inj");
    b.p.cases.cases = ["EOI -40", "EOI -30", "EOI -20", "EOI -10", "EOI 0"]
        .iter()
        .map(|c| Case::new(c.to_string()))
        .collect();
    b.p.cases.params = vec![CaseParam {
        name: "eoi".into(),
        unit: "deg".into(),
        description: "end of injection (cycle crank angle)".into(),
        values: vec![-40.0, -30.0, -20.0, -10.0, 0.0],
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.08;
    s.dt = 2e-05;
    s.out_dt = 2e-05;
    s.gravity = [0.0; 3];
    b.p
}
