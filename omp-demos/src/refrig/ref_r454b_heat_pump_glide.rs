use crate::prelude::*;

/// R-454B (zeotropic R-32/R-1234yf blend) next to R-32 in identical water-to-water heat pumps (Static study):
/// temperature glide in the evaporator and the condenser.
///
/// Reference (standard cycle at 0 °C evaporating and 40 °C condensing dew points, 5 K superheat, 3 K
/// subcooling below the bubble point, η_is = 0.7; CoolProp 8.1.0 HEOS with the same mixture parameters):
/// R-454B 7.32 / 22.33 bar, evaporating bubble point −1.46 °C, evaporator inlet −1.26 °C, condensing bubble
/// point 38.53 °C, discharge 79.2 °C, COP_h 4.81, volumetric heating capacity 5.96 MJ/m³; R-32 8.13 / 24.78
/// bar, discharge 92.3 °C, COP_h 4.80, 6.81 MJ/m³.
pub fn build() -> Project {
    let mut b = B::new(
        "R-454B heat pump with temperature glide - next to R-32 with the same compressor and exchangers",
        "Two identical water-to-water heat pumps, one charged with R-454B (R-32/R-1234yf 68.9/31.1 % by mass, a low-GWP replacement of R-410A), one with R-32. R-454B is a zeotropic blend: at constant pressure it does not boil at one temperature but over a range, from the bubble point (first vapor) to the dew point (last liquid), because the more volatile R-32 evaporates first and the remaining liquid gets richer in R-1234yf. This glide is about 1.3 to 1.5 K for R-454B. Its properties come from the multi-fluid mixture model of the built-in fluid library (Kunz & Wagner 2012 form with the R-32/R-1234yf binary parameters and departure function of Bell 2023, as in CoolProp; the blend's composition is the same everywhere in the loop). The saturation temperatures reported for a blend are dew points (as in compressor ratings, EN 12900 / AHRI 540), and the condenser subcooling is measured below the bubble point. Each loop has a 20 cm³ compressor at 3000 rpm (η_is = 0.7), a counter-flow plate condenser (UA = 1.5 kW/K) that heats 0.15 kg/s of heating water from 30 °C, a thermostatic valve set to 5 K superheat, and a counter-flow evaporator (UA = 1.2 kW/K) that cools 0.3 kg/s of ground-loop water from 8 °C. The high pressure follows from 3 K condenser subcooling. Hand check, the standard cycle at 0 °C evaporating and 40 °C condensing dew points with the same superheat, subcooling and η_is (CoolProp 8.1.0): R-454B runs at 7.32 / 22.33 bar. Its evaporator inlet is at −1.26 °C, 1.26 K below the dew point (the bubble point is −1.46 °C, and the throttling already made 23 % vapor by mass). It condenses from 40 °C (dew) to 38.53 °C (bubble). The discharge is at 79.2 °C, COP_h is 4.81 and the volumetric heating capacity ρ_suction·(h_2 − h_3) is 5.96 MJ/m³. R-32 runs at 8.13 / 24.78 bar with a discharge of 92.3 °C, COP_h 4.80 and 6.81 MJ/m³. So R-454B gives about 12 % less heat from the same compressor, with a discharge about 13 K cooler, at the same efficiency. Run result: COP_h 5.27 with R-454B (5.70 kW) and 5.07 with R-32 (6.26 kW), higher than the hand cycle because the exchangers settle at a smaller lift. In this model, compare on the R-454B compressor the 'evaporating temperature' (dew) with the 'evaporating bubble temperature', the 'condensing temperature' (dew) with the 'condensing bubble temperature', and on its valve the 'outlet temperature' (the evaporator inlet, below the dew point by most of the glide); for R-32 they coincide. The Curves tab shows the glide as the sloped isobars inside the R-454B dome of the T–s diagram.",
    );
    let loops = [("R454B", "R-454B (R-32/R-1234yf blend)", 0.0), ("R32", "R-32 (difluoromethane)", 420.0)];
    for (tag, fluid, y) in loops {
        let comp = b.add(
            "ref_compressor",
            &format!("Compressor{tag}"),
            100.0,
            y + 150.0,
            &[
                ("fluid", ch(fluid)),
                ("disp", n(20.0)),
                ("eta_is", n(0.7)),
                ("f_loss", n(0.0)),
                ("eta_motor", n(1.0)),
                ("closure", ch("Condenser subcooling")),
                ("subcool", n(3.0)),
                ("drive", ch("Speed over time")),
                ("rpm", f(FnSpec::Const { v: 3000.0 })),
            ],
        );
        let cond = b.add(
            "ref_condenser",
            &format!("Condenser{tag}"),
            400.0,
            y,
            &[("ua", n(1500.0)), ("flow", n(0.15)), ("cp", n(4180.0)), ("arrangement", ch("Counter flow")), ("T_in", f(FnSpec::Const { v: 303.15 }))],
        );
        let valve = b.add("ref_valve", &format!("Valve{tag}"), 700.0, y + 150.0, &[("mode", ch("Thermostatic (superheat setpoint)")), ("superheat", n(5.0))]);
        let evap = b.add(
            "ref_evaporator",
            &format!("Evaporator{tag}"),
            400.0,
            y + 300.0,
            &[("ua", n(1200.0)), ("flow", n(0.3)), ("cp", n(4180.0)), ("arrangement", ch("Counter flow")), ("T_in", f(FnSpec::Const { v: 281.15 }))],
        );
        b.con(comp, "out", cond, "in");
        b.con(cond, "out", valve, "in");
        b.con(valve, "out", evap, "in");
        b.con(evap, "out", comp, "in");
    }
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
