use crate::prelude::*;

/// Direct Air Capture (DAC) packed-bed sorbent column (`echem_dac_sorbent`):
/// 400 ppm ambient CO2 adsorption at 298.15 K followed by 373.15 K thermal-swing desorption.
///
/// Analytic / conservation checks:
/// - Ambient feed partial pressure is $p_{\text{CO}_2} = 400\times 10^{-6}\times 101\,325 \approx 40.53\,\text{Pa}$.
/// - Exothermic adsorption enthalpy $\Delta H_{\text{ads}} = -62\,\text{kJ/mol}$ drives van 't Hoff
///   desorption when heated from $298.15\,\text{K}$ to $373.15\,\text{K}$ ($\Delta T = 75\,\text{K}$).
/// - Minimum thermodynamic desorption enthalpy alone is $|\Delta H_{\text{ads}}| / M_{\text{CO}_2} = 62 / 44.01 = 1.41\,\text{GJ/tCO}_2$;
///   adding bed sensible heating yields realistic solid-amine TSA specific thermal energy (STE) in the
///   single-to-low-double-digit $\text{GJ/tCO}_2$ range, with discrete $\text{CO}_2$ mass-balance closure $< 10^{-3}$.
pub fn build() -> Project {
    let mut b = B::new(
        "DAC sorbent bed - thermal-swing adsorption and desorption cycle",
        "1D packed-bed Direct Air Capture Thermal-Swing Adsorption (TSA) column study (`echem_dac_sorbent`): \
         ambient air (400 ppm CO2, p_CO2 ≈ 40.5 Pa) flows at superficial velocity u_ads = 0.25 m/s through \
         a 0.25 m × 1.0 m² amine-silica sorbent bed (voidage ε = 0.42, q_max = 3.2 mol/kg, ΔH_ads = -62 kJ/mol, \
         20 axial FV cells, Glueckauf Linear Driving Force kinetics) during a 600 s adsorption step at 298.15 K (the AmbientAirFeed temperature), \
         followed by a 600 s thermal-swing desorption step at 373.15 K (the SteamRegenHeat temperature) with u_purge = 0.05 m/s. Parametric \
         cases compare the Toth (1971) heterogeneous solid-amine isotherm against the classical Langmuir \
         isotherm. Analytic checks: adsorption heat release raises bed temperature slightly during capture, \
         heating to 373.15 K shifts equilibrium loading downward via van 't Hoff to desorb concentrated CO2, \
         specific thermal energy (STE, GJ/tCO2) exceeds the enthalpy floor |ΔH_ads|/M_CO2 = 1.41 GJ/tCO2 due \
         to sorbent sensible heat, and discrete CO2 mass-balance relative error remains < 1e-3.",
    );

    b.note(
        60.0,
        35.0,
        "1D DAC packed-bed TSA cycle: AmbientAirFeed (298.15 K, 400 ppm) + SteamRegenHeat (373.15 K) -> AmineSilicaBed (Toth vs Langmuir).",
    );

    let air_feed = b.add(
        "gas_ambient",
        "AmbientAirFeed",
        130.0,
        200.0,
        &[("p", fc(101_325.0)), ("T", fc(298.15))],
    );
    let regen_heat = b.add(
        "th_temperature",
        "SteamRegenHeat",
        380.0,
        335.0,
        &[("T", fc(373.15))],
    );

    let bed = b.add(
        "echem_dac_sorbent",
        "AmineSilicaBed",
        380.0,
        200.0,
        &[
            ("isotherm", Value::Param("isotherm".into())),
            ("q_max", n(3.2)),
            ("dh_ads", n(-62_000.0)),
            ("length", n(0.25)),
            ("area", n(1.0)),
            ("voidage", n(0.42)),
            ("n_cells", i(20)),
            ("y_co2_ppm", n(400.0)),
            ("t_ads_dur", n(600.0)),
            ("t_des_dur", n(600.0)),
            ("dt", n(10.0)),
            ("u_ads", n(0.25)),
            ("u_purge", n(0.05)),
        ],
    );
    if let Some(c) = b.p.comp_mut(bed) {
        c.size = Some([140.0, 78.0]);
    }
    // Adsorption temperature (298.15 K) is read from AmbientAirFeed and the desorption temperature (373.15 K)
    // from SteamRegenHeat; the bed has no duplicate t_ads / t_des attributes.
    b.con(air_feed, "node", bed, "gas");
    b.con(regen_heat, "node", bed, "thermal");

    b.p.cases.cases = vec![
        Case { name: "Toth isotherm (heterogeneous amine)".into(), active: true },
        Case { name: "Langmuir isotherm (ideal sites)".into(), active: true },
    ];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "isotherm".into(),
        description: "CO2 equilibrium adsorption isotherm model".into(),
        options: vec!["Toth".into(), "Langmuir".into()],
        values: vec!["Toth".into(), "Langmuir".into()],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1200.0;
    s.dt = 10.0;
    s.out_dt = 10.0;
    s.gravity = [0.0; 3];
    b.p
}
