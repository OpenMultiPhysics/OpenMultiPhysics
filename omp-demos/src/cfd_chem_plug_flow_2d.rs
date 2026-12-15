#![allow(unused_imports)]
use super::*;
use omp_core::cfd::defs::{BCS, DIMS};
use omp_core::cfd::react::REACTIONS;
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};

/// Dilute hydrogen burning in a hot-air channel, inside the lattice: global one-step kinetics per cell, conversion against
/// the plug-flow reactor (Damköhler number), with and without the heat of reaction.
pub fn build() -> Project {
    let mut b = B::new(
        "Hydrogen oxidation in a hot-air channel - conversion vs. Damkohler number, reacting in the lattice (2D CFD + one-step kinetics)",
        "Hot air at 750 K and 1 atm carrying 0.4 % hydrogen by volume (Y_H2 = 2.81·10⁻⁴) flows through a channel 0.2 m long and 20 mm high (100 mm span); the hydrogen burns in the flow itself: every cell of the lattice reacts H2 + ½ O2 → H2O at the global Westbrook–Dryer rate ω = 1.8·10¹³·exp(−35 kcal/mol / RT)·[H2]·[O2]^0.5 (cgs units), with the concentrations of the ideal gas at the cell temperature, after every transport update of the species (operator splitting; the domains' 'Reactions in the flow'). The upper and lower faces are periodic, so the flow is a uniform plug flow and the lattice is a plug-flow reactor with an exact reference: at 750 K the rate is first order in H2 with k = 2.10 1/s, the residence time is τ = L/u, the Damköhler number Da = k·τ. The reactor is the fluid between the far-field layers (one cell at each end of the box, which hold the inflow composition and the outflow): L = 0.198 m. Case parameter [u]: 0.2, 0.4, 0.8 m/s (τ = 0.99, 0.495, 0.2475 s; Da = 2.079, 1.039, 0.520). Two channels side by side (two lattices, 200 × 20 cells of 1 mm, the mixture also fills them at the start and burns as a batch until it is flushed: steady after ≈ 1.5 τ). 'Isothermal channel' has no temperature field, so its kinetics run at 750 K: the conversion of a plug-flow reactor is 1 − exp(−Da) = 0.875 / 0.646 / 0.405 (axial diffusion D = ν/Sc with the Danckwerts inflow of the far-field face lowers it by 0.0014 / 0.0005 / 0.0001: 1D replica of the lattice scheme 0.8735 / 0.6458 / 0.4052; measured, steady at 2.5 s: 0.872 / 0.644 / 0.404, i.e. 0.0015 below the replica, which reacts after every transport substep where the lattice reacts after blocks of up to 8 LBM steps); 'H2 conversion' of the domain (burned / what entered through the inflow face) and the probes show it (mid probe, 99 mm from the inflow face: 1 − exp(−Da/2) = 0.646 / 0.405 / 0.229 burned, i.e. Y_H2 = (1 − X)·2.81·10⁻⁴; exit probe at 194 mm: 0.870 / 0.639 / 0.399). 'Adiabatic channel' carries the passive temperature: the heat of reaction (q = 122.0 MJ/kg of H2 at 750 K) heats the gas by up to ΔT_ad = Y_H2·q/c_p = 31.5 K, which speeds the reaction up (activation temperature 17 600 K: the rate constant grows ×2.5 over 31.5 K); the reference is the plug-flow ODE u·dY/dx = −k(T)·Y with T = T0 + (Y0 − Y)·q/c_p over L: conversion 0.982 / 0.802 / 0.484 at the outlet (measured 0.981 / 0.801 / 0.484) (0.981 / 0.793 / 0.475 at the exit probe, 0.802 / 0.484 / 0.255 at the mid probe), outlet temperature rise 31.0 / 25.3 / 15.3 K (mid probe 25.3 / 15.3 / 8.0 K). Energy balance (steady): 'heat release rate' = ṁ·Y_H2·X·q = 6.25 / 10.21 / 12.33 W (ṁ = ρ·u·H·span = 1.86 / 3.72 / 7.44·10⁻⁴ kg/s; measured 6.250 / 10.208 / 12.326 W; the inflow face supplies exactly the convected hydrogen, u·Y_in, without a diffusive part (Danckwerts condition)) = 'heat flow out of the box' of the adiabatic channel (within 0.01 %; exit probe +30.9 / +25.0 / +15.0 K, mid probe +25.3 / +15.3 / +8.1 K); mass balance: 'H2 mass flow out of the box' (net, out − in) = −'H2 burned', and 'H2O mass flow out of the box' = 8.94 × 'H2 burned'. The heat release is low (ΔT/T = 4 %), the regime where the constant-density lattice is accurate; 'chemistry substeps' stays 1 (the cap of 10 K per substep is not reached within an update). Fluid: air at 750 K (ρ = 0.465 kg/m³, ν = 7.48·10⁻⁵ m²/s, c_p = 1087 J/(kg·K)), Schmidt number 0.7. Plots: conversion, heat release and burned H2 of both channels, Y_H2 and temperature at the probes; CFD view: Y_H2, X_H2O and the temperature along the channels.",
    );
    b.add("gas_setup", "Gas Setup (GRI-Mech 3.0, 1 atm)", 120.0, 0.0, &[]);
    let channel = |b: &mut B, name: &str, y: f32, heat: bool| -> u32 {
        let mut attrs: Vec<(&str, Value)> = vec![
            ("dim", ch(DIMS[0])),
            ("depth", n(0.1)),
            ("cells", i(200)),
            ("fluid", ch("Custom")),
            ("rho", n(0.465)),
            ("nu", n(7.48e-5)),
            ("k", n(0.0549)),
            ("cp", n(1087.0)),
            ("beta", n(1.0 / 750.0)),
            ("gravity", Value::Bool(false)),
            ("u_inf", Value::Param("u".into())),
            ("bc_x", ch(BCS[0])),
            ("bc_y", ch(BCS[1])),
            ("T0", n(750.0)),
            ("y_amb", Value::Text("H2:0.004, O2:0.2092, N2:0.7868".into())),
            ("reaction", ch(REACTIONS[1])),
            ("r_fuels", Value::Text("H2".into())),
            ("frame_px", i(400)),
        ];
        if heat {
            attrs.push(("passive_t", Value::Bool(true)));
        }
        let dom = b.add("cfd_domain", name, 420.0, y, &attrs);
        b.set_geom(dom, rect_asset(name, [0.0, 0.0], [0.2, 0.02], 0.0));
        let short = if heat { "adiabatic" } else { "isothermal" };
        let mid = b.add("cfd_probe", &format!("Mid probe, {short} (100 mm)"), 120.0, y + 140.0, &[("pos", v3(0.0, 0.0, 0.0))]);
        let exit = b.add("cfd_probe", &format!("Exit probe, {short} (195 mm)"), 720.0, y + 140.0, &[("pos", v3(0.095, 0.0, 0.0))]);
        b.con(mid, "domain", dom, "objects");
        b.con(exit, "domain", dom, "objects");
        dom
    };
    channel(&mut b, "Adiabatic channel", 160.0, true);
    channel(&mut b, "Isothermal channel", 480.0, false);
    b.p.cases.cases = vec![Case { name: "0.2 m/s (Da 2.08)".into(), active: true }, Case { name: "0.4 m/s (Da 1.04)".into(), active: true }, Case { name: "0.8 m/s (Da 0.52)".into(), active: true }];
    b.p.cases.params = vec![CaseParam { name: "u".into(), unit: "m/s".into(), description: "flow speed in the channel".into(), values: vec![0.2, 0.4, 0.8] }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 2.5;
    s.dt = 0.01;
    s.out_dt = 0.05;
    b.p
}
