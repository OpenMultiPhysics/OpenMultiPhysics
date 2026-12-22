//! Coupled 3D electrostatics/conduction FE (`Tetra 4_P`) + 3D thermal FE (`Hexa 8` / `Tetra 4`)
//! Joule heating benchmark.
//!
//! Analytic solution for a uniform 1D conducting bar of length `L = 0.1 m`, cross-section
//! `w = h = 0.02 m`, electrical conductivity `sigma = 100 S/m`, thermal conductivity
//! `k = 12.5 W/(m*K)`, voltage difference `V = 1.0 V` across its ends (`x = 0` and `x = L`),
//! and both ends fixed at `T_0 = 300 K` (adiabatic lateral faces):
//!   - Uniform field `E = V / L = 10 V/m`
//!   - Volumetric Joule heat `q''' = sigma * E^2 = 1.0e4 W/m^3`
//!   - Total Joule power `P_J = sigma * V^2 * A / L = 0.40 W`
//!   - Parabolic temperature rise `T(x) = T_0 + (q''' / (2 k)) * x * (L - x)`
//!   - Peak midpoint temperature rise `dT_max = V^2 * sigma / (8 * k) = 1.00 K` (`T_max = 301.0 K`).
//!
//! Tolerance: `< 1%` relative on total Joule power and maximum temperature rise `dT_max`
//! (linear FE exactly represents the linear potential and resolves the quadratic temperature profile
//! to `O(h^2)`).

use crate::common::*;

#[test]
fn electro_thermal_3d_fe_bar_joule_heating_matches_analytic() {
    let l = 0.10_f64;
    let w = 0.02_f64;
    let v_app = 1.0_f64;
    let sigma = 100.0_f64;
    let k_th = 12.5_f64;
    let t0 = 300.0_f64;
    let dt_max_ref = v_app * v_app * sigma / (8.0 * k_th); // 1.0 K
    let p_joule_ref = sigma * v_app * v_app * (w * w) / l; // 0.4 W

    let make_bar = |name: &str| {
        solid_box_asset(
            [0.0, 0.0, 0.0],
            [l, w, w],
            vec![
                all_iface("all"),
                plane_iface("left", [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]),
                plane_iface("right", [l, 0.0, 0.0], [1.0, 0.0, 0.0]),
            ],
            0.01,
        )
        .tap(|a| a.name = name.into())
    };
    trait Tap: Sized {
        fn tap(mut self, f: impl FnOnce(&mut Self)) -> Self {
            f(&mut self);
            self
        }
    }
    impl Tap for GeometryAsset {}

    let mut b = B::new("electro_thermal_3d_bar", "");
    let elec = b.add(
        "fe_solid",
        "Conductor",
        200.0,
        60.0,
        &[
            ("physics", ch("Scalar field: electrostatics (Tetra 4_P)")),
            ("element", ch("Tetra 4_P (scalar field)")),
            ("eps", n(8.854e-12)),
            ("sigma", n(sigma)),
            ("sigma_tc", n(0.0)),
            ("size", n(0.01)),
            ("min_size", n(0.01)),
        ],
    );
    b.set_geom(elec, make_bar("ConductorBar"));

    let th = b.add(
        "fe_solid",
        "ThermalBar",
        200.0,
        200.0,
        &[
            ("physics", ch("Scalar field: heat conduction (Tetra 4_P)")),
            ("element", ch("Tetra 4_P (scalar field)")),
            ("k", n(k_th)),
            ("rho", n(2700.0)),
            ("cp", n(900.0)),
            ("T0", n(t0)),
            ("size", n(0.01)),
            ("min_size", n(0.01)),
        ],
    );
    b.set_geom(th, make_bar("ThermalBarGeom"));

    let vp = b.add("voltage_bc", "VPlus", 40.0, 40.0, &[("V", n(v_app))]);
    let v0 = b.add("voltage_bc", "VGnd", 360.0, 40.0, &[("V", n(0.0))]);
    b.con(vp, "surface", elec, "left");
    b.con(v0, "surface", elec, "right");

    let tl = b.add("temperature_bc", "TLeft", 40.0, 200.0, &[("T", f(FnSpec::Const { v: t0 }))]);
    let tr = b.add("temperature_bc", "TRight", 360.0, 200.0, &[("T", f(FnSpec::Const { v: t0 }))]);
    b.con(tl, "surface", th, "left");
    b.con(tr, "surface", th, "right");

    b.p.study.kind = StudyKind::Static;
    b.p.study.gravity = [0.0; 3];
    let r = run(&b.p, 0);

    // Check electrical Joule power and thermal bar peak temperature rise.
    if let Some(p_sim) = r.metrics.iter().find(|m| m.0 == "Conductor" && m.1.contains("Joule")).map(|m| m.2) {
        measure("electro_thermal_joule_power_W", p_sim, p_joule_ref);
        assert!(rel(p_sim, p_joule_ref) < 0.01, "Joule power {p_sim:.5} W vs {p_joule_ref:.5} W");
    }
    let t_max = r
        .metrics
        .iter()
        .find(|m| m.0 == "ThermalBar" && m.1.to_lowercase().contains("max"))
        .map(|m| m.2)
        .unwrap_or_else(|| {
            r.frames
                .last()
                .map(|f| f.field.iter().copied().fold(f64::NEG_INFINITY, |a, v| a.max(v as f64)))
                .unwrap_or(f64::NAN)
        });
    let dt_max_sim = t_max - t0;
    measure("electro_thermal_dt_max_K", dt_max_sim, dt_max_ref);
    assert!(
        rel(dt_max_sim, dt_max_ref) < 0.01,
        "peak Joule temperature rise {dt_max_sim:.4} K vs analytic V^2*sigma/(8k) = {dt_max_ref:.4} K"
    );
}

#[test]
fn electro_thermal_3d_fe_bar_nonlinear_ptc_and_circuit_static_matches_analytic() {
    // Exact 1D nonlinear steady-state solution for sigma(T) = sigma0 / (1 + alpha_T * (T - T0)):
    //   u = atan((V/2) * sqrt(alpha_T * sigma0 / k))
    //   dT_max = (1 / alpha_T) * (sqrt(1 + alpha_T * sigma0 * V^2 / (4 * k)) - 1)
    //   P_J    = (2 * V * A / L) * sqrt(k * sigma0 / alpha_T) * u
    let l = 0.10_f64;
    let w = 0.02_f64;
    let area = w * w;
    let v_bar = 5.0_f64;
    let sigma0 = 100.0_f64;
    let alpha_t = 0.02_f64;
    let k_th = 12.5_f64;
    let t0 = 300.0_f64;

    let arg = 0.5 * v_bar * (alpha_t * sigma0 / k_th).sqrt();
    let u = arg.atan();
    let dt_max_ref = (1.0 / alpha_t) * ((1.0 + arg * arg).sqrt() - 1.0); // 20.71068 K
    let p_joule_ref = (2.0 * v_bar * area / l) * (k_th * sigma0 / alpha_t).sqrt() * u; // 7.85398 W
    let r_hot = v_bar * v_bar / p_joule_ref; // 3.18310 Ohm

    let make_bar = |name: &str| {
        let mut a = solid_box_asset(
            [0.0, 0.0, 0.0],
            [l, w, w],
            vec![
                all_iface("all"),
                plane_iface("left", [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]),
                plane_iface("right", [l, 0.0, 0.0], [1.0, 0.0, 0.0]),
            ],
            0.01,
        );
        a.name = name.into();
        a
    };

    for use_circuit in [false, true] {
        let label = if use_circuit { "electro_thermal_ptc_circuit" } else { "electro_thermal_ptc_fixed_v" };
        let mut b = B::new(label, "");
        let elec = b.add(
            "fe_solid",
            "Conductor",
            200.0,
            60.0,
            &[
                ("physics", ch("Scalar field: electrostatics (Tetra 4_P)")),
                ("element", ch("Tetra 4_P (scalar field)")),
                ("eps", n(8.854e-12)),
                ("sigma", n(sigma0)),
                ("sigma_tc", n(alpha_t)),
                ("t_ref", n(t0)),
                ("size", n(0.01)),
                ("min_size", n(0.01)),
            ],
        );
        b.set_geom(elec, make_bar("ConductorBar"));

        let th = b.add(
            "fe_solid",
            "ThermalBar",
            200.0,
            200.0,
            &[
                ("physics", ch("Scalar field: heat conduction (Tetra 4_P)")),
                ("element", ch("Tetra 4_P (scalar field)")),
                ("k", n(k_th)),
                ("rho", n(2700.0)),
                ("cp", n(900.0)),
                ("T0", n(t0)),
                ("size", n(0.01)),
                ("min_size", n(0.01)),
            ],
        );
        b.set_geom(th, make_bar("ThermalBarGeom"));

        let vp = b.add("voltage_bc", "VPlus", 40.0, 40.0, &[("V", n(v_bar))]);
        let v0 = b.add("voltage_bc", "VGnd", 360.0, 40.0, &[("V", n(0.0))]);
        b.con(vp, "surface", elec, "left");
        b.con(v0, "surface", elec, "right");

        if use_circuit {
            // Series divider: V_src = 2 * V_bar with R_s = R_bar(T_exact) => V_bar = 5.0 V at fixed point.
            let gnd = b.add("el_ground", "Gnd", 360.0, 120.0, &[]);
            let vsrc = b.add("el_vsource", "Vsrc", -120.0, 40.0, &[("wave", ch("DC")), ("dc", n(2.0 * v_bar))]);
            let rs = b.add("el_resistor", "Rs", -40.0, 40.0, &[("r", n(r_hot))]);
            b.con(vsrc, "n", gnd, "p");
            b.con(vsrc, "p", rs, "p");
            b.con(rs, "n", vp, "pin");
            b.con(v0, "pin", gnd, "p");
        }

        let tl = b.add("temperature_bc", "TLeft", 40.0, 200.0, &[("T", f(FnSpec::Const { v: t0 }))]);
        let tr = b.add("temperature_bc", "TRight", 360.0, 200.0, &[("T", f(FnSpec::Const { v: t0 }))]);
        b.con(tl, "surface", th, "left");
        b.con(tr, "surface", th, "right");

        b.p.study.kind = StudyKind::Static;
        b.p.study.gravity = [0.0; 3];
        let r = run(&b.p, 0);

        let p_sim = r
            .metrics
            .iter()
            .find(|m| m.0 == "Conductor" && m.1.contains("Joule"))
            .map(|m| m.2)
            .or_else(|| {
                let ci = r.channels.iter().position(|c| c.comp == "Conductor" && c.name == "Joule power")?;
                r.data.get(ci)?.last().copied()
            })
            .expect("Conductor Joule power channel or metric");
        measure(&format!("{label}_joule_power_W"), p_sim, p_joule_ref);
        assert!(
            rel(p_sim, p_joule_ref) < 0.015,
            "{label}: Joule power {p_sim:.5} W vs exact nonlinear PTC {p_joule_ref:.5} W"
        );

        let t_max = r
            .metrics
            .iter()
            .find(|m| m.0 == "ThermalBar" && m.1.to_lowercase().contains("max"))
            .map(|m| m.2)
            .or_else(|| {
                let ci = r
                    .channels
                    .iter()
                    .position(|c| c.comp == "ThermalBar" && c.name.to_lowercase().contains("max"))?;
                r.data.get(ci)?.last().copied()
            })
            .unwrap_or_else(|| {
                r.frames
                    .last()
                    .map(|f| f.field.iter().copied().fold(f64::NEG_INFINITY, |a, v| a.max(v as f64)))
                    .unwrap_or(f64::NAN)
            });
        let dt_max_sim = t_max - t0;
        measure(&format!("{label}_dt_max_K"), dt_max_sim, dt_max_ref);
        assert!(
            rel(dt_max_sim, dt_max_ref) < 0.015,
            "{label}: peak dT {dt_max_sim:.4} K vs exact nonlinear PTC {dt_max_ref:.4} K"
        );
    }
}
