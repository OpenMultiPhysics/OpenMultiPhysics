//! Bartz (1957) gas-side wall heat transfer (throat film coefficient checked against the published correlation)
//! and two-way `heat` interface on quasi-1D `gas_rocket_nozzle` (`omp::gas::nozzle`):
//!
//! Chamber fed with hot gas (`p0 = 1.5 MPa`, `T0 = 2000 K`, frozen N2/O2 air mixture) through
//! a conical CD nozzle (`r_t = 15 mm`, `eps = 4.0`, `cr = 4.0`) to atmospheric back pressure.
//! Compares adiabatic baseline against a nozzle whose `heat` interface is coupled to a thermal mass
//! jacket (`th_mass` initially at `400 K` losing heat through `th_convection` to `300 K` coolant):
//! 1. Wiring `heat` activates Bartz wall heat transfer (`Bartz throat film coefficient > 0`) and
//!    heats the nozzle liner node (`T_wall(t_end) > T_wall(0)`).
//! 2. First-law thermal energy balance: cumulative liner energy gain + coolant heat loss equals
//!    integrated nozzle wall heat (`wall heat flow`, within 2%), and cooled nozzle exit static/stagnation
//!    temperature drops relative to the adiabatic nozzle.
//! 3. The Bartz throat film coefficient is compared with a hand evaluation of the Bartz correlation (1.5 %, observed
//!    -0.7 %). The steady Bartz wall heat metric (`Bartz total wall heat load`) is compared with the transient wall
//!    heat within 3 % (observed +1.4 %; a consistency check of the same model, not an independent reference).
//! 4. Step-halving convergence (`dt = 4e-5 -> 2e-5 -> 1e-5 s`) on wall liner temperature rise (the rise changes by 1e-6 K between the two finest steps).

use crate::common::*;
use std::f64::consts::PI;

fn build_nozzle_case(cooled: bool, dt: f64) -> Project {
    let mut b = B::new("Bartz nozzle regenerative cooling", "");
    b.add("gas_setup", "GasSetup", 0.0, 260.0, &[("species_out", Value::Text(String::new()))]);
    let inj = b.add(
        "gas_injector",
        "Feed",
        0.0,
        0.0,
        &[("species", Value::Text("N2:0.79, O2:0.21".into())), ("flow", f(FnSpec::Const { v: 1.4 })), ("T", n(2000.0))],
    );
    let cmb = b.add(
        "gas_volume",
        "Chamber",
        160.0,
        0.0,
        &[
            ("v", n(1.5e-3)),
            ("p0", n(1.5e6)),
            ("T0", n(2000.0)),
            ("comp", ch("Mole fractions")),
            ("x", Value::Text("N2:0.79, O2:0.21".into())),
        ],
    );
    let mut np = vec![
        ("geom_src", ch("Built-in bell or cone")),
        ("shape", ch("Conical")),
        ("r_t", n(0.015)),
        ("eps", n(4.0)),
        ("cr", n(4.0)),
        ("chem", ch("Frozen (chamber composition)")),
        ("ncells", i(60)),
        ("p0", n(1.5e6)),
        ("T0", n(2000.0)),
        ("comp", ch("Mole fractions")),
        ("x", Value::Text("N2:0.79, O2:0.21".into())),
        ("steady", Value::Bool(true)),
        ("kinetic", Value::Bool(false)),
    ];
    if cooled {
        np.push(("wall_heat", ch("Bartz (1957)")));
    }
    let noz = b.add("gas_rocket_nozzle", "Nozzle", 340.0, 0.0, &np);
    let amb = b.add(
        "gas_ambient",
        "Exhaust",
        520.0,
        0.0,
        &[("p", f(FnSpec::Const { v: 1.0e5 })), ("T", f(FnSpec::Const { v: 300.0 }))],
    );
    b.con(inj, "node", cmb, "a");
    b.con(cmb, "b", noz, "in");
    b.con(noz, "out", amb, "node");

    if cooled {
        let c_wall = 200.0;
        let wall = b.add("th_mass", "Liner", 340.0, 150.0, &[("c", n(c_wall)), ("T0", n(400.0))]);
        let conv = b.add(
            "th_convection",
            "CoolingJacket",
            420.0,
            180.0,
            &[("h", n(500.0)), ("area", n(0.05)), ("Tf", f(FnSpec::Const { v: 300.0 }))],
        );
        b.con(noz, "heat", wall, "node");
        b.con(conv, "surface", wall, "node");
    }

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 4.0e-3;
    s.dt = dt;
    s.out_dt = 2.0e-4;
    b.p
}

#[test]
fn gas_nozzle_bartz_regen_cooling_and_step_halving() {
    let r_adiab = run(&build_nozzle_case(false, 2e-5), 0);
    let r_cool_c = run(&build_nozzle_case(true, 4e-5), 0);
    let r_cool_m = run(&build_nozzle_case(true, 2e-5), 0);
    let r_cool_f = run(&build_nozzle_case(true, 1e-5), 0);

    let hg = last(&r_cool_f, "Nozzle", "Bartz throat film coefficient");
    assert!(hg > 500.0 && hg < 50_000.0, "unphysical Bartz throat film coefficient h_g = {hg} W/(m²·K)");

    // Hand evaluation of the Bartz (1957) throat coefficient (M = 1, A_t/A = 1):
    //   h_g = 0.026/D_t^0.2 · μ0^0.2 c_p0/Pr0^0.6 · (p_c/c*)^0.8 · (D_t/r_c)^0.1 · σ,
    //   σ = [½ (T_w/T_0)(1 + (γ−1)/2) + ½]^(−0.68) · (1 + (γ−1)/2)^(−0.12).
    // Inputs from the open literature, not from the nozzle code: p_c/c* = ṁ_throat/A_t (mass flux at the throat, read
    // from the run because the chamber pressure drifts away from its initial 1.5 MPa during the 4 ms),
    // D_t = 30 mm, r_c = 1.5 r_t (Rao arc), Pr0 = 0.72, T_w = 400 K, Sutherland viscosity of air
    // (μ = 1.716e-5 (T/273.15)^1.5 (273.15 + 110.4)/(T + 110.4), White, Viscous Fluid Flow) and the molar heat
    // capacities of N2 (35.97 J/mol/K) and O2 (37.74 J/mol/K) at 2000 K (NIST-JANAF tables), 79/21 mole mix:
    // c_p0 = 1259.7 J/(kg K), γ = 1.2967. For p_c = 1.5 MPa, T0 = 2000 K the formula gives h_g = 5.1e3 W/(m²K).
    // Tolerance 1.5 % (observed -0.7 % for the conical nozzle): Sutherland's law extrapolated to 2000 K differs from
    // tabulated viscosity by a few percent (μ^0.2: about 1 %), c_p and γ of the tables agree with the polynomials of the code to < 1 %, the
    // throat cell area is within about 1 % of A_t (ratio^-0.9), and the throat mass flow lags the chamber pressure
    // by one transit time (about 2 % in G^0.8).
    let (d_t, r_c, pr0, tw0) = (0.03_f64, 1.5 * 0.015, 0.72_f64, 400.0_f64);
    let t0_ch = last(&r_cool_f, "Nozzle", "chamber temperature");
    let g_flux = last(&r_cool_f, "Nozzle", "mass flow (throat)") / (PI * 0.015 * 0.015);
    let mu0 = 1.716e-5 * (t0_ch / 273.15).powf(1.5) * (273.15 + 110.4) / (t0_ch + 110.4);
    let (cp0, gam) = (1259.7_f64, 1.2967_f64);
    let fac = 1.0 + 0.5 * (gam - 1.0);
    let sigma = (0.5 * (tw0 / t0_ch) * fac + 0.5).powf(-0.68) * fac.powf(-0.12);
    let hg_hand = 0.026 / d_t.powf(0.2) * mu0.powf(0.2) * cp0 / pr0.powf(0.6) * g_flux.powf(0.8)
        * (d_t / r_c).powf(0.1)
        * sigma;
    measure("bartz_hg_throat", hg, hg_hand);
    assert!(
        rel(hg, hg_hand) < 0.015,
        "Bartz throat film coefficient {hg:.1} vs hand evaluation {hg_hand:.1} W/(m²·K)"
    );

    // Note: wall heat flow on Nozzle is Q_wall > 0 from gas into wall/coolant
    let qw = channel(&r_cool_f, "Nozzle", "wall heat flow");
    let qw_last = *qw.last().unwrap();
    assert!(qw_last > 1e3, "expected substantial positive Bartz wall heat to coolant, got {qw_last} W");

    let t_liner = channel(&r_cool_f, "Liner", "temperature");
    let tw_end = *t_liner.last().unwrap();
    assert!(tw_end > 400.0 + 0.05, "coolant liner temperature failed to rise: {tw_end} K");
    close(last(&r_cool_f, "Nozzle", "wall temperature"), tw_end, 1.0, "nozzle wall T tracks thermal node");

    // Energy conservation on the liner mass: c (T_end - T_1) + coolant loss == integral(Q_wall dt) over [t_1, t_end].
    // The balance starts at the first output sample after t = 0: the t = 0 sample is the initial state, written before
    // any step, so it carries no wall heat flow (it is 0 W against about 69 kW afterwards) and a trapezoid over the
    // first output interval would miss half an interval of heat (q out_dt / 2, 2.5 % of the 4 ms total at the
    // 0.2 ms output interval). Over [t_1, t_end] the heat flow is smooth and the trapezoid error is far below 1 %.
    let t = &r_cool_f.time;
    let q_cool = channel(&r_cool_f, "CoolingJacket", "heat flow");
    let mut e_wall_in = 0.0_f64;
    let mut e_cool_out = 0.0_f64;
    for k in 2..t.len() {
        let dt_k = t[k] - t[k - 1];
        e_wall_in += 0.5 * (qw[k - 1] + qw[k]) * dt_k;
        e_cool_out += 0.5 * (q_cool[k - 1] + q_cool[k]) * dt_k;
    }
    let e_stored = 200.0 * (tw_end - t_liner[1]);
    measure("liner_energy_balance", e_stored + e_cool_out, e_wall_in);
    assert!(
        rel(e_stored + e_cool_out, e_wall_in) < 0.02,
        "thermal energy balance: stored {e_stored:.2} J + coolant {e_cool_out:.2} J vs Bartz Q_in {e_wall_in:.2} J"
    );

    // Gas exit stagnation enthalpy drops relative to adiabatic baseline
    let te_adiab = last(&r_adiab, "Nozzle", "exit temperature");
    let te_cool = last(&r_cool_f, "Nozzle", "exit temperature");
    assert!(te_cool < te_adiab - 0.5, "cooled exit temperature {te_cool:.2} K not below adiabatic {te_adiab:.2} K");

    // Steady metric check
    let q_steady = r_cool_f
        .metrics
        .iter()
        .find(|m| m.0.starts_with("Nozzle") && m.1 == "Bartz total wall heat load")
        .map(|m| m.2)
        .expect("missing steady Bartz total wall heat load metric");
    measure("steady_vs_transient_wall_heat", q_steady, qw_last);
    // Observed +1.4 %: the steady metric is evaluated at the nominal chamber state, the transient value at the end of
    // the 4 ms run, whose chamber pressure and wall temperature have drifted slightly; 3 %.
    assert!(q_steady > 1e3 && rel(q_steady, qw_last) < 0.03, "steady Bartz {q_steady} vs transient {qw_last}");

    // Step halving on Liner temperature rise
    let dt_c = *channel(&r_cool_c, "Liner", "temperature").last().unwrap() - 400.0;
    let dt_m = *channel(&r_cool_m, "Liner", "temperature").last().unwrap() - 400.0;
    let dt_f = tw_end - 400.0;
    measure("liner_rise_dt_fine_vs_medium", dt_f, dt_m);
    measure("liner_rise_dt_medium_vs_coarse", dt_m, dt_c);
    assert!((dt_m - dt_f).abs() < 5e-6 * dt_f, "Liner dT not converged in time step: m={dt_m:.6}, f={dt_f:.6}");
    assert!(
        (dt_m - dt_f).abs() < (dt_c - dt_m).abs(),
        "step halving did not converge Liner dT: c={dt_c:.4}, m={dt_m:.4}, f={dt_f:.4}"
    );
}
