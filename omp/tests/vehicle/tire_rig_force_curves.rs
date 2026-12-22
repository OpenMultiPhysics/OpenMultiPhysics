//! Wheeled-vehicle tire force curves: lateral force F_y(α) versus slip angle α and longitudinal
//! force F_x(κ) versus slip ratio κ across the tire templates supported by OMP on the full HMMWV
//! (`Fiala`, `Pacejka 89`, `Pacejka 02`, `TMeasy`, `TMsimple`, `Rigid`, `Rigid mesh`, and
//! `ANCF shell` deformable FE tire).
//!
//! References:
//! * Fiala, E. (1954), "Seitenkräfte am rollenden Luftreifen", *VDI-Zeitschrift* 96(29):973–979,
//!   evaluated independently with the `HMMWV_FialaTire.json` coefficients:
//!     C_slip = 193 929 N, C_α = 50 000 N/rad, U_min = 0.5568, U_max = 0.9835, μ_0 = 0.8.
//!   Small-slip longitudinal slope ∂F_x/∂κ = C_slip, cornering slope ∂F_y/∂α = −C_α, and peak
//!   friction limit |F_x|, |F_y| ≤ U·F_z with U = [U_max − (U_max − U_min)·S*]·(μ/μ_0).
//! * Bakker, E., Pacejka, H. B. & Lidner, L. (1989), "A new tire model with an application in
//!   vehicle dynamics studies", *SAE Trans.* 98:101–113 (Magic Formula 1989), evaluated
//!   independently with the `HMMWV_Pac89Tire.json` coefficients (`a0..a13`, `b0..b10`, μ_0 = 0.8):
//!     F = (μ/μ_0) · D · sin(C · atan(B·X − E·(B·X − atan(B·X)))) + S_v,
//!   checking both small-slip stiffness B·C·D and peak friction D·(μ/μ_0).
//! * Pacejka, H. B. (2002), *Tyre and Vehicle Dynamics*, Butterworth–Heinemann (PAC2002 / MF-Tyre),
//!   using `HMMWV_Pac02Tire.tir` coefficients (`FNOMIN = 35 000 N`, `LFZO = 0.580904846`,
//!   `PKX1 = 14.848`, `PKX2 = −9.8161`, `PKX3 = 0.15818`, `PDX1 = 0.77751`, `PDX2 = −0.24431`,
//!   `PKY1 = −10.289`, `PKY2 = 3.3343`, `PDY1 = 0.73957`, `PDY2 = −0.075004`, μ_0 = 0.8).
//! * Rill, G. (2011), *Road Vehicle Dynamics*, CRC Press (`TMeasy` / `TMsimple`): the template curves
//!   (load-dependent initial slopes, peak and sliding forces of the 37 x 12.5 x 16.5 truck tire, nominal load
//!   pn = 8562.8 N, friction scale mu / mu_0 = 0.9 / 0.8) are evaluated independently in the test and compared
//!   with the measured force at every sample of the braking and steering sweeps, which fixes the small-slip
//!   stiffness, the peak and the Coulomb saturation.
//!
//! Tolerances:
//! * Fiala & Pacejka 89 point-by-point comparisons against closed-form formulas: 3 % of U·F_z
//!   (accounts for 1-step synchronization lag between reported slip/load and contact-patch force
//!   at dt = 2 ms).
//! * Pacejka 02 small-slip stiffness and peak bounds: 15 % (includes combined-slip interaction,
//!   dynamic camber, and tire relaxation during transient ramps).
//! * TMeasy / TMsimple pointwise comparison: 0.5 % of the direction-dependent peak force (measured maxima 1.7e-3 to
//!   2.2e-3: one-step lag of the rolling radius in the slip definition, 2 ms output step), and the tangential force
//!   never exceeds the template peak by more than 0.5 % (measured ratios 0.81 to 0.98).
//! * Gated behind `OMP_SKIP_SLOW` like the other full-vehicle dynamics integration tests.

use crate::common::*;
use omp::model::SteppingMode;

const MU_ROAD: f64 = 0.9;
const MU_0: f64 = 0.8;

/// Independent Fiala (1954) patch forces `(Fx, Fy)` using `HMMWV_FialaTire.json` coefficients.
fn fiala_closed_form(kappa: f64, alpha: f64, fz: f64, mu_road: f64) -> (f64, f64) {
    const C_SLIP: f64 = 193_929.0;
    const C_ALPHA: f64 = 50_000.0;
    const U_MIN: f64 = 0.5568;
    const U_MAX: f64 = 0.9835;

    let ssa = (kappa * kappa + alpha.tan().powi(2)).sqrt().min(1.0);
    let mut u = U_MAX - (U_MAX - U_MIN) * ssa;
    let s_crit = (u * fz / (2.0 * C_SLIP)).abs();
    let a_crit = (3.0 * u * fz / C_ALPHA).atan();
    u *= mu_road / MU_0;

    let fx = if kappa.abs() < s_crit {
        C_SLIP * kappa
    } else {
        let fx1 = u * fz;
        let fx2 = ((u * fz).powi(2) / (4.0 * kappa * C_SLIP)).abs();
        kappa.signum() * (fx1 - fx2)
    };

    let fy = if alpha.abs() <= a_crit {
        let h = 1.0 - C_ALPHA * alpha.tan().abs() / (3.0 * u * fz);
        -u * fz * (1.0 - h.powi(3)) * alpha.signum()
    } else {
        -u * fz * alpha.signum()
    };
    (fx, fy)
}

/// Independent Pacejka 1989 Magic Formula `(Fx, Fy, bcd_x, d_x, bcd_y, d_y)` in ISO coordinates
/// using `HMMWV_Pac89Tire.json` coefficients. `fz_n` [N], `kappa` [-], `alpha_rad` [rad], `gamma_rad` [rad].
fn pac89_closed_form(
    kappa: f64,
    alpha_rad: f64,
    gamma_rad: f64,
    fz_n: f64,
    mu_road: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let fz = fz_n / 1000.0; // kN
    let mu_scale = mu_road / MU_0;
    let kp = kappa * 100.0; // percent
    let alpha_deg = alpha_rad.to_degrees().clamp(-89.5, 89.5); // ChPac89Tire negates vsy and alpha -> +alpha_ISO [deg], then negates Fy_SAE -> Fy_ISO
    let gamma_deg = gamma_rad.to_degrees();

    // Longitudinal coefficients b0..b10 from HMMWV_Pac89Tire.json
    let (b0, b1, b2) = (1.50018802672136, -15.7761466722458, 1022.11238546683);
    let (b3, b4, b5) = (-2.55317715303733, 208.777316195246, 0.0073134908964823);
    let (b6, b7, b8) = (-0.00376410345674027, 0.156330736057758, -1.15310023217878);

    let cx = b0;
    let dx = b1 * fz * fz + b2 * fz;
    let bcd_x = (b3 * fz * fz + b4 * fz) * (-b5 * fz).exp();
    let bx = bcd_x / (cx * dx);
    let ex = b6 * fz * fz + b7 * fz + b8;
    let fx = mu_scale * dx * (cx * (bx * kp - ex * (bx * kp - (bx * kp).atan())).atan()).sin();

    // Lateral coefficients a0..a7 from HMMWV_Pac89Tire.json (a5, a8..a13 = 0)
    let (a0, a1, a2) = (1.49975356208205, -4.84987524731462, 812.449795340733);
    let (a3, a4, a6, a7) = (2613.92367840654, 48.857910109076, -0.00879541881020228, 0.376999015041155);
    let _ = gamma_deg;

    let cy = a0;
    let dy = a1 * fz * fz + a2 * fz;
    let bcd_y = a3 * (2.0 * (fz / a4).atan()).sin();
    let by = bcd_y / (cy * dy);
    let ey = a6 * fz + a7;
    let fy_sae = mu_scale * dy * (cy * (by * alpha_deg - ey * (by * alpha_deg - (by * alpha_deg).atan())).atan()).sin();
    // Convert SAE -> ISO: Fy_ISO = -Fy_SAE
    (fx, -fy_sae, bcd_x * mu_scale, dx * mu_scale, bcd_y * mu_scale, dy * mu_scale)
}

/// Nominal vertical load of the HMMWV TMeasy / TMsimple templates: half of the 3850 lb tire load (37 x 12.5 x 16.5
/// truck tire), `pn = 0.5 * 3850 * 4.4482216153 = 8562.8 N`.
const TM_PN: f64 = 0.5 * 3850.0 * 4.448_221_615_3;

/// Quadratic and linear load interpolation of the TMeasy parameters between the values at `pn` (`w1`) and `2 pn`
/// (`w2`): `q (2 w1 - w2/2 - (w1 - w2/2) q)` and `w1 + (w2 - w1)(q - 1)`, `q = Fz / pn`.
fn tm_interp_q(w1: f64, w2: f64, q: f64) -> f64 {
    q * (2.0 * w1 - 0.5 * w2 - (w1 - 0.5 * w2) * q)
}

fn tm_interp_l(w1: f64, w2: f64, q: f64) -> f64 {
    w1 + (w2 - w1) * (q - 1.0)
}

/// Independent TMeasy (Rill, *Road Vehicle Dynamics*, 2011, ch. 11) combined-slip force `(Fx, Fy, F_peak)` at slips
/// `sx`, `sy` and load `fz`, using the normalised truck-tire coefficient set (values at `pn` and `2 pn`, divided by
/// `pn`) of the 37 x 12.5 x 16.5 template; `F_peak` is the direction-dependent maximum of the curve. Adhesion branch
/// `f = df0 sm sn / (1 + (sn + p) sn)` with `p = df0 sm / fm - 2` up to the peak, two parabolas (or a cubic) down to
/// the sliding force.
fn tmeasy_closed_form(sx: f64, sy: f64, fz: f64, muscale: f64) -> (f64, f64, f64) {
    let pn = TM_PN;
    let q = fz.clamp(0.0, 3.5 * pn) / pn;
    let qi = |a: f64, b: f64| tm_interp_q(a * pn, b * 2.0 * pn, q);
    let li = |a: f64, b: f64| tm_interp_l(a, b, q);
    let (dfx0, fxm, fxs) = (qi(17.7764, 14.5301), qi(0.89965, 0.77751), qi(0.46183, 0.42349));
    let (sxm, sxs) = (li(0.10811, 0.12389), li(0.66667, 0.66667));
    let (dfy0, fym, fys) = (qi(7.4013, 6.8505), qi(0.75876, 0.72628), qi(0.68276, 0.65319));
    let (sym, sys) = (li(0.33167, 0.33216), li(1.0296, 1.0296));
    let s = sx.hypot(sy);
    let (ca, sa) = if s > 0.0 { (sx / s, sy / s) } else { (0.5 * 2.0_f64.sqrt(), 0.5 * 2.0_f64.sqrt()) };
    let df0 = (dfx0 * ca).hypot(dfy0 * sa);
    let fm = muscale * (fxm * ca).hypot(fym * sa);
    let sm = muscale * (sxm * ca).hypot(sym * sa);
    let fs = muscale * (fxs * ca).hypot(fys * sa);
    let ss = muscale * (sxs * ca).hypot(sys * sa);
    let df0_loc = if sm > 0.0 { (2.0 * fm / sm).max(df0) } else { 0.0 };
    let f = if s > 0.0 && df0_loc > 0.0 {
        if s > ss {
            fs
        } else if s < sm {
            let p = df0_loc * sm / fm - 2.0;
            let sn = s / sm;
            df0_loc * sm * sn / (1.0 + (sn + p) * sn)
        } else {
            let a = (fm / sm).powi(2) / (df0_loc * sm);
            let sstar = sm + (fm - fs) / (a * (ss - sm));
            if sstar <= ss {
                if s <= sstar {
                    fm - a * (s - sm).powi(2)
                } else {
                    let b = a * (sstar - sm) / (ss - sstar);
                    fs + b * (ss - s).powi(2)
                }
            } else {
                let sn = (s - sm) / (ss - sm);
                fm - (fm - fs) * sn * sn * (3.0 - 2.0 * sn)
            }
        }
    } else {
        0.0
    };
    if s > 0.0 { (f * ca, f * sa, fm) } else { (0.0, 0.0, fm) }
}

/// Independent TMsimple combined-slip force `(Fx, Fy, F_peak)`: `F = mu K sin(B (1 - exp(-s / A)))` along the slip
/// direction with `K = F_max`, `B = pi - asin(F_s / F_max)`, `A = K B / dF0` (Rill, 2011, TMsimple), same template
/// (37 x 12.5 x 16.5 truck tire) with the TMsimple coefficient set.
fn tmsimple_closed_form(sx: f64, sy: f64, fz: f64, muscale: f64) -> (f64, f64, f64) {
    let pn = TM_PN;
    let q = fz.clamp(0.0, 3.5 * pn) / pn;
    let qi = |a: f64, b: f64| tm_interp_q(a * pn, b * 2.0 * pn, q);
    let (dfx0, fxm, fxs) = (qi(19.1677, 15.1285), qi(0.91432, 0.79538), qi(0.52273, 0.48517));
    let (dfy0, fym, fys) = (qi(6.8392, 6.4235), qi(0.75948, 0.72714), qi(0.68739, 0.65594));
    let s = sx.hypot(sy);
    let (cb, sb) = if s > 0.0 { (sx / s, sy / s) } else { (0.5 * 2.0_f64.sqrt(), 0.5 * 2.0_f64.sqrt()) };
    let f_max = (fxm * cb).hypot(fym * sb);
    let df0 = (dfx0 * cb).hypot(dfy0 * sb);
    let fs = (fxs * cb).hypot(fys * sb);
    let q_crit = (fs / f_max).clamp(-1.0, 1.0);
    let b = std::f64::consts::PI - q_crit.asin();
    let a = f_max * b / df0;
    let fa = muscale * f_max * (b * (1.0 - (-s / a).exp())).sin();
    (fa * cb, fa * sb, muscale * f_max)
}

/// Builds an HMMWV (full) run starting at `v0` m/s on flat rigid terrain (μ = 0.9) for either
/// a straight-line braking ramp (`steer_ramp = false`) or a constant-speed steering ramp (`steer_ramp = true`).
///
/// `row` is `(kind, key, option)`: the component kind, the choice and the tire template under test, as passed to the model.
fn hmmwv_tire_sweep(row: (&str, &str, &str), steer_ramp: bool) -> Project {
    let (kind, key, tire) = row;
    let mut bld = B::new("hmmwv_tire_sweep", "");
    let v = bld.add(
        kind,
        "HMMWV",
        300.0,
        100.0,
        &[
            ("model", ch("HMMWV (full)")),
            (key, ch(tire)),
            ("engine", ch("Simple")),
            ("transmission", ch("Automatic (simple map)")),
            ("drive", ch("Simple")),
            ("brake", ch("Simple")),
            ("cd", n(0.0)),
            ("init_pos", v3(0.0, 0.0, 0.60)),
            ("init_speed", n(12.0)),
        ],
    );
    let t = bld.add(
        "vehicle_terrain",
        "Road",
        100.0,
        250.0,
        &[("type", ch("Flat rigid")), ("length", n(300.0)), ("width", n(300.0)), ("friction", n(MU_ROAD))],
    );
    let (thr, str_in, brk) = if steer_ramp {
        (
            FnSpec::Const { v: 0.0 },
            FnSpec::Table { pts: vec![[0.0, 0.0], [0.3, 0.0], [1.7, 0.65], [3.0, 0.65]] },
            FnSpec::Const { v: 0.0 },
        )
    } else {
        (
            FnSpec::Const { v: 0.0 },
            FnSpec::Const { v: 0.0 },
            FnSpec::Table { pts: vec![[0.0, 0.0], [0.3, 0.0], [1.6, 0.75], [3.0, 0.75]] },
        )
    };
    let d = bld.add(
        "vehicle_driver",
        "Driver",
        500.0,
        250.0,
        &[("type", ch("Open-loop inputs")), ("throttle", f(thr)), ("steering", f(str_in)), ("braking", f(brk))],
    );
    bld.con(t, "vehicle", v, "systems");
    bld.con(d, "vehicle", v, "systems");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.t_end = 1.8;
    p.study.dt = 2e-3;
    p.study.out_dt = 0.02;
    p.study.solver_qr = true;
    p
}

#[test]
fn fiala_tire_longitudinal_and_lateral_curves_match_closed_form() {
    if crate::common::skip_if_slow("long run") {
        return;
    }

    // 1. Longitudinal braking sweep: small-slip slope C_slip and full Fiala F_x(κ, F_z) curve.
    // ChFialaTire::GetRadius() returns the unloaded radius R_0 = 0.47 m, so ChTire::GetLongitudinalSlip()
    // reports κ_0 = (ω·R_0 − V_x)/|V_x|, while ChFialaTire::Advance() evaluates forces using the loaded
    // radius R_0 − δ: κ_loaded = (1 + κ_0)·(1 − δ/R_0) − 1.
    const FIALA_R0: f64 = 0.47;
    let row = ("vehicle_wheeled", "tire", "Fiala");
    let rb = run(&hmmwv_tire_sweep(row, false), 0);
    let speed_b = channel(&rb, "HMMWV", "speed");
    let fx_b = channel(&rb, "HMMWV", "wheel 1L tire force Fx");
    let fz_b = channel(&rb, "HMMWV", "wheel 1L tire force Fz");
    let kap_b = channel(&rb, "HMMWV", "wheel 1L longitudinal slip");
    let alp_b = channel(&rb, "HMMWV", "wheel 1L slip angle");
    let defl_b = channel(&rb, "HMMWV", "wheel 1L tire deflection");

    let mut small_slip_n = 0usize;
    let mut high_slip_n = 0usize;
    let mut max_err_frac = 0.0_f64;
    for k in 0..rb.time.len() {
        if rb.time[k] < 0.35 || speed_b[k] < 3.5 || fz_b[k] < 1000.0 {
            continue;
        }
        let kap_loaded = (1.0 + kap_b[k]) * (1.0 - defl_b[k] / FIALA_R0) - 1.0;
        let (fx_ref, _) = fiala_closed_form(kap_loaded, alp_b[k], fz_b[k], MU_ROAD);
        let scale = (MU_ROAD * fz_b[k]).max(1000.0);
        let err_frac = (fx_b[k] - fx_ref).abs() / scale;
        max_err_frac = max_err_frac.max(err_frac);
        if kap_loaded.abs() > 0.005 && kap_loaded.abs() < 0.020 {
            // Linear region (|κ| < s_crit ≈ 0.021): F_x / κ == C_slip = 193 929 N.
            let slope = fx_b[k] / kap_loaded;
            assert_rel_close(slope, 193_929.0, 0.04, "Fiala longitudinal small-slip stiffness C_slip");
            small_slip_n += 1;
        }
        if kap_loaded.abs() > 0.03 {
            // Nonlinear saturation branch (|κ| > s_crit ≈ 0.021).
            high_slip_n += 1;
        }
    }
    assert!(small_slip_n >= 3, "Fiala braking sweep must sample small-slip linear regime (got {small_slip_n})");
    assert!(high_slip_n >= 3, "Fiala braking sweep must reach nonlinear saturation regime (got {high_slip_n})");
    assert!(
        max_err_frac < 0.03,
        "Fiala longitudinal curve max error {:.2}% of μ·Fz > 3%",
        100.0 * max_err_frac
    );

    // 2. Lateral steering sweep: cornering stiffness C_α and full Fiala F_y(α, F_z) curve.
    let rs = run(&hmmwv_tire_sweep(row, true), 0);
    let speed_s = channel(&rs, "HMMWV", "speed");
    let fy_s = channel(&rs, "HMMWV", "wheel 1L tire force Fy");
    let fz_s = channel(&rs, "HMMWV", "wheel 1L tire force Fz");
    let kap_s = channel(&rs, "HMMWV", "wheel 1L longitudinal slip");
    let alp_s = channel(&rs, "HMMWV", "wheel 1L slip angle");
    let defl_s = channel(&rs, "HMMWV", "wheel 1L tire deflection");

    let mut lat_small_n = 0usize;
    let mut max_lat_err = 0.0_f64;
    let mut max_abs_alpha = 0.0_f64;
    for k in 0..rs.time.len() {
        if rs.time[k] < 0.35 || speed_s[k] < 3.5 || fz_s[k] < 1000.0 {
            continue;
        }
        max_abs_alpha = max_abs_alpha.max(alp_s[k].abs());
        let kap_loaded = (1.0 + kap_s[k]) * (1.0 - defl_s[k] / FIALA_R0) - 1.0;
        let (_, fy_ref) = fiala_closed_form(kap_loaded, alp_s[k], fz_s[k], MU_ROAD);
        let scale = (MU_ROAD * fz_s[k]).max(1000.0);
        max_lat_err = max_lat_err.max((fy_s[k] - fy_ref).abs() / scale);
        if alp_s[k].abs() > 0.01 && alp_s[k].abs() < 0.04 {
            let c_alpha_meas = -fy_s[k] / alp_s[k].tan();
            // Slight cubic roll-off at 0.03 rad is ~5 %, so compare directly with exact Fiala slope + bound C_α.
            assert!(
                c_alpha_meas > 38_000.0 && c_alpha_meas < 52_000.0,
                "Fiala small-slip cornering stiffness {c_alpha_meas:.0} N/rad vs C_α = 50 000 N/rad"
            );
            lat_small_n += 1;
        }
    }
    assert!(lat_small_n >= 3, "Fiala steering sweep must sample small slip angles (got {lat_small_n})");
    assert!(max_abs_alpha > 0.08, "Fiala steering sweep must reach > 0.08 rad slip angle (got {max_abs_alpha:.3})");
    assert!(
        max_lat_err < 0.03,
        "Fiala lateral curve max error {:.2}% of μ·Fz > 3%",
        100.0 * max_lat_err
    );
}

#[test]
fn pacejka89_tire_curves_match_magic_formula_closed_form() {
    if crate::common::skip_if_slow("long run") {
        return;
    }

    let row = ("vehicle_wheeled", "tire", "Pacejka 89");

    // 1. Longitudinal braking sweep
    let rb = run(&hmmwv_tire_sweep(row, false), 0);
    let speed_b = channel(&rb, "HMMWV", "speed");
    let fx_b = channel(&rb, "HMMWV", "wheel 1L tire force Fx");
    let fz_b = channel(&rb, "HMMWV", "wheel 1L tire force Fz");
    let kap_b = channel(&rb, "HMMWV", "wheel 1L longitudinal slip");
    let alp_b = channel(&rb, "HMMWV", "wheel 1L slip angle");
    let cam_b = channel(&rb, "HMMWV", "wheel 1L camber angle");

    let mut n_checked = 0usize;
    let mut max_err = 0.0_f64;
    let mut peak_ratio_max = 0.0_f64;
    for k in 0..rb.time.len() {
        // Above 3.5 m/s, Pac89 low-speed Coulomb blend frblend == 1.0 identically.
        if rb.time[k] < 0.35 || speed_b[k] < 3.5 || fz_b[k] < 1000.0 {
            continue;
        }
        let (fx_ref, _, _, dx_peak, _, _) = pac89_closed_form(kap_b[k], alp_b[k], cam_b[k], fz_b[k], MU_ROAD);
        max_err = max_err.max((fx_b[k] - fx_ref).abs() / dx_peak.abs().max(1000.0));
        peak_ratio_max = peak_ratio_max.max(fx_b[k].abs() / dx_peak.abs().max(1.0));
        n_checked += 1;
    }
    assert!(n_checked >= 20, "Pac89 braking sweep needs >= 20 samples above 3.5 m/s (got {n_checked})");
    assert!(
        max_err < 0.03,
        "Pac89 longitudinal Magic Formula max error {:.2}% of D_x > 3%",
        100.0 * max_err
    );
    assert!(
        peak_ratio_max > 0.70 && peak_ratio_max <= 1.03,
        "Pac89 peak longitudinal force ratio |Fx|/D_x = {peak_ratio_max:.3} outside (0.70, 1.03]"
    );

    // 2. Lateral steering sweep
    let rs = run(&hmmwv_tire_sweep(row, true), 0);
    let speed_s = channel(&rs, "HMMWV", "speed");
    let fy_s = channel(&rs, "HMMWV", "wheel 1L tire force Fy");
    let fz_s = channel(&rs, "HMMWV", "wheel 1L tire force Fz");
    let kap_s = channel(&rs, "HMMWV", "wheel 1L longitudinal slip");
    let alp_s = channel(&rs, "HMMWV", "wheel 1L slip angle");
    let cam_s = channel(&rs, "HMMWV", "wheel 1L camber angle");

    let mut n_lat = 0usize;
    let mut max_lat_err = 0.0_f64;
    let mut max_alpha = 0.0_f64;
    for k in 0..rs.time.len() {
        if rs.time[k] < 0.35 || speed_s[k] < 3.5 || fz_s[k] < 1000.0 {
            continue;
        }
        max_alpha = max_alpha.max(alp_s[k].abs());
        let (_, fy_ref, _, _, _, dy_peak) = pac89_closed_form(kap_s[k], alp_s[k], cam_s[k], fz_s[k], MU_ROAD);
        max_lat_err = max_lat_err.max((fy_s[k] - fy_ref).abs() / dy_peak.abs().max(1000.0));
        n_lat += 1;
    }
    assert!(n_lat >= 20 && max_alpha > 0.06, "Pac89 steering sweep insufficient: n={n_lat}, max_alpha={max_alpha:.3}");
    assert!(
        max_lat_err < 0.03,
        "Pac89 lateral Magic Formula max error {:.2}% of D_y > 3%",
        100.0 * max_lat_err
    );
}

#[test]
fn pacejka02_tmeasy_tmsimple_and_rigid_mesh_tire_stiffness_and_friction_limits() {
    if crate::common::skip_if_slow("long run") {
        return;
    }

    // 1. Pacejka 02: verify small-slip longitudinal & cornering stiffness and peak friction against HMMWV_Pac02Tire.tir.
    {
        const FZ0_PRIME: f64 = 35_000.0 * 0.580_904_846; // FNOMIN * LFZO = 20 331.67 N
        let rb = run(&hmmwv_tire_sweep(("vehicle_wheeled", "tire", "Pacejka 02"), false), 0);
        let fx = channel(&rb, "HMMWV", "wheel 1L tire force Fx");
        let fz = channel(&rb, "HMMWV", "wheel 1L tire force Fz");
        let kap = channel(&rb, "HMMWV", "wheel 1L longitudinal slip");
        let speed = channel(&rb, "HMMWV", "speed");
        let mut lin_ok = 0usize;
        for k in 0..rb.time.len() {
            if rb.time[k] < 0.35 || speed[k] < 3.5 || fz[k] < 2000.0 {
                continue;
            }
            let dfz = (fz[k] - FZ0_PRIME) / FZ0_PRIME;
            let mu_x = (0.77751 - 0.24431 * dfz) * (MU_ROAD / MU_0);
            let k_xk = fz[k] * (14.848 - 9.8161 * dfz) * (0.15818 * dfz).exp();
            assert!(
                fx[k].abs() <= 1.08 * mu_x * fz[k],
                "Pac02 |Fx| = {:.0} N exceeds μ_x·Fz = {:.0} N",
                fx[k].abs(),
                mu_x * fz[k]
            );
            if kap[k].abs() > 0.004 && kap[k].abs() < 0.02 {
                let slope = fx[k] / kap[k];
                assert_rel_close(slope, k_xk, 0.15, "Pac02 longitudinal small-slip stiffness K_xκ");
                lin_ok += 1;
            }
        }
        assert!(lin_ok >= 2, "Pac02 braking sweep must sample small-slip linear zone (got {lin_ok})");

        let rs = run(&hmmwv_tire_sweep(("vehicle_wheeled", "tire", "Pacejka 02"), true), 0);
        let fy = channel(&rs, "HMMWV", "wheel 1L tire force Fy");
        let fz_s = channel(&rs, "HMMWV", "wheel 1L tire force Fz");
        let alp = channel(&rs, "HMMWV", "wheel 1L slip angle");
        let speed_s = channel(&rs, "HMMWV", "speed");
        let mut lat_ok = 0usize;
        for k in 0..rs.time.len() {
            if rs.time[k] < 0.35 || speed_s[k] < 3.5 || fz_s[k] < 2000.0 {
                continue;
            }
            let dfz = (fz_s[k] - FZ0_PRIME) / FZ0_PRIME;
            let mu_y = (0.73957 - 0.075004 * dfz) * (MU_ROAD / MU_0);
            let k_ya = (10.289 * FZ0_PRIME * (2.0 * (fz_s[k] / (3.3343 * FZ0_PRIME)).atan()).sin()).abs();
            assert!(
                fy[k].abs() <= 1.12 * mu_y * fz_s[k],
                "Pac02 |Fy| = {:.0} N exceeds μ_y·Fz = {:.0} N",
                fy[k].abs(),
                mu_y * fz_s[k]
            );
            if alp[k].abs() > 0.008 && alp[k].abs() < 0.035 {
                // Account for the HMMWV_Pac02Tire.tir ply-steer/conicity shifts Shy and Svy
                // (PHY1 = 0.0056509, PHY2 = -0.0020257, PVY1 = 0.015216, PVY2 = -0.010365).
                let shy = 0.005_650_9 - 0.002_025_7 * dfz;
                let svy = fz_s[k] * (0.015_216 - 0.010_365 * dfz);
                let slope = (fy[k] + svy) / (-alp[k] + shy);
                assert_rel_close(slope, k_ya, 0.15, "Pac02 lateral small-slip stiffness K_yα");
                lat_ok += 1;
            }
        }
        assert!(lat_ok >= 2, "Pac02 steering sweep must sample small slip angles (got {lat_ok})");
    }

    // 2. TMeasy & TMsimple: force curves against the closed-form template curves. The slips of the tire models follow
    // from the reported ones: sx = kappa / (1 + kappa) (the reported kappa uses the effective rolling radius R_eff, so
    // omega R_eff = vx (1 + kappa)) and sy = -tan(alpha) / (1 + kappa) (vsy = vx tan(alpha), vta = omega R_eff).
    // The comparison is pointwise over the whole sweep (adhesion branch, peak and the fall-off to sliding), at
    // 0.5 % of the direction-dependent peak force (measured maximum 2.2e-3, i.e. 2.3 times below the limit): the template evaluates its slips from the previous step's
    // radius R_eff (one-step lag at dt = 2 ms, below 0.5 % of the slip) and the reported vertical force is read
    // at the same output step as the tangential force. The longitudinal stiffness, the cornering stiffness and the
    // Coulomb saturation are therefore all fixed by the template, not only bounded.
    for tire in ["TMeasy", "TMsimple"] {
        let closed = |sx: f64, sy: f64, fz: f64| -> (f64, f64, f64) {
            let muscale = MU_ROAD / MU_0;
            if tire == "TMeasy" { tmeasy_closed_form(sx, sy, fz, muscale) } else { tmsimple_closed_form(sx, sy, fz, muscale) }
        };
        let rb = run(&hmmwv_tire_sweep(("vehicle_wheeled", "tire", tire), false), 0);
        let fx = channel(&rb, "HMMWV", "wheel 1L tire force Fx");
        let fy_b = channel(&rb, "HMMWV", "wheel 1L tire force Fy");
        let fz = channel(&rb, "HMMWV", "wheel 1L tire force Fz");
        let kap = channel(&rb, "HMMWV", "wheel 1L longitudinal slip");
        let alp_b = channel(&rb, "HMMWV", "wheel 1L slip angle");
        let speed = channel(&rb, "HMMWV", "speed");
        let mut max_util_x = 0.0_f64;
        let (mut n_lin, mut n_all) = (0usize, 0usize);
        let (mut dev_x, mut dev_peak_x) = (0.0_f64, 0.0_f64);
        for k in 0..rb.time.len() {
            // wheel speed above the 3 m/s end of the low-speed friction blend, and a loaded tire
            if rb.time[k] < 0.35 || speed[k] < 4.0 || fz[k] < 1000.0 {
                continue;
            }
            let (sx, sy) = (kap[k] / (1.0 + kap[k]), -alp_b[k].tan() / (1.0 + kap[k]));
            let (rx, ry, fpeak) = closed(sx, sy, fz[k]);
            let (ex, ey) = ((fx[k] - rx).abs() / fpeak, (fy_b[k] - ry).abs() / fpeak);
            dev_x = dev_x.max(ex).max(ey);
            let util = fx[k].abs() / (MU_ROAD * fz[k]);
            max_util_x = max_util_x.max(util);
            // Coulomb saturation: the tangential force never exceeds the peak of the template curve
            dev_peak_x = dev_peak_x.max(fx[k].hypot(fy_b[k]) / fpeak);
            n_all += 1;
            if kap[k].abs() > 0.005 && kap[k].abs() < 0.03 {
                n_lin += 1;
            }
        }
        crate::common::measure(&format!("{}_brake_dev_max", tire.to_lowercase()), dev_x, 0.0);
        crate::common::measure(&format!("{}_brake_peak_ratio_max", tire.to_lowercase()), dev_peak_x, 1.0);
        crate::common::measure(&format!("{}_brake_util_max", tire.to_lowercase()), max_util_x, f64::NAN);
        assert!(n_lin >= 3 && n_all >= 20, "{tire}: braking sweep must sample the linear range (n_lin = {n_lin}, n_all = {n_all})");
        assert!(max_util_x > 0.40, "{tire}: braking sweep insufficient (max_util = {max_util_x:.2})");
        assert!(dev_x <= 0.005, "{tire}: braking force deviates from the template curve by {:.1} % of the peak", 100.0 * dev_x);
        assert!(dev_peak_x <= 1.005, "{tire}: tangential force exceeds the template peak by {:.1} %", 100.0 * (dev_peak_x - 1.0));

        let rs = run(&hmmwv_tire_sweep(("vehicle_wheeled", "tire", tire), true), 0);
        let fy = channel(&rs, "HMMWV", "wheel 1L tire force Fy");
        let fx_s = channel(&rs, "HMMWV", "wheel 1L tire force Fx");
        let fz_s = channel(&rs, "HMMWV", "wheel 1L tire force Fz");
        let alp = channel(&rs, "HMMWV", "wheel 1L slip angle");
        let kap_s = channel(&rs, "HMMWV", "wheel 1L longitudinal slip");
        let speed_s = channel(&rs, "HMMWV", "speed");
        let (mut n_lat_lin, mut n_lat) = (0usize, 0usize);
        let (mut dev_y, mut dev_peak_y) = (0.0_f64, 0.0_f64);
        for k in 0..rs.time.len() {
            if rs.time[k] < 0.35 || speed_s[k] < 4.0 || fz_s[k] < 1000.0 {
                continue;
            }
            let (sx, sy) = (kap_s[k] / (1.0 + kap_s[k]), -alp[k].tan() / (1.0 + kap_s[k]));
            let (rx, ry, fpeak) = closed(sx, sy, fz_s[k]);
            let (ex, ey) = ((fx_s[k] - rx).abs() / fpeak, (fy[k] - ry).abs() / fpeak);
            dev_y = dev_y.max(ex).max(ey);
            dev_peak_y = dev_peak_y.max(fx_s[k].hypot(fy[k]) / fpeak);
            n_lat += 1;
            if alp[k].abs() > 0.01 && alp[k].abs() < 0.04 {
                n_lat_lin += 1;
            }
        }
        crate::common::measure(&format!("{}_steer_dev_max", tire.to_lowercase()), dev_y, 0.0);
        crate::common::measure(&format!("{}_steer_peak_ratio_max", tire.to_lowercase()), dev_peak_y, 1.0);
        assert!(n_lat_lin >= 3 && n_lat >= 20, "{tire}: steering sweep must sample the linear range (n_lat_lin = {n_lat_lin}, n_lat = {n_lat})");
        assert!(dev_y <= 0.005, "{tire}: steering force deviates from the template curve by {:.1} % of the peak", 100.0 * dev_y);
        assert!(dev_peak_y <= 1.005, "{tire}: tangential force exceeds the template peak by {:.1} %", 100.0 * (dev_peak_y - 1.0));
    }

    // 3. Rigid and Rigid mesh tires: carry vehicle weight and brake within Coulomb friction limit.
    for row in [("vehicle_wheeled", "tire", "Rigid"), ("vehicle_wheeled", "tire", "Rigid mesh")] {
        let tire = row.2;
        let mut p = hmmwv_tire_sweep(row, false);
        // Use 8 m/s and 5 ms output sampling so faceted Rigid mesh impacts do not bounce airborne
        // or alias the time-averaged vertical load and instantaneous Coulomb friction check.
        if let Some(veh) = p.components.iter_mut().find(|c| c.name == "HMMWV") {
            veh.params.insert("init_speed".into(), n(8.0));
        }
        p.study.t_end = 1.5;
        p.study.dt = 1e-3;
        p.study.out_dt = 5e-3;
        let r = run(&p, 0);
        let sp = channel(&r, "HMMWV", "speed");
        let fz_sum = channel(&r, "Road", "vertical load (sum of tire Fz)");
        let fx_sum = channel(&r, "Road", "tire force Fx (sum)");
        assert!(*sp.last().unwrap() < sp[0] - 2.0, "{tire}: braking must decelerate vehicle from 8 m/s");
        let i0 = r.time.iter().position(|&t| t >= 0.2 - 1e-9).unwrap();
        let fz_mean = fz_sum[i0..].iter().sum::<f64>() / (fz_sum.len() - i0) as f64;
        assert_rel_close(fz_mean, 2577.0 * 9.81, 0.05, &format!("{tire}: mean vertical load ≈ m·g"));
        let mean_fx = fx_sum[i0..].iter().map(|v| v.abs()).sum::<f64>() / (fx_sum.len() - i0) as f64;
        assert!(mean_fx > 4000.0, "{tire}: mean braking |ΣFx| = {mean_fx:.0} N too small");
        for k in i0..r.time.len() {
            if fz_sum[k] > 1000.0 {
                let util = fx_sum[k].abs() / (MU_ROAD * fz_sum[k]);
                assert!(
                    util <= 1.05,
                    "{tire}: instantaneous |ΣFx|/(μ·ΣFz) = {util:.3} exceeds Coulomb limit at t = {:.3} s",
                    r.time[k]
                );
            }
        }
    }
}

#[test]
fn fe_ancf_tire_rolls_and_supports_vertical_load() {
    // Deformable FE tires take ~1 s per 0.5 ms step for a full HMMWV, so run a brief 0.025 s check
    // (establishing ground contact around t = 0.017 s) and gate with OMP_SKIP_SLOW.
    if crate::common::skip_if_slow("long run") {
        return;
    }
    let mut bld = B::new("hmmwv_ancf_tire", "");
    let row = ("vehicle_wheeled", "tire", "ANCF shell");
    let v = bld.add(
        row.0,
        "HMMWV",
        300.0,
        100.0,
        &[
            ("model", ch("HMMWV (full)")),
            (row.1, ch(row.2)),
            ("engine", ch("Simple")),
            ("transmission", ch("Automatic (simple map)")),
            ("drive", ch("Simple")),
            ("brake", ch("Simple")),
            ("init_pos", v3(0.0, 0.0, 0.52)),
            ("init_speed", n(5.0)),
        ],
    );
    // Match terrain contact Young's modulus to HMMWV_ANCFTire::m_Young (2.0e6 Pa) so SMC contact
    // on the thin ANCF shell converges cleanly with HHT at dt = 0.5 ms.
    let t = bld.add(
        "vehicle_terrain",
        "Road",
        100.0,
        250.0,
        &[("type", ch("Flat rigid")), ("young", n(2.0e6))],
    );
    let d = bld.add(
        "vehicle_driver",
        "Driver",
        500.0,
        250.0,
        &[("throttle", f(FnSpec::Const { v: 0.0 })), ("braking", f(FnSpec::Const { v: 0.0 }))],
    );
    bld.con(t, "vehicle", v, "systems");
    bld.con(d, "vehicle", v, "systems");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.integrator = Integrator::Hht;
    p.study.t_end = 0.025;
    p.study.dt = 5e-4;
    p.study.out_dt = 5e-3;
    p.study.solver_qr = true;

    let r = run(&p, 0);
    let sp = last(&r, "HMMWV", "speed");
    let z = last(&r, "HMMWV", "position z");
    let fz = channel(&r, "Road", "vertical load (sum of tire Fz)");
    let max_fz = fz.iter().copied().fold(0.0_f64, f64::max);
    assert!(sp.is_finite() && sp > 3.0 && sp < 7.0, "ANCF tire speed {sp} m/s");
    assert!(z.is_finite() && z > 0.2 && z < 0.8, "ANCF tire chassis z {z} m");
    assert!(max_fz > 10_000.0, "ANCF tire must engage ground and support vertical load (max ΣFz = {max_fz:.0} N)");
}
