//! Track shoe tension of a tracked vehicle (`ChTrackAssembly::GetTrackShoeTension`): the M113
//! settled at rest on flat rigid ground (gentle initial contact `z = 0.68 m`, brakes held) carries
//! static track tension set by the translational idler tensioner spring equilibrium
//! (`M113_Idler::m_tensioner_f = 20 kN`, `m_tensioner_k = 1.0 MN/m`, `m_tensioner_l0 = 0.75 m`,
//! `M113_TrackShoeSinglePin::m_shoe_pitch = 0.154 m`).
//!
//! Quantitative idler-spring / two-strand equilibrium derivation (Wong, *Theory of Ground Vehicles*,
//! Ch. 2):
//! - The idler is pushed aft by the horizontal tensioner force `F_tens = F_0 + k * (l_0 - L)` and
//!   pulled forward by the upper horizontal track strand (`cos(0) = 1`) and the lower strand rising from
//!   road wheel #5 to the idler at the angle `theta_low`:
//!     `F_tens = T * (1 + cos(theta_low))`
//!   The lower strand is the outer tangent below road wheel #5 (centre x = -3.322 m, z = -0.215 m, radius 0.305 m)
//!   and the idler wheel (centre x = -3.95 m, z = -0.12 m, radius 0.255 m) of the M113 template: the centre line
//!   rises by atan(0.095 / 0.628) = 8.6 deg and the different radii tilt the tangent back by
//!   asin(0.05 / 0.635) = 4.5 deg, so `theta_low = 4 deg` at the design position; sag of the road-wheel arm under
//!   the static load raises the wheel centres and bounds the angle by about 17 deg.
//! - Because Chrono's M113 matches the real M113's staggered transverse torsion-bar hull, the left
//!   track has 63 shoes and the right track has 64 shoes over the same 3.95 m sprocket–idler span.
//!   Shortening the closed loop by one shoe pitch `p = 0.154 m` pulls the left idler inward by
//!   `delta_x = p / (1 + cos(theta_low))`, increasing tensioner force by `k * delta_x` and raising
//!   static track tension by:
//!     `Delta_T = T_L - T_R = k * p / (1 + cos theta_low)^2`
//!   which equals `38.5 kN` in the horizontal two-strand limit (`theta_low = 0`), `38.9 kN` at 8 deg and
//!   `40.3 kN` at 17 deg: the whole admissible angle range changes the differential by only +-2.4 % about
//!   the 8 deg value used here.
//! - The channel is the maximum over all shoes, sampled every 10 ms. At rest the shoes chatter on the sprocket, road
//!   wheels and idler: the maximum fluctuates by 20 to 30 % of its mean (standard deviation 28 kN on the left and
//!   20 kN on the right track in a 4 s run), so the window mean carries a sampling noise of about +-5 kN on the
//!   differential (five 0.7 to 1 s windows of one run give 37.7 to 46.6 kN) and, being the maximum of a fluctuating
//!   field, is biased upward from the equilibrium tension. The tolerance is 18 % of the 8 deg value (31.9 to 45.9 kN):
//!   2.4 % from the range of the lower-strand angle, about 12 % from the sampling noise of the window mean, and the
//!   remainder from the polygonal wrap of the shoes over the sprockets and the maximum-statistic bias.

use crate::common::*;

#[test]
fn vehicle_track_tension() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    let mut bld = B::new("M113 at rest", "");
    // Gentle ground contact z = 0.68 m with Shafts VI clutch brakes (avoids ChLinkLockBrake once-per-step
    // signum-torque chatter at rest) and Simple engine (zero torque at zero throttle)
    let v = bld.add(
        "vehicle_tracked",
        "M113",
        300.0,
        100.0,
        &[
            ("model", ch("M113")),
            ("engine", ch("Simple")),
            ("transmission", ch("Automatic (simple map)")),
            ("brake", ch("Shafts")),
            ("init_pos", v3(0.0, 0.0, 0.68)),
        ],
    );
    let t = bld.add(
        "vehicle_terrain",
        "Ground",
        100.0,
        250.0,
        &[("type", ch("Rigid box patch")), ("length", n(200.0)), ("width", n(200.0))],
    );
    let d = bld.add(
        "vehicle_driver",
        "Driver",
        500.0,
        250.0,
        &[
            ("steering", f(FnSpec::Const { v: 0.0 })),
            ("throttle", f(FnSpec::Const { v: 0.0 })),
            ("braking", f(FnSpec::Const { v: 1.0 })),
        ],
    );
    bld.con(t, "vehicle", v, "systems");
    bld.con(d, "vehicle", v, "systems");
    let mut p = bld.p;
    p.study.t_end = 1.5;
    // numerics of Chrono's demo_VEH_M113 (SMC tracks need fixed dt <= 0.5 ms with linearized implicit Euler)
    p.study.dt = 5e-4;
    p.study.out_dt = 0.01;
    p.study.max_iters = 800;
    p.study.substeps.mode = omp::model::SteppingMode::Fixed;
    p.study.integrator = Integrator::EulerImplicitLinearized;
    p.study.solver = Some(omp::model::LinearSolver::BarzilaiBorwein);
    let r = run(&p, 0);

    let tl = channel(&r, "M113", "max. track shoe tension L");
    let tr = channel(&r, "M113", "max. track shoe tension R");
    let k0 = r.time.iter().position(|&ti| ti >= 0.8).expect("settled window start");
    let n_pts = (tl.len() - k0) as f64;
    let l_mean = tl[k0..].iter().sum::<f64>() / n_pts;
    let r_mean = tr[k0..].iter().sum::<f64>() / n_pts;

    // 1. Quantitative idler-spring differential tension between 63-shoe L and 64-shoe R tracks:
    //    Delta_T = k_tens * p_shoe / (1 + cos(theta_low))^2 with theta_low = 8 deg (4 deg design position to about
    //    17 deg with arm sag), = 38.9 kN.
    let k_tens = 1.0e6_f64;
    let p_shoe = 0.154_f64;
    let wrap_factor = 1.0 + 8.0_f64.to_radians().cos();
    let dt_exact = k_tens * p_shoe / (wrap_factor * wrap_factor);
    let dt_got = l_mean - r_mean;
    crate::common::measure("tension_diff", dt_got, dt_exact);
    crate::common::measure("tension_diff_horizontal_limit", dt_got, k_tens * p_shoe / 4.0);
    crate::common::measure("tension_diff_17deg", dt_got, k_tens * p_shoe / (1.0 + 17.0_f64.to_radians().cos()).powi(2));
    crate::common::measure("tension_right", r_mean, f64::NAN);
    crate::common::measure("tension_left", l_mean, f64::NAN);
    assert!(
        rel(dt_got, dt_exact) < 0.18,
        "63-vs-64-shoe differential tension L-R = {dt_got:.0} N vs idler-spring equilibrium {dt_exact:.0} N (L={l_mean:.0} N, R={r_mean:.0} N)"
    );

    // 2. Settled right-track static tension lies strictly above the uncompressed idler preload floor
    //    F_0 / (1 + cos 8 deg) = 10.0 kN and below the nominal-position compressed ceiling
    //    (F_0 + k*(0.75 - 0.50)) / (1 + cos 8 deg) = 135.7 kN.
    let t_min_preload = 2.0e4 / wrap_factor;
    let t_max_nominal = (2.0e4 + k_tens * (0.75 - 0.50)) / wrap_factor;
    assert!(
        r_mean > t_min_preload && r_mean < t_max_nominal,
        "settled right-track tension {r_mean:.0} N outside idler equilibrium bounds [{t_min_preload:.0}, {t_max_nominal:.0}] N"
    );
    assert!(
        l_mean > r_mean && l_mean < 1.8e5,
        "settled left-track tension {l_mean:.0} N out of expected range above R={r_mean:.0} N"
    );
}
