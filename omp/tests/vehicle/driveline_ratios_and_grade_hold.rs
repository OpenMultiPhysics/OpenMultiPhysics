//! Vehicle driveline gear ratios and coast-down / holding on a grade:
//!
//! 1. **Engine-to-wheel speed ratio per gear** (`HMMWV (full)`, `Simple` engine,
//!    `Automatic (simple map)` transmission, `AWD` shafts driveline, `TMeasy` tires):
//!    * Forward gear ratios of `HMMWV_AutomaticTransmissionSimpleMap`:
//!      r_g = [0.1708, 0.2791, 0.4218, 0.6223, 1.0173, 1.5361] (ω_driveshaft / ω_engine = r_g).
//!    * Conical final-drive ratio of `HMMWV_Driveline4WD`: r_con = 0.2 (ω_wheel / ω_driveshaft = 0.2).
//!    * In every forward gear visited during full-throttle acceleration:
//!        ω_driveshaft / ω̄_wheel = 1 / r_con = 5.0,
//!        ω_engine / ω_driveshaft = 1 / r_g,
//!        ω_engine / ω̄_wheel = 5.0 / r_g.
//! 2. **Coast-down and brake hold on a 5° grade** (`HMMWV (full)`, `Simple` engine with zero
//!    engine braking at throttle = 0, `Simple` driveline, `Fiala` tires with rolling-resistance
//!    parameter c = 0.015 m, zero aerodynamic drag C_d = 0):
//!    * The Fiala tire follows the ADAMS convention: the rolling-resistance parameter is a moment arm
//!      with units of length, M_y = −c · F_z · sign(ω) (c in metres, 15 mm for this tire; active once the
//!      contact speed exceeds 0.5 m/s). The equivalent drag force at the contact is c · F_z / R_eff.
//!      Energy balance of the rolling vehicle with total vertical load F_z = m g, rotating wheel mass
//!      m_rot = Σ I_w / R_eff² and the loaded rolling radius R_eff = v / ω of the wheels:
//!        (m + m_rot) v dv/dt = −c m g v / R_eff, so
//!        a_flat = −(m / (m + m_rot)) · (c / R_eff) · g                              (about −0.30 m/s²).
//!    * Downhill grade θ = 5° (OBJ terrain mesh z = −x·tan θ, vehicle rolling along +X): the normal load is
//!      m g cos θ, so
//!        a_down = (m / (m + m_rot)) · g · (sin θ − (c / R_eff) · cos θ).
//!      Asserted against the closed form and against the flat coast-down measured in the same model
//!      (a_down − a_flat · cos θ = (m / (m + m_rot)) · g · sin θ).
//!    * Grade hold: parked from rest on the 5° grade with full brakes (`braking = 1.0`), the vehicle
//!      holds stationary (|v| < 0.05 m/s).

use crate::common::*;
use omp::model::SteppingMode;

const G: f64 = 9.81;
const WHEELS: [&str; 4] = ["wheel 1L", "wheel 1R", "wheel 2L", "wheel 2R"];
const HMMWV_FWD_RATIOS: [f64; 6] = [0.1708, 0.2791, 0.4218, 0.6223, 1.0173, 1.5361];
const HMMWV_CONICAL_RATIO: f64 = 0.2;

#[test]
fn driveline_engine_to_wheel_speed_ratio_matches_every_gear() {
    if crate::common::skip_if_slow("long run") {
        return;
    }

    let mut bld = B::new("hmmwv_gear_ratios", "");
    let v = bld.add(
        "vehicle_wheeled",
        "HMMWV",
        300.0,
        100.0,
        &[
            ("model", ch("HMMWV (full)")),
            ("tire", ch("TMeasy")),
            ("engine", ch("Simple")),
            ("transmission", ch("Automatic (simple map)")),
            ("drive", ch("AWD")),
            ("brake", ch("Simple")),
            ("cd", n(0.0)),
            ("init_pos", v3(0.0, 0.0, 0.62)),
            ("init_speed", n(0.0)),
        ],
    );
    let t = bld.add(
        "vehicle_terrain",
        "Road",
        100.0,
        250.0,
        &[("type", ch("Flat rigid")), ("length", n(600.0)), ("width", n(40.0))],
    );
    let d = bld.add(
        "vehicle_driver",
        "Driver",
        500.0,
        250.0,
        &[
            ("type", ch("Open-loop inputs")),
            ("throttle", f(FnSpec::Table { pts: vec![[0.0, 0.0], [0.5, 1.0], [20.0, 1.0]] })),
            ("steering", f(FnSpec::Const { v: 0.0 })),
            ("braking", f(FnSpec::Const { v: 0.0 })),
        ],
    );
    bld.con(t, "vehicle", v, "systems");
    bld.con(d, "vehicle", v, "systems");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.t_end = 14.0;
    p.study.dt = 2e-3;
    p.study.out_dt = 0.05;
    p.study.solver_qr = true;

    let r = run(&p, 0);
    let gear = channel(&r, "HMMWV", "gear");
    let w_eng = channel(&r, "HMMWV", "engine speed");
    let w_ds = channel(&r, "HMMWV", "driveshaft speed");
    let w_wheels: Vec<Vec<f64>> = WHEELS.iter().map(|w| channel(&r, "HMMWV", &format!("{w} angular speed"))).collect();

    let mut gears_checked: std::collections::BTreeSet<usize> = Default::default();
    let n = r.time.len();
    for k in 2..n.saturating_sub(2) {
        let g = gear[k].round() as usize;
        if g < 1 || g > HMMWV_FWD_RATIOS.len() {
            continue;
        }
        // Skip samples immediately adjacent to a gear shift.
        if gear[k - 2].round() as usize != g || gear[k + 2].round() as usize != g {
            continue;
        }
        let w_bar = w_wheels.iter().map(|c| c[k]).sum::<f64>() / 4.0;
        // ChPowertrainAssembly::Synchronize feeds the previous step's transmission motorshaft speed
        // into the engine before updating the transmission, and DoStepDynamics then advances
        // driveshaft speed by h, so reported engine speed lags driveshaft speed by 2·dt (4 ms).
        // Skip the very start of the gear-1 throttle ramp (w_ds < 20 rad/s) where 2·dt·(dω/dt)/ω > 2%.
        if w_bar < 3.0 || w_ds[k].abs() < 20.0 {
            continue;
        }
        let r_g = HMMWV_FWD_RATIOS[g - 1];
        let ds_over_w = w_ds[k].abs() / w_bar;
        let eng_over_ds = w_eng[k].abs() / w_ds[k].abs();
        let eng_over_w = w_eng[k].abs() / w_bar;

        assert_rel_close(ds_over_w, 1.0 / HMMWV_CONICAL_RATIO, 0.02, &format!("gear {g}: ω_ds / ω_wheel"));
        assert_rel_close(eng_over_ds, 1.0 / r_g, 0.02, &format!("gear {g}: ω_engine / ω_ds"));
        assert_rel_close(eng_over_w, 1.0 / (r_g * HMMWV_CONICAL_RATIO), 0.02, &format!("gear {g}: ω_engine / ω_wheel"));
        gears_checked.insert(g);
    }
    assert!(
        gears_checked.len() >= 3,
        "expected HMMWV acceleration to verify at least 3 forward gears, verified {gears_checked:?}"
    );
}

/// Least-squares acceleration slope dv/dt [m/s²] over `[t0, t1]`.
fn slope_in(t: &[f64], v: &[f64], t0: f64, t1: f64) -> f64 {
    let pts: Vec<(f64, f64)> = t.iter().zip(v).filter(|&(&ti, _)| ti >= t0 && ti <= t1).map(|(&a, &b)| (a, b)).collect();
    assert!(pts.len() >= 20, "too few samples in [{t0}, {t1}]");
    let n = pts.len() as f64;
    let mt = pts.iter().map(|p| p.0).sum::<f64>() / n;
    let mv = pts.iter().map(|p| p.1).sum::<f64>() / n;
    let num: f64 = pts.iter().map(|p| (p.0 - mt) * (p.1 - mv)).sum();
    let den: f64 = pts.iter().map(|p| (p.0 - mt).powi(2)).sum();
    num / den
}

#[test]
fn coast_down_on_grade_and_grade_hold() {
    if crate::common::skip_if_slow("long run") {
        return;
    }

    // Build a 2-triangle OBJ mesh sloping downhill along +X at θ = 5°: z(x) = −x·tan(θ).
    let theta = 5.0_f64.to_radians();
    let (l_half, w_half, tn) = (180.0_f64, 30.0_f64, theta.tan());
    let obj = format!(
        "v {} {} {}\nv {} {} {}\nv {} {} {}\nv {} {} {}\nf 1 2 3\nf 1 3 4\n",
        -l_half, -w_half, l_half * tn,
        l_half, -w_half, -l_half * tn,
        l_half, w_half, -l_half * tn,
        -l_half, w_half, l_half * tn,
    );
    let obj_path = std::env::temp_dir().join(format!("omp_grade_5deg_{}.obj", std::process::id()));
    std::fs::write(&obj_path, obj).expect("write grade OBJ mesh");
    let obj_str = obj_path.to_string_lossy().to_string();

    let build_coast = |grade_obj: Option<&str>, v0: f64, braking: f64, t_end: f64| -> Project {
        let mut bld = B::new("hmmwv_grade", "");
        let v = bld.add(
            "vehicle_wheeled",
            "HMMWV",
            300.0,
            100.0,
            &[
                ("model", ch("HMMWV (full)")),
                ("tire", ch("Fiala")),
                ("engine", ch("Simple")),
                ("transmission", ch("Automatic (simple map)")),
                ("drive", ch("Simple")),
                ("brake", ch("Shafts")),
                ("cd", n(0.0)),
                ("init_pos", v3(0.0, 0.0, 0.62)),
                ("init_speed", n(v0)),
            ],
        );
        let t = match grade_obj {
            Some(path) => bld.add(
                "vehicle_terrain",
                "Grade",
                100.0,
                250.0,
                &[("type", ch("Rigid mesh (OBJ)")), ("file", Value::Text(path.to_string())), ("friction", n(0.9))],
            ),
            None => bld.add(
                "vehicle_terrain",
                "Grade",
                100.0,
                250.0,
                &[("type", ch("Flat rigid")), ("length", n(300.0)), ("width", n(40.0)), ("friction", n(0.9))],
            ),
        };
        let d = bld.add(
            "vehicle_driver",
            "Driver",
            500.0,
            250.0,
            &[
                ("type", ch("Open-loop inputs")),
                ("throttle", f(FnSpec::Const { v: 0.0 })),
                ("steering", f(FnSpec::Const { v: 0.0 })),
                ("braking", f(FnSpec::Const { v: braking })),
            ],
        );
        bld.con(t, "vehicle", v, "systems");
        bld.con(d, "vehicle", v, "systems");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.t_end = t_end;
        p.study.dt = 2e-3;
        p.study.out_dt = 0.02;
        p.study.solver_qr = true;
        p
    };

    // 1. Flat-ground coast-down from 8 m/s (isolates the Fiala rolling-resistance moment arm c = 0.015 m).
    let r_flat = run(&build_coast(None, 8.0, 0.0, 4.0), 0);
    let sp_flat = channel(&r_flat, "HMMWV", "speed");
    let fz_flat = channel(&r_flat, "Grade", "vertical load (sum of tire Fz)");
    let om_flat = channel(&r_flat, "HMMWV", "wheel 1L angular speed");
    let i_sel = r_flat.time.iter().position(|&t| t >= 1.5 - 1e-9).unwrap();
    let m_static = fz_flat[i_sel..].iter().sum::<f64>() / (fz_flat.len() - i_sel) as f64 / G;
    let r_eff = sp_flat[i_sel] / om_flat[i_sel];
    // Four rotating wheels (spindle 0.0735 + wheel 0.6243 + Fiala tire 6.69 kg·m² per wheel).
    let m_rot = 4.0 * (0.07352 + 0.6243 + 6.69) / (r_eff * r_eff);
    let mass_factor = m_static / (m_static + m_rot);

    let a_flat = slope_in(&r_flat.time, &sp_flat, 1.0, 3.8);
    // HMMWV_FialaTire.json "Rolling Resistance" = 0.015 m: ADAMS Fiala convention, M_y = -c F_z (moment arm in
    // metres), i.e. a drag force c F_z / R_eff at the contact with R_eff the loaded rolling radius v / omega.
    let c_arm = 0.015_f64;
    let a_flat_ref = -mass_factor * G * c_arm / r_eff;
    // Tolerance 8 %: R_eff is the kinematic radius v / omega at one sample, the mean load is the average of the
    // tire-force sum over 1.5-4 s, the slope is a least-squares fit over 2.8 s of a decelerating run, and the
    // small longitudinal slip force of the decelerating wheels is neglected in the energy balance.
    crate::common::measure("a_flat", a_flat, a_flat_ref);
    crate::common::measure("r_eff", r_eff, 0.457);
    crate::common::measure("mass_factor", mass_factor, f64::NAN);
    // measured -5.4 %: the drag is larger than the closed form, which neglects the longitudinal slip force of the
    // decelerating wheels and uses R_eff = v / omega at one sample; 8 % is 1.5 times this deviation
    assert_rel_close(a_flat, a_flat_ref, 0.08, "flat coast-down a_flat vs -m/(m+m_rot) (c / R_eff) g");

    // 2. Downhill 5° grade coast-down from 4 m/s: a_down = mass_factor * g * sin(θ) + a_flat * cos(θ).
    let r_down = run(&build_coast(Some(&obj_str), 4.0, 0.0, 4.5), 0);
    let sp_down = channel(&r_down, "HMMWV", "speed");
    let a_down = slope_in(&r_down.time, &sp_down, 1.2, 4.2);

    let a_grav_only = mass_factor * G * theta.sin();
    let a_down_from_flat = a_grav_only + a_flat * theta.cos();
    assert!(
        a_down > 0.3,
        "downhill 5° coast must accelerate (g·sin 5° = {:.3} m/s² > rolling resistance), got {a_down:.4} m/s²",
        G * theta.sin()
    );
    assert_rel_close(a_down, a_down_from_flat, 0.06, "downhill coast a_down vs m/m_eff·g·sin(θ) + a_flat·cos(θ)");
    let a_down_ref = mass_factor * G * (theta.sin() - c_arm / r_eff * theta.cos());
    crate::common::measure("a_down", a_down, a_down_ref);
    // measured -3.7 % (the same drag excess; 6 % is 1.6 times the deviation)
    assert_rel_close(a_down, a_down_ref, 0.06, "downhill coast a_down vs m/m_eff g (sin(θ) - (c / R_eff) cos(θ))");

    // 3. Grade hold: parked from rest on the 5° grade with full brakes (`braking = 1.0`).
    let r_hold = run(&build_coast(Some(&obj_str), 0.0, 1.0, 2.5), 0);
    let sp_hold = channel(&r_hold, "HMMWV", "speed");
    let x_hold = channel(&r_hold, "HMMWV", "position x");
    let v_end = sp_hold.last().unwrap().abs();
    let dx = (x_hold.last().unwrap() - x_hold[0]).abs();
    assert!(v_end < 0.05, "grade hold: vehicle crept at {v_end:.4} m/s under full brakes");
    assert!(dx < 0.15, "grade hold: vehicle drifted {dx:.4} m under full brakes");

    let _ = std::fs::remove_file(&obj_path);
}
