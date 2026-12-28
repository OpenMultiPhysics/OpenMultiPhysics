//! Lattice-Boltzmann (`omp-lbm`) options that no other test selects by name: the five eroding wall faces of a droplet
//! set, its lumped droplet temperature, the seed region taken from a Geometry Asset, the detailed (element-wise
//! immersed boundary) coupling of a flexible plate, the Cantera-calibrated global reaction, the clockwise sense of a
//! rotor and the two resolved-blade rotor models. Every test is skipped without `omp-lbm` and a compute device (the
//! calibrated reaction also without Cantera).
//!
//! References (all open literature, derived here):
//!   * Finnie (1960), ductile erosion: for an impact angle `alpha` between the velocity and the wall with
//!     `tan(alpha) > K/6` the eroded volume of one parcel is `V = m v^2 cos^2(alpha) / (6 p psi)`.
//!   * d²-law with Spalding transfer number (Sirignano, Fluid Dynamics and Transport of Droplets and Sprays, Cambridge
//!     2010) and the lumped droplet energy balance `m c_l dT/dt = 2 pi d k_g (T_g - T) - mdot L_v`, which settles at the
//!     wet-bulb temperature.
//!   * Euler-Bernoulli cantilever under a uniform load, `delta = F L^3 / (8 E I)`.
//!   * Rankine-Froude momentum theory bound on the hover figure of merit, `FM <= 1` (Leishman, Principles of
//!     Helicopter Aerodynamics, 2nd ed., Cambridge 2006, sec. 2.2).
//!   * Newton's third law for the yaw reaction of a driven rotor on its mount, `I dw/dt = -Q`.

use crate::common::*;
use omp::library::Domain;

const R_GAS: f64 = 8.314_462_618;

/// Still-air chamber of 0.2 m (16 cells, no-slip walls, gravity off) centred on the origin that hosts droplet sets.
fn spray_chamber(bld: &mut B, t0: f64) -> u32 {
    let dom = bld.add(
        "cfd_domain",
        "Chamber",
        0.0,
        0.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(16)),
            ("fluid", ch("Custom")),
            ("rho", n(1.204)),
            ("nu", n(1.0e-3)),
            ("k", n(0.0257)),
            ("cp", n(1005.0)),
            ("beta", n(3.43e-3)),
            ("T0", n(t0)),
            ("gravity", b(false)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("init_flow", b(false)),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
            ("bc_z", ch("No-slip walls")),
            ("u_ref", n(0.625)),
            ("u_lat", n(0.1)),
            ("precision", ch("FP32")),
            ("frame_px", i(16)),
            ("vol_cells", i(0)),
        ],
    );
    bld.set_geom(dom, box_asset("Chamber", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    dom
}

fn transient(p: &mut Project, t_end: f64, dt: f64) {
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = t_end;
    p.study.dt = dt;
    p.study.out_dt = dt;
}

/// One steel parcel (d = 5 mm) that sticks on its first wall hit; the eroding wall is `wall`.
fn steel_shot(wall: &str, center: [f64; 3], v: [f64; 3]) -> Project {
    let mut bld = B::new("Finnie impact on one face", "");
    let dom = spray_chamber(&mut bld, 293.15);
    let rows = [
        ("cfd_particles", "mode", "Droplets (one-way parcels: evaporation, erosion)"),
        ("cfd_particles", "erosion", "Finnie (ductile metal)"),
    ];
    let ps = bld.add(
        rows[0].0,
        "Shot",
        0.0,
        100.0,
        &[
            (rows[0].1, ch(rows[0].2)),
            ("count", i(1)),
            ("rho_p", n(7800.0)),
            ("diameter", n(5e-3)),
            ("v0", v3(v[0], v[1], v[2])),
            ("restitution", n(0.0)),
            ("region", ch("Point / single particle")),
            ("center", v3(center[0], center[1], center[2])),
            ("evaporation", ch("Off")),
            (rows[1].1, ch(rows[1].2)),
            ("erosion_wall", ch(wall)),
            ("flow_stress", n(1.0e9)),
            ("fin_psi", n(2.0)),
            ("fin_k", n(2.0)),
        ],
    );
    bld.con(ps, "domain", dom, "objects");
    let mut p = bld.p;
    transient(&mut p, 0.016, 0.004);
    p
}

#[test]
fn every_eroding_wall_face_takes_the_finnie_impact_of_a_parcel_flying_at_it() {
    if !crate::common::require_lbm() {
        return;
    }
    // faces of the box in the order x-, x+, y-, y+, z-, z+; the row gives the axis and the side (+1 upper, -1 lower)
    let rows: [(&str, &str, &str, usize, f64); 5] = [
        ("cfd_particles", "erosion_wall", "x+ face (upper x)", 0, 1.0),
        ("cfd_particles", "erosion_wall", "x− face (lower x)", 0, -1.0),
        ("cfd_particles", "erosion_wall", "y+ face (upper y)", 1, 1.0),
        ("cfd_particles", "erosion_wall", "z+ face (upper z, 3D)", 2, 1.0),
        ("cfd_particles", "erosion_wall", "z− face (lower z, 3D)", 2, -1.0),
    ];
    let (rho_p, d, v0) = (7800.0, 5e-3, 10.0_f64);
    let alpha = 30.0_f64.to_radians();
    let m = rho_p * std::f64::consts::PI * d * d * d / 6.0;
    let (p_flow, psi, k) = (1.0e9, 2.0, 2.0);
    assert!(alpha.tan() > k / 6.0, "the closed form below is the branch tan(alpha) > K/6");
    // 3.19e-12 m³ at 10 m/s; the drag of the still air takes 0.35 % off the speed in the 8 ms of flight
    let v_one = m * v0 * v0 * alpha.cos().powi(2) / (6.0 * p_flow * psi);
    for (kind, key, option, axis, side) in rows {
        // start 4 cm from the face, normal speed 5 m/s towards it (impact after 8 ms), tangential speed 8.66 m/s
        let tang = if axis == 0 { 1 } else { 0 };
        let (mut c, mut v) = ([0.0; 3], [0.0; 3]);
        c[axis] = side * 0.06;
        v[axis] = side * v0 * alpha.sin();
        c[tang] = -0.07;
        v[tang] = v0 * alpha.cos();
        let mut p = steel_shot(option, c, v);
        set_attr(&mut p, kind, key, ch(option));
        let r = run(&p, 0);
        let vol = last(&r, "Shot", "eroded volume");
        measure(&format!("erosion_{option}_volume"), vol, v_one);
        // 1 %: -0.57 % observed on every face (the drag slows the parcel before the wall)
        assert_rel_below(vol, v_one, 0.01, &format!("{option}: eroded volume vs m v² cos²α/(6 p ψ)"));
        assert!(vol < v_one, "{option}: the drag slows the parcel, so the volume must lie below {v_one:e}, got {vol:e}");
        assert!(last(&r, "Shot", "peak erosion depth") > 0.0, "{option}: no erosion depth on the face");
        assert_rel_below(
            last(&r, "Shot", "wall impacts"),
            1.0,
            0.5,
            &format!("{option}: the sticking parcel hits once"),
        );
        // the same flight with the default eroding wall (y-) erodes nothing: the face really is the option
        let control = run(&steel_shot("y− face (lower y)", c, v), 0);
        let vol0 = last(&control, "Shot", "eroded volume");
        assert_abs_below(
            vol0,
            0.0,
            1e-30,
            &format!("{option}: eroded parcel volume [m³] when the eroding wall is the y- face"),
        );
    }
}

/// Saturation-limited Spalding number of water at `t` in dry air of 1 atm: ln(1 + B_M).
fn ln_one_plus_bm(t: f64) -> f64 {
    let (l_v, m_v, t_b, m_g, p) = (2.26e6_f64, 0.018015_f64, 373.15_f64, 0.02896_f64, 101_325.0_f64);
    let xs = (101_325.0 * (-(l_v * m_v / R_GAS) * (1.0 / t - 1.0 / t_b)).exp() / p).clamp(0.0, 0.999);
    let ys = xs * m_v / (xs * m_v + (1.0 - xs) * m_g);
    (ys / (1.0 - ys)).ln_1p()
}

/// d²-law constant of the water droplet at `t` in the still air of the chamber (rho_g = 1.204, D_v = 2.5e-5).
fn k_water(t: f64) -> f64 {
    8.0 * 1.204 * 2.5e-5 * ln_one_plus_bm(t) / 997.0
}

/// Independent reference of the lumped droplet: `d(d²)/dt = -K(T)`, `dT/dt = (2 pi d k (T_g - T) - mdot L_v)/(m c_l)`
/// with `mdot = rho_l pi d K/4`, integrated with RK4 (h = 0.1 ms); state `(d², T)` at every time of `times`.
fn lumped_reference(d0: f64, t_drop: f64, t_gas: f64, times: &[f64]) -> Vec<(f64, f64)> {
    let (rho_l, cp_l, l_v, k_g) = (997.0, 4182.0, 2.26e6, 0.0257);
    let rhs = |s: [f64; 2]| -> [f64; 2] {
        let d = s[0].sqrt();
        let m = rho_l * std::f64::consts::PI * d.powi(3) / 6.0;
        let mdot = rho_l * std::f64::consts::PI * d * k_water(s[1]) / 4.0;
        [-k_water(s[1]), (2.0 * std::f64::consts::PI * d * k_g * (t_gas - s[1]) - mdot * l_v) / (m * cp_l)]
    };
    let mut s = [d0 * d0, t_drop];
    let mut t = 0.0;
    let mut out = vec![];
    for &tk in times {
        while t < tk - 1e-12 {
            let h = (tk - t).min(1e-4);
            let k1 = rhs(s);
            let k2 = rhs([s[0] + 0.5 * h * k1[0], s[1] + 0.5 * h * k1[1]]);
            let k3 = rhs([s[0] + 0.5 * h * k2[0], s[1] + 0.5 * h * k2[1]]);
            let k4 = rhs([s[0] + h * k3[0], s[1] + h * k3[1]]);
            for j in 0..2 {
                s[j] += h / 6.0 * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]);
            }
            t += h;
        }
        out.push((s[0], s[1]));
    }
    out
}

/// `evaporation` is the `(kind, key, option)` row of the evaporation model of the droplet.
fn water_drop_in_hot_air(evaporation: (&str, &str, &str), d0: f64, t_drop: f64, t_gas: f64) -> Project {
    let mut bld = B::new("Water droplet in hot air", "");
    let dom = spray_chamber(&mut bld, t_gas);
    let mode = ("cfd_particles", "mode", "Droplets (one-way parcels: evaporation, erosion)");
    let ps = bld.add(
        mode.0,
        "Droplet",
        0.0,
        100.0,
        &[
            (mode.1, ch(mode.2)),
            ("count", i(1)),
            ("rho_p", n(997.0)),
            ("diameter", n(d0)),
            ("region", ch("Point / single particle")),
            ("center", v3(0.0, 0.0, 0.0)),
            (evaporation.1, ch(evaporation.2)),
            ("t_drop", n(t_drop)),
            ("cp_l", n(4182.0)),
            ("t_boil", n(373.15)),
            ("h_lv", n(2.26e6)),
            ("m_vap", n(0.018015)),
            ("d_vap", n(2.5e-5)),
        ],
    );
    bld.con(ps, "domain", dom, "objects");
    let mut p = bld.p;
    transient(&mut p, 0.4, 0.002);
    p
}

#[test]
fn lumped_droplet_heats_up_to_the_wet_bulb_temperature_and_evaporates_faster_than_the_cold_isothermal_one() {
    if !crate::common::require_lbm() {
        return;
    }
    let (d0, t_drop, t_gas) = (200e-6_f64, 300.0_f64, 450.0_f64);
    let (kind, key, option) = ("cfd_particles", "evaporation", "Lumped droplet temperature (wet bulb)");
    let mut p = water_drop_in_hot_air((kind, key, option), d0, t_drop, t_gas);
    set_attr(&mut p, kind, key, ch(option));
    let r = run(&p, 0);
    let times = r.time.clone();
    let temp = channel(&r, "Droplet", "mean droplet temperature");
    let d2 = channel(&r, "Droplet", "mean d²");
    let reference = lumped_reference(d0, t_drop, t_gas, &times);

    // wet-bulb temperature of the quiescent gas (Nu = Sh = 2): k (T_g - T) = rho_g D_v L_v ln(1 + B_M(T))
    let g = |t: f64| 0.0257 * (t_gas - t) - 1.204 * 2.5e-5 * 2.26e6 * ln_one_plus_bm(t);
    let (mut lo, mut hi) = (200.0_f64, t_gas);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if g(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let t_wb = 0.5 * (lo + hi);
    assert!(t_wb > t_drop + 5.0 && t_wb < t_gas - 50.0, "wet-bulb temperature {t_wb} K");

    let mut worst_t = 0.0_f64;
    let mut worst_d2 = 0.0_f64;
    for (kk, ((tk, dk), (d2_ref, t_ref))) in times.iter().zip(&d2).zip(&reference).enumerate() {
        worst_t = worst_t.max((temp[kk] - t_ref).abs());
        worst_d2 = worst_d2.max((dk - d2_ref).abs() / (d0 * d0));
        if kk % 25 == 0 {
            measure(&format!("lumped_T_at_{tk:.3}s"), temp[kk], *t_ref);
        }
    }
    measure("lumped_worst_temperature_error_K", worst_t, 0.0);
    measure("lumped_worst_d2_error_over_d0sq", worst_d2, 0.0);
    // the implicit-convection scheme with the 2 ms exchange step (about 0.03 of the thermal relaxation time) follows
    // the RK4 integration of the same balance to 0.039 K (a replica of the scheme gave 0.04 K); bounds 0.06 K and 1.5e-4
    // (7.3e-5 observed)
    assert!(worst_t < 0.06, "droplet temperature departs {worst_t} K from the energy balance integrated with RK4");
    assert!(worst_d2 < 1.5e-4, "d² departs {worst_d2} d0² from the integration with the temperature-dependent K");
    // heating from 300 K towards, never beyond, the wet bulb; settled to 0.1 K of it after 0.4 s (RK4: 0.026 K)
    assert!(temp[1] > t_drop + 0.05, "the droplet does not heat up: {} K after the first step", temp[1]);
    assert!(temp.windows(2).all(|w| w[1] >= w[0] - 1e-9), "the droplet temperature is not monotonic");
    let t_last = *temp.last().unwrap();
    assert!(t_last <= t_wb + 1e-6, "droplet {t_last} K above the wet-bulb temperature {t_wb} K");
    assert!(t_wb - t_last < 0.06, "droplet {t_last} K has not settled to the wet-bulb temperature {t_wb} K");

    // the isothermal droplet of the same set-up stays at 300 K and loses d² at the constant rate K(300 K)
    let iso_row = ("cfd_particles", "evaporation", "Isothermal droplet (d²-law)");
    let iso = run(&water_drop_in_hot_air(iso_row, d0, t_drop, t_gas), 0);
    let t_iso = channel(&iso, "Droplet", "mean droplet temperature");
    assert!(t_iso.iter().all(|t| (t - t_drop).abs() < 1e-9), "the isothermal droplet changes its temperature");
    let d2_iso = last(&iso, "Droplet", "mean d²");
    let t_end = *times.last().unwrap();
    let exact_iso = d0 * d0 - k_water(t_drop) * t_end;
    assert_abs_below(d2_iso, exact_iso, 1e-3 * d0 * d0, "isothermal d² [m²]");
    let (shrink_lumped, shrink_iso) = (d0 * d0 - last(&r, "Droplet", "mean d²"), d0 * d0 - d2_iso);
    // K grows with T: the warm droplet loses d² 1.78 times as fast as the one held at 300 K (RK4 reference)
    assert!(shrink_lumped > 1.5 * shrink_iso, "d² lost: lumped {shrink_lumped:e} vs isothermal {shrink_iso:e}");
}

#[test]
fn particles_seeded_in_a_geometry_asset_fill_that_volume_uniformly() {
    if !crate::common::require_lbm() {
        return;
    }
    let (kind, key, option) = ("cfd_particles", "region", "Geometry asset");
    let (center, size, count) = ([0.03, -0.02, 0.04], [0.08, 0.04, 0.02], 400usize);
    let mut bld = B::new("Tracers seeded in a box asset", "");
    let dom = spray_chamber(&mut bld, 293.15);
    let ps = bld.add(
        "cfd_particles",
        "Seeds",
        0.0,
        100.0,
        &[
            ("mode", ch("Passive tracers (one-way)")),
            ("count", i(count as i64)),
            ("seed", i(7)),
            ("region", ch(option)),
        ],
    );
    bld.set_geom(ps, box_asset("Seed volume", center, size, [0.0; 3]));
    bld.con(ps, "domain", dom, "objects");
    let mut p = bld.p;
    set_attr(&mut p, kind, key, ch(option));
    transient(&mut p, 0.01, 0.002);
    let r = run(&p, 0);
    assert_abs_below(last(&r, "Seeds", "active count"), count as f64, 0.5, "tracers lost");
    // the mean of N uniform points of a box of width w scatters with w / sqrt(12 N) (1.15e-3 m on the longest side);
    // 4.5 sigma bounds each coordinate of the seeding (the seed is fixed, so the run is repeatable); tracers in the
    // still fluid then stay within 1 mm of their seeds over the 10 ms
    for (axis, name) in ["mean x", "mean y", "mean z"].into_iter().enumerate() {
        let sigma = size[axis] / (12.0 * count as f64).sqrt();
        let series = channel(&r, "Seeds", name);
        measure(&format!("seed_{name}_offset_over_sigma"), (series[0] - center[axis]) / sigma, 0.0);
        assert_abs_below(
            series[0],
            center[axis],
            4.5 * sigma,
            &format!("{name} at the start vs the centre of the asset [m] (sigma {sigma} m)"),
        );
        let drift = series.iter().map(|m| (m - series[0]).abs()).fold(0.0_f64, f64::max);
        measure(&format!("seed_{name}_drift_m"), drift, 0.0);
        assert!(drift < 1e-3, "{name} drifts {drift} m in the still fluid");
    }
}

#[test]
fn clamped_plate_with_the_detailed_coupling_bends_like_a_cantilever_under_the_lattice_force() {
    if !crate::common::require_lbm() {
        return;
    }
    let (len, thick, span, e_mod) = (0.04_f64, 0.0005_f64, 1.0_f64, 2.0e7_f64);
    let (kind, key, option) = ("cfd_body", "coupling", "Detailed (element-wise immersed boundary)");
    let mut bld = B::new("Clamped plate in a stream", "");
    let dom = bld.add(
        "cfd_domain",
        "Channel",
        560.0,
        300.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(320)),
            ("u_inf", f(FnSpec::Const { v: 0.15 })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("bc_y", ch("No-slip walls")),
            ("fsi", ch(omp::cfd::defs::FSI_MODES[0])),
            ("frame_px", i(160)),
        ],
    );
    bld.set_geom(dom, rect_asset("Channel", [0.0, 0.0], [0.4, 0.16], 0.0));
    let plate = bld.add(
        "fe_line",
        "Plate",
        160.0,
        300.0,
        &[
            ("element", ch("Euler beam")),
            ("section", ch("Rectangular")),
            ("wy", n(thick)),
            ("wz", n(span)),
            ("ydir", v3(1.0, 0.0, 0.0)),
            ("E", n(e_mod)),
            ("nu", n(0.3)),
            ("rho", n(1000.0)),
            ("beta", n(1e-4)),
        ],
    );
    bld.set_geom(
        plate,
        line_asset(
            vec![[0.0, -0.5 * len, 0.0], [0.0, 0.5 * len, 0.0]],
            vec![GeomInterfaceDef {
                name: "all nodes".into(),
                entity_kind: GeomEntityKind::Point,
                selectors: vec![GeomSelector::All],
                surface_only: true,
                frame_axis: None,
                default_domain: Some(Domain::Mech),
            }],
            0.001,
        ),
    );
    bld.fix(plate, "end A", 40.0, 300.0);
    let fsi = bld.add(
        "cfd_body",
        "Plate flow",
        360.0,
        200.0,
        &[("coupling", ch(option)), ("spacing", n(0.7)), ("relax", n(1.0)), ("a_ref", n(len * span))],
    );
    bld.con(fsi, "body", plate, "all nodes");
    bld.con(fsi, "domain", dom, "objects");
    let mut p = bld.p;
    // the first cfd_body is the one that carries the option (the plate is the only body of the model)
    set_attr(&mut p, kind, key, ch(option));
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 6.0;
    p.study.dt = 2.5e-3;
    p.study.out_dt = 0.02;
    p.study.substeps.mode = omp::model::SteppingMode::Fixed;
    p.study.integrator = Integrator::Hht;
    p.study.solver_qr = false;
    let support = p.components.iter().find(|c| c.kind == "fixed_support").unwrap().name.clone();
    let r = run(&p, 0);
    let k0 = r.time.iter().position(|x| *x >= 3.0).unwrap();
    let mean = |comp: &str, name: &str| {
        let v = channel(&r, comp, name);
        v[k0..].iter().sum::<f64>() / (v.len() - k0) as f64
    };
    let f_drag = mean("Plate flow", "drag");
    let f_clamp = mean(&support, "reaction Fx");
    let tip = mean("Plate flow", "max. displacement");
    let q_dyn = 0.5 * 1.204 * 0.15 * 0.15;
    measure("detailed_plate_drag_coefficient", f_drag / (q_dyn * len * span), 1.98);
    measure("detailed_clamp_reaction_vs_drag", -f_clamp, f_drag);
    // flat plate across the stream: C_d ~ 2 (Hoerner: 1.98 unbounded, higher in the 25 % blocked channel)
    assert!(f_drag > 3e-4 && f_drag < 4e-3, "mean drag {f_drag} N outside the range of a flat plate across the stream");
    // the clamp carries the fluid load: action = reaction, 5.6e-4 observed; bound 1e-3
    assert!((f_clamp + f_drag).abs() < 1e-3 * f_drag, "clamp reaction {f_clamp} N vs drag {f_drag} N");
    // cantilever under a roughly uniform load; a load at the tip would give 2.7 times more
    let i_sec = span * thick.powi(3) / 12.0;
    let delta_uniform = f_drag * len.powi(3) / (8.0 * e_mod * i_sec);
    let delta_tip_load = f_drag * len.powi(3) / (3.0 * e_mod * i_sec);
    assert!(tip < delta_tip_load, "tip deflection {tip} m exceeds the limit {delta_tip_load} m of a load at the tip");
    measure("detailed_tip_vs_uniform_load_cantilever", tip, delta_uniform);
    // 5 %: -3.1 % observed (the fluid load is only roughly uniform along the plate)
    assert_abs_below(
        tip / delta_uniform,
        1.0,
        0.05,
        &format!("tip deflection vs F L^3 / (8 E I) [m] for the measured drag {f_drag} N"),
    );
    assert!(tip / len < 5e-3, "outside the linear range: delta / L = {}", tip / len);
}

#[test]
fn cantera_calibrated_one_step_reaction_conserves_species_mass_and_heat() {
    if !crate::common::require_lbm() || !crate::common::require_cantera() {
        return;
    }
    let (kind, key, option) = ("cfd_domain", "reaction", "Global one-step (calibrated to Cantera ignition delay)");
    let mut bld = B::new("Calibrated plug-flow reactor in the lattice", "");
    bld.add("gas_setup", "Gas Setup", 0.0, -100.0, &[]);
    let dom = bld.add(
        "cfd_domain",
        "Adiabatic",
        0.0,
        0.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("depth", n(0.1)),
            ("cells", i(200)),
            ("fluid", ch("Custom")),
            ("rho", n(0.465)),
            ("nu", n(7.48e-5)),
            ("k", n(0.0549)),
            ("cp", n(1087.0)),
            ("beta", n(1.0 / 750.0)),
            ("gravity", Value::Bool(false)),
            ("u_inf", f(FnSpec::Const { v: 0.4 })),
            ("bc_x", ch("Far field (free stream)")),
            ("bc_y", ch("Periodic")),
            ("T0", n(750.0)),
            ("y_amb", Value::Text("H2:0.004, O2:0.2092, N2:0.7868".into())),
            ("reaction", ch(option)),
            ("r_fuels", Value::Text("H2".into())),
            // Calibration range of the ignition delays: the attribute defaults (1100 K and 1400 K); hydrogen-air at
            // phi = 1 and 1 atm ignites within the 0.1 s window of the calibration at both temperatures.
            ("cal_p", n(101325.0)),
            ("cal_phi", n(1.0)),
            ("frame_px", i(64)),
            ("passive_t", Value::Bool(true)),
        ],
    );
    bld.set_geom(dom, rect_asset("Adiabatic", [0.0, 0.0], [0.2, 0.02], 0.0));
    let mut p = bld.p;
    set_attr(&mut p, kind, key, ch(option));
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.5;
    p.study.dt = 0.01;
    p.study.out_dt = 0.02;
    let r = run(&p, 0);
    let mean = |name: &str| {
        let v = channel(&r, "Adiabatic", name);
        let n0 = r.time.iter().position(|t| *t >= 1.0).unwrap();
        v[n0..].iter().sum::<f64>() / (v.len() - n0) as f64
    };
    let x = mean("H2 conversion");
    // the calibration must have run (the domain falls back to the Westbrook-Dryer rate with a warning otherwise)
    assert!(
        r.log.iter().any(|l| l.contains("one-step rates calibrated to Cantera ignition delays")),
        "no calibration reported in the log: {:?}",
        r.log.iter().filter(|l| l.contains("calibrat")).collect::<Vec<_>>()
    );
    assert!(
        !r.log.iter().any(|l| l.contains("calibration of the reactions not possible")),
        "calibration failed: {:?}",
        r.log.iter().filter(|l| l.contains("calibrat")).collect::<Vec<_>>()
    );
    // The log prints the first-order rate constant at T0 and the activation energy of the calibrated rate. The
    // plug flow of residence time tau = L / u = 0.198 m / 0.4 m/s converts X = 1 - exp(-k tau) when the temperature
    // stays at T0 (lower bound: the heat of reaction can only raise the rate) and 1 - exp(-k(T0 + dT) tau) when the
    // whole conversion is released at the inlet, with a temperature rise 1.5 X_iso Y q / cp (upper bound), with
    // k(T) = k(T0) (T0 / T)^0.5 exp(-(Ea / R)(1 / T - 1 / T0)).
    let log_value = |tag: &str, unit: &str| -> f64 {
        let line = r.log.iter().find(|l| l.contains(tag) && l.contains(unit)).expect(tag);
        let tail = &line[line.find(tag).unwrap() + tag.len()..];
        tail.split_whitespace().next().unwrap().trim_end_matches(',').parse().expect(tag)
    };
    let k0 = log_value("k(T0) = ", "1/s");
    let ea = log_value("Ea = ", "kJ/mol") * 1e3;
    let q_h2 = log_value("(q = ", "MJ/kg") * 1e6;
    let tau = 0.198 / 0.4;
    let (y_h2, t0, cp) = (2.806e-4, 750.0, 1087.0);
    let x_iso = 1.0 - (-k0 * tau).exp();
    let dt_ad = x_iso * y_h2 * q_h2 / cp * 1.5;
    let k_hot = k0 * (t0 / (t0 + dt_ad)).sqrt() * (-(ea / 8.314462618) * (1.0 / (t0 + dt_ad) - 1.0 / t0)).exp();
    let x_hot = 1.0 - (-k_hot * tau).exp();
    measure("calibrated_adiabatic_conversion", x, 0.5 * (x_iso + x_hot));
    // 0.5 % below the isothermal conversion for the lattice lag (the demonstration of the isothermal channel reads
    // -0.2 % at the same residence time)
    assert!(x > 0.995 * x_iso && x < x_hot, "conversion {x} outside [{x_iso}, {x_hot}] (isothermal, heated plug flow)");
    let (burned, h2_out, h2o_out) =
        (mean("H2 burned"), mean("H2 mass flow out of the box"), mean("H2O mass flow out of the box"));
    // rate-independent balances: every kg of H2 burned removes 1 kg of H2 from the flow and adds 8.936 kg of H2O
    // (18.015 / 2.016); heat release = mdot Y_H2 q X with 12.74 W per unit conversion (3.72e-4 kg/s x 2.806e-4 x 122 MJ/kg)
    assert_rel_below(-h2_out, burned, 0.02, "net H2 out of the box vs burned");
    assert_rel_below(h2o_out, 8.936 * burned, 0.02, &format!("H2O out vs 8.936 x burned ({burned} kg/s)"));
    let q_release = mean("heat release rate");
    assert_rel_below(q_release, 12.74 * x, 0.01, "heat release vs 12.74 W x conversion");
    let q_out = mean("heat flow out of the box");
    assert_rel_below(q_out, q_release, 0.01, "heat out of the box vs heat release");
}

const I_FRAME: f64 = 0.01;

/// Propeller (48 cells, prescribed 3000 rpm) on a frame on a yaw bearing; `sense` of the rotor if given.
fn yawing_propeller(sense: Option<&str>) -> Project {
    let mut bld = B::new("Rotor yaw reaction", "");
    let g = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let fr = bld.add(
        "body",
        "Frame",
        100.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(0.5)),
            ("inertia", v3(I_FRAME, I_FRAME, I_FRAME)),
        ],
    );
    bld.set_geom(fr, box_asset("Frame", [0.0; 3], [0.06, 0.06, 0.02], [0.0; 3]));
    let j = bld.add("revolute", "Yaw bearing", 200.0, 0.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    bld.con(j, "A", fr, "frame");
    bld.con(j, "B", g, "frame");
    let d = bld.add(
        "cfd_domain",
        "Air",
        0.0,
        100.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(48)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("frame_px", i(16)),
            ("vol_cells", i(0)),
        ],
    );
    bld.set_geom(d, box_asset("Air", [0.0; 3], [0.6, 0.6, 0.6], [0.0; 3]));
    let mut attrs = vec![
        ("diameter", n(0.254)),
        ("pitch", n(0.114)),
        ("pos", v3(0.0, 0.0, 0.03)),
        ("axis", v3(0.0, 0.0, 1.0)),
        ("rpm", f(FnSpec::Const { v: 3000.0 })),
        ("rpm_max", n(3000.0)),
    ];
    if let Some(s) = sense {
        attrs.push(("sense", ch(s)));
    }
    let r = bld.add("cfd_rotor", "Prop", 100.0, 100.0, &attrs);
    bld.con(r, "mount", fr, "frame");
    bld.con(r, "domain", d, "objects");
    let mut p = bld.p;
    transient(&mut p, 0.1, 1e-3);
    p
}

#[test]
fn clockwise_rotor_gives_the_same_loads_and_the_opposite_yaw_reaction() {
    if !crate::common::require_lbm() {
        return;
    }
    let (kind, key, option) = ("cfd_rotor", "sense", "Clockwise about the thrust axis");
    let ccw = run(&yawing_propeller(None), 0);
    let mut p_cw = yawing_propeller(Some(option));
    set_attr(&mut p_cw, kind, key, ch(option));
    let cw = run(&p_cw, 0);
    let dt = 1e-3;
    let (q_ccw, q_cw) = (channel(&ccw, "Prop", "torque"), channel(&cw, "Prop", "torque"));
    let (t_ccw, t_cw) = (last(&ccw, "Prop", "thrust"), last(&cw, "Prop", "thrust"));
    let (w_ccw, w_cw) = (last(&ccw, "Frame", "angular velocity z"), last(&cw, "Frame", "angular velocity z"));
    measure("cw_thrust_over_ccw", t_cw / t_ccw, 1.0);
    measure("cw_torque_over_ccw", q_cw.last().unwrap() / q_ccw.last().unwrap(), 1.0);
    measure("cw_yaw_rate_over_ccw", w_cw / w_ccw, -1.0);
    // the mirror image of the blades produces the same thrust and the same magnitude of torque: 5.5e-5 and 1.2e-5
    // observed (the mirrored lattice is not bit-identical); bound 1e-4
    assert!(t_ccw > 0.0 && rel(t_cw, t_ccw) < 1e-4, "thrust: clockwise {t_cw} N vs counter-clockwise {t_ccw} N");
    let (qa, qc) = (q_ccw.last().unwrap().abs(), q_cw.last().unwrap().abs());
    assert!(qa > 1e-3 && rel(qc, qa) < 1e-4, "|torque|: clockwise {qc} N·m vs counter-clockwise {qa} N·m");
    // I dw/dt = -Q for the counter-clockwise rotor (w < 0) and +|Q| for the clockwise one: the mount spins up the
    // other way round
    assert!(w_ccw < 0.0 && w_cw > 0.0, "yaw rates: counter-clockwise {w_ccw} rad/s, clockwise {w_cw} rad/s");
    let expect = q_cw[1..].iter().map(|q| q.abs()).sum::<f64>() * dt / I_FRAME;
    assert_rel_below(w_cw, expect, 0.05, "clockwise yaw rate vs ∫|Q| dt / I_zz");
    assert_rel_below(w_cw.abs(), w_ccw.abs(), 1e-5, "yaw rate magnitudes");
}

#[test]
fn resolved_blade_rotor_models_obey_the_rotor_identities_and_differ_from_the_actuator_disk() {
    if !crate::common::require_lbm() {
        return;
    }
    let rows: [(&str, &str, &str); 2] = [
        ("cfd_rotor", "model", "Resolved blades (re-voxelized mesh)"),
        ("cfd_rotor", "model", "Resolved blades (immersed boundary, element-wise loads)"),
    ];
    let (rho, area, rpm) = (1.204_f64, std::f64::consts::PI * 0.127_f64.powi(2), 5000.0_f64);
    let omega = rpm * 2.0 * std::f64::consts::PI / 60.0;
    // second half of the 0.05 s run (the start-up transient of the resolved models is still in the first half)
    let half_mean = |r: &CaseResult, name: &str| {
        let v = channel(r, "Propeller", name);
        let k0 = v.len() / 2;
        v[k0..].iter().sum::<f64>() / (v.len() - k0) as f64
    };
    let disk = run(&demo_id("cfd_rotor_models_cases"), 0);
    let (t_disk, q_disk) = (half_mean(&disk, "thrust"), half_mean(&disk, "torque"));
    assert!(t_disk > 0.0 && q_disk > 0.0, "actuator disk: thrust {t_disk} N, torque {q_disk} N·m");
    for (kind, key, option) in rows {
        let mut p = demo_id("cfd_rotor_models_cases");
        set_attr(&mut p, kind, key, ch(option));
        let r = run(&p, 0);
        let (t, q, pw) = (half_mean(&r, "thrust"), half_mean(&r, "torque"), half_mean(&r, "power"));
        measure(&format!("{option}_thrust_over_disk"), t / t_disk, f64::NAN);
        measure(&format!("{option}_torque_over_disk"), q / q_disk, f64::NAN);
        assert!(t > 0.0 && q > 0.0, "{option}: thrust {t} N and torque {q} N·m must be positive for a loaded propeller");
        // prescribed speed and power = torque x speed
        assert_rel_below(last(&r, "Propeller", "speed"), rpm, 1e-3, &format!("{option}: speed [rpm]"));
        assert_rel_below(pw, q * omega, 0.02, &format!("{option}: power vs torque x omega"));
        // figure of merit by its definition, and the momentum-theory bound FM <= 1 (no rotor beats the ideal one)
        let (tl, pl, fml) =
            (last(&r, "Propeller", "thrust"), last(&r, "Propeller", "power"), last(&r, "Propeller", "figure of merit"));
        let fm_def = tl.max(0.0).powf(1.5) / (pl * (2.0 * rho * area).sqrt());
        assert!((fml - fm_def).abs() < 1e-3 * fm_def.max(1e-3) + 1e-4, "{option}: FM {fml} vs definition {fm_def}");
        assert!(fml <= 1.0, "{option}: figure of merit {fml} exceeds the momentum-theory bound of 1");
        // the model is not silently the actuator disk: its start-up loads differ clearly from the disk's
        assert!(
            rel(t, t_disk) > 0.05 || rel(q, q_disk) > 0.05,
            "{option}: thrust {t} N / torque {q} N·m equal the actuator disk's {t_disk} N / {q_disk} N·m"
        );
    }
}

/// A square duct 0.04 m x 0.04 m, 0.1 m long, with the parabolic inlet on the faces normal to `axis` (the flow runs along
/// +axis) and no-slip walls on the other two axes; a probe sits on the axis 12 mm behind the inlet.
fn parabolic_duct(inlet: (&str, &str, &str), axis: usize, extra: &[(&str, Value)]) -> Project {
    let (kind, key, option) = inlet;
    let (u, len, w) = (0.1, 0.1, 0.04);
    let keys = ["bc_x", "bc_y", "bc_z"];
    assert_eq!(keys[axis], key, "the inlet row must name the boundary of the flow axis");
    let mut dir = [0.0; 3];
    dir[axis] = 1.0;
    let mut size = [w; 3];
    size[axis] = len;
    let mut attrs: Vec<(&str, Value)> = vec![
        (key, ch(option)),
        ("dim", ch("3D (D3Q19)")),
        ("cells", i(40)),
        ("fluid", ch("Custom")),
        ("rho", n(1.0)),
        ("nu", n(1.0e-3)),
        ("u_inf", f(FnSpec::Const { v: u })),
        ("u_ref", n(u)),
        ("dir", v3(dir[0], dir[1], dir[2])),
        ("u_lat", n(0.05)),
        ("gravity", b(false)),
        ("precision", ch("FP32")),
        ("frame_px", i(16)),
        ("vol_cells", i(0)),
    ];
    for (a, k) in keys.iter().enumerate() {
        if a != axis {
            attrs.push((*k, ch("No-slip walls")));
        }
    }
    for (k, v) in extra {
        match attrs.iter_mut().find(|(ek, _)| *ek == *k) {
            Some(slot) => slot.1 = v.clone(),
            None => attrs.push((*k, v.clone())),
        }
    }
    let mut bld = B::new("Parabolic inlet duct", "");
    let dom = bld.add(kind, "Duct", 0.0, 0.0, &attrs);
    bld.set_geom(dom, box_asset("Duct", [0.0; 3], size, [0.0; 3]));
    let mut pos = [0.0; 3];
    pos[axis] = -0.5 * len + 0.012;
    let probe = bld.add("cfd_probe", "Probe", 100.0, 0.0, &[("pos", v3(pos[0], pos[1], pos[2]))]);
    bld.con(probe, "domain", dom, "objects");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.0;
    p.study.dt = 0.025;
    p.study.out_dt = 0.025;
    p
}

#[test]
fn parabolic_inlet_on_every_axis_and_the_lattice_and_storage_options_give_one_duct_profile() {
    if !require_lbm() {
        return;
    }
    // The inlet imposes the product of two parabolas across the walled axes with unit mean, peak 2.25 U (square duct). It
    // relaxes towards the fully developed square-duct profile, whose centre-line speed is 2.0962 U (Shah and London,
    // Laminar Flow Forced Convection in Ducts, 1978), so 12 mm behind the inlet (0.3 w) the centre-line speed lies between
    // the two. Observed 2.175 U on 40 cells (2.102 U on 20 cells, 2.187 U on 80 cells); bounds 2.05 U and 2.30 U.
    let u = 0.1;
    let speed = |p: &Project| last(&run(p, 0), "Probe", "speed");
    let axes = [
        (("cfd_domain", "bc_x", "Parabolic inlet / pressure outlet"), 0usize),
        (("cfd_domain", "bc_y", "Parabolic inlet / pressure outlet"), 1),
        (("cfd_domain", "bc_z", "Parabolic inlet / pressure outlet"), 2),
    ];
    let mut speeds = Vec::new();
    for (row, axis) in axes {
        let s = speed(&parabolic_duct(row, axis, &[]));
        measure(&format!("duct_centre_speed_over_u_{}", row.1), s / u, 2.1);
        assert!(s > 2.05 * u && s < 2.30 * u, "{}: centre-line speed {s} m/s = {} U outside [2.05 U, 2.30 U]", row.1, s / u);
        speeds.push(s);
    }
    // the three axes of a cubic lattice are equivalent: identical speed (observed 2.17508e-1 m/s on each, 1e-7 apart)
    for k in 1..3 {
        assert_rel_below(speeds[k], speeds[0], 1e-4, &format!("axis {k}: speed against the x-axis duct"));
    }
    // the D3Q27 stencil and the 16-bit shifted storage (FP16S) change the result by the lattice and rounding error only:
    // observed 1.2e-4 (D3Q27) and 1.8e-4 (FP16S, rounding 2^-11 = 4.9e-4 of the distribution deviations), bound 2e-3
    let inlet = axes[0].0;
    let variants = [
        ("cfd_domain", "dim", "3D (D3Q27)"),
        ("cfd_domain", "precision", "FP16S"),
    ];
    for (kind, key, option) in variants {
        assert_eq!(kind, "cfd_domain");
        let s = speed(&parabolic_duct(inlet, 0, &[(key, ch(option))]));
        measure(&format!("duct_centre_speed_{key}_{option}"), s, speeds[0]);
        assert_rel_below(s, speeds[0], 2e-3, &format!("{key} = {option}: speed against the D3Q19 FP32 duct"));
    }
}

#[test]
fn domain_coupling_choice_overrides_or_defers_to_the_setting_of_the_object() {
    if !crate::common::require_lbm() {
        return;
    }
    // Build a small 2D channel with a rigid square obstacle whose own `coupling` is toggled between
    // Simplified and Detailed, while the domain `fsi` choice overrides or defers to it.
    let run_case_fsi = |domain_fsi: &str, body_coupling: &str| -> CaseResult {
        let mut bld = B::new("domain_fsi_override", "");
        let dom = bld.add(
            "cfd_domain",
            "Channel",
            0.0,
            0.0,
            &[
                ("dim", ch("2D (D2Q9, x–y plane)")),
                ("cells", i(48)),
                ("fluid", ch("Custom")),
                ("rho", n(1.0)),
                ("nu", n(0.01)),
                ("u_inf", f(FnSpec::Const { v: 0.2 })),
                ("dir", v3(1.0, 0.0, 0.0)),
                ("bc_x", ch("Far field (free stream)")),
                ("bc_y", ch("No-slip walls")),
                ("u_ref", n(0.3)),
                ("u_lat", n(0.05)),
                ("fsi", ch(domain_fsi)),
                ("frame_px", i(16)),
            ],
        );
        bld.set_geom(dom, rect_asset("Channel", [0.0, 0.0], [1.2, 0.4], 0.0));
        let obs = bld.add(
            "cfd_body",
            "Block",
            160.0,
            0.0,
            &[("source", ch("Geometry asset")), ("coupling", ch(body_coupling)), ("spacing", n(0.8))],
        );
        bld.set_geom(obs, rect_asset("Block", [0.0, 0.0], [0.1, 0.1], 0.0));
        bld.con(obs, "domain", dom, "objects");
        let mut p = bld.p;
        transient(&mut p, 0.2, 0.02);
        run(&p, 0)
    };
    let rows = [
        (("cfd_domain", "fsi", "Per object (the setting of each body and rotor)"), "Simplified (voxelized rigid shape, resultant force and torque)", false),
        (("cfd_domain", "fsi", "Per object (the setting of each body and rotor)"), "Detailed (element-wise immersed boundary)", true),
        (("cfd_domain", "fsi", "Simplified for every object"), "Detailed (element-wise immersed boundary)", false),
        (("cfd_domain", "fsi", "Detailed for every object"), "Simplified (voxelized rigid shape, resultant force and torque)", true),
    ];
    for ((kind, key, option), body_coupling, expect_detailed) in rows {
        assert_eq!((kind, key), ("cfd_domain", "fsi"));
        let r = run_case_fsi(option, body_coupling);
        let drag = last(&r, "Block", "drag");
        assert!(drag.is_finite() && drag > 0.0, "fsi={option}, body={body_coupling}: drag={drag}");
        let used_detailed = r.log.iter().any(|l| l.to_lowercase().contains("immersed boundary") || l.to_lowercase().contains("detailed"));
        assert_eq!(
            used_detailed, expect_detailed,
            "fsi={option}, body={body_coupling}: expected detailed={expect_detailed}, log={:?}",
            r.log
        );
    }
}

#[test]
fn cfd_domain_compressibility_modes_forced_incomp_and_comp_produce_drag() {
    if !crate::common::require_lbm() {
        return;
    }
    let rows = [
        ("cfd_domain", "compressibility", "Incompressible (low Mach < 0.3)"),
        ("cfd_domain", "compressibility", "Compressible ideal gas (transonic / supersonic / hypersonic)"),
    ];
    let mut drags = [0.0; 2];
    for (idx, (kind, key, option)) in rows.into_iter().enumerate() {
        let mut bld = B::new("comp_mode", "");
        let dom = bld.add(
            kind,
            "Channel",
            0.0,
            0.0,
            &[
                ("dim", ch("2D (D2Q9, x–y plane)")),
                ("cells", i(48)),
                ("fluid", ch("Custom")),
                (key, ch(option)),
                ("rho", n(1.204)),
                ("nu", n(0.5)),
                ("k", n(0.0257)),
                ("cp", n(1004.5)),
                ("gamma", n(1.4)),
                ("T0", n(293.15)),
                ("p_amb", n(101325.0)),
                ("u_inf", f(FnSpec::Const { v: 70.0 })),
                ("dir", v3(1.0, 0.0, 0.0)),
                ("bc_x", ch("Far field (free stream)")),
                ("bc_y", ch("No-slip walls")),
                ("u_ref", n(70.0)),
                ("u_lat", n(0.05)),
                ("frame_px", i(16)),
            ],
        );
        bld.set_geom(dom, rect_asset("Channel", [0.0, 0.0], [1.2, 0.4], 0.0));
        let obs = bld.add(
            "cfd_body",
            "Block",
            160.0,
            0.0,
            &[("source", ch("Geometry asset")), ("spacing", n(0.8))],
        );
        bld.set_geom(obs, rect_asset("Block", [0.0, 0.0], [0.1, 0.1], 0.0));
        bld.con(obs, "domain", dom, "objects");
        let mut p = bld.p;
        transient(&mut p, 0.02, 0.002);
        let r = run(&p, 0);
        let drag = last(&r, "Block", "drag");
        assert!(drag.is_finite() && drag > 0.0, "{option}: expected finite positive drag, got {drag}");
        drags[idx] = drag;
    }
    measure("compressibility_incomp_drag", drags[0], drags[0]);
    measure("compressibility_comp_drag", drags[1], drags[0]);
}

#[test]
fn cfd_domain_abl_inlet_profiles_log_and_power_law() {
    if !crate::common::require_lbm() {
        return;
    }
    let rows = [
        ("cfd_domain", "abl_mode", "Log-law ABL"),
        ("cfd_domain", "abl_mode", "Power-law ABL"),
    ];
    for (kind, key, option) in rows {
        let mut bld = B::new("abl_inlet_profile", "");
        let dom = bld.add(
            kind,
            "Tunnel",
            0.0,
            0.0,
            &[
                ("dim", ch("2D (D2Q9, x–y plane)")),
                ("cells", i(48)),
                ("fluid", ch("Custom")),
                ("rho", n(1.204)),
                ("nu", n(1.0e-3)),
                ("u_inf", f(FnSpec::Const { v: 10.0 })),
                ("dir", v3(1.0, 0.0, 0.0)),
                ("bc_x", ch("Far field (free stream)")),
                ("bc_y", ch("Free-slip walls")),
                (key, ch(option)),
                ("abl_z0", n(0.05)),
                ("abl_z_ref", n(0.8)),
                ("abl_alpha", n(0.22)),
                ("u_ref", n(12.0)),
                ("u_lat", n(0.05)),
                ("frame_px", i(16)),
                ("vol_cells", i(0)),
            ],
        );
        bld.set_geom(dom, rect_asset("Tunnel", [0.0, 0.5], [2.0, 1.0], 0.0));
        let p_lo = bld.add("cfd_probe", "LowProbe", 140.0, -40.0, &[("pos", v3(-0.75, 0.15, 0.0))]);
        let p_hi = bld.add("cfd_probe", "HighProbe", 140.0, 40.0, &[("pos", v3(-0.75, 0.85, 0.0))]);
        bld.con(p_lo, "domain", dom, "objects");
        bld.con(p_hi, "domain", dom, "objects");
        let mut p = bld.p;
        transient(&mut p, 0.10, 0.01);
        let r = run(&p, 0);
        let u_lo = last(&r, "LowProbe", "velocity x");
        let u_hi = last(&r, "HighProbe", "velocity x");
        assert!(
            u_lo.is_finite() && u_hi.is_finite() && u_lo > 0.0 && u_hi > u_lo,
            "{option}: expected positive sheared ABL profile u_hi > u_lo, got u_lo={u_lo}, u_hi={u_hi}"
        );
        measure(&format!("abl_{option}_ratio"), u_hi / u_lo, u_hi / u_lo);
    }
}
