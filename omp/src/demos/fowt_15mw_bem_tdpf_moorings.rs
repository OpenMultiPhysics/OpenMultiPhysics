//! 15 MW Floating Offshore Wind Turbine (FOWT) semi-submersible coupled model:
//! pure-Rust 3D Panel BEM hydrostatics, added mass & JONSWAP irregular wave excitation,
//! 3x Chrono ANCF `fe_line` catenary mooring lines (120 deg spread), flexible 15 MW Euler-beam
//! tower + nacelle RNA thrust, and 15 MW nacelle induction-generator drivetrain.
#![allow(unused_imports)]
use super::*;
use crate::geom::{BoolOpOrMod, ExtrudeTarget, GeomDim, GeomFeature, GeomOp, GeometryAsset, RegionTag};
use crate::hydro::bem::{
    BemConfig, WettedMesh, compute_hydrostatics, solve_bem, solve_catenary_mooring,
};
use crate::materials::{MaterialAppearance, MaterialDef, find_builtin_material};
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};
use std::f64::consts::PI;

fn custom_mat(base: &str, id: &str, name: &str, app: MaterialAppearance) -> MaterialDef {
    let mut m = find_builtin_material(base).unwrap_or_else(|| find_builtin_material("steel_s355").unwrap());
    m.id = id.into();
    m.name = name.into();
    m.color = app.color;
    m.appearance = Some(app);
    m
}

fn compound_asset(name: &str, mat_id: &str, color: [u8; 3], ops: Vec<(&str, BoolOpOrMod, GeomOp)>) -> GeometryAsset {
    let mut asset = GeometryAsset {
        name: name.into(),
        dim: GeomDim::D3,
        regions: vec![RegionTag { name: mat_id.into(), color: Some(color), note: String::new() }],
        ..Default::default()
    };
    for (fname, op, shape) in ops {
        let id = asset.alloc_feature_id();
        asset.features.push(GeomFeature {
            id,
            name: fname.into(),
            enabled: true,
            op,
            region: None,
            shape,
        });
    }
    asset
}

/// JONSWAP wave spectral density $S(\omega)$ [m²·s/rad] for $(H_s, T_p, \gamma)$.
fn jonswap_s(omega: f64, hs: f64, tp: f64, gamma: f64) -> f64 {
    let wp = 2.0 * PI / tp;
    if omega <= 1e-4 {
        return 0.0;
    }
    let sigma = if omega <= wp { 0.07 } else { 0.09 };
    let r = (-0.5 * ((omega - wp) / (sigma * wp)).powi(2)).exp();
    let pm = (5.0 / 16.0) * hs * hs * wp.powi(4) / omega.powi(5)
        * (-1.25 * (wp / omega).powi(4)).exp();
    let norm = 1.0 - 0.287 * gamma.ln();
    norm * pm * gamma.powf(r)
}

pub fn build() -> Project {
    let rho_sea = 1025.0;
    let g = 9.80665;
    // Semi-submersible wetted panel mesh for hydrostatics & multi-frequency BEM coefficients
    let mesh = WettedMesh::semisubmersible_oc4(5.0, 6.25, 29.0, 20.0, 12.0, 6.0, 8, 2);
    let cog = [0.0, 0.0, -13.5];
    let hydro = compute_hydrostatics(&mesh, cog, rho_sea, g);

    // Multi-frequency 3D Panel BEM sweep across JONSWAP energy band (Hs = 6 m, Tp = 10 s, gamma = 3.3)
    let omegas = vec![0.42, 0.52, 0.628, 0.74, 0.88, 1.04];
    let mut cfg = BemConfig::default();
    cfg.rho = rho_sea;
    cfg.g = g;
    cfg.ref_point = cog;
    cfg.omegas = omegas.clone();
    let bem = solve_bem(&mesh, &cfg);
    let pt_peak = &bem.points[2]; // near Tp = 10 s (omega = 0.628 rad/s)

    let a11 = pt_peak.added_mass[0][0].max(1e5);
    let a22 = pt_peak.added_mass[1][1].max(1e5);
    let a33 = pt_peak.added_mass[2][2].max(1e5);
    let a44 = pt_peak.added_mass[3][3].max(1e7);
    let a55 = pt_peak.added_mass[4][4].max(1e7);
    let a66 = pt_peak.added_mass[5][5].max(1e7);
    let b33_hyd = pt_peak.damping[2][2].max(5e4);
    let b55_hyd = pt_peak.damping[4][4].max(1e6);

    // Synthesize irregular JONSWAP heave force & pitch moment tables from BEM Haskind excitation
    let (hs, tp, gamma) = (6.0, 10.0, 3.3);
    let phases = [0.35, 1.82, 3.14, 4.61, 0.94, 5.27];
    let mut amps = Vec::with_capacity(omegas.len());
    for k in 0..omegas.len() {
        let dw = if k == 0 {
            omegas[1] - omegas[0]
        } else if k + 1 == omegas.len() {
            omegas[k] - omegas[k - 1]
        } else {
            0.5 * (omegas[k + 1] - omegas[k - 1])
        };
        amps.push((2.0 * jonswap_s(omegas[k], hs, tp, gamma) * dw).sqrt());
    }

    // 3 catenary mooring lines spaced at 120 deg from fairlead r = 30 m (z = -14 m) to seabed anchor r = 150 m (z = -60 m coastal site)
    let r_fair = 30.0;
    let z_fair = -14.0;
    let r_anc = 150.0;
    let z_bed = -60.0;
    let l_line = 136.0;
    let w_sub = 1100.0;
    let cat0 = solve_catenary_mooring([r_anc, 0.0, z_bed], [r_fair, 0.0, z_fair], l_line, w_sub, z_bed)
        .expect("catenary mooring geometry");
    let cat_dx = solve_catenary_mooring([r_anc, 0.0, z_bed], [r_fair + 0.2, 0.0, z_fair], l_line, w_sub, z_bed)
        .expect("catenary tangent");
    let k_moor_line = ((cat_dx.horizontal_tension - cat0.horizontal_tension) / 0.2).max(2.0e4);

    // Flexible 15 MW tower (z = 10 m -> 150 m) & 15 MW Nacelle RNA
    let z_tower_base = 10.0;
    let z_hub = 150.0;
    let l_tower = z_hub - z_tower_base;
    let d_tower = 4.2; // equivalent solid circular beam diameter
    let e_tower = 1.1e11; // matches hollow steel tower EI ≈ 1.68e12 N*m^2
    let rho_tower = 440.0; // matches hollow steel tower mass ≈ 853 t
    let m_tower = rho_tower * (0.25 * PI * d_tower * d_tower) * l_tower;
    let m_rna = 1.0e6; // 1000 t IEA-15MW RNA class
    let f_thrust = 2.2e6; // 2.2 MN rated 15 MW aerodynamic thrust at hub height

    // Exact static vertical buoyancy balancing floater + tower + RNA + 3 catenary fairlead vertical tensions
    let m_floater = hydro.displaced_mass;
    let f_buoy_eq = (m_floater + m_tower + m_rna) * g + 3.0 * cat0.vertical_tension_fairlead;

    let t_end = 16.0;
    let n_t = 320;
    let mut fz_pts = Vec::with_capacity(n_t + 1);
    let mut my_pts = Vec::with_capacity(n_t + 1);
    for j in 0..=n_t {
        let t = t_end * (j as f64) / (n_t as f64);
        let ramp = (t / 0.6).min(1.0);
        let mut fz_w = 0.0;
        let mut my_w = 0.0;
        for (k, &w) in omegas.iter().enumerate() {
            let x3 = bem.points[k].excitation_haskind[2];
            let x5 = bem.points[k].excitation_haskind[4];
            let arg = w * t + phases[k];
            fz_w += amps[k] * (x3.re * arg.cos() - x3.im * arg.sin());
            my_w += amps[k] * (x5.re * arg.cos() - x5.im * arg.sin());
        }
        fz_pts.push([t, f_buoy_eq + ramp * fz_w]);
        my_pts.push([t, ramp * my_w]);
    }

    let c55_eff = hydro.c55.max(1.5e9);
    let theta_pitch_deg = (f_thrust * (z_hub - cog[2]) / c55_eff).to_degrees();
    let ei_tower = e_tower * PI * d_tower.powi(4) / 64.0;
    let f1_tower = (3.0 * ei_tower / (l_tower.powi(3) * (m_rna + 0.24 * m_tower))).sqrt() / (2.0 * PI);

    let desc = format!(
        "15 MW floating offshore wind turbine (FOWT) semi-submersible coupled model (16.0 s HHT \
         transient covering 1.6 JONSWAP wave periods and >2 rotor revolutions): pure-Rust 3D \
         Panel BEM hydrostatics, added mass (`hydro_added_mass`), and irregular JONSWAP wave forcing \
         (Hs = {hs:.1} m, Tp = {tp:.1} s, γ = {gamma:.1}), three 3D `fe_line` catenary mooring lines \
         at 120° spread anchored at 60 m coastal depth (r = 150 m), a flexible 140 m Euler-beam tower \
         carrying a 1000 t nacelle RNA under 2.2 MN aerodynamic thrust, and a nacelle induction-generator drivetrain. \
         Analytic checks: displaced mass = {mdisp:.0} t, waterplane area A_wp = {awp:.1} m², z_B = {zb:.2} m, \
         GM_T = {gmt:.2} m, C_33 = {c33:.3e} N/m, A_33(Tp) = {a33:.2e} kg, B_33(Tp) = {b33:.2e} N·s/m; \
         each spread catenary line carries T_fairlead = {tf:.1} kN pretension with {laid:.1} m resting on \
         the seabed (radial tangent stiffness {km:.1} kN/m); flexible 15 MW tower fundamental fore-aft \
         frequency f_1 = (1/2π)√(3EI/(L³(M_RNA+0.24·m_t))) = {f1:.2} Hz and static aerodynamic pitch tilt \
         under 2.2 MN hub thrust is θ_5 ≈ F_T·(z_hub - z_G)/C_55 ≈ {th5:.2} deg.",
        mdisp = hydro.displaced_mass * 1e-3,
        awp = hydro.waterplane_area,
        zb = hydro.center_of_buoyancy[2],
        gmt = hydro.gm_transverse,
        c33 = hydro.c33,
        a33 = a33,
        b33 = b33_hyd,
        tf = cat0.total_tension_fairlead * 1e-3,
        laid = cat0.laid_length_on_seabed,
        km = k_moor_line * 1e-3,
        f1 = f1_tower,
        th5 = theta_pitch_deg,
    );

    let mut b = B::new(
        "15 MW floating offshore wind turbine with 3D BEM and catenary moorings",
        &desc,
    );

    // Authentic offshore marine wind-turbine PBR materials
    b.p.materials.extend([
        custom_mat(
            "steel_s355",
            "offshore_safety_yellow",
            "Offshore Safety-Yellow Semi-Submersible Coating",
            MaterialAppearance {
                color: [238, 182, 24, 255],
                metallic: 0.25,
                roughness: 0.38,
                ..Default::default()
            },
        ),
        custom_mat(
            "steel_s355",
            "turbine_matte_white",
            "Offshore Matte-White Tower & Nacelle Coating",
            MaterialAppearance {
                color: [242, 245, 248, 255],
                metallic: 0.10,
                roughness: 0.42,
                ..Default::default()
            },
        ),
        custom_mat(
            "steel_s355",
            "mooring_chain_steel",
            "Studless Marine Forged Mooring Chain",
            MaterialAppearance {
                color: [62, 68, 76, 255],
                metallic: 0.82,
                roughness: 0.48,
                ..Default::default()
            },
        ),
    ]);
    b.note(
        40.0,
        -50.0,
        "Left: 3x ANCF catenary moorings (120 deg) + SemiSubFloater (BEM added mass, hydrostatics, JONSWAP heave/pitch) -> flexible 140 m Euler tower -> NacelleRNA + rotating RotorHubBlades -> 15 MW nacelle induction generator drivetrain.",
    );

    // ------------------------------------------------------------------ 6-DOF semi-submersible floater + BEM hydrodynamics
    let seabed = b.add("ground", "SeabedFrame", 60.0, 260.0, &[]);
    let floater = b.add(
        "body",
        "SemiSubFloater",
        420.0,
        240.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m_floater)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(9.5e9, 9.5e9, 1.4e10)),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    // Authentic OC4/IEA-15MW tri-column semi-submersible hull: central transition column,
    // 3 outer buoyancy columns at 120 deg (r = 29 m) with submerged heave damping plates,
    // plus lower pontoons and upper cross-braces
    let mut hull_ops: Vec<(&str, BoolOpOrMod, GeomOp)> = vec![
        ("CentralTransitionColumn", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, 0.0, -20.0]), b: pv3([0.0, 0.0, 10.5]), radius: pnum(5.0) }),
        ("TransitionFlangeRing", BoolOpOrMod::Union, GeomOp::Torus { center: pv3([0.0, 0.0, 10.0]), axis: pv3([0.0, 0.0, 1.0]), major: pnum(5.2), minor: pnum(0.55) }),
    ];
    let col_r = 29.0_f64;
    let col_pts: [[f64; 2]; 3] = [
        [col_r, 0.0],
        [col_r * (120.0_f64.to_radians()).cos(), col_r * (120.0_f64.to_radians()).sin()],
        [col_r * (240.0_f64.to_radians()).cos(), col_r * (240.0_f64.to_radians()).sin()],
    ];
    for k in 0..3 {
        let [cx, cy] = col_pts[k];
        let [nx, ny] = col_pts[(k + 1) % 3];
        hull_ops.push(("OuterBuoyancyColumn", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([cx, cy, -20.0]), b: pv3([cx, cy, 12.0]), radius: pnum(6.25) }));
        hull_ops.push(("HeaveDampingPlate", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([cx, cy, -20.0]), b: pv3([cx, cy, -14.0]), radius: pnum(12.0) }));
        hull_ops.push(("LowerRadialPontoon", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, 0.0, -17.0]), b: pv3([cx, cy, -17.0]), radius: pnum(2.2) }));
        hull_ops.push(("UpperRadialBrace", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, 0.0, 8.0]), b: pv3([cx, cy, 8.0]), radius: pnum(1.3) }));
        hull_ops.push(("DiagonalCrossBrace", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, 0.0, -15.0]), b: pv3([cx, cy, 8.0]), radius: pnum(1.1) }));
        hull_ops.push(("PerimeterLowerBrace", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([cx, cy, -17.0]), b: pv3([nx, ny, -17.0]), radius: pnum(1.5) }));
        hull_ops.push(("PerimeterUpperBrace", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([cx, cy, 8.0]), b: pv3([nx, ny, 8.0]), radius: pnum(1.1) }));
    }
    b.set_geom(
        floater,
        compound_asset("SemiSubFloater", "offshore_safety_yellow", [238, 182, 24], hull_ops),
    );
    b.p.comp_mut(floater).unwrap().material = Some("offshore_safety_yellow".into());

    let bem_am = b.add(
        "hydro_added_mass",
        "BemAddedMass",
        420.0,
        80.0,
        &[("m", v3(a11, a22, a33)), ("j", v3(a44, a55, a66)), ("frame", ch("Body"))],
    );
    let heave_spring = b.add(
        "tsda",
        "HydrostaticHeaveC33",
        240.0,
        140.0,
        &[
            ("pa", v3(0.0, 0.0, -20.0)),
            ("pb", v3(0.0, 0.0, 0.0)),
            ("l0", n(20.0)),
            ("k", n(hydro.c33)),
            ("c", n(b33_hyd)),
        ],
    );
    let pitch_bushing = b.add(
        "bushing",
        "HydrostaticRestoring6DOF",
        240.0,
        260.0,
        &[
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 0.0, cog[2])),
            ("type", ch("Generic (6 DOF)")),
            ("kt", v3(0.5 * k_moor_line, 0.5 * k_moor_line, 0.0)),
            ("ct", v3(1.5e5, 1.5e5, 0.0)),
            ("kr", v3(hydro.c44.max(1.5e9), c55_eff, 8.0e7)),
            ("cr", v3(b55_hyd, b55_hyd, 2.0e6)),
        ],
    );
    let wave_heave = b.add(
        "force",
        "BuoyancyJonswapHeave",
        600.0,
        140.0,
        &[
            ("type", ch("Force")),
            ("mode", ch("Direction × f(t)")),
            ("dir", v3(0.0, 0.0, 1.0)),
            ("fn", f(FnSpec::Table { pts: fz_pts })),
            ("point", v3(0.0, 0.0, cog[2])),
            ("local", no()),
        ],
    );
    let wave_pitch = b.add(
        "force",
        "JonswapWavePitch",
        600.0,
        240.0,
        &[
            ("type", ch("Moment")),
            ("mode", ch("Direction × f(t)")),
            ("dir", v3(0.0, 1.0, 0.0)),
            ("fn", f(FnSpec::Table { pts: my_pts })),
            ("local", no()),
        ],
    );

    b.con(bem_am, "body", floater, "frame");
    b.con(heave_spring, "A", seabed, "frame");
    b.con(heave_spring, "B", floater, "frame");
    b.con(pitch_bushing, "A", seabed, "frame");
    b.con(pitch_bushing, "B", floater, "frame");
    b.con(wave_heave, "to", floater, "frame");
    b.con(wave_pitch, "to", floater, "frame");

    // ------------------------------------------------------------------ 3x 3D FE catenary mooring lines (120 deg spread)
    let d_chain = 0.14;
    let a_chain = 0.25 * PI * d_chain * d_chain;
    let rho_chain = w_sub / (a_chain * g); // exact submerged chain weight density
    let cat_a = (cat0.horizontal_tension / w_sub).max(10.0);
    let s_susp = cat0.suspended_length.max(20.0);
    let r_td = r_anc - cat0.laid_length_on_seabed;
    let x_horiz_end = cat_a * (s_susp / cat_a).asinh();

    for (idx, deg) in [0.0_f64, 120.0, 240.0].iter().enumerate() {
        let ang = deg.to_radians();
        let (ca, sa) = (ang.cos(), ang.sin());
        let n_seg = 8usize;
        let mut pts = Vec::with_capacity(n_seg + 1);
        for k in 0..=n_seg {
            let frac = (k as f64) / (n_seg as f64);
            let s_k = frac * s_susp;
            let x_k = cat_a * (s_k / cat_a).asinh();
            let r_k = r_td - (x_k / x_horiz_end.max(1e-6)) * (r_td - r_fair);
            let z_k = z_bed + ((cat_a * ((x_k / cat_a).cosh() - 1.0)) / (cat_a * ((x_horiz_end / cat_a).cosh() - 1.0)).max(1e-6)) * (z_fair - z_bed);
            pts.push([r_k * ca, r_k * sa, z_k]);
        }
        let py = 380.0 + 110.0 * (idx as f32);
        let moor = b.add(
            "fe_line",
            &format!("MooringLine{}", idx + 1),
            240.0,
            py,
            &[
                ("element", ch("Euler beam")),
                ("section", ch("Circular")),
                ("wy", n(d_chain)),
                ("ydir", v3(-sa, ca, 0.0)),
                ("E", n(2.0e9)),
                ("nu", n(0.30)),
                ("rho", n(rho_chain)),
                ("beta", n(5e-3)),
            ],
        );
        b.set_geom(moor, line_asset(pts, vec![], s_susp / (n_seg as f64)));
        b.p.comp_mut(moor).unwrap().material = Some("mooring_chain_steel".into());
        let anc = b.add(
            "fixed_support",
            &format!("Anchor{}", idx + 1),
            60.0,
            py,
            &[("crx", Value::Bool(false)), ("cry", Value::Bool(false)), ("crz", Value::Bool(false))],
        );
        b.con(anc, "to", moor, "end A");
        b.con(moor, "end B", floater, "frame");
    }

    // ------------------------------------------------------------------ Flexible 15 MW Euler tower + Nacelle RNA + Rotor Thrust
    let tower = b.add(
        "fe_line",
        "Tower15MW",
        600.0,
        380.0,
        &[
            ("element", ch("Euler beam")),
            ("section", ch("Circular")),
            ("wy", n(d_tower)),
            ("ydir", v3(0.0, 1.0, 0.0)),
            ("E", n(e_tower)),
            ("nu", n(0.30)),
            ("rho", n(rho_tower)),
            ("beta", n(2e-3)),
        ],
    );
    b.set_geom(
        tower,
        line_asset(vec![[0.0, 0.0, z_tower_base], [0.0, 0.0, z_hub]], vec![], 20.0),
    );
    b.p.comp_mut(tower).unwrap().material = Some("turbine_matte_white".into());
    let m_nacelle = 7.0e5; // 700 t nacelle + drivetrain housing
    let m_rotor = m_rna - m_nacelle; // 300 t 3-blade rotor + hub (total RNA = 1000 t)
    let x_rotor = -13.5_f64;
    let gear_ratio = 200.0_f64; // 7.8 rpm rotor -> 1560 rpm 4-pole 50 Hz induction generator (4% slip)
    let omega_rotor0 = 163.36_f64 / gear_ratio; // 0.8168 rad/s (~7.8 rpm rated IEA-15MW class)
    let rna = b.add(
        "body",
        "NacelleRNA",
        780.0,
        380.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m_nacelle)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(4.0e7, 4.0e7, 4.0e7)),
            ("pos", v3(0.0, 0.0, z_hub)),
        ],
    );
    let rna_ops: Vec<(&str, BoolOpOrMod, GeomOp)> = vec![
        ("NacelleMainHousing", BoolOpOrMod::Union, GeomOp::Box { center: pv3([0.5, 0.0, 0.2]), size: pv3([17.5, 7.6, 7.6]), rot_deg: pv3([0.0; 3]) }),
        ("NacelleCoolerShroud", BoolOpOrMod::Union, GeomOp::Box { center: pv3([3.5, 0.0, 4.8]), size: pv3([9.5, 6.2, 2.2]), rot_deg: pv3([0.0; 3]) }),
        ("YawBearingCollar", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([0.0, 0.0, -5.2]), b: pv3([0.0, 0.0, -3.2]), radius: pnum(3.4) }),
        ("MainShaftHousing", BoolOpOrMod::Union, GeomOp::Cylinder { a: pv3([-12.5, 0.0, 0.0]), b: pv3([-7.5, 0.0, 0.0]), radius: pnum(3.2) }),
    ];
    b.set_geom(
        rna,
        compound_asset("NacelleRNA", "turbine_matte_white", [242, 245, 248], rna_ops),
    );
    b.p.comp_mut(rna).unwrap().material = Some("turbine_matte_white".into());

    // Rotating 3D rotor hub + revolved nosecone spinner + three tapered NACA-airfoil 115 m blades
    let rotor_body = b.add(
        "body",
        "RotorHubBlades",
        1060.0,
        380.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m_rotor)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(8.0e7, 4.0e7, 4.0e7)),
            ("pos", v3(x_rotor, 0.0, z_hub)),
            ("angvel", v3(omega_rotor0, 0.0, 0.0)),
        ],
    );
    let spinner_xr: Vec<[f64; 2]> = vec![
        [-19.5 - x_rotor, 0.0],
        [-18.2 - x_rotor, 1.8],
        [-16.0 - x_rotor, 3.2],
        [-13.5 - x_rotor, 4.0],
        [-10.2 - x_rotor, 4.1],
        [-10.2 - x_rotor, 0.0],
    ];
    let spinner_revol = GeomOp::Revolve2D {
        profile: Box::new(ExtrudeTarget::Inline {
            features: vec![GeomFeature {
                id: 1,
                name: "SpinnerProfile".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::Polygon { pts: spinner_xr.iter().map(|&p| pv2(p)).collect() },
            }],
        }),
        origin: pv3([0.0, 0.0, 0.0]),
        rot_deg: pv3([0.0, 0.0, 0.0]),
        axis_origin: pv3([0.0, 0.0, 0.0]),
        axis_dir: pv3([1.0, 0.0, 0.0]),
        angle_deg: pnum(360.0),
    };
    let mut rotor_ops: Vec<(&str, BoolOpOrMod, GeomOp)> = vec![
        ("AeroNoseSpinner", BoolOpOrMod::Union, spinner_revol),
    ];
    for phi_deg in [90.0_f64, 210.0, 330.0] {
        let phi = phi_deg.to_radians();
        let (dy, dz) = (phi.cos(), phi.sin());
        let rx_deg = phi_deg - 90.0;
        // Cylindrical root transition from hub out to r = 10 m
        rotor_ops.push((
            "BladeRootCylinder",
            BoolOpOrMod::Union,
            GeomOp::Cylinder {
                a: pv3([0.0, 2.5 * dy, 2.5 * dz]),
                b: pv3([0.0, 11.0 * dy, 11.0 * dz]),
                radius: pnum(2.1),
            },
        ));
        // Inner tapered airfoil segment (r = 10..62 m, NACA 2418, chord 5.4 m)
        rotor_ops.push((
            "BladeInnerAirfoil",
            BoolOpOrMod::Union,
            GeomOp::Extrude2D {
                profile: Box::new(ExtrudeTarget::Inline {
                    features: vec![GeomFeature {
                        id: 1,
                        name: "Naca2418".into(),
                        enabled: true,
                        op: BoolOpOrMod::Union,
                        region: None,
                        shape: GeomOp::AirfoilNaca {
                            code: "2418".into(),
                            chord: pnum(5.4),
                            origin: pv2([-1.8, 0.0]),
                            angle_deg: pnum(12.0),
                            n_pts: 24,
                        },
                    }],
                }),
                origin: pv3([0.0, 10.0 * dy, 10.0 * dz]),
                rot_deg: pv3([rx_deg, 0.0, 0.0]),
                dir: pv3([0.0, 52.0 * dy, 52.0 * dz]),
            },
        ));
        // Outer tapered airfoil segment (r = 60..115 m, NACA 2412, chord 2.8 m)
        rotor_ops.push((
            "BladeOuterAirfoil",
            BoolOpOrMod::Union,
            GeomOp::Extrude2D {
                profile: Box::new(ExtrudeTarget::Inline {
                    features: vec![GeomFeature {
                        id: 1,
                        name: "Naca2412".into(),
                        enabled: true,
                        op: BoolOpOrMod::Union,
                        region: None,
                        shape: GeomOp::AirfoilNaca {
                            code: "2412".into(),
                            chord: pnum(2.8),
                            origin: pv2([-0.9, 0.0]),
                            angle_deg: pnum(6.0),
                            n_pts: 24,
                        },
                    }],
                }),
                origin: pv3([0.0, 60.0 * dy, 60.0 * dz]),
                rot_deg: pv3([rx_deg, 0.0, 0.0]),
                dir: pv3([0.0, 55.0 * dy, 55.0 * dz]),
            },
        ));
    }
    b.set_geom(
        rotor_body,
        compound_asset("RotorHubBlades", "turbine_matte_white", [242, 245, 248], rotor_ops),
    );
    b.p.comp_mut(rotor_body).unwrap().material = Some("turbine_matte_white".into());

    let main_bearing = b.add(
        "revolute",
        "MainBearing",
        920.0,
        380.0,
        &[("pos", v3(x_rotor, 0.0, z_hub)), ("axis", v3(1.0, 0.0, 0.0))],
    );
    let shaft_coupling = b.add(
        "shaft_body",
        "MainShaftCoupling",
        1200.0,
        380.0,
        &[("axis", v3(1.0, 0.0, 0.0))],
    );

    let thrust = b.add(
        "force",
        "AeroRotorThrust",
        780.0,
        490.0,
        &[
            ("type", ch("Force")),
            ("mode", ch("Direction × f(t)")),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.6, y1: f_thrust })),
            ("point", v3(0.0, 0.0, z_hub)),
            ("local", no()),
        ],
    );
    b.con(tower, "end A", floater, "frame");
    b.con(tower, "end B", rna, "frame");
    b.con(thrust, "to", rna, "frame");
    b.con(main_bearing, "A", rotor_body, "frame");
    b.con(main_bearing, "B", rna, "frame");

    // ------------------------------------------------------------------ 15 MW nacelle rotor drivetrain on 400 V / 50 Hz grid
    let gnd_e = b.add("el_ground", "GridN", 840.0, 240.0, &[]);
    let vpk = 400.0 * (2.0_f64 / 3.0).sqrt();
    let mut grid = Vec::new();
    for (k, (ph, deg)) in [("a", 0.0), ("b", -120.0), ("c", 120.0)].iter().enumerate() {
        grid.push(b.add(
            "el_vsource",
            &format!("SeaGrid{}", ph.to_uppercase()),
            840.0,
            60.0 + 60.0 * (k as f32),
            &[("wave", ch("Sine")), ("amp", n(vpk)), ("freq", n(50.0)), ("phase", n(*deg))],
        ));
    }
    let genr = b.add("el_induction", "NacelleGen", 1020.0, 120.0, &[]);
    for (k, ph) in ["a", "b", "c"].iter().enumerate() {
        b.con(grid[k], "p", genr, ph);
        b.con(grid[k], "n", gnd_e, "p");
    }
    let hss = b.add("shaft", "GenShaft", 1200.0, 120.0, &[("inertia", n(0.25)), ("speed0", n(omega_rotor0 * gear_ratio))]);
    let gear = b.add("gear", "DrivetrainGear", 1200.0, 200.0, &[("ratio", n(gear_ratio))]);
    let rotor_s = b.add("shaft", "Rotor15MW", 1200.0, 280.0, &[("inertia", n(120.0)), ("speed0", n(omega_rotor0))]);
    let wind_load = b.add("applied_torque", "AerodynamicTorque", 1380.0, 280.0, &[("torque", fc(3600.0))]);
    b.add("energy_probe", "SystemEnergy", 1380.0, 120.0, &[]);

    b.con(shaft_coupling, "body", rotor_body, "frame");
    b.con(shaft_coupling, "shaft", rotor_s, "shaft");
    b.con(wind_load, "shaft", rotor_s, "shaft");
    b.con(gear, "in", rotor_s, "shaft");
    b.con(gear, "out", hss, "shaft");
    b.con(genr, "shaft", hss, "shaft");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, -g];
    s.t_end = t_end;
    s.dt = 8e-3;
    s.out_dt = 0.04;
    s.solver_qr = true;
    b.p
}
