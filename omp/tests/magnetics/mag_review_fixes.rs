//! Regression tests for magnetics mechanical coupling and sliding-band fixes:
//!   1. Sliding-band static study honors non-zero initial shaft/body pose (not frozen at shift 0),
//!      and flipping `axis` from `(0, 0, +1)` to `(0, 0, -1)` reverses the physical mortar rotation
//!      direction (so `angle0 = +theta` about `-z` equals `angle0 = -theta` about `+z`).
//!   2. Multiple independent sliding bands on one 2D domain (`MultiSlidingModel2D`) couple each
//!      moving band to its own `mag_motion_link` and produce independent forces/torques.
//!   3. Stator reaction wired to a structural `fe_solid` part (`stator_body`) deforms the FE part
//!      with no model-check warning, and two `mag_motion_link`s acting on one FE part accumulate
//!      nodal loads (`+=`) rather than overwriting each other.
//!   4. 0D `mag_reluctance` gap wired to a `stator_body` conserves linear momentum between mover
//!      and stator (`m1 v1 + m2 v2 = 0`), and a gap force on a rigid body with an offset COM
//!      produces the exact moment `(p_ref - p_com) x F` about the COM.

use crate::common::*;
use omp::mag::MU0;
use omp::mag::link::MagInlineRegion;
use omp::validate::validate;

fn reg(id: u32, name: &str, material: &str, features: Vec<Feature>, sigma: Option<f64>) -> MagInlineRegion {
    MagInlineRegion {
        id: Some(id),
        name: name.into(),
        material: material.into(),
        features,
        sigma,
        j_src: None,
        pm_dir: None,
        bh_points: None,
        use_total_potential: None,
    }
}

fn circle(cx: f64, cy: f64, r: f64) -> Shape {
    Shape::Circle { center: [cx, cy], r }
}

fn rect(cx: f64, cy: f64, w: f64, h: f64) -> Shape {
    Shape::Rect { center: [cx, cy], size: [w, h], angle: 0.0 }
}

/// Builds a compact 2-pole circular sliding-band 2D static model with a stationary x-magnetized
/// stator PM (or winding) and a diametral rotor PM so T_z(theta) ~ sin(theta).
fn sliding_dipole_static(angle0_rad: f64, axis_z: f64) -> CaseResult {
    let r_pm = 0.016;
    let r_gap = 0.020;
    let r_st_in = 0.024;
    let r_st_out = 0.036;
    let r_box = 0.055;
    let regions = vec![
        reg(
            0,
            "stator_air",
            "Air",
            vec![
                union(circle(0.0, 0.0, r_box)),
                subtract(circle(0.0, 0.0, r_gap)),
                subtract(rect(0.0, 0.030, 0.012, 0.010)),
                subtract(rect(0.0, -0.030, 0.012, 0.010)),
            ],
            Some(0.0),
        ),
        reg(1, "rotor_air", "Air", vec![union(circle(0.0, 0.0, r_gap)), subtract(circle(0.0, 0.0, r_pm))], Some(0.0)),
        reg(2, "rotor_pm", "N42 NdFeB", vec![union(circle(0.0, 0.0, r_pm))], Some(0.0)),
        reg(3, "coil_go", "Copper", vec![union(rect(0.0, 0.030, 0.012, 0.010))], Some(0.0)),
        reg(4, "coil_ret", "Copper", vec![union(rect(0.0, -0.030, 0.012, 0.010))], Some(0.0)),
    ];
    let _ = (r_st_in, r_st_out);

    let mut bld = B::new("sliding_pose", "");
    let dom = bld.add(
        "mag_domain_2d",
        "Dom",
        200.0,
        100.0,
        &[
            ("formulation", ch("Magnetostatic")),
            ("depth", n(0.05)),
            ("elem", ch("Tri6")),
            ("size", n(0.003)),
            ("air_bc", ch("Dirichlet A=0")),
            ("regions", Value::Text(serde_json::to_string(&regions).unwrap())),
        ],
    );
    let w = bld.add(
        "mag_winding",
        "StatorCoil",
        60.0,
        100.0,
        &[
            ("region", Value::Text("coil_go".into())),
            ("return_region", Value::Text("coil_ret".into())),
            ("type", ch("Stranded")),
            ("turns", i(50)),
            ("i_src", f(FnSpec::Const { v: 10.0 })),
        ],
    );
    let pm = bld.add(
        "mag_magnet",
        "RotorPM",
        200.0,
        20.0,
        &[
            ("region", Value::Text("rotor_pm".into())),
            ("grade", ch("N42 NdFeB")),
            ("dir_mode", ch("Uniform")),
            ("dir", v3(1.0, 0.0, 0.0)),
        ],
    );
    let link = bld.add(
        "mag_motion_link",
        "RotorLink",
        380.0,
        100.0,
        &[
            ("region", Value::Text("rotor_pm,rotor_air".into())),
            ("air_regions", Value::Text("rotor_air".into())),
            ("motion", ch("Rotation")),
            ("axis", v3(0.0, 0.0, axis_z)),
            ("origin", v3(0.0, 0.0, 0.0)),
            ("sliding_band", b(true)),
            ("gap_radius", n(r_gap)),
            ("rotor_region", Value::Text("rotor_pm,rotor_air".into())),
        ],
    );
    let shaft = bld.add(
        "shaft",
        "RotorShaft",
        540.0,
        100.0,
        &[("inertia", n(0.01)), ("angle0", n(angle0_rad)), ("speed0", n(0.0))],
    );
    // Stiff torsion spring at rest at `angle0_rad` makes the Static mechanical problem well-posed
    // while keeping the rotor locked within ~1e-4 rad of the requested pose.
    let s_gnd = bld.add("shaft_ground", "ShaftGnd", 700.0, 180.0, &[]);
    let s_spr = bld.add(
        "torsion_spring",
        "HoldSpring",
        700.0,
        100.0,
        &[("k", n(1.0e4)), ("c", n(0.0)), ("phase", n(angle0_rad))],
    );
    bld.con(w, "domain", dom, "domain");
    bld.con(pm, "domain", dom, "domain");
    bld.con(link, "domain", dom, "domain");
    bld.con(link, "shaft", shaft, "shaft");
    bld.con(s_spr, "A", shaft, "shaft");
    bld.con(s_spr, "B", s_gnd, "shaft");

    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    run(&p, 0)
}

#[test]
fn static_sliding_band_reads_pose_and_respects_negative_axis_sign() {
    // At theta = 0, rotor PM is aligned with the stator field (+x) so T_z ~ 0.
    // At theta = +pi/2 about +z, rotor PM points along +y and experiences a large restoring torque T_z < 0.
    // Rotating by +pi/2 about -z rotates the rotor to -y (equivalent to -pi/2 about +z), giving T_z > 0 of equal magnitude!
    let r_zero = sliding_dipole_static(0.0, 1.0);
    let r_pos = sliding_dipole_static(std::f64::consts::FRAC_PI_2, 1.0);
    let r_neg_ang = sliding_dipole_static(-std::f64::consts::FRAC_PI_2, 1.0);
    let r_neg_axis = sliding_dipole_static(std::f64::consts::FRAC_PI_2, -1.0);

    let tz0 = last(&r_zero, "RotorLink", "torque z");
    let tz_pos = last(&r_pos, "RotorLink", "torque z");
    let tz_neg_ang = last(&r_neg_ang, "RotorLink", "torque z");
    let tz_neg_axis = last(&r_neg_axis, "RotorLink", "torque z");

    assert!(tz_pos.abs() > 0.1, "static study at non-zero angle must produce significant torque: T_z = {tz_pos} N m");
    assert!(tz0.abs() < 0.05 * tz_pos.abs(), "aligned torque T_z(0) = {tz0} N m should be near zero vs {tz_pos} N m");
    assert!(
        tz_pos * tz_neg_axis < 0.0,
        "axis (0,0,-1) must flip rotation direction: T_z(+z) = {tz_pos}, T_z(-z) = {tz_neg_axis}"
    );
    assert_rel_close(tz_neg_axis, tz_neg_ang, 1e-2, "+pi/2 about (0,0,-1) must match -pi/2 about (0,0,+1)");
}

#[test]
fn multi_sliding_band_2d_couples_two_independent_rotors() {
    // Two disjoint circular rotors centered at (-0.06, 0) and (+0.06, 0) inside a common 2D air box,
    // each with its own stator coil and independent sliding-band mag_motion_link at different angles.
    let (r_pm, r_gap) = (0.014, 0.018);
    let c1 = (-0.08, 0.0);
    let c2 = (0.08, 0.0);
    let regions = vec![
        reg(
            0,
            "stator_air",
            "Air",
            vec![
                union(rect(0.0, 0.0, 0.28, 0.14)),
                subtract(circle(c1.0, c1.1, r_gap)),
                subtract(circle(c2.0, c2.1, r_gap)),
                subtract(rect(c1.0, 0.026, 0.010, 0.008)),
                subtract(rect(c1.0, -0.026, 0.010, 0.008)),
                subtract(rect(c2.0, 0.026, 0.010, 0.008)),
                subtract(rect(c2.0, -0.026, 0.010, 0.008)),
            ],
            Some(0.0),
        ),
        reg(1, "r1_air", "Air", vec![union(circle(c1.0, c1.1, r_gap)), subtract(circle(c1.0, c1.1, r_pm))], Some(0.0)),
        reg(2, "r1_pm", "N42 NdFeB", vec![union(circle(c1.0, c1.1, r_pm))], Some(0.0)),
        reg(3, "r2_air", "Air", vec![union(circle(c2.0, c2.1, r_gap)), subtract(circle(c2.0, c2.1, r_pm))], Some(0.0)),
        reg(4, "r2_pm", "N42 NdFeB", vec![union(circle(c2.0, c2.1, r_pm))], Some(0.0)),
        reg(5, "c1_go", "Copper", vec![union(rect(c1.0, 0.026, 0.010, 0.008))], Some(0.0)),
        reg(6, "c1_ret", "Copper", vec![union(rect(c1.0, -0.026, 0.010, 0.008))], Some(0.0)),
        reg(7, "c2_go", "Copper", vec![union(rect(c2.0, 0.026, 0.010, 0.008))], Some(0.0)),
        reg(8, "c2_ret", "Copper", vec![union(rect(c2.0, -0.026, 0.010, 0.008))], Some(0.0)),
    ];

    let mut bld = B::new("multi_sliding", "");
    let dom = bld.add(
        "mag_domain_2d",
        "Dom",
        200.0,
        100.0,
        &[
            ("formulation", ch("Magnetostatic")),
            ("depth", n(0.05)),
            ("elem", ch("Tri6")),
            ("size", n(0.003)),
            ("air_bc", ch("Dirichlet A=0")),
            ("regions", Value::Text(serde_json::to_string(&regions).unwrap())),
        ],
    );
    let w1 = bld.add(
        "mag_winding",
        "Coil1",
        60.0,
        60.0,
        &[
            ("region", Value::Text("c1_go".into())),
            ("return_region", Value::Text("c1_ret".into())),
            ("type", ch("Stranded")),
            ("turns", i(50)),
            ("i_src", f(FnSpec::Const { v: 10.0 })),
        ],
    );
    let w2 = bld.add(
        "mag_winding",
        "Coil2",
        60.0,
        140.0,
        &[
            ("region", Value::Text("c2_go".into())),
            ("return_region", Value::Text("c2_ret".into())),
            ("type", ch("Stranded")),
            ("turns", i(50)),
            ("i_src", f(FnSpec::Const { v: 10.0 })),
        ],
    );
    let pm1 = bld.add(
        "mag_magnet",
        "PM1",
        200.0,
        20.0,
        &[
            ("region", Value::Text("r1_pm".into())),
            ("grade", ch("N42 NdFeB")),
            ("dir_mode", ch("Uniform")),
            ("dir", v3(1.0, 0.0, 0.0)),
        ],
    );
    let pm2 = bld.add(
        "mag_magnet",
        "PM2",
        200.0,
        180.0,
        &[
            ("region", Value::Text("r2_pm".into())),
            ("grade", ch("N42 NdFeB")),
            ("dir_mode", ch("Uniform")),
            ("dir", v3(1.0, 0.0, 0.0)),
        ],
    );
    let l1 = bld.add(
        "mag_motion_link",
        "Link1",
        360.0,
        60.0,
        &[
            ("region", Value::Text("r1_pm,r1_air".into())),
            ("air_regions", Value::Text("r1_air".into())),
            ("motion", ch("Rotation")),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("origin", v3(c1.0, c1.1, 0.0)),
            ("sliding_band", b(true)),
            ("gap_radius", n(r_gap)),
            ("rotor_region", Value::Text("r1_pm,r1_air".into())),
        ],
    );
    let l2 = bld.add(
        "mag_motion_link",
        "Link2",
        360.0,
        140.0,
        &[
            ("region", Value::Text("r2_pm,r2_air".into())),
            ("air_regions", Value::Text("r2_air".into())),
            ("motion", ch("Rotation")),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("origin", v3(c2.0, c2.1, 0.0)),
            ("sliding_band", b(true)),
            ("gap_radius", n(r_gap)),
            ("rotor_region", Value::Text("r2_pm,r2_air".into())),
        ],
    );
    // Band 1 rotated +pi/2 (negative restoring T_z), Band 2 rotated -pi/2 (positive restoring T_z).
    let s1 =
        bld.add("shaft", "Shaft1", 520.0, 60.0, &[("inertia", n(0.01)), ("angle0", n(std::f64::consts::FRAC_PI_2))]);
    let s2 =
        bld.add("shaft", "Shaft2", 520.0, 140.0, &[("inertia", n(0.01)), ("angle0", n(-std::f64::consts::FRAC_PI_2))]);
    let sg1 = bld.add("shaft_ground", "Gnd1", 680.0, 20.0, &[]);
    let sg2 = bld.add("shaft_ground", "Gnd2", 680.0, 180.0, &[]);
    let sp1 = bld.add(
        "torsion_spring",
        "Hold1",
        680.0,
        60.0,
        &[("k", n(1.0e4)), ("c", n(0.0)), ("phase", n(std::f64::consts::FRAC_PI_2))],
    );
    let sp2 = bld.add(
        "torsion_spring",
        "Hold2",
        680.0,
        140.0,
        &[("k", n(1.0e4)), ("c", n(0.0)), ("phase", n(-std::f64::consts::FRAC_PI_2))],
    );
    for c in [w1, w2, pm1, pm2, l1, l2] {
        bld.con(c, "domain", dom, "domain");
    }
    bld.con(l1, "shaft", s1, "shaft");
    bld.con(l2, "shaft", s2, "shaft");
    bld.con(sp1, "A", s1, "shaft");
    bld.con(sp1, "B", sg1, "shaft");
    bld.con(sp2, "A", s2, "shaft");
    bld.con(sp2, "B", sg2, "shaft");

    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    assert!(validate(&p).iter().all(|iss| !iss.error), "multi-sliding model should validate cleanly");
    let r = run(&p, 0);
    let t1 = last(&r, "Link1", "torque z");
    let t2 = last(&r, "Link2", "torque z");
    assert!(t1.abs() > 0.05 && t2.abs() > 0.05, "both sliding bands must produce torque: t1={t1}, t2={t2}");
    assert!(t1 * t2 < 0.0, "opposite rotor angles must produce opposite torque signs: t1={t1}, t2={t2}");
    assert_rel_close(t1.abs(), t2.abs(), 0.08, "symmetric dual-rotor torque magnitudes");
}

#[test]
fn stator_reaction_on_fe_part_deforms_solid_without_warning() {
    // Take `mag_free_housing_reaction`, fix the rigid Rotor (and remove Pivot/Housing so only the
    // cantilevered elastic StatorFE has free static DOFs), and wire `TorqueLink.stator_body` to StatorFE:
    // validate must emit no FE-stator warning, StatorFE must deflect under the reaction wrench, and adding
    // a second motion link reacting onto the same StatorFE must accumulate (`+=`) rather than overwrite.
    let mut p = demo_id("mag_free_housing_reaction");
    let link_id = p.components.iter().find(|c| c.name == "TorqueLink").unwrap().id;
    let dom_id = p.components.iter().find(|c| c.name == "Magnet").unwrap().id;
    let rotor_id = p.components.iter().find(|c| c.name == "Rotor").unwrap().id;
    let housing_id = p.components.iter().find(|c| c.name == "Housing").unwrap().id;
    let pivot_id = p.components.iter().find(|c| c.name == "Pivot").unwrap().id;
    p.connections
        .retain(|c| c.a.comp != housing_id && c.b.comp != housing_id && c.a.comp != pivot_id && c.b.comp != pivot_id);
    p.components.retain(|c| c.id != housing_id && c.id != pivot_id);
    p.set(rotor_id, "fixed", b(true));

    // Add a soft elastic FE solid cantilevered at y = -0.04 and wire its "body" interface to stator_body.
    let fe_id = p.add("fe_solid", [800.0, 260.0]);
    p.comp_mut(fe_id).unwrap().name = "StatorFE".into();
    p.set(fe_id, "physics", ch("Elastic (corotational / ANCF)"));
    p.set(fe_id, "element", ch("Tetra 4 (corotational)"));
    p.set(fe_id, "E", n(1.0e7));
    p.set(fe_id, "nu", n(0.3));
    p.set(fe_id, "rho", n(2000.0));
    p.set(fe_id, "gravity", b(false));
    let mut asset = box_asset("StatorFE", [-0.15, 0.0, 0.0], [0.08, 0.08, 0.04], [0.0; 3]);
    asset.interfaces = vec![box_iface("base", [-0.20, -0.045, -0.03], [-0.10, -0.035, 0.03]), all_iface("body")];
    asset.mesh_spec = Some(MeshSpec {
        enabled: true,
        shape: ElemShape::Tet4,
        size: 0.035,
        min_size: 0.025,
        growth: 1.3,
        ..Default::default()
    });
    let aid = p.add_geometry(asset);
    p.bind_geometry(fe_id, aid, None, None);
    let fix_id = p.add("fixed_support", [800.0, 380.0]);
    assert!(p.connect((fix_id, "to"), (fe_id, "base")));
    assert!(p.connect((link_id, "stator_body"), (fe_id, "body")));

    let issues = validate(&p);
    assert!(issues.iter().all(|iss| !iss.error), "FE stator reaction model has validation errors: {issues:#?}");
    assert!(
        issues.iter().all(|iss| !iss.msg.contains("cannot take the stator reaction")),
        "obsolete FE stator warning should not appear: {issues:#?}"
    );

    p.study.kind = StudyKind::Static;
    let r1 = run(&p, 0);
    let u1 = last(&r1, "StatorFE", "part max displacement |u|");
    assert!(u1 > 1e-6, "FE stator part must deform under reaction wrench, got |u|_max = {u1:e} m");

    // Second motion link applying an identical reaction wrench to the same StatorFE must accumulate (+=),
    // doubling the small-strain linear deflection (whereas overwriting would keep u2 == u1).
    let mut p2 = p.clone();
    let link2_id = p2.add("mag_motion_link", [470.0, 320.0]);
    p2.comp_mut(link2_id).unwrap().name = "TorqueLink2".into();
    p2.set(link2_id, "region", Value::Text("armature".into()));
    p2.set(link2_id, "air_regions", Value::Text("air".into()));
    p2.set(link2_id, "motion", ch("Rotation"));
    p2.set(link2_id, "axis", v3(0.0, 0.0, 1.0));
    p2.set(link2_id, "origin", v3(-0.15, 0.0, 0.0));
    p2.set(link2_id, "force_method", ch("Virtual work"));
    assert!(p2.connect((link2_id, "domain"), (dom_id, "domain")));
    assert!(p2.connect((link2_id, "stator_body"), (fe_id, "body")));
    let r2 = run(&p2, 0);
    let u2 = last(&r2, "StatorFE", "part max displacement |u|");
    assert_rel_close(u2, 2.0 * u1, 0.08, "two links on one FE part must accumulate nodal forces (+=)");
}

#[test]
fn reluctance_0d_stator_reaction_conserves_momentum_and_offset_com_gets_exact_moment() {
    // 1. Momentum conservation between a free mover and free stator on a 0D `mag_reluctance` gap.
    let (m_mover, m_stator) = (0.2, 0.5);
    let (ni, area, g0) = (120.0, 4e-4, 2e-3);
    let mut bld = B::new("reluctance_recoil", "");
    let mmf =
        bld.add("mag_mmf", "Coil", 80.0, 100.0, &[("mode", ch("Imposed MMF")), ("mmf", f(FnSpec::Const { v: ni }))]);
    let gap = bld.add(
        "mag_reluctance",
        "Gap",
        240.0,
        100.0,
        &[("gap", n(g0)), ("area", n(area)), ("axis", v3(0.0, 0.0, 1.0)), ("stroke_scale", n(-1.0))],
    );
    let mref = bld.add("mag_ground", "MagRef", 160.0, 220.0, &[]);
    let mover = bld.add(
        "body",
        "Mover",
        400.0,
        60.0,
        &[("mass_mode", ch("Point mass")), ("mass", n(m_mover)), ("pos", v3(0.0, 0.0, 0.0))],
    );
    let stator = bld.add(
        "body",
        "Stator",
        400.0,
        160.0,
        &[("mass_mode", ch("Point mass")), ("mass", n(m_stator)), ("pos", v3(0.0, 0.0, 0.0))],
    );
    bld.con(mref, "m", mmf, "a");
    bld.con(mmf, "b", gap, "a");
    bld.con(gap, "b", mref, "m");
    bld.con(gap, "mech", mover, "frame");
    bld.con(gap, "stator_body", stator, "frame");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 0.005;
    p.study.dt = 1e-4;
    p.study.out_dt = 1e-4;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);
    let vz_m = channel(&r, "Mover", "velocity z");
    let vz_s = channel(&r, "Stator", "velocity z");
    let p_m = m_mover * *vz_m.last().unwrap();
    assert!(p_m.abs() > 1e-3, "mover must accelerate under gap force: m*v = {p_m} kg m/s");
    for k in 0..r.time.len() {
        let p_tot = m_mover * vz_m[k] + m_stator * vz_s[k];
        assert!(p_tot.abs() < 1e-6 * p_m.abs(), "t = {}: linear momentum not conserved: {p_tot:e}", r.time[k]);
    }

    // 2. Offset COM on a mesh rigid body (ChBodyAuxRef): gap force F = +F_z e_z applied at ref origin [0, 0, 0]
    // with COM at [dx, 0, 0] produces torque (p_ref - p_com) x F = [-dx, 0, 0] x [0, 0, F_z] = [0, +dx * F_z, 0]
    // about COM. Because `body_get` reports the ref-frame velocity v_ref_z = v_com_z + omega_y * dx,
    // omega_y / v_ref_z = (m * dx) / (I_yy + m * dx^2) for small angles.
    let (m_off, iyy, dx_com) = (1.0, 0.02, 0.05);
    let mut b2 = B::new("reluctance_offset_com", "");
    let mmf2 =
        b2.add("mag_mmf", "Coil", 80.0, 100.0, &[("mode", ch("Imposed MMF")), ("mmf", f(FnSpec::Const { v: ni }))]);
    let gap2 = b2.add(
        "mag_reluctance",
        "Gap",
        240.0,
        100.0,
        &[("gap", n(g0)), ("area", n(area)), ("axis", v3(0.0, 0.0, 1.0)), ("stroke_scale", n(-1.0))],
    );
    let mref2 = b2.add("mag_ground", "MagRef", 160.0, 220.0, &[]);
    let body2 = b2.add(
        "body",
        "OffsetBody",
        400.0,
        100.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m_off)),
            ("com", v3(dx_com, 0.0, 0.0)),
            ("inertia", v3(iyy, iyy, iyy)),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    let off_asset = box_asset("OffsetMesh", [dx_com, 0.0, 0.0], [0.06, 0.04, 0.04], [0.0; 3]);
    let off_aid = b2.p.add_geometry(off_asset);
    b2.p.bind_geometry(body2, off_aid, None, None);
    b2.con(mref2, "m", mmf2, "a");
    b2.con(mmf2, "b", gap2, "a");
    b2.con(gap2, "b", mref2, "m");
    b2.con(gap2, "mech", body2, "frame");

    let mut p2 = b2.p;
    p2.study.kind = StudyKind::Transient;
    p2.study.t_end = 0.002;
    p2.study.dt = 1e-4;
    p2.study.out_dt = 1e-4;
    p2.study.gravity = [0.0; 3];
    let r2 = run(&p2, 0);
    let f0_exact = 0.5 * MU0 * area * ni * ni / (g0 * g0);
    assert_rel_close(channel(&r2, "Gap", "force")[0], f0_exact, 1e-3, "initial gap force");
    let vz_ref_end = last(&r2, "OffsetBody", "velocity z");
    let wy_end = last(&r2, "OffsetBody", "angular velocity y");
    assert!(
        vz_ref_end > 1e-4 && wy_end > 1e-4,
        "offset COM body must translate (+z) and pitch (+y): vz={vz_ref_end}, wy={wy_end}"
    );
    let expected_ratio = (m_off * dx_com) / (iyy + m_off * dx_com * dx_com);
    assert_rel_close(wy_end / vz_ref_end, expected_ratio, 0.03, "offset-COM pitch/heave ratio m*dx/(I_yy + m*dx^2)");
}
