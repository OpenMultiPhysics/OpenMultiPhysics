//! 3-segment 3D tendon-steered articulated continuum mast with body-mounted pinhole eyelets.
use crate::prelude::*;
use std::f64::consts::PI;

// Physical parameters (SI):
// Three identical upright cylindrical segments (length L = 0.25 m, radius r = 0.030 m, mass m = 0.20 kg each,
// total height H = 0.75 m, total mass 0.60 kg) linked in series by 3 spherical joints at z = 0.00, 0.25, 0.50 m.
// Each joint carries a pure rotational compliant bushing (kt = 0, ct = 0, kr = [8, 8, 12] N*m/rad,
// cr = [0.60, 0.60, 0.60] N*m*s/rad) well above upright gravity buckling (~2.21 N*m/rad at base).
// Three antagonistic spatial_tendon cables spaced 120 deg apart (phi = 0, 120, 240 deg) at routing radius
// R = 0.050 m run from ground anchors (z = 0) through body-mounted pinhole eyelets at the top of Seg1 and Seg2
// to distal anchors at the top of Seg3 (z = 0.75 m).
const L_SEG: f64 = 0.25;
const R_SEG: f64 = 0.030;
const M_SEG: f64 = 0.20;
const R_RING: f64 = 0.050;
const K_BEND: f64 = 8.0;
const K_TWIST: f64 = 12.0;
const C_ROT: f64 = 0.60;
const K_TENDON: f64 = 4.0e3;
const C_TENDON: f64 = 80.0;
const P_PRE: f64 = 0.002;
const P_PULL: f64 = 0.045;
const P_SLACK: f64 = -0.080;
const G: f64 = 9.81;

/// Smooth cosine-blended two-stage payout profile for Tendon1:
/// holds P_PRE on [0, 0.2], eases to P_SLACK over [0.2, 1.0], holds [1.0, 1.3],
/// then reels in to P_PULL over [1.3, 2.1] and holds through t_end = 2.6 s.
fn tendon1_payout_table() -> FnSpec {
    let mut pts = vec![[0.0, P_PRE], [0.2, P_PRE]];
    let n_ramp = 12;
    for k in 1..=n_ramp {
        let u = (k as f64) / (n_ramp as f64);
        let s = 0.5 * (1.0 - (PI * u).cos());
        pts.push([0.2 + 0.8 * u, P_PRE + (P_SLACK - P_PRE) * s]);
    }
    pts.push([1.3, P_SLACK]);
    for k in 1..=n_ramp {
        let u = (k as f64) / (n_ramp as f64);
        let s = 0.5 * (1.0 - (PI * u).cos());
        pts.push([1.3 + 0.8 * u, P_SLACK + (P_PULL - P_SLACK) * s]);
    }
    pts.push([2.6, P_PULL]);
    FnSpec::Table { pts }
}

/// Bolted base plate of the mast with the spigot of the root joint.
fn base_asset() -> GeometryAsset {
    let cyl = |a: [f64; 3], b: [f64; 3], radius: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(radius) };
    let mut shapes = vec![("Plate", cyl([0.0, 0.0, -0.03], [0.0, 0.0, -0.008], 0.085)), ("Spigot", cyl([0.0, 0.0, -0.01], [0.0, 0.0, 0.0], 0.036))];
    for (name, deg) in
        [("Bolt 1", 30.0_f64), ("Bolt 2", 90.0), ("Bolt 3", 150.0), ("Bolt 4", 210.0), ("Bolt 5", 270.0), ("Bolt 6", 330.0)]
    {
        let (s, c) = deg.to_radians().sin_cos();
        shapes.push((name, cyl([0.07 * c, 0.07 * s, -0.009], [0.07 * c, 0.07 * s, -0.001], 0.007)));
    }
    cad_union("BasePlate", shapes)
}

/// 3-segment articulated continuum mast steered in 3D by 3 antagonistic pinhole-routed `spatial_tendon` cables.
///
/// Analytic constant-curvature reference (3 joints, L_tot = 0.75 m, R = 0.050 m, k_b = 8.0 N*m/rad,
/// k_tendon = 4000 N/m, p_pull = 0.045 m):
/// - Zero-gravity constant-curvature bend angle for single-cable actuation (Stage 1, t = 1.0..1.3 s):
///     Theta_0 = (3 * R * k_tendon * p_pull) / (k_b + 3 * R^2 * k_tendon)
///             = (3 * 0.05 * 4000 * 0.045) / (8.0 + 30.0) = 0.7105 rad (40.7 deg),
///     T_0 = k_tendon * (p_pull - R * Theta_0) = 37.9 N.
/// - Including upright gravity assist (~15% on the 0.60 kg mast), Stage 1 settles near total bend
///   Theta ~ 0.76 rad (~44 deg) with pure planar +X tip deflection:
///     x_tip ~ (L_tot / Theta) * (1 - cos(Theta)) ~ 0.27 m, y_tip = 0.000 m (exact symmetry),
///     z_tip ~ (L_tot / Theta) * sin(Theta) ~ 0.68 m (~70 mm vertical foreshortening).
/// - Stage 2 (t = 2.1..2.6 s): co-actuating Tendon0 (0 deg) and Tendon1 (120 deg) identically to
///   p = 0.045 m steers the tip smoothly into 3D along the exact 60 deg bisector:
///     atan2(y_tip, x_tip) = 60.0 deg (y_tip / x_tip = sqrt(3) = 1.732), while Tendon0 and Tendon1
///     carry symmetric tensions and Tendon2 remains slack.
pub fn build() -> Project {
    let theta_cc = (3.0 * R_RING * K_TENDON * P_PULL) / (K_BEND + 3.0 * R_RING * R_RING * K_TENDON);
    let t0_cc = K_TENDON * (P_PULL - R_RING * theta_cc);
    let l_tot = 3.0 * L_SEG;
    let x_cc = (l_tot / theta_cc) * (1.0 - theta_cc.cos());
    let z_cc = (l_tot / theta_cc) * theta_cc.sin();

    let mut b = B::new(
        "3D continuum mast - three-tendon antagonistic steering",
        &format!(
            "A 3-segment upright articulated continuum mast (Seg1, Seg2, Seg3: each L = {L_SEG:.2} m, \
             m = {M_SEG:.2} kg, total height {l_tot:.2} m) linked by three Spherical Joints (Joint1–Joint3) \
             with compliant rotational bushings (k_bend = {K_BEND:.1} N·m/rad, k_twist = {K_TWIST:.1} N·m/rad, \
             c_rot = {C_ROT:.2} N·m·s/rad; kt = ct = 0 so translation is purely spherical). Three antagonistic \
             Spatial Tendons (Tendon0 at 0 deg, Tendon1 at 120 deg, Tendon2 at 240 deg; k = 4 kN/m, \
             c = 80 N·s/m) run from ground anchors at radius R = {R_RING:.3} m through body-mounted \
             pinhole eyelets at the top of Seg1 and Seg2 to distal anchors on Seg3. Stage 1 (0.2–1.0 s) \
             reels in Tendon0 to {p_mm:.0} mm while paying out Tendon1 and Tendon2, bending the mast \
             smoothly in the XZ plane toward +X; Stage 2 (1.3–2.1 s) additionally reels in Tendon1 to \
             {p_mm:.0} mm, steering the tip smoothly in 3D onto the 60 deg bisector. Analytic \
             constant-curvature check (zero-gravity baseline): single-tendon bend angle is \
             Θ₀ = 3·R·k·p/(k_b + 3·R²·k) = {theta_cc:.3} rad ({deg:.1} deg) with T₀ ≈ {t0_cc:.1} N \
             (x_tip ≈ {x_cc:.2} m, z_tip ≈ {z_cc:.2} m; gravity adds ~15% bend); Stage 1 holds exact \
             planar symmetry y_tip = 0.000 m, and Stage 2 settles on the exact 60 deg azimuth \
             (y_tip / x_tip = √3 = 1.732) with symmetric tensions in Tendon0 and Tendon1. Plot \
             TipProbe | position x, position y, position z and Tendon0 / Tendon1 | tension_end, length.",
            p_mm = P_PULL * 1.0e3,
            deg = theta_cc.to_degrees(),
        ),
    );

    b.note(
        60.0,
        20.0,
        "3-segment spherical-joint continuum mast steered in 3D by 3 antagonistic pinhole-routed tendons (0°, 120°, 240°): Stage 1 bends along +X (0°), Stage 2 steers onto 60° bisector.",
    );

    let base = b.add("ground", "Base", 80.0, 260.0, &[]);
    // Grounded floor and circular mounting base plate (R = 0.085 m > R_RING = 0.050 m) anchoring all 3 tendons
    let floor = b.add("floor", "Floor", 80.0, 420.0, &[("friction", n(0.6)), ("restitution", n(0.05))]);
    b.set_geom(floor, box_asset("Floor", [0.15, 0.15, -0.055], [0.90, 0.90, 0.05], [0.0; 3]));
    let base_plate = b.add("body", "BasePlate", 80.0, 340.0, &[("fixed", yes()), ("pos", v3(0.0, 0.0, 0.0))]);
    b.set_geom(base_plate, base_asset());
    b.p.comp_mut(base_plate).unwrap().material = Some("steel_s355".into());

    let seg1 = b.add(
        "body",
        "Seg1",
        340.0,
        260.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_SEG)),
            // of the union of the tube (r = R_SEG) and the 12 mm spacer disk of 55 mm radius at its top
            ("com", v3(0.0, 0.0, 0.012113773)),
            ("inertia", v3(0.001254923, 0.001254923, 0.00012018171)),
            ("pos", v3(0.0, 0.0, 0.5 * L_SEG)),
        ],
    );
    let seg2 = b.add(
        "body",
        "Seg2",
        600.0,
        260.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_SEG)),
            // of the union of the tube (r = R_SEG) and the 12 mm spacer disk of 55 mm radius at its top
            ("com", v3(0.0, 0.0, 0.012113773)),
            ("inertia", v3(0.001254923, 0.001254923, 0.00012018171)),
            ("pos", v3(0.0, 0.0, 1.5 * L_SEG)),
        ],
    );
    let seg3 = b.add(
        "body",
        "Seg3",
        860.0,
        260.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_SEG)),
            // of the union of the tube (r = R_SEG) and the 12 mm spacer disk of 55 mm radius at its top
            ("com", v3(0.0, 0.0, 0.012113773)),
            ("inertia", v3(0.001254923, 0.001254923, 0.00012018171)),
            ("pos", v3(0.0, 0.0, 2.5 * L_SEG)),
        ],
    );
    // mast tube with its spacer disk and the three tendon eyes (one CAD part for the three segments)
    for seg in [seg1, seg2, seg3] {
        b.p.comp_mut(seg).unwrap().material = Some("al_6061_t6".into());
    }
    let seg_geom = import_step(&mut b, seg1, "mast_segment");
    b.bind_geom(seg2, seg_geom);
    b.bind_geom(seg3, seg_geom);

    // Spherical joints + compliant rotational bushings at z = 0.00, 0.25, 0.50 m
    let pairs = [
        ("Joint1", "Spring1", seg1, base, 0.0, 210.0_f32),
        ("Joint2", "Spring2", seg2, seg1, L_SEG, 470.0_f32),
        ("Joint3", "Spring3", seg3, seg2, 2.0 * L_SEG, 730.0_f32),
    ];
    for (jname, sname, child, parent, zj, x_ui) in pairs {
        let j = b.add("spherical", jname, x_ui, 210.0, &[("pos", v3(0.0, 0.0, zj))]);
        b.con(j, "A", child, "frame");
        b.con(j, "B", parent, "frame");

        let sp = b.add(
            "bushing",
            sname,
            x_ui,
            310.0,
            &[
                ("pos", v3(0.0, 0.0, zj)),
                ("axis", v3(0.0, 0.0, 1.0)),
                ("type", ch("Generic (6 DOF)")),
                ("kt", v3(0.0, 0.0, 0.0)),
                ("ct", v3(0.0, 0.0, 0.0)),
                ("kr", v3(K_BEND, K_BEND, K_TWIST)),
                ("cr", v3(C_ROT, C_ROT, C_ROT)),
            ],
        );
        b.con(sp, "A", child, "frame");
        b.con(sp, "B", parent, "frame");
    }

    // Distal tip position probe at the top of Seg3 (local z = +L_SEG/2 -> initial world z = 0.75 m)
    let tip = b.add("point_probe", "TipProbe", 1020.0, 260.0, &[("point", v3(0.0, 0.0, 0.5 * L_SEG))]);
    b.con(tip, "at", seg3, "frame");

    // Three antagonistic spatial tendons at 0 deg, 120 deg, 240 deg routed through body-mounted pinhole eyelets
    let payouts = [
        FnSpec::Step { t0: 0.2, y0: P_PRE, t1: 1.0, y1: P_PULL },
        tendon1_payout_table(),
        FnSpec::Step { t0: 0.2, y0: P_PRE, t1: 1.0, y1: P_SLACK },
    ];
    let tendon_names = ["Tendon0", "Tendon1", "Tendon2"];
    let tendon_xs = [240.0_f32, 500.0_f32, 760.0_f32];
    let z_top = 0.5 * L_SEG;

    for (idx, (tname, x_ui)) in tendon_names.iter().zip(tendon_xs.iter()).enumerate() {
        let phi = (idx as f64) * (2.0 * PI / 3.0);
        let rx = R_RING * phi.cos();
        let ry = R_RING * phi.sin();
        let path_json = format!(
            r#"[{{"kind":"anchor","body":"ground","pos":[{rx:.6},{ry:.6},0.0]}},{{"kind":"pinhole","body":"Seg1","pos":[{rx:.6},{ry:.6},{z_top:.6}],"mu":0.0}},{{"kind":"pinhole","body":"Seg2","pos":[{rx:.6},{ry:.6},{z_top:.6}],"mu":0.0}},{{"kind":"anchor","body":"Seg3","pos":[{rx:.6},{ry:.6},{z_top:.6}]}}]"#
        );
        let _t = b.add(
            "spatial_tendon",
            tname,
            *x_ui,
            100.0,
            &[
                ("path_json", txt(&path_json)),
                ("stiffness", n(K_TENDON)),
                ("damping", n(C_TENDON)),
                ("rest_length", n(0.0)),
                ("v_eps", n(1.0e-3)),
                ("winch_radius", n(0.02)),
                ("payout", f(payouts[idx].clone())),
            ],
        );
    }

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, -G];
    s.t_end = 2.60;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}
