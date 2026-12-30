use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};
use omp_core::geom::ExtrudeTarget;
use std::f64::consts::{PI, TAU};

/// Normal module of the gear pair [m]: pitch radius = module x teeth / 2.
const MODULE: f64 = 0.01;
/// Face width of gears A and B [m].
const GEAR_FACE_WIDTH: f64 = 0.05;

/// A profile in the x-y plane extruded from `-width / 2` to `width / 2`.
fn extruded(profile: Vec<[f64; 2]>, width: f64) -> GeomOp {
    let outline = GeomFeature {
        id: 1,
        name: "Outline".into(),
        enabled: true,
        op: Union,
        region: None,
        shape: GeomOp::Polygon { pts: profile.into_iter().map(pv2).collect() },
    };
    GeomOp::Extrude2D {
        profile: Box::new(ExtrudeTarget::Inline { features: vec![outline] }),
        origin: pv3([0.0, 0.0, -width / 2.0]),
        rot_deg: pv3([0.0; 3]),
        dir: pv3([0.0, 0.0, width]),
    }
}

/// Parametric watertight 3D involute spur gear asset with bore, recessed web, hub, optional
/// lightening holes, backlash, tip relief, lead crowning, and face edge chamfers.
#[allow(clippy::too_many_arguments)]
fn gear_asset(
    name: &str,
    teeth: u32,
    mate_teeth: u32,
    bore_radius_m: f64,
    rim_thickness_m: f64,
    hub_radius_m: f64,
    lightening_holes: u32,
    lightening_hole_radius_m: f64,
    phase_deg: f64,
) -> GeometryAsset {
    cad_union(
        name,
        vec![(
            "Gear",
            GeomOp::Gear {
                gear_kind: "External".into(),
                tooth_form: "Spur".into(),
                teeth,
                mate_teeth,
                module_m: pnum(MODULE),
                pressure_angle_deg: pnum(20.0),
                helix_angle_deg: pnum(0.0),
                shaft_angle_deg: pnum(90.0),
                face_width_m: pnum(GEAR_FACE_WIDTH),
                profile_shift: pnum(0.0),
                ha_star: pnum(1.0),
                hf_star: pnum(1.25),
                rho_fp_star: pnum(0.38),
                backlash_m: pnum(1e-4),
                tip_relief_m: pnum(30e-6),
                tip_relief_len_frac: pnum(0.25),
                tip_relief_exp: pnum(1.5),
                root_relief_m: pnum(0.0),
                profile_crowning_m: pnum(0.0),
                lead_crowning_m: pnum(20e-6),
                end_relief_m: pnum(0.0),
                helix_slope_mod_m: pnum(0.0),
                tip_chamfer_m: pnum(0.0),
                edge_chamfer_m: pnum(5e-4),
                bore_radius_m: pnum(bore_radius_m),
                rim_thickness_m: pnum(rim_thickness_m),
                hub_radius_m: pnum(hub_radius_m),
                hub_length_m: pnum(GEAR_FACE_WIDTH),
                web_thickness_m: pnum(0.02),
                lightening_holes,
                lightening_hole_radius_m: pnum(lightening_hole_radius_m),
                center: pv3([0.0; 3]),
                rot_deg: pv3([0.0; 3]),
                phase_deg: pnum(phase_deg),
            },
        )],
    )
}

/// Outline of a toothed belt pulley: the belt's pitch line (radius `r`) runs 2 mm outside the tooth tips.
fn pulley_outline(teeth: u32, r: f64) -> Vec<[f64; 2]> {
    let pitch = TAU / f64::from(teeth);
    let mut pts = Vec::new();
    for k in 0..teeth {
        for (rho, f) in [(r - 0.012, -0.25), (r - 0.002, -0.12), (r - 0.002, 0.12), (r - 0.012, 0.25)] {
            let a = pitch * (f64::from(k) + f);
            pts.push([rho * a.cos(), rho * a.sin()]);
        }
    }
    pts
}

/// A belt pulley wheel about z: toothed rim, recessed web on both faces (between `hub` and `rim`),
/// `holes` round lightening holes (circle radius, hole radius) and its shaft, which reaches down to the bearing.
fn pulley_asset(
    name: &str,
    outline: Vec<[f64; 2]>,
    width: f64,
    hub: f64,
    rim: f64,
    holes: Option<(f64, f64)>,
) -> GeometryAsset {
    let cyl = |x: f64, y: f64, z0: f64, z1: f64, r: f64| GeomOp::Cylinder {
        a: pv3([x, y, z0]),
        b: pv3([x, y, z1]),
        radius: pnum(r),
    };
    let face = width / 2.0;
    let mut shapes = vec![
        ("Teeth", Union, extruded(outline, width)),
        ("Web recess front", Subtract, cyl(0.0, 0.0, face - 0.015, face + 0.01, rim)),
        ("Web recess rear", Subtract, cyl(0.0, 0.0, -face - 0.01, -face + 0.015, rim)),
        ("Hub", Union, cyl(0.0, 0.0, -face, face, hub)),
    ];
    if let Some((at, r)) = holes {
        let names = ["Hole 1", "Hole 2", "Hole 3", "Hole 4", "Hole 5", "Hole 6"];
        for (k, hole) in names.into_iter().enumerate() {
            let (s, c) = (TAU * k as f64 / 6.0).sin_cos();
            shapes.push((hole, Subtract, cyl(at * c, at * s, -face, face, r)));
        }
    }
    shapes.push(("Shaft", Union, cyl(0.0, 0.0, -0.08, face + 0.02, 0.02)));
    let key =
        GeomOp::Box { center: pv3([0.02, 0.0, face + 0.01]), size: pv3([0.008, 0.01, 0.02]), rot_deg: pv3([0.0; 3]) };
    shapes.push(("Key", Union, key));
    cad_csg(name, shapes)
}

pub fn build() -> Project {
    let mut b = B::new(
        "Gear train and pulley",
        "After demo_MBS_gears: a motor drives gear A, which meshes with gear B (ChLinkLockGear); a belt pulley (ChLinkLockPulley) couples gear B to wheel C. The gears and pulleys carry tooth counts (20 : 40 gear pair, 40 : 30 toothed belt) that are consistent with the pitch radii. Shafts are revolute joints at each body origin. Check: the speed ratios follow the tooth counts, omega_B = -omega_A * 20 / 40 = -3 rad/s and omega_C = omega_B * 40 / 30 = -4 rad/s for the 6 rad/s motor (wheel C at -4 rad/s from the first sample). The gears are parametric involute solids of module 10 mm (20 deg pressure angle, 50 mm face width, 0.2 mm backlash, 30 um tip relief, 20 um lead crowning, 0.5 mm edge chamfer) and wheel C is a belt pulley; mass and inertia are those of solid 50 mm discs of the pitch radius with 1000 kg/m^3.",
    );
    let gnd = b.add("ground", "Truss", 80.0, 360.0, &[]);
    // mass and inertia of solid 50 mm discs of the pitch radius with 1000 kg/m^3; the teeth are drawn only
    let wheel = |b: &mut B, name: &str, x: f32, r: f64, pos: Value| {
        let m = 1000.0 * PI * r * r * 0.05;
        let across = m * (3.0 * r * r + 0.05 * 0.05) / 12.0;
        let params = [
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m)),
            ("inertia", v3(across, across, m * r * r / 2.0)),
            ("pos", pos),
        ];
        b.add("body", name, x, 80.0, &params)
    };
    let ga = wheel(&mut b, "GearA", 280.0, 0.1, v3(0.0, 0.0, 0.0));
    b.set_geom(ga, gear_asset("GearA", 20, 40, 0.02, 0.0175, 0.035, 0, 0.0, 0.0));
    let gb = wheel(&mut b, "GearB", 520.0, 0.2, v3(0.3, 0.0, 0.0));
    // half a pitch turned, so that a gap faces the tooth of gear A on the line of centers
    b.set_geom(gb, gear_asset("GearB", 40, 20, 0.02, 0.0225, 0.045, 6, 0.03, 180.0 / 40.0));
    let wc = wheel(&mut b, "WheelC", 760.0, 0.15, v3(0.3, 0.6, 0.0));
    b.set_geom(wc, pulley_asset("WheelC", pulley_outline(30, 0.15), 0.04, 0.038, 0.12, Some((0.08, 0.024))));
    let mot = b.add(
        "motor_rot",
        "Motor",
        280.0,
        240.0,
        &[
            ("mode", ch("Speed")),
            ("fn", f(FnSpec::Const { v: 6.0 })),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    let rb = b.add("revolute", "ShaftB", 520.0, 240.0, &[("pos", v3(0.3, 0.0, 0.0))]);
    let rc = b.add("revolute", "ShaftC", 760.0, 240.0, &[("pos", v3(0.3, 0.6, 0.0))]);
    let gear = b.add(
        "gear_3d",
        "GearAB",
        400.0,
        160.0,
        &[
            ("sizing", ch("Module & teeth")),
            ("tooth_form", ch("Spur")),
            ("module_mm", n(10.0)),
            ("teeth_a", i(20)),
            ("teeth_b", i(40)),
            ("face_width_mm", n(50.0)),
            ("backlash_mm", n(0.2)),
            ("tip_relief_um", n(30.0)),
            ("tip_relief_b_um", n(30.0)),
            ("lead_crowning_um", n(20.0)),
            ("edge_chamfer_mm", n(0.5)),
        ],
    );
    let pul = b.add(
        "pulley",
        "Belt",
        640.0,
        160.0,
        &[("ra", n(0.2)), ("rb", n(0.15)), ("teeth_a", i(40)), ("teeth_b", i(30))],
    );
    b.con(mot, "rotor", ga, "frame");
    b.con(mot, "stator", gnd, "frame");
    b.con(rb, "A", gb, "frame");
    b.con(rb, "B", gnd, "frame");
    b.con(rc, "A", wc, "frame");
    b.con(rc, "B", gnd, "frame");
    b.con(gear, "A", ga, "frame");
    b.con(gear, "B", gb, "frame");
    b.con(pul, "A", gb, "frame");
    b.con(pul, "B", wc, "frame");
    let s = &mut b.p.study;
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    b.p
}
