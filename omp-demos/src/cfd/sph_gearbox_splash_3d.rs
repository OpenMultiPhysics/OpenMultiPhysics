use crate::prelude::*;
use omp_core::geom::ExtrudeTarget;
use omp_core::materials::{MaterialAppearance, find_builtin_material};
use omp_core::sph::defs::{BODY_HEATS, BODY_SOURCES, DETAIL_LEVELS, DIMS, FLUIDS, LIQUID_SOURCES, OUTPUT_DETAILS, PLANES, SOLVERS, WALL_MODES};

/// Outline of an involute spur gear in its plane: `z` teeth of module `m` with profile shift `x`, pressure angle 20°.
/// Every flank runs from the root circle over three points of the involute to the tip circle.
fn gear_profile(z: usize, m: f64, x: f64) -> Vec<[f64; 2]> {
    let alpha = 20.0f64.to_radians();
    let pitch_r = 0.5 * m * z as f64;
    let base_r = pitch_r * alpha.cos();
    let tip_r = pitch_r + m * (1.0 + x);
    let root_r = pitch_r - m * (1.25 - x);
    let inv = |a: f64| a.tan() - a;
    // half angle of a tooth at radius r
    let psi = |r: f64| (std::f64::consts::FRAC_PI_4 + x * alpha.tan()) * m / pitch_r + inv(alpha) - inv((base_r / r).acos());
    let flank = [(root_r, psi(base_r)), (base_r, psi(base_r)), (0.5 * (base_r + tip_r), psi(0.5 * (base_r + tip_r))), (tip_r, psi(tip_r))];
    let mut pts = Vec::with_capacity(z * 2 * flank.len());
    for k in 0..z {
        let c = std::f64::consts::TAU * k as f64 / z as f64;
        for &(r, h) in &flank {
            pts.push([r * (c - h).cos(), r * (c - h).sin()]);
        }
        for &(r, h) in flank.iter().rev() {
            pts.push([r * (c + h).cos(), r * (c + h).sin()]);
        }
    }
    pts
}

/// Gear wheel on its shaft along y: 20 teeth of module 5 mm (profile shift 0.2, tip radius 56 mm), 44 mm face width,
/// a recessed web, a hub and two journals.
fn gear_asset() -> GeometryAsset {
    let teeth = GeomOp::Extrude2D {
        profile: Box::new(ExtrudeTarget::Inline {
            features: vec![geom_union(GeomOp::Polygon { pts: gear_profile(20, 0.005, 0.2).into_iter().map(pv2).collect() })],
        }),
        origin: pv3([0.0, -0.022, 0.0]),
        rot_deg: pv3([90.0, 0.0, 0.0]),
        dir: pv3([0.0, 0.044, 0.0]),
    };
    let cyl = |y0: f64, y1: f64, r: f64| GeomOp::Cylinder { a: pv3([0.0, y0, 0.0]), b: pv3([0.0, y1, 0.0]), radius: pnum(r) };
    cad_csg(
        "SpurGearRotor",
        vec![
            ("Teeth", BoolOpOrMod::Union, teeth),
            ("Web recess front", BoolOpOrMod::Subtract, cyl(-0.030, -0.014, 0.038)),
            ("Web recess rear", BoolOpOrMod::Subtract, cyl(0.014, 0.030, 0.038)),
            ("Hub", BoolOpOrMod::Union, cyl(-0.026, 0.026, 0.020)),
            ("Shaft journals", BoolOpOrMod::Union, cyl(-0.064, 0.064, 0.011)),
        ],
    )
}

/// Sump housing around the fluid box: walls and lid flange with its screws, two bearing caps, a drain plug and two
/// mounting feet. Drawn only: the SPH walls are those of the fluid domain.
fn housing_asset() -> GeometryAsset {
    let plate = |c: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    let cyl = |a: [f64; 3], b: [f64; 3], r: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(r) };
    let mut shapes: Vec<(String, GeomOp)> = vec![
        ("Floor".into(), plate([0.0, 0.0, -0.114], [0.256, 0.136, 0.008])),
        ("End wall left".into(), plate([-0.124, 0.0, 0.0], [0.008, 0.136, 0.224])),
        ("End wall right".into(), plate([0.124, 0.0, 0.0], [0.008, 0.136, 0.224])),
        ("Side wall front".into(), plate([0.0, -0.064, 0.0], [0.240, 0.008, 0.224])),
        ("Side wall rear".into(), plate([0.0, 0.064, 0.0], [0.240, 0.008, 0.224])),
        ("Lid".into(), plate([0.0, 0.0, 0.114], [0.264, 0.144, 0.008])),
        ("Drain plug".into(), cyl([0.128, 0.0, -0.098], [0.140, 0.0, -0.098], 0.009)),
        ("Foot left".into(), plate([-0.09, 0.0, -0.124], [0.04, 0.17, 0.012])),
        ("Foot right".into(), plate([0.09, 0.0, -0.124], [0.04, 0.17, 0.012])),
    ];
    for (i, (x, y)) in [(-0.118, -0.058), (0.0, -0.062), (0.118, -0.058), (-0.118, 0.058), (0.0, 0.062), (0.118, 0.058)]
        .into_iter()
        .enumerate()
    {
        shapes.push((format!("Lid screw {}", i + 1), cyl([x, y, 0.117], [x, y, 0.124], 0.005)));
    }
    for (side, s) in [("front", -1.0), ("rear", 1.0)] {
        shapes.push((format!("Bearing cap {side}"), cyl([0.0, s * 0.060, -0.02], [0.0, s * 0.076, -0.02], 0.024)));
        for k in 0..4 {
            let a = std::f64::consts::FRAC_PI_4 + std::f64::consts::FRAC_PI_2 * k as f64;
            let (x, z) = (0.018 * a.cos(), -0.02 + 0.018 * a.sin());
            shapes.push((format!("Cap screw {side} {}", k + 1), cyl([x, s * 0.074, z], [x, s * 0.080, z], 0.0035)));
        }
    }
    cad_union("GearboxSumpHousing", shapes.iter().map(|(name, op)| (name.as_str(), op.clone())).collect())
}

/// 3D gearbox oil-bath churning and splash cooling using thermal DFSPH with two-way rigid-body FSI
/// and lumped thermal network coupling.
///
/// Closed oil sump `0.24 m × 0.12 m × 0.22 m` (`Δx = 12 mm`, SAE 5W-30 oil at `80 °C`: `ρ₀ = 835 kg/m³`,
/// `ν = 1.60×10⁻⁵ m²/s`, `k = 0.138 W/(m·K)`, `c_p = 2130 J/(kg·K)`, gravity along `−z`, conduction on, buoyancy off).
/// Oil bath `0.22 m × 0.10 m × 0.07 m` centered at `z = −0.065`: 776 particles (1.155 kg) after the submerged teeth
/// are cut out. The wheel turns at `ω = 60 rad/s` (573 rpm, tip speed `3.4 m/s`): the oil it carries can rise by
/// `v²/(2g) ≈ 0.57 m`, so it reaches the whole casing (at a tenth of that speed the rise is only 6 mm and oil stays
/// in the tooth gaps). The heat capacity 900 J/K is that of about 2 kg of steel.
///
/// Checks:
/// - Closed-sump oil mass conservation on 'Oil sump'.
/// - Churning drag scale (bluff-blade estimate, `(1/8)·C_d·ρ₀·b·ω²·R⁴` with `C_d ≈ 1.4`, `b = 44 mm`,
///   `R = 56 mm`): `≈ 0.23 N·m`; run: entry spikes up to 0.45 N·m, mean 0.06 N·m over 0.3 to 0.6 s (the wheel then
///   turns in an aerated bath).
/// - 'Splash probe' at `[0.06, 0, 0.04]` starts dry and is first wetted after about 0.47 s (fill fraction up to 0.75).
pub fn build() -> Project {
    let mut b = B::new(
        "3D gearbox oil splash churning and cooling (SPH)",
        "Does the dipping wheel of a splash-lubricated gearbox throw oil high enough to wet the upper casing, and what \
         does churning cost? A 20-tooth spur gear wheel of module 5 mm (tip radius 56 mm, face width 44 mm, the \
         component 'Dipping paddle') dips 46 mm into the oil of a closed 0.24 m × 0.12 m × 0.22 m sump and turns at \
         60 rad/s (573 rpm, tip speed 3.4 m/s); the oil is solved by thermal DFSPH (Δx = 12 mm, 776 particles, \
         1.155 kg of SAE 5W-30 at 80 °C, ρ₀ = 835 kg/m³, ν = 1.60×10⁻⁵ m²/s) with two-way coupling to the Chrono \
         body. The 3D view shows the oil thrown up the casing; 'Splash probe' at [0.06, 0, 0.04] m, above the wheel, \
         is dry at the start and is first wetted after about 0.47 s. The wheel also carries a heat capacity of 900 J/K \
         (about 2 kg of steel) at 120 °C: 'Paddle FSI & cooling' passes 2 to 5 W to the oil (h_wall = 2.0), so it \
         barely cools within the 0.6 s run. Checks: oil mass stays at 1.155 kg; 'fluid torque y' spikes to 0.45 N·m \
         and averages 0.06 N·m over 0.3 to 0.6 s, against 0.23 N·m for a bluff blade in still oil, \
         (1/8)·C_d·ρ₀·b·ω²·R⁴ with C_d = 1.4. The particle spacing is coarse (a tooth is about one particle wide): \
         read splash heights and torque as order of magnitude.",
    );

    // Transparent acrylic/polycarbonate gearbox sump housing material
    if let Some(mut m) = find_builtin_material("nbk7") {
        m.id = "gearbox_acrylic_casing".into();
        m.name = "Transparent Acrylic Gearbox Sump Housing".into();
        m.color = [204, 228, 244, 255];
        m.appearance = Some(MaterialAppearance {
            color: [204, 228, 244, 255],
            metallic: 0.04,
            roughness: 0.08,
            opacity: 0.25,
            transmission: 0.85,
            ior: 1.49,
            ..Default::default()
        });
        b.p.materials.push(m);
    }

    let gnd = b.add("ground", "Housing", 120.0, 340.0, &[]);

    let paddle = b.add(
        "body",
        "Dipping paddle",
        300.0,
        180.0,
        &[("density", n(7850.0)), ("pos", v3(0.0, 0.0, -0.02))],
    );
    b.set_geom(paddle, gear_asset());
    b.p.comp_mut(paddle).unwrap().material = Some("steel_s355".into());

    // Transparent acrylic/polycarbonate gearbox sump housing enclosing the 0.24 x 0.12 x 0.22 m oil sump
    let casing = b.add(
        "body",
        "GearboxCasing",
        120.0,
        440.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(2.5)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(0.02, 0.02, 0.02)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("collide", no()),
        ],
    );
    b.set_geom(casing, housing_asset());
    b.p.comp_mut(casing).unwrap().material = Some("gearbox_acrylic_casing".into());
    let casing_mount = b.add("fixed_joint", "HousingMount", 210.0, 440.0, &[]);
    b.con(casing_mount, "A", casing, "frame");
    b.con(casing_mount, "B", gnd, "frame");

    let drive = b.add(
        "motor_rot",
        "Shaft drive",
        120.0,
        180.0,
        &[
            ("mode", ch("Speed")),
            ("pos", v3(0.0, 0.0, -0.02)),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("fn", fc(60.0)),
            ("guide", ch("Revolute")),
        ],
    );

    let rotor_th = b.add(
        "th_mass",
        "Heated rotor",
        500.0,
        60.0,
        &[("mode", ch("Heat capacity")), ("c", n(900.0)), ("T0", n(393.15))],
    );

    let fsi = b.add(
        "sph_body",
        "Paddle FSI & cooling",
        500.0,
        180.0,
        &[
            ("source", ch(BODY_SOURCES[0])),
            ("loads", yes()),
            ("heat", ch(BODY_HEATS[1])),
            ("T_wall", fc(393.15)),
            ("h_wall", n(2.0)),
        ],
    );

    let bath = b.add(
        "sph_liquid",
        "Oil bath",
        500.0,
        340.0,
        &[
            ("source", ch(LIQUID_SOURCES[0])),
            ("center", v3(0.0, 0.0, -0.065)),
            ("size", v3(0.22, 0.10, 0.07)),
            ("T0", n(353.15)),
        ],
    );

    let dom = b.add(
        "sph_domain",
        "Oil sump",
        720.0,
        260.0,
        &[
            ("dim", ch(DIMS[1])),
            ("plane", ch(PLANES[1])),
            ("solver", ch(SOLVERS[0])),
            ("fluid", ch(FLUIDS[1])),
            ("wall_mode", ch(WALL_MODES[0])),
            ("center", v3(0.0, 0.0, 0.0)),
            ("size", v3(0.24, 0.12, 0.22)),
            ("detail", ch(DETAIL_LEVELS[5])),
            ("dx", n(0.012)),
            ("thermal", yes()),
            ("T0", n(353.15)),
            ("buoyancy", no()),
            ("output_detail", ch(OUTPUT_DETAILS[1])),
            ("vol_cells", i(36)),
            ("frame_px", i(100)),
            ("gravity", yes()),
        ],
    );

    let probe = b.add(
        "sph_probe",
        "Splash probe",
        940.0,
        260.0,
        &[("pos", v3(0.06, 0.0, 0.04))],
    );

    b.con(drive, "rotor", paddle, "frame");
    b.con(drive, "stator", gnd, "frame");
    b.con(fsi, "body", paddle, "frame");
    b.con(fsi, "heat", rotor_th, "node");
    b.con(fsi, "domain", dom, "objects");
    b.con(bath, "domain", dom, "objects");
    b.con(probe, "domain", dom, "objects");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 0.60;
    s.dt = 0.001;
    s.out_dt = 0.01;
    b.p
}
