#![allow(unused_imports)]
use super::*;
use omp_core::geom::{BoolOpOrMod, GeomDim, GeomFeature, GeomOp, GeometryAsset};
use omp_core::materials::{MaterialAppearance, find_builtin_material};
use omp_core::model::{FnSpec, Project, StudyKind, Value};
use omp_core::sph::defs::{
    BODY_HEATS, BODY_SOURCES, DETAIL_LEVELS, DIMS, FLUIDS, LIQUID_SOURCES, OUTPUT_DETAILS, PLANES,
    SOLVERS, WALL_MODES,
};

/// 3D gearbox oil-bath churning and splash cooling using thermal DFSPH with two-way rigid-body FSI
/// and lumped thermal network coupling.
///
/// Closed oil sump `0.24 m × 0.12 m × 0.22 m` (`Δx = 12 mm`, SAE 5W-30 Oil at `80 °C = 353.15 K`:
/// `ρ₀ = 835 kg/m³`, `ν = 1.60×10⁻⁵ m²/s`, `k = 0.138 W/(m·K)`, `c_p = 2130 J/(kg·K)`,
/// `Pr ≈ 206`, gravity `g = 9.81 m/s²` along `−z`, thermal conduction enabled, buoyancy off).
/// Oil bath `0.22 m × 0.10 m × 0.07 m` centered at `[0.0, 0.0, -0.065]` (`812` active oil
/// particles after displacing the submerged lower teeth of the 8-tooth spur gear rotor, discrete
/// volume `1.403×10⁻³ m³`, mass `1.172 kg`). A machined steel 8-tooth spur gear rotor
/// (tip radius `R = 0.056 m`, face width `0.044 m`, centered at `[0.0, 0.0, -0.02]`) rotates about
/// the `y` axis at constant `ω = 6.0 rad/s` (`57.3 rpm`, tip speed `v_tip = 0.34 m/s`,
/// `Re_tip ≈ 1,050`), coupled two-way to the SPH oil bath and to a heated lumped thermal mass
/// (`C = 80 J/K`, `T₀ = 393.15 K = 120 °C`).
///
/// Analytic & physics checks:
/// - Closed-sump oil mass conservation: `812` particles (`M = 1.172 kg`) stay constant on `'Oil sump'`.
/// - Churning drag torque scale (Changenet & Velex 2007 dip-lubrication / bluff-blade estimate):
///   for a submerged blade (`R = 0.055 m`, width `b = 0.050 m`, `ω = 6.0 rad/s`, `C_d ≈ 1.4`),
///   quasi-steady drag torque is `T_drag ≈ (1/8)·C_d·ρ₀·b·ω²·R⁴ ≈ 2.4×10⁻³ N·m`, with transient
///   free-surface entry / added-mass peaks of `~0.01–0.05 N·m` every half revolution (`π/ω = 0.524 s`)
///   on `'Paddle FSI & cooling | fluid torque y'`.
/// - Thermal splash cooling energy balance: starting `ΔT = 40 K` hotter than the `80 °C` oil bath,
///   wall conduction (`h_wall = 2.0`, paddle area `A_p = 0.0174 m²`) transfers `Q ~ 10–35 W` into
///   the oil (`'Paddle FSI & cooling | heat transfer to fluid'`), monotonically cooling `'Heated rotor'`
///   at rate `dT/dt = −Q/C` (`~0.1–0.3 K` over `0.60 s`).
/// - Splash transport: `'Splash probe'` at `[0.06, 0.0, 0.04]` (`70 mm` above the initial oil level)
///   starts dry (`φ = 0`) and records rising fill fraction φ, velocity, and oil temperature as the
///   blade lifts oil droplets into the upper casing.
pub fn build() -> Project {
    let mut b = B::new(
        "3D gearbox oil splash churning and cooling (SPH)",
        "Dip-lubricated 3D gearbox oil-bath churning and splash cooling simulated with thermal DFSPH, \
         two-way Chrono rigid-body FSI, and a coupled lumped thermal rotor mass. A closed 0.24 m × \
         0.12 m × 0.22 m oil sump (Δx = 12 mm, gravity g = 9.81 m/s² along −z) holds a 0.22 m × \
         0.10 m × 0.07 m bath of SAE 5W-30 Oil at 80 °C (353.15 K, ρ₀ = 835 kg/m³, ν = 1.60×10⁻⁵ m²/s, \
         k = 0.138 W/(m·K), c_p = 2130 J/(kg·K), 812 active fluid particles after spur-gear tooth \
         displacement, mass 1.172 kg). An 8-tooth machined steel spur gear rotor (tip radius 56 mm, \
         face width 44 mm) centered at [0, 0, −0.02] m is driven at constant \
         ω = 6.0 rad/s (57.3 rpm, tip speed 0.34 m/s, Re_tip ≈ 1,050) about the y axis by a revolute \
         speed motor ('Shaft drive'), dipping 46 mm below the initial oil surface and slinging amber oil \
         droplets upward past 'Splash probe' at [0.06, 0, 0.04] m. Simultaneously, 'Paddle FSI & cooling' \
         transfers resolved SPH wall heat (h_wall = 2.0) from 'Heated rotor' (C = 80 J/K, initial \
         T₀ = 393.15 K = 120 °C, 40 K above the oil bath) into the churning oil. Analytic & physics \
         checks: (1) closed-sump oil mass (1.172 kg) and particle count (812) remain conserved; \
         (2) bluff-blade churning drag scales as (1/8)·C_d·ρ₀·b·ω²·R⁴ ≈ 2.4 mN·m with transient entry \
         torque peaks (~0.01–0.05 N·m) on 'Paddle FSI & cooling | fluid torque y'; (3) wall heat transfer \
         Q ~ 10–35 W cools 'Heated rotor' monotonically via C·dT/dt = −Q while warming the splashed oil; \
         (4) 'Splash probe' starts dry (φ = 0) and detects splashed droplets and temperature once the \
         ascending blade sweeps upward. 3D view: golden-amber churning oil and rotating paddle; Plots: \
         'Heated rotor | temperature', 'Paddle FSI & cooling | fluid torque y' & 'heat transfer to fluid', \
         and 'Splash probe | fill fraction φ'.",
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

    // Machined steel 8-tooth spur gear rotor (tip radius 56 mm, face width 44 mm) with shaft journals
    let paddle = b.add(
        "body",
        "Dipping paddle",
        300.0,
        180.0,
        &[("density", n(7850.0)), ("pos", v3(0.0, 0.0, -0.02))],
    );
    let mut gear_features: Vec<GeomFeature> = vec![
        geom_union(GeomOp::Cylinder {
            a: pv3([0.0, -0.064, 0.0]),
            b: pv3([0.0, 0.064, 0.0]),
            radius: pnum(0.011),
        }),
        geom_union(GeomOp::Cylinder {
            a: pv3([0.0, -0.026, 0.0]),
            b: pv3([0.0, 0.026, 0.0]),
            radius: pnum(0.020),
        }),
        geom_union(GeomOp::Cylinder {
            a: pv3([0.0, -0.018, 0.0]),
            b: pv3([0.0, 0.018, 0.0]),
            radius: pnum(0.040),
        }),
    ];
    for k in 0..8usize {
        let ang_deg = 45.0 * (k as f64);
        let rad = ang_deg.to_radians();
        let r_mid = 0.046;
        gear_features.push(geom_union(GeomOp::Box {
            center: pv3([r_mid * rad.cos(), 0.0, r_mid * rad.sin()]),
            size: pv3([0.020, 0.044, 0.016]),
            rot_deg: pv3([0.0, -ang_deg, 0.0]),
        }));
    }
    b.set_geom(
        paddle,
        GeometryAsset {
            name: "SpurGearRotor".into(),
            dim: GeomDim::D3,
            features: gear_features,
            ..Default::default()
        },
    );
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
    b.set_geom(
        casing,
        GeometryAsset {
            name: "GearboxSumpHousing".into(),
            dim: GeomDim::D3,
            features: vec![
                // Floor, left/right end walls, front/back viewing windows, top rim flange
                geom_union(GeomOp::Box { center: pv3([0.0, 0.0, -0.114]), size: pv3([0.256, 0.136, 0.008]), rot_deg: pv3([0.0; 3]) }),
                geom_union(GeomOp::Box { center: pv3([-0.124, 0.0, 0.0]), size: pv3([0.008, 0.136, 0.224]), rot_deg: pv3([0.0; 3]) }),
                geom_union(GeomOp::Box { center: pv3([0.124, 0.0, 0.0]), size: pv3([0.008, 0.136, 0.224]), rot_deg: pv3([0.0; 3]) }),
                geom_union(GeomOp::Box { center: pv3([0.0, -0.064, 0.0]), size: pv3([0.240, 0.008, 0.224]), rot_deg: pv3([0.0; 3]) }),
                geom_union(GeomOp::Box { center: pv3([0.0, 0.064, 0.0]), size: pv3([0.240, 0.008, 0.224]), rot_deg: pv3([0.0; 3]) }),
                geom_union(GeomOp::Box { center: pv3([0.0, 0.0, 0.114]), size: pv3([0.264, 0.144, 0.008]), rot_deg: pv3([0.0; 3]) }),
                geom_union(GeomOp::Cylinder { a: pv3([0.0, -0.072, -0.02]), b: pv3([0.0, -0.060, -0.02]), radius: pnum(0.020) }),
                geom_union(GeomOp::Cylinder { a: pv3([0.0, 0.060, -0.02]), b: pv3([0.0, 0.072, -0.02]), radius: pnum(0.020) }),
            ],
            ..Default::default()
        },
    );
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
            ("fn", fc(6.0)),
            ("guide", ch("Revolute")),
        ],
    );

    let rotor_th = b.add(
        "th_mass",
        "Heated rotor",
        500.0,
        60.0,
        &[("mode", ch("Heat capacity")), ("c", n(80.0)), ("T0", n(393.15))],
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
    s.dt = 0.01;
    s.out_dt = 0.01;
    b.p
}
