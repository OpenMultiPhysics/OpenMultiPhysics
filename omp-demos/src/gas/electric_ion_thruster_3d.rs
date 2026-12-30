//! Advanced 3D multiphysics electric ion rocket thruster (30 cm ring-cusp gridded Xe+ engine):
//! couples a Power Processing Unit (PPU) circuit, 3D electrostatic ion-optics grid gap with
//! Child-Langmuir space charge, 2D axisymmetric 3-ring-cusp SmCo magnetic confinement with thermal
//! derating, deep-space 3 K radiative thermal network, and a 3D free-flying deep-space spacecraft
//! with PID thrust-vector-control (TVC) gimbal stabilization.
use crate::prelude::*;
use omp_core::geom::ExtrudeTarget;
use omp_core::materials::{MaterialAppearance, find_builtin_material};

/// Vacuum permittivity [F/m].
const EPS0: f64 = 8.8541878128e-12;

/// Xenon-131 ion physical constants (Goebel & Katz, Fundamentals of Electric Propulsion, Ch. 2):
/// M_Xe = 131.293 u = 2.18017e-25 kg, e = 1.602176634e-19 C
/// -> 2*e/M_Xe = 1.469772e6 C/kg, sqrt(2*M_Xe/e) = 1.64972e-3 N/(A*V^0.5).
/// Combined beam divergence & doubly-charged correction factor gamma = alpha * F_t = 0.96.
const TWO_E_OVER_M_XE: f64 = 1.469772e6;
const THRUST_COEFF_XE: f64 = 0.96 * 1.64972e-3;

/// Octagonal deep-space spacecraft bus (gold MLI foil, high-gain parabolic dish, dorsal thermal
/// radiator panel, aft thruster collar, and twin solar-array root booms) using exact OCCT B-Rep.
fn spacecraft_bus_geometry() -> GeometryAsset {
    let mut feats: Vec<GeomFeature> = Vec::new();

    // Octagonal spacecraft bus body extruded along +X from x = -0.50 to +0.50 m
    let r_bus = 0.48;
    let oct_pts: Vec<[ParamNum; 2]> = (0..8)
        .map(|k| {
            let ang = (k as f64 + 0.5) * std::f64::consts::PI / 4.0;
            pv2([r_bus * ang.cos(), r_bus * ang.sin()])
        })
        .collect();
    feats.push(geom_union(GeomOp::Extrude2D {
        profile: Box::new(ExtrudeTarget::Inline {
            features: vec![geom_union(GeomOp::Polygon { pts: oct_pts })],
        }),
        origin: pv3([-0.50, 0.0, 0.0]),
        rot_deg: pv3([0.0, 90.0, 0.0]),
        dir: pv3([1.00, 0.0, 0.0]),
    }));

    // Aft gimbal mounting ring & bulkhead adapter
    feats.push(geom_union(GeomOp::Cylinder {
        a: pv3([-0.58, 0.0, 0.015]),
        b: pv3([-0.49, 0.0, 0.015]),
        radius: pnum(0.22),
    }));

    // Forward high-gain parabolic dish antenna (cone dish + feed horn + tripod struts)
    feats.push(geom_union(GeomOp::Cone {
        a: pv3([0.52, 0.0, 0.0]),
        b: pv3([0.65, 0.0, 0.0]),
        ra: pnum(0.10),
        rb: pnum(0.38),
    }));
    feats.push(geom_union(GeomOp::Cylinder {
        a: pv3([0.50, 0.0, 0.0]),
        b: pv3([0.84, 0.0, 0.0]),
        radius: pnum(0.025),
    }));
    feats.push(geom_union(GeomOp::Cone {
        a: pv3([0.81, 0.0, 0.0]),
        b: pv3([0.87, 0.0, 0.0]),
        ra: pnum(0.045),
        rb: pnum(0.020),
    }));
    for k in 0..3 {
        let ang = k as f64 * 2.0 * std::f64::consts::PI / 3.0;
        feats.push(geom_union(GeomOp::Cylinder {
            a: pv3([0.64, 0.34 * ang.cos(), 0.34 * ang.sin()]),
            b: pv3([0.83, 0.03 * ang.cos(), 0.03 * ang.sin()]),
            radius: pnum(0.010),
        }));
    }

    // Dorsal PPU deep-space thermal radiator panel on +Z deck
    feats.push(geom_union(GeomOp::Box {
        center: pv3([0.0, 0.0, 0.50]),
        size: pv3([0.74, 0.56, 0.035]),
        rot_deg: pv3([0.0; 3]),
    }));

    // Twin solar-array structural root booms along +-Y
    for side in [-1.0_f64, 1.0_f64] {
        feats.push(geom_union(GeomOp::Cylinder {
            a: pv3([0.0, side * 0.44, 0.0]),
            b: pv3([0.0, side * 0.70, 0.0]),
            radius: pnum(0.032),
        }));
    }

    GeometryAsset { name: "SpacecraftBus".into(), dim: GeomDim::D3, features: feats, ..Default::default() }
}

/// Twin articulated photovoltaic solar-array wings welded to SpacecraftBus (deep cobalt-blue silicon).
fn solar_wings_geometry() -> GeometryAsset {
    let mut feats: Vec<GeomFeature> = Vec::new();
    for side in [-1.0_f64, 1.0_f64] {
        // Longitudinal spine boom
        feats.push(geom_union(GeomOp::Cylinder {
            a: pv3([0.0, side * 0.68, 0.0]),
            b: pv3([0.0, side * 2.38, 0.0]),
            radius: pnum(0.018),
        }));
        // Three articulated photovoltaic panel segments per wing
        for seg in 0..3 {
            let y_c = side * (0.98 + seg as f64 * 0.56);
            feats.push(geom_union(GeomOp::Box {
                center: pv3([0.0, y_c, 0.0]),
                size: pv3([0.78, 0.52, 0.022]),
                rot_deg: pv3([0.0; 3]),
            }));
        }
    }
    GeometryAsset { name: "SolarWings".into(), dim: GeomDim::D3, features: feats, ..Default::default() }
}

/// 30 cm ring-cusp gridded electrostatic xenon ion thruster assembly (exact OCCT B-Rep):
/// cylindrical titanium discharge chamber, three external SmCo magnetic cusp rings, dished
/// molybdenum screen & accelerator ion-optics grids, rear xenon feed manifold, gimbal yoke,
/// and side-mounted hollow-cathode neutralizer assembly.
fn ion_thruster_geometry() -> GeometryAsset {
    let mut feats: Vec<GeomFeature> = Vec::new();

    // Gimbal mounting adapter & rear xenon feed plenum (local +X attaches to gimbal at x_local = +0.16)
    feats.push(geom_union(GeomOp::Cone {
        a: pv3([0.16, 0.0, 0.0]),
        b: pv3([0.11, 0.0, 0.0]),
        ra: pnum(0.095),
        rb: pnum(0.155),
    }));

    // Main 30 cm cylindrical discharge chamber shell (r = 0.155 m, L = 0.23 m)
    feats.push(geom_union(GeomOp::Cylinder {
        a: pv3([-0.12, 0.0, 0.0]),
        b: pv3([0.11, 0.0, 0.0]),
        radius: pnum(0.155),
    }));

    // Three SmCo ring-cusp permanent-magnet bands around the discharge chamber
    for x_ring in [-0.095_f64, 0.000, 0.095] {
        feats.push(geom_union(GeomOp::Torus {
            center: pv3([x_ring, 0.0, 0.0]),
            axis: pv3([1.0, 0.0, 0.0]),
            major: pnum(0.160),
            minor: pnum(0.011),
        }));
    }

    // Molybdenum ion-optics retaining bezel + dished screen/accelerator grid dome at exit (x_local = -0.125)
    feats.push(geom_union(GeomOp::Torus {
        center: pv3([-0.125, 0.0, 0.0]),
        axis: pv3([1.0, 0.0, 0.0]),
        major: pnum(0.152),
        minor: pnum(0.015),
    }));
    feats.push(geom_union(GeomOp::Cone {
        a: pv3([-0.118, 0.0, 0.0]),
        b: pv3([-0.145, 0.0, 0.0]),
        ra: pnum(0.146),
        rb: pnum(0.095),
    }));

    // Side-mounted hollow-cathode neutralizer assembly (emits electrons into exhaust plume)
    feats.push(geom_union(GeomOp::Cylinder {
        a: pv3([-0.135, 0.195, 0.04]),
        b: pv3([0.045, 0.195, 0.04]),
        radius: pnum(0.022),
    }));
    feats.push(geom_union(GeomOp::Box {
        center: pv3([0.01, 0.165, 0.03]),
        size: pv3([0.055, 0.060, 0.028]),
        rot_deg: pv3([0.0; 3]),
    }));
    feats.push(geom_union(GeomOp::Cone {
        a: pv3([-0.135, 0.195, 0.04]),
        b: pv3([-0.175, 0.165, 0.03]),
        ra: pnum(0.020),
        rb: pnum(0.009),
    }));

    // Twin lateral TVC gimbal actuator clevises
    for side in [-1.0_f64, 1.0_f64] {
        feats.push(geom_union(GeomOp::Cylinder {
            a: pv3([0.14, 0.0, side * 0.165]),
            b: pv3([0.02, 0.0, side * 0.175]),
            radius: pnum(0.014),
        }));
    }

    GeometryAsset { name: "IonThruster".into(), dim: GeomDim::D3, features: feats, ..Default::default() }
}

/// Translucent ionized xenon (Xe+) exhaust plume cone welded to IonThruster (11 deg half-angle).
fn xenon_plume_geometry() -> GeometryAsset {
    let feats = vec![
        geom_union(GeomOp::Cone {
            a: pv3([-0.140, 0.0, 0.0]),
            b: pv3([-1.150, 0.0, 0.0]),
            ra: pnum(0.138),
            rb: pnum(0.335),
        }),
        geom_union(GeomOp::Cone {
            a: pv3([-0.142, 0.0, 0.0]),
            b: pv3([-0.720, 0.0, 0.0]),
            ra: pnum(0.092),
            rb: pnum(0.165),
        }),
    ];
    GeometryAsset { name: "XenonPlume".into(), dim: GeomDim::D3, features: feats, ..Default::default() }
}

/// Advanced 3D multiphysics electric ion rocket thruster (30 cm ring-cusp gridded Xe+ engine).
///
/// Textbook reference (Goebel & Katz, Fundamentals of Electric Propulsion, Wiley 2008, Ch. 2, 4, 5):
///   * Propellant: singly ionized Xe+ (M_Xe = 131.293 u, e/M_Xe = 7.3489e5 C/kg, gamma = 0.96, eta_m = 0.88).
///   * Case 0 (TH0 Low-Power Cruise, 0.52 kW): V_b = 650 V, V_a = -150 V (V_T = 800 V), I_b = 0.51 A
///     -> v_e = 30,909 m/s, I_sp = 2,663 s, T = 20.59 mN, spacecraft a_x = 4.576e-5 m/s^2.
///   * Case 1 (TH15 Full-Power Burn, 2.33 kW): V_b = 1100 V, V_a = -180 V (V_T = 1280 V), I_b = 1.76 A
///     -> v_e = 40,209 m/s, I_sp = 3,465 s, T = 92.42 mN, spacecraft a_x = 2.054e-4 m/s^2.
///   * 3D Electrostatic Ion Optics (d = 1 mm, 20x20 mm patch): E_avg = V_T/d = 0.80 / 1.28 MV/m;
///     with Child-Langmuir space charge rho_sc, peak E_a = V_T/d + rho_sc*d/(2*eps_0) = 0.821 / 1.339 MV/m.
///   * 2D Axisymmetric 3-ring-cusp SmCo magnetic confinement: wall cusp |B| > 0.14 T (thermally derated
///     by DischargeChamber temperature via alpha_Br = -0.04 %/K), field-free core |B| < 5 mT.
///   * Deep-space 3 K radiative thermal equilibrium: total radiated power matches P_disch + P_grid + P_ppu
///     (212 W at TH0, 580 W at TH15), stabilizing DischargeChamber near ~415 K and PPURadiator near ~310 K.
pub fn build() -> Project {
    let mut b = B::new(
        "Electric ion rocket thruster - 3D optics, ring-cusp magnets, PPU and thermal radiation",
        "An advanced five-domain multiphysics model of a 30 cm ring-cusp gridded electrostatic xenon (Xe+) \
         ion rocket thruster (NSTAR / Deep Space 1 class; Goebel & Katz, Fundamentals of Electric Propulsion, \
         Ch. 2, 4, 5) propelling a 450 kg deep-space spacecraft across two flight throttle points: Case 0 \
         (TH0 Low-Power Cruise: 0.52 kW, V_b = 650 V, I_b = 0.51 A, T = 20.59 mN, v_e = 30.9 km/s, I_sp = 2663 s) \
         and Case 1 (TH15 Full-Power Burn: 2.33 kW, V_b = 1100 V, I_b = 1.76 A, T = 92.42 mN, v_e = 40.2 km/s, \
         I_sp = 3465 s). \n\n\
         (1) Power Processing Unit (0D circuit): a soft-start throttle command (0 → 1 over 0.5 s) drives the \
         high-voltage Screen Supply (+[v_screen]), negative Accelerator Bias Supply (−[v_accel], preventing \
         electron backstreaming), ion-beam current extraction ([i_beam]), and the 25 V Discharge Supply feeding \
         the plasma discharge load (r = 625/[p_disch] Ω, directly coupled via its heat pin to the chamber). \n\
         (2) 3D Electrostatic Ion Optics (Tetra 4_P FEA): the 1 mm screen-to-accelerator vacuum gap (10 × 10 mm \
         unit patch, 2 elements across the gap) wires its ScreenGrid and AccelGrid electrode pins directly to \
         the PPU circuit while XeSpaceCharge injects the Child-Langmuir Xe+ space-charge density ([rho_sc]): \
         vacuum capacitance C_0 = ε_0 A / d = 0.885 pF, mean gap field E_avg = (V_s − V_a)/d = 0.80 / 1.28 MV/m, \
         and space-charge enhanced peak field at the accelerator grid E_a = V_T/d + ρ d/(2 ε_0) ≈ 0.82 / 1.34 MV/m \
         (safely below the 2.0 MV/m molybdenum breakdown limit). \n\
         (3) 2D Axisymmetric 3-Ring-Cusp Magnetic Confinement (Tri6, Kelvin far-field): three alternating radial \
         SmCo permanent-magnet rings around the 30 cm discharge chamber create a strong wall cusp (CuspWallProbe \
         |B| > 0.14 T) to reflect primary electrons while preserving a field-free plasma core (CorePlasmaProbe \
         |B| < 5 mT). All three SmCo rings wire their heat pins to DischargeChamber so B_r(T) thermally derates \
         (α_Br = −0.04 %/K) in real time as the thruster warms up. \n\
         (4) Deep-Space 3 K Thermal Radiation Network: DischargeChamber, IonOpticsGrids, and PPURadiator reject \
         discharge, grid-impingement, and PPU conversion losses (212 W at TH0, 580 W at TH15) to 3 K deep space \
         via Stefan-Boltzmann radiation (capacitances scaled for 10 s settling while conductances, emissivities, \
         and equilibrium temperatures are full-scale physical values). \n\
         (5) 3D Spacecraft & Gimballed Thruster TVC: live PPU voltage and current compute exact Xe+ thrust \
         T = γ I_b √(2 M_Xe V_b / e) applied to the gimballed thruster (15 mm CoM offset), while a pitch-rate \
         PID controller steers the 2-axis gimbal to null residual attitude torque and accelerate the 450 kg \
         spacecraft at a_x = T / m = 4.58×10⁻⁵ m/s² (TH0) / 2.05×10⁻⁴ m/s² (TH15).",
    );

    // Authentic aerospace PBR materials (gold MLI foil, cobalt-blue solar arrays, titanium thruster, glowing Xe+ plume)
    b.add_pbr_material(
        "al_6061_t6",
        "spacecraft_gold_mli",
        "Kapton Gold MLI Thermal Blanket",
        MaterialAppearance {
            color: [216, 172, 62, 255],
            metallic: 0.92,
            roughness: 0.26,
            ..Default::default()
        },
    );
    b.add_pbr_material(
        "al_6061_t6",
        "solar_cell_blue",
        "Deep-Space Photovoltaic Silicon Array",
        MaterialAppearance {
            color: [24, 56, 138, 255],
            metallic: 0.35,
            roughness: 0.16,
            ..Default::default()
        },
    );
    b.add_pbr_material(
        "ti_6al4v",
        "thruster_titanium",
        "Titanium & Molybdenum Ion Thruster Shell",
        MaterialAppearance {
            color: [164, 170, 178, 255],
            metallic: 0.88,
            roughness: 0.24,
            ..Default::default()
        },
    );
    if let Some(mut plume_mat) = find_builtin_material("fused_silica") {
        plume_mat.id = "xenon_ion_plume".into();
        plume_mat.name = "Ionized Xenon (Xe+) Exhaust Plume".into();
        plume_mat.color = [64, 196, 255, 255];
        plume_mat.appearance = Some(MaterialAppearance {
            color: [64, 196, 255, 255],
            metallic: 0.0,
            roughness: 0.12,
            opacity: 0.32,
            transmission: 0.72,
            ior: 1.02,
            emissive: [38, 172, 255],
            emissive_strength: 1.6,
            ..Default::default()
        });
        b.p.materials.push(plume_mat);
    }

    b.note(
        40.0,
        -40.0,
        "Five-domain electric ion rocket thruster (TH0 0.52 kW vs TH15 2.33 kW): PPU HV circuit -> 3D Tetra 4_P ion-optics gap + Child-Langmuir space charge -> live Xe+ rocket thrust on gimballed 3D spacecraft + 3 K radiative thermal network -> thermally derated 2D axisymmetric SmCo ring-cusp magnets.",
    );

    // ====================================================================== 1. PPU Electrical Circuit (0D)
    let gnd_e = b.add("el_ground", "PPU_GND", 60.0, 420.0, &[]);

    // Soft-start throttle ignition ramp (0 -> 1 V over 0..0.5 s)
    let throttle_cmd = b.add(
        "el_vsource",
        "ThrottleCmd",
        60.0,
        240.0,
        &[("wave", ch("Function")), ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.5, y1: 1.0 }))],
    );
    b.con(throttle_cmd, "n", gnd_e, "p");

    // High-Voltage Screen Power Supply (+650 V TH0 / +1100 V TH15) + RC output filter
    let screen_sup = b.add("el_vcvs", "ScreenSupply", 220.0, 120.0, &[("mu", Value::Param("v_screen".into()))]);
    let screen_rf = b.add("el_resistor", "ScreenFilterR", 360.0, 120.0, &[("r", n(0.5)), ("alpha_r", n(0.0))]);
    let screen_cf = b.add("el_capacitor", "ScreenFilterC", 490.0, 210.0, &[("c", n(1.0e-4))]);
    let beam_amm = b.add("el_ammeter", "BeamAmmeter", 500.0, 120.0, &[]);
    let screen_vm = b.add("el_voltmeter", "ScreenVoltmeter", 640.0, 210.0, &[]);
    let beam_ext = b.add("el_vccs", "BeamExtractor", 640.0, 120.0, &[("gm", Value::Param("i_beam".into()))]);

    b.con(throttle_cmd, "p", screen_sup, "cp");
    b.con(gnd_e, "p", screen_sup, "cn");
    b.con(screen_sup, "n", gnd_e, "p");
    b.con(screen_sup, "p", screen_rf, "p");
    b.con(screen_rf, "n", screen_cf, "p");
    b.con(screen_cf, "n", gnd_e, "p");
    b.con(screen_rf, "n", beam_amm, "p");
    // VCCS delivers current OUT of pin p -> wire n to ScreenBus and p to PPU_GND so it sinks +i_beam
    b.con(beam_amm, "n", beam_ext, "n");
    b.con(beam_ext, "p", gnd_e, "p");
    b.con(throttle_cmd, "p", beam_ext, "cp");
    b.con(gnd_e, "p", beam_ext, "cn");
    b.con(beam_amm, "n", screen_vm, "p");
    b.con(screen_vm, "n", gnd_e, "p");

    // Negative Accelerator Grid Bias Supply (-150 V TH0 / -180 V TH15) to stop electron backstreaming
    let accel_sup = b.add("el_vcvs", "AccelSupply", 220.0, 280.0, &[("mu", Value::Param("v_accel".into()))]);
    let accel_r = b.add("el_resistor", "AccelBiasR", 360.0, 280.0, &[("r", n(100.0)), ("alpha_r", n(0.0))]);
    let accel_vm = b.add("el_voltmeter", "AccelVoltmeter", 500.0, 340.0, &[]);
    b.con(throttle_cmd, "p", accel_sup, "cp");
    b.con(gnd_e, "p", accel_sup, "cn");
    b.con(accel_sup, "p", gnd_e, "p");
    b.con(accel_sup, "n", accel_r, "p");
    b.con(accel_r, "n", accel_vm, "p");
    b.con(accel_vm, "n", gnd_e, "p");

    // Discharge Cathode-Anode Plasma Supply (25 V DC, dissipating P_disch directly into DischargeChamber heat node)
    let disch_sup = b.add("el_vcvs", "DischSupply", 220.0, 420.0, &[("mu", n(25.0))]);
    let disch_load = b.add(
        "el_resistor",
        "DischLoad",
        380.0,
        420.0,
        &[("r", Value::Param("625 / p_disch".into())), ("alpha_r", n(0.0))],
    );
    b.con(throttle_cmd, "p", disch_sup, "cp");
    b.con(gnd_e, "p", disch_sup, "cn");
    b.con(disch_sup, "n", gnd_e, "p");
    b.con(disch_sup, "p", disch_load, "p");
    b.con(disch_load, "n", gnd_e, "p");

    // ====================================================================== 2. 3D Electrostatic Ion Optics (Tetra 4_P)
    // 1.0 mm screen-to-accelerator vacuum gap (10 x 10 mm unit patch, 0.5 mm Tet4 mesh -> interior mid-plane
    // resolves Child-Langmuir space-charge potential sag & field enhancement at the accelerator grid)
    let d_gap = 1.0e-3_f64;
    let w_patch = 0.010_f64;
    let optics_gap = b.add(
        "fe_solid",
        "IonOpticsGap",
        860.0,
        180.0,
        &[
            ("physics", ch("Scalar field: electrostatics (Tetra 4_P)")),
            ("element", ch("Tetra 4_P (scalar field)")),
            ("eps", n(EPS0)),
            ("sigma", n(0.0)),
        ],
    );
    let gap_origin = [-0.855, -0.5 * w_patch, 0.015 - 0.5 * w_patch];
    let gap_max = [gap_origin[0] + d_gap, gap_origin[1] + w_patch, gap_origin[2] + w_patch];
    let gap_asset = solid_box_asset(
        gap_origin,
        gap_max,
        vec![
            plane_iface("screen", [gap_max[0], 0.0, 0.0], [1.0, 0.0, 0.0]),
            plane_iface("accel", [gap_origin[0], 0.0, 0.0], [1.0, 0.0, 0.0]),
            volume_box_iface(
                "beam_gap",
                [gap_origin[0] - 1e-4, gap_origin[1] - 1e-4, gap_origin[2] - 1e-4],
                [gap_max[0] + 1e-4, gap_max[1] + 1e-4, gap_max[2] + 1e-4],
            ),
        ],
        5.0e-4,
    );
    b.set_geom_mesh(optics_gap, gap_asset, ElemShape::Tet4, 5.0e-4, 5.0e-4, 1.3);

    let screen_grid = b.add("voltage_bc", "ScreenGrid", 740.0, 120.0, &[("V", fc(0.0))]);
    b.con(screen_grid, "surface", optics_gap, "screen");
    b.con(beam_amm, "n", screen_grid, "pin");

    let accel_grid = b.add("voltage_bc", "AccelGrid", 740.0, 260.0, &[("V", fc(0.0))]);
    b.con(accel_grid, "surface", optics_gap, "accel");
    b.con(accel_r, "n", accel_grid, "pin");

    let xe_space_charge = b.add(
        "space_charge",
        "XeSpaceCharge",
        860.0,
        60.0,
        &[("rho", Value::Param("rho_sc".into()))],
    );
    b.con(xe_space_charge, "region", optics_gap, "beam_gap");

    // ====================================================================== 3. Deep-Space 3 K Thermal Radiation Network
    // Scaled thermal capacitances (~2 s time constant for 10 s settling) with exact full-scale physical
    // conductances, emissivities, and radiating areas so steady-state temperatures are exact.
    let th_chamber = b.add("th_mass", "DischargeChamber", 520.0, 560.0, &[("c", n(10.0)), ("T0", n(298.15))]);
    let th_grids = b.add("th_mass", "IonOpticsGrids", 720.0, 560.0, &[("c", n(4.0)), ("T0", n(298.15))]);
    let th_ppu = b.add("th_mass", "PPURadiator", 520.0, 700.0, &[("c", n(10.0)), ("T0", n(298.15))]);

    // Live electrical Joule discharge loss heats DischargeChamber directly
    b.con(disch_load, "heat", th_chamber, "node");

    // Ion impingement + plasma radiation load on molybdenum grids & PPU conversion waste heat
    let q_grids = b.add("th_heat_source", "GridImpingement", 720.0, 460.0, &[("P", Value::Param("p_grid".into()))]);
    b.con(q_grids, "node", th_grids, "node");

    let q_ppu = b.add("th_heat_source", "PPULoss", 340.0, 700.0, &[("P", Value::Param("p_ppu_loss".into()))]);
    b.con(q_ppu, "node", th_ppu, "node");

    // Internal conductive paths (chamber -> grids, chamber -> spacecraft mount / radiator)
    let k_ch_grid = b.add("th_conduction", "ChamberToGrids", 620.0, 560.0, &[("mode", ch("Thermal resistance")), ("r", n(2.5))]);
    b.con(k_ch_grid, "a", th_chamber, "node");
    b.con(k_ch_grid, "b", th_grids, "node");

    let k_ch_bus = b.add("th_conduction", "MountConduct", 520.0, 630.0, &[("mode", ch("Thermal resistance")), ("r", n(4.0))]);
    b.con(k_ch_bus, "a", th_chamber, "node");
    b.con(k_ch_bus, "b", th_ppu, "node");

    // Deep-space 3 K Stefan-Boltzmann radiative rejection
    let rad_chamber = b.add(
        "th_radiation",
        "ChamberRad",
        620.0,
        640.0,
        &[("emissivity", n(0.80)), ("view", n(1.0)), ("area", n(0.34)), ("Tenv", fc(3.0))],
    );
    b.con(rad_chamber, "surface", th_chamber, "node");

    let rad_grids = b.add(
        "th_radiation",
        "GridRad",
        860.0,
        560.0,
        &[("emissivity", n(0.55)), ("view", n(1.0)), ("area", n(0.071)), ("Tenv", fc(3.0))],
    );
    b.con(rad_grids, "surface", th_grids, "node");

    let rad_ppu = b.add(
        "th_radiation",
        "RadiatorSpace",
        720.0,
        700.0,
        &[("emissivity", n(0.90)), ("view", n(1.0)), ("area", n(0.45)), ("Tenv", fc(3.0))],
    );
    b.con(rad_ppu, "surface", th_ppu, "node");

    // ====================================================================== 4. 2D Axisymmetric 3-Ring-Cusp Magnetics
    // 30 cm discharge chamber (R = 0.15 m, L = 0.24 m) surrounded by 3 alternating radial SmCo magnet rings
    let mag_regions = vec![
        mag_region("air", "Air", vec![fe_rect(0.14, 0.0, 0.28, 0.44)]),
        mag_region("ring_up", "SmCo", vec![fe_rect(0.160, -0.095, 0.012, 0.014)]),
        mag_region("ring_mid", "SmCo", vec![fe_rect(0.160, 0.000, 0.012, 0.014)]),
        mag_region("ring_exit", "SmCo", vec![fe_rect(0.160, 0.095, 0.012, 0.014)]),
    ];
    let mag_dom = b.add(
        "mag_domain_axi",
        "RingCuspField",
        240.0,
        860.0,
        &[
            ("formulation", ch("Magnetostatic")),
            ("elem", ch("Tri6")),
            ("size", n(0.010)),
            ("air_bc", ch("Kelvin far-field")),
        ],
    );
    b.p.comp_mut(mag_dom).unwrap().mag_regions = Some(serde_json::to_string(&mag_regions).unwrap());

    // Three alternating radial-polarity SmCo rings (+r / -r / +r) thermally coupled to DischargeChamber!
    let ring_specs = [
        ("UpstreamRing", "ring_up", 1.0_f64, 80.0_f32, 790.0_f32),
        ("MidRing", "ring_mid", -1.0_f64, 80.0_f32, 860.0_f32),
        ("ExitRing", "ring_exit", 1.0_f64, 80.0_f32, 930.0_f32),
    ];
    for (rname, reg, dir_r, x_ui, y_ui) in ring_specs {
        let pm = b.add(
            "mag_magnet",
            rname,
            x_ui,
            y_ui,
            &[
                ("region", txt(reg)),
                ("grade", ch("SmCo")),
                ("alpha_Br", n(-0.0004)),
                ("alpha_Hcj", n(-0.0020)),
                ("T_ref", n(25.0)),
                ("dir_mode", ch("Uniform")),
                ("dir", v3(dir_r, 0.0, 0.0)),
            ],
        );
        b.con(pm, "domain", mag_dom, "domain");
        b.con(pm, "heat", th_chamber, "node");
    }

    let cusp_probe = b.add(
        "mag_field_probe",
        "CuspWallProbe",
        420.0,
        820.0,
        &[("pos", v3(0.146, 0.0, 0.0)), ("component", ch("|B|"))],
    );
    let core_probe = b.add(
        "mag_field_probe",
        "CorePlasmaProbe",
        420.0,
        900.0,
        &[("pos", v3(0.005, 0.0, 0.0)), ("component", ch("|B|"))],
    );
    b.con(cusp_probe, "domain", mag_dom, "domain");
    b.con(core_probe, "domain", mag_dom, "domain");

    // ====================================================================== 5. 3D Spacecraft & Gimballed Thruster + TVC
    let bus = b.add(
        "body",
        "SpacecraftBus",
        1180.0,
        460.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(430.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(180.0, 230.0, 230.0)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("collide", no()),
        ],
    );
    b.set_geom(bus, spacecraft_bus_geometry());
    b.p.comp_mut(bus).unwrap().material = Some("spacecraft_gold_mli".into());

    let wings = b.add(
        "body",
        "SolarWings",
        1360.0,
        360.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(12.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(18.0, 2.0, 18.0)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("collide", no()),
        ],
    );
    b.set_geom(wings, solar_wings_geometry());
    b.p.comp_mut(wings).unwrap().material = Some("solar_cell_blue".into());

    let wing_mount = b.add("fixed_joint", "SolarWingMount", 1270.0, 360.0, &[("loc_mode", ch("Relative to A"))]);
    b.con(wing_mount, "A", bus, "frame");
    b.con(wing_mount, "B", wings, "frame");

    // Gimballed 30 cm ion thruster (mounted with +15 mm vertical offset so TVC gimbal actively nulls pitch torque)
    let thruster = b.add(
        "body",
        "IonThruster",
        1180.0,
        240.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(7.9)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(0.18, 0.14, 0.14)),
            ("pos", v3(-0.74, 0.0, 0.015)),
            ("collide", no()),
        ],
    );
    b.set_geom(thruster, ion_thruster_geometry());
    b.p.comp_mut(thruster).unwrap().material = Some("thruster_titanium".into());

    // Translucent glowing ionized xenon exhaust plume welded to IonThruster
    let plume = b.add(
        "body",
        "XenonPlume",
        1360.0,
        160.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(0.1)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(0.002, 0.004, 0.004)),
            ("pos", v3(-0.74, 0.0, 0.015)),
            ("collide", no()),
        ],
    );
    b.set_geom(plume, xenon_plume_geometry());
    b.p.comp_mut(plume).unwrap().material = Some("xenon_ion_plume".into());

    let plume_mount = b.add("fixed_joint", "PlumeMount", 1270.0, 160.0, &[("loc_mode", ch("Relative to A"))]);
    b.con(plume_mount, "A", thruster, "frame");
    b.con(plume_mount, "B", plume, "frame");

    // 2-axis gimbal joint + TVC pitch/yaw compliance at aft bulkhead [-0.58, 0, 0.015]
    let gimbal = b.add(
        "universal",
        "Gimbal",
        1060.0,
        350.0,
        &[("loc_mode", ch("Absolute")), ("pos", v3(-0.58, 0.0, 0.015)), ("axis", v3(1.0, 0.0, 0.0))],
    );
    let tvc_pitch = b.add(
        "rsda",
        "TVCpitch",
        1180.0,
        350.0,
        &[("pos", v3(-0.58, 0.0, 0.015)), ("axis", v3(0.0, 1.0, 0.0)), ("k", n(4.0)), ("c", n(1.5))],
    );
    let tvc_yaw = b.add(
        "rsda",
        "TVCyaw",
        1300.0,
        460.0,
        &[("pos", v3(-0.58, 0.0, 0.015)), ("axis", v3(0.0, 0.0, 1.0)), ("k", n(12.0)), ("c", n(3.0))],
    );
    for j in [gimbal, tvc_pitch, tvc_yaw] {
        b.con(j, "A", thruster, "frame");
        b.con(j, "B", bus, "frame");
    }

    // Inertial deep-space reference frame for the free-axis ion thrust follower actuator
    let space_ref = b.add("ground", "SpaceRef", 980.0, 310.0, &[]);

    // Live axial ion thrust acting along IonThruster's body-fixed +X axis (rotates with gimbal!)
    // With guide = IonThruster and slider = SpaceRef along local -X, the reaction force pushes
    // IonThruster forward (+X in thruster frame) as it gimbals.
    let ion_thrust = b.add(
        "motor_lin",
        "IonThrust",
        1040.0,
        240.0,
        &[
            ("mode", ch("Force")),
            ("guide", ch("Free")),
            ("loc_mode", ch("Relative to B")),
            ("offset", v3(0.0, 0.0, 0.0)),
            ("axis_mode", ch("In B frame")),
            ("axis", v3(-1.0, 0.0, 0.0)),
            ("fn", fc(0.0)),
        ],
    );
    b.con(ion_thrust, "slider", space_ref, "frame");
    b.con(ion_thrust, "guide", thruster, "frame");

    // TVC pitch actuator torque steering IonThruster to null spacecraft bus pitch rate
    let tvc_act_motor = b.add(
        "motor_rot",
        "TVCPitchDrive",
        1060.0,
        460.0,
        &[
            ("mode", ch("Torque")),
            ("guide", ch("Free")),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(-0.58, 0.0, 0.015)),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("fn", fc(0.0)),
        ],
    );
    b.con(tvc_act_motor, "rotor", thruster, "frame");
    b.con(tvc_act_motor, "stator", bus, "frame");

    // ====================================================================== 6. Live Rocket Propulsion & TVC Control Loops
    let sens_vb = b.add("ctl_sensor", "VbSensor", 1040.0, 60.0, &[("meas", txt("ScreenVoltmeter | voltage"))]);
    let sens_ib = b.add("ctl_sensor", "IbSensor", 1040.0, 140.0, &[("meas", txt("BeamAmmeter | current"))]);

    // Exact singly-ionized Xe+ exhaust velocity: v_e = sqrt(2*e*V_b / M_Xe) [m/s]
    let ve_calc = b.add(
        "ctl_math",
        "ExhaustVelocity",
        1200.0,
        60.0,
        &[("op", ch("CustomExpr")), ("expr", txt(&format!("sqrt({TWO_E_OVER_M_XE:.6e} * max(u1, 0))")))],
    );
    b.con(sens_vb, "out", ve_calc, "in1");

    // Exact Xe+ ion thrust: T = gamma * I_b * sqrt(2*M_Xe*V_b / e) [N]
    let thrust_calc = b.add(
        "ctl_math",
        "ThrustLaw",
        1200.0,
        140.0,
        &[("op", ch("CustomExpr")), ("expr", txt(&format!("{THRUST_COEFF_XE:.6e} * max(u2, 0) * sqrt(max(u1, 0))")))],
    );
    b.con(sens_vb, "out", thrust_calc, "in1");
    b.con(sens_ib, "out", thrust_calc, "in2");

    let thrust_act = b.add(
        "ctl_actuator",
        "ThrustActuator",
        1360.0,
        60.0,
        &[("target", txt("IonThrust | fn")), ("u_min", n(0.0)), ("u_max", n(0.5))],
    );
    b.con(thrust_calc, "out", thrust_act, "in");

    // Spacecraft pitch-rate TVC stabilizer (nulls residual torque from the 15 mm thruster CoM offset)
    let pitch_sp = b.add("ctl_gain", "ZeroPitchRate", 860.0, 740.0, &[("gain", n(0.0)), ("bias", n(0.0))]);
    let pitch_sens = b.add("ctl_sensor", "BusPitchRate", 860.0, 820.0, &[("meas", txt("SpacecraftBus | angular velocity y"))]);
    let tvc_pid = b.add(
        "ctl_pid_gs",
        "TVCController",
        1040.0,
        780.0,
        &[
            ("sched_pts", txt("0, 1")),
            ("kp_pts", txt("400, 400")),
            ("ki_pts", txt("250, 250")),
            ("kd_pts", txt("40, 40")),
            ("kd_tau", n(0.05)),
            ("u_min", n(-0.25)),
            ("u_max", n(0.25)),
        ],
    );
    b.con(pitch_sp, "out", tvc_pid, "sp");
    b.con(pitch_sens, "out", tvc_pid, "meas");

    let tvc_cmd = b.add(
        "ctl_actuator",
        "TVCCommand",
        1220.0,
        780.0,
        &[("target", txt("TVCPitchDrive | fn")), ("u_min", n(-0.25)), ("u_max", n(0.25))],
    );
    b.con(tvc_pid, "out", tvc_cmd, "in");

    // ====================================================================== Cases: TH0 Low-Power vs TH15 Full-Power
    b.p.cases.cases = vec![
        Case { name: "TH0 Low-Power Cruise (0.52 kW)".into(), active: true },
        Case { name: "TH15 Full-Power Burn (2.33 kW)".into(), active: true },
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "v_screen".into(),
            unit: "V".into(),
            description: "high-voltage screen grid beam potential".into(),
            values: vec![650.0, 1100.0],
        },
        CaseParam {
            name: "v_accel".into(),
            unit: "V".into(),
            description: "accelerator grid negative bias magnitude".into(),
            values: vec![150.0, 180.0],
        },
        CaseParam {
            name: "i_beam".into(),
            unit: "A".into(),
            description: "extracted Xe+ ion beam current".into(),
            values: vec![0.51, 1.76],
        },
        CaseParam {
            name: "p_disch".into(),
            unit: "W".into(),
            description: "discharge chamber plasma ionization power loss".into(),
            values: vec![148.0, 328.0],
        },
        CaseParam {
            name: "p_grid".into(),
            unit: "W".into(),
            description: "ion-optics grid impingement and plasma radiation heat".into(),
            values: vec![22.0, 66.0],
        },
        CaseParam {
            name: "p_ppu_loss".into(),
            unit: "W".into(),
            description: "power processing unit conversion loss rejected to radiator".into(),
            values: vec![42.0, 186.0],
        },
        CaseParam {
            name: "rho_sc".into(),
            unit: "C/m^3".into(),
            description: "Child-Langmuir Xe+ space-charge density inside optics gap".into(),
            values: vec![3.8e-4, 1.05e-3],
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.integrator = Integrator::EulerImplicitLinearized;
    s.solver = Some(if LinearSolver::PardisoMkl.available() {
        LinearSolver::PardisoMkl
    } else {
        LinearSolver::SparseQR
    });
    s.circuit.dc_init = false;
    s.t_end = 10.0;
    s.dt = 0.02;
    s.out_dt = 0.05;
    b.p
}
