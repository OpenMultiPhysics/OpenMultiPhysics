use crate::prelude::*;
use omp_core::geom::{ImportSource, RegionTag};
use omp_core::materials::{MaterialAppearance, MaterialDef, find_builtin_material};

fn custom_mat(base: &str, id: &str, name: &str, app: MaterialAppearance) -> MaterialDef {
    let mut m = find_builtin_material(base).unwrap_or_else(|| find_builtin_material("steel_s355").unwrap());
    m.id = id.into();
    m.name = name.into();
    m.color = app.color;
    m.appearance = Some(app);
    m
}

fn rider_silhouette_asset() -> GeometryAsset {
    let mut asset = GeometryAsset {
        name: "Rider".into(),
        dim: GeomDim::D3,
        regions: vec![
            RegionTag { name: "rider_jacket_navy".into(), color: Some([38, 56, 88]), note: "Touring jacket torso and arms".into() },
            RegionTag { name: "rider_pants_slate".into(), color: Some([62, 68, 78]), note: "Slate riding trousers".into() },
            RegionTag { name: "rider_boots_dark".into(), color: Some([34, 34, 38]), note: "Flat-sole riding boots".into() },
            RegionTag { name: "rider_helmet_white".into(), color: Some([234, 236, 240]), note: "Gloss full-face safety helmet".into() },
        ],
        ..Default::default()
    };
    let mut add = |fname: &str, region: &str, shape: GeomOp| {
        let id = asset.alloc_feature_id();
        asset.features.push(GeomFeature {
            id,
            name: fname.into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: Some(region.into()),
            shape,
        });
    };

    // Staggered stance boots resting cleanly on the deck (z_loc = -0.375)
    add("LeftBoot", "rider_boots_dark", GeomOp::Box { center: pv3([0.08, 0.08, -0.345]), size: pv3([0.24, 0.095, 0.06]), rot_deg: pv3([0.0, 0.0, 10.0]) });
    add("RightBoot", "rider_boots_dark", GeomOp::Box { center: pv3([-0.12, -0.08, -0.345]), size: pv3([0.24, 0.095, 0.06]), rot_deg: pv3([0.0, 0.0, -8.0]) });
    // Calves and thighs (slightly flexed athletic stance)
    add("LeftShin", "rider_pants_slate", GeomOp::Cylinder { a: pv3([0.06, 0.08, -0.32]), b: pv3([0.11, 0.085, 0.06]), radius: pnum(0.056) });
    add("RightShin", "rider_pants_slate", GeomOp::Cylinder { a: pv3([-0.14, -0.08, -0.32]), b: pv3([-0.05, -0.085, 0.06]), radius: pnum(0.056) });
    add("LeftThigh", "rider_pants_slate", GeomOp::Cylinder { a: pv3([0.11, 0.085, 0.06]), b: pv3([0.01, 0.09, 0.44]), radius: pnum(0.074) });
    add("RightThigh", "rider_pants_slate", GeomOp::Cylinder { a: pv3([-0.05, -0.085, 0.06]), b: pv3([-0.02, -0.09, 0.44]), radius: pnum(0.074) });
    // Hip block and leaning torso
    add("Pelvis", "rider_pants_slate", GeomOp::Box { center: pv3([-0.01, 0.0, 0.46]), size: pv3([0.20, 0.30, 0.14]), rot_deg: pv3([0.0, 8.0, 0.0]) });
    add("Torso", "rider_jacket_navy", GeomOp::Box { center: pv3([0.04, 0.0, 0.76]), size: pv3([0.22, 0.36, 0.48]), rot_deg: pv3([0.0, 14.0, 0.0]) });
    add("Shoulders", "rider_jacket_navy", GeomOp::Cylinder { a: pv3([0.09, -0.22, 0.96]), b: pv3([0.09, 0.22, 0.96]), radius: pnum(0.082) });
    // Arms reaching forward toward the handlebar grips (overlapping cylinders + shoulder/elbow spheres for watertight union)
    add("LeftUpperArm", "rider_jacket_navy", GeomOp::Cylinder { a: pv3([0.09, 0.20, 0.95]), b: pv3([0.22, 0.22, 0.74]), radius: pnum(0.056) });
    add("RightUpperArm", "rider_jacket_navy", GeomOp::Cylinder { a: pv3([0.09, -0.20, 0.95]), b: pv3([0.22, -0.22, 0.74]), radius: pnum(0.056) });
    add("LeftElbow", "rider_jacket_navy", GeomOp::Sphere { center: pv3([0.22, 0.22, 0.74]), radius: pnum(0.054) });
    add("RightElbow", "rider_jacket_navy", GeomOp::Sphere { center: pv3([0.22, -0.22, 0.74]), radius: pnum(0.054) });
    add("LeftForearm", "rider_jacket_navy", GeomOp::Cylinder { a: pv3([0.20, 0.22, 0.74]), b: pv3([0.39, 0.21, 0.68]), radius: pnum(0.046) });
    add("RightForearm", "rider_jacket_navy", GeomOp::Cylinder { a: pv3([0.20, -0.22, 0.74]), b: pv3([0.39, -0.21, 0.68]), radius: pnum(0.046) });
    // Neck and glossy full-face helmet
    add("Neck", "rider_jacket_navy", GeomOp::Cylinder { a: pv3([0.10, 0.0, 0.98]), b: pv3([0.12, 0.0, 1.08]), radius: pnum(0.052) });
    add("HelmetShell", "rider_helmet_white", GeomOp::Ellipsoid { center: pv3([0.13, 0.0, 1.18]), semi: pv3([0.135, 0.115, 0.125]) });
    add("HelmetVisor", "rider_boots_dark", GeomOp::Box { center: pv3([0.245, 0.0, 1.19]), size: pv3([0.045, 0.16, 0.068]), rot_deg: pv3([0.0, 10.0, 0.0]) });
    asset
}

// Nami Burn-E scooter over a bump: interface of keonjoe/Nami-Simulator (nami_stem.cpp, "beam" column).
//
// Coordinates. The original model is Y-up and drives toward -x; OMP is Z-up, so every point is
// mapped (x, y, z) -> (-x, z, y) (a proper rotation): the scooter drives toward +x, the lateral
// (steering-axis) direction is Y. Body orientations are R_omp = M * R_nami with the body-local axes
// unchanged, so the OBJ meshes and the inertia tensors are used as they are. The whole model is then
// translated (a rigid shift, the road is flat and wide) so the road surface is the z = 0 plane and the
// scooter's center plane is y = 0, as in the other example models.
//
// As compiled, the original program differs from its comments in places; the numbers below are the
// ones it actually used:
//  * `ChVector<> offset = (a, b, c);` is a comma expression: every center-of-mass offset is the
//    *last* number in all three components (the arms: +-0.02709 m; the others are ~1e-8 m).
//  * the chassis inertia `ChVector<>(35 / 20) * (Ixx, Iyy, Izz)` is (1, 1, 1) * Izz and likewise for
//    the products (the Izz value is the one that matters: the chassis only pitches).
//  * `rider_K` / `rider_R` are only set on their diagonals (off-diagonals taken as zero).
//  * `ChBody` has the unit inertia tensor by default: the accelerometer (welded to the steerer) and
//    the three bearing "dummy" bodies carry 1 kg·m² each although their mass is 1 g.
//  * the wheels are forced to the rolling speed after every step; here a speed motor in each wheel
//    joint does it (relative to the arm).
//  * the section of every column segment is built with the *radius* r, the stress post-processing
//    uses c = r/2 and A = pi (r/2)^2 (kept: Stress recovery attributes of the segments).
//  * the mesh files of the repository are numbered differently from the code: chassis = body_6_1,
//    steerer = body_8_1, front arm = body_4_1, rear arm = body_3_1, wheel = body_2_1.

/// The scooter meshes of the original repository, written to a temporary folder on first use.
fn mesh(name: &str, bytes: &'static [u8]) -> String {
    let dir = std::env::temp_dir().join("omp_nami_shapes");
    let path = dir.join(name);
    if std::fs::metadata(&path).map(|m| m.len() != bytes.len() as u64).unwrap_or(true) {
        let _ = std::fs::create_dir_all(&dir);
        let _ = std::fs::write(&path, bytes);
    }
    path.display().to_string()
}

/// Height of the original road surface (original y) and lateral position of the original center plane
/// (original z): subtracted so the road top is z = 0 and the center plane y = 0.
const ROAD_Y: f64 = -0.062;
const CENTER_Z: f64 = -0.959909868418846e-3;

/// Original (Y-up, -x forward) point -> OMP (Z-up, +x forward, road at z = 0, centered on y = 0).
fn m(p: [f64; 3]) -> [f64; 3] {
    [-p[0], p[2] - CENTER_Z, p[1] - ROAD_Y]
}

fn mv(x: f64, y: f64, z: f64) -> Value {
    let q = m([x, y, z]);
    v3(q[0], q[1], q[2])
}

/// Euler angles (deg, OMP convention R = Rz Ry Rx) of the OMP orientation of an original body with
/// quaternion `q` = (w, x, y, z): R_omp = M R_nami.
fn rot(q: [f64; 4]) -> Value {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    let r = [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ];
    // rows of M R: (-row 0, row 2, row 1)
    let r = [[-r[0][0], -r[0][1], -r[0][2]], r[2], r[1]];
    let beta = (-r[2][0]).clamp(-1.0, 1.0).asin();
    let alpha = r[2][1].atan2(r[2][2]);
    let gamma = r[1][0].atan2(r[0][0]);
    v3(alpha.to_degrees(), beta.to_degrees(), gamma.to_degrees())
}

pub fn build() -> Project {
    let mut b = B::new(
        "Nami Burn-E scooter over a bump",
        "After keonjoe/Nami-Simulator (nami_stem.cpp): a scooter (chassis, steerer, two single-sided trailing arms, two wheels with suspension springs, 75 kg rider on a bushing) rides over a round speed bump on a flat road (Contact Floor at z = 0). \
         The steering column is a chain of seven IGA Cosserat-rod segments (4140 steel) carried by two bearing bushings; its loads are the reaction of the steerer bushing (channels of 'SteererLink'; \
         the original's fx fy fz mx my mz = -Fx, Fz, Fy, -Tx, Tz, Ty in the bushing frame, mz = Ty is the bending moment about the lateral axis) and the peak column stress (BeamStress, Pa, ignored for t < 0.15 s). \
         Case parameters: rider_kg, speed_kph, bump_h (m), bump_len (m); only the active round bump is instantiated for crisp 3D camera framing. \
         The scooter starts 0.25 s of travel (~2.8 m at 40 kph) before the bump and completes approach, front/rear wheel impact, and suspension settle within 0.80 s. \
         Analytic checks (nominal 75 kg rider): sprung mass m_sprung = 35.0 + 0.59 + 75.0 = 110.6 kg (total 119.7 kg), static wheel load W_wheel ≈ 587 N; \
         trailing-arm spring lever ratio r_s/r_w ≈ 0.177 converts k = 315.2 kN/m to effective wheel rate k_w ≈ 9.8 kN/m (combined k_eff ≈ 19.6 kN/m), giving \
         sprung heave natural frequency f_n = sqrt(k_eff / m_sprung) / (2*pi) ≈ 2.12 Hz. Nominal 1g steering-column bending moment at the lower bearing \
         (axle offset ~0.206 m) is M_col ≈ 121 N*m (for r = 25 mm, I = pi/4*r^4 = 3.07e-7 m^4, nominal fiber stress at c = r/2 is ~4.9 MPa). \
         `DeckIMU` and `HandlebarIMU` record sprung deck vs. steerer acceleration across the bump impact.",
    );

    b.p.materials.extend([
        custom_mat(
            "cfrp_t300_epoxy",
            "matte_carbon_deck",
            "Matte Carbon-Weave Scooter Deck",
            MaterialAppearance { color: [32, 35, 42, 255], metallic: 0.15, roughness: 0.48, ..Default::default() },
        ),
        custom_mat(
            "al_6061_t6",
            "anodized_gunmetal_frame",
            "Anodized Gunmetal Swingarm & Steerer Alloy",
            MaterialAppearance { color: [72, 78, 88, 255], metallic: 0.86, roughness: 0.30, ..Default::default() },
        ),
        custom_mat(
            "natural_rubber_ogden",
            "vulcanized_tire_rubber",
            "Vulcanized Pneumatic Tire Rubber",
            MaterialAppearance { color: [28, 30, 34, 255], metallic: 0.02, roughness: 0.86, ..Default::default() },
        ),
        custom_mat(
            "abs",
            "asphalt_road",
            "Weathered Asphalt Road Surface",
            MaterialAppearance { color: [58, 60, 64, 255], metallic: 0.0, roughness: 0.92, ..Default::default() },
        ),
        custom_mat(
            "abs",
            "safety_yellow_curb",
            "Safety-Yellow Speed Bump",
            MaterialAppearance { color: [232, 186, 28, 255], metallic: 0.05, roughness: 0.56, ..Default::default() },
        ),
        custom_mat(
            "abs",
            "rider_jacket_navy",
            "Navy Touring Jacket",
            MaterialAppearance { color: [38, 56, 88, 255], metallic: 0.04, roughness: 0.72, ..Default::default() },
        ),
        custom_mat(
            "abs",
            "rider_pants_slate",
            "Slate Riding Trousers",
            MaterialAppearance { color: [62, 68, 78, 255], metallic: 0.02, roughness: 0.78, ..Default::default() },
        ),
        custom_mat(
            "abs",
            "rider_boots_dark",
            "Dark Riding Boots & Visor",
            MaterialAppearance { color: [34, 34, 38, 255], metallic: 0.10, roughness: 0.62, ..Default::default() },
        ),
        custom_mat(
            "abs",
            "rider_helmet_white",
            "Gloss White Full-Face Helmet",
            MaterialAppearance { color: [234, 236, 240, 255], metallic: 0.12, roughness: 0.24, ..Default::default() },
        ),
    ]);
    const V: &str = "(speed_kph*0.2777778)";
    const X_BUMP: &str = "(0.25*speed_kph*0.2777778)";
    const LAT: [f64; 3] = [0.0, 1.0, 0.0];
    let tilt = 14.0f64.to_radians();
    // column axis and an in-plane perpendicular (the section frame of the beams), OMP coordinates
    let axis = [-tilt.sin(), 0.0, tilt.cos()];
    let perp = [tilt.cos(), 0.0, tilt.sin()];
    let z0 = CENTER_Z; // center plane (original z); mapped to y = 0

    // ------------------------------------------------------------------ bodies
    let ch_mesh = mesh("body_6_1.obj", include_bytes!("../../../assets/nami_shapes/body_6_1.obj"));
    let st_mesh = mesh("body_8_1.obj", include_bytes!("../../../assets/nami_shapes/body_8_1.obj"));
    let fa_mesh = mesh("body_4_1.obj", include_bytes!("../../../assets/nami_shapes/body_4_1.obj"));
    let ra_mesh = mesh("body_3_1.obj", include_bytes!("../../../assets/nami_shapes/body_3_1.obj"));
    let fwd = || Value::Param(format!("{V}; 0; 0"));
    let mesh_body = |b: &mut B, name: &str, x: f32, y: f32, file: &str, mass: f64, com: f64, i3: [f64; 3], i6: [f64; 3], pos: [f64; 3], q: [f64; 4]| {
        let id = b.add(
            "body",
            name,
            x,
            y,
            &[
                ("mass_mode", ch("Given mass, COM and inertia")),
                ("mass", n(mass)),
                ("com", v3(com, com, com)),
                ("inertia", v3(i3[0], i3[1], i3[2])),
                ("inertia_xy", v3(i6[0], i6[1], i6[2])),
                ("pos", mv(pos[0], pos[1], pos[2])),
                ("rot", rot(q)),
                ("vel", fwd()),
            ],
        );
        b.set_geom(
            id,
            GeometryAsset {
                name: name.into(),
                dim: GeomDim::D3,
                features: vec![geom_union(GeomOp::SurfaceImport { src: ImportSource::from_path(file) })],
                ..Default::default()
            },
        );
        id
    };
    let chassis = mesh_body(
        &mut b,
        "Chassis",
        400.0,
        300.0,
        &ch_mesh,
        35.0,
        -7.80421472439711e-08,
        [0.776593634576472; 3],
        [1.99941031245599e-07; 3],
        [-0.000153205702430964, 0.13205571060813, z0],
        [1.0, 0.0, 0.0, 0.0],
    );
    b.p.comp_mut(chassis).unwrap().material = Some("matte_carbon_deck".into());
    let steerer = mesh_body(
        &mut b,
        "Steerer",
        200.0,
        100.0,
        &st_mesh,
        0.594254404421474,
        -4.37699941146324e-08,
        [0.000711276612673922, 0.00312139605227589, 0.0034220703448989],
        [0.00103955558775492, 2.71870866303574e-10, 8.62523753592826e-11],
        [-0.533100845563019, 0.251188617380884, z0],
        [0.992546151641322, -2.98027677727551e-30, -2.42724065253796e-29, -0.121869343405147],
    );
    b.p.comp_mut(steerer).unwrap().material = Some("anodized_gunmetal_frame".into());
    let arm_f = mesh_body(
        &mut b,
        "ArmFront",
        100.0,
        300.0,
        &fa_mesh,
        0.321049248299332,
        0.0270943787334934,
        [0.00046403577993344, 0.00177359879331494, 0.00202743171460841],
        [-0.000319455738292545, 0.000371746880238153, 4.28320335378637e-05],
        [-0.542475205968921, 0.0888700952345957, 0.0449373620117023],
        [0.99599140243737, 1.2065499730998e-31, 7.73304171792115e-31, 0.0894490149238171],
    );
    b.p.comp_mut(arm_f).unwrap().material = Some("anodized_gunmetal_frame".into());
    let arm_r = mesh_body(
        &mut b,
        "ArmRear",
        700.0,
        300.0,
        &ra_mesh,
        0.321049248299332,
        -0.0270943787334934,
        [0.000788264266944777, 0.0014493703063036, 0.00202743171460841],
        [0.000649249945254572, -0.000338930230322529, 0.000158608401534427],
        [0.543529533816517, 0.0884153213366434, 0.0460400901315811],
        [-7.611333537688e-18, 0.0718605555926285, 0.997414688356813, 6.07574444692394e-17],
    );
    b.p.comp_mut(arm_r).unwrap().material = Some("anodized_gunmetal_frame".into());
    let wheel = |b: &mut B, name: &str, x: f32, y: f32, pos: [f64; 3], q: [f64; 4], i6: [f64; 3]| {
        let id = b.add(
            "body",
            name,
            x,
            y,
            &[
                ("mass_mode", ch("Given mass and inertia")),
                ("mass", n(4.2062566150557)),
                ("inertia", v3(0.0243908244677193, 0.0243908244677193, 0.044549951549361)),
                ("inertia_xy", v3(i6[0], i6[1], i6[2])),
                ("pos", mv(pos[0], pos[1], pos[2])),
                ("rot", rot(q)),
                ("vel", fwd()),
                ("angvel", Value::Param(format!("0; {V}/0.14; 0"))),
                ("collide", Value::Bool(true)),
                ("friction", n(0.6)),
                ("restitution", n(0.5)),
                ("young", n(1e6)),
            ],
        );
        b.set_geom(id, cyl_asset(name, [0.0, 0.0, -0.038], [0.0, 0.0, 0.038], 0.14));
        b.p.comp_mut(id).unwrap().material = Some("vulcanized_tire_rubber".into());
        id
    };
    // wheel-4 is the rear wheel (x = +0.54 in the original), wheel-5 the front wheel
    let wheel_r = wheel(&mut b, "WheelRear", 700.0, 440.0, [0.543529533816521, 0.0884153213366514, -0.000809687736752623], [0.966918087669092, 1.11542102956911e-32, 3.95704827193645e-17, -0.255087066975857], [0.000649249945254573, -0.000338930230322529, 0.000158608401534427]);
    let wheel_f = wheel(&mut b, "WheelFront", 100.0, 440.0, [-0.542475205968926, 0.088870095234598, -0.00190907502865676], [0.999969000258921, 2.10655117921466e-33, -1.22144403593345e-18, 0.00787391396792193], [-3.90251912334428e-36, -1.0549013599092e-21, -3.19417347876837e-18]);
    // 75 kg rider: multi-feature standing silhouette (non-colliding visual CSG; mass/COM/scaled inertia preserved)
    let rider = b.add(
        "body",
        "Rider",
        400.0,
        60.0,
        &[
            ("mass_mode", ch("Given mass (scaled inertia)")),
            ("mass", Value::Param("rider_kg".into())),
            ("pos", mv(0.0, 0.132 + 0.105 + 0.375, z0)),
            ("vel", fwd()),
        ],
    );
    b.set_geom(rider, rider_silhouette_asset());
    b.p.comp_mut(rider).unwrap().material = Some("rider_jacket_navy".into());
    // accelerometer (1 g, unit inertia) welded to the steerer; like every moving body it starts with the scooter's speed
    // (a body at rest welded to a body that moves at 11 m/s makes the first steps jump)
    let point = |b: &mut B, name: &str, x: f32, y: f32, p: [f64; 3]| {
        b.add("body", name, x, y, &[("mass_mode", ch("Given mass and inertia")), ("mass", n(1e-3)), ("inertia", v3(1.0, 1.0, 1.0)), ("pos", mv(p[0], p[1], p[2])), ("vel", fwd())])
    };
    let accel = point(&mut b, "Accelerometer", 200.0, 20.0, [-0.50238, 0.37442, z0]);
    let acc_fix = b.add("fixed_joint", "AccelerometerMount", 200.0, 60.0, &[("pos", mv(-0.50238, 0.37442, z0))]);
    b.con(acc_fix, "A", steerer, "frame");
    b.con(acc_fix, "B", accel, "frame");

    // 3-axis IMUs comparing unsprung-adjacent steerer shock against sprung chassis deck response
    let deck_imu = b.add("sens_imu", "DeckIMU", 520.0, 220.0, &[("rate", n(500.0)), ("offset", v3(0.0, 0.0, 0.05))]);
    let bar_imu = b.add("sens_imu", "HandlebarIMU", 310.0, 100.0, &[("rate", n(500.0)), ("offset", v3(-0.03, 0.0, 0.12))]);
    b.con(deck_imu, "body", chassis, "frame");
    b.con(bar_imu, "body", steerer, "frame");

    // ------------------------------------------------------------------ road (floor) and active round bump (fixed body)
    let l = "bump_len";
    let h = "bump_h";
    let road_floor = b.add("floor", "Road", 900.0, 100.0, &[("friction", n(0.6)), ("restitution", n(0.2)), ("young", n(1e8))]);
    b.set_geom(
        road_floor,
        GeometryAsset {
            name: "Road".into(),
            dim: GeomDim::D3,
            features: vec![geom_union(GeomOp::Box {
                center: [ParamNum::expr(format!("0.45*{V}")), pnum(0.0), pnum(-0.10)],
                size: [ParamNum::expr(format!("1.2*{V}+3.0")), pnum(2.4), pnum(0.20)],
                rot_deg: pv3([0.0; 3]),
            })],
            ..Default::default()
        },
    );
    b.p.comp_mut(road_floor).unwrap().material = Some("asphalt_road".into());
    // Active round speed bump placed 0.25 s ahead of the scooter (~2.78 m at 40 kph)
    let rr = format!("(0.125/max(abs({h}),0.0001)*{l}^2+0.5*{h}^2)");
    let bump = b.add(
        "body",
        "BumpRound",
        900.0,
        240.0,
        &[
            ("fixed", Value::Bool(true)),
            ("collide", Value::Bool(true)),
            ("friction", n(0.6)),
            ("restitution", n(0.2)),
            ("young", n(1e8)),
            ("mass_mode", ch("From density")),
            ("density", n(100.0)),
            ("pos", Value::Param(format!("{X_BUMP}; 0; -{rr}+abs({h})"))),
        ],
    );
    b.set_geom(
        bump,
        GeometryAsset {
            name: "BumpRound".into(),
            dim: GeomDim::D3,
            features: vec![geom_union(GeomOp::Cylinder {
                a: pv3([0.0, -1.0, 0.0]),
                b: pv3([0.0, 1.0, 0.0]),
                radius: ParamNum::expr(rr),
            })],
            ..Default::default()
        },
    );
    b.p.comp_mut(bump).unwrap().material = Some("safety_yellow_curb".into());

    // ------------------------------------------------------------------ joints, drive, suspension
    let gnd = b.add("ground", "Ground", 400.0, 480.0, &[]);
    let hinge = |b: &mut B, name: &str, x: f32, y: f32, pos: [f64; 3], p: usize, q: usize, ids: &[u32]| {
        let j = b.add("revolute", name, x, y, &[("pos", mv(pos[0], pos[1], pos[2])), ("axis", v3(LAT[0], LAT[1], LAT[2]))]);
        b.con(j, "A", ids[p], "frame");
        b.con(j, "B", ids[q], "frame");
    };
    let ids = [steerer, arm_f, chassis, arm_r];
    // steerer - front arm (Concentric5), chassis - rear arm (Concentric8)
    hinge(&mut b, "FrontArmPivot", 150.0, 200.0, [-0.336039894563173, 0.229882372022162, z0], 0, 1, &ids);
    hinge(&mut b, "RearArmPivot", 650.0, 200.0, [0.332247148475558, 0.22205571060813, z0], 2, 3, &ids);
    // wheels: speed motors at the axles (Concentric12 / Concentric17), rolling speed v / 0.14
    let motor = |b: &mut B, name: &str, x: f32, y: f32, pos: [f64; 3], rotor: u32, stator: u32| {
        let j = b.add(
            "motor_rot",
            name,
            x,
            y,
            &[("mode", ch("Speed")), ("pos", mv(pos[0], pos[1], pos[2])), ("axis", v3(LAT[0], LAT[1], LAT[2])), ("fn", Value::Param(format!("{V}/0.14")))],
        );
        b.con(j, "rotor", rotor, "frame");
        b.con(j, "stator", stator, "frame");
    };
    motor(&mut b, "FrontWheelDrive", 100.0, 370.0, [-0.542475205968926, 0.088870095234598, z0], wheel_f, arm_f);
    motor(&mut b, "RearWheelDrive", 700.0, 370.0, [0.543529533816517, 0.0884153213366434, z0], wheel_r, arm_r);
    // the chassis may only pitch and translate: rotations about the two other axes are locked
    let par = b.add(
        "generic_joint",
        "ChassisParallel",
        400.0,
        380.0,
        &[("pos", mv(-0.000153205702430964, 0.13205571060813, z0)), ("axis", v3(LAT[0], LAT[1], LAT[2])), ("cx", Value::Bool(false)), ("cy", Value::Bool(false)), ("cz", Value::Bool(false)), ("crx", Value::Bool(true)), ("cry", Value::Bool(true)), ("crz", Value::Bool(false))],
    );
    b.con(par, "A", chassis, "frame");
    b.con(par, "B", gnd, "frame");
    // suspension springs (k = 315228 N/m, c = 1.5 % of k, free length 0.165 m)
    let spring = |b: &mut B, name: &str, x: f32, y: f32, pa: [f64; 3], pb: [f64; 3], ba: u32, bb: u32| {
        let s = b.add("tsda", name, x, y, &[("pa", mv(pa[0], pa[1], pa[2])), ("pb", mv(pb[0], pb[1], pb[2])), ("k", n(315228.0)), ("c", n(0.015 * 315228.0)), ("l0", n(0.165))]);
        b.con(s, "A", ba, "frame");
        b.con(s, "B", bb, "frame");
    };
    spring(&mut b, "FrontSuspension", 150.0, 300.0, [-372.48e-3, 115.89e-3, z0], [-377.33e-3, 277.87e-3, z0], arm_f, steerer);
    spring(&mut b, "RearSuspension", 650.0, 300.0, [372.56e-3, 109.81e-3, z0], [377.39e-3, 273.53e-3, z0], arm_r, chassis);
    // rider on the chassis: 1e6 N/m, 1e3 N s/m, 1e3 N m/rad, 5e2 N m s/rad
    let rb = b.add(
        "bushing",
        "RiderBushing",
        400.0,
        180.0,
        &[("pos", mv(0.0, 0.132 + 0.105, z0)), ("kt", v3(1e6, 1e6, 1e6)), ("ct", v3(1e3, 1e3, 1e3)), ("kr", v3(1e3, 1e3, 1e3)), ("cr", v3(5e2, 5e2, 5e2))],
    );
    b.con(rb, "A", chassis, "frame");
    b.con(rb, "B", rider, "frame");

    // ------------------------------------------------------------------ steering column: 7 IGA segments
    // (length from the column start [m], section radius r [m], spans, stiffness-proportional damping)
    let start = m([-0.50238, 0.37442, z0]);
    let at = |s: f64| [start[0] + s * axis[0], start[1] + s * axis[1], start[2] + s * axis[2]];
    let segs: [(f64, f64, f64, usize, f64); 7] = [
        (0.0, 5e-3, 0.032, 2, 1e-5 * (0.025f64 / 0.032).powi(4)),
        (5e-3, 39e-3, 0.026, 7, 1e-5),
        (39e-3, 57e-3, 0.025, 4, 1e-5),
        (57e-3, 110e-3, 0.024, 12, 0.0),
        (110e-3, 127e-3, 0.025, 4, 0.0),
        (127e-3, 142e-3, 0.025, 4, 1e-5),
        (142e-3, 187e-3, 0.025, 12, 1e-5 * (0.032f64 / 0.025).powi(4)),
    ];
    let mut col = vec![];
    for (k, (s0, s1, r, spans, beta)) in segs.iter().enumerate() {
        // a cubic IGA rod with `spans` elements has spans + 3 control points
        let nel = (*spans + 2) as f64;
        let h = (s1 - s0) / (nel - 0.01);
        let mut areas = vec![];
        if k == 1 {
            areas.push(near_iface("mid S", at(s0 + (s1 - s0) * 5.0 / 9.0)));
        }
        if k == 2 {
            areas.push(near_iface("mid L", at(s0 + (s1 - s0) * 4.0 / 6.0)));
            areas.push(near_iface("mid U", at(s0 + (s1 - s0) * 4.0 / 6.0)));
        }
        let id = b.add(
            "fe_line",
            &format!("Column{}", k + 1),
            300.0 + 70.0 * k as f32,
            560.0,
            &[
                ("element", ch("IGA beam (Cosserat rod)")),
                ("order", i(3)),
                ("section", ch("Circular")),
                ("wy", n(2.0 * r)),
                ("ydir", v3(perp[0], perp[1], perp[2])),
                ("E", n(205e9)),
                ("nu", n(0.29)),
                ("rho", n(7850.0)),
                ("beta", n(*beta)),
                ("vel", Value::Param(format!("{V}; 0; 0"))),
                ("stress_c", n(0.5 * r)),
                ("stress_area", n(std::f64::consts::PI * (0.5 * r).powi(2))),
                ("stress_inertia", n(std::f64::consts::PI / 4.0 * r.powi(4))),
            ],
        );
        let (p0, p1) = (at(*s0), at(*s1));
        b.set_geom(id, line_asset(vec![p0, p1], areas, h));
        b.p.comp_mut(id).unwrap().material = Some("anodized_gunmetal_frame".into());
        col.push(id);
    }
    for k in 0..6 {
        b.con(col[k], "end B", col[k + 1], "end A");
    }
    // 1 g dummy bodies (unit inertia) carry the bearings and the steerer link
    let dummy_s = point(&mut b, "DummyS", 250.0, 500.0, [-0.5, 0.39, z0]);
    let dummy_l = point(&mut b, "DummyL", 400.0, 500.0, [-0.49, 0.42, z0]);
    let dummy_u = point(&mut b, "DummyU", 550.0, 500.0, [-0.46, 0.43, z0]);
    // dummyS and dummyL sit at their beam nodes (the original places them there); dummyU is placed at
    // the first node of segment 6 but welded to the node of dummyL, a rigid offset along the column
    let node_s = at(5e-3 + 34e-3 * 5.0 / 9.0);
    let node_l = at(39e-3 + 18e-3 * 4.0 / 6.0);
    let node_u = at(127e-3);
    for (id, p) in [(dummy_s, node_s), (dummy_l, node_l), (dummy_u, node_u)] {
        b.p.set(id, "pos", v3(p[0], p[1], p[2]));
    }
    b.con(dummy_s, "frame", col[1], "mid S");
    b.con(dummy_l, "frame", col[2], "mid L");
    b.con(dummy_u, "frame", col[2], "mid U");
    // bearing bushings: 1e7 N/m, 5e4 N s/m, 1e6 N m/rad (1e4 about the column axis: steering), 5e2 N m s/rad
    let bearing = |b: &mut B, name: &str, x: f32, y: f32, p: [f64; 3], a: u32, c: u32| {
        let u = b.add(
            "bushing",
            name,
            x,
            y,
            &[("pos", mv(p[0], p[1], p[2])), ("axis", v3(axis[0], axis[1], axis[2])), ("kt", v3(1e7, 1e7, 1e7)), ("ct", v3(5e4, 5e4, 5e4)), ("kr", v3(1e6, 1e6, 1e4)), ("cr", v3(5e2, 5e2, 5e2))],
        );
        b.con(u, "A", a, "frame");
        b.con(u, "B", c, "frame");
    };
    bearing(&mut b, "LowerBearing", 450.0, 440.0, [-0.490646788, 0.421479343, z0], dummy_l, chassis);
    bearing(&mut b, "UpperBearing", 560.0, 440.0, [-0.459112177, 0.429341804, z0], dummy_u, chassis);
    bearing(&mut b, "SteererLink", 260.0, 440.0, [-0.496994002644769, 0.396005254527576, z0], steerer, dummy_s);
    // peak stress of the column (the original ignores the first 0.15 s)
    b.add("beam_stress", "BeamStress", 700.0, 560.0, &[("t_skip", n(0.15))]);

    // ------------------------------------------------------------------ cases (round bump parameter sweeps)
    let rows: [(&str, [f64; 4]); 5] = [
        ("round 6x66 cm, 75 kg, 40 kph", [75.0, 40.0, 0.06, 0.66]),
        ("rider 150 kg", [150.0, 40.0, 0.06, 0.66]),
        ("rider 45 kg", [45.0, 40.0, 0.06, 0.66]),
        ("fast 100 kph", [75.0, 100.0, 0.06, 0.66]),
        ("high round bump 15 cm", [75.0, 40.0, 0.15, 0.66]),
    ];
    b.p.cases.cases = rows.iter().enumerate().map(|(k, (nm, _))| Case { name: (*nm).into(), active: k == 0 }).collect();
    let par = |name: &str, unit: &str, d: &str, k: usize| CaseParam { name: name.into(), unit: unit.into(), description: d.into(), values: rows.iter().map(|r| r.1[k]).collect() };
    b.p.cases.params = vec![
        par("rider_kg", "kg", "rider mass (.bat: 45 ... 150)", 0),
        par("speed_kph", "km/h", "initial speed (.bat: 10 ... 100)", 1),
        par("bump_h", "m", "round bump height", 2),
        par("bump_len", "m", "round bump chord length", 3),
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.80;
    s.dt = 5e-4;
    s.out_dt = 2e-3;
    s.integrator = Integrator::Hht;
    s.max_iters = 20;
    s.gravity = [0.0, 0.0, -9.81];
    b.p
}
