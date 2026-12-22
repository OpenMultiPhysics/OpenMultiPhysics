use crate::prelude::*;
use omp_core::materials::{MaterialAppearance, find_builtin_material};
use omp_core::opt::schema::{CmpOp, Constraint, CorrelationSpec, DesignVar, Distribution, DoeSampler, McOutputSpec, McSampler, McSettings, McSetup, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig, SurrogateKind, UncertainVar, VarKind};

/// 5 MW Floating Offshore Wind Turbine (FOWT) spar-buoy & mooring Robust Design Optimization (RDO)
/// under correlated wind-thrust and wave-amplitude uncertainty (`Project::opt` with
/// `rdo_sigma_weight: 2.0` + `Project::mc` Sobol/PCE UQ).
///
/// OC3-Hywind 5 MW spar class mechanics (Transient HHT study, t_end = 100 s, dt = 0.02 s; one run takes a few seconds):
/// - Four-body 3D floating wind turbine assembly (planar surge-heave-pitch motion + spinning rotor):
///   - `SparBuoy` (safety-yellow marine coating PBR, multi-feature submerged spar + tapered transition
///     cone + splash-zone transition piece, m = 7.40e6 kg at z = -55 m, I_yy = 4.5e9 kg*m^2)
///   - `Tower` (crisp white tubular steel PBR, tapered tower z = 10..90 m, m = 3.0e5 kg at z = 48 m)
///   - `Nacelle` (aerodynamic white/slate PBR, nacelle housing at z = 90 m, m = 2.4e5 kg)
///   - `RotorHubBlades` (spinner + 3-blade rotor, m = 1.1e5 kg, mounted to `Nacelle` via `MainBearing`
///     revolute joint at x = -6.5 m, z = 90 m and coupled to `RotorShaft` via `RotorCoupling` shaft_body)
/// - Combined system mass M_tot = 8.05e6 kg (W = 78.97 MN, balanced at t = 0 by exact vertical buoyancy
///   `BuoyancyForce` = 78.97 MN at z = -55 m), combined CG z_CG = -44.86 m, dry pitch inertia
///   I_55,dry = 1.441e10 kg*m^2 + hydrodynamic added inertia A_55 = 4.0e9 kg*m^2 (`BemAddedMass`)
///   -> I_55,eff = 1.841e10 kg*m^2.
/// - Restoring & mooring elements:
///   - `HydrostaticHeave` (`tsda`, waterplane stiffness K_33 = rho*g*pi*3.25^2 = 3.337e5 N/m,
///     heave plate damping `heave_damping` in [1.5e5, 9.0e5] N*s/m)
///   - `PitchRestoring` (`rsda` at z_CG = -44.86 m, radiation damping 1.5e8 N*m*s/rad). The buoyancy
///     resultant acts at the spar centre (z = -55 m), 10.14 m below the CG, which alone is a destabilizing
///     couple W * BG = 8.0e8 N*m/rad; the rsda stiffness is `ballast_gm` + W * BG, so that the net metacentric
///     pitch stiffness K_55 is `ballast_gm` in [0.9e9, 2.2e9] N*m/rad
///   - the four bodies use "Given mass, COM and inertia" with the centre of mass at the body origin (the
///     "Given mass and inertia" mode puts it at the centroid of the visual asset, which moves the CG)
///   - Opposing fairlead mooring springs `MooringUpwind` & `MooringDownwind` (`tsda` at z = -70 m,
///     stiffness `mooring_k` in [2.5e4, 9.0e4] N/m, 10 m static pretension)
/// - Uncertain metocean forcing (correlated Normal distributions in `Project::mc`, rho = +0.55):
///   - `wind_speed` ~ Normal(11.4, 0.6) m/s driving a 5 MW lumped aerodynamic `wind_rotor`
///     (`WindRotor5MW`, R = 63 m, hub_offset = [-6.5, 0, 0]) wired directly to `Nacelle` (live
///     aerodynamic thrust ~815 kN at 11.4 m/s, hub lever-arm moment, reaction torque, and physical
///     relative-wind aerodynamic damping ∂F_T/∂v_nac = -ρ·A·Ct·v_rel) and `RotorShaft` (live
///     ~5.1 MW / ~4.03 MN·m aerodynamic torque balanced by `GeneratorLoad` damping)
///   - `wave_amp` ~ Normal(2.0, 0.35) m driving 10 s (0.10 Hz) harmonic wave heave force (0.6 MN/m)
///     and pitch moment (14 MN*m/m) on `SparBuoy`
///
/// Analytic checks:
/// - Natural pitch period T_5 = 2*pi*sqrt(I_55,eff / K_55): at nominal ballast_gm = 1.45e9 N*m/rad,
///   T_5 = 2*pi*sqrt(1.841e10 / 1.45e9) = 22.39 s (spans 18.2..28.4 s across [0.9e9, 2.2e9] N*m/rad,
///   well above wave peak period T_p = 10.0 s to avoid first-order wave resonance).
/// - Static pitch trim under rated 11.4 m/s wind (F_T ≈ 815 kN at hub height, moment arm 134.86 m):
///   theta_static = M_wind / K_55 = (8.15e5 * 134.86) / 1.45e9 = 0.0758 rad = 4.34 deg (dynamic peak
///   the mooring line pull at z = -70 m adds about 0.7 deg and the dynamic peak is 5.7 deg after one pitch / surge
///   period at the nominal design (measured, 100 s run), 3.9 deg at ballast_gm = 2.2e9 and 9.0 deg at 0.9e9: the 5 deg
///   design limit is met only by the stiffer ballast designs, which is what the optimization trades against cost).
/// - Static surge offset x_st = F_wind / (2 * mooring_k) = 8.15e5 / 9.0e4 = 9.05 m at nominal 45 kN/m,
///   upwind fairlead tension T_up ~ 10 * 45 kN + 407 kN = 857 kN (<= 1.6 MN limit).
pub fn build() -> Project {
    let mut b = B::new(
        "Floating offshore wind spar and mooring - robust design optimization under wave uncertainty",
        "5 MW floating offshore wind turbine (FOWT) spar-buoy and spring mooring Robust Design Optimization \
(RDO) under correlated wind-speed and wave-amplitude uncertainty (0D+3D Transient HHT study, 100 s, dt = 0.02 s: longer than the 22 s pitch period and the 78 s surge period, so the peak pitch is the dynamic response to the wind onset and not a start-up value). \
A safety-yellow submerged spar and transition piece (SparBuoy, m = 7.40 kt), crisp-white tapered tubular \
steel tower (Tower, 10–90 m), aerodynamic 5 MW Nacelle (240 t), and a rotating 3-blade RotorHubBlades body \
(110 t) mounted to the Nacelle via a revolute MainBearing at z = 90 m and coupled to the 0D RotorShaft \
drivetrain via RotorCoupling (total dry mass 8.05 kt, CG at z = −44.86 m, effective pitch inertia \
I_55 = 1.841×10¹⁰ kg·m² with hydrodynamic added inertia) are supported by vertical hydrostatic waterplane \
stiffness (K_33 = ρ·g·A_wp = 3.337×10⁵ N/m) with tunable heave-plate damping [heave_damping], metacentric \
pitch restoring stiffness [ballast_gm], and opposing upwind / downwind fairlead mooring springs [mooring_k] \
at z = −70 m (hydrostatic/wave terms remain parameterized for RDO/UQ). A lumped aerodynamic wind_rotor \
(WindRotor5MW, R = 63 m, hub offset −6.5 m) wired to both Nacelle and RotorShaft computes live tip-speed \
ratio λ, Cp(λ,β), Ct(λ,β), aerodynamic torque (~4.03 MN·m / 5.1 MW at 11.4 m/s), hub thrust (~815 kN), \
reaction torque, and physical relative-wind fore-aft aerodynamic damping directly on the floating platform.\n\n\
Robust Design Optimization (OptMethod::BayesianOpt GP Matérn-5/2 with rdo_sigma_weight = 2.0 over 6 Sobol \
metocean perturbations per design, paired with a 64-sample Sobol + PCE Monte Carlo UQ study) optimizes \
[ballast_gm] in [0.9, 2.2] GN·m/rad, [mooring_k] in [25, 90] kN/m, and [heave_damping] in [150, 900] kN·s/m \
to minimize mean + 2σ of peak platform pitch angle and nacelle fore-aft RMS acceleration under correlated \
uncertain hub wind speed [wind_speed] ~ N(11.4, 0.6) m/s and 10 s wave amplitude [wave_amp] ~ N(2.0, 0.35) m \
(ρ = +0.55), subject to peak pitch ≤ 5.0° (design limit) and upwind fairlead tension ≤ 1.6 MN. The nacelle acceleration is the RMS over the last 60 s [40, 100] s.\n\n\
Analytic check: natural pitch period T_5 = 2π·√(I_55 / K_55) = 22.4 s at nominal K_55 = 1.45 GN·m/rad \
(spanning 18.2–28.4 s across bounds, safely detuned above the T_p = 10 s wave peak period to avoid resonance), \
and static pitch trim under rated 11.4 m/s hub thrust (~815 kN, 134.86 m lever arm about CG) is \
θ_static = M_wind / K_55 = 109.9 MN·m / 1.45 GN·m/rad = 4.34°; static surge offset is \
F_wind / (2·k_moor) = 9.05 m with ≈ 857 kN nominal upwind fairlead tension. The buoyancy resultant acts at the spar \
centre, 10.14 m below the CG, which is a destabilizing couple W·BG = 78.97 MN · 10.14 m = 0.80 GN·m/rad; the pitch spring is therefore \
[ballast_gm] + 0.80 GN·m/rad so that the net K_55 is [ballast_gm] (static check without wind: a 100 MN·m moment gives 3.8° \
against 3.95° from K_55, the rest being the −7 MN·m weight couple of the upwind rotor). Measured on the 100 s nominal run: peak pitch ≈ 5.7° (mean \
≈ 5.0°: the 4.34° thrust trim plus ≈ 0.7° from the mooring line pull 25 m below the CG), mean surge ≈ 9 m with a 78 s slow \
overshoot to ≈ 17.6 m and a peak upwind fairlead tension ≈ 1.19 MN (the static 857 kN plus the surge overshoot); peak pitch 3.9° at \
[ballast_gm] = 2.2 GN·m/rad and 9.0° at 0.9 GN·m/rad, so the 5° limit is met only by the stiffer ballast designs and the tension \
limit (1.7 MN at [mooring_k] = 90 kN/m) bounds the mooring stiffness. The mooring is a pair of opposing linear springs, \
not a catenary line model.",
    );

    b.note(
        40.0,
        -60.0,
        "Left: Seabed, planar guide, hydrostatic heave & metacentric pitch restoring, upwind/downwind moorings | Center: Yellow SparBuoy -> White Tower -> Nacelle | Right: Uncertain wind/wave loads & 0D rotor drivetrain",
    );

    // ------------------------------------------------------------------ Vivid offshore PBR materials
    let mut mat_spar = find_builtin_material("steel_s355").expect("builtin steel_s355");
    mat_spar.id = "fowt_safety_yellow_spar".into();
    mat_spar.name = "Offshore Safety-Yellow Marine Steel".into();
    mat_spar.color = [244, 196, 28, 255];
    mat_spar.appearance = Some(MaterialAppearance {
        color: [244, 196, 28, 255],
        metallic: 0.15,
        roughness: 0.42,
        opacity: 1.0,
        ..Default::default()
    });

    let mut mat_tower = find_builtin_material("steel_s355").expect("builtin steel_s355");
    mat_tower.id = "fowt_white_tubular_tower".into();
    mat_tower.name = "Offshore White Coated Tubular Tower".into();
    mat_tower.color = [242, 245, 248, 255];
    mat_tower.appearance = Some(MaterialAppearance {
        color: [242, 245, 248, 255],
        metallic: 0.25,
        roughness: 0.35,
        opacity: 1.0,
        ..Default::default()
    });

    let mut mat_nacelle = find_builtin_material("abs").expect("builtin abs");
    mat_nacelle.id = "fowt_aerodynamic_nacelle".into();
    mat_nacelle.name = "Aerodynamic Composite Nacelle & Rotor".into();
    mat_nacelle.color = [224, 232, 240, 255];
    mat_nacelle.appearance = Some(MaterialAppearance {
        color: [224, 232, 240, 255],
        metallic: 0.18,
        roughness: 0.30,
        opacity: 1.0,
        ..Default::default()
    });

    for m in [&mat_spar, &mat_tower, &mat_nacelle] {
        b.p.materials.push(m.clone());
    }

    // ------------------------------------------------------------------ 3D floating spar + tower + nacelle assembly
    let g = 9.81;
    let m_spar = 7.40e6;
    let m_tower = 3.00e5;
    let m_nacelle = 2.40e5;
    let m_rotor = 1.10e5;
    let w_total = (m_spar + m_tower + m_nacelle + m_rotor) * g; // 7.89705e7 N exact static buoyancy balance
    let z_cg = -44.86;

    let seabed = b.add("ground", "Seabed", 60.0, 260.0, &[]);

    let spar = b.add(
        "body",
        "SparBuoy",
        430.0,
        220.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("com", v3(0.0, 0.0, 0.0)),
            ("mass", n(m_spar)),
            ("inertia", v3(4.5e9, 4.5e9, 1.6e8)),
            ("pos", v3(0.0, 0.0, -55.0)),
        ],
    );
    b.set_geom(
        spar,
        GeometryAsset {
            name: "SparBuoy".into(),
            dim: GeomDim::D3,
            features: vec![
                // Main ballasted cylindrical spar hull (world z = -90 .. -12 m -> local z = -35 .. +43 m)
                geom_union(GeomOp::Cylinder {
                    a: pv3([0.0, 0.0, -35.0]),
                    b: pv3([0.0, 0.0, 43.0]),
                    radius: pnum(4.7),
                }),
                // Heave damping skirt / ballast keel ring at bottom of spar
                geom_union(GeomOp::Cylinder {
                    a: pv3([0.0, 0.0, -35.0]),
                    b: pv3([0.0, 0.0, -32.0]),
                    radius: pnum(7.2),
                }),
                // Tapered waterplane transition cone (world z = -12 .. -4 m -> local z = +43 .. +51 m)
                geom_union(GeomOp::Cone {
                    a: pv3([0.0, 0.0, 43.0]),
                    b: pv3([0.0, 0.0, 51.0]),
                    ra: pnum(4.7),
                    rb: pnum(3.25),
                }),
                // Splash-zone transition piece (world z = -4 .. +10 m -> local z = +51 .. +65 m)
                geom_union(GeomOp::Cylinder {
                    a: pv3([0.0, 0.0, 51.0]),
                    b: pv3([0.0, 0.0, 65.0]),
                    radius: pnum(3.25),
                }),
            ],
            ..Default::default()
        },
    );
    if let Some(c) = b.p.comp_mut(spar) {
        c.material = Some(mat_spar.id.clone());
    }

    let tower = b.add(
        "body",
        "Tower",
        640.0,
        220.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("com", v3(0.0, 0.0, 0.0)),
            ("mass", n(m_tower)),
            ("inertia", v3(1.6e8, 1.6e8, 3.0e6)),
            ("pos", v3(0.0, 0.0, 48.0)),
        ],
    );
    b.set_geom(
        tower,
        cone_asset("Tower", [0.0, 0.0, -38.0], [0.0, 0.0, 42.0], 3.25, 1.95),
    );
    if let Some(c) = b.p.comp_mut(tower) {
        c.material = Some(mat_tower.id.clone());
    }

    let nacelle = b.add(
        "body",
        "Nacelle",
        850.0,
        220.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("com", v3(0.0, 0.0, 0.0)),
            ("mass", n(m_nacelle)),
            ("inertia", v3(2.0e7, 2.0e7, 1.5e7)),
            ("pos", v3(0.0, 0.0, 90.0)),
        ],
    );
    b.set_geom(
        nacelle,
        GeometryAsset {
            name: "Nacelle".into(),
            dim: GeomDim::D3,
            features: vec![
                // Aerodynamic nacelle housing
                geom_union(GeomOp::Box {
                    center: pv3([1.5, 0.0, 0.0]),
                    size: pv3([14.0, 5.2, 5.2]),
                    rot_deg: pv3([0.0; 3]),
                }),
            ],
            ..Default::default()
        },
    );
    if let Some(c) = b.p.comp_mut(nacelle) {
        c.material = Some(mat_nacelle.id.clone());
    }

    // Separate spinning 3-blade rotor hub body mounted to Nacelle via MainBearing revolute joint
    let rotor_body = b.add(
        "body",
        "RotorHubBlades",
        1040.0,
        340.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("com", v3(0.0, 0.0, 0.0)),
            ("mass", n(m_rotor)),
            ("inertia", v3(3.5e7, 2.0e7, 2.0e7)),
            ("pos", v3(-6.5, 0.0, 90.0)),
            ("angvel", v3(1.267, 0.0, 0.0)),
        ],
    );
    b.set_geom(
        rotor_body,
        GeometryAsset {
            name: "RotorHubBlades".into(),
            dim: GeomDim::D3,
            features: vec![
                // Upwind spinner nosecone (local coordinates about hub at x = -6.5 m)
                geom_union(GeomOp::Cone {
                    a: pv3([1.0, 0.0, 0.0]),
                    b: pv3([-3.5, 0.0, 0.0]),
                    ra: pnum(2.3),
                    rb: pnum(0.35),
                }),
                // 3 stylized 61.5 m rotor blades (120 deg spacing in YZ plane)
                geom_union(GeomOp::Cone {
                    a: pv3([0.0, 0.0, 2.0]),
                    b: pv3([0.0, 0.0, 62.0]),
                    ra: pnum(1.4),
                    rb: pnum(0.35),
                }),
                geom_union(GeomOp::Cone {
                    a: pv3([0.0, 1.73, -1.0]),
                    b: pv3([0.0, 53.7, -31.0]),
                    ra: pnum(1.4),
                    rb: pnum(0.35),
                }),
                geom_union(GeomOp::Cone {
                    a: pv3([0.0, -1.73, -1.0]),
                    b: pv3([0.0, -53.7, -31.0]),
                    ra: pnum(1.4),
                    rb: pnum(0.35),
                }),
            ],
            ..Default::default()
        },
    );
    if let Some(c) = b.p.comp_mut(rotor_body) {
        c.material = Some(mat_nacelle.id.clone());
    }

    // Rigid structural welds: SparBuoy <-> Tower <-> Nacelle, plus MainBearing revolute to RotorHubBlades
    let weld_twr = b.add("fixed_joint", "TowerWeld", 535.0, 120.0, &[("pos", v3(0.0, 0.0, 10.0))]);
    let weld_nac = b.add("fixed_joint", "NacelleWeld", 745.0, 120.0, &[("pos", v3(0.0, 0.0, 90.0))]);
    let main_brg = b.add(
        "revolute",
        "MainBearing",
        945.0,
        340.0,
        &[("loc_mode", ch("Absolute")), ("pos", v3(-6.5, 0.0, 90.0)), ("axis", v3(1.0, 0.0, 0.0))],
    );
    b.con(weld_twr, "A", spar, "frame");
    b.con(weld_twr, "B", tower, "frame");
    b.con(weld_nac, "A", tower, "frame");
    b.con(weld_nac, "B", nacelle, "frame");
    b.con(main_brg, "A", rotor_body, "frame");
    b.con(main_brg, "B", nacelle, "frame");

    // ------------------------------------------------------------------ Hydrodynamic added mass, restoring & moorings
    let added_mass = b.add(
        "hydro_added_mass",
        "HydroAddedMass",
        430.0,
        60.0,
        &[("m", v3(6.0e6, 6.0e6, 2.5e5)), ("j", v3(4.0e9, 4.0e9, 0.0)), ("frame", ch("Body"))],
    );
    b.con(added_mass, "body", spar, "frame");

    // Constrain floater motion cleanly to the XZ surge-heave-pitch plane
    let planar = b.add(
        "planar",
        "SurgeHeavePitchPlane",
        240.0,
        80.0,
        &[("pos", v3(0.0, 0.0, z_cg)), ("axis", v3(0.0, 1.0, 0.0))],
    );
    b.con(planar, "A", spar, "frame");
    b.con(planar, "B", seabed, "frame");

    // Vertical hydrostatic waterplane stiffness K_33 = rho*g*pi*3.25^2 = 3.337e5 N/m + tunable heave damping
    let heave = b.add(
        "tsda",
        "HydrostaticHeave",
        240.0,
        180.0,
        &[
            ("pa", v3(0.0, 0.0, -90.0)),
            ("pb", v3(0.0, 0.0, -55.0)),
            ("l0", n(35.0)),
            ("k", n(3.337e5)),
            ("c", Value::Param("heave_damping".into())),
        ],
    );
    b.con(heave, "A", seabed, "frame");
    b.con(heave, "B", spar, "frame");

    // Metacentric hydrostatic pitch restoring: net K_55 = rho*g*V*GM_L (design variable `ballast_gm`). The buoyancy resultant sits at the
    // spar centre, below the CG, which gives a destabilizing couple W * (z_CG - z_B) = 7.897e7 N * 10.14 m that the spring has to carry too.
    let pitch_k = b.add(
        "rsda",
        "PitchRestoring",
        240.0,
        280.0,
        &[
            ("pos", v3(0.0, 0.0, z_cg)),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("k", Value::Param("ballast_gm + 7.89705e7 * 10.14".into())),
            ("c", n(1.5e8)),
        ],
    );
    b.con(pitch_k, "A", seabed, "frame");
    b.con(pitch_k, "B", spar, "frame");

    // Opposing fairlead mooring springs at z = -70 m (10 m pretension -> T0 = 10 * mooring_k)
    let moor_up = b.add(
        "tsda",
        "MooringUpwind",
        240.0,
        380.0,
        &[
            ("pa", v3(-200.0, 0.0, -70.0)),
            ("pb", v3(-4.7, 0.0, -70.0)),
            ("l0", n(185.3)),
            ("k", Value::Param("mooring_k".into())),
            ("c", n(1.5e4)),
        ],
    );
    let moor_dn = b.add(
        "tsda",
        "MooringDownwind",
        240.0,
        480.0,
        &[
            ("pa", v3(200.0, 0.0, -70.0)),
            ("pb", v3(4.7, 0.0, -70.0)),
            ("l0", n(185.3)),
            ("k", Value::Param("mooring_k".into())),
            ("c", n(1.5e4)),
        ],
    );
    b.con(moor_up, "A", seabed, "frame");
    b.con(moor_up, "B", spar, "frame");
    b.con(moor_dn, "A", seabed, "frame");
    b.con(moor_dn, "B", spar, "frame");

    // ------------------------------------------------------------------ Static buoyancy + uncertain wind & wave loads
    let buoy = b.add(
        "force",
        "BuoyancyForce",
        430.0,
        370.0,
        &[
            ("type", ch("Force")),
            ("mode", ch("Direction × f(t)")),
            ("dir", v3(0.0, 0.0, 1.0)),
            ("fn", fc(w_total)),
            ("point", v3(0.0, 0.0, -55.0)),
            ("local", no()),
        ],
    );
    let wave_heave = b.add(
        "force",
        "WaveHeaveForce",
        430.0,
        470.0,
        &[
            ("type", ch("Force")),
            ("mode", ch("Direction × f(t)")),
            ("dir", v3(0.0, 0.0, 1.0)),
            ("fn", f(FnSpec::Sine { amp: 1.2e6, freq: 0.10, phase: 0.5, offset: 0.0 })),
            ("point", v3(0.0, 0.0, -55.0)),
            ("local", no()),
        ],
    );
    if let Some(c) = b.p.components.iter_mut().find(|c| c.id == wave_heave) {
        c.fn_exprs.insert("fn.sine.amp".into(), "wave_amp * 6.0e5".into());
    }

    let wave_pitch = b.add(
        "force",
        "WavePitchMoment",
        640.0,
        370.0,
        &[
            ("type", ch("Moment")),
            ("mode", ch("Direction × f(t)")),
            ("dir", v3(0.0, 1.0, 0.0)),
            ("fn", f(FnSpec::Sine { amp: 2.8e7, freq: 0.10, phase: 0.0, offset: 0.0 })),
            ("local", no()),
        ],
    );
    if let Some(c) = b.p.components.iter_mut().find(|c| c.id == wave_pitch) {
        c.fn_exprs.insert("fn.sine.amp".into(), "wave_amp * 1.4e7".into());
    }

    let wind_rotor = b.add(
        "wind_rotor",
        "WindRotor5MW",
        1040.0,
        220.0,
        &[
            ("radius", n(63.0)),
            ("rho", n(1.225)),
            ("wind_speed", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 2.0, y1: 11.4 })),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("pitch", n(0.0)),
            ("hub_offset", v3(-6.5, 0.0, 0.0)),
            ("v_cut_in", n(0.0)),
        ],
    );
    if let Some(c) = b.p.components.iter_mut().find(|c| c.id == wind_rotor) {
        c.fn_exprs.insert("wind_speed.step.y1".into(), "wind_speed".into());
    }

    b.con(buoy, "to", spar, "frame");
    b.con(wave_heave, "to", spar, "frame");
    b.con(wave_pitch, "to", spar, "frame");
    b.con(wind_rotor, "nacelle", nacelle, "frame");

    // ------------------------------------------------------------------ 0D 5 MW nacelle rotor-generator shaft lane
    // RotorHubBlades already carries I_xx = 3.5e7 kg*m^2; couple RotorShaft to RotorHubBlades via RotorCoupling.
    let rotor_sh = b.add(
        "shaft",
        "RotorShaft",
        850.0,
        450.0,
        &[("inertia", n(1.0e5)), ("speed0", n(1.267))],
    );
    let rotor_cpl = b.add(
        "shaft_body",
        "RotorCoupling",
        1040.0,
        410.0,
        &[("axis", v3(1.0, 0.0, 0.0))],
    );
    let gen_damp = b.add(
        "torsion_spring",
        "GeneratorLoad",
        1040.0,
        500.0,
        &[("k", n(0.0)), ("c", n(3.3e6))],
    );
    let sh_gnd = b.add("shaft_ground", "NacelleStator", 1200.0, 500.0, &[]);
    b.con(rotor_cpl, "shaft", rotor_sh, "shaft");
    b.con(rotor_cpl, "body", rotor_body, "frame");
    b.con(wind_rotor, "shaft", rotor_sh, "shaft");
    b.con(gen_damp, "A", rotor_sh, "shaft");
    b.con(gen_damp, "B", sh_gnd, "shaft");

    // ------------------------------------------------------------------ Case Setup parameters (3 design + 2 uncertain)
    b.p.cases.cases = vec![Case {
        name: "Nominal sea state (Hs ~ 4 m, Tp = 10 s, 11.4 m/s wind)".into(),
        active: true,
    }];
    b.p.cases.params = vec![
        CaseParam {
            name: "ballast_gm".into(),
            unit: "N·m/rad".into(),
            description: "metacentric hydrostatic pitch restoring stiffness K_55".into(),
            values: vec![1.45e9],
        },
        CaseParam {
            name: "mooring_k".into(),
            unit: "N/m".into(),
            description: "horizontal mooring fairlead spring stiffness (each of the two opposing linear springs)".into(),
            values: vec![4.5e4],
        },
        CaseParam {
            name: "heave_damping".into(),
            unit: "N·s/m".into(),
            description: "hydrodynamic heave-plate linear damping coefficient".into(),
            values: vec![4.0e5],
        },
        CaseParam {
            name: "wind_speed".into(),
            unit: "m/s".into(),
            description: "hub-height inflow wind speed (uncertain metocean load driving WindRotor5MW)".into(),
            values: vec![11.4],
        },
        CaseParam {
            name: "wave_amp".into(),
            unit: "m".into(),
            description: "incident regular wave amplitude at Tp = 10 s (uncertain sea state)".into(),
            values: vec![2.0],
        },
    ];

    let pitch_expr = "max(\"SparBuoy.orientation pitch (Y)\")";
    let nac_acc_expr = "rms(\"Nacelle.acceleration x\", 40.0, 100.0)";
    let tension_expr = "max(abs(max(\"MooringUpwind.force\")), abs(min(\"MooringUpwind.force\")))";

    // ------------------------------------------------------------------ Robust Design Optimization (mean + 2*sigma)
    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar {
                param: "ballast_gm".into(),
                kind: VarKind::Continuous { lo: 0.9e9, hi: 2.2e9, log_scale: false },
                unit: "N·m/rad".into(),
                initial: Some(1.45e9),
            },
            DesignVar {
                param: "mooring_k".into(),
                kind: VarKind::Continuous { lo: 2.5e4, hi: 9.0e4, log_scale: false },
                unit: "N/m".into(),
                initial: Some(4.5e4),
            },
            DesignVar {
                param: "heave_damping".into(),
                kind: VarKind::Continuous { lo: 1.5e5, hi: 9.0e5, log_scale: false },
                unit: "N·s/m".into(),
                initial: Some(4.0e5),
            },
        ],
        objectives: vec![Objective {
            name: "Robust pitch + nacelle fore-aft accel".into(),
            expr: format!(
                "{pitch_expr} + 2.5 * {nac_acc_expr} + 0.35 * (ballast_gm / 1.5e9) + 0.15 * (heave_damping / 5.0e5)"
            ),
            goal: OptGoal::Minimize,
            weight: 1.0,
            unit: String::new(),
        }],
        constraints: vec![
            Constraint {
                name: "Peak platform pitch <= 5.0 deg".into(),
                expr: pitch_expr.into(),
                op: CmpOp::Le,
                limit: 5.0,
                tol: 0.0,
            },
            Constraint {
                name: "Upwind fairlead tension <= 1.6 MN".into(),
                expr: tension_expr.into(),
                op: CmpOp::Le,
                limit: 1.6e6,
                tol: 0.0,
            },
        ],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 8,
            max_evals: 20,
            seed: 42,
            rdo_sigma_weight: 2.0,
            rdo_samples: 6,
            surrogate: SurrogateConfig { kind: SurrogateKind::GpMatern52, ..Default::default() },
            ..Default::default()
        },
    });

    // ------------------------------------------------------------------ Correlated Metocean Monte Carlo UQ (feeds RDO)
    b.p.mc = Some(McSetup {
        vars: vec![
            UncertainVar {
                param: "wind_speed".into(),
                unit: "m/s".into(),
                dist: Distribution::Normal { mean: 11.4, std: 0.6 },
            },
            UncertainVar {
                param: "wave_amp".into(),
                unit: "m".into(),
                dist: Distribution::Normal { mean: 2.0, std: 0.35 },
            },
        ],
        correlations: CorrelationSpec {
            pairs: vec![("wind_speed".into(), "wave_amp".into(), 0.55)],
        },
        outputs: vec![
            McOutputSpec {
                name: "Peak platform pitch".into(),
                expr: pitch_expr.into(),
                unit: "deg".into(),
                lsl: None,
                usl: Some(5.0),
            },
            McOutputSpec {
                name: "Nacelle fore-aft RMS acceleration".into(),
                expr: nac_acc_expr.into(),
                unit: "m/s²".into(),
                lsl: None,
                usl: Some(1.5),
            },
            McOutputSpec {
                name: "Peak upwind fairlead tension".into(),
                expr: tension_expr.into(),
                unit: "N".into(),
                lsl: None,
                usl: Some(1.6e6),
            },
        ],
        constraints: vec![
            Constraint {
                name: "Peak platform pitch <= 5.0 deg".into(),
                expr: pitch_expr.into(),
                op: CmpOp::Le,
                limit: 5.0,
                tol: 0.0,
            },
            Constraint {
                name: "Upwind fairlead tension <= 1.6 MN".into(),
                expr: tension_expr.into(),
                op: CmpOp::Le,
                limit: 1.6e6,
                tol: 0.0,
            },
        ],
        settings: McSettings {
            sampler: McSampler::Sobol,
            n_samples: 64,
            seed: 42,
            use_surrogate: true,
            surrogate_train_samples: 24,
            surrogate_kind: SurrogateKind::Pce,
            compute_sobol: true,
            tracked_channels: vec![
                "SparBuoy.orientation pitch (Y)".into(),
                "Nacelle.acceleration x".into(),
            ],
            ..Default::default()
        },
    });

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, -g];
    s.t_end = 100.0;
    s.dt = 0.02;
    s.out_dt = 0.1;
    b.p
}
