use crate::prelude::*;
use omp_core::geom::asset_kit::build_kit_asset;
use omp_core::geom::fabkit::{FabKitMergeOpts, merge_fabkit_into_project};
use omp_cad::{SizePreset, Transform3D};
use std::collections::BTreeMap;

/// CNC slant-bed turning center (`cnc_slant_bed_turning_centre` FabKit OpenUSD SimReady rigid-body
/// hierarchy, with offline fallback to `cnc_slant_bed_lathe`) with Kienzle turning cutting forces,
/// slender bar FE Timoshenko beam bending check, and spindle drive torque & power verification.
///
/// Analytic checks (Kienzle 1952; Altintas 2012 Ch. 2; Euler–Bernoulli beam theory):
/// - AISI 1045 steel bar (D = 40 mm, R = 20 mm, chuck overhang L = 0.200 m, E = 210 GPa,
///   I = π·D⁴/64 = 1.2566×10⁻⁷ m⁴, EI = 26,389 N·m²).
/// - Kienzle cutting parameters (AISI 1045): k_{c1.1} = 1800 MPa, m_c = 0.25, depth of cut
///   a_p = 2.0 mm, feed f = 0.25 mm/rev, κ_r = 90° (h = 0.25 mm, b = 2.0 mm):
///   * Specific cutting force: k_c = k_{c1.1}·h^{−m_c} = 1800·(0.25)^{−0.25} = 2545.6 MPa.
///   * Main tangential cutting force: F_c = k_c·b·h = 1272.8 N (along −Z).
///   * Passive radial thrust force: F_p = 0.40·F_c = 509.1 N (along +Y).
///   * Axial feed force: F_f = 0.30·F_c = 381.8 N (along −X).
/// - Free-tip cantilever bending deflection under (F_c, F_p):
///   * δ_z = −F_c·L³/(3EI) = −0.1286 mm, δ_y = +F_p·L³/(3EI) = +0.0514 mm (shear adds ~2.5%).
///   * Resultant transverse deflection |δ_⊥| = 0.1385 mm (directly sets cylindrical taper error!).
/// - Spindle drive at v_c = 150 m/min = 2.50 m/s (ω = v_c/R = 125.0 rad/s = 1193.7 rpm):
///   * Steady cutting torque: T_c = F_c·R = 25.46 N·m.
///   * Net cutting power: P_c = F_c·v_c = T_c·ω = 3.182 kW.
///   * Axial feed rate on `ZCarriage` (56.48 kg): v_f = f·ω/(2π) = 4.97 mm/s against F_f = 381.8 N.
pub fn build() -> Project {
    let mut b = B::new(
        "CNC slant-bed lathe - Kienzle turning forces, shaft deflection & spindle power",
        "Slant-bed CNC turning benchmark built on the articulated FabKit \
         `cnc_slant_bed_turning_centre` OpenUSD SimReady rigid-body hierarchy (offline fallback: \
         parametric `cnc_slant_bed_lathe`). Top lane: cantilevered AISI 1045 steel workpiece bar \
         (`WorkpieceBar`, Tapered Timoshenko beam, circular section D = 40 mm, overhang L = 200 mm, \
         E = 210 GPa, I = 1.257×10⁻⁷ m⁴) clamped in the spinning `SpindleChuck` (`end A` welded to the chuck body) and loaded at the \
         turning tool tip (`end B`) by Kienzle cutting forces for a_p = 2.0 mm, f = 0.25 mm/rev, \
         k_{c1.1} = 1800 MPa, m_c = 0.25 (F_c = 1272.8 N tangential −Z, F_p = 509.1 N radial +Y, \
         F_f = 381.8 N axial −X, ramped 0.05–0.15 s). Middle/bottom lanes: the real FabKit \
         `SpindleChuck` (6.46 kg + four rotating chuck jaws) spins up smoothly to ω = 125.0 rad/s \
         (1194 rpm, v_c = 150 m/min) against cutting load torque T_c = F_c·R = 25.46 N·m, while \
         the real `ZCarriage` (56.48 kg) feeds along −X at v_f = 4.97 mm/s against axial thrust \
         F_f = 381.8 N. Analytic checks (Kienzle 1952; Euler–Bernoulli): free-tip bending \
         deflection is δ_z = −F_c·L³/(3EI) = −0.1286 mm and δ_y = +0.0514 mm (plus ~2.5% \
         Timoshenko shear), giving radial taper error of ~53 µm; steady spindle torque settles at \
         25.46 N·m and net cutting power at 3.18 kW.",
    );

    b.note(
        60.0,
        30.0,
        "AISI 1045 turning (D = 40 mm, L = 200 mm, a_p = 2 mm, f = 0.25 mm/rev): F_c = 1273 N -> δ_z = −0.129 mm, δ_y = +0.051 mm, T_c = 25.46 N·m, P_c = 3.18 kW.",
    );

    // Merge FabKit slant-bed turning center placed on the floor (z = 0) with the chuck face
    // (`WorkpieceBlank` local (-1.072, -0.38118, 1.02)) aligned to (0, 0, 1.02).
    let fabkit = merge_fabkit_into_project(
        &mut b.p,
        "cnc_slant_bed_turning_centre",
        &FabKitMergeOpts {
            pos: [1.072, 0.38118067, 0.0],
            canvas_origin: [60.0, 520.0],
            fix_root: Some(true),
            ..Default::default()
        },
    );

    // Align the cantilevered FE workpiece bar with the chuck face when FabKit loads, then remove
    // the conflicting static FabKit `WorkpieceBlank` (which is attached to the stationary bed and
    // would otherwise overlap `WorkpieceBar` while the chuck jaws spin around it).
    let bar_origin = if let Some(ref fk) = fabkit {
        let origin = fk.body_pos(&b.p, "WorkpieceBlank").unwrap_or([0.0, 0.0, 1.02]);
        if let Some(j) = fk.joint("WorkpieceBlank") {
            b.p.remove(j);
        }
        if let Some(wb) = fk.body("WorkpieceBlank") {
            b.p.remove(wb);
        }
        origin
    } else {
        [0.0, 0.0, 0.0]
    };

    // Position ZCarriage (ΔX = -0.125 m) and XSlide/TurretDisc (ΔY = -0.099 m) at the actual
    // turning start pose so the TurretDisc cutting tool tip (originally X_min = 0.325, Y_min = 0.119)
    // directly engages the outer surface of WorkpieceBar end B (X = 0.200, Y = +0.020, Z = 1.020).
    if let Some(ref fk) = fabkit {
        let shift_pos = |proj: &mut Project, cid: u32, dx: f64, dy: f64| {
            if let Some(c) = proj.comp_mut(cid)
                && let Some(Value::Vec3(p)) = c.params.get_mut("pos")
            {
                p[0] += dx;
                p[1] += dy;
            }
        };
        for name in ["ZCarriage", "XSlide", "TurretDisc"] {
            if let Some(cid) = fk.body(name) {
                shift_pos(&mut b.p, cid, -0.125, if name == "ZCarriage" { 0.0 } else { -0.099 });
            }
            if let Some(jid) = fk.joint(name) {
                shift_pos(&mut b.p, jid, -0.125, if name == "ZCarriage" { 0.0 } else { -0.099 });
            }
        }
    }

    // ------------------------------------------------------------------ 1. Slender Workpiece FE Beam (Chuck to Tool Tip)
    let bar = b.add(
        "fe_line",
        "WorkpieceBar",
        380.0,
        160.0,
        &[
            ("element", ch("Tapered Timoshenko beam")),
            ("section", ch("Circular")),
            ("wy", n(0.040)),
            ("E", n(2.1e11)),
            ("nu", n(0.30)),
            ("rho", n(7850.0)),
            ("beta", n(5.0e-4)),
            ("gravity", no()),
        ],
    );
    b.set_geom(
        bar,
        line_asset(
            vec![bar_origin, [bar_origin[0] + 0.20, bar_origin[1], bar_origin[2]]],
            vec![],
            0.02,
        ),
    );
    // The bar is clamped to the rigid lathe headstock base for the quasi-static Kienzle bending
    // benchmark (while the real FabKit chuck spins independently at 125 rad/s under cutting torque).
    if let Some(base_id) = fabkit.as_ref().and_then(|fk| fk.body("CncSlantBedTurningCentre").or(fk.root_body)) {
        b.con(bar, "end A", base_id, "frame");
    } else {
        b.fix(bar, "end A", 140.0, 160.0);
    }

    // Kienzle cutting forces from the cutting data (kc1.1, mc, a_p, f; kappa_r = 90 deg so h = f, b = a_p):
    // k_c = kc1.1 * h^-mc, F_c = k_c * b * h, F_p = 0.40 F_c (radial), F_f = 0.30 F_c (axial).
    // Kienzle cutting forces: k_c = k_{c1.1} * (h / 1 mm)^(-m_c), F_c = k_c * b * h.
    let (kc11, mc, a_p, feed) = (1800.0e6_f64, 0.25_f64, 2.0e-3_f64, 0.25e-3_f64);
    let f_c = kc11 * (feed / 1.0e-3).powf(-mc) * a_p * feed; // 1272.8 N
    let (f_p, f_f) = (0.40 * f_c, 0.30 * f_c);
    let t_c = f_c * 0.020; // torque on the chuck, R = 20 mm

    let cut_ramp = FnSpec::Step { t0: 0.05, y0: 0.0, t1: 0.15, y1: 1.0 };
    let tool_load = b.add(
        "force",
        "KienzleToolForce",
        640.0,
        120.0,
        &[
            ("dir", v3(-f_f, f_p, -f_c)),
            ("fn", f(cut_ramp)),
        ],
    );
    b.con(tool_load, "to", bar, "end B");

    let tip_probe = b.add("point_probe", "TipDeflection", 640.0, 220.0, &[]);
    b.con(tip_probe, "at", bar, "end B");

    // ------------------------------------------------------------------ 2. Spindle Drive Torque, Power & Z-Carriage Feed
    if let Some(ref fk) = fabkit
        && let (Some(base_id), Some(chuck_id), Some(zcar_id)) = (
            fk.body("CncSlantBedTurningCentre").or(fk.root_body),
            fk.body("SpindleChuck"),
            fk.body("ZCarriage"),
        )
    {
        // Lock all auxiliary joints (jaws lock onto the rotating chuck so they spin with it).
        for jname in fk.joints.keys() {
            if !matches!(jname.as_str(), "SpindleChuck" | "ZCarriage" | "WorkpieceBlank") {
                fk.lock_joint(&mut b.p, jname);
            }
        }

        // Spin real FabKit SpindleChuck smoothly up to ω = 125.0 rad/s (1193.7 rpm) before t = 0.05 s.
        fk.set_motor(
            &mut b.p,
            "SpindleChuck",
            "Speed",
            FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.04, y1: 125.0 },
        );

        // Apply Kienzle tangential cutting load torque T_c = −25.456 N·m directly onto SpindleChuck.
        let (chuck_pos, chuck_axis) =
            fk.joint_pos_axis(&b.p, "SpindleChuck").unwrap_or(([-0.130, 0.0, 1.02], [1.0, 0.0, 0.0]));
        let cut_trq = b.add(
            "motor_rot",
            "CuttingTorque",
            360.0,
            360.0,
            &[
                ("mode", ch("Torque")),
                ("guide", ch("Free")),
                ("pos", v3(chuck_pos[0], chuck_pos[1], chuck_pos[2])),
                ("axis", v3(chuck_axis[0], chuck_axis[1], chuck_axis[2])),
                ("fn", f(FnSpec::Step { t0: 0.05, y0: 0.0, t1: 0.15, y1: -t_c })),
            ],
        );
        b.con(cut_trq, "rotor", chuck_id, "frame");
        b.con(cut_trq, "stator", base_id, "frame");

        // Feed real FabKit ZCarriage along −X at v_f = f·ω/(2π) = 4.97 mm/s (Δx = −1.74 mm over 0.35 s)
        // against Kienzle axial feed thrust F_f = +381.8 N.
        fk.set_motor(
            &mut b.p,
            "ZCarriage",
            "Position",
            FnSpec::Step { t0: 0.05, y0: 0.0, t1: 0.40, y1: -0.00174 },
        );
        let (zcar_pos, zcar_axis) =
            fk.joint_pos_axis(&b.p, "ZCarriage").unwrap_or(([0.570, 0.5085, 1.215], [1.0, 0.0, 0.0]));
        let feed_load = b.add(
            "motor_lin",
            "FeedThrustLoad",
            640.0,
            360.0,
            &[
                ("mode", ch("Force")),
                ("guide", ch("Free")),
                ("pos", v3(zcar_pos[0], zcar_pos[1], zcar_pos[2])),
                ("axis", v3(zcar_axis[0], zcar_axis[1], zcar_axis[2])),
                ("fn", f(FnSpec::Step { t0: 0.05, y0: 0.0, t1: 0.15, y1: f_f })),
            ],
        );
        b.con(feed_load, "slider", zcar_id, "frame");
        b.con(feed_load, "guide", base_id, "frame");
    } else {
        // Offline fallback: 0D spindle drive + parametric CAD assembly.
        let sp_gnd = b.add("shaft_ground", "SpindleGround", 140.0, 380.0, &[]);
        let sp_drive = b.add(
            "motor_speed",
            "SpindleDrive",
            300.0,
            380.0,
            &[("speed", fc(125.0))],
        );
        let sp_shaft = b.add(
            "shaft",
            "SpindleShaft",
            480.0,
            380.0,
            &[("inertia", n(0.08)), ("speed0", n(125.0))],
        );
        let cut_trq = b.add(
            "applied_torque",
            "CuttingTorque",
            660.0,
            380.0,
            &[(
                "torque",
                f(FnSpec::Step { t0: 0.05, y0: 0.0, t1: 0.15, y1: -t_c }),
            )],
        );
        b.con(sp_drive, "stator", sp_gnd, "shaft");
        b.con(sp_drive, "out", sp_shaft, "shaft");
        b.con(cut_trq, "shaft", sp_shaft, "shaft");

        if let Ok((asm, _)) = build_kit_asset(
            "cnc_slant_bed_lathe",
            SizePreset::Default,
            &BTreeMap::new(),
            Transform3D::from_pos_rpy([0.0, 1.2, 0.0], [0.0; 3]),
        ) {
            b.p.assemblies.push(asm);
        }
    }

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.40;
    s.dt = 2.0e-3;
    s.out_dt = 5.0e-3;
    s.integrator = Integrator::EulerImplicit;
    s.gravity = [0.0; 3];
    s.solver = Some(if LinearSolver::PardisoMkl.available() {
        LinearSolver::PardisoMkl
    } else {
        LinearSolver::SparseQR
    });
    b.p
}
