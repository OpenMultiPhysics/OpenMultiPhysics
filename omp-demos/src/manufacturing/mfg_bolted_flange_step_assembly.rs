use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};
use omp_core::geom::asset_kit::build_kit_asset;
use omp_core::geom::fabkit::{FabKitMergeOpts, merge_fabkit_into_project};
use omp_cad::{SizePreset, Transform3D};
use std::collections::BTreeMap;

/// Width across flats of the M16-class hex nuts drawn on the stud.
const NUT_AF: f64 = 0.027;

/// A hexagonal prism of width `NUT_AF` across flats about the axis through `(x, y)`, from `z0` to `z1`,
/// as three rectangles turned by 60 degrees.
fn hex_prism(x: f64, y: f64, z0: f64, z1: f64) -> [GeomOp; 3] {
    [0.0, 60.0, 120.0].map(|turn| GeomOp::Box {
        center: pv3([x, y, 0.5 * (z0 + z1)]),
        size: pv3([NUT_AF / 3f64.sqrt(), NUT_AF, z1 - z0]),
        rot_deg: pv3([0.0, 0.0, turn]),
    })
}

fn disc(x: f64, y: f64, z0: f64, z1: f64, r: f64) -> GeomOp {
    GeomOp::Cylinder { a: pv3([x, y, z0]), b: pv3([x, y, z1]), radius: pnum(r) }
}

/// Upper washer, nut and thread protrusion cap on the end of the stud. Body frame at the stud end `z = 0.080`;
/// the washer sits on the pipe flange face 21 mm below it.
fn upper_nut_asset() -> GeometryAsset {
    let mut ops = vec![("Washer", Union, disc(0.0, 0.0, -0.021, -0.018, 0.017))];
    for hex in hex_prism(0.0, 0.0, -0.019, 0.0) {
        ops.push(("Hex nut", Union, hex));
    }
    ops.push(("Stud bore", Subtract, disc(0.0, 0.0, -0.022, 0.0, 0.0102)));
    ops.push(("End cap", Union, disc(0.0, 0.0, 0.0, 0.006, 0.0125)));
    cad_csg("FlangeHub", ops)
}

/// Weld-neck mating flange with its eight bolt holes, and the washer and nut under the stud's hole (at +X).
/// Body frame 13 mm below the joint face; the bolt circle radius is 62 mm.
fn mating_flange_asset() -> GeometryAsset {
    let mut ops = vec![
        ("Flange plate", Union, disc(0.0, 0.0, -0.005, 0.013, 0.078)),
        ("Weld neck", Union, disc(0.0, 0.0, -0.037, -0.004, 0.044)),
        ("Pipe bore", Subtract, disc(0.0, 0.0, -0.04, 0.015, 0.030)),
    ];
    for k in 0..8 {
        let phi = f64::from(k) * std::f64::consts::FRAC_PI_4;
        ops.push(("Bolt hole", Subtract, disc(0.062 * phi.cos(), 0.062 * phi.sin(), -0.01, 0.02, 0.0102)));
    }
    ops.push(("Lower washer", Union, disc(0.062, 0.0, -0.008, -0.005, 0.017)));
    for hex in hex_prism(0.062, 0.0, -0.027, -0.007) {
        ops.push(("Lower nut", Union, hex));
    }
    ops.push(("Lower nut bore", Subtract, disc(0.062, 0.0, -0.03, 0.0, 0.0102)));
    cad_csg("LowerMatingFlange", ops)
}

/// Raised-face bolted pipe flange directly aligned with the FabKit OpenUSD SimReady
/// `kit_pipe_with_flanges` spool (offline fallback: parametric `bolted_pipe_flange` CAD assembly),
/// with 3D Hex20 FE bolt shank (`fe_solid`), `bolt_pretension` RBE3 preload/lock, and axial
/// hydrostatic separation load verification against the VDI 2230 / Shigley bolted-joint diagram.
///
/// Analytic check (Shigley's Mechanical Engineering Design; VDI 2230):
/// - 1/8th single-bolt sector of an 8-bolt DN80 raised-face flange: M16 Grade 8.8 steel stud
///   (E = 210 GPa, ν = 0.30, A_b = 14 × 14 mm = 1.96×10⁻⁴ m², grip length L_b = 0.080 m) has
///   axial stiffness k_b = E·A_b / L_b = 514.5 MN/m.
/// - Clamped flange + gasket stack has stiffness k_c = 3·k_b = 1543.5 MN/m, giving exact joint
///   stiffness factor Φ = k_b / (k_b + k_c) = 0.250.
/// - Preload F_0 = 40.0 kN ramps over 0–0.10 s and locks at t_lock = 0.15 s. External axial
///   hydrostatic end-thrust F_ext = 24.0 kN per bolt (192 kN across 8 bolts) ramps over 0.20–0.30 s.
/// - Expected post-load equilibrium:
///   * Final bolt tension: F_b = F_0 + Φ·F_ext = 40.0 + 0.25 × 24.0 = 46.0 kN.
///   * Residual gasket clamping force: F_c = F_0 − (1 − Φ)·F_ext = 40.0 − 0.75 × 24.0 = 22.0 kN > 0.
///   * Joint separation load: F_sep = F_0 / (1 − Φ) = 53.33 kN per bolt (safety factor 2.22).
///
/// Modelling note: `FlangeGasketStack` is a lumped spring with its second end on ground, which
/// stands for the rigid lower flange ring anchored at the nut face (z = 0); the clamped members are
/// not meshed. The FabKit pipe spool and flange ring are fixed visual scenery and carry no load, so
/// only the bolt shank, the hub and the spring determine the joint-diagram result.
pub fn build() -> Project {
    let mut b = B::new(
        "Bolted raised-face pipe flange - pretension and joint diagram",
        "Single-bolt 1/8th-sector FE model of an 8-bolt DN80 raised-face pipe flange aligned \
         directly on the bolt circle of the vertical `kit_pipe_with_flanges` flanged pipe spool \
         and its mating lower flange ring (offline fallback: parametric `bolted_pipe_flange` CAD \
         assembly). An M16 Grade 8.8 steel stud shank (14 × 14 mm equivalent tensile area \
         A_b = 1.96×10⁻⁴ m², grip L_b = 0.080 m, E = 210 GPa, k_b = E·A_b/L_b = 514.5 MN/m, \
         quadratic Hexa 20 corotational) spans the flange joint plane at z = 0.040 m and is split \
         into `BoltLower` (clamped at the lower nut face) and `BoltUpper` (capped by the guided \
         `FlangeHub` bolt-head body). The `BoltPreload` (`bolt_pretension`) RBE3 section ramps the \
         preload to F_0 = 40.0 kN (0–0.10 s) and locks the grip elongation at t_lock = 0.15 s. The \
         clamped flange and elastomeric gasket stack is represented by `FlangeGasketStack` \
         (k_c = 3·k_b = 1543.5 MN/m, so Φ = k_b/(k_b + k_c) = 0.250; one end is on ground, standing for the \
         rigid lower flange ring; the clamped members are not meshed and the FabKit spool is scenery). From 0.20 to 0.30 s, an \
         axial hydrostatic pressure thrust F_ext = 24.0 kN per bolt pulls the flange hub upward. \
         Analytic check (VDI 2230 / Shigley joint diagram): bolt force rises from 40.0 kN to \
         F_b = F_0 + Φ·F_ext = 46.0 kN, residual gasket clamping force drops from 40.0 kN to \
         F_c = F_0 − (1 − Φ)·F_ext = 22.0 kN (leak-tight), and gasket separation requires \
         F_sep = F_0/(1 − Φ) = 53.33 kN per bolt (separation factor of safety 2.22).",
    );

    b.note(
        60.0,
        60.0,
        "DN80 8-bolt pipe flange sector: F_0 = 40 kN preload (Φ = 0.25) + 24 kN axial load -> F_b = 46.0 kN, gasket clamp F_c = 22.0 kN (F_sep = 53.3 kN).",
    );

    let e_mod = 2.1e11;
    let a_b = 0.014 * 0.014;
    let l_b = 0.080;
    let k_b = e_mod * a_b / l_b; // 514.5 MN/m
    let k_c = 3.0 * k_b; // 1543.5 MN/m -> Phi = 0.25

    let bolt_half = |b: &mut B, name: &str, x: f32| {
        b.add(
            "fe_solid",
            name,
            x,
            260.0,
            &[
                ("element", ch("Hexa 20 (corotational)")),
                ("E", n(e_mod)),
                ("nu", n(0.30)),
                ("rho", n(7850.0)),
                ("beta", n(1e-5)),
                ("gravity", no()),
            ],
        )
    };

    let lower = bolt_half(&mut b, "BoltLower", 240.0);
    let upper = bolt_half(&mut b, "BoltUpper", 600.0);

    b.set_geom_mesh(
        lower,
        solid_box_asset(
            [0.0, 0.0, 0.0],
            [0.014, 0.014, 0.040],
            vec![
                plane_iface("nut_face", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                plane_iface("cut", [0.0, 0.0, 0.040], [0.0, 0.0, 1.0]),
            ],
            0.014,
        ),
        ElemShape::Hex20,
        0.014,
        0.014,
        1.3,
    );
    b.set_geom_mesh(
        upper,
        solid_box_asset(
            [0.0, 0.0, 0.040],
            [0.014, 0.014, 0.080],
            vec![
                plane_iface("cut", [0.0, 0.0, 0.040], [0.0, 0.0, 1.0]),
                plane_iface("head_face", [0.0, 0.0, 0.080], [0.0, 0.0, 1.0]),
            ],
            0.014,
        ),
        ElemShape::Hex20,
        0.014,
        0.014,
        1.3,
    );

    b.fix(lower, "nut_face", 80.0, 260.0);

    let preload = b.add(
        "bolt_pretension",
        "BoltPreload",
        420.0,
        260.0,
        &[
            ("force", n(4.0e4)),
            ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.10, y1: 1.0 })),
            ("t_lock", n(0.15)),
            ("axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    b.con(preload, "a", lower, "cut");
    b.con(preload, "b", upper, "cut");

    let hub = b.add(
        "body",
        "FlangeHub",
        780.0,
        260.0,
        // mass 2.5 kg with the inertia of a 28 mm x 14 mm disc, centred 1 mm above the stud end
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(2.5)),
            ("com", v3(0.0, 0.0, 0.001)),
            ("inertia", v3(1.633e-4, 1.633e-4, 2.45e-4)),
            ("pos", v3(0.007, 0.007, 0.080)),
        ],
    );
    b.set_geom(hub, upper_nut_asset());
    if let Some(c) = b.p.comp_mut(hub) {
        c.material = Some("steel_aisi304".into());
    }
    b.con(upper, "head_face", hub, "frame");

    let guide = b.add(
        "prismatic",
        "FlangeGuide",
        780.0,
        420.0,
        &[
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.007, 0.007, 0.080)),
            ("axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    b.con(guide, "A", hub, "frame");

    let gasket_stack = b.add(
        "tsda",
        "FlangeGasketStack",
        960.0,
        420.0,
        &[
            ("pt_mode", ch("Absolute")),
            ("pa", v3(0.007, 0.007, 0.080)),
            ("pb", v3(0.007, 0.007, 0.0)),
            ("k", n(k_c)),
            ("c", n(4.0e4)),
            ("l0", n(-1.0)),
        ],
    );
    b.con(gasket_stack, "A", hub, "frame");

    let thrust = b.add(
        "force",
        "HydrostaticThrust",
        960.0,
        260.0,
        &[
            ("dir", v3(0.0, 0.0, 2.4e4)),
            ("point", v3(0.007, 0.007, 0.080)),
            ("fn", f(FnSpec::Step { t0: 0.20, y0: 0.0, t1: 0.30, y1: 1.0 })),
        ],
    );
    b.con(thrust, "to", hub, "frame");

    // Load FabKit OpenUSD SimReady flanged pipe spool rotated upright (-90 deg about Y) so its
    // lower raised-face flange sits flush on the bolt mid-plane z = 0.040 m with the +X bolt-circle
    // hole (R_bc = 0.062 m from pipe centerline X = -0.055, Y = 0.007) directly concentric with
    // the FE bolt stud at (0.007, 0.007, 0..0.080).
    let pipe_loaded = merge_fabkit_into_project(
        &mut b.p,
        "kit_pipe_with_flanges",
        &FabKitMergeOpts {
            pos: [0.022, 0.007, 0.290],
            rot_deg: [0.0, -90.0, 0.0],
            canvas_origin: [240.0, 120.0],
            fix_root: Some(true),
            ..Default::default()
        },
    )
    .is_some();

    if pipe_loaded {
        // Mating lower flange ring seated flush below the z = 0.040 m gasket plane.
        let mating = b.add(
            "body",
            "LowerMatingFlange",
            440.0,
            120.0,
            &[
                ("fixed", yes()),
                ("mass_mode", ch("Given mass and inertia")),
                ("mass", n(4.0)),
                ("inertia", v3(0.02, 0.02, 0.04)),
                ("pos", v3(-0.055, 0.007, 0.027)),
            ],
        );
        b.set_geom(mating, mating_flange_asset());
        if let Some(c) = b.p.comp_mut(mating) {
            c.material = Some("steel_s355".into());
        }
    } else {
        let mut ov = BTreeMap::new();
        ov.insert("pipe_od".into(), 0.089);
        ov.insert("bolt_count".into(), 8.0);
        if let Ok((asm, _)) = build_kit_asset(
            "bolted_pipe_flange",
            SizePreset::Default,
            &ov,
            Transform3D::from_pos_rpy([-0.055, 0.007, 0.040], [0.0; 3]),
        ) {
            b.p.assemblies.push(asm);
        }
    }

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.40;
    s.dt = 1e-3;
    s.out_dt = 5e-3;
    s.integrator = Integrator::EulerImplicit;
    s.gravity = [0.0; 3];
    s.solver = Some(if LinearSolver::PardisoMkl.available() {
        LinearSolver::PardisoMkl
    } else {
        LinearSolver::SparseQR
    });
    b.p
}
