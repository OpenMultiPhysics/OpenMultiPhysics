use crate::prelude::*;
use omp_core::geom::asset_kit::build_kit_asset;
use omp_core::geom::fabkit::{FabKitMergeOpts, merge_fabkit_into_project};
use omp_cad::{SizePreset, Transform3D};
use std::collections::BTreeMap;

/// Large-format polymer pellet extrusion printer (`pellet_extrusion_printer` FabKit OpenUSD
/// SimReady rigid-body/joint hierarchy, with offline fallback to parametric
/// `pellet_extrusion_printer`) with a PID-regulated heated aluminum build bed thermal network
/// coupled two-way to a 3D thermo-elastic extruded polymer bar (`fe_solid`, Hexa 8 corotational),
/// predicting cooling-induced upward corner-lift warpage (Case 0 open ambient air vs Case 1
/// heated enclosure).
///
/// Analytic checks (Wang et al. 2007; Armillotta et al. 2018; Euler–Bernoulli thermal curvature):
/// - Extruded glass-filled ABS/PETG beam (L = 0.40 m, W = 0.06 m, h = 0.04 m, E = 2.8 GPa,
///   ν = 0.36, ρ = 1150 kg/m³, k = 0.25 W/(m·K), c_p = 1400 J/(kg·K), α = 7.0×10⁻⁵ K⁻¹)
///   starts at T_0 = 413.15 K (140 °C solidification/glass-transition onset), anchored at x = 0
///   (centerline bed adhesion) while free to curl at x = 0.40 m.
/// - Articulated FabKit gantry (`Bridge` 140.6 kg in X, `HeadCarriage` 18.0 kg in Y, `ZColumn`
///   133.0 kg plunging first to z = 0.042 m — 2 mm above the top extruded layer) rasters smoothly
///   across the 400 × 60 mm polymer bar on the printer's `BuildPlate` surface aligned at z = 0.
/// - Because the PID-regulated heated bed (T_bed = 383.15 K = 110 °C through thermal pad
///   R = 1.5 K/W) keeps the part underside warmer than the exposed top face cooled by chamber
///   convection (h = 45 W/(m²·K)) and radiation (ε = 0.90), the positive through-thickness
///   gradient ΔT = T_bot − T_top > 0 induces upward (+Z) thermal curvature κ = α·ΔT / h and
///   free-corner lift:
///     δ_z = +α·ΔT·L² / (2·h) = +0.140 mm/K · (T_bot − T_top).
///   This is the linear-gradient scale. The run lasts 120 s, far shorter than the through-thickness
///   diffusion time h²/α_th = 0.04² / (0.25 / (1150·1400)) ≈ 1.0×10⁴ s, so the gradient is a
///   transient one near the top face and the run reports a transient tip lift (about 5.6 mm in
///   Case 0 at t = 120 s) rather than the steady value; only the sign, the ordering of the cases
///   and the > 60% reduction are checked.
/// - Parametric cases compare:
///   * Case 0 (Open ambient frame: T_bed = 383.15 K, T_air = 293.15 K): steep top-surface cooling
///     creates a strong positive gradient ΔT = T_bot − T_top > 0 and pronounced upward (+Z) corner
///     curl (`TipWarpProbe | area mean displacement z > 0`).
///   * Case 1 (Heated enclosure: T_bed = 383.15 K, T_air = 363.15 K): warming the chamber air
///     from 20 °C to 90 °C cuts the through-thickness gradient and upward corner-lift warpage by
///     > 60% while `BedPID` actively regulates `BedHeater` (~225 W steady).
pub fn build() -> Project {
    let mut b = B::new(
        "Large-format pellet extrusion - heated bed cooling and polymer warpage (cases)",
        "Coupled heated-bed thermal network and 3D thermo-elastic polymer warpage model built on \
         the articulated FabKit `pellet_extrusion_printer` OpenUSD SimReady rigid-body hierarchy \
         (offline fallback: parametric `pellet_extrusion_printer`). The printer bed sits at z = 0 \
         under the polymer bar; `ZColumn` (133.0 kg) lowers first (0..4 s) to 2 mm above the top \
         layer (z = 0.042 m) before `Bridge` (X, 140.6 kg) and `HeadCarriage` (Y, 18.0 kg) execute \
         smooth raster passes across the 400 × 60 mm footprint. Left lane: PID-controlled heated \
         aluminum build bed (`BedHeater` up to 3 kW, `HeatedBed` C = 8000 J/K, `BedLoss` to \
         ambient air, `BedPID` holding T_bed = 383.15 K = 110 °C) conducting heat through \
         `BedContact` (R = 1.5 K/W) into the bottom face of the 400 × 60 × 40 mm pellet-extruded \
         polymer part (`PrintedPart`, Hexa 8 corotational thermo-elastic, E = 2.8 GPa, ν = 0.36, \
         ρ = 1150 kg/m³, k = 0.25 W/(m·K), c_p = 1400 J/(kg·K), α = 7.0×10⁻⁵ K⁻¹, starting at \
         solidification onset T_0 = 413.15 K). The exposed top face cools by chamber convection \
         (`ChamberAir`, h = 45 W/(m²·K) at `[T_air]`) and radiation (ε = 0.90), keeping \
         T_bot > T_top so thermal shrinkage curls the free end UPWARD (+Z) off the bed. Parametric \
         cases compare Case 0 (open frame, 293 K ambient air) against Case 1 (heated 363 K \
         enclosure). Analytic check (Wang et al. 2007; Armillotta et al. 2018): upward bending \
         sensitivity is δ_z / ΔT = +α·L²/(2·h) = +0.140 mm/K of (T_bot − T_top), and heating the \
         enclosure in Case 1 cuts upward corner-lift warpage (`TipWarpProbe | area mean \
         displacement z > 0`) by > 60% (transient 120 s run, far shorter than the ~1e4 s \
         through-thickness diffusion time, so δ_z/ΔT is a scale, not the reported value). The surrounding printer frame and rastering gantry move \
         as synchronized kinematic scenery and do not apply mechanical loads to the FE polymer bar.",
    );

    b.note(
        40.0,
        -40.0,
        "Large-format polymer pellet extrusion (400 × 60 × 40 mm, α = 70 µm/(m·K)): articulated FabKit gantry + PID heated bed (383 K) <-> thermo-elastic PrintedPart (Case 0 open 293 K air vs Case 1 heated 363 K chamber -> upward +Z curl).",
    );

    // ------------------------------------------------------------------ 1. PID-Regulated Heated Build Bed Network
    let heater = b.add("th_heat_source", "BedHeater", 80.0, 220.0, &[("P", fc(0.0))]);
    let bed = b.add(
        "th_mass",
        "HeatedBed",
        260.0,
        220.0,
        &[("c", n(8000.0)), ("T0", Value::Param("T_bed".into()))],
    );
    let bed_loss = b.add(
        "th_convection",
        "BedLoss",
        260.0,
        360.0,
        &[("h", n(10.0)), ("area", n(0.25)), ("Tf", fc(293.15))],
    );
    let bed_contact = b.add(
        "th_conduction",
        "BedContact",
        440.0,
        220.0,
        &[("mode", ch("Thermal resistance")), ("r", n(1.50))],
    );
    b.add(
        "ctl_pid",
        "BedPID",
        80.0,
        360.0,
        &[
            ("meas", txt("HeatedBed | temperature")),
            ("sp", Value::Param("T_bed".into())),
            ("target", txt("BedHeater | P")),
            ("kp", n(400.0)),
            ("ki", n(20.0)),
            ("kd", n(0.0)),
            ("u_min", n(0.0)),
            ("u_max", n(3000.0)),
        ],
    );

    // ------------------------------------------------------------------ 2. 3D Thermo-Elastic Polymer Extrusion Part
    let part = b.add(
        "fe_solid",
        "PrintedPart",
        640.0,
        220.0,
        &[
            ("physics", ch("Thermo-elastic (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("E", n(2.8e9)),
            ("nu", n(0.36)),
            ("rho", n(1150.0)),
            ("k", n(0.25)),
            ("cp", n(1400.0)),
            ("alpha", n(7.0e-5)),
            ("T0", n(413.15)),
            ("gravity", no()),
        ],
    );
    b.set_geom_mesh(
        part,
        solid_box_asset(
            [0.0, 0.0, 0.0],
            [0.40, 0.06, 0.04],
            vec![
                plane_iface("root", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                plane_iface("bottom", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                plane_iface("top", [0.0, 0.0, 0.04], [0.0, 0.0, 1.0]),
                plane_iface("tip", [0.40, 0.0, 0.0], [1.0, 0.0, 0.0]),
            ],
            0.013,
        ),
        ElemShape::Hex8,
        0.013,
        0.013,
        1.3,
    );

    b.fix(part, "root", 640.0, 380.0);

    let chamber_air = b.add(
        "convection_bc",
        "ChamberAir",
        560.0,
        60.0,
        &[("h", n(45.0)), ("Tinf", Value::Param("T_air".into()))],
    );
    let top_rad = b.add(
        "radiation_bc",
        "ChamberRad",
        740.0,
        60.0,
        &[("emissivity", n(0.90)), ("Tenv", Value::Param("T_air".into()))],
    );
    let tip_probe = b.add("point_probe", "TipWarpProbe", 880.0, 220.0, &[]);

    b.con(heater, "node", bed, "node");
    b.con(bed_loss, "surface", bed, "node");
    b.con(bed_contact, "a", bed, "node");
    b.con(bed_contact, "b", part, "bottom");
    b.con(chamber_air, "surface", part, "top");
    b.con(top_rad, "surface", part, "top");
    b.con(tip_probe, "at", part, "tip");

    // Merge real FabKit large-format pellet extrusion printer aligned so `BuildPlate` top
    // (local z = 0.611) sits at z = 0 and the `ZColumn` nozzle (local (-0.270, -0.1393, 1.599))
    // starts over (0.0, 0.030) on the 0.40 × 0.06 m polymer bar.
    if let Some(fk) = merge_fabkit_into_project(
        &mut b.p,
        "pellet_extrusion_printer",
        &FabKitMergeOpts {
            pos: [0.2700, 0.1693, -0.611],
            canvas_origin: [60.0, 520.0],
            fix_root: Some(true),
            ..Default::default()
        },
    ) {
        // Lock energy-chain / auxiliary joints while driving Bridge (X), HeadCarriage (Y), ZColumn (Z).
        for jname in fk.joints.keys() {
            if !matches!(jname.as_str(), "Bridge" | "HeadCarriage" | "ZColumn") {
                fk.lock_joint(&mut b.p, jname);
            }
        }

        // Plunge ZColumn first (0..4 s) from Z_min = 0.988 m down -0.946 m to Z_min = 0.042 m
        // (2 mm directly above the top extruded layer at Z = 0.040 m), then raster Bridge (X: 0..0.40 m)
        // and HeadCarriage (Y: ±0.025 m) smoothly across the polymer bar.
        fk.set_motor(
            &mut b.p,
            "ZColumn",
            "Position",
            FnSpec::Table {
                pts: vec![[0.0, 0.0], [4.0, -0.946], [120.0, -0.946]],
            },
        );
        fk.set_motor(
            &mut b.p,
            "Bridge",
            "Position",
            FnSpec::Table {
                pts: vec![
                    [0.0, 0.0],
                    [4.0, 0.0],
                    [28.0, 0.40],
                    [52.0, 0.0],
                    [76.0, 0.40],
                    [100.0, 0.0],
                    [120.0, 0.40],
                ],
            },
        );
        fk.set_motor(
            &mut b.p,
            "HeadCarriage",
            "Position",
            FnSpec::Table {
                pts: vec![
                    [0.0, 0.0],
                    [28.0, 0.0],
                    [32.0, 0.025],
                    [52.0, 0.025],
                    [56.0, -0.025],
                    [76.0, -0.025],
                    [80.0, 0.025],
                    [100.0, 0.025],
                    [104.0, 0.0],
                    [120.0, 0.0],
                ],
            },
        );
    } else if let Ok((asm, _)) = build_kit_asset(
        "pellet_extrusion_printer",
        SizePreset::Default,
        &BTreeMap::new(),
        Transform3D::from_pos_rpy([0.0, 1.2, 0.0], [0.0; 3]),
    ) {
        // Offline fallback when local FabKit OpenUSD cache is absent.
        b.p.assemblies.push(asm);
    }

    b.p.cases.cases = vec![
        Case { name: "Open ambient frame (383 K bed, 293 K air)".into(), active: true },
        Case { name: "Heated enclosure (383 K bed, 363 K air)".into(), active: true },
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "T_bed".into(),
            unit: "K".into(),
            description: "heated build-bed setpoint temperature".into(),
            values: vec![383.15, 383.15],
        },
        CaseParam {
            name: "T_air".into(),
            unit: "K".into(),
            description: "build chamber ambient air temperature".into(),
            values: vec![293.15, 363.15],
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 120.0;
    s.dt = 2.0;
    s.out_dt = 2.0;
    s.integrator = Integrator::EulerImplicit;
    s.max_iters = 20;
    s.tol = 1e-6;
    s.gravity = [0.0; 3];
    s.solver = Some(if LinearSolver::PardisoMkl.available() {
        LinearSolver::PardisoMkl
    } else {
        LinearSolver::SparseQR
    });
    b.p
}
