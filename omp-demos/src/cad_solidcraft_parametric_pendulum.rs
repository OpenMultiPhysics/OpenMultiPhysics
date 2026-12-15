//! Embedded parametric CAD assembly -> OMP Chrono compound pendulum demo.
//!
//! Builds a parametric aluminum pendulum bar with a pivot through-bore using the embedded
//! B-rep kernel (`solidcraft-embed` / `solidcore`, based on SolidCraft), assigns the unified material
//! `al6061_t6`, attaches a revolute joint to ground, runs `convert_assembly_to_project`, and
//! simulates the free gravity swing.

use omp_core::geom::cad_bridge::{self, ConvertOptions};
use omp_core::geom::solidcraft_bridge;
use omp_core::materials::find_builtin_material;
use omp_core::model::{Project, StudyKind};
use omp_cad::{AssemblyJoint, JointKind};
use serde_json::json;
use solidcraft_embed::SolidCraftHost;

pub fn build() -> Project {
    // 1. Author parametric bar with pivot bore in embedded CAD engine (`solidcore` B-rep kernel).
    let mut host = SolidCraftHost::new("PendulumBar");
    let _ = host.add_parameter("bar_len", "400 mm", "mm", "Pendulum bar length");
    let _ = host.add_parameter("bar_w", "40 mm", "mm", "Pendulum bar width");
    let _ = host.add_parameter("bar_t", "20 mm", "mm", "Pendulum bar thickness");
    let _ = host.add_parameter("pivot_r", "6 mm", "mm", "Pivot bore radius");
    // Box centered at [0.20, 0, 0] m (200 mm in CAD mm units) so pivot sits at origin [0,0,0].
    let _ = host.execute(
        "solid.box",
        json!({
            "length": "bar_len",
            "width": "bar_w",
            "height": "bar_t",
            "center": [200.0, 0.0, 0.0],
            "operation": "new",
            "body_name": "PendulumArm"
        }),
    );
    let _ = host.execute(
        "solid.cylinder",
        json!({
            "radius": "pivot_r",
            "height": "bar_t + 10 mm",
            "base": [20.0, 0.0, -15.0],
            "operation": "cut"
        }),
    );

    // 2. Convert the CAD session to an OMP AssemblyAsset with Al 6061-T6 and revolute pivot.
    let mut asm =
        solidcraft_bridge::host_to_assembly_asset(&mut host, "CadPendulum", Some("al6061_t6"));
    if let Some(inst) = asm.instances.first_mut() {
        inst.fixed = false;
    }
    if let Some(arm_id) = asm.instances.first().map(|i| i.id.clone()) {
        asm.joints.push(AssemblyJoint {
            id: "pivot_rev".into(),
            name: "PivotRevolute".into(),
            kind: JointKind::Revolute,
            part_a: None, // world ground
            part_b: arm_id,
            frame_origin: [0.0, 0.0, 0.0],
            axis: [0.0, 0.0, 1.0],
            axis_b: None,
            limits: None,
            motor: None,
            offset_param: None,
            source_mate: "solidcraft:revolute".into(),
        });
    }

    // 3. Convert CAD assembly + E1 material directly into a live OMP Chrono Project.
    let mats = find_builtin_material("al6061_t6").into_iter().collect::<Vec<_>>();
    let mut p = cad_bridge::convert_assembly_to_project(&asm, &mats, &ConvertOptions::default())
        .map(|rep| rep.project)
        .unwrap_or_default();

    p.name = "Parametric CAD Pendulum".into();
    p.description = "Parametric aluminum bar (400×40×20 mm with Ø12 mm bore) authored in the embedded \
         B-rep CAD kernel (`solidcore`), assigned Al 6061-T6 (2700 kg/m³), constrained \
         by a revolute pivot at the origin (Grübler DOF M = 1), and converted into a live Chrono multibody \
         model.\n\n\
         Analytic compound-pendulum check (slender bar L = 0.40 m pivoted at x = 0, released from \
         horizontal under g = 9.81 m/s²): small-angle natural period T_0 = 2π √(I_O / (m g d)) ≈ \
         2π √((2 L)/(3 g)) = 1.036 s (large-angle release from θ_0 = π/2 has elliptic-integral \
         period T = 1.1803 T_0 ≈ 1.223 s). Open Geometry Editor → 1. CAD to edit parameters, \
         sketch/extrude features, or use the ribbon and keyboard shortcuts."
        .into();

    let _ = solidcraft_bridge::expose_solidcraft_params_to_project(&host, &mut p);

    p.study.kind = StudyKind::Transient;
    p.study.t_end = 2.5;
    p.study.dt = 2.0e-3;
    p.study.out_dt = 1.0e-2;
    p.study.gravity = [0.0, -9.81, 0.0];

    // Tidy horizontal layout for human reviewers
    for (idx, c) in p.components.iter_mut().enumerate() {
        c.pos = [120.0 + idx as f32 * 240.0, 200.0];
    }

    p
}
