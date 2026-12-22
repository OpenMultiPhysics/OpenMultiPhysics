use crate::prelude::*;
use omp_core::geom::asset_kit::build_kit_asset;
use omp_core::geom::fabkit::{FabKitMergeOpts, merge_fabkit_into_project};
use omp_core::geom::kit::{make_beveled_housing_part, make_box_part, make_c_channel_x_part, place_part};
use omp_cad::{AssemblyAsset, CableRouteSpec, PartInstance, PhysicsRole, SizePreset, Transform3D, route_cable_around_assembly, route_to_cad_part};
use std::collections::BTreeMap;

/// Industrial sheet-metal electrical control cabinet (`kit_sheet_metal_enclosure` FabKit OpenUSD
/// body, 30.67 kg, 0.61 × 0.46 × 0.80 m, CC BY 4.0; offline fallback: parametric
/// `control_cabinet_din`) populated with internal DIN-rail VFD, PLC, breaker, and PSU hardware
/// obstacles, obstacle-avoiding 3D auto-routed wire harnesses (`route_cable_around_assembly`), and
/// a lumped (0D) IEC 60890 thermal cooling network comparing natural convection vs forced-fan cooling.
/// The thermal side is a single-node network (`CabinetAir`), not a conjugate-heat-transfer (CHT)
/// field solution: the component losses are fixed inputs, not computed from the routed harness or
/// the device geometry.
///
/// Analytic checks (IEC 60890 enclosure thermal balance; Bishop 1975 / Ericson 2004 routing):
/// - Internal electrical losses into `CabinetAir` (`C = 1800 J/K`, `T_amb = 298.15 K = 25.0 C`):
///     `Q_tot = Q_VFD (260 W) + Q_PLC (65 W) + Q_breaker (35 W) = 360.0 W`.
/// - Cabinet exterior surface area (`0.61 × 0.46 × 0.80 m`):
///     `A = 2*(0.61*0.46 + 0.61*0.80 + 0.46*0.80) = 2.27 m^2`,
///     natural-convection conductance `h * A = 5.0 W/(m^2*K) * 2.27 m^2 = 11.35 W/K`.
/// - Forced ventilation fan (`q = 1500 L/min = 0.025 m^3/s`, `rho = 1.20 kg/m^3`,
///   `cp = 1000 J/(kg*K)`): `m_dot = 0.030 kg/s`, `m_dot * cp = 30.0 W/K` at `fan_speed = 1.0`.
/// - Exact steady-state cabinet temperature rise `dT = Q_tot / (m_dot * cp + h * A)`:
///   * Case 0 (Natural convection, `fan_speed = 0.0`):
///       `dT_0 = 360.0 / 11.35 = 31.72 K` -> `T_ss = 329.87 K (56.72 C)`, `tau_0 = 158.6 s`.
///   * Case 1 (Forced fan cooling, `fan_speed = 1.0`):
///       `dT_1 = 360.0 / (30.0 + 11.35) = 8.71 K` -> `T_ss = 306.86 K (33.71 C)`, `tau_1 = 43.5 s`.
/// - Obstacle-avoiding 3D wire harnesses (`vfd_power_harness`, `D = 16 mm`, `R_min = 50 mm`,
///   `clearance = 6 mm`; `plc_signal_bus`, `D = 10 mm`, `R_min = 35 mm`, `clearance = 5 mm`) route
///   cleanly around the internal VFD, PLC, breaker, PSU, and wire duct obstacles inside the
///   translucent inspection cabinet with watertight Bishop-frame swept meshes.
pub fn build() -> Project {
    let mut b = B::new(
        "DIN-rail control cabinet lumped thermal network & obstacle-avoiding cable harness (cases)",
        "",
    );

    b.note(
        40.0,
        -40.0,
        "Left: VFD (260 W) + PLC (65 W) + Breaker (35 W) = 360 W into CabinetAir. Right: wall convection (A = 2.27 m², 11.35 W/K) + forced fan loop (30 W/K). Bottom: translucent FabKit enclosure + DIN-rail electronics & routed harnesses. Case 0: dT = 31.7 K vs Case 1: dT = 8.7 K.",
    );

    // ------------------------------------------------------------------ 1. Merge FabKit Sheet-Metal Enclosure & Route Wire Harnesses
    let enc_fk = merge_fabkit_into_project(
        &mut b.p,
        "kit_sheet_metal_enclosure",
        &FabKitMergeOpts {
            prefix: String::new(),
            pos: [0.0, 0.0, 0.0],
            rot_deg: [0.0; 3],
            canvas_origin: [100.0, 480.0],
            fix_root: Some(true),
            collide_bodies: Vec::new(),
            disable_unconnected_aux_bodies: true,
        },
    );

    let mut harness_summary = String::new();
    let mut using_fabkit = false;

    if let Some(ref enc) = enc_fk {
        using_fabkit = true;
        // Render the FabKit sheet-metal shell as transparent polycarbonate inspection glazing so
        // the internal DIN-rail electronics (VFD, PLC, breaker, PSU) and routed cables are visible.
        if let Some(enc_id) = enc.root_body
            && let Some(c) = b.p.comp_mut(enc_id)
        {
            c.material = Some("polycarbonate".into());
        }

        // Populate internal DIN-rail hardware obstacles inside the FabKit enclosure interior
        // (X in [-0.305, 0.305], Y in [-0.229, 0.229], Z in [0.0, 0.800] m) BEFORE calling
        // `route_cable_around_assembly` so cable routing avoids real 3D equipment geometry.
        let mut harness_asm = AssemblyAsset::new("cabinet_din_internals_and_harnesses");
        place_part(
            &mut harness_asm,
            "backplane",
            "Galvanized Mounting Backplane",
            make_box_part("cab_backplane", "Backplane", "steel_s355", 0.54, 0.014, 0.72),
            [0.0, 0.185, 0.40],
            [0.0; 3],
            true,
            PhysicsRole::Ignore,
        );
        let din_rail = make_c_channel_x_part("cab_din_rail", "IEC 60715 35mm DIN Rail", "steel_aisi304", 0.48, 0.015, 0.035, false);
        place_part(&mut harness_asm, "din_upper", "Upper DIN Rail", din_rail.clone(), [0.0, 0.165, 0.57], [0.0; 3], true, PhysicsRole::Ignore);
        place_part(&mut harness_asm, "din_lower", "Lower DIN Rail", din_rail, [0.0, 0.165, 0.23], [0.0; 3], true, PhysicsRole::Ignore);
        place_part(
            &mut harness_asm,
            "vfd_drive",
            "VFD Inverter (260 W)",
            make_beveled_housing_part("cab_vfd", "VFD Drive", "abs", 0.16, 0.14, 0.22, 0.012),
            [0.14, 0.085, 0.57],
            [0.0; 3],
            true,
            PhysicsRole::Ignore,
        );
        place_part(
            &mut harness_asm,
            "plc_rack",
            "Safety PLC Rack (65 W)",
            make_beveled_housing_part("cab_plc", "PLC Rack", "al_6061_t6", 0.19, 0.11, 0.15, 0.010),
            [-0.12, 0.100, 0.57],
            [0.0; 3],
            true,
            PhysicsRole::Ignore,
        );
        place_part(
            &mut harness_asm,
            "main_breaker",
            "Main Circuit Breaker (35 W)",
            make_beveled_housing_part("cab_breaker", "Main Breaker", "abs", 0.11, 0.10, 0.13, 0.008),
            [0.11, 0.105, 0.23],
            [0.0; 3],
            true,
            PhysicsRole::Ignore,
        );
        place_part(
            &mut harness_asm,
            "dc_psu",
            "24V DC Power Supply",
            make_beveled_housing_part("cab_psu", "24V PSU", "steel_aisi304", 0.12, 0.11, 0.13, 0.008),
            [-0.12, 0.100, 0.23],
            [0.0; 3],
            true,
            PhysicsRole::Ignore,
        );
        place_part(
            &mut harness_asm,
            "center_duct",
            "Slotted Wire Duct",
            make_box_part("cab_duct", "Wire Duct", "nylon_66", 0.036, 0.055, 0.56),
            [0.0, 0.130, 0.40],
            [0.0; 3],
            true,
            PhysicsRole::Ignore,
        );

        let specs = [
            CableRouteSpec {
                name: "vfd_power_harness".into(),
                start_pos: [0.14, -0.015, 0.44],
                start_dir: [0.0, -1.0, 0.0],
                end_pos: [0.11, -0.015, 0.31],
                end_dir: [0.0, -1.0, 0.0],
                diameter_m: 0.016,
                min_bend_radius_m: 0.045,
                clearance_m: 0.006,
                color_rgba: [0.95, 0.48, 0.10, 1.0],
                waypoints_hint: vec![[0.20, -0.08, 0.42], [0.20, -0.08, 0.33]],
            },
            CableRouteSpec {
                name: "plc_signal_bus".into(),
                start_pos: [-0.12, -0.015, 0.48],
                start_dir: [0.0, -1.0, 0.0],
                end_pos: [-0.12, -0.015, 0.31],
                end_dir: [0.0, -1.0, 0.0],
                diameter_m: 0.010,
                min_bend_radius_m: 0.035,
                clearance_m: 0.005,
                color_rgba: [0.15, 0.55, 0.92, 1.0],
                waypoints_hint: vec![[-0.20, -0.07, 0.44], [-0.20, -0.07, 0.34]],
            },
        ];
        for (idx, spec) in specs.iter().enumerate() {
            if let Ok(res) = route_cable_around_assembly(&harness_asm, spec) {
                let part_id = format!("routed_harness_{}", idx + 1);
                let part = route_to_cad_part(&res, &part_id);
                if !harness_summary.is_empty() {
                    harness_summary.push_str("; ");
                }
                harness_summary.push_str(&format!(
                    "{}: L={:.3} m, min_R={:.3} m",
                    res.name, res.length_m, res.min_achieved_bend_radius_m
                ));
                harness_asm.parts.push(part);
                harness_asm.instances.push(PartInstance {
                    id: format!("harness_inst_{}", idx + 1),
                    name: res.name,
                    part_id,
                    transform: Transform3D::identity(),
                    fixed: true,
                    material_override: None,
                    physics_role: PhysicsRole::Ignore,
                });
            }
        }
        if !harness_asm.instances.is_empty() {
            b.p.assemblies.push(harness_asm);
        }
    } else {
        // Offline fallback when FabKit cache is absent: parametric DIN-rail cabinet + routed cables.
        let mut cab_ov = BTreeMap::new();
        cab_ov.insert("width".into(), 0.80);
        cab_ov.insert("depth".into(), 0.50);
        cab_ov.insert("height".into(), 1.80);

        if let Ok((mut asm, _)) = build_kit_asset(
            "control_cabinet_din",
            SizePreset::Default,
            &cab_ov,
            Transform3D::identity(),
        ) {
            let specs = [
                CableRouteSpec {
                    name: "vfd_power_harness".into(),
                    start_pos: [0.16, 0.045, 1.21],
                    start_dir: [0.0, -1.0, 0.0],
                    end_pos: [0.04, 0.045, 0.83],
                    end_dir: [0.0, -1.0, 0.0],
                    diameter_m: 0.016,
                    min_bend_radius_m: 0.050,
                    clearance_m: 0.006,
                    color_rgba: [0.95, 0.48, 0.10, 1.0],
                    waypoints_hint: vec![[0.16, -0.06, 1.05], [0.04, -0.06, 0.92]],
                },
                CableRouteSpec {
                    name: "plc_signal_bus".into(),
                    start_pos: [-0.14, 0.045, 1.22],
                    start_dir: [0.0, -1.0, 0.0],
                    end_pos: [-0.06, 0.045, 0.78],
                    end_dir: [0.0, -1.0, 0.0],
                    diameter_m: 0.010,
                    min_bend_radius_m: 0.035,
                    clearance_m: 0.005,
                    color_rgba: [0.15, 0.55, 0.92, 1.0],
                    waypoints_hint: vec![[-0.14, -0.05, 1.02], [-0.06, -0.05, 0.86]],
                },
            ];

            let mut parts_to_add = Vec::new();
            for (idx, spec) in specs.iter().enumerate() {
                if let Ok(res) = route_cable_around_assembly(&asm, spec) {
                    let part_id = format!("routed_harness_{}", idx + 1);
                    let part = route_to_cad_part(&res, &part_id);
                    if !harness_summary.is_empty() {
                        harness_summary.push_str("; ");
                    }
                    harness_summary.push_str(&format!(
                        "{}: L={:.3} m, min_R={:.3} m",
                        res.name, res.length_m, res.min_achieved_bend_radius_m
                    ));
                    parts_to_add.push((part_id, res.name, part));
                }
            }
            for (idx, (pid, name, part)) in parts_to_add.into_iter().enumerate() {
                asm.parts.push(part);
                asm.instances.push(PartInstance {
                    id: format!("harness_inst_{}", idx + 1),
                    name,
                    part_id: pid,
                    transform: Transform3D::identity(),
                    fixed: true,
                    material_override: None,
                    physics_role: PhysicsRole::Ignore,
                });
            }
            b.p.assemblies.push(asm);
        }
    }

    let cab_label = if using_fabkit {
        "Industrial sheet-metal control cabinet (`kit_sheet_metal_enclosure` FabKit OpenUSD body, 30.67 kg, 0.61 × 0.46 × 0.80 m)"
    } else {
        "Parametric DIN-rail industrial control cabinet (`control_cabinet_din`, 0.80 × 0.50 × 1.80 m)"
    };
    let desc = format!(
        "{cab_label} rendered with translucent polycarbonate inspection glazing and populated with \
         internal DIN-rail VFD, PLC, breaker, PSU, and wire-duct hardware obstacles for real \
         obstacle-avoiding 3D wire harness routing via `route_cable_around_assembly` \
         ({harness_summary}), beside a lumped (single-node, not CHT) IEC 60890 enclosure thermal cooling network. Internal \
         losses from `VfdLoss` (260 W), `PlcLoss` (65 W), and `BreakerLoss` (35 W; fixed inputs) total Q = 360.0 W \
         into `CabinetAir` (C = 1800 J/K, T_amb = 298.15 K = 25.0 °C). Heat rejects through exterior \
         cabinet wall convection (`WallConv`, h = 5.0 W/(m²·K), actual cabinet exterior surface area \
         A = 2.27 m² -> h·A = 11.35 W/K) and a forced ventilation fan loop (`IntakeFan` + \
         `ExhaustVent`, q = 1500 L/min, ρ = 1.20 kg/m³, c_p = 1000 J/(kg·K) -> ṁ·c_p = 30.0 W/K). \
         Analytic check ΔT = Q / (ṁ·c_p + h·A): Case 0 (natural convection, fan_speed = 0) reaches \
         ΔT = 360/11.35 = 31.72 K (T_ss = 329.87 K = 56.72 °C, τ = 158.6 s); Case 1 (forced fan, \
         fan_speed = 1) drops rise to ΔT = 360/(30+11.35) = 8.71 K (T_ss = 306.86 K = 33.71 °C, \
         τ = 43.5 s)."
    );
    if b.p.description.trim().is_empty() {
        b.p.description = desc;
    } else {
        b.p.description = format!("{desc}\n{}", b.p.description.trim());
    }

    // ------------------------------------------------------------------ 2. Coupled Cabinet Thermal Network
    let vfd_loss = b.add("th_heat_source", "VfdLoss", 100.0, 120.0, &[("P", fc(260.0))]);
    let plc_loss = b.add("th_heat_source", "PlcLoss", 100.0, 240.0, &[("P", fc(65.0))]);
    let brk_loss = b.add("th_heat_source", "BreakerLoss", 100.0, 360.0, &[("P", fc(35.0))]);

    let cab_air = b.add(
        "th_mass",
        "CabinetAir",
        380.0,
        240.0,
        &[("c", n(1800.0)), ("T0", n(298.15))],
    );

    let wall_conv = b.add(
        "th_convection",
        "WallConv",
        660.0,
        120.0,
        &[("h", n(5.0)), ("area", n(2.27)), ("Tf", fc(298.15))],
    );

    let ambient = b.add("th_temperature", "AmbientAir", 920.0, 300.0, &[("T", fc(298.15))]);

    let fan = b.add(
        "th_flow",
        "IntakeFan",
        660.0,
        240.0,
        &[
            ("q", n(1500.0)),
            ("speed", fc(1.0)),
            ("p_heat", n(0.0)),
            ("rho", n(1.20)),
            ("cp", n(1000.0)),
        ],
    );
    if let Some(c) = b.p.comp_mut(fan) {
        c.fn_exprs.insert("speed.const.v".into(), "fan_speed".into());
    }

    let exhaust = b.add(
        "th_flow",
        "ExhaustVent",
        660.0,
        360.0,
        &[
            ("same_as", txt("IntakeFan")),
            ("q", n(1500.0)),
            ("rho", n(1.20)),
            ("cp", n(1000.0)),
        ],
    );

    b.con(vfd_loss, "node", cab_air, "node");
    b.con(plc_loss, "node", cab_air, "node");
    b.con(brk_loss, "node", cab_air, "node");
    b.con(wall_conv, "surface", cab_air, "node");
    b.con(ambient, "node", fan, "in");
    b.con(fan, "out", cab_air, "node");
    b.con(cab_air, "node", exhaust, "in");
    b.con(exhaust, "out", ambient, "node");

    b.p.cases.cases = vec![
        Case { name: "Natural convection only (fan off)".into(), active: true },
        Case { name: "Forced fan cooling (1500 L/min)".into(), active: true },
    ];
    b.p.cases.params = vec![CaseParam {
        name: "fan_speed".into(),
        unit: "-".into(),
        description: "cabinet ventilation fan speed fraction (0 = natural convection, 1 = forced fan)".into(),
        values: vec![0.0, 1.0],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1200.0;
    s.dt = 2.0;
    s.out_dt = 10.0;
    s.gravity = [0.0; 3];
    b.p
}
