//! Flagship Virtual Robotic Welding & Manufacturing Cell (`0D+3D`, `Manufacturing`, `Flagship`).
//!
//! Unites 7 real downloaded FabKit OpenUSD SimReady `UsdPhysics` articulated rigid-body & joint
//! hierarchies (`merge_fabkit_into_project`, with seamless offline parametric CAD fallback when the
//! local FabKit cache is absent), collision-free 3D overhead dress-pack cable auto-routing
//! (`route_cable_around_assembly`), Vertex Block Descent deformable cloth uncovering (`vbd_body`),
//! 6-axis articulated welding robot & 2-station turntable positioner dynamics (`Cell_`), 3D
//! moving-Goldak thermal welding FEA (`fe_solid` + `heat_source_moving`, nominal vs. mid-seam
//! arc-loss cases), IEC 61131-3 SFC PLC sequencing with two-channel safety interlock (`ctl_plc`
//! bound via `bind_plc_io_profile`), synthetic FE-thermal camera + calibrated weld quality
//! metrology (`sens_camera` + `ctl_vision_measure`), planar-constrained Lifting AMR (`Amr_`,
//! ~250 kg) with corridor waypoint PD control, 3D floor LiDAR (`sens_lidar`) and 720-ray PL-ICP
//! scan-matching localization (`ctl_lidar_localize`), MDR accumulation conveyor (`Mdr_`) & vision
//! inspection reject pusher (`Vis_`), and a dropped M12 steel fastener bolt contact impact source
//! (`sensor_contact` feeding `omp::audio::synthesize_case_impact_wav`) inside one native
//! OpenMultiPhysics project.
//!
//! FabKit OpenUSD SimReady assets are licensed under CC BY 4.0 (attribution: FabKit).
use crate::prelude::*;
use omp_core::geom::asset_kit::{build_kit_asset, connect_assembly_ports};
use omp_core::geom::fabkit::{FabKitMergeOpts, merge_fabkit_into_project};
use omp_core::geom::kit::{make_box_part, place_part};
use omp_core::materials::{MaterialAppearance, find_builtin_material};
use omp_core::plc::bind_plc_io_profile;

fn push_pbr_mat(b: &mut B, base_id: &str, id: &str, name: &str, app: MaterialAppearance) {
    if let Some(mut m) = find_builtin_material(base_id) {
        m.id = id.into();
        m.name = name.into();
        m.color = app.color;
        m.appearance = Some(app);
        b.p.materials.push(m);
    }
}
use omp_cad::{AssemblyAsset, CableRouteSpec, PartInstance, PhysicsRole, PlcIoDir, PlcIoProfile, PlcIoSignal, PlcIoType, SizePreset, Transform3D, route_cable_around_assembly, route_to_cad_part};
use std::collections::BTreeMap;

// Physical constants (SI)
const G: f64 = 9.81;

// S355 steel weld plate (100 x 40 x 20 mm -> exact 10 x 4 x 2 = 80 Hex8 elements at h = 10 mm)
// Seated directly atop Cell_FixtureA (X = [-1.080, 0.240], Y = [-0.111, 0.229], Z_top = 1.021 m)
// directly beneath the articulated Cell_RobotToolFlange welding trajectory (X = -0.452 -> -0.388).
const PLATE_LX: f64 = 0.100;
const PLATE_LY: f64 = 0.040;
const PLATE_LZ: f64 = 0.020;
const PLATE_X0: f64 = -0.438;
const PLATE_YC: f64 = 0.101;
const PLATE_Z0: f64 = 1.021;
const PLATE_RHO: f64 = 7850.0;
const PLATE_K: f64 = 42.0;
const PLATE_CP: f64 = 500.0;
const T_INIT_K: f64 = 293.15;

// Moving Goldak double-ellipsoid arc (active during PLC Step 2 WeldPass, t in [0.70, 1.50] s)
const ARC_POWER_NOM: f64 = 4800.0;
const ARC_ETA: f64 = 0.85;
const ARC_SPEED: f64 = 0.080;
const ARC_DT_NOM: f64 = 0.80;
const ARC_DT_DROP: f64 = 0.22;

// Dropped ISO 4014 M12x60 steel fastener bolt (released at t_drop = 0.60 s from h_drop = 0.45 m)
const BOLT_MASS: f64 = 0.085;
const BOLT_HALF_H: f64 = 0.012;
const BOLT_DROP_H: f64 = 0.450;
const BOLT_T_DROP: f64 = 0.600;
const BOLT_REST: f64 = 0.40;

// Calibrated overhead FE-thermal inspection camera
const CAM_DIST_M: f64 = 0.250;
const CAM_FOV_DEG: f64 = 36.0;

// AMR corridor geometry: start south of Cell_ (Y_min = -1.829) at Y = -3.10 m (Y_max = -2.679 ->
// 0.85 m clean clearance from the cell safety fence throughout the transit).
const AMR_START_POS: [f64; 3] = [-2.20, -3.10, 0.0];
const AMR_TRANSIT_DX: f64 = 1.40;
const AMR_TRANSIT_DY: f64 = 0.0;
const AMR_WHEEL_RADIUS_M: f64 = 0.090;
const AMR_FABKIT_MASS_KG: f64 = 250.0; // 223.6 kg chassis + 25.4 kg lift plate + wheels/casters
const AMR_FABKIT_IZZ_KGM2: f64 = 40.0;
const AMR_FALLBACK_MASS_KG: f64 = 65.0;
const AMR_FALLBACK_IZZ_KGM2: f64 = 7.0;

// Vision tunnel defect reject pusher stroke [m] (Case 0 nominal = 0.0, Case 1 defect = 0.35)
const REJECT_STROKE_DEFECT_M: f64 = 0.35;

/// IEC 61131-3 Sequential Function Chart (SFC) cell supervisor with two-channel E-stop & guard
/// door safety interlock (`PRIORITY 0` fail-safe transitions into Step 99 `SafeStop`).
const CELL_SFC_PROGRAM: &str = r#"
// Virtual Robotic Welding Cell Supervisory Sequence (IEC 61131-3 SFC)
// Step 0: TarpUncover     (0.00..0.40 s) - start fume blower, hold axes while tarp pulls aside
// Step 1: IndexPositioner (0.40..0.70 s) - index rotary positioner (+18 deg)
// Step 2: WeldPass        (0.70..1.50 s) - arc command + sweep robot shoulder across the seam
// Step 3: VisionInspect   (1.50..1.80 s) - blue andon while the overhead camera frames are taken
// Step 4: Complete        (1.80..2.00 s) - latch cycle_complete and hold safe standstill
// Step 99: SafeStop       (interlock trip) - de-energize arc/axes, light red andon + buzzer
//
// Inputs: estop_ch1/2 and the cell E-stop / light-curtain contacts are healthy-contact inputs (the
// model has no push-button hardware; trip them with the CellPLC `faults` injection to reach Step 99).
// door_angle is the measured ServiceAccessDoor joint angle: the door counts as closed below 0.05 rad.
// The moving Goldak arc power table of `WeldArc` is a pre-scheduled time function aligned with
// Step 2 (the solver cannot be driven by a PLC output); its realised power is read back as arc_power_fb.

STEP 0 TarpUncover INITIAL:
  N andon_ANDON_AMBER
  N cell_WLD_FUME_RUN
  N pos_table_speed = 0.0
  N arm_shoulder_speed = 0.0
  ST: safety_ok := estop_ch1 AND estop_ch2 AND (door_angle < 0.05) AND cell_WLD_ESTOP_OK AND cell_WLD_LIGHT_CURTAIN_OK;

STEP 1 IndexPositioner:
  N andon_ANDON_GREEN
  N cell_WLD_FUME_RUN
  N pos_table_speed = 1.0472
  N arm_shoulder_speed = 0.0
  ST: safety_ok := estop_ch1 AND estop_ch2 AND (door_angle < 0.05) AND cell_WLD_ESTOP_OK AND cell_WLD_LIGHT_CURTAIN_OK;

STEP 2 WeldPass:
  N andon_ANDON_GREEN
  N cell_WLD_FUME_RUN
  N cell_WLD_ARC_CMD
  N pos_table_speed = 0.0
  N arm_shoulder_speed = 0.07
  ST: safety_ok := estop_ch1 AND estop_ch2 AND (door_angle < 0.05) AND cell_WLD_ESTOP_OK AND cell_WLD_LIGHT_CURTAIN_OK;

STEP 3 VisionInspect:
  N andon_ANDON_BLUE
  N cell_WLD_FUME_RUN
  N pos_table_speed = 0.0
  N arm_shoulder_speed = 0.0
  ST: safety_ok := estop_ch1 AND estop_ch2 AND (door_angle < 0.05) AND cell_WLD_ESTOP_OK AND cell_WLD_LIGHT_CURTAIN_OK;

STEP 4 Complete:
  S cycle_complete
  N andon_ANDON_GREEN
  N pos_table_speed = 0.0
  N arm_shoulder_speed = 0.0
  ST: safety_ok := estop_ch1 AND estop_ch2 AND (door_angle < 0.05) AND cell_WLD_ESTOP_OK AND cell_WLD_LIGHT_CURTAIN_OK;

STEP 99 SafeStop:
  N andon_ANDON_RED
  N andon_ANDON_BUZZER
  N pos_table_speed = 0.0
  N arm_shoulder_speed = 0.0
  ST: safety_ok := FALSE;

// Two-channel safety E-stop / guard-door / light-curtain interlocks (highest priority)
TRANS 0 -> 99 WHEN NOT (estop_ch1 AND estop_ch2 AND (door_angle < 0.05) AND cell_WLD_ESTOP_OK AND cell_WLD_LIGHT_CURTAIN_OK) PRIORITY 0
TRANS 1 -> 99 WHEN NOT (estop_ch1 AND estop_ch2 AND (door_angle < 0.05) AND cell_WLD_ESTOP_OK AND cell_WLD_LIGHT_CURTAIN_OK) PRIORITY 0
TRANS 2 -> 99 WHEN NOT (estop_ch1 AND estop_ch2 AND (door_angle < 0.05) AND cell_WLD_ESTOP_OK AND cell_WLD_LIGHT_CURTAIN_OK) PRIORITY 0
TRANS 3 -> 99 WHEN NOT (estop_ch1 AND estop_ch2 AND (door_angle < 0.05) AND cell_WLD_ESTOP_OK AND cell_WLD_LIGHT_CURTAIN_OK) PRIORITY 0
TRANS 4 -> 99 WHEN NOT (estop_ch1 AND estop_ch2 AND (door_angle < 0.05) AND cell_WLD_ESTOP_OK AND cell_WLD_LIGHT_CURTAIN_OK) PRIORITY 0

// Nominal sequential cell cycle transitions
TRANS 0 -> 1 WHEN step_time >= 0.40 AND safety_ok PRIORITY 1
TRANS 1 -> 2 WHEN step_time >= 0.30 AND safety_ok PRIORITY 1
TRANS 2 -> 3 WHEN step_time >= 0.80 AND safety_ok PRIORITY 1
TRANS 3 -> 4 WHEN step_time >= 0.30 AND safety_ok PRIORITY 1
"#;

/// Helper to construct a standalone or plant-wired [`PlcIoSignal`].
fn io_sig(
    tag: &str,
    dir: PlcIoDir,
    data_type: PlcIoType,
    unit: &str,
    default_val: f64,
    description: &str,
    target_component: &str,
    target_channel: &str,
) -> PlcIoSignal {
    PlcIoSignal {
        tag: tag.into(),
        dir,
        data_type,
        unit: unit.into(),
        default_val,
        description: description.into(),
        target_component: target_component.into(),
        target_channel: target_channel.into(),
    }
}

/// Clone a SimReady CAD asset's [`PlcIoProfile`] with CAD-part target references cleared so its
/// signals bind cleanly onto `ctl_plc` as tracked supervisory I/O tags at 10 ms scan period.
fn supervisory_profile(src: &PlcIoProfile) -> PlcIoProfile {
    let mut out = src.clone();
    out.scan_ms = 10.0;
    for sig in &mut out.signals {
        sig.target_component.clear();
        sig.target_channel.clear();
    }
    out
}

/// Canonical supervisory PLC I/O profile for the two-station robotic arc welding cell (used when
/// the real FabKit USD hierarchy replaces the parametric CAD kit).
fn default_cell_plc_profile() -> PlcIoProfile {
    PlcIoProfile {
        plc_ready: true,
        scan_ms: 10.0,
        cycle_summary: "Two-station robotic GMAW cell supervisory I/O (ISO 10218-2).".into(),
        signals: vec![
            io_sig("WLD_ESTOP_OK", PlcIoDir::Di, PlcIoType::Bool, "", 1.0, "Cell safety E-stop OK", "", ""),
            io_sig("WLD_LIGHT_CURTAIN_OK", PlcIoDir::Di, PlcIoType::Bool, "", 1.0, "Load-zone optical safety curtain clear", "", ""),
            io_sig("WLD_ARC_CMD", PlcIoDir::Do, PlcIoType::Bool, "", 0.0, "GMAW arc start command", "", ""),
            io_sig("WLD_FUME_RUN", PlcIoDir::Do, PlcIoType::Bool, "", 0.0, "Fume extractor blower contactor", "", ""),
        ],
    }
}

/// Canonical supervisory PLC I/O profile for the 4-tier Andon stack light (IEC 60073).
fn default_andon_plc_profile() -> PlcIoProfile {
    PlcIoProfile {
        plc_ready: true,
        scan_ms: 10.0,
        cycle_summary: "IEC 60073 4-tier Andon visual/audible status tower supervisory DOs.".into(),
        signals: vec![
            io_sig("ANDON_RED", PlcIoDir::Do, PlcIoType::Bool, "", 0.0, "Red fault indicator lamp", "", ""),
            io_sig("ANDON_AMBER", PlcIoDir::Do, PlcIoType::Bool, "", 0.0, "Amber warning/idle lamp", "", ""),
            io_sig("ANDON_GREEN", PlcIoDir::Do, PlcIoType::Bool, "", 1.0, "Green normal cycle lamp", "", ""),
            io_sig("ANDON_BLUE", PlcIoDir::Do, PlcIoType::Bool, "", 0.0, "Blue operator call lamp", "", ""),
            io_sig("ANDON_BUZZER", PlcIoDir::Do, PlcIoType::Bool, "", 0.0, "Audible alarm buzzer", "", ""),
        ],
    }
}

/// Build the collision-free overhead dress-pack cable route specification linking the control
/// cabinet to the robotic arc welding cell.
fn dress_pack_cable_spec() -> CableRouteSpec {
    CableRouteSpec {
        name: "weld_dress_pack_harness".into(),
        start_pos: [-2.80, 0.40, 0.60],
        start_dir: [1.0, 0.0, 0.0],
        end_pos: [-0.74, 0.28, 0.55],
        end_dir: [0.0, 0.0, 1.0],
        diameter_m: 0.036,
        min_bend_radius_m: 0.12,
        clearance_m: 0.025,
        color_rgba: [0.95, 0.48, 0.08, 1.0],
        waypoints_hint: vec![[-2.55, 0.40, 2.25], [-1.20, 0.25, 2.25]],
    }
}

/// Virtual Robotic Welding & Manufacturing Cell Flagship (`0D+3D`, `Manufacturing`, `Flagship`).
///
/// Analytic & engineering verification checks (Goldak et al. 1984; Rosenthal 1946; Chen et al.
/// 2024; Chen & Medioni 1992; Censi 2008; ISO 10218-2 / ISO 13849-1 / ISO 3691-4 / IEC 61131-3):
/// 1. **Dropped M12 steel fastener bolt (`Bolt` + `BoltContact` -> impact audio WAV source):**
///    Released at $t_{\text{drop}} = 0.600\text{ s}$ from clearance $h = 0.450\text{ m}$ above
///    `FixtureFloor` ($g = 9.81\text{ m/s}^2$, $m = 0.085\text{ kg}$, $e = 0.40$):
///    - Free-fall duration $\Delta t_{\text{fall}} = \sqrt{2h/g} = 0.3029\text{ s}$,
///    - First impact time $t_{\text{imp}} = t_{\text{drop}} + \sqrt{2h/g} = 0.9029\text{ s}$,
///    - Impact speed $v_{\text{imp}} = \sqrt{2gh} = 2.971\text{ m/s}$,
///    - Rebound height $h_1 = e^2 h = 0.072\text{ m}$ and second impact near $t_2 \approx 1.145\text{ s}$,
///    - `BoltContact | fn` produces crisp impulses well above the 5 N default threshold of
///      `omp::audio::synthesize_case_impact_wav`.
/// 2. **Moving-Goldak 3D thermal welding FEA (`WeldPlate`, 10×4×2 = 80 Hex8, S355 steel):**
///    - Plate mass $m = \rho L_x L_y L_z = 0.628\text{ kg}$, heat capacity $C_{\text{th}} = m c_p = 314.0\text{ J/K}$.
///    - Effective arc power $Q_{\text{eff}} = \eta P = 0.85 \times 4800 = 4080\text{ W}$ at
///      $v = 0.080\text{ m/s}$ (linear heat input $E_l = \eta P / v = 51.0\text{ kJ/m}$).
///    - **Case 0 (Nominal continuous weld):** $\Delta t_{\text{arc}} = 0.80\text{ s}$ over 64 mm
///      seam ($E_{\text{in},0} = \eta P \Delta t = 3264\text{ J}$, adiabatic bulk rise
///      $\Delta \bar{T}_0 = 10.4\text{ K}$, strong localized weld-track heating; `Vis_RejectPusher`
///      stays retracted at `0.0 m`).
///    - **Case 1 (Mid-seam arc-loss fault, $P = 0$ over $t \in [1.00, 1.20]\text{ s}$):**
///      $\Delta t_{\text{arc},1} \approx 0.58\text{ s}$ ($E_{\text{in},1} \approx 2366\text{ J}$,
///      ~28% energy drop), lower peak/mean temperature, cold mid-seam gap, and `Vis_RejectPusher`
///      actuates `+0.35 m` during `1.55..1.85 s` to eject the defective part.
/// 3. **IEC 61131-3 SFC PLC sequence & 7 FabKit OpenUSD machines (`CellPLC`, 10 ms scan, `safety_gate = true`):**
///    - Deterministic step progression: Step 0 `TarpUncover` ($0\text{–}0.40\text{ s}$) ->
///      Step 1 `IndexPositioner` ($0.40\text{–}0.70\text{ s}$, `Cell_FixtureB` indexed at
///      $\pi/3\text{ rad/s}$ by $\Delta\theta = 18.0^\circ$ through the PLC AO `pos_table_speed`; the
///      robot lower arm / housing / wrist descend onto the seam by prescribed steps) -> Step 2
///      `WeldPass` ($0.70\text{–}1.50\text{ s}$, PLC AO `arm_shoulder_speed` = 0.07 rad/s drives
///      `Cell_RobotTurret` through $0.056\text{ rad}$, `cell_WLD_ARC_CMD = 1`) -> Step 3 `VisionInspect`
///      ($1.50\text{–}1.80\text{ s}$) -> Step 4 `Complete` ($1.80\text{–}2.00\text{ s}$,
///      `cycle_complete = 1`), with `safety_ok = 1`. The door input is the measured
///      `Cell_ServiceAccessDoor_2 | angle` (closed below 0.05 rad), the arc power seen by the plate is
///      read back as `arc_power_fb` (`WeldArc | heat power`); E-stop / light-curtain contacts are
///      healthy-contact inputs that the `faults` injection can trip into `SafeStop`.
///    - The moving Goldak arc power table is a pre-scheduled time function aligned with Step 2 (the
///      moving-source solver is not a PLC-drivable target), so `cell_WLD_ARC_CMD` and the andon / fume
///      outputs are logged status signals, and `reject_stroke` is the case-defined disposition of the
///      part (the vision verdict is evaluated after the run and cannot gate a live actuator).
///    - Downstream `Mdr_` accumulation conveyor advances `Mdr_ProductBox_01` $+0.35\text{ m}$ (prescribed
///      position) with all six `Mdr_ZoneCard_01..06_RollerDrive` motors spinning at $6.0\text{ rad/s}$
///      beside the flush-mated `Vis_` vision inspection tunnel.
/// 4. **VBD cloth tarp uncover, synthetic FE thermal vision, and Lifting AMR 720-ray LiDAR localization:**
///    - `Tarp` (6×6 cells = 49-vertex cloth resting on the plate top, $m = 0.0706\text{ kg}$) is dragged
///      clear of the weld zone by `PullBar` (+0.30 m stroke during $0.05\text{–}0.40\text{ s}$, friction 1.0,
///      `Tarp | com_x` advances from -0.388 m to about +0.016 m (+0.40 m, left edge beyond the plate)
///      from 0.45 m past 0.70 m).
///    - `WeldCam` (64×48 RGBA, 2.5 Hz free-running, `render_fe_thermal = true`, `store_raw = true`,
///      colormap 293..520 K, $d_{\text{cam}} = 0.250\text{ m}$, $\theta_h = 36^\circ$, scale
///      $s = 2.538\text{ mm/px}$) feeds `WeldVision` (`ctl_vision_measure`, `ThermalHotspot`, ROI on the
///      plate) whose per-frame `measured_length_mm` / `gap_count` channels are evaluated after the run
///      (the final-frame metrics at t = 2.0 s see the cooled track, so read the per-frame series; the
///      torch above the seam and other scene parts also reach the ROI, so the length is a scene
///      measurement, not a calibrated weld verdict).
///    - Real FabKit `Amr_LiftingAmr` (~250 kg total mass, planar-constrained on $Z = 0$) tracks a
///      smooth unobstructed front-aisle waypoint from $(-2.20, -3.10)$ to $(-0.80, -3.10)\text{ m}$
///      under critically damped PD control ($\omega_n = 4.0\text{ rad/s}$, $\zeta = 0.9$,
///      $K_p = 4000\text{ N/m}$, $K_d = 1800\text{ N}\cdot\text{s/m}$) with rolling drive wheels
///      (`Amr_DriveWheel_01/02`, $r = 0.090\text{ m}$, wheel angle prescribed in rolling sync). `AmrLidar` ranges the cell safety fence
///      and low-profile aisle bollards cleanly as `AmrLocalize` (`ctl_lidar_localize`, 720 rays,
///      360° PL-ICP) maintains sub-15 mm localization accuracy with 0.85 m fence clearance.
pub fn build() -> Project {
    let dt_fall = (2.0 * BOLT_DROP_H / G).sqrt();
    let t_imp = BOLT_T_DROP + dt_fall;
    let v_imp = (2.0 * G * BOLT_DROP_H).sqrt();
    let t_imp2 = t_imp + 2.0 * BOLT_REST * dt_fall;

    let plate_mass = PLATE_RHO * PLATE_LX * PLATE_LY * PLATE_LZ;
    let plate_cth = plate_mass * PLATE_CP;
    let q_eff = ARC_ETA * ARC_POWER_NOM;
    let e_in_nom = q_eff * ARC_DT_NOM;
    let e_in_drop = q_eff * (ARC_DT_NOM - ARC_DT_DROP);
    let dt_bulk_nom = e_in_nom / plate_cth;
    let cam_scale_mm_px =
        1000.0 * 2.0 * CAM_DIST_M * (0.5 * CAM_FOV_DEG).to_radians().tan() / 64.0;

    let desc = format!(
        "Flagship virtual robotic welding and manufacturing cell uniting seven real FabKit OpenUSD \
         SimReady UsdPhysics hierarchies (robotic_arc_welding_cell_two_station, \
         kit_sheet_metal_enclosure, andon_stack_light, kit_hmi_panel, mdr_accumulation_conveyor, \
         vision_inspection_tunnel, and lifting_amr, with automatic offline parametric CAD fallback) \
         and an auto-routed overhead dress-pack cable harness across seven live multiphysics lanes \
         (t_end = 2.0 s, dt = 10 ms): (1) IEC 61131-3 SFC PLC supervisor (CellPLC, 10 ms scan, \
         safety_gate = true, bound via bind_plc_io_profile) sequencing TarpUncover -> IndexPositioner \
         -> WeldPass -> VisionInspect -> Complete with two-channel E-stop/door interlocks; (2) VBD \
         cloth tarp uncover (Tarp, 6x6-cell woven cover resting on the weld plate, dragged +0.40 m clear by \
         PullBar during 0.05..0.40 s); (3) real 6-axis welding robot (`Cell_RobotTurret..RobotToolFlange` lowering \
         onto `Cell_FixtureA` and tracking the 64 mm weld seam during WeldPass) & 2-station positioner \
         (`Cell_FixtureB` indexing on the load side) plus live MDR conveyor (`Mdr_ProductBox_01` + \
         6 roller drives) and vision tunnel reject pusher (`Vis_RejectPusher`, stroke set per case); (4) 3D \
         moving-Goldak thermal welding FEA (`WeldPlate` seated on `Cell_FixtureA`, 10x4x2 = 80 Hex8 \
         S355 steel elements, Q_eff = eta*P = {q_eff:.0} W at v = 80 mm/s, Case 0 nominal continuous \
         64 mm seam vs Case 1 mid-seam arc-loss fault); (5) synthetic overhead FE-thermal camera \
         (WeldCam, 64x48, 2.5 Hz, render_fe_thermal = true, store_raw = true, pinhole scale \
         {cam_scale_mm_px:.2} mm/px) + weld-plate ROI colour/thermal segmentation (WeldVision, ThermalHotspot; per-frame length and gap channels, no live actuator gating); \
         (6) planar-constrained 250 kg Lifting AMR (Amr_LiftingAmr, staged at Y = -3.10 m with \
         0.85 m clearance south of the welding cell, critically damped corridor PD control, rolling \
         drive wheels) carrying 3D floor LiDAR (AmrLidar) and 720-ray PL-ICP scan-matching localizer \
         (AmrLocalize); (7) dropped ISO M12 steel fastener bolt (Bolt, m = {BOLT_MASS:.3} kg, \
         h = {BOLT_DROP_H:.2} m, e = {BOLT_REST:.2}) released at t_drop = {BOLT_T_DROP:.2} s onto \
         FixtureFloor with BoltContact (sensor_contact) producing crisp fn impulses for \
         omp::audio::synthesize_case_impact_wav. Analytic checks: bolt hits FixtureFloor at \
         t_imp = t_drop + sqrt(2*h/g) = {t_imp:.3} s with v_imp = {v_imp:.3} m/s (second bounce \
         near t_2 = {t_imp2:.3} s); nominal weld energy E_in = {e_in_nom:.0} J (adiabatic bulk rise \
         {dt_bulk_nom:.1} K) vs arc-loss fault E_in = {e_in_drop:.0} J (~28% drop, Vis_RejectPusher \
         strokes +0.35 m in Case 1); CellPLC steps 0 -> 1 -> 2 -> 3 -> 4 with safety_ok = 1 (door angle read from the model; arc power table scheduled to Step 2 and read back as arc_power_fb); \
         Amr_LiftingAmr transits +1.40 m cleanly along the front aisle with 0.85 m fence clearance \
         under sub-15 mm PL-ICP localization. The surrounding cell robot, positioner, enclosure, \
         and conveyor hardware act as synchronized moving scenery alongside the FE weld plate."
    );

    let mut b = B::new(
        "Virtual robotic welding & manufacturing cell - PLC, VBD tarp, Goldak FEA, vision & LiDAR (cases)",
        &desc,
    );

    // Industrial robotic welding cell PBR material palette
    push_pbr_mat(
        &mut b,
        "steel_s355",
        "weld_brushed_s355",
        "Brushed S355 Structural Steel Workpiece",
        MaterialAppearance { color: [164, 170, 178, 255], metallic: 0.88, roughness: 0.30, ..Default::default() },
    );
    push_pbr_mat(
        &mut b,
        "safety_orange",
        "weld_robot_orange",
        "Industrial Safety-Orange Robot Enamel",
        MaterialAppearance { color: [232, 92, 24, 255], metallic: 0.25, roughness: 0.28, ..Default::default() },
    );
    push_pbr_mat(
        &mut b,
        "cu_c11000",
        "weld_torch_copper",
        "Copper-Alloy MIG/Laser Torch Nozzle",
        MaterialAppearance { color: [208, 128, 76, 255], metallic: 0.92, roughness: 0.22, ..Default::default() },
    );
    push_pbr_mat(
        &mut b,
        "steel_s355",
        "clamp_anodized_dark_steel",
        "Anodized Dark-Steel Pneumatic Clamp",
        MaterialAppearance { color: [52, 58, 66, 255], metallic: 0.82, roughness: 0.36, ..Default::default() },
    );
    push_pbr_mat(
        &mut b,
        "safety_yellow",
        "bollard_safety_yellow",
        "Safety-Yellow Perimeter Bollard",
        MaterialAppearance { color: [236, 192, 24, 255], metallic: 0.14, roughness: 0.38, ..Default::default() },
    );
    push_pbr_mat(
        &mut b,
        "granite",
        "factory_concrete_floor",
        "Matte Industrial Concrete Floor",
        MaterialAppearance { color: [112, 114, 118, 255], metallic: 0.0, roughness: 0.88, ..Default::default() },
    );

    b.note(
        40.0,
        20.0,
        "Flagship Virtual Welding Cell: 7 FabKit OpenUSD Machines (Cell_, Cab_, Andon_, Hmi_, Mdr_, Vis_, Amr_) + PLC SFC Supervisor + VBD Tarp Uncover + Moving-Goldak Thermal FEA (Case 0 Nominal vs Case 1 Arc-Loss) + Thermal Vision + 720-Ray AMR LiDAR Localization + M12 Bolt Impact Audio.",
    );

    // Shared inertial world ground (wired to Tarp rail, AMR floor plane/actuators, and fallback robot)
    let gnd = b.add("ground", "CellGround", 80.0, 430.0, &[]);

    // =========================================================================
    // 1. Seven Real FabKit OpenUSD SimReady Hierarchies (with Offline Fallback)
    // =========================================================================
    let mut cell_plc_profile = default_cell_plc_profile();
    let mut andon_plc_profile = default_andon_plc_profile();
    let mut has_vis_reject_pusher = false;

    // 1a. Primary 2-station robotic arc welding cell (`Cell_` at world origin)
    let (pos_drive_name, sh_drive_name): (String, String) = if let Some(cell) =
        merge_fabkit_into_project(
            &mut b.p,
            "robotic_arc_welding_cell_two_station",
            &FabKitMergeOpts {
                prefix: "Cell_".into(),
                pos: [0.0, 0.0, 0.0],
                canvas_origin: [80.0, 1120.0],
                ..Default::default()
            },
        ) {
        // Lock StationTurntable & FixtureA so WeldPlate stays rock-steady at Station A during the
        // robot weld pass, while PLC Step 1 indexes the operator-side trunnion FixtureB (+18 deg).
        cell.lock_joint(&mut b.p, "StationTurntable");
        cell.lock_joint(&mut b.p, "FixtureA");
        let pos_cid = cell.set_motor(
            &mut b.p,
            "FixtureB",
            "Speed",
            FnSpec::Const { v: 0.0 },
        );
        cell.lock_joint(&mut b.p, "ServiceAccessDoor");

        // 6-DOF welding robot chain: lower arm + arm housing + wrist descend smoothly during
        // Step 1 (0.40..0.70 s) onto the WeldPlate seam atop Cell_FixtureA (tip at Z = 1.063 m,
        // 22 mm above WeldPlate top Z = 1.041 m), while PLC Step 2 drives RobotTurret at 0.07 rad/s
        // (+0.056 rad -> linear +64 mm weld seam sweep from X = -0.452 to -0.388 m).
        let sh_cid = cell.set_motor(
            &mut b.p,
            "RobotTurret",
            "Speed",
            FnSpec::Const { v: 0.0 },
        );
        cell.set_motor(
            &mut b.p,
            "RobotLowerArm",
            "Angle",
            FnSpec::Step {
                t0: 0.40,
                y0: 0.0,
                t1: 0.70,
                y1: 0.48,
            },
        );
        cell.set_motor(
            &mut b.p,
            "RobotArmHousing",
            "Angle",
            FnSpec::Step {
                t0: 0.40,
                y0: 0.0,
                t1: 0.70,
                y1: 0.28,
            },
        );
        cell.lock_joint(&mut b.p, "RobotForearm");
        cell.set_motor(
            &mut b.p,
            "RobotWrist",
            "Angle",
            FnSpec::Step {
                t0: 0.40,
                y0: 0.0,
                t1: 0.70,
                y1: 0.05,
            },
        );
        cell.lock_joint(&mut b.p, "RobotToolFlange");

        // Populate obstacle geometry matching the real FabKit cabinet, cell west safety fence, and
        // robot base BEFORE calling `route_cable_around_assembly` so dress-pack routing genuinely
        // clears cell obstacles; then emit only the swept harness mesh so obstacle boxes do not
        // double-render over the FabKit STLs.
        let mut obstacle_asm = AssemblyAsset::new("cell_routing_obstacles");
        place_part(
            &mut obstacle_asm,
            "obs_cabinet",
            "Control Cabinet Obstacle",
            make_box_part("obs_cab", "Cabinet", "steel_s355", 0.61, 0.46, 0.80),
            [-3.20, 0.40, 0.40],
            [0.0; 3],
            true,
            PhysicsRole::Ignore,
        );
        place_part(
            &mut obstacle_asm,
            "obs_west_fence",
            "Cell West Safety Fence Obstacle",
            make_box_part("obs_fence", "West Fence", "steel_s355", 0.14, 3.60, 2.05),
            [-2.35, 0.0, 1.025],
            [0.0; 3],
            true,
            PhysicsRole::Ignore,
        );
        place_part(
            &mut obstacle_asm,
            "obs_robot_pedestal",
            "Robot Base Pedestal Obstacle",
            make_box_part("obs_ped", "Robot Pedestal", "steel_s355", 0.76, 0.76, 1.00),
            [-0.42, 1.26, 0.50],
            [0.0; 3],
            true,
            PhysicsRole::Ignore,
        );
        if let Ok(route) = route_cable_around_assembly(&obstacle_asm, &dress_pack_cable_spec()) {
            let mut harness_asm = AssemblyAsset::new("weld_dress_pack_harness");
            let cable_part = route_to_cad_part(&route, "dress_pack_harness");
            harness_asm.parts.push(cable_part);
            harness_asm.instances.push(PartInstance {
                id: "dress_pack_harness".into(),
                name: "Auto-Routed Dress-Pack Cable Harness".into(),
                part_id: "dress_pack_harness".into(),
                transform: Transform3D::identity(),
                fixed: true,
                material_override: Some("natural_rubber_mr".into()),
                physics_role: PhysicsRole::Ignore,
            });
            b.p.assemblies.push(harness_asm);
        }

        let pname = pos_cid
            .and_then(|id| b.p.comp(id).map(|c| c.name.clone()))
            .unwrap_or_else(|| "Cell_FixtureB".into());
        let sname = sh_cid
            .and_then(|id| b.p.comp(id).map(|c| c.name.clone()))
            .unwrap_or_else(|| "Cell_RobotTurret".into());
        (pname, sname)
    } else {
        // Offline fallback when local FabKit cache is absent: parametric CAD cell + synthetic 3-DOF arm
        if let Ok((mut cell_asm, cell_meta)) = build_kit_asset(
            "robotic_arc_welding_cell",
            SizePreset::Default,
            &BTreeMap::new(),
            Transform3D::identity(),
        ) {
            cell_plc_profile = supervisory_profile(&cell_meta.plc_io);
            if let Ok(route) = route_cable_around_assembly(&cell_asm, &dress_pack_cable_spec()) {
                let cable_part = route_to_cad_part(&route, "dress_pack_harness");
                cell_asm.parts.push(cable_part);
                cell_asm.instances.push(PartInstance {
                    id: "dress_pack_harness".into(),
                    name: "Auto-Routed Dress-Pack Cable Harness".into(),
                    part_id: "dress_pack_harness".into(),
                    transform: Transform3D::identity(),
                    fixed: true,
                    material_override: Some("natural_rubber_mr".into()),
                    physics_role: PhysicsRole::Ignore,
                });
            }
            b.p.assemblies.push(cell_asm);
        }

        let pos_table = b.add(
            "body",
            "PosTable",
            420.0,
            1270.0,
            &[("mass", n(25.0)), ("pos", v3(0.45, 0.0, 0.645))],
        );
        b.set_geom(
            pos_table,
            GeometryAsset {
                name: "PosTable".into(),
                dim: GeomDim::D3,
                features: vec![
                    geom_union(GeomOp::Cylinder {
                        a: pv3([0.0, 0.0, -0.02]),
                        b: pv3([0.0, 0.0, 0.02]),
                        radius: ParamNum::Num(0.30),
                    }),
                    geom_union(GeomOp::Cylinder {
                        a: pv3([0.0, 0.0, -0.06]),
                        b: pv3([0.0, 0.0, -0.02]),
                        radius: ParamNum::Num(0.14),
                    }),
                ],
                ..Default::default()
            },
        );
        if let Some(c) = b.p.comp_mut(pos_table) {
            c.material = Some("weld_brushed_s355".into());
        }
        let pos_drive = b.add(
            "motor_rot",
            "PositionerDrive",
            240.0,
            1270.0,
            &[
                ("mode", ch("Speed")),
                ("guide", ch("Revolute")),
                ("pos", v3(0.45, 0.0, 0.645)),
                ("axis", v3(0.0, 0.0, 1.0)),
                ("fn", fc(0.0)),
            ],
        );
        b.con(pos_drive, "rotor", pos_table, "frame");
        b.con(pos_drive, "stator", gnd, "frame");

        let arm_turret = b.add(
            "body",
            "ArmTurret",
            380.0,
            1150.0,
            &[("mass", n(18.0)), ("pos", v3(-0.40, 0.0, 0.50))],
        );
        b.set_geom(
            arm_turret,
            GeometryAsset {
                name: "ArmTurret".into(),
                dim: GeomDim::D3,
                features: vec![
                    geom_union(GeomOp::Cylinder {
                        a: pv3([0.0, 0.0, -0.12]),
                        b: pv3([0.0, 0.0, -0.08]),
                        radius: ParamNum::Num(0.145),
                    }),
                    geom_union(GeomOp::Cylinder {
                        a: pv3([0.0, 0.0, -0.08]),
                        b: pv3([0.0, 0.0, 0.09]),
                        radius: ParamNum::Num(0.115),
                    }),
                    geom_union(GeomOp::Cylinder {
                        a: pv3([0.0, -0.095, 0.11]),
                        b: pv3([0.0, 0.095, 0.11]),
                        radius: ParamNum::Num(0.078),
                    }),
                ],
                ..Default::default()
            },
        );
        if let Some(c) = b.p.comp_mut(arm_turret) {
            c.material = Some("cast_iron".into());
        }
        let waist_drive = b.add(
            "motor_rot",
            "WaistDrive",
            220.0,
            1150.0,
            &[
                ("mode", ch("Angle")),
                ("guide", ch("Revolute")),
                ("pos", v3(-0.40, 0.0, 0.38)),
                ("axis", v3(0.0, 0.0, 1.0)),
                (
                    "fn",
                    f(FnSpec::Step {
                        t0: 0.40,
                        y0: 0.0,
                        t1: 0.70,
                        y1: 0.18,
                    }),
                ),
            ],
        );
        b.con(waist_drive, "rotor", arm_turret, "frame");
        b.con(waist_drive, "stator", gnd, "frame");

        let upper_arm = b.add(
            "body",
            "UpperArm",
            700.0,
            1150.0,
            &[("mass", n(10.0)), ("pos", v3(-0.40, 0.0, 0.87))],
        );
        b.set_geom(
            upper_arm,
            GeometryAsset {
                name: "UpperArm".into(),
                dim: GeomDim::D3,
                features: vec![
                    geom_union(GeomOp::Cylinder {
                        a: pv3([0.0, 0.0, -0.23]),
                        b: pv3([0.0, 0.0, 0.23]),
                        radius: ParamNum::Num(0.052),
                    }),
                    geom_union(GeomOp::Cylinder {
                        a: pv3([0.0, -0.075, -0.25]),
                        b: pv3([0.0, 0.075, -0.25]),
                        radius: ParamNum::Num(0.068),
                    }),
                    geom_union(GeomOp::Cylinder {
                        a: pv3([0.0, -0.065, 0.25]),
                        b: pv3([0.0, 0.065, 0.25]),
                        radius: ParamNum::Num(0.060),
                    }),
                ],
                ..Default::default()
            },
        );
        if let Some(c) = b.p.comp_mut(upper_arm) {
            c.material = Some("weld_robot_orange".into());
        }
        let sh_joint = b.add(
            "revolute",
            "ShoulderJoint",
            540.0,
            1110.0,
            &[("pos", v3(-0.40, 0.0, 0.62)), ("axis", v3(0.0, 1.0, 0.0))],
        );
        let sh_drive = b.add(
            "motor_rot",
            "ShoulderDrive",
            540.0,
            1190.0,
            &[
                ("mode", ch("Speed")),
                ("guide", ch("Free")),
                ("pos", v3(-0.40, 0.0, 0.62)),
                ("axis", v3(0.0, 1.0, 0.0)),
                ("fn", fc(0.0)),
            ],
        );
        b.con(sh_joint, "A", upper_arm, "frame");
        b.con(sh_joint, "B", arm_turret, "frame");
        b.con(sh_drive, "rotor", upper_arm, "frame");
        b.con(sh_drive, "stator", arm_turret, "frame");

        let forearm = b.add(
            "body",
            "Forearm",
            1020.0,
            1150.0,
            &[("mass", n(6.0)), ("pos", v3(-0.08, 0.0, 1.12))],
        );
        b.set_geom(
            forearm,
            GeometryAsset {
                name: "Forearm".into(),
                dim: GeomDim::D3,
                features: vec![
                    geom_union(GeomOp::Cylinder {
                        a: pv3([-0.30, 0.0, 0.0]),
                        b: pv3([0.28, 0.0, 0.0]),
                        radius: ParamNum::Num(0.042),
                    }),
                    geom_union(GeomOp::Cylinder {
                        a: pv3([-0.32, -0.055, 0.0]),
                        b: pv3([-0.32, 0.055, 0.0]),
                        radius: ParamNum::Num(0.056),
                    }),
                    geom_union(GeomOp::Cone {
                        a: pv3([0.30, 0.0, -0.02]),
                        b: pv3([0.30, 0.0, -0.18]),
                        ra: ParamNum::Num(0.028),
                        rb: ParamNum::Num(0.010),
                    }),
                ],
                ..Default::default()
            },
        );
        if let Some(c) = b.p.comp_mut(forearm) {
            c.material = Some("weld_robot_orange".into());
        }
        let elbow_drive = b.add(
            "motor_rot",
            "ElbowDrive",
            860.0,
            1150.0,
            &[
                ("mode", ch("Angle")),
                ("guide", ch("Revolute")),
                ("pos", v3(-0.40, 0.0, 1.12)),
                ("axis", v3(0.0, 1.0, 0.0)),
                (
                    "fn",
                    f(FnSpec::Step {
                        t0: 0.70,
                        y0: 0.0,
                        t1: 1.50,
                        y1: -0.20,
                    }),
                ),
            ],
        );
        b.con(elbow_drive, "rotor", forearm, "frame");
        b.con(elbow_drive, "stator", upper_arm, "frame");

        ("PositionerDrive".into(), "ShoulderDrive".into())
    };

    // 1b. Industrial sheet-metal control cabinet (`Cab_`, 30.67 kg, fixed) + roof-mounted Andon (`Andon_`, 0.7 kg)
    let cab_loaded = merge_fabkit_into_project(
        &mut b.p,
        "kit_sheet_metal_enclosure",
        &FabKitMergeOpts {
            prefix: "Cab_".into(),
            pos: [-3.20, 0.40, 0.0],
            canvas_origin: [80.0, 1440.0],
            fix_root: Some(true),
            ..Default::default()
        },
    )
    .is_some();

    let andon_loaded = merge_fabkit_into_project(
        &mut b.p,
        "andon_stack_light",
        &FabKitMergeOpts {
            prefix: "Andon_".into(),
            pos: [-3.20, 0.40, 0.80],
            canvas_origin: [280.0, 1440.0],
            fix_root: Some(true),
            ..Default::default()
        },
    )
    .is_some();

    if !cab_loaded || !andon_loaded {
        let cab_pose = Transform3D::from_translation([-3.20, 0.40, 0.0]);
        if !cab_loaded
            && let Ok((cab_asm, cab_meta)) = build_kit_asset(
                "control_cabinet_din",
                SizePreset::Default,
                &BTreeMap::new(),
                cab_pose,
            )
        {
            if !andon_loaded
                && let Ok((mut andon_asm, andon_meta)) = build_kit_asset(
                    "andon_stack_light",
                    SizePreset::Default,
                    &BTreeMap::new(),
                    Transform3D::identity(),
                )
            {
                let _ = connect_assembly_ports(
                    &cab_asm,
                    &cab_meta,
                    "cable_entry",
                    &mut andon_asm,
                    &andon_meta,
                    "base_mount",
                );
                andon_plc_profile = supervisory_profile(&andon_meta.plc_io);
                b.p.assemblies.push(andon_asm);
            }
            b.p.assemblies.push(cab_asm);
        } else if !andon_loaded
            && let Ok((andon_asm, andon_meta)) = build_kit_asset(
                "andon_stack_light",
                SizePreset::Default,
                &BTreeMap::new(),
                Transform3D::from_translation([-3.20, 0.40, 0.80]),
            )
        {
            andon_plc_profile = supervisory_profile(&andon_meta.plc_io);
            b.p.assemblies.push(andon_asm);
        }
    }

    // 1c. Operator HMI station (`Hmi_`, 14.63 kg, mounted on a floor-bolted steel pedestal column)
    if merge_fabkit_into_project(
        &mut b.p,
        "kit_hmi_panel",
        &FabKitMergeOpts {
            prefix: "Hmi_".into(),
            pos: [-2.80, -0.90, 1.15],
            canvas_origin: [480.0, 1440.0],
            fix_root: Some(true),
            ..Default::default()
        },
    )
    .is_some()
    {
        let hmi_col = b.add(
            "body",
            "HmiPedestal",
            660.0,
            1440.0,
            &[
                ("fixed", yes()),
                ("mass_mode", ch("Given mass and inertia")),
                ("mass", n(22.0)),
                ("inertia", v3(2.5, 2.5, 0.2)),
                ("pos", v3(-2.80, -0.90, 0.575)),
            ],
        );
        b.set_geom(hmi_col, cyl_asset("HmiPedestal", [0.0, 0.0, -0.575], [0.0, 0.0, 0.575], 0.055));
        if let Some(c) = b.p.comp_mut(hmi_col) {
            c.material = Some("steel_s355".into());
        }
        let hmi_base = b.add(
            "body",
            "HmiBasePlate",
            820.0,
            1440.0,
            &[
                ("fixed", yes()),
                ("mass_mode", ch("Given mass and inertia")),
                ("mass", n(12.0)),
                ("inertia", v3(0.2, 0.2, 0.4)),
                ("pos", v3(-2.80, -0.90, 0.015)),
            ],
        );
        b.set_geom(hmi_base, box_asset("HmiBasePlate", [0.0; 3], [0.42, 0.42, 0.03], [0.0; 3]));
        if let Some(c) = b.p.comp_mut(hmi_base) {
            c.material = Some("steel_s355".into());
        }
    } else if let Ok((hmi_asm, _)) = build_kit_asset(
        "hmi_pedestal",
        SizePreset::Default,
        &BTreeMap::new(),
        Transform3D::from_translation([-2.80, -0.90, 0.0]),
    ) {
        b.p.assemblies.push(hmi_asm);
    }

    // 1d. MDR zero-pressure accumulation conveyor (`Mdr_` at [0.0, 2.75, 0.0])
    let mdr_loaded = if let Some(mdr) = merge_fabkit_into_project(
        &mut b.p,
        "mdr_accumulation_conveyor",
        &FabKitMergeOpts {
            prefix: "Mdr_".into(),
            pos: [0.0, 2.75, 0.0],
            canvas_origin: [80.0, 1600.0],
            ..Default::default()
        },
    ) {
        // Advance ProductBox_01 smoothly toward tunnel outfeed; hold queued boxes 02/03 at rest
        mdr.set_motor(
            &mut b.p,
            "ProductBox_01",
            "Position",
            FnSpec::Step {
                t0: 0.20,
                y0: 0.0,
                t1: 1.80,
                y1: 0.35,
            },
        );
        mdr.lock_joint(&mut b.p, "ProductBox_02");
        mdr.lock_joint(&mut b.p, "ProductBox_03");
        for zone in [
            "ZoneCard_01_RollerDrive",
            "ZoneCard_02_RollerDrive",
            "ZoneCard_03_RollerDrive",
            "ZoneCard_04_RollerDrive",
            "ZoneCard_05_RollerDrive",
            "ZoneCard_06_RollerDrive",
        ] {
            mdr.set_motor(
                &mut b.p,
                zone,
                "Speed",
                FnSpec::Step {
                    t0: 0.05,
                    y0: 0.0,
                    t1: 0.25,
                    y1: 6.0,
                },
            );
        }
        true
    } else {
        false
    };

    // 1e. Vision inspection tunnel (`Vis_` placed flush at MDR outfeed; local conveyor y = +0.1775 -> y = 2.573)
    let vis_loaded = if let Some(vis) = merge_fabkit_into_project(
        &mut b.p,
        "vision_inspection_tunnel",
        &FabKitMergeOpts {
            prefix: "Vis_".into(),
            pos: [2.61, 2.573, 0.0],
            canvas_origin: [80.0, 1920.0],
            ..Default::default()
        },
    ) {
        // Remove frozen pre-baked placeholder boxes inside Vis_VisionInspectionTunnel so
        // Mdr_ProductBox_01 advances cleanly into the tunnel without colliding with Vis_DefectPack.
        for static_box in ["DefectPack", "RejectPack", "ProductBox_01", "ProductBox_02"] {
            if let Some(jid) = vis.joint(static_box) {
                b.p.remove(jid);
            }
            if let Some(bid) = vis.body(static_box) {
                b.p.remove(bid);
            }
        }
        // Hold RejectPusher retracted in Case 0 nominal; extend +0.35 m on Case 1 arc-loss defect
        if let Some(rej_cid) = vis.set_motor(
            &mut b.p,
            "RejectPusher",
            "Position",
            FnSpec::Step {
                t0: 1.55,
                y0: 0.0,
                t1: 1.85,
                y1: 0.0,
            },
        ) {
            if let Some(c) = b.p.comp_mut(rej_cid) {
                c.fn_exprs.insert("fn.step.y1".into(), "reject_stroke".into());
            }
            has_vis_reject_pusher = true;
        }
        for locked in ["HoodAccessDoor", "Belt", "HeadDrum", "TailDrum"] {
            vis.lock_joint(&mut b.p, locked);
        }
        true
    } else {
        false
    };

    if !mdr_loaded || !vis_loaded {
        let mut conv_ov = BTreeMap::new();
        conv_ov.insert("zone_count".into(), 4.0);
        conv_ov.insert("lane_width".into(), 0.60);
        conv_ov.insert("conveying_height".into(), 0.85);
        if !mdr_loaded
            && let Ok((conv_asm, conv_meta)) = build_kit_asset(
                "mdr_accumulation_conveyor",
                SizePreset::Default,
                &conv_ov,
                Transform3D::from_translation([0.0, 2.75, 0.0]),
            )
        {
            if !vis_loaded {
                let mut tun_ov = BTreeMap::new();
                tun_ov.insert("lane_width".into(), 0.60);
                tun_ov.insert("conveying_height".into(), 0.85);
                if let Ok((mut tun_asm, tun_meta)) = build_kit_asset(
                    "vision_inspection_tunnel",
                    SizePreset::Default,
                    &tun_ov,
                    Transform3D::identity(),
                ) {
                    let _ = connect_assembly_ports(
                        &conv_asm,
                        &conv_meta,
                        "conveyor_out",
                        &mut tun_asm,
                        &tun_meta,
                        "conveyor_in",
                    );
                    b.p.assemblies.push(tun_asm);
                }
            }
            b.p.assemblies.push(conv_asm);
        } else if !vis_loaded {
            let mut tun_ov = BTreeMap::new();
            tun_ov.insert("lane_width".into(), 0.60);
            tun_ov.insert("conveying_height".into(), 0.85);
            if let Ok((tun_asm, _)) = build_kit_asset(
                "vision_inspection_tunnel",
                SizePreset::Default,
                &tun_ov,
                Transform3D::from_translation([2.61, 2.75, 0.0]),
            ) {
                b.p.assemblies.push(tun_asm);
            }
        }
    }

    // 1f. Lifting AMR (`Amr_` at [-2.20, -1.80, 0.0], free on floor via planar joint)
    let (amr_root_id, amr_root_name, amr_mass, amr_izz): (u32, String, f64, f64) =
        if let Some(amr) = merge_fabkit_into_project(
            &mut b.p,
            "lifting_amr",
            &FabKitMergeOpts {
                prefix: "Amr_".into(),
                pos: AMR_START_POS,
                canvas_origin: [80.0, 2240.0],
                fix_root: Some(false),
                ..Default::default()
            },
        ) {
            // Spin both drive wheels smoothly in kinematic rolling sync (dtheta = dx / r_wheel)
            let wheel_dtheta = AMR_TRANSIT_DX / AMR_WHEEL_RADIUS_M;
            for wj in ["DriveWheel_01", "DriveWheel_02"] {
                amr.set_motor(
                    &mut b.p,
                    wj,
                    "Angle",
                    FnSpec::Step {
                        t0: 0.20,
                        y0: 0.0,
                        t1: 1.80,
                        y1: wheel_dtheta,
                    },
                );
            }
            for locked in [
                "CasterFork_01",
                "CasterFork_02",
                "CasterFork_03",
                "CasterFork_04",
                "CasterFork_01_CasterWheel",
                "CasterFork_02_CasterWheel",
                "CasterFork_03_CasterWheel",
                "CasterFork_04_CasterWheel",
                "LiftPlate",
            ] {
                amr.lock_joint(&mut b.p, locked);
            }
            let rid = amr
                .body("LiftingAmr")
                .or(amr.root_body)
                .expect("lifting_amr must provide root body");
            let rname = b
                .p
                .comp(rid)
                .map(|c| c.name.clone())
                .unwrap_or_else(|| "Amr_LiftingAmr".into());
            (rid, rname, AMR_FABKIT_MASS_KG, AMR_FABKIT_IZZ_KGM2)
        } else {
            if let Ok((amr_asm, _)) = build_kit_asset(
                "amr_lidar_platform",
                SizePreset::Default,
                &BTreeMap::new(),
                Transform3D::from_translation(AMR_START_POS),
            ) {
                b.p.assemblies.push(amr_asm);
            }
            let amr_chassis = b.add(
                "body",
                "AmrChassis",
                80.0,
                2240.0,
                &[
                    ("mass_mode", ch("Given mass and inertia")),
                    ("mass", n(AMR_FALLBACK_MASS_KG)),
                    ("inertia", v3(4.0, 6.0, AMR_FALLBACK_IZZ_KGM2)),
                    ("pos", v3(AMR_START_POS[0], AMR_START_POS[1], 0.25)),
                ],
            );
            b.set_geom(
                amr_chassis,
                GeometryAsset {
                    name: "AmrChassis".into(),
                    dim: GeomDim::D3,
                    features: vec![
                        geom_union(GeomOp::Box {
                            center: pv3([0.0, 0.0, -0.02]),
                            size: pv3([0.86, 0.54, 0.20]),
                            rot_deg: pv3([0.0; 3]),
                        }),
                        geom_union(GeomOp::Box {
                            center: pv3([0.0, 0.0, 0.095]),
                            size: pv3([0.90, 0.65, 0.03]),
                            rot_deg: pv3([0.0; 3]),
                        }),
                        geom_union(GeomOp::Cylinder {
                            a: pv3([0.36, 0.0, 0.11]),
                            b: pv3([0.36, 0.0, 0.42]),
                            radius: ParamNum::Num(0.022),
                        }),
                        geom_union(GeomOp::Cylinder {
                            a: pv3([0.36, 0.0, 0.42]),
                            b: pv3([0.36, 0.0, 0.495]),
                            radius: ParamNum::Num(0.052),
                        }),
                    ],
                    ..Default::default()
                },
            );
            if let Some(c) = b.p.comp_mut(amr_chassis) {
                c.material = Some("sheet_metal_enclosure".into());
            }
            (
                amr_chassis,
                "AmrChassis".into(),
                AMR_FALLBACK_MASS_KG,
                AMR_FALLBACK_IZZ_KGM2,
            )
        };

    // =========================================================================
    // 2. Lane 2 — Moving-Goldak 3D Thermal Welding FEA (Nominal vs Arc-Loss)
    // =========================================================================
    let weld_plate = b.add(
        "fe_solid",
        "WeldPlate",
        420.0,
        260.0,
        &[
            ("physics", ch("Thermal (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("rho", n(PLATE_RHO)),
            ("k", n(PLATE_K)),
            ("cp", n(PLATE_CP)),
            ("T0", n(T_INIT_K)),
        ],
    );
    if let Some(c) = b.p.comp_mut(weld_plate) {
        c.material = Some("weld_brushed_s355".into());
    }
    b.set_geom_mesh(
        weld_plate,
        solid_box_asset(
            [PLATE_X0, PLATE_YC - 0.5 * PLATE_LY, PLATE_Z0],
            [PLATE_X0 + PLATE_LX, PLATE_YC + 0.5 * PLATE_LY, PLATE_Z0 + PLATE_LZ],
            vec![
                all_iface("body"),
                plane_iface(
                    "top",
                    [PLATE_X0 + 0.5 * PLATE_LX, PLATE_YC, PLATE_Z0 + PLATE_LZ],
                    [0.0, 0.0, 1.0],
                ),
                plane_iface(
                    "bottom",
                    [PLATE_X0 + 0.5 * PLATE_LX, PLATE_YC, PLATE_Z0],
                    [0.0, 0.0, 1.0],
                ),
            ],
            0.010,
        ),
        ElemShape::Hex8,
        0.010,
        0.010,
        1.3,
    );

    // Moving Goldak double-ellipsoid heat source traversing x = -0.452 -> -0.388 m during Step 2 (0.70..1.50 s)
    let arc_power_table = FnSpec::Table {
        pts: vec![
            [0.00, 0.0],
            [0.68, 0.0],
            [0.70, ARC_POWER_NOM],
            [0.98, ARC_POWER_NOM],
            [1.00, ARC_POWER_NOM],
            [1.20, ARC_POWER_NOM],
            [1.22, ARC_POWER_NOM],
            [1.48, ARC_POWER_NOM],
            [1.50, 0.0],
            [2.00, 0.0],
        ],
    };
    let weld_arc = b.add(
        "heat_source_moving",
        "WeldArc",
        120.0,
        260.0,
        &[
            ("heat_model", ch("Goldak double-ellipsoid")),
            ("power", f(arc_power_table)),
            ("eta", n(ARC_ETA)),
            ("speed", n(ARC_SPEED)),
            ("start_pos", v3(PLATE_X0 + 0.018 - ARC_SPEED * 0.70, PLATE_YC, PLATE_Z0 + PLATE_LZ)),
            ("end_pos", v3(PLATE_X0 + 0.082, PLATE_YC, PLATE_Z0 + PLATE_LZ)),
            ("up", v3(0.0, 0.0, 1.0)),
            ("a", n(0.012)),
            ("b", n(0.010)),
            ("c_f", n(0.008)),
            ("c_r", n(0.016)),
            ("f_f", n(0.6)),
        ],
    );
    if let Some(c) = b.p.comp_mut(weld_arc) {
        c.fn_exprs.insert("power.table.4.y".into(), "p_mid".into());
        c.fn_exprs.insert("power.table.5.y".into(), "p_mid".into());
    }
    b.con(weld_arc, "region", weld_plate, "body");

    let air_cool = b.add(
        "convection_bc",
        "AirCooling",
        680.0,
        215.0,
        &[("h", n(25.0)), ("Tinf", fc(T_INIT_K))],
    );
    let fix_chill = b.add(
        "convection_bc",
        "FixtureChill",
        680.0,
        305.0,
        &[("h", n(200.0)), ("Tinf", fc(T_INIT_K))],
    );
    b.con(air_cool, "surface", weld_plate, "top");
    b.con(fix_chill, "surface", weld_plate, "bottom");

    // =========================================================================
    // 3. Lane 3 — VBD Cloth Tarp Uncover atop Cell_FixtureA (t = 0.05..0.40 s)
    // =========================================================================
    let pull_bar = b.add(
        "body",
        "PullBar",
        460.0,
        430.0,
        &[
            ("mass", n(1.2)),
            ("pos", v3(-0.65, PLATE_YC, PLATE_Z0 + 0.045)),
            ("collide", yes()),
            ("friction", n(0.65)),
            ("restitution", n(0.05)),
            ("young", n(4.0e5)),
        ],
    );
    b.set_geom(
        pull_bar,
        box_asset("PullBar", [0.0; 3], [0.04, 0.34, 0.06], [0.0; 3]),
    );
    if let Some(c) = b.p.comp_mut(pull_bar) {
        c.material = Some("clamp_anodized_dark_steel".into());
    }
    let tarp_rail = b.add(
        "prismatic",
        "TarpRail",
        260.0,
        395.0,
        &[("pos", v3(-0.65, PLATE_YC, PLATE_Z0 + 0.045)), ("axis", v3(1.0, 0.0, 0.0))],
    );
    let tarp_drive = b.add(
        "motor_lin",
        "TarpDrive",
        260.0,
        465.0,
        &[
            ("mode", ch("Position")),
            ("guide", ch("Free")),
            ("pos", v3(-0.65, PLATE_YC, PLATE_Z0 + 0.045)),
            ("axis", v3(1.0, 0.0, 0.0)),
            (
                "fn",
                f(FnSpec::Step {
                    t0: 0.05,
                    y0: 0.0,
                    t1: 0.40,
                    y1: 0.30,
                }),
            ),
        ],
    );
    b.con(tarp_rail, "A", pull_bar, "frame");
    b.con(tarp_rail, "B", gnd, "frame");
    b.con(tarp_drive, "slider", pull_bar, "frame");
    b.con(tarp_drive, "guide", gnd, "frame");

    b.add(
        "vbd_body",
        "Tarp",
        680.0,
        430.0,
        &[
            ("kind", ch("Cloth Sheet")),
            ("dims", v3(0.36, 0.28, 0.002)),
            ("pos", v3(PLATE_X0 + 0.5 * PLATE_LX, PLATE_YC, PLATE_Z0 + PLATE_LZ + 0.004)),
            ("nx", i(6)),
            ("ny", i(6)),
            ("nz", i(1)),
            ("rho", n(350.0)),
            ("young", n(4.0e4)),
            ("nu", n(0.30)),
            ("bending", n(4.0e-4)),
            ("damping", n(0.006)),
            ("substeps", i(2)),
            ("iterations", i(6)),
            ("pin_mode", ch("None")),
            ("friction", n(1.0)),
            ("floor_z", n(PLATE_Z0 + PLATE_LZ)),
            ("coupled_bodies", txt("PullBar")),
            ("backend", ch("Auto (GPU)")),
        ],
    );

    // =========================================================================
    // 4. Lane 4 — Dropped M12 Steel Bolt Impact Audio Source
    // =========================================================================
    let fixture_floor = b.add(
        "floor",
        "FixtureFloor",
        300.0,
        680.0,
        &[
            ("friction", n(0.30)),
            ("restitution", n(BOLT_REST)),
            ("young", n(4.0e5)),
        ],
    );
    b.set_geom(
        fixture_floor,
        box_asset("FixtureFloor", [0.25, -0.30, -0.05], [8.5, 8.2, 0.10], [0.0; 3]),
    );
    if let Some(c) = b.p.comp_mut(fixture_floor) {
        c.material = Some("factory_concrete_floor".into());
    }

    let bolt = b.add(
        "body",
        "Bolt",
        300.0,
        580.0,
        &[
            ("mass", n(BOLT_MASS)),
            ("pos", v3(-0.90, -0.35, BOLT_DROP_H + BOLT_HALF_H)),
            ("collide", yes()),
            ("friction", n(0.30)),
            ("restitution", n(BOLT_REST)),
            ("young", n(4.0e5)),
        ],
    );
    b.set_geom(
        bolt,
        cyl_asset("M12Bolt", [0.0, 0.0, -BOLT_HALF_H], [0.0, 0.0, BOLT_HALF_H], 0.010),
    );
    if let Some(c) = b.p.comp_mut(bolt) {
        c.material = Some("steel_aisi304".into());
    }
    let bolt_hold = b.add(
        "force",
        "BoltHold",
        120.0,
        580.0,
        &[
            ("type", ch("Force")),
            ("mode", ch("Direction × f(t)")),
            ("dir", v3(0.0, 0.0, BOLT_MASS * G)),
            (
                "fn",
                f(FnSpec::Pulse {
                    t_on: 0.0,
                    t_off: BOLT_T_DROP,
                    value: 1.0,
                }),
            ),
            ("point", v3(0.0, 0.0, 0.0)),
            ("local", yes()),
        ],
    );
    b.con(bolt_hold, "to", bolt, "frame");

    let bolt_contact = b.add(
        "sensor_contact",
        "BoltContact",
        500.0,
        580.0,
        &[("counterpart", txt("FixtureFloor")), ("rate", n(0.0))],
    );
    b.con(bolt_contact, "body", bolt, "frame");

    // =========================================================================
    // 5. Lane 5 — Lifting AMR Corridor Motion, 3D LiDAR & 720-Ray PL-ICP Localizer
    // =========================================================================
    let amr_pos0 = b
        .p
        .comp(amr_root_id)
        .and_then(|c| match c.params.get("pos") {
            Some(Value::Vec3(p)) => Some(*p),
            _ => None,
        })
        .unwrap_or(AMR_START_POS);
    let amr_com = b
        .p
        .comp(amr_root_id)
        .and_then(|c| match c.params.get("com") {
            Some(Value::Vec3(p)) => Some(*p),
            _ => None,
        })
        .unwrap_or([0.0; 3]);

    // Constrain Lifting AMR cleanly on the factory floor plane (normal +Z; X, Y, yaw free)
    let amr_plane = b.add(
        "planar",
        "AmrFloorPlane",
        520.0,
        880.0,
        &[
            ("pos", v3(amr_pos0[0], amr_pos0[1], amr_pos0[2])),
            ("axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    b.con(amr_plane, "A", amr_root_id, "frame");
    b.con(amr_plane, "B", gnd, "frame");

    // Free-guide planar traction, lateral lane-keeping, and yaw actuators through AMR CoM
    let amr_fx = b.add(
        "motor_lin",
        "AmrTractionX",
        320.0,
        800.0,
        &[
            ("mode", ch("Force")),
            ("guide", ch("Free")),
            ("loc_mode", ch("Relative to A")),
            ("offset", v3(amr_com[0], amr_com[1], amr_com[2])),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("fn", fc(0.0)),
        ],
    );
    b.con(amr_fx, "slider", amr_root_id, "frame");
    b.con(amr_fx, "guide", gnd, "frame");

    let amr_fy = b.add(
        "motor_lin",
        "AmrLateralY",
        320.0,
        880.0,
        &[
            ("mode", ch("Force")),
            ("guide", ch("Free")),
            ("loc_mode", ch("Relative to A")),
            ("offset", v3(amr_com[0], amr_com[1], amr_com[2])),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("fn", fc(0.0)),
        ],
    );
    b.con(amr_fy, "slider", amr_root_id, "frame");
    b.con(amr_fy, "guide", gnd, "frame");

    let amr_tz = b.add(
        "motor_rot",
        "AmrYawTorque",
        320.0,
        960.0,
        &[
            ("mode", ch("Torque")),
            ("guide", ch("Free")),
            ("loc_mode", ch("Relative to A")),
            ("offset", v3(amr_com[0], amr_com[1], amr_com[2])),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("fn", fc(0.0)),
        ],
    );
    b.con(amr_tz, "rotor", amr_root_id, "frame");
    b.con(amr_tz, "stator", gnd, "frame");

    // Critically damped corridor waypoint PD controllers tuned for `amr_mass` (~250 kg FabKit / 65 kg fallback)
    // Natural frequency omega_n = 4.0 rad/s, damping ratio zeta = 0.9 -> K_p = m*omega_n^2, K_d = 2*zeta*m*omega_n
    let wn = 4.0;
    let zeta = 0.9;
    let kp_xy = amr_mass * wn * wn;
    let kd_xy = 2.0 * zeta * amr_mass * wn;
    let f_lim_x = 6.0 * amr_mass;
    let f_lim_y = 4.0 * amr_mass;
    let deg_to_rad = std::f64::consts::PI / 180.0;
    let kp_yaw = amr_izz * wn * wn * deg_to_rad;
    let kd_yaw = 2.0 * zeta * amr_izz * wn * deg_to_rad;

    b.add(
        "ctl_pid",
        "AmrDriveX",
        100.0,
        800.0,
        &[
            ("meas", txt(&format!("{amr_root_name} | position x"))),
            (
                "sp",
                f(FnSpec::Step {
                    t0: 0.20,
                    y0: amr_pos0[0],
                    t1: 1.80,
                    y1: amr_pos0[0] + AMR_TRANSIT_DX,
                }),
            ),
            ("target", txt("AmrTractionX | fn")),
            ("kp", n(kp_xy)),
            ("ki", n(0.0)),
            ("kd", n(kd_xy)),
            ("kd_tau", n(0.02)),
            ("u_min", n(-f_lim_x)),
            ("u_max", n(f_lim_x)),
        ],
    );
    b.add(
        "ctl_pid",
        "AmrLaneY",
        100.0,
        880.0,
        &[
            ("meas", txt(&format!("{amr_root_name} | position y"))),
            (
                "sp",
                f(FnSpec::Step {
                    t0: 0.15,
                    y0: amr_pos0[1],
                    t1: 0.85,
                    y1: amr_pos0[1] + AMR_TRANSIT_DY,
                }),
            ),
            ("target", txt("AmrLateralY | fn")),
            ("kp", n(kp_xy)),
            ("ki", n(0.0)),
            ("kd", n(kd_xy)),
            ("kd_tau", n(0.02)),
            ("u_min", n(-f_lim_y)),
            ("u_max", n(f_lim_y)),
        ],
    );
    b.add(
        "ctl_pid",
        "AmrHeading",
        100.0,
        960.0,
        &[
            ("meas", txt(&format!("{amr_root_name} | orientation yaw (Z)"))),
            ("sp", fc(0.0)),
            ("target", txt("AmrYawTorque | fn")),
            ("kp", n(kp_yaw)),
            ("ki", n(0.0)),
            ("kd", n(kd_yaw)),
            ("kd_tau", n(0.02)),
            ("u_min", n(-300.0)),
            ("u_max", n(300.0)),
        ],
    );

    // Low-profile steel safety bollards marking the AMR aisle boundary (unobstructed camera view
    // while providing crisp cylindrical LiDAR reference landmarks alongside the FabKit cell fence).
    for (name, pos, x_ui) in [
        ("AisleBollardWest", [-3.40, -3.10, 0.45], 740.0_f32),
        ("AisleBollardSouth", [-1.00, -3.95, 0.45], 940.0_f32),
        ("AisleBollardEast", [1.35, -3.10, 0.45], 1120.0_f32),
    ] {
        let bol = b.add(
            "body",
            name,
            x_ui,
            930.0,
            &[
                ("fixed", yes()),
                ("mass_mode", ch("Given mass and inertia")),
                ("mass", n(35.0)),
                ("inertia", v3(3.0, 3.0, 0.4)),
                ("pos", v3(pos[0], pos[1], pos[2])),
            ],
        );
        b.set_geom(bol, cyl_asset(name, [0.0, 0.0, -0.45], [0.0, 0.0, 0.45], 0.08));
        if let Some(c) = b.p.comp_mut(bol) {
            c.material = Some("bollard_safety_yellow".into());
        }
    }

    let amr_lidar = b.add(
        "sens_lidar",
        "AmrLidar",
        740.0,
        820.0,
        &[
            ("rate", n(2.5)),
            ("h_samples", i(45)),
            ("v_channels", i(2)),
            ("hfov", n(360.0)),
            ("v_max", n(4.0)),
            ("v_min", n(-4.0)),
            ("max_dist", n(15.0)),
            ("store_raw", yes()),
            ("offset", v3(0.35, 0.0, 0.56 - amr_pos0[2])),
            ("yaw", n(0.0)),
            ("pitch", n(0.0)),
        ],
    );
    b.con(amr_lidar, "body", amr_root_id, "frame");

    b.add(
        "ctl_lidar_localize",
        "AmrLocalize",
        940.0,
        820.0,
        &[
            ("lidar_comp", txt("AmrLidar")),
            ("body_comp", txt(&amr_root_name)),
            ("z_slice_m", n(0.56)),
            ("z_band_m", n(0.15)),
            ("n_rays", i(720)),
            ("fov_deg", n(360.0)),
            ("max_range_m", n(25.0)),
            ("lidar_noise_m", n(0.015)),
            ("correspondence_dist_m", n(0.75)),
            ("huber_delta_m", n(0.08)),
            ("max_iters", i(25)),
            ("point_to_line", yes()),
            ("odom_prior_pos_sigma_m", n(2.0)),
            ("odom_prior_ang_sigma_rad", n(0.50)),
            ("seed", i(2026)),
        ],
    );

    // =========================================================================
    // 6. Lane 1 — Overhead FE-Thermal Vision Inspection & PLC Cell Supervisor
    // =========================================================================
    let fix_backing = b.add(
        "body",
        "FixtureBacking",
        420.0,
        185.0,
        &[
            ("fixed", yes()),
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(5.0)),
            ("inertia", v3(0.05, 0.05, 0.05)),
            ("pos", v3(PLATE_X0 + 0.5 * PLATE_LX, PLATE_YC, PLATE_Z0 - 0.005)),
        ],
    );
    b.set_geom(
        fix_backing,
        box_asset("FixtureBacking", [0.0; 3], [0.28, 0.22, 0.008], [0.0; 3]),
    );
    if let Some(c) = b.p.comp_mut(fix_backing) {
        c.material = Some("weld_brushed_s355".into());
    }

    let cam_mount = b.add(
        "body",
        "CamMount",
        420.0,
        120.0,
        &[
            ("fixed", yes()),
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(2.0)),
            ("inertia", v3(0.02, 0.02, 0.02)),
            (
                "pos",
                v3(
                    PLATE_X0 + 0.5 * PLATE_LX,
                    PLATE_YC,
                    PLATE_Z0 + PLATE_LZ + CAM_DIST_M + 0.05,
                ),
            ),
        ],
    );
    b.set_geom(
        cam_mount,
        box_asset("CamMount", [0.0; 3], [0.07, 0.07, 0.05], [0.0; 3]),
    );
    if let Some(c) = b.p.comp_mut(cam_mount) {
        c.material = Some("clamp_anodized_dark_steel".into());
    }

    let weld_cam = b.add(
        "sens_camera",
        "WeldCam",
        620.0,
        120.0,
        &[
            ("rate", n(2.5)),
            ("mode", ch("Color (RGBA)")),
            ("width", i(64)),
            ("height", i(48)),
            ("fov", n(CAM_FOV_DEG)),
            ("light", v3(-0.42, -0.50, 2.20)),
            ("store_raw", yes()),
            ("render_fe_thermal", yes()),
            ("t_min_k", n(T_INIT_K)),
            ("t_max_k", n(520.0)),
            ("offset", v3(0.0, 0.0, -0.05)),
            ("yaw", n(90.0)),
            ("pitch", n(90.0)),
        ],
    );
    b.con(weld_cam, "body", cam_mount, "frame");

    b.add(
        "ctl_vision_measure",
        "WeldVision",
        840.0,
        120.0,
        &[
            ("camera_comp", txt("WeldCam")),
            ("mode", ch("ThermalHotspot")),
            ("threshold", n(0.35)),
            ("min_blob_px", i(4)),
            ("roi_u0", n(0.10)),
            ("roi_v0", n(0.30)),
            ("roi_u1", n(0.90)),
            ("roi_v1", n(0.70)),
            ("mm_per_px", n(0.0)),
            ("camera_distance_m", n(CAM_DIST_M)),
            ("fov_h_deg", n(CAM_FOV_DEG)),
            ("min_length_mm", n(20.0)),
            ("max_length_mm", n(110.0)),
            ("max_gap_count", i(0)),
        ],
    );

    // IEC 61131-3 SFC PLC supervisor bound via bind_plc_io_profile directly to FabKit / fallback joints
    let plc_id = b.add(
        "ctl_plc",
        "CellPLC",
        120.0,
        120.0,
        &[
            ("lang", ch("Sequential Function Chart (SFC)")),
            ("program", txt(CELL_SFC_PROGRAM)),
            ("scan_ms", n(10.0)),
            ("watchdog_ms", n(50.0)),
            ("faults", txt("[]")),
            ("safety_gate", yes()),
            ("emit_io_channels", yes()),
        ],
    );

    let door_target = if b.p.components.iter().any(|c| c.name == "Cell_ServiceAccessDoor_2") {
        "Cell_ServiceAccessDoor_2"
    } else {
        ""
    };
    let mdr_box_target = if b.p.components.iter().any(|c| c.kind == "body" && c.name == "Mdr_ProductBox_01") {
        "Mdr_ProductBox_01"
    } else {
        ""
    };
    let vis_reject_target = if b.p.components.iter().any(|c| c.kind == "body" && c.name == "Vis_RejectPusher") {
        "Vis_RejectPusher"
    } else {
        ""
    };
    let plant_io = PlcIoProfile {
        plc_ready: true,
        scan_ms: 10.0,
        cycle_summary: "Virtual welding cell live plant actuators, two-channel safety inputs, and sensors.".into(),
        signals: vec![
            io_sig("estop_ch1", PlcIoDir::Di, PlcIoType::Bool, "", 1.0, "Two-channel E-stop contact CH1 (NC)", "", ""),
            io_sig("estop_ch2", PlcIoDir::Di, PlcIoType::Bool, "", 1.0, "Two-channel E-stop contact CH2 (NC)", "", ""),
            io_sig("door_angle", PlcIoDir::Ai, PlcIoType::Real, "rad", 0.0, "Measured service access door joint angle", door_target, if door_target.is_empty() { "" } else { "angle" }),
            io_sig("arc_power_fb", PlcIoDir::Ai, PlcIoType::Real, "W", 0.0, "Effective arc heat power applied to the weld plate", "WeldArc", "heat power"),
            io_sig("bolt_contact_fn", PlcIoDir::Ai, PlcIoType::Real, "N", 0.0, "Dropped fastener normal impact force", "BoltContact", "fn"),
            io_sig("tarp_com_x", PlcIoDir::Ai, PlcIoType::Real, "m", -0.388, "VBD cloth tarp X center of mass", "Tarp", "com_x"),
            io_sig("amr_x_fb", PlcIoDir::Ai, PlcIoType::Real, "m", AMR_START_POS[0], "Lifting AMR corridor X position feedback", &amr_root_name, "position x"),
            io_sig("mdr_box_y_fb", PlcIoDir::Ai, PlcIoType::Real, "m", 2.75, "MDR accumulation conveyor box Y position feedback", mdr_box_target, if mdr_box_target.is_empty() { "" } else { "position y" }),
            io_sig("vis_reject_x_fb", PlcIoDir::Ai, PlcIoType::Real, "m", 0.0, "Vision tunnel defect reject pusher X position feedback", vis_reject_target, if vis_reject_target.is_empty() { "" } else { "position x" }),
            io_sig("pos_table_speed", PlcIoDir::Ao, PlcIoType::Real, "rad/s", 0.0, "Rotary positioner angular speed command", &pos_drive_name, "fn"),
            io_sig("arm_shoulder_speed", PlcIoDir::Ao, PlcIoType::Real, "rad/s", 0.0, "Welding robot shoulder sweep speed command", &sh_drive_name, "fn"),
            io_sig("cycle_complete", PlcIoDir::Do, PlcIoType::Bool, "", 0.0, "Latched cell cycle complete status", "", ""),
        ],
    };

    if let Some(plc_comp) = b.p.comp_mut(plc_id) {
        bind_plc_io_profile(plc_comp, &cell_plc_profile, "cell");
        bind_plc_io_profile(plc_comp, &andon_plc_profile, "andon");
        bind_plc_io_profile(plc_comp, &plant_io, "");
    }

    // Apply PBR finishes to FabKit-merged welding cell links, torch nozzle, and clamps (when present).
    for c in &mut b.p.components {
        match c.name.as_str() {
            "Cell_RobotToolFlange" | "Cell_RobotToolFlange_2" => {
                c.material = Some("weld_torch_copper".into());
            }
            n if n.starts_with("Cell_Robot") => {
                c.material = Some("weld_robot_orange".into());
            }
            "Cell_FixtureA" | "Cell_FixtureB" | "Cell_FixtureA_2" | "Cell_FixtureB_2"
            | "Cell_StationTurntable" | "Cell_StationTurntable_2" => {
                c.material = Some("clamp_anodized_dark_steel".into());
            }
            "HmiPedestal" | "HmiBasePlate" => {
                c.material = Some("weld_brushed_s355".into());
            }
            _ => {}
        }
    }

    // =========================================================================
    // 7. Parametric Cases: Nominal Continuous Weld vs. Mid-Seam Arc-Loss Fault
    // =========================================================================
    b.p.cases.cases = vec![
        Case {
            name: "Nominal continuous weld (4800 W)".into(),
            active: true,
        },
        Case {
            name: "Mid-seam arc-loss fault (0 W at 1.0..1.2 s)".into(),
            active: true,
        },
    ];
    b.p.cases.params = vec![CaseParam {
        name: "p_mid".into(),
        unit: "W".into(),
        description: "mid-seam Goldak arc power during t in [1.00, 1.20] s".into(),
        values: vec![ARC_POWER_NOM, 0.0],
    }];
    if has_vis_reject_pusher {
        b.p.cases.params.push(CaseParam {
            name: "reject_stroke".into(),
            unit: "m".into(),
            description: "vision tunnel pneumatic reject pusher stroke (0 nominal, 0.35 m defect)"
                .into(),
            values: vec![0.0, REJECT_STROKE_DEFECT_M],
        });
    }

    // =========================================================================
    // 8. Transient Study Settings (Fast, Accurate Multiphysics Co-Simulation)
    // =========================================================================
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 2.0;
    s.dt = 1.0e-2;
    s.out_dt = 2.0e-2;
    s.integrator = Integrator::EulerImplicit;
    s.contact_method = ContactMethod::Smc;
    s.stiff_contact = true;
    s.max_iters = 15;
    s.tol = 1e-6;
    s.solver = Some(if LinearSolver::PardisoMkl.available() {
        LinearSolver::PardisoMkl
    } else {
        LinearSolver::SparseQR
    });
    s.gravity = [0.0, 0.0, -G];

    b.p
}
