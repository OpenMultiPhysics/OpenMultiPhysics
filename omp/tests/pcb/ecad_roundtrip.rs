//! ECAD clean-room round-trip checks: KiCad 7/8/9 s-expression parser, open XML IPC-2581 reader,
//! `geom2d` copper-layer polygon conversion, targeted `export_kicad_changes` diffing (preserving
//! routing verbatim), and `DesignIntent` board-type checklist validation.

use omp::pcb::board::BoardModel;
use omp::pcb::intent::{BoardType, DesignIntent};
use omp::pcb::ipc2581::parse_ipc2581;
use omp::pcb::kicad::{PartChange, export_kicad_changes, parse_kicad_pcb};

const KICAD8_FIXTURE: &str = r#"(kicad_pcb (version 20240108) (generator "pcbnew")
  (title_block (title "MixedSignal_Test_v8"))
  (layers
    (0 "F.Cu" signal)
    (1 "In1.Cu" power)
    (2 "In2.Cu" power)
    (31 "B.Cu" signal)
  )
  (setup
    (stackup
      (layer "F.Cu" (type "copper") (thickness 0.035))
      (layer "dielectric 1" (type "prepreg") (thickness 0.2) (epsilon_r 4.2) (loss_tangent 0.018))
      (layer "In1.Cu" (type "copper") (thickness 0.035))
      (layer "dielectric 2" (type "core") (thickness 1.06) (epsilon_r 4.4) (loss_tangent 0.02))
      (layer "In2.Cu" (type "copper") (thickness 0.035))
      (layer "dielectric 3" (type "prepreg") (thickness 0.2) (epsilon_r 4.2) (loss_tangent 0.018))
      (layer "B.Cu" (type "copper") (thickness 0.035))
    )
  )
  (net 0 "")
  (net 1 "GND")
  (net 2 "VDD_3V3")
  (net 3 "USB_DP")
  (net 4 "USB_DN")
  (net_class "Diff90" "90 Ohm USB"
    (clearance 0.2)
    (trace_width 0.28)
    (via_dia 0.5)
    (via_drill 0.25)
    (diff_pair_width 0.28)
    (diff_pair_gap 0.18)
    (add_net "USB_DP")
    (add_net "USB_DN")
  )
  (gr_rect (start 0 0) (end 80 60) (layer "Edge.Cuts"))
  (footprint "Package_QFN:QFN-32" (layer "F.Cu")
    (at 40 30 0)
    (property "Reference" "U1")
    (property "Value" "FPGA_TEST")
    (property "Power" "2.5W")
    (pad "1" smd rect (at -2 0) (size 0.5 0.5) (layers "F.Cu") (net 2 "VDD_3V3"))
    (pad "2" smd rect (at 2 0) (size 0.5 0.5) (layers "F.Cu") (net 1 "GND"))
  )
  (footprint "Capacitor_SMD:C_0402" (layer "F.Cu")
    (at 35 30 90)
    (property "Reference" "C1")
    (property "Value" "100nF")
    (pad "1" smd rect (at -0.5 0) (size 0.5 0.5) (layers "F.Cu") (net 2 "VDD_3V3"))
    (pad "2" smd rect (at 0.5 0) (size 0.5 0.5) (layers "F.Cu") (net 1 "GND"))
  )
  (segment (start 40 25) (end 60 25) (width 0.28) (layer "F.Cu") (net 3))
  (segment (start 40 25.46) (end 60 25.46) (width 0.28) (layer "F.Cu") (net 4))
  (arc (start 60 25) (mid 62 24) (end 63 22) (width 0.28) (layer "F.Cu") (net 3))
  (via (at 35 31) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 1))
  (via blind (at 42 30) (size 0.45) (drill 0.2) (layers "F.Cu" "In1.Cu") (net 2))
  (zone (net 1) (net_name "GND") (layer "In1.Cu")
    (polygon (pts (xy 1 1) (xy 79 1) (xy 79 59) (xy 1 59)))
    (filled_polygon (pts (xy 1 1) (xy 79 1) (xy 79 59) (xy 1 59)))
  )
)"#;

const KICAD7_LEGACY_FIXTURE: &str = r#"(kicad_pcb (version 20221018) (generator pcbnew)
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal))
  (net 0 "")
  (net 1 "GND")
  (net 2 "VCC_5V")
  (gr_line (start 0 0) (end 50 0) (layer "Edge.Cuts"))
  (gr_line (start 50 0) (end 50 40) (layer "Edge.Cuts"))
  (gr_line (start 50 40) (end 0 40) (layer "Edge.Cuts"))
  (gr_line (start 0 40) (end 0 0) (layer "Edge.Cuts"))
  (footprint "Capacitor_SMD:C_0603" (layer "F.Cu")
    (at 20 20)
    (fp_text reference "C10" (at 0 -1.5))
    (fp_text value "1uF" (at 0 1.5))
    (pad "1" smd rect (at -0.8 0) (size 0.8 0.8) (layers "F.Cu") (net 2 "VCC_5V"))
    (pad "2" smd rect (at 0.8 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "GND"))
  )
)"#;

const IPC2581_FIXTURE: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<IPC-2581 revision="B">
  <Content/>
  <Ecad name="OpenBoard">
    <CadHeader units="MM"/>
    <CadData>
      <Stackup name="4L">
        <StackupLayer layerOrGroupRef="F.Cu" material="COPPER" thickness="0.035"/>
        <StackupLayer layerOrGroupRef="PREPREG1" material="FR4" thickness="0.20" dielectricConstant="4.2" lossTangent="0.018"/>
        <StackupLayer layerOrGroupRef="In1.Cu" material="PLANE" thickness="0.035"/>
      </Stackup>
      <Step name="IPC_Test_Board">
        <Profile>
          <Polygon>
            <PolyBegin x="0" y="0"/>
            <PolyStepSegment x="60" y="0"/>
            <PolyStepSegment x="60" y="40"/>
            <PolyStepSegment x="0" y="40"/>
          </Polygon>
        </Profile>
        <LogicalNet name="GND"/>
        <LogicalNet name="VDD_3V3"/>
        <LogicalNet name="CLK_100M"/>
        <Component refDes="U1" packageRef="QFN-48" part="MCU_ARM" layerRef="F.Cu" powerW="1.2">
          <Location x="30" y="20"/>
          <Xform rotation="0"/>
          <Pin number="1" net="VDD_3V3" width="0.4" height="0.4"><Location x="28" y="20"/></Pin>
        </Component>
        <LayerFeature layerRef="F.Cu">
          <Set net="CLK_100M">
            <Line startX="32" startY="20" endX="50" endY="20" lineWidth="0.22"/>
            <Via x="50" y="20" diameter="0.3" padDiameter="0.6"/>
          </Set>
        </LayerFeature>
        <LayerFeature layerRef="In1.Cu">
          <Set net="GND">
            <Polygon>
              <PolyBegin x="1" y="1"/>
              <PolyStepSegment x="59" y="1"/>
              <PolyStepSegment x="59" y="39"/>
              <PolyStepSegment x="1" y="39"/>
            </Polygon>
          </Set>
        </LayerFeature>
      </Step>
    </CadData>
  </Ecad>
</IPC-2581>"#;

#[test]
fn kicad8_and_kicad7_roundtrip_and_targeted_export_diff() {
    let b8 = parse_kicad_pcb(KICAD8_FIXTURE).expect("KiCad 8/9 parse");
    assert_eq!(b8.name, "MixedSignal_Test_v8");
    assert_eq!(b8.stackup.copper_layers().len(), 4);
    assert!((b8.stackup.total_thickness_mm() - 1.60).abs() < 1e-6);
    assert_eq!(b8.nets.len(), 4);
    assert_eq!(b8.footprints.len(), 2);
    assert_eq!(b8.tracks.len(), 2);
    assert_eq!(b8.arcs.len(), 1);
    assert_eq!(b8.vias.len(), 2);
    assert_eq!(b8.zones.len(), 1);
    assert!((b8.board_area_mm2() - 4800.0).abs() < 1e-3);

    // Verify diff-pair linking and geom2d conversion.
    let dp = b8.nets.iter().find(|n| n.name == "USB_DP").unwrap();
    assert_eq!(dp.diff_pair_partner.as_deref(), Some("USB_DN"));
    let g2d_top = b8.layer_to_geom2d("F.Cu", None);
    assert!(g2d_top.features.len() >= 4, "expected tracks + pads in F.Cu geom2d");
    let g2d_gnd = b8.layer_to_geom2d("In1.Cu", Some("GND"));
    assert_eq!(g2d_gnd.features.len(), 1);

    // Targeted export_kicad_changes: move C1 and change value, verify routing untouched.
    let exp = export_kicad_changes(
        KICAD8_FIXTURE,
        &[PartChange {
            refdes: "C1".into(),
            new_pos_mm: Some([37.5, 30.0]),
            new_rot_deg: Some(0.0),
            new_value: Some("470nF".into()),
            reason: "Reduce decap mounting ESL".into(),
        }],
    );
    assert_eq!(exp.applied_refdes, vec!["C1"]);
    assert!(exp.missing_refdes.is_empty());
    assert!(exp.unified_diff.contains("470nF"));
    let b8_after = parse_kicad_pcb(&exp.updated_text).expect("re-parse patched KiCad");
    let c1 = b8_after.footprints.iter().find(|f| f.refdes == "C1").unwrap();
    assert!((c1.pos_mm[0] - 37.5).abs() < 1e-4);
    assert_eq!(c1.value, "470nF");
    // Tracks and vias must be preserved identically (never re-routed).
    assert_eq!(b8_after.tracks, b8.tracks);
    assert_eq!(b8_after.vias, b8.vias);

    // KiCad 7 legacy fp_text & gr_line Edge.Cuts outline.
    let b7 = parse_kicad_pcb(KICAD7_LEGACY_FIXTURE).expect("KiCad 7 parse");
    assert_eq!(b7.footprints.len(), 1);
    assert_eq!(b7.footprints[0].refdes, "C10");
    assert_eq!(b7.footprints[0].value, "1uF");
    assert!((b7.board_area_mm2() - 2000.0).abs() < 1e-2);
}

#[test]
fn ipc2581_xml_reader_and_design_intent_checklists() {
    let board = parse_ipc2581(IPC2581_FIXTURE).expect("IPC-2581 parse");
    assert_eq!(board.name, "IPC_Test_Board");
    assert_eq!(board.stackup.copper_layers().len(), 2);
    assert_eq!(board.nets.len(), 3);
    assert_eq!(board.footprints.len(), 1);
    assert!((board.footprints[0].power_w - 1.2).abs() < 1e-6);
    assert_eq!(board.tracks.len(), 1);
    assert_eq!(board.vias.len(), 1);
    assert_eq!(board.zones.len(), 1);
    assert!((board.board_area_mm2() - 2400.0).abs() < 1e-2);

    // DesignIntent JSON round-trip and unchecked checklist detection.
    let sample = BoardModel::sample_4layer_mixed_signal();
    let intent = DesignIntent::from_board_defaults(&sample, BoardType::MixedSignal);
    let json = intent.to_json().expect("serialize intent");
    let parsed = DesignIntent::from_json(&json).expect("deserialize intent");
    assert_eq!(intent, parsed);
    let unchecked = parsed.unchecked_items();
    assert!(
        unchecked.iter().any(|u| u.contains("analog_digital_partition")),
        "expected missing analog/digital zone checklist item, got {unchecked:?}"
    );
    assert!(
        unchecked.iter().any(|u| u.contains("Unconfirmed")),
        "expected unconfirmed inferred datasheet items"
    );
}
