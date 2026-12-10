//! Clean-room pure-Rust open XML IPC-2581 reader built on `roxmltree`.
//!
//! Reads standard IPC-2581 (Rev B/C) XML elements: `CadHeader` units (`MM`, `INCH`, `MICRON`),
//! `Stackup`/`StackupLayer`, `LogicalNet`, `Profile` board outline, `Component` footprints,
//! `Pad`/`Pin`, `Line` traces, `Via`, and `Polygon` copper pours into [`BoardModel`].

use super::board::{
    BoardModel, Footprint, LayerKind, Net, Pad, PadShape, Point2, Stackup, StackupLayer, Track, Via,
    ViaKind, Zone,
};
use roxmltree::{Document, Node};
use std::path::Path;

/// Reads and parses an IPC-2581 `.xml` / `.cvg` file from disk.
pub fn read_ipc2581_file(path: &Path) -> Result<BoardModel, String> {
    let xml = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read IPC-2581 '{}': {e}", path.display()))?;
    let mut board = parse_ipc2581(&xml)?;
    if board.name.is_empty()
        && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
    {
        board.name = stem.to_string();
    }
    Ok(board)
}

/// Parses an open XML IPC-2581 document into a [`BoardModel`].
pub fn parse_ipc2581(xml: &str) -> Result<BoardModel, String> {
    let doc = Document::parse(xml).map_err(|e| format!("IPC-2581 XML parse error: {e}"))?;
    let root = doc.root_element();
    if root.tag_name().name() != "IPC-2581" {
        return Err(format!(
            "expected root <IPC-2581>, got <{}>",
            root.tag_name().name()
        ));
    }

    let version = root.attribute("revision").unwrap_or("B").to_string();
    let unit_scale = find_unit_scale(&root);

    let mut board = BoardModel {
        name: String::new(),
        source_format: "ipc2581".into(),
        source_version: version,
        stackup: Stackup::default(),
        ..Default::default()
    };

    if let Some(step) = find_descendant(&root, "Step")
        && let Some(name) = step.attribute("name")
    {
        board.name = name.to_string();
    }

    // 1. Stackup layers.
    for node in root.descendants().filter(|n| n.is_element()) {
        if node.tag_name().name() == "StackupLayer" {
            let lname = node
                .attribute("layerOrGroupRef")
                .or_else(|| node.attribute("name"))
                .unwrap_or("Layer")
                .to_string();
            let thickness = attr_f64(&node, "thickness").unwrap_or(0.035) * unit_scale;
            let mat = node
                .attribute("material")
                .or_else(|| node.attribute("type"))
                .unwrap_or("")
                .to_ascii_uppercase();
            let er = attr_f64(&node, "dielectricConstant")
                .or_else(|| attr_f64(&node, "er"))
                .unwrap_or(4.2);
            let td = attr_f64(&node, "lossTangent")
                .or_else(|| attr_f64(&node, "tanD"))
                .unwrap_or(0.02);

            let is_cu = mat.contains("COPPER")
                || mat.contains("CONDUCTOR")
                || mat.contains("SIGNAL")
                || mat.contains("PLANE")
                || lname.ends_with(".Cu")
                || lname.starts_with("L")
                || lname.eq_ignore_ascii_case("TOP")
                || lname.eq_ignore_ascii_case("BOTTOM");

            if is_cu {
                let kind = if mat.contains("PLANE") || mat.contains("GROUND") || mat.contains("POWER") {
                    LayerKind::Plane
                } else {
                    LayerKind::Signal
                };
                let mut l = StackupLayer::copper(lname, kind, thickness / 0.035, None);
                l.thickness_mm = thickness;
                board.stackup.layers.push(l);
            } else {
                board
                    .stackup
                    .layers
                    .push(StackupLayer::dielectric(lname, thickness, er, td));
            }
        }
    }
    if board.stackup.layers.is_empty() {
        board.stackup = Stackup::standard_4layer();
    }

    // 2. Board Profile outline.
    if let Some(profile) = find_descendant(&root, "Profile")
        && let Some(poly) = find_descendant(&profile, "Polygon")
    {
        board.outline_mm = parse_ipc_polygon(&poly, unit_scale);
    }

    // 3. Logical nets.
    let mut next_id = 1u32;
    for node in root
        .descendants()
        .filter(|n| n.is_element() && n.tag_name().name() == "LogicalNet")
    {
        let Some(name) = node.attribute("name") else {
            continue;
        };
        let u = name.to_ascii_uppercase();
        let is_ground = u.contains("GND") || u.contains("VSS");
        let is_power = !is_ground
            && (u.starts_with("VDD") || u.starts_with("VCC") || u.contains("3V3") || u.contains("5V") || u.contains("PWR"));
        let is_analog = u.contains("ADC") || u.contains("DAC") || u.contains("ANA") || u.contains("VREF");
        let is_high_speed = u.contains("USB") || u.contains("CLK") || u.contains("DDR") || u.ends_with("_P") || u.ends_with("_N");
        board.nets.push(Net {
            id: next_id,
            name: name.to_string(),
            class: "Default".into(),
            is_power,
            is_ground,
            is_analog,
            is_high_speed,
            diff_pair_partner: None,
        });
        next_id += 1;
    }

    // 4. Components (footprints).
    for node in root
        .descendants()
        .filter(|n| n.is_element() && n.tag_name().name() == "Component")
    {
        let refdes = node.attribute("refDes").unwrap_or("").to_string();
        let package = node.attribute("packageRef").unwrap_or("").to_string();
        let value = node.attribute("part").unwrap_or(&package).to_string();
        let layer = node.attribute("layerRef").unwrap_or("F.Cu").to_string();
        let power_w = attr_f64(&node, "powerW").unwrap_or(0.0);
        let pos_mm = find_descendant(&node, "Location")
            .map(|loc| {
                [
                    attr_f64(&loc, "x").unwrap_or(0.0) * unit_scale,
                    attr_f64(&loc, "y").unwrap_or(0.0) * unit_scale,
                ]
            })
            .unwrap_or([0.0, 0.0]);
        let rot_deg = find_descendant(&node, "Xform")
            .and_then(|x| attr_f64(&x, "rotation"))
            .unwrap_or(0.0);

        let mut pads = Vec::new();
        for pin in node
            .descendants()
            .filter(|n| n.is_element() && matches!(n.tag_name().name(), "Pin" | "Pad"))
        {
            let number = pin.attribute("number").or_else(|| pin.attribute("name")).unwrap_or("1").to_string();
            let net = pin.attribute("net").unwrap_or("").to_string();
            let p_xy = find_descendant(&pin, "Location")
                .map(|loc| {
                    [
                        attr_f64(&loc, "x").unwrap_or(pos_mm[0] / unit_scale) * unit_scale,
                        attr_f64(&loc, "y").unwrap_or(pos_mm[1] / unit_scale) * unit_scale,
                    ]
                })
                .unwrap_or(pos_mm);
            let w = attr_f64(&pin, "width").unwrap_or(0.6 / unit_scale) * unit_scale;
            let h = attr_f64(&pin, "height").unwrap_or(w / unit_scale) * unit_scale;
            pads.push(Pad {
                number,
                pos_mm: p_xy,
                size_mm: [w, h],
                shape: PadShape::Rect,
                drill_mm: attr_f64(&pin, "drill").unwrap_or(0.0) * unit_scale,
                layers: vec![layer.clone()],
                net,
            });
        }

        board.footprints.push(Footprint {
            refdes,
            value,
            package,
            pos_mm,
            rot_deg,
            layer,
            size_mm: [4.0, 4.0],
            power_w,
            pads,
        });
    }

    // 5. LayerFeature blocks: tracks (`Line`), vias (`Via` / `Hole`), copper pours (`Polygon`).
    for lf in root
        .descendants()
        .filter(|n| n.is_element() && n.tag_name().name() == "LayerFeature")
    {
        let layer_name = lf.attribute("layerRef").unwrap_or("F.Cu").to_string();
        for set in lf
            .descendants()
            .filter(|n| n.is_element() && n.tag_name().name() == "Set")
        {
            let net = set.attribute("net").unwrap_or("").to_string();
            for child in set.descendants().filter(|n| n.is_element()) {
                match child.tag_name().name() {
                    "Line" => {
                        let sx = attr_f64(&child, "startX").unwrap_or(0.0) * unit_scale;
                        let sy = attr_f64(&child, "startY").unwrap_or(0.0) * unit_scale;
                        let ex = attr_f64(&child, "endX").unwrap_or(0.0) * unit_scale;
                        let ey = attr_f64(&child, "endY").unwrap_or(0.0) * unit_scale;
                        let width_mm = find_descendant(&child, "LineDesc")
                            .and_then(|d| attr_f64(&d, "lineWidth"))
                            .or_else(|| attr_f64(&child, "lineWidth"))
                            .unwrap_or(0.25 / unit_scale)
                            * unit_scale;
                        board.tracks.push(Track {
                            start_mm: [sx, sy],
                            end_mm: [ex, ey],
                            width_mm,
                            layer: layer_name.clone(),
                            net: net.clone(),
                        });
                    }
                    "Via" | "Hole" => {
                        let x = attr_f64(&child, "x").unwrap_or(0.0) * unit_scale;
                        let y = attr_f64(&child, "y").unwrap_or(0.0) * unit_scale;
                        let drill_mm = attr_f64(&child, "diameter")
                            .or_else(|| attr_f64(&child, "drill"))
                            .unwrap_or(0.3 / unit_scale)
                            * unit_scale;
                        let size_mm = attr_f64(&child, "padDiameter")
                            .map(|v| v * unit_scale)
                            .unwrap_or(drill_mm + 0.3);
                        board.vias.push(Via {
                            pos_mm: [x, y],
                            size_mm,
                            drill_mm,
                            plating_mm: 0.025,
                            antipad_mm: size_mm + 0.4,
                            start_layer: "F.Cu".into(),
                            end_layer: "B.Cu".into(),
                            kind: ViaKind::Through,
                            net: net.clone(),
                        });
                    }
                    "Polygon" => {
                        let poly = parse_ipc_polygon(&child, unit_scale);
                        if poly.len() >= 3 {
                            board.zones.push(Zone {
                                name: format!("{net}_{layer_name}"),
                                net: net.clone(),
                                layer: layer_name.clone(),
                                outline_mm: poly.clone(),
                                filled_polygons_mm: vec![poly],
                                cutouts_mm: vec![],
                            });
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    Ok(board)
}

fn find_unit_scale(root: &Node) -> f64 {
    if let Some(hdr) = find_descendant(root, "CadHeader")
        && let Some(units) = hdr.attribute("units")
    {
        return match units.to_ascii_uppercase().as_str() {
            "INCH" => 25.4,
            "MICRON" => 1e-3,
            _ => 1.0,
        };
    }
    1.0
}

fn find_descendant<'a, 'input>(node: &Node<'a, 'input>, tag: &str) -> Option<Node<'a, 'input>> {
    node.descendants()
        .find(|n| n.is_element() && n.tag_name().name() == tag)
}

fn attr_f64(node: &Node, name: &str) -> Option<f64> {
    node.attribute(name)?.trim().parse::<f64>().ok()
}

fn parse_ipc_polygon(poly: &Node, unit_scale: f64) -> Vec<Point2> {
    let mut pts = Vec::new();
    for child in poly.children().filter(|n| n.is_element()) {
        match child.tag_name().name() {
            "PolyBegin" | "PolyStepSegment" => {
                if let (Some(x), Some(y)) = (attr_f64(&child, "x"), attr_f64(&child, "y")) {
                    pts.push([x * unit_scale, y * unit_scale]);
                }
            }
            _ => {}
        }
    }
    if pts.len() > 2 {
        let a = pts[0];
        let b = *pts.last().unwrap();
        if (a[0] - b[0]).hypot(a[1] - b[1]) < 1e-4 {
            pts.pop();
        }
    }
    pts
}
