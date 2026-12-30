//! Clean-room pure-Rust open XML IPC-2581 reader built on `roxmltree`.
//!
//! Reads standard IPC-2581 (Rev B/C) XML elements, including KiCad 10 exports:
//! `CadHeader` units (`MM`/`MILLIMETER`, `INCH`, `MICRON`), `Spec` dielectric/conductor
//! properties, `Layer` metadata (`layerFunction`, `side`, drill `Span`), `Stackup`/`StackupLayer`
//! (skipping silkscreen/mask/paste/courtyard/fab/drill non-structural layers), `Bom` value
//! characteristics, `DictionaryStandard` pad sizes, `LogicalNet` plus net attributes on
//! `Set`/`Pin`/`Pad`, `Profile` board outline, `Component` footprints, `LayerFeature` tracks
//! (`Line`), vias (`Via`/`Hole`), copper pours (`Polygon`), and `PinRef`-linked pads into
//! [`BoardModel`].

use super::board::{
    BoardModel, Footprint, LayerKind, Net, Pad, PadShape, Point2, Stackup, StackupLayer, Track, Via, ViaKind, Zone,
};
use roxmltree::{Document, Node};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;

#[derive(Clone, Debug, Default)]
struct LayerMeta {
    function: String,
    side: String,
    span_from: Option<String>,
    span_to: Option<String>,
}

#[derive(Clone, Debug, Default)]
struct SpecProps {
    eps_r: Option<f64>,
    tan_d: Option<f64>,
    conductivity_s_m: Option<f64>,
}

/// Reads and parses an IPC-2581 `.xml` / `.cvg` file from disk.
pub fn read_ipc2581_file(path: &Path) -> Result<BoardModel, String> {
    let xml =
        std::fs::read_to_string(path).map_err(|e| format!("failed to read IPC-2581 '{}': {e}", path.display()))?;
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
        return Err(format!("expected root <IPC-2581>, got <{}>", root.tag_name().name()));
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

    // 0. Index `<Spec>`, `<Layer>`, `<BomItem>` component values, and `<DictionaryStandard>` primitives.
    let mut spec_map: HashMap<String, SpecProps> = HashMap::new();
    let mut layer_map: HashMap<String, LayerMeta> = HashMap::new();
    let mut bom_values: HashMap<String, String> = HashMap::new();
    let mut std_prims: HashMap<String, (f64, f64, PadShape)> = HashMap::new();

    for node in root.descendants().filter(|n| n.is_element()) {
        match node.tag_name().name() {
            "Spec" => {
                if let Some(id) = node.attribute("name").or_else(|| node.attribute("id")) {
                    let mut props = SpecProps::default();
                    for child in node.children().filter(|n| n.is_element()) {
                        match child.tag_name().name() {
                            "Dielectric" => {
                                let dtype = child.attribute("type").unwrap_or("").to_ascii_uppercase();
                                let val = find_descendant(&child, "Property")
                                    .and_then(|p| attr_f64(&p, "value"))
                                    .or_else(|| attr_f64(&child, "value"));
                                if let Some(v) = val {
                                    if dtype.contains("DIELECTRIC_CONSTANT") || dtype == "ER" {
                                        props.eps_r = Some(v);
                                    } else if dtype.contains("LOSS_TANGENT") || dtype == "TAND" {
                                        props.tan_d = Some(v);
                                    }
                                }
                            }
                            "Conductor" => {
                                let ctype = child.attribute("type").unwrap_or("").to_ascii_uppercase();
                                if ctype.contains("CONDUCTIVITY") {
                                    let prop = find_descendant(&child, "Property");
                                    let val =
                                        prop.and_then(|p| attr_f64(&p, "value")).or_else(|| attr_f64(&child, "value"));
                                    if let Some(v) = val {
                                        let unit = prop
                                            .and_then(|p| p.attribute("unit"))
                                            .or_else(|| child.attribute("unit"))
                                            .unwrap_or("")
                                            .trim()
                                            .to_ascii_uppercase();
                                        let scale = match unit.as_str() {
                                            "S/CM" => 100.0,
                                            "MS/M" => 1e6,
                                            "MHO/M" | "S/M" | "" => 1.0,
                                            _ => 1.0,
                                        };
                                        props.conductivity_s_m = Some(v * scale);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    spec_map.insert(id.to_string(), props);
                }
            }
            "Layer" => {
                if let Some(name) = node.attribute("name") {
                    let span = find_descendant(&node, "Span");
                    layer_map.insert(
                        name.to_string(),
                        LayerMeta {
                            function: node.attribute("layerFunction").unwrap_or("").to_ascii_uppercase(),
                            side: node.attribute("side").unwrap_or("").to_ascii_uppercase(),
                            span_from: span.and_then(|s| s.attribute("fromLayer")).map(str::to_string),
                            span_to: span.and_then(|s| s.attribute("toLayer")).map(str::to_string),
                        },
                    );
                }
            }
            "BomItem" => {
                let value_opt = node.descendants().filter(|n| n.is_element() && n.tag_name().name() == "Textual").find_map(
                    |t| {
                        let cname = t.attribute("textualCharacteristicName")?;
                        if cname.eq_ignore_ascii_case("Value") {
                            t.attribute("textualCharacteristicValue").map(str::to_string)
                        } else {
                            None
                        }
                    },
                );
                if let Some(val) = value_opt {
                    for rd in node.children().filter(|n| n.is_element() && n.tag_name().name() == "RefDes") {
                        if let Some(rname) = rd.attribute("name") {
                            bom_values.insert(rname.to_string(), val.clone());
                        }
                    }
                }
            }
            "DictionaryStandard" => {
                let dict_scale = node.attribute("units").map(unit_scale_from_str).unwrap_or(unit_scale);
                for entry in node.children().filter(|n| n.is_element() && n.tag_name().name() == "EntryStandard") {
                    let Some(id) = entry.attribute("id") else {
                        continue;
                    };
                    if let Some(rect) = find_descendant(&entry, "RectCenter") {
                        let w = attr_f64(&rect, "width").unwrap_or(0.6 / dict_scale) * dict_scale;
                        let h = attr_f64(&rect, "height").unwrap_or(w / dict_scale) * dict_scale;
                        std_prims.insert(id.to_string(), (w, h, PadShape::Rect));
                    } else if let Some(circ) = find_descendant(&entry, "Circle") {
                        let d = attr_f64(&circ, "diameter").unwrap_or(0.6 / dict_scale) * dict_scale;
                        std_prims.insert(id.to_string(), (d, d, PadShape::Circle));
                    } else if let Some(oval) = find_descendant(&entry, "Oval") {
                        let w = attr_f64(&oval, "width").unwrap_or(0.6 / dict_scale) * dict_scale;
                        let h = attr_f64(&oval, "height").unwrap_or(w / dict_scale) * dict_scale;
                        std_prims.insert(id.to_string(), (w, h, PadShape::Oval));
                    }
                }
            }
            _ => {}
        }
    }

    // 1. Stackup layers (skip non-structural silkscreen/mask/paste/courtyard/fab/drill layers).
    let mut cu_layer_set: HashSet<String> = HashSet::new();
    for node in root.descendants().filter(|n| n.is_element() && n.tag_name().name() == "StackupLayer") {
        let lname = node.attribute("layerOrGroupRef").or_else(|| node.attribute("name")).unwrap_or("Layer").to_string();
        let meta = layer_map.get(&lname);
        let func = meta.map(|m| m.function.as_str()).unwrap_or("");
        if is_non_stackup_layer(func, &lname) {
            continue;
        }

        let spec = node
            .children()
            .find(|c| c.is_element() && c.tag_name().name() == "SpecRef")
            .and_then(|sr| sr.attribute("id"))
            .and_then(|id| spec_map.get(id));

        let thickness = attr_f64(&node, "thickness").unwrap_or(0.035) * unit_scale;
        let mat = node.attribute("material").or_else(|| node.attribute("type")).unwrap_or("").to_ascii_uppercase();
        let er = attr_f64(&node, "dielectricConstant")
            .or_else(|| attr_f64(&node, "er"))
            .or_else(|| spec.and_then(|s| s.eps_r))
            .unwrap_or(4.2);
        let td = attr_f64(&node, "lossTangent")
            .or_else(|| attr_f64(&node, "tanD"))
            .or_else(|| spec.and_then(|s| s.tan_d))
            .unwrap_or(0.02);

        if is_copper_layer_meta(func, &mat, &lname) {
            let kind = if func == "PLANE"
                || func == "POWER_GROUND"
                || mat.contains("PLANE")
                || mat.contains("GROUND")
                || mat.contains("POWER")
            {
                LayerKind::Plane
            } else {
                LayerKind::Signal
            };
            let mut l = StackupLayer::copper(lname.clone(), kind, thickness / 0.035, None);
            l.thickness_mm = thickness;
            if let Some(sigma) = spec.and_then(|s| s.conductivity_s_m) {
                l.conductivity_s_m = sigma;
            }
            board.stackup.layers.push(l);
            cu_layer_set.insert(lname);
        } else if is_dielectric_layer_meta(func, &mat, &lname) {
            board.stackup.layers.push(StackupLayer::dielectric(lname, thickness, er, td));
        }
    }
    if board.stackup.layers.is_empty() {
        board.stackup = Stackup::standard_4layer();
        for (_, l) in board.stackup.copper_layers() {
            cu_layer_set.insert(l.name.clone());
        }
    }

    // 2. Board Profile outline.
    if let Some(profile) = find_descendant(&root, "Profile")
        && let Some(poly) = find_descendant(&profile, "Polygon")
    {
        board.outline_mm = parse_ipc_polygon(&poly, unit_scale);
    }

    // 3. Logical nets unioned with unique non-empty `net="..."` on `<Set>`, `<Pin>`, `<Pad>` (sorted).
    let mut net_names_set: BTreeSet<String> = BTreeSet::new();
    for node in root.descendants().filter(|n| n.is_element()) {
        match node.tag_name().name() {
            "LogicalNet" => {
                if let Some(n) = node.attribute("name").map(str::trim)
                    && !n.is_empty()
                {
                    net_names_set.insert(n.to_string());
                }
            }
            "Set" | "Pin" | "Pad" => {
                if let Some(n) = node.attribute("net").map(str::trim)
                    && !n.is_empty()
                {
                    net_names_set.insert(n.to_string());
                }
            }
            _ => {}
        }
    }
    let mut next_id = 1u32;
    for name in &net_names_set {
        let (is_power, is_ground, is_analog, is_high_speed) = classify_net_name(name);
        board.nets.push(Net {
            id: next_id,
            name: name.clone(),
            class: "Default".into(),
            is_power,
            is_ground,
            is_analog,
            is_high_speed,
            diff_pair_partner: None,
        });
        next_id += 1;
    }

    // Link differential pair partners (`_DP`/`_DN`, `_P`/`_N`, `+`/`-`) matching `kicad.rs`.
    let net_names: Vec<String> = board.nets.iter().map(|n| n.name.clone()).collect();
    for net in &mut board.nets {
        let partner = if let Some(stem) = net.name.strip_suffix("_DP") {
            Some(format!("{stem}_DN"))
        } else if let Some(stem) = net.name.strip_suffix("_DN") {
            Some(format!("{stem}_DP"))
        } else if let Some(stem) = net.name.strip_suffix("_P") {
            Some(format!("{stem}_N"))
        } else if let Some(stem) = net.name.strip_suffix("_N") {
            Some(format!("{stem}_P"))
        } else if let Some(stem) = net.name.strip_suffix('+') {
            Some(format!("{stem}-"))
        } else if let Some(stem) = net.name.strip_suffix('-') {
            Some(format!("{stem}+"))
        } else {
            None
        };
        if let Some(p) = partner
            && net_names.iter().any(|x| x == &p)
        {
            net.diff_pair_partner = Some(p);
            net.is_high_speed = true;
        }
    }

    // 4. Components (footprints).
    let mut fp_idx_by_refdes: HashMap<String, usize> = HashMap::new();
    for node in root.descendants().filter(|n| n.is_element() && n.tag_name().name() == "Component") {
        let refdes = node.attribute("refDes").unwrap_or("").to_string();
        let package = node.attribute("packageRef").unwrap_or("").to_string();
        let value = bom_values
            .get(&refdes)
            .cloned()
            .unwrap_or_else(|| node.attribute("part").unwrap_or(&package).to_string());
        let layer = node.attribute("layerRef").unwrap_or("F.Cu").to_string();
        let power_w = attr_f64(&node, "powerW").unwrap_or(0.0);
        let pos_mm = find_descendant(&node, "Location")
            .map(|loc| {
                [attr_f64(&loc, "x").unwrap_or(0.0) * unit_scale, attr_f64(&loc, "y").unwrap_or(0.0) * unit_scale]
            })
            .unwrap_or([0.0, 0.0]);
        let rot_deg = find_descendant(&node, "Xform").and_then(|x| attr_f64(&x, "rotation")).unwrap_or(0.0);

        let mut pads = Vec::new();
        for pin in node.descendants().filter(|n| n.is_element() && matches!(n.tag_name().name(), "Pin" | "Pad")) {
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

        if !refdes.is_empty() {
            fp_idx_by_refdes.insert(refdes.clone(), board.footprints.len());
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

    // 5. LayerFeature blocks: copper-only tracks (`Line`) and pours (`Polygon`), deduplicated vias (`Via`/`Hole`),
    //    and KiCad 10 `<Pad><PinRef/></Pad>` attachment onto footprints.
    let mut seen_vias: HashSet<(i64, i64, String, String, String)> = HashSet::new();
    let mut fallback_via_pads: Vec<Via> = Vec::new();
    let mut seen_fallback_vias: HashSet<(i64, i64, String)> = HashSet::new();
    let default_start_cu = board.stackup.copper_layers().first().map(|(_, l)| l.name.clone()).unwrap_or_else(|| "F.Cu".into());
    let default_end_cu = board.stackup.copper_layers().last().map(|(_, l)| l.name.clone()).unwrap_or_else(|| "B.Cu".into());

    for lf in root.descendants().filter(|n| n.is_element() && n.tag_name().name() == "LayerFeature") {
        let layer_name = lf.attribute("layerRef").unwrap_or("F.Cu").to_string();
        let meta = layer_map.get(&layer_name);
        let is_cu_layer = if let Some(m) = meta {
            !is_non_stackup_layer(&m.function, &layer_name)
                && (is_copper_layer_meta(&m.function, "", &layer_name) || cu_layer_set.contains(&layer_name))
        } else {
            cu_layer_set.contains(&layer_name) || is_copper_layer_meta("", "", &layer_name)
        };
        let is_drill_layer = meta
            .map(|m| is_drill_layer_meta(&m.function, &layer_name))
            .unwrap_or_else(|| is_drill_layer_meta("", &layer_name));
        if !is_cu_layer && !is_drill_layer {
            continue;
        }
        let span_from = meta.and_then(|m| m.span_from.clone()).unwrap_or_else(|| default_start_cu.clone());
        let span_to = meta.and_then(|m| m.span_to.clone()).unwrap_or_else(|| default_end_cu.clone());

        for set in lf.descendants().filter(|n| n.is_element() && n.tag_name().name() == "Set") {
            let net = set.attribute("net").unwrap_or("").to_string();
            let is_via_set = set.attribute("padUsage").map(|v| v.eq_ignore_ascii_case("VIA")).unwrap_or(false);

            for child in set.descendants().filter(|n| n.is_element()) {
                match child.tag_name().name() {
                    "Line" if is_cu_layer => {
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
                        let is_nonplated = child
                            .attribute("platingStatus")
                            .map(|s| s.eq_ignore_ascii_case("NONPLATED"))
                            .unwrap_or(false);
                        if child.tag_name().name() == "Hole" && is_nonplated {
                            continue;
                        }
                        let x = attr_f64(&child, "x").unwrap_or(0.0) * unit_scale;
                        let y = attr_f64(&child, "y").unwrap_or(0.0) * unit_scale;
                        let key = (
                            (x * 1000.0).round() as i64,
                            (y * 1000.0).round() as i64,
                            net.clone(),
                            span_from.clone(),
                            span_to.clone(),
                        );
                        if !seen_vias.insert(key) {
                            continue;
                        }
                        let drill_mm = attr_f64(&child, "diameter")
                            .or_else(|| attr_f64(&child, "drill"))
                            .unwrap_or(0.3 / unit_scale)
                            * unit_scale;
                        let size_mm =
                            attr_f64(&child, "padDiameter").map(|v| v * unit_scale).unwrap_or(drill_mm + 0.3);
                        board.vias.push(Via {
                            pos_mm: [x, y],
                            size_mm,
                            drill_mm,
                            plating_mm: 0.025,
                            antipad_mm: size_mm + 0.4,
                            start_layer: span_from.clone(),
                            end_layer: span_to.clone(),
                            kind: ViaKind::Through,
                            net: net.clone(),
                        });
                    }
                    "Polygon" if is_cu_layer => {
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
                    "Pad" if is_cu_layer => {
                        let p_xy = find_descendant(&child, "Location")
                            .map(|loc| {
                                [
                                    attr_f64(&loc, "x").unwrap_or(0.0) * unit_scale,
                                    attr_f64(&loc, "y").unwrap_or(0.0) * unit_scale,
                                ]
                            })
                            .unwrap_or([0.0, 0.0]);
                        let (w, h, shape) = child
                            .children()
                            .find(|c| c.is_element() && c.tag_name().name() == "StandardPrimitiveRef")
                            .and_then(|pr| pr.attribute("id"))
                            .and_then(|id| std_prims.get(id).copied())
                            .unwrap_or((0.6, 0.6, PadShape::Rect));
                        if is_via_set {
                            let key =
                                ((p_xy[0] * 1000.0).round() as i64, (p_xy[1] * 1000.0).round() as i64, net.clone());
                            if seen_fallback_vias.insert(key) {
                                let size_mm = w.max(h);
                                let drill_mm = (size_mm - 0.3).max(0.15);
                                fallback_via_pads.push(Via {
                                    pos_mm: p_xy,
                                    size_mm,
                                    drill_mm,
                                    plating_mm: 0.025,
                                    antipad_mm: size_mm + 0.4,
                                    start_layer: default_start_cu.clone(),
                                    end_layer: default_end_cu.clone(),
                                    kind: ViaKind::Through,
                                    net: net.clone(),
                                });
                            }
                        } else if let Some(pin_ref) = find_descendant(&child, "PinRef")
                            && let (Some(cref), Some(pin_num)) =
                                (pin_ref.attribute("componentRef"), pin_ref.attribute("pin"))
                            && let Some(&fp_idx) = fp_idx_by_refdes.get(cref)
                        {
                            let fp = &mut board.footprints[fp_idx];
                            if let Some(existing) = fp.pads.iter_mut().find(|p| p.number == pin_num && p.net == net) {
                                if !existing.layers.iter().any(|l| l == &layer_name) {
                                    existing.layers.push(layer_name.clone());
                                }
                            } else {
                                fp.pads.push(Pad {
                                    number: pin_num.to_string(),
                                    pos_mm: p_xy,
                                    size_mm: [w, h],
                                    shape,
                                    drill_mm: 0.0,
                                    layers: vec![layer_name.clone()],
                                    net: net.clone(),
                                });
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // Fallback: if no explicit `<Via>`/`<Hole>` elements were present, use deduplicated `padUsage="VIA"` pads.
    if board.vias.is_empty() && !fallback_via_pads.is_empty() {
        board.vias = fallback_via_pads;
    }

    // 6. Promote internal copper layers carrying a power or ground zone (or declared PLANE) to `LayerKind::Plane`.
    let cu_indices: Vec<usize> =
        board.stackup.layers.iter().enumerate().filter(|(_, l)| l.is_copper()).map(|(i, _)| i).collect();
    let first_cu = cu_indices.first().copied();
    let last_cu = cu_indices.last().copied();
    let net_map: HashMap<&str, &Net> = board.nets.iter().map(|n| (n.name.as_str(), n)).collect();
    for (idx, layer) in board.stackup.layers.iter_mut().enumerate() {
        if !layer.is_copper() {
            continue;
        }
        let is_internal = match layer_map.get(&layer.name) {
            Some(m) if !m.side.is_empty() => m.side == "INTERNAL",
            _ => Some(idx) != first_cu && Some(idx) != last_cu && layer.name != "F.Cu" && layer.name != "B.Cu",
        };
        if !is_internal {
            continue;
        }
        let mut best_plane_net: Option<String> = None;
        for z in board.zones.iter().filter(|z| z.layer == layer.name) {
            let (is_pwr, is_gnd) = net_map
                .get(z.net.as_str())
                .map(|n| (n.is_power, n.is_ground))
                .unwrap_or_else(|| {
                    let (p, g, _, _) = classify_net_name(&z.net);
                    (p, g)
                });
            if is_gnd {
                best_plane_net = Some(z.net.clone());
                break;
            } else if is_pwr && best_plane_net.is_none() {
                best_plane_net = Some(z.net.clone());
            }
        }
        if let Some(pnet) = best_plane_net {
            layer.kind = LayerKind::Plane;
            if layer.plane_net.is_none() {
                layer.plane_net = Some(pnet);
            }
        }
    }

    Ok(board)
}

fn classify_net_name(name: &str) -> (bool, bool, bool, bool) {
    let u = name.to_ascii_uppercase();
    let is_ground = u == "GND" || u.contains("GND") || u.contains("VSS") || u.contains("AGND") || u.contains("DGND");
    let is_power = !is_ground
        && (u.starts_with("VCC")
            || u.starts_with("VDD")
            || u.starts_with("+3V")
            || u.starts_with("+5V")
            || u.starts_with("+12V")
            || u.starts_with("VBUS")
            || u.contains("PWR")
            || u.contains("3V3")
            || u.contains("5V")
            || u.contains("1V8"));
    let is_analog = u.contains("ADC")
        || u.contains("DAC")
        || u.contains("AIN")
        || u.contains("VREF")
        || u.contains("AGND")
        || u.contains("ANA");
    let is_high_speed = u.contains("USB")
        || u.contains("CLK")
        || u.contains("DDR")
        || u.contains("PCIE")
        || u.contains("SERDES")
        || u.ends_with("_P")
        || u.ends_with("_N")
        || u.ends_with("_DP")
        || u.ends_with("_DN")
        || u.ends_with('+')
        || u.ends_with('-');
    (is_power, is_ground, is_analog, is_high_speed)
}

fn is_non_stackup_layer(func: &str, name: &str) -> bool {
    if matches!(
        func,
        "SILKSCREEN"
            | "SOLDERMASK"
            | "SOLDERPASTE"
            | "DOCUMENT"
            | "COURTYARD"
            | "ASSEMBLY"
            | "OTHER"
            | "DRILL"
            | "ROUTE"
            | "LEGEND"
            | "GLUE"
            | "BOARD_OUTLINE"
            | "COATINGCOND"
            | "COATINGNONCOND"
            | "MECHANICAL"
    ) {
        return true;
    }
    let ln = name.to_ascii_lowercase();
    ln.contains("silk")
        || ln.contains("mask")
        || ln.contains("paste")
        || ln.ends_with(".fab")
        || ln.contains("_fab")
        || ln.contains("crtyd")
        || ln.contains("courtyard")
        || ln.contains("adhes")
        || ln.contains("coating")
        || ln.contains("legend")
        || ln == "margin"
        || ln == "edge.cuts"
        || ln.contains("drill")
}

fn is_drill_layer_meta(func: &str, name: &str) -> bool {
    func == "DRILL" || func == "ROUTE" || name.to_ascii_lowercase().contains("drill")
}

fn is_copper_layer_meta(func: &str, mat: &str, name: &str) -> bool {
    if is_non_stackup_layer(func, name) {
        return false;
    }
    if matches!(func, "DIELPREG" | "DIELCORE" | "DIELECTRIC" | "SUBSTRATE") {
        return false;
    }
    if matches!(func, "CONDUCTOR" | "SIGNAL" | "PLANE" | "MIXED" | "POWER_GROUND") {
        return true;
    }
    if mat.contains("COPPER") || mat.contains("CONDUCTOR") || mat.contains("SIGNAL") || mat.contains("PLANE") {
        return true;
    }
    if name.ends_with(".Cu") || name.eq_ignore_ascii_case("TOP") || name.eq_ignore_ascii_case("BOTTOM") {
        return true;
    }
    name.starts_with('L') && name.len() > 1 && name[1..].bytes().all(|b| b.is_ascii_digit())
}

fn is_dielectric_layer_meta(func: &str, mat: &str, name: &str) -> bool {
    if is_non_stackup_layer(func, name) {
        return false;
    }
    matches!(func, "DIELPREG" | "DIELCORE" | "DIELECTRIC" | "SUBSTRATE")
        || func.contains("DIEL")
        || !is_copper_layer_meta(func, mat, name)
}

fn unit_scale_from_str(units: &str) -> f64 {
    match units.trim().to_ascii_uppercase().as_str() {
        "INCH" => 25.4,
        "MICRON" | "UM" => 1e-3,
        _ => 1.0,
    }
}

fn find_unit_scale(root: &Node) -> f64 {
    if let Some(hdr) = find_descendant(root, "CadHeader")
        && let Some(units) = hdr.attribute("units")
    {
        return unit_scale_from_str(units);
    }
    1.0
}

fn find_descendant<'a, 'input>(node: &Node<'a, 'input>, tag: &str) -> Option<Node<'a, 'input>> {
    node.descendants().find(|n| n.is_element() && n.tag_name().name() == tag)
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
