//! Clean-room pure-Rust KiCad 7–9 `.kicad_pcb` s-expression parser and targeted change exporter.
//!
//! No GPL libraries (`pcbnew`) are linked. The parser supports KiCad 7, 8, and 9 syntax variants
//! (`footprint`/`module`, `property "Reference"`/`fp_text reference`, `gr_rect`/`gr_line`/`gr_poly`
//! on `Edge.Cuts`, `segment`, `arc`, `via` through/blind/micro, `zone`/`filled_polygon`,
//! `setup`/`stackup`, `net`, and `net_class`).
//!
//! [`export_kicad_changes`] applies **only** component placement moves, rotations, and component
//! value updates (e.g., decoupling capacitor selection) while preserving all existing routing and
//! producing a reviewable unified diff.

use super::board::{
    ArcTrack, BoardModel, Footprint, LayerKind, Net, NetClass, Pad, PadShape, Point2, Stackup,
    StackupLayer, Track, Via, ViaKind, Zone,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

/// Parsed S-expression node.
#[derive(Clone, Debug, PartialEq)]
pub enum SExpr {
    Atom(String),
    Str(String),
    List(Vec<SExpr>),
}

impl SExpr {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            SExpr::Atom(s) | SExpr::Str(s) => Some(s.as_str()),
            SExpr::List(_) => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        self.as_str()?.parse::<f64>().ok()
    }

    pub fn as_u32(&self) -> Option<u32> {
        self.as_str()?.parse::<u32>().ok()
    }

    pub fn as_list(&self) -> Option<&[SExpr]> {
        match self {
            SExpr::List(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn tag(&self) -> Option<&str> {
        self.as_list()?.first()?.as_str()
    }

    pub fn child(&self, name: &str) -> Option<&SExpr> {
        self.as_list()?
            .iter()
            .skip(1)
            .find(|node| node.tag() == Some(name))
    }

    pub fn children<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a SExpr> {
        self.as_list()
            .into_iter()
            .flatten()
            .skip(1)
            .filter(move |node| node.tag() == Some(name))
    }
}

/// Tokenizes and parses a KiCad s-expression string.
pub fn parse_sexpr(input: &str) -> Result<SExpr, String> {
    let bytes = input.as_bytes();
    let mut pos = 0usize;
    let mut stack: Vec<Vec<SExpr>> = Vec::new();
    let mut root: Option<SExpr> = None;

    let skip_ws = |p: &mut usize| {
        while *p < bytes.len() && bytes[*p].is_ascii_whitespace() {
            *p += 1;
        }
    };

    while pos < bytes.len() {
        skip_ws(&mut pos);
        if pos >= bytes.len() {
            break;
        }
        match bytes[pos] {
            b'(' => {
                pos += 1;
                stack.push(Vec::new());
            }
            b')' => {
                pos += 1;
                let list = stack
                    .pop()
                    .ok_or_else(|| format!("unexpected ')' at byte {pos}"))?;
                let node = SExpr::List(list);
                if let Some(parent) = stack.last_mut() {
                    parent.push(node);
                } else {
                    root = Some(node);
                    break;
                }
            }
            b'"' => {
                pos += 1;
                let mut s = String::new();
                let mut closed = false;
                while pos < bytes.len() {
                    let b = bytes[pos];
                    pos += 1;
                    if b == b'\\' && pos < bytes.len() {
                        let esc = bytes[pos];
                        pos += 1;
                        match esc {
                            b'n' => s.push('\n'),
                            b'r' => s.push('\r'),
                            b't' => s.push('\t'),
                            other => s.push(other as char),
                        }
                    } else if b == b'"' {
                        closed = true;
                        break;
                    } else {
                        s.push(b as char);
                    }
                }
                if !closed {
                    return Err("unterminated string literal in s-expression".into());
                }
                let node = SExpr::Str(s);
                if let Some(parent) = stack.last_mut() {
                    parent.push(node);
                } else {
                    root = Some(node);
                    break;
                }
            }
            _ => {
                let start = pos;
                while pos < bytes.len()
                    && !bytes[pos].is_ascii_whitespace()
                    && bytes[pos] != b'('
                    && bytes[pos] != b')'
                {
                    pos += 1;
                }
                let atom = input[start..pos].to_string();
                let node = SExpr::Atom(atom);
                if let Some(parent) = stack.last_mut() {
                    parent.push(node);
                } else {
                    root = Some(node);
                    break;
                }
            }
        }
    }

    if !stack.is_empty() {
        return Err("unclosed '(' in s-expression".into());
    }
    root.ok_or_else(|| "empty KiCad s-expression".into())
}

/// Reads and parses a `.kicad_pcb` file from disk.
pub fn read_kicad_pcb_file(path: &Path) -> Result<BoardModel, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    let mut board = parse_kicad_pcb(&text)?;
    if board.name.is_empty()
        && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
    {
        board.name = stem.to_string();
    }
    Ok(board)
}

/// Parses KiCad 7–9 `.kicad_pcb` text into a [`BoardModel`].
pub fn parse_kicad_pcb(text: &str) -> Result<BoardModel, String> {
    let root = parse_sexpr(text)?;
    if root.tag() != Some("kicad_pcb") {
        return Err(format!(
            "expected top-level (kicad_pcb ...), got {:?}",
            root.tag()
        ));
    }

    let version = root
        .child("version")
        .and_then(|c| c.as_list()?.get(1)?.as_str())
        .unwrap_or("unknown")
        .to_string();

    let mut board = BoardModel {
        name: String::new(),
        source_format: "kicad_pcb".into(),
        source_version: version,
        stackup: Stackup::default(),
        ..Default::default()
    };

    if let Some(tb) = root.child("title_block")
        && let Some(title) = tb
            .child("title")
            .and_then(|t| t.as_list()?.get(1)?.as_str())
    {
        board.name = title.to_string();
    }

    // 1. Parse layers declaration (copper layers fallback if setup/stackup is absent).
    let mut declared_cu_layers: Vec<(String, LayerKind)> = Vec::new();
    if let Some(layers_node) = root.child("layers") {
        for item in layers_node.as_list().into_iter().flatten().skip(1) {
            if let Some(parts) = item.as_list()
                && parts.len() >= 3
                && let (Some(name), Some(ltype)) = (parts[1].as_str(), parts[2].as_str())
                && name.ends_with(".Cu")
            {
                let kind = match ltype {
                    "power" => LayerKind::Plane,
                    "mixed" => LayerKind::Mixed,
                    _ => LayerKind::Signal,
                };
                declared_cu_layers.push((name.to_string(), kind));
            }
        }
    }

    // 2. Parse setup/stackup (KiCad 7–9 native stackup block).
    if let Some(setup) = root.child("setup")
        && let Some(st) = setup.child("stackup")
    {
        for ln in st.children("layer") {
            let parts = match ln.as_list() {
                Some(p) if p.len() >= 2 => p,
                _ => continue,
            };
            let lname = parts[1].as_str().unwrap_or("").to_string();
            let ltype = ln
                .child("type")
                .and_then(|c| c.as_list()?.get(1)?.as_str())
                .unwrap_or("");
            let thickness = ln
                .child("thickness")
                .and_then(|c| c.as_list()?.get(1)?.as_f64())
                .unwrap_or(0.035);
            let er = ln
                .child("epsilon_r")
                .and_then(|c| c.as_list()?.get(1)?.as_f64())
                .unwrap_or(4.2);
            let loss_tan = ln
                .child("loss_tangent")
                .and_then(|c| c.as_list()?.get(1)?.as_f64())
                .unwrap_or(0.02);

            let kind = match ltype.to_ascii_lowercase().as_str() {
                "copper" => declared_cu_layers
                    .iter()
                    .find(|(n, _)| n == &lname)
                    .map(|(_, k)| *k)
                    .unwrap_or_else(|| {
                        if lname == "F.Cu" || lname == "B.Cu" {
                            LayerKind::Signal
                        } else {
                            LayerKind::Plane
                        }
                    }),
                "core" | "prepreg" | "dielectric" => LayerKind::Dielectric,
                "top solder mask" | "bottom solder mask" | "solder mask" => LayerKind::SolderMask,
                "top silk screen" | "bottom silk screen" => LayerKind::Silkscreen,
                _ => {
                    if lname.ends_with(".Cu") {
                        LayerKind::Signal
                    } else {
                        continue;
                    }
                }
            };
            if matches!(kind, LayerKind::SolderMask | LayerKind::Silkscreen) {
                continue;
            }
            if matches!(kind, LayerKind::Signal | LayerKind::Plane | LayerKind::Mixed) {
                let mut layer = StackupLayer::copper(lname, kind, thickness / 0.035, None);
                layer.thickness_mm = thickness;
                board.stackup.layers.push(layer);
            } else {
                board
                    .stackup
                    .layers
                    .push(StackupLayer::dielectric(lname, thickness, er, loss_tan));
            }
        }
    }

    if board.stackup.layers.is_empty() {
        if declared_cu_layers.len() >= 4 {
            board.stackup = Stackup::standard_4layer();
        } else {
            board.stackup = Stackup::standard_2layer();
        }
    }

    // 3. Parse nets.
    let mut net_by_id: HashMap<u32, String> = HashMap::new();
    for nn in root.children("net") {
        if let Some(parts) = nn.as_list()
            && parts.len() >= 3
            && let (Some(id), Some(name)) = (parts[1].as_u32(), parts[2].as_str())
        {
            net_by_id.insert(id, name.to_string());
            if id == 0 && name.is_empty() {
                continue;
            }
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
                    || u.contains("1V8"));
            let is_analog = u.contains("ADC") || u.contains("DAC") || u.contains("AIN") || u.contains("VREF") || u.contains("AGND") || u.contains("ANA");
            let is_high_speed = u.contains("USB") || u.contains("CLK") || u.contains("DDR") || u.contains("PCIE") || u.contains("SERDES") || u.ends_with("_P") || u.ends_with("_N") || u.ends_with("_DP") || u.ends_with("_DN") || u.ends_with("+") || u.ends_with("-");
            board.nets.push(Net {
                id,
                name: name.to_string(),
                class: "Default".into(),
                is_power,
                is_ground,
                is_analog,
                is_high_speed,
                diff_pair_partner: None,
            });
        }
    }

    // Link obvious differential pair partners (_P/_N, _DP/_DN, +/-).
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

    // 4. Parse net_class definitions (KiCad 6/7/8/9 compatibility).
    for nc in root.children("net_class") {
        let parts = match nc.as_list() {
            Some(p) if p.len() >= 2 => p,
            _ => continue,
        };
        let cname = parts[1].as_str().unwrap_or("Default").to_string();
        let trace_width_mm = nc
            .child("trace_width")
            .and_then(|c| c.as_list()?.get(1)?.as_f64())
            .unwrap_or(0.25);
        let clearance_mm = nc
            .child("clearance")
            .and_then(|c| c.as_list()?.get(1)?.as_f64())
            .unwrap_or(0.20);
        let via_dia_mm = nc
            .child("via_dia")
            .and_then(|c| c.as_list()?.get(1)?.as_f64())
            .unwrap_or(0.6);
        let via_drill_mm = nc
            .child("via_drill")
            .and_then(|c| c.as_list()?.get(1)?.as_f64())
            .unwrap_or(0.3);
        let diff_pair_width_mm = nc
            .child("diff_pair_width")
            .and_then(|c| c.as_list()?.get(1)?.as_f64());
        let diff_pair_gap_mm = nc
            .child("diff_pair_gap")
            .and_then(|c| c.as_list()?.get(1)?.as_f64());
        let mut class_nets = Vec::new();
        for add_net in nc.children("add_net") {
            if let Some(nname) = add_net.as_list().and_then(|p| p.get(1)?.as_str()) {
                class_nets.push(nname.to_string());
                if let Some(net) = board.nets.iter_mut().find(|n| n.name == nname) {
                    net.class = cname.clone();
                }
            }
        }
        board.net_classes.push(NetClass {
            name: cname,
            trace_width_mm,
            clearance_mm,
            via_dia_mm,
            via_drill_mm,
            diff_pair_width_mm,
            diff_pair_gap_mm,
            nets: class_nets,
        });
    }

    // 5. Parse Edge.Cuts outline (gr_rect, gr_poly, or chained gr_line segments).
    let mut edge_segments: Vec<(Point2, Point2)> = Vec::new();
    for gr in root.children("gr_rect") {
        let on_edge = gr
            .child("layer")
            .and_then(|c| c.as_list()?.get(1)?.as_str())
            == Some("Edge.Cuts");
        if on_edge
            && let (Some(s), Some(e)) = (parse_xy(gr.child("start")), parse_xy(gr.child("end")))
        {
            board.outline_mm = vec![[s[0], s[1]], [e[0], s[1]], [e[0], e[1]], [s[0], e[1]]];
        }
    }
    for gp in root.children("gr_poly") {
        let on_edge = gp
            .child("layer")
            .and_then(|c| c.as_list()?.get(1)?.as_str())
            == Some("Edge.Cuts");
        if on_edge
            && let Some(pts) = gp.child("pts")
        {
            let poly = parse_pts(pts);
            if poly.len() >= 3 && board.outline_mm.is_empty() {
                board.outline_mm = poly;
            }
        }
    }
    for gl in root.children("gr_line") {
        let on_edge = gl
            .child("layer")
            .and_then(|c| c.as_list()?.get(1)?.as_str())
            == Some("Edge.Cuts");
        if on_edge
            && let (Some(s), Some(e)) = (parse_xy(gl.child("start")), parse_xy(gl.child("end")))
        {
            edge_segments.push((s, e));
        }
    }
    if board.outline_mm.is_empty() && !edge_segments.is_empty() {
        board.outline_mm = chain_segments(&edge_segments);
    }

    // 6. Parse footprints (KiCad 7–9 `footprint`, legacy `module`).
    for fp_node in root.children("footprint").chain(root.children("module")) {
        let package = fp_node
            .as_list()
            .and_then(|p| p.get(1)?.as_str())
            .unwrap_or("")
            .to_string();
        let layer = fp_node
            .child("layer")
            .and_then(|c| c.as_list()?.get(1)?.as_str())
            .unwrap_or("F.Cu")
            .to_string();
        let (pos_mm, rot_deg) = parse_at(fp_node.child("at")).unwrap_or(([0.0, 0.0], 0.0));

        let mut refdes = String::new();
        let mut value = String::new();
        let mut power_w = 0.0;

        // KiCad 8/9: `(property "Reference" "U1" ...)`
        for prop in fp_node.children("property") {
            if let Some(parts) = prop.as_list()
                && parts.len() >= 3
                && let (Some(k), Some(v)) = (parts[1].as_str(), parts[2].as_str())
            {
                match k {
                    "Reference" => refdes = v.to_string(),
                    "Value" => value = v.to_string(),
                    "Power" | "Power_W" | "P_diss" => {
                        if let Ok(pw) = v.trim_end_matches('W').trim().parse::<f64>() {
                            power_w = pw;
                        }
                    }
                    _ => {}
                }
            }
        }
        // KiCad 7: `(fp_text reference "U1" ...)`
        for ft in fp_node.children("fp_text") {
            if let Some(parts) = ft.as_list()
                && parts.len() >= 3
                && let (Some(k), Some(v)) = (parts[1].as_str(), parts[2].as_str())
            {
                if k == "reference" && refdes.is_empty() {
                    refdes = v.to_string();
                } else if k == "value" && value.is_empty() {
                    value = v.to_string();
                }
            }
        }

        let mut pads = Vec::new();
        let (sin_a, cos_a) = rot_deg.to_radians().sin_cos();

        for pad_node in fp_node.children("pad") {
            let parts = match pad_node.as_list() {
                Some(p) if p.len() >= 4 => p,
                _ => continue,
            };
            let number = parts[1].as_str().unwrap_or("").to_string();
            let shape = match parts[3].as_str().unwrap_or("rect") {
                "circle" => PadShape::Circle,
                "roundrect" => PadShape::RoundRect,
                "oval" => PadShape::Oval,
                _ => PadShape::Rect,
            };
            let (local_xy, _) = parse_at(pad_node.child("at")).unwrap_or(([0.0, 0.0], 0.0));
            // Rotate local pad offset into board frame.
            let gx = pos_mm[0] + local_xy[0] * cos_a - local_xy[1] * sin_a;
            let gy = pos_mm[1] + local_xy[0] * sin_a + local_xy[1] * cos_a;
            let size_mm = parse_xy(pad_node.child("size")).unwrap_or([0.6, 0.6]);
            let drill_mm = pad_node
                .child("drill")
                .and_then(|d| {
                    d.as_list()?
                        .iter()
                        .skip(1)
                        .find_map(SExpr::as_f64)
                })
                .unwrap_or(0.0);
            let layers: Vec<String> = pad_node
                .child("layers")
                .and_then(SExpr::as_list)
                .map(|l| {
                    l.iter()
                        .skip(1)
                        .filter_map(SExpr::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_else(|| vec![layer.clone()]);
            let net = pad_node
                .child("net")
                .and_then(|n| {
                    let lp = n.as_list()?;
                    if let Some(s) = lp.get(2).and_then(SExpr::as_str) {
                        Some(s.to_string())
                    } else {
                        lp.get(1)
                            .and_then(SExpr::as_u32)
                            .and_then(|id| net_by_id.get(&id).cloned())
                    }
                })
                .unwrap_or_default();
            pads.push(Pad {
                number,
                pos_mm: [gx, gy],
                size_mm,
                shape,
                drill_mm,
                layers,
                net,
            });
        }

        let size_mm = estimate_footprint_size(&pads, &package);
        board.footprints.push(Footprint {
            refdes,
            value,
            package,
            pos_mm,
            rot_deg,
            layer,
            size_mm,
            power_w,
            pads,
        });
    }

    // 7. Parse straight tracks (`segment`).
    for seg in root.children("segment") {
        let start_mm = match parse_xy(seg.child("start")) {
            Some(p) => p,
            None => continue,
        };
        let end_mm = match parse_xy(seg.child("end")) {
            Some(p) => p,
            None => continue,
        };
        let width_mm = seg
            .child("width")
            .and_then(|c| c.as_list()?.get(1)?.as_f64())
            .unwrap_or(0.25);
        let layer = seg
            .child("layer")
            .and_then(|c| c.as_list()?.get(1)?.as_str())
            .unwrap_or("F.Cu")
            .to_string();
        let net = seg
            .child("net")
            .and_then(|c| c.as_list()?.get(1)?.as_u32())
            .and_then(|id| net_by_id.get(&id).cloned())
            .unwrap_or_default();
        board.tracks.push(Track {
            start_mm,
            end_mm,
            width_mm,
            layer,
            net,
        });
    }

    // 8. Parse arc tracks (`arc`).
    for arc in root.children("arc") {
        if let (Some(start_mm), Some(mid_mm), Some(end_mm)) = (
            parse_xy(arc.child("start")),
            parse_xy(arc.child("mid")),
            parse_xy(arc.child("end")),
        ) {
            let width_mm = arc
                .child("width")
                .and_then(|c| c.as_list()?.get(1)?.as_f64())
                .unwrap_or(0.25);
            let layer = arc
                .child("layer")
                .and_then(|c| c.as_list()?.get(1)?.as_str())
                .unwrap_or("F.Cu")
                .to_string();
            let net = arc
                .child("net")
                .and_then(|c| c.as_list()?.get(1)?.as_u32())
                .and_then(|id| net_by_id.get(&id).cloned())
                .unwrap_or_default();
            board.arcs.push(ArcTrack {
                start_mm,
                mid_mm,
                end_mm,
                width_mm,
                layer,
                net,
            });
        }
    }

    // 9. Parse vias (through, blind, micro).
    for vn in root.children("via") {
        let (pos_mm, _) = match parse_at(vn.child("at")) {
            Some(p) => p,
            None => continue,
        };
        let size_mm = vn
            .child("size")
            .and_then(|c| c.as_list()?.get(1)?.as_f64())
            .unwrap_or(0.6);
        let drill_mm = vn
            .child("drill")
            .and_then(|c| c.as_list()?.get(1)?.as_f64())
            .unwrap_or(0.3);
        let layers: Vec<String> = vn
            .child("layers")
            .and_then(SExpr::as_list)
            .map(|l| {
                l.iter()
                    .skip(1)
                    .filter_map(SExpr::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_else(|| vec!["F.Cu".into(), "B.Cu".into()]);
        let start_layer = layers.first().cloned().unwrap_or_else(|| "F.Cu".into());
        let end_layer = layers.last().cloned().unwrap_or_else(|| "B.Cu".into());
        let kind = if vn
            .as_list()
            .is_some_and(|p| p.iter().any(|x| x.as_str() == Some("micro")))
        {
            ViaKind::Micro
        } else if vn
            .as_list()
            .is_some_and(|p| p.iter().any(|x| x.as_str() == Some("blind")))
        {
            if start_layer == "F.Cu" || end_layer == "B.Cu" {
                ViaKind::Blind
            } else {
                ViaKind::Buried
            }
        } else {
            ViaKind::Through
        };
        let net = vn
            .child("net")
            .and_then(|c| c.as_list()?.get(1)?.as_u32())
            .and_then(|id| net_by_id.get(&id).cloned())
            .unwrap_or_default();
        board.vias.push(Via {
            pos_mm,
            size_mm,
            drill_mm,
            plating_mm: 0.025,
            antipad_mm: size_mm + 0.4,
            start_layer,
            end_layer,
            kind,
            net,
        });
    }

    // 10. Parse copper zones & filled polygons.
    for zn in root.children("zone") {
        let net = zn
            .child("net_name")
            .and_then(|c| c.as_list()?.get(1)?.as_str())
            .map(str::to_string)
            .or_else(|| {
                zn.child("net")
                    .and_then(|c| c.as_list()?.get(1)?.as_u32())
                    .and_then(|id| net_by_id.get(&id).cloned())
            })
            .unwrap_or_default();
        let layer = zn
            .child("layer")
            .and_then(|c| c.as_list()?.get(1)?.as_str())
            .unwrap_or("In1.Cu")
            .to_string();
        let name = zn
            .child("name")
            .and_then(|c| c.as_list()?.get(1)?.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| format!("{net}_{layer}"));
        let outline_mm = zn
            .child("polygon")
            .and_then(|p| p.child("pts"))
            .map(parse_pts)
            .unwrap_or_default();
        let mut filled_polygons_mm = Vec::new();
        for fp in zn.children("filled_polygon") {
            if let Some(pts) = fp.child("pts") {
                let poly = parse_pts(pts);
                if poly.len() >= 3 {
                    filled_polygons_mm.push(poly);
                }
            }
        }
        if !net.is_empty()
            && let Some(sl) = board.stackup.layers.iter_mut().find(|l| l.name == layer)
            && sl.plane_net.is_none()
            && matches!(sl.kind, LayerKind::Plane | LayerKind::Mixed)
        {
            sl.plane_net = Some(net.clone());
        }
        board.zones.push(Zone {
            name,
            net,
            layer,
            outline_mm,
            filled_polygons_mm,
            cutouts_mm: vec![],
        });
    }

    Ok(board)
}

/// Targeted change applied to a single footprint in a `.kicad_pcb` file.
///
/// Only moves, rotations, and component value changes are permitted — routing is never modified.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PartChange {
    pub refdes: String,
    /// Optional new placement coordinates `[x_mm, y_mm]`.
    #[serde(default)]
    pub new_pos_mm: Option<Point2>,
    /// Optional new rotation angle [deg].
    #[serde(default)]
    pub new_rot_deg: Option<f64>,
    /// Optional new component value string (e.g. `"470nF"`).
    #[serde(default)]
    pub new_value: Option<String>,
    /// Human-readable engineering reason for the change.
    #[serde(default)]
    pub reason: String,
}

/// Result of [`export_kicad_changes`]: updated `.kicad_pcb` text + reviewable unified diff.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChangeExportResult {
    pub updated_text: String,
    pub unified_diff: String,
    pub applied_refdes: Vec<String>,
    pub missing_refdes: Vec<String>,
}

/// Applies targeted footprint moves/rotations/value updates to `.kicad_pcb` source text and
/// produces a reviewable line-by-line unified diff.
pub fn export_kicad_changes(original: &str, changes: &[PartChange]) -> ChangeExportResult {
    let mut change_map: HashMap<&str, &PartChange> = HashMap::new();
    for c in changes {
        change_map.insert(c.refdes.as_str(), c);
    }

    // Locate each `(footprint ...)` or `(module ...)` block by balanced parentheses.
    let blocks = find_top_level_footprint_blocks(original);
    let mut edits: Vec<(usize, usize, String, String)> = Vec::new();
    let mut applied_refdes = Vec::new();

    for (start, end) in blocks {
        let slice = &original[start..end];
        let Some(refdes) = extract_block_refdes(slice) else {
            continue;
        };
        let Some(change) = change_map.get(refdes.as_str()) else {
            continue;
        };
        let mut updated = slice.to_string();
        if change.new_pos_mm.is_some() || change.new_rot_deg.is_some() {
            updated = patch_footprint_at(&updated, change.new_pos_mm, change.new_rot_deg);
        }
        if let Some(val) = &change.new_value {
            updated = patch_footprint_value(&updated, val);
        }
        if updated != slice {
            edits.push((start, end, updated, refdes.clone()));
            applied_refdes.push(refdes);
        }
    }

    // Apply edits from back to front to preserve byte offsets.
    let mut updated_text = original.to_string();
    edits.sort_by(|a, b| b.0.cmp(&a.0));
    for (start, end, repl, _) in edits {
        updated_text.replace_range(start..end, &repl);
    }

    let missing_refdes: Vec<String> = changes
        .iter()
        .filter(|c| !applied_refdes.iter().any(|a| a == &c.refdes))
        .map(|c| c.refdes.clone())
        .collect();

    let unified_diff = build_unified_diff(original, &updated_text);
    ChangeExportResult {
        updated_text,
        unified_diff,
        applied_refdes,
        missing_refdes,
    }
}

fn find_top_level_footprint_blocks(src: &str) -> Vec<(usize, usize)> {
    let bytes = src.as_bytes();
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut i = 0usize;
    let mut in_str = false;

    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => {
                in_str = true;
                i += 1;
            }
            b'(' => {
                depth += 1;
                if depth == 2
                    && (src[i..].starts_with("(footprint ")
                        || src[i..].starts_with("(footprint\n")
                        || src[i..].starts_with("(module "))
                {
                    let block_start = i;
                    let mut bd = 1usize;
                    let mut j = i + 1;
                    let mut s_in = false;
                    while j < bytes.len() && bd > 0 {
                        let c = bytes[j];
                        if s_in {
                            if c == b'\\' {
                                j += 2;
                                continue;
                            }
                            if c == b'"' {
                                s_in = false;
                            }
                            j += 1;
                            continue;
                        }
                        if c == b'"' {
                            s_in = true;
                        } else if c == b'(' {
                            bd += 1;
                        } else if c == b')' {
                            bd -= 1;
                        }
                        j += 1;
                    }
                    out.push((block_start, j));
                    depth -= 1;
                    i = j;
                    continue;
                }
                i += 1;
            }
            b')' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            _ => i += 1,
        }
    }
    out
}

fn extract_block_refdes(block: &str) -> Option<String> {
    let node = parse_sexpr(block).ok()?;
    for prop in node.children("property") {
        if let Some(parts) = prop.as_list()
            && parts.len() >= 3
            && parts[1].as_str() == Some("Reference")
        {
            return parts[2].as_str().map(str::to_string);
        }
    }
    for ft in node.children("fp_text") {
        if let Some(parts) = ft.as_list()
            && parts.len() >= 3
            && parts[1].as_str() == Some("reference")
        {
            return parts[2].as_str().map(str::to_string);
        }
    }
    None
}

fn patch_footprint_at(block: &str, new_pos: Option<Point2>, new_rot: Option<f64>) -> String {
    // Find the first `(at ...)` directly inside the footprint (depth 2).
    let bytes = block.as_bytes();
    let mut depth = 0usize;
    let mut i = 0usize;
    let mut in_str = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            i += 1;
            continue;
        }
        if b == b'(' {
            depth += 1;
            if depth == 2 && block[i..].starts_with("(at ") {
                if let Some(rel_end) = block[i..].find(')') {
                    let end = i + rel_end + 1;
                    let old = &block[i..end];
                    let parsed = parse_sexpr(old).ok();
                    let (old_xy, old_rot) = parse_at(parsed.as_ref()).unwrap_or(([0.0, 0.0], 0.0));
                    let xy = new_pos.unwrap_or(old_xy);
                    let rot = new_rot.unwrap_or(old_rot);
                    let repl = if rot.abs() > 1e-6 || new_rot.is_some() {
                        format!("(at {:.4} {:.4} {:.2})", xy[0], xy[1], rot)
                    } else {
                        format!("(at {:.4} {:.4})", xy[0], xy[1])
                    };
                    let mut out = block.to_string();
                    out.replace_range(i..end, &repl);
                    return out;
                }
            }
        } else if b == b')' {
            depth = depth.saturating_sub(1);
        }
        i += 1;
    }
    block.to_string()
}

fn patch_footprint_value(block: &str, new_val: &str) -> String {
    // Patch KiCad 8/9 `(property "Value" "OLD"` or KiCad 7 `(fp_text value "OLD"`.
    for marker in ["(property \"Value\" \"", "(fp_text value \""] {
        if let Some(pos) = block.find(marker) {
            let val_start = pos + marker.len();
            if let Some(rel_end) = block[val_start..].find('"') {
                let mut out = block.to_string();
                out.replace_range(val_start..(val_start + rel_end), new_val);
                return out;
            }
        }
    }
    block.to_string()
}

fn build_unified_diff(old: &str, new: &str) -> String {
    let old_lines: Vec<&str> = old.lines().collect();
    let new_lines: Vec<&str> = new.lines().collect();
    let mut diff = String::from("--- original.kicad_pcb\n+++ updated.kicad_pcb\n");
    let n = old_lines.len().max(new_lines.len());
    for i in 0..n {
        let a = old_lines.get(i).copied();
        let b = new_lines.get(i).copied();
        if a != b {
            diff.push_str(&format!("@@ -{},1 +{},1 @@\n", i + 1, i + 1));
            if let Some(la) = a {
                diff.push_str(&format!("-{la}\n"));
            }
            if let Some(lb) = b {
                diff.push_str(&format!("+{lb}\n"));
            }
        }
    }
    diff
}

fn parse_xy(node: Option<&SExpr>) -> Option<Point2> {
    let parts = node?.as_list()?;
    if parts.len() >= 3 {
        Some([parts[1].as_f64()?, parts[2].as_f64()?])
    } else {
        None
    }
}

fn parse_at(node: Option<&SExpr>) -> Option<(Point2, f64)> {
    let parts = node?.as_list()?;
    if parts.len() >= 3 {
        let x = parts[1].as_f64()?;
        let y = parts[2].as_f64()?;
        let rot = parts.get(3).and_then(SExpr::as_f64).unwrap_or(0.0);
        Some(([x, y], rot))
    } else {
        None
    }
}

fn parse_pts(pts_node: &SExpr) -> Vec<Point2> {
    let mut out = Vec::new();
    for xy in pts_node.children("xy") {
        if let Some(p) = parse_xy(Some(xy)) {
            out.push(p);
        }
    }
    out
}

fn chain_segments(segs: &[(Point2, Point2)]) -> Vec<Point2> {
    if segs.is_empty() {
        return vec![];
    }
    let mut unused: Vec<(Point2, Point2)> = segs.to_vec();
    let first = unused.remove(0);
    let mut poly = vec![first.0, first.1];
    let tol = 1e-2;
    while !unused.is_empty() {
        let last = *poly.last().unwrap();
        if let Some(idx) = unused.iter().position(|(a, b)| {
            (a[0] - last[0]).hypot(a[1] - last[1]) < tol
                || (b[0] - last[0]).hypot(b[1] - last[1]) < tol
        }) {
            let (a, b) = unused.remove(idx);
            if (a[0] - last[0]).hypot(a[1] - last[1]) < tol {
                poly.push(b);
            } else {
                poly.push(a);
            }
        } else {
            break;
        }
    }
    if poly.len() > 2 {
        let first_pt = poly[0];
        let last_pt = *poly.last().unwrap();
        if (first_pt[0] - last_pt[0]).hypot(first_pt[1] - last_pt[1]) < tol {
            poly.pop();
        }
    }
    poly
}

fn estimate_footprint_size(pads: &[Pad], package: &str) -> [f64; 2] {
    if pads.len() >= 2 {
        let mut lo = [f64::INFINITY, f64::INFINITY];
        let mut hi = [f64::NEG_INFINITY, f64::NEG_INFINITY];
        for p in pads {
            lo[0] = lo[0].min(p.pos_mm[0] - 0.5 * p.size_mm[0]);
            lo[1] = lo[1].min(p.pos_mm[1] - 0.5 * p.size_mm[1]);
            hi[0] = hi[0].max(p.pos_mm[0] + 0.5 * p.size_mm[0]);
            hi[1] = hi[1].max(p.pos_mm[1] + 0.5 * p.size_mm[1]);
        }
        return [(hi[0] - lo[0]).max(1.0), (hi[1] - lo[1]).max(1.0)];
    }
    let u = package.to_ascii_uppercase();
    if u.contains("0402") {
        [1.0, 0.5]
    } else if u.contains("0603") {
        [1.6, 0.8]
    } else if u.contains("0805") {
        [2.0, 1.25]
    } else if u.contains("QFN") || u.contains("BGA") {
        [10.0, 10.0]
    } else {
        [4.0, 4.0]
    }
}
