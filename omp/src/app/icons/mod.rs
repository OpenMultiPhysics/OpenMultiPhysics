//! Vector icons of the application. Every icon is drawn with the [`pen::Pen`] primitives (one
//! stroke weight, round caps) and painted as egui shapes, so icons look the same on every
//! platform, stay sharp at any zoom and take the color of the text next to them.
//!
//! - [`ui`]: application chrome (title bar, menus, buttons, assistant, physics types)
//! - [`views`]: result viewers, plots, animation and field controls
//! - [`comp_mech`]: component kinds of mechanics, FE, vehicles and acoustics
//! - [`comp_phys`]: component kinds of circuits, heat transfer, gas dynamics and chemistry
//!
//! Use [`atom`] inside any widget that takes atoms (`Button::new((icons::atom(X), "Text"))`,
//! `selectable_label`, `menu_button`), [`button`] / [`selectable`] for the common cases,
//! [`tool_button`] for a flat icon-only button and [`paint`] to draw at a rect.

// An icon library: not every icon or helper is used by the app at a given time, and `ALL` /
// `pen::to_svg` serve the unit test and `scripts/icon_gallery.sh`.
#![allow(dead_code)]

pub mod comp_mech;
pub mod comp_phys;
pub mod pen;
pub mod ui;
pub mod views;

use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

use eframe::egui::{self, Atom, Color32, Pos2, Rect, Response, Sense, Stroke, Vec2, epaint::PathShape, pos2, vec2};
pub use pen::Icon;
use pen::{GRID, Op, Pen, STROKE};
pub use ui::GEOM;

/// Default icon size next to body text, in points.
pub const SIZE: f32 = 16.0;

/// Placeholder for a name no module draws (a rounded square with a question mark).
const MISSING: Icon = Icon("missing");

fn draw(icon: Icon) -> Pen {
    let mut p = Pen::new();
    if !(ui::draw(icon.0, &mut p)
        || views::draw(icon.0, &mut p)
        || comp_mech::draw(icon.0, &mut p)
        || comp_phys::draw(icon.0, &mut p))
    {
        debug_assert!(icon == MISSING || cfg!(test), "icon {:?} is not drawn by any module", icon.0);
        p = Pen::new();
        p.rect(4.0, 4.0, 20.0, 20.0, 3.0);
        p.arc([12.0, 10.0], 2.6, 180.0, 405.0);
        p.line([12.0, 12.6], [12.0, 14.0]);
        p.dot([12.0, 17.0], 1.0);
    }
    p
}

/// Evaluates `icon` once per icon name and caches its tessellated [`Op`] list for reuse across frames.
fn with_ops<R>(icon: Icon, f: impl FnOnce(&[Op]) -> R) -> R {
    static CACHE: OnceLock<RwLock<HashMap<&'static str, Vec<Op>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    if let Ok(map) = cache.read() {
        if let Some(ops) = map.get(icon.0) {
            return f(ops);
        }
    }
    let ops = draw(icon).ops;
    if let Ok(mut map) = cache.write() {
        map.entry(icon.0).or_insert_with(|| ops.clone());
    }
    f(&ops)
}

/// Simple ear-clipping triangulation for arbitrary simple (convex or concave) closed 2D polygons.
fn fill_polygon(painter: &egui::Painter, pts: &[Pos2], fill: Color32) {
    if pts.len() < 3 || fill.a() == 0 {
        return;
    }
    let mut area = 0.0f32;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        area += a.x * b.y - b.x * a.y;
    }
    if area.abs() < 1e-3 {
        return;
    }
    let sign = if area > 0.0 { 1.0f32 } else { -1.0f32 };
    let mut idx: Vec<usize> = (0..pts.len()).collect();
    let mut mesh = egui::Mesh::default();
    for &p in pts {
        mesh.colored_vertex(p, fill);
    }
    let cross = |a: Pos2, b: Pos2, c: Pos2| (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    let in_tri = |p: Pos2, a: Pos2, b: Pos2, c: Pos2| {
        let c1 = cross(a, b, p) * sign;
        let c2 = cross(b, c, p) * sign;
        let c3 = cross(c, a, p) * sign;
        c1 >= -1e-4 && c2 >= -1e-4 && c3 >= -1e-4
    };
    let mut guard = idx.len() * idx.len() + 4;
    while idx.len() > 3 && guard > 0 {
        guard -= 1;
        let n = idx.len();
        let mut clipped = false;
        for i in 0..n {
            let ia = idx[(i + n - 1) % n];
            let ib = idx[i];
            let ic = idx[(i + 1) % n];
            let (a, b, c) = (pts[ia], pts[ib], pts[ic]);
            if cross(a, b, c) * sign <= 1e-4 {
                continue;
            }
            let any_inside = idx.iter().any(|&k| k != ia && k != ib && k != ic && in_tri(pts[k], a, b, c));
            if !any_inside {
                mesh.add_triangle(ia as u32, ib as u32, ic as u32);
                idx.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            break;
        }
    }
    if idx.len() == 3 {
        mesh.add_triangle(idx[0] as u32, idx[1] as u32, idx[2] as u32);
    }
    if !mesh.indices.is_empty() {
        painter.add(egui::Shape::mesh(mesh));
    }
}

/// Paints `icon` centered in `rect` (square, the smaller side) in `color`.
/// At `18 px` and larger, closed outlines and circles receive a subtle 16 % duotone tint fill.
pub fn paint(painter: &egui::Painter, rect: Rect, icon: Icon, color: Color32) {
    let side = rect.width().min(rect.height());
    paint_inner(painter, rect, icon, color, side >= 18.0);
}

/// Paints `icon` with an explicit duotone fill toggle (16 % tint inside closed shapes).
pub fn paint_duotone(painter: &egui::Painter, rect: Rect, icon: Icon, color: Color32) {
    paint_inner(painter, rect, icon, color, true);
}

fn paint_inner(painter: &egui::Painter, rect: Rect, icon: Icon, color: Color32, duotone: bool) {
    let side = rect.width().min(rect.height());
    if side <= 0.0 {
        return;
    }
    let k = side / GRID;
    let o = rect.center() - Vec2::splat(0.5 * side);
    let tp = |p: &pen::P| pos2(o.x + p[0] * k, o.y + p[1] * k);
    let duotone_fill = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), ((color.a() as f32) * 0.16).round() as u8);
    let stroke_style = |w: f32| -> (f32, Color32) {
        let is_thin = w < STROKE * 0.85;
        if is_thin {
            let sw = (w * k).max(0.75);
            let col = if side < 13.0 { color.gamma_multiply(0.78) } else { color };
            (sw, col)
        } else {
            ((w * k).max(1.0), color)
        }
    };
    with_ops(icon, |ops| {
        if duotone {
            for op in ops {
                match op {
                    Op::Path { pts, closed: true, w } if *w >= STROKE * 0.85 => {
                        let v: Vec<Pos2> = pts.iter().map(tp).collect();
                        fill_polygon(painter, &v, duotone_fill);
                    }
                    Op::Circle { c, r, w } if *w >= STROKE * 0.85 => {
                        painter.circle_filled(tp(c), r * k, duotone_fill);
                    }
                    _ => {}
                }
            }
        }
        for op in ops {
            match op {
                Op::Path { pts, closed, w } => {
                    let (sw, col) = stroke_style(*w);
                    let stroke = Stroke::new(sw, col);
                    let v: Vec<Pos2> = pts.iter().map(tp).collect();
                    if v.is_empty() {
                        continue;
                    }
                    // Round end caps and sharp-corner joins for opaque strokes only: translucent
                    // strokes skip overlapping cap circles so alpha never double-blends into dark
                    // knots at vertices. Angle check treats all polygons uniformly regardless of
                    // vertex count while skipping smooth sampled curves.
                    if col.a() == 255 {
                        let cap_r = 0.5 * sw;
                        if v.len() == 1 {
                            painter.circle_filled(v[0], cap_r, col);
                            continue;
                        }
                        if !*closed {
                            painter.circle_filled(v[0], cap_r, col);
                            painter.circle_filled(v[v.len() - 1], cap_r, col);
                        }
                        let n = v.len();
                        let join_range = if *closed { 0..n } else { 1..(n - 1) };
                        for i in join_range {
                            let prev = v[(i + n - 1) % n];
                            let curr = v[i];
                            let next = v[(i + 1) % n];
                            let d0 = curr - prev;
                            let d1 = next - curr;
                            let (l0, l1) = (d0.length(), d1.length());
                            if l0 > 1e-4 && l1 > 1e-4 && d0.dot(d1) < 0.95 * l0 * l1 {
                                painter.circle_filled(curr, cap_r, col);
                            }
                        }
                    }
                    painter.add(if *closed { PathShape::closed_line(v, stroke) } else { PathShape::line(v, stroke) });
                }
                Op::Circle { c, r, w } => {
                    let (sw, col) = stroke_style(*w);
                    painter.circle_stroke(tp(c), r * k, Stroke::new(sw, col));
                }
                Op::Fill { pts } => {
                    let v: Vec<Pos2> = pts.iter().map(tp).collect();
                    painter.add(egui::Shape::convex_polygon(v, color, Stroke::new(0.5 * k, color)));
                }
                Op::Dot { c, r } => {
                    painter.circle_filled(tp(c), (r * k).max(1.05), color);
                }
            }
        }
    });
}

/// Converts an app `Icon` into the minimal SVG subset understood by `solidcraft_embed::register_host_icon`
/// (`#111111` ink stroke, `#93c5fd` soft duotone fill on closed primary shapes, `64 × 64` viewBox).
pub fn to_svg_for_kit(icon: Icon) -> String {
    let scale = 64.0 / GRID;
    let mut body = String::new();
    with_ops(icon, |ops| {
        for op in ops {
            match op {
                Op::Path { pts, closed, w } if !pts.is_empty() => {
                    let mut d = String::new();
                    for (i, p) in pts.iter().enumerate() {
                        let cmd = if i == 0 { 'M' } else { 'L' };
                        d.push_str(&format!("{cmd} {:.2} {:.2} ", p[0] * scale, p[1] * scale));
                    }
                    if *closed {
                        d.push('Z');
                    }
                    let fill = if *closed && *w >= STROKE * 0.85 { "#93c5fd" } else { "none" };
                    let sw = (*w * scale).max(2.0);
                    body.push_str(&format!(
                        r##"<path d="{d}" fill="{fill}" stroke="#111111" stroke-width="{sw:.2}"/>"##
                    ));
                }
                Op::Circle { c, r, w } => {
                    let fill = if *w >= STROKE * 0.85 { "#93c5fd" } else { "none" };
                    let sw = (*w * scale).max(2.0);
                    body.push_str(&format!(
                        r##"<circle cx="{:.2}" cy="{:.2}" r="{:.2}" fill="{fill}" stroke="#111111" stroke-width="{sw:.2}"/>"##,
                        c[0] * scale,
                        c[1] * scale,
                        r * scale
                    ));
                }
                Op::Fill { pts } if !pts.is_empty() => {
                    let mut d = String::new();
                    for (i, p) in pts.iter().enumerate() {
                        let cmd = if i == 0 { 'M' } else { 'L' };
                        d.push_str(&format!("{cmd} {:.2} {:.2} ", p[0] * scale, p[1] * scale));
                    }
                    d.push('Z');
                    body.push_str(&format!(r##"<path d="{d}" fill="#111111"/>"##));
                }
                Op::Dot { c, r } => {
                    body.push_str(&format!(
                        r##"<circle cx="{:.2}" cy="{:.2}" r="{:.2}" fill="#111111"/>"##,
                        c[0] * scale,
                        c[1] * scale,
                        r * scale
                    ));
                }
                _ => {}
            }
        }
    });
    format!(r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">{body}</svg>"##)
}

/// Registers every built-in app icon into `solidcraft_embed` under `"omp-<name>"` (once).
pub fn register_all_kit_icons() {
    static REGISTERED: OnceLock<()> = OnceLock::new();
    REGISTERED.get_or_init(|| {
        for set in [ui::ALL, views::ALL] {
            for &ic in set {
                let key = format!("omp-{}", ic.0);
                let _ = solidcraft_embed::register_host_icon(&key, &to_svg_for_kit(ic));
            }
        }
    });
}

/// Icon atom of the default size in the text color of the widget it is part of.
pub fn atom<'a>(icon: Icon) -> Atom<'a> {
    atom_sized(icon, SIZE)
}

/// Icon atom of a given size in the text color of the widget.
pub fn atom_sized<'a>(icon: Icon, size: f32) -> Atom<'a> {
    Atom::paint(Vec2::splat(size), move |ui, a| paint(ui.painter(), a.rect, icon, a.fallback_text_color))
}

/// Icon atom in a fixed color (e.g. white on a colored button).
pub fn atom_colored<'a>(icon: Icon, size: f32, color: Color32) -> Atom<'a> {
    Atom::paint(Vec2::splat(size), move |ui, a| paint(ui.painter(), a.rect, icon, color))
}

/// Button with an icon in front of the text.
pub fn button<'a>(icon: Icon, text: impl Into<egui::WidgetText>) -> egui::Button<'a> {
    egui::Button::new((atom(icon), text.into()))
}

/// Selectable (toggle) button with an icon in front of the text.
pub fn selectable<'a>(selected: bool, icon: Icon, text: impl Into<egui::WidgetText>) -> egui::Button<'a> {
    egui::Button::selectable(selected, (atom(icon), text.into()))
}

/// Flat icon-only button with a tooltip; `size` is the icon size.
pub fn tool_button(ui: &mut egui::Ui, icon: Icon, size: f32, tip: &str) -> Response {
    ui.add(egui::Button::new(atom_sized(icon, size)).frame_when_inactive(false)).on_hover_text(tip)
}

/// Icon in front of a label (not interactive).
pub fn label(ui: &mut egui::Ui, icon: Icon, text: impl Into<egui::WidgetText>) -> Response {
    let col = ui.visuals().text_color();
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        show(ui, icon, SIZE, col);
        ui.label(text);
    })
    .response
}

/// Icon in front of a label, both tinted with `color` (e.g. weak, disabled, or status color).
pub fn label_colored(ui: &mut egui::Ui, icon: Icon, text: impl Into<egui::WidgetText>, color: Color32) -> Response {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        show(ui, icon, SIZE, color);
        ui.label(text.into().color(color));
    })
    .response
}

/// Allocates a square of `size` and paints the icon in it.
pub fn show(ui: &mut egui::Ui, icon: Icon, size: f32, color: Color32) -> Response {
    let (rect, resp) = ui.allocate_exact_size(vec2(size, size), Sense::hover());
    paint(ui.painter(), rect, icon, color);
    resp
}

/// Icon of a component kind (map boxes, library, reference pages).
pub fn kind(kind: &str) -> Icon {
    let find = |t: &[(&str, Icon)]| t.iter().find(|(k, _)| *k == kind).map(|e| e.1);
    find(comp_mech::BY_KIND).or_else(|| find(comp_phys::BY_KIND)).unwrap_or(Icon("component"))
}

/// Icon of a physics type.
pub fn physics(p: omp::library::Physics) -> Icon {
    use omp::library::Physics as Ph;
    match p {
        Ph::Acoustics => Icon("phys_acoustics"),
        Ph::Chemistry => Icon("phys_chemistry"),
        Ph::Electric => Icon("phys_electric"),
        Ph::Cfd => Icon("phys_cfd"),
        Ph::Fluids => Icon("phys_fluids"),
        Ph::Mechanics => Icon("phys_mechanics"),
        Ph::Thermal => Icon("phys_thermal"),
        Ph::Magnetic => Icon("phys_magnetic"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_bounds_and_non_degenerate(name: &str, ops: &[Op]) {
        const MIN: f32 = 0.5;
        const MAX: f32 = 23.5;
        assert!(!ops.is_empty(), "{name} draws nothing");
        for (idx, op) in ops.iter().enumerate() {
            match op {
                Op::Path { pts, closed, w } => {
                    assert!(pts.len() >= 2, "{name} op#{idx} has fewer than 2 points");
                    assert!(*w > 0.0 && w.is_finite(), "{name} op#{idx} has invalid stroke width {w}");
                    let hw = 0.5 * w;
                    for (seg, pair) in pts.windows(2).enumerate() {
                        let d = (pair[1][0] - pair[0][0]).hypot(pair[1][1] - pair[0][1]);
                        assert!(d > 1e-4, "{name} op#{idx} seg#{seg} is degenerate ({:?} -> {:?})", pair[0], pair[1]);
                    }
                    if *closed {
                        let first = pts[0];
                        let last = *pts.last().unwrap();
                        let d = (first[0] - last[0]).hypot(first[1] - last[1]);
                        assert!(d > 1e-4, "{name} op#{idx} closed path duplicates start/end ({first:?})");
                    }
                    for pt in pts {
                        assert!(pt[0].is_finite() && pt[1].is_finite(), "{name} op#{idx} has non-finite point {pt:?}");
                        assert!(
                            pt[0] - hw >= MIN && pt[0] + hw <= MAX && pt[1] - hw >= MIN && pt[1] + hw <= MAX,
                            "{name} op#{idx} point {pt:?} (half-w {hw:.2}) exceeds [{MIN}, {MAX}]"
                        );
                    }
                }
                Op::Circle { c, r, w } => {
                    assert!(*r > 1e-4 && r.is_finite(), "{name} op#{idx} has degenerate circle radius {r}");
                    assert!(*w > 0.0 && w.is_finite(), "{name} op#{idx} has invalid stroke width {w}");
                    let pad = r + 0.5 * w;
                    assert!(
                        c[0] - pad >= MIN && c[0] + pad <= MAX && c[1] - pad >= MIN && c[1] + pad <= MAX,
                        "{name} op#{idx} circle center {c:?} r={r} exceeds [{MIN}, {MAX}]"
                    );
                }
                Op::Fill { pts } => {
                    assert!(pts.len() >= 3, "{name} op#{idx} fill has fewer than 3 vertices");
                    let hw = 0.25;
                    for pt in pts {
                        assert!(
                            pt[0].is_finite() && pt[1].is_finite(),
                            "{name} op#{idx} has non-finite fill point {pt:?}"
                        );
                        assert!(
                            pt[0] - hw >= MIN && pt[0] + hw <= MAX && pt[1] - hw >= MIN && pt[1] + hw <= MAX,
                            "{name} op#{idx} fill point {pt:?} exceeds [{MIN}, {MAX}]"
                        );
                    }
                }
                Op::Dot { c, r } => {
                    assert!(*r > 1e-4 && r.is_finite(), "{name} op#{idx} has degenerate dot radius {r}");
                    assert!(
                        c[0] - r >= MIN && c[0] + r <= MAX && c[1] - r >= MIN && c[1] + r <= MAX,
                        "{name} op#{idx} dot center {c:?} r={r} exceeds [{MIN}, {MAX}]"
                    );
                }
            }
        }
    }

    /// Every declared icon is drawn, `GEOM` and `PHYS_MAGNETIC` are registered in `ui::ALL`,
    /// and every component kind of the library has an icon.
    #[test]
    fn all_icons_are_drawn_and_all_kinds_mapped() {
        assert!(ui::ALL.contains(&GEOM), "GEOM missing from ui::ALL");
        assert!(ui::ALL.contains(&ui::PHYS_MAGNETIC), "PHYS_MAGNETIC missing from ui::ALL");

        for set in [ui::ALL, views::ALL, comp_mech::ALL, comp_phys::ALL] {
            for i in set {
                let mut p = Pen::new();
                assert!(
                    ui::draw(i.0, &mut p)
                        || views::draw(i.0, &mut p)
                        || comp_mech::draw(i.0, &mut p)
                        || comp_phys::draw(i.0, &mut p),
                    "{:?} not drawn",
                    i.0
                );
                assert!(!p.ops.is_empty(), "{:?} draws nothing", i.0);
            }
        }
        for table in [comp_mech::BY_KIND, comp_phys::BY_KIND] {
            for (kind_name, icon) in table {
                let mut p = Pen::new();
                assert!(
                    ui::draw(icon.0, &mut p)
                        || views::draw(icon.0, &mut p)
                        || comp_mech::draw(icon.0, &mut p)
                        || comp_phys::draw(icon.0, &mut p),
                    "kind {kind_name} -> {:?} not drawn",
                    icon.0
                );
                assert!(!p.ops.is_empty(), "kind {kind_name} -> {:?} draws nothing", icon.0);
            }
        }
        for d in omp::library::library() {
            assert!(kind(d.kind) != Icon("component"), "component kind {} has no icon", d.kind);
        }
    }

    /// Every icon stays inside `[0.5, 23.5]` including stroke half-width and contains no
    /// zero-length lines, duplicate vertices, or zero-span arcs.
    #[test]
    fn all_icons_within_bounds_and_non_degenerate() {
        for set in [ui::ALL, views::ALL, comp_mech::ALL, comp_phys::ALL] {
            for icon in set {
                let ops = draw(*icon).ops;
                check_bounds_and_non_degenerate(icon.0, &ops);
                with_ops(*icon, |cached| assert_eq!(cached.len(), ops.len(), "cache mismatch for {}", icon.0));
            }
        }
        for table in [comp_mech::BY_KIND, comp_phys::BY_KIND] {
            for (_, icon) in table {
                let ops = draw(*icon).ops;
                check_bounds_and_non_degenerate(icon.0, &ops);
            }
        }
    }
}
