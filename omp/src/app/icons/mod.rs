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

use eframe::egui::{self, Atom, Color32, Pos2, Rect, Response, Sense, Stroke, Vec2, epaint::PathShape, pos2, vec2};
pub use pen::Icon;
use pen::{GRID, Op, Pen};

/// Default icon size next to body text, in points.
pub const SIZE: f32 = 16.0;

/// Geometry Editor toolbar icon.
pub const GEOM: Icon = Icon("geom");

/// Placeholder for a name no module draws (a rounded square with a question mark).
const MISSING: Icon = Icon("missing");

fn draw(icon: Icon) -> Pen {
    let mut p = Pen::new();
    if icon.0 == "geom" {
        // Isometric prism with highlighted top vertex/edges
        p.poly(&[[12.0, 3.0], [20.5, 7.5], [20.5, 16.5], [12.0, 21.0], [3.5, 16.5], [3.5, 7.5], [12.0, 3.0]]);
        p.line([3.5, 7.5], [12.0, 12.0]);
        p.line([20.5, 7.5], [12.0, 12.0]);
        p.line([12.0, 12.0], [12.0, 21.0]);
        p.dot([12.0, 12.0], 1.4);
        return p;
    }
    if !(ui::draw(icon.0, &mut p) || views::draw(icon.0, &mut p) || comp_mech::draw(icon.0, &mut p) || comp_phys::draw(icon.0, &mut p)) {
        debug_assert!(icon == MISSING || cfg!(test), "icon {:?} is not drawn by any module", icon.0);
        p = Pen::new();
        p.rect(4.0, 4.0, 20.0, 20.0, 3.0);
        p.arc([12.0, 10.0], 2.6, 180.0, 405.0);
        p.line([12.0, 12.6], [12.0, 14.0]);
        p.dot([12.0, 17.0], 1.0);
    }
    p
}

/// Paints `icon` centered in `rect` (square, the smaller side) in `color`.
pub fn paint(painter: &egui::Painter, rect: Rect, icon: Icon, color: Color32) {
    let side = rect.width().min(rect.height());
    if side <= 0.0 {
        return;
    }
    let k = side / GRID;
    let o = rect.center() - Vec2::splat(0.5 * side);
    let tp = |p: &pen::P| pos2(o.x + p[0] * k, o.y + p[1] * k);
    for op in &draw(icon).ops {
        match op {
            Op::Path { pts, closed, w } => {
                let w = (w * k).max(1.0);
                let stroke = Stroke::new(w, color);
                let v: Vec<Pos2> = pts.iter().map(tp).collect();
                // round caps and joins: dots at the vertices of short (hand-placed) polylines;
                // sampled curves have many points and smooth joins already
                if v.len() <= 12 {
                    for p in &v {
                        painter.circle_filled(*p, 0.5 * w, color);
                    }
                } else if !closed {
                    painter.circle_filled(v[0], 0.5 * w, color);
                    painter.circle_filled(*v.last().unwrap(), 0.5 * w, color);
                }
                painter.add(if *closed { PathShape::closed_line(v, stroke) } else { PathShape::line(v, stroke) });
            }
            Op::Circle { c, r, w } => {
                painter.circle_stroke(tp(c), r * k, Stroke::new((w * k).max(1.0), color));
            }
            Op::Fill { pts } => {
                let v: Vec<Pos2> = pts.iter().map(tp).collect();
                painter.add(egui::Shape::convex_polygon(v, color, Stroke::new(0.5 * k, color)));
            }
            Op::Dot { c, r } => {
                painter.circle_filled(tp(c), r * k, color);
            }
        }
    }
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
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        let col = ui.visuals().text_color();
        show(ui, icon, SIZE, col);
        ui.label(text);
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

    /// Every declared icon is drawn, and every component kind of the library has an icon.
    #[test]
    fn all_icons_are_drawn_and_all_kinds_mapped() {
        for set in [ui::ALL, views::ALL, comp_mech::ALL, comp_phys::ALL] {
            for i in set {
                let mut p = Pen::new();
                assert!(ui::draw(i.0, &mut p) || views::draw(i.0, &mut p) || comp_mech::draw(i.0, &mut p) || comp_phys::draw(i.0, &mut p), "{:?} not drawn", i.0);
                assert!(!p.ops.is_empty(), "{:?} draws nothing", i.0);
            }
        }
        for name in ["geom", "component", "phys_acoustics", "phys_chemistry", "phys_electric", "phys_cfd", "phys_fluids", "phys_magnetic", "phys_mechanics", "phys_thermal"] {
            assert!(!draw(Icon(name)).ops.is_empty(), "{name} not drawn");
        }
        for d in omp::library::library() {
            assert!(kind(d.kind) != Icon("component"), "component kind {} has no icon", d.kind);
        }
    }
}
