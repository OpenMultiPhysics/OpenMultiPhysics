//! Generic 2D geometry editor: feature list, numeric fields, canvas with draggable control points,
//! mesh preview and undo. Edits a [`Geom2D`] in place; see `geom2d.rs` for the data model.

use eframe::egui::{self, pos2, vec2, Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, Ui};
use omp::geom2d::{BoolOp, Feature, Geom2D, Seg, Shape, P};

const MAX_UNDO: usize = 64;

#[derive(Clone)]
struct Ed {
    sel: Option<usize>,
    vc: P,
    scale: f64,
    fitted: bool,
    snap_on: bool,
    snap: f64,
    mesh_on: bool,
    mesh_h: f64,
    add_points: bool,
    undo: Vec<Geom2D>,
    redo: Vec<Geom2D>,
    gesture: bool,
    drag: Option<usize>,
    rev: u64,
    cache_key: (u64, i32, u64),
    outlines: Vec<(Vec<P>, bool)>,
    mesh: (Vec<P>, Vec<[usize; 3]>),
    next_id: usize,
}

impl Default for Ed {
    fn default() -> Self {
        Self {
            sel: None,
            vc: [0.0, 0.0],
            scale: 100.0,
            fitted: false,
            snap_on: true,
            snap: 0.01,
            mesh_on: false,
            mesh_h: 0.0,
            add_points: false,
            undo: Vec::new(),
            redo: Vec::new(),
            gesture: false,
            drag: None,
            rev: 1,
            cache_key: (0, 0, 0),
            outlines: Vec::new(),
            mesh: (Vec::new(), Vec::new()),
            next_id: 1,
        }
    }
}

/// Window with the 2D geometry editor. Returns true when `g` changed in this frame.
pub fn geom2d_editor_window(ctx: &egui::Context, title: &str, g: &mut Geom2D, open: &mut bool) -> bool {
    if !*open {
        return false;
    }
    let id = egui::Id::unique(("geom2d_editor_state", title));
    let mut st: Ed = ctx.data_mut(|d| d.remove_temp::<Ed>(id)).unwrap_or_default();
    let mut changed = false;
    super::detach::native_window(ctx, &format!("geom2d_{title}"), title, [1000.0, 660.0], open, |ui| {
        changed |= editor_ui(ui, &mut st, g);
    });
    ctx.data_mut(|d| d.insert_temp(id, st));
    changed
}

fn editor_ui(ui: &mut Ui, st: &mut Ed, g: &mut Geom2D) -> bool {
    let before = g.clone();
    let history_op = toolbar(ui, st, g);
    ui.separator();
    let h = ui.available_height();
    ui.horizontal_top(|ui| {
        ui.allocate_ui_with_layout(vec2(300.0, h), egui::Layout::top_down(egui::Align::LEFT), |ui| {
            ui.set_width(300.0);
            feature_panel(ui, st, g);
        });
        ui.separator();
        canvas(ui, st, g);
    });
    let changed = *g != before;
    if changed {
        st.rev += 1;
        if history_op {
            // undo / redo already moved the stacks
        } else if !st.gesture {
            st.undo.push(before);
            if st.undo.len() > MAX_UNDO {
                st.undo.remove(0);
            }
            st.redo.clear();
        }
        // one undo step per mouse gesture (dragging a handle or a number field)
        st.gesture = ui.input(|i| i.pointer.any_down());
    } else if !ui.input(|i| i.pointer.any_down()) {
        st.gesture = false;
    }
    changed
}

// ---------------------------------------------------------------- toolbar

/// returns true when the undo or redo button changed the geometry
fn toolbar(ui: &mut Ui, st: &mut Ed, g: &mut Geom2D) -> bool {
    let mut history_op = false;
    let c = st.vc;
    let r = (200.0 / st.scale).max(1e-6); // about a sixth of the view
    ui.horizontal_wrapped(|ui| {
        ui.label("Add:");
        let mut new: Option<(&str, Shape)> = None;
        if ui.button("Rectangle").clicked() {
            new = Some(("rect", Shape::Rect { center: c, size: [r, r * 0.6], angle_deg: 0.0 }));
        }
        if ui.button("Circle").clicked() {
            new = Some(("circle", Shape::Circle { center: c, radius: r * 0.5 }));
        }
        if ui.button("Polygon").clicked() {
            new = Some(("polygon", Shape::Polygon { pts: vec![[c[0] - r * 0.5, c[1] - r * 0.4], [c[0] + r * 0.5, c[1] - r * 0.4], [c[0], c[1] + r * 0.5]] }));
        }
        if ui.button("Regular polygon").clicked() {
            new = Some(("ngon", Shape::RegularPolygon { center: c, radius: r * 0.5, sides: 6, angle_deg: 0.0 }));
        }
        if ui.button("Closed sketch").clicked() {
            new = Some((
                "sketch",
                Shape::Sketch { start: [c[0] - r * 0.5, c[1]], segs: vec![Seg::Arc { mid: [c[0], c[1] + r * 0.5], to: [c[0] + r * 0.5, c[1]] }, Seg::Line { to: [c[0] - r * 0.5, c[1]] }], closed: true },
            ));
        }
        if ui.button("Profile (open)").on_hover_text("Open curve, read by name as a profile, e.g. a wall contour").clicked() {
            new = Some(("profile", Shape::Sketch { start: [c[0] - r * 0.5, c[1]], segs: vec![Seg::Line { to: [c[0] + r * 0.5, c[1]] }], closed: false }));
        }
        if ui.button("Polyline").clicked() {
            new = Some(("polyline", Shape::Polyline { pts: vec![[c[0] - r * 0.5, c[1]], [c[0] + r * 0.5, c[1]]], closed: false }));
        }
        if let Some((base, shape)) = new {
            let mut name = format!("{base}{}", st.next_id);
            while g.features.iter().any(|f| f.name == name) {
                st.next_id += 1;
                name = format!("{base}{}", st.next_id);
            }
            st.next_id += 1;
            g.features.push(Feature { name, enabled: true, op: BoolOp::Add, shape });
            st.sel = Some(g.features.len() - 1);
        }
        ui.separator();
        if ui.add_enabled(!st.undo.is_empty(), egui::Button::new("Undo")).clicked() {
            if let Some(prev) = st.undo.pop() {
                st.redo.push(std::mem::replace(g, prev));
                history_op = true;
                st.rev += 1;
                st.gesture = false;
                st.sel = st.sel.filter(|&i| i < g.features.len());
            }
        }
        if ui.add_enabled(!st.redo.is_empty(), egui::Button::new("Redo")).clicked() {
            if let Some(next) = st.redo.pop() {
                st.undo.push(std::mem::replace(g, next));
                history_op = true;
                st.rev += 1;
                st.gesture = false;
                st.sel = st.sel.filter(|&i| i < g.features.len());
            }
        }
        ui.separator();
        ui.checkbox(&mut st.snap_on, "Snap");
        ui.add_enabled(st.snap_on, egui::DragValue::new(&mut st.snap).speed(0.001).range(1e-9..=1e6).suffix(" m").max_decimals(6));
        ui.checkbox(&mut st.add_points, "Click adds points").on_hover_text("With a polygon, polyline or sketch selected, a click on the canvas appends a vertex");
        ui.separator();
        ui.checkbox(&mut st.mesh_on, "Mesh preview");
        if st.mesh_on {
            if st.mesh_h <= 0.0 {
                let (lo, hi) = g.bounds();
                st.mesh_h = ((hi[0] - lo[0]).max(hi[1] - lo[1]) / 20.0).max(1e-6);
            }
            let speed = st.mesh_h * 0.02;
            ui.add(egui::DragValue::new(&mut st.mesh_h).speed(speed).range(1e-9..=1e9).prefix("h ").suffix(" m").max_decimals(6));
            ui.label(egui::RichText::new(format!("{} nodes, {} triangles", st.mesh.0.len(), st.mesh.1.len())).small());
        }
        if ui.button("Fit view").clicked() {
            st.fitted = false;
        }
    });
    history_op
}

// ---------------------------------------------------------------- feature list and parameters

fn dv(ui: &mut Ui, v: &mut f64, speed: f64) -> bool {
    ui.add(egui::DragValue::new(v).speed(speed).max_decimals(6)).changed()
}

fn xy(ui: &mut Ui, p: &mut P, speed: f64) {
    ui.add(egui::DragValue::new(&mut p[0]).speed(speed).max_decimals(6).prefix("x "));
    ui.add(egui::DragValue::new(&mut p[1]).speed(speed).max_decimals(6).prefix("y "));
}

fn feature_panel(ui: &mut Ui, st: &mut Ed, g: &mut Geom2D) {
    let speed = (st.snap.max(1e-6)) * 0.5;
    ui.label(egui::RichText::new(format!("Features ({})", g.features.len())).strong());
    let mut del: Option<usize> = None;
    let mut mv: Option<(usize, isize)> = None;
    egui::ScrollArea::vertical().id_salt("g2d_list").max_height(190.0).auto_shrink([false, true]).show(ui, |ui| {
        for (i, f) in g.features.iter_mut().enumerate() {
            ui.horizontal(|ui| {
                ui.checkbox(&mut f.enabled, "");
                let tag = if f.shape.is_open() {
                    "curve".to_string()
                } else if i == 0 {
                    "base".to_string()
                } else {
                    f.op.label().to_lowercase()
                };
                let text = format!("{}  ({}, {})", f.name, f.shape.kind(), tag);
                if ui.selectable_label(st.sel == Some(i), text).clicked() {
                    st.sel = Some(i);
                }
            });
        }
        if g.features.is_empty() {
            ui.label(egui::RichText::new("Empty. Add a primitive above.").weak());
        }
    });
    if let Some(i) = st.sel.filter(|&i| i < g.features.len()) {
        ui.horizontal(|ui| {
            if ui.small_button("Up").clicked() {
                mv = Some((i, -1));
            }
            if ui.small_button("Down").clicked() {
                mv = Some((i, 1));
            }
            if ui.small_button("Delete").clicked() {
                del = Some(i);
            }
            if ui.small_button("Duplicate").clicked() {
                let mut f = g.features[i].clone();
                f.name = format!("{} copy", f.name);
                g.features.insert(i + 1, f);
                st.sel = Some(i + 1);
            }
        });
    }
    if let Some((i, d)) = mv {
        let j = i as isize + d;
        if j >= 0 && (j as usize) < g.features.len() {
            g.features.swap(i, j as usize);
            st.sel = Some(j as usize);
        }
    }
    if let Some(i) = del {
        g.features.remove(i);
        st.sel = None;
    }
    ui.separator();
    let Some(i) = st.sel.filter(|&i| i < g.features.len()) else {
        ui.label(egui::RichText::new("Select a feature to edit its parameters.").weak());
        return;
    };
    let is_first = g.features.iter().take(i).all(|f| !f.enabled || f.shape.is_open());
    let f = &mut g.features[i];
    egui::ScrollArea::vertical().id_salt("g2d_params").auto_shrink([false, false]).show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label("Name");
            ui.text_edit_singleline(&mut f.name);
        });
        if f.shape.is_open() {
            ui.label(egui::RichText::new("Open curve: read by name as a profile, not part of the region.").small().weak());
        } else if !is_first {
            ui.horizontal(|ui| {
                ui.label("Operation");
                egui::ComboBox::from_id_salt("g2d_op").selected_text(f.op.label()).show_ui(ui, |ui| {
                    for o in BoolOp::ALL {
                        ui.selectable_value(&mut f.op, o, o.label());
                    }
                });
            });
        }
        ui.label(egui::RichText::new(f.shape.kind()).strong());
        shape_params(ui, &mut f.shape, speed, st);
    });
}

fn row(ui: &mut Ui, label: &str, add: &mut dyn FnMut(&mut Ui)) {
    ui.horizontal(|ui| {
        ui.label(label);
        add(ui);
    });
}

fn shape_params(ui: &mut Ui, shape: &mut Shape, speed: f64, st: &mut Ed) {
    match shape {
        Shape::Rect { center, size, angle_deg } => {
            row(ui, "Center", &mut |ui| xy(ui, center, speed));
            row(ui, "Width", &mut |ui| {
                dv(ui, &mut size[0], speed);
            });
            row(ui, "Height", &mut |ui| {
                dv(ui, &mut size[1], speed);
            });
            row(ui, "Angle [deg]", &mut |ui| {
                dv(ui, angle_deg, 0.5);
            });
        }
        Shape::Circle { center, radius } => {
            row(ui, "Center", &mut |ui| xy(ui, center, speed));
            row(ui, "Radius", &mut |ui| {
                dv(ui, radius, speed);
            });
        }
        Shape::RegularPolygon { center, radius, sides, angle_deg } => {
            row(ui, "Center", &mut |ui| xy(ui, center, speed));
            row(ui, "Circumradius", &mut |ui| {
                dv(ui, radius, speed);
            });
            row(ui, "Sides", &mut |ui| {
                ui.add(egui::DragValue::new(sides).range(3..=256));
            });
            row(ui, "Angle [deg]", &mut |ui| {
                dv(ui, angle_deg, 0.5);
            });
        }
        Shape::Polygon { pts } => point_list(ui, pts, speed, 3),
        Shape::Polyline { pts, closed } => {
            ui.checkbox(closed, "Closed (region) instead of open profile");
            point_list(ui, pts, speed, 2);
        }
        Shape::TriMesh { pts, tris } => {
            ui.label(format!("{} nodes, {} triangles. Drag nodes on the canvas.", pts.len(), tris.len()));
            point_list(ui, pts, speed, 3);
        }
        Shape::Sketch { start, segs, closed } => {
            ui.checkbox(closed, "Closed (region) instead of open profile");
            row(ui, "Start", &mut |ui| xy(ui, start, speed));
            let last = segs.iter().map(|s| s.end()).last().unwrap_or(*start);
            let mut del: Option<usize> = None;
            for (k, s) in segs.iter_mut().enumerate() {
                ui.separator();
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(format!("{}. {}", k + 1, s.kind())).strong());
                    if ui.small_button("x").on_hover_text("Delete segment").clicked() {
                        del = Some(k);
                    }
                });
                match s {
                    Seg::Line { to } => row(ui, "To", &mut |ui| xy(ui, to, speed)),
                    Seg::Arc { mid, to } => {
                        row(ui, "Through", &mut |ui| xy(ui, mid, speed));
                        row(ui, "To", &mut |ui| xy(ui, to, speed));
                    }
                    Seg::Quad { c, to } => {
                        row(ui, "Control", &mut |ui| xy(ui, c, speed));
                        row(ui, "To", &mut |ui| xy(ui, to, speed));
                    }
                    Seg::Cubic { c1, c2, to } => {
                        row(ui, "Control 1", &mut |ui| xy(ui, c1, speed));
                        row(ui, "Control 2", &mut |ui| xy(ui, c2, speed));
                        row(ui, "To", &mut |ui| xy(ui, to, speed));
                    }
                    Seg::Spline { through } => {
                        let mut d: Option<usize> = None;
                        for (j, p) in through.iter_mut().enumerate() {
                            ui.horizontal(|ui| {
                                xy(ui, p, speed);
                                if ui.small_button("x").clicked() {
                                    d = Some(j);
                                }
                            });
                        }
                        if let Some(j) = d.filter(|_| through.len() > 1) {
                            through.remove(j);
                        }
                        if ui.small_button("+ point").clicked() {
                            let l = through.last().copied().unwrap_or(last);
                            through.push([l[0] + speed * 20.0, l[1]]);
                        }
                    }
                }
            }
            if let Some(k) = del {
                segs.remove(k);
            }
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                ui.label("Add segment:");
                let l = segs.last().map(|s| s.end()).unwrap_or(*start);
                let d = (st.snap.max(1e-6)) * 10.0;
                if ui.small_button("Line").clicked() {
                    segs.push(Seg::Line { to: [l[0] + d, l[1]] });
                }
                if ui.small_button("Arc").clicked() {
                    segs.push(Seg::Arc { mid: [l[0] + d * 0.5, l[1] + d * 0.5], to: [l[0] + d, l[1]] });
                }
                if ui.small_button("Quad").clicked() {
                    segs.push(Seg::Quad { c: [l[0] + d * 0.5, l[1] + d * 0.5], to: [l[0] + d, l[1]] });
                }
                if ui.small_button("Cubic").clicked() {
                    segs.push(Seg::Cubic { c1: [l[0] + d * 0.3, l[1] + d * 0.5], c2: [l[0] + d * 0.7, l[1] + d * 0.5], to: [l[0] + d, l[1]] });
                }
                if ui.small_button("Spline").clicked() {
                    segs.push(Seg::Spline { through: vec![[l[0] + d * 0.5, l[1] + d * 0.3], [l[0] + d, l[1]]] });
                }
            });
        }
    }
}

fn point_list(ui: &mut Ui, pts: &mut Vec<P>, speed: f64, min: usize) {
    let mut del: Option<usize> = None;
    for (j, p) in pts.iter_mut().enumerate() {
        ui.horizontal(|ui| {
            ui.label(format!("{}", j + 1));
            xy(ui, p, speed);
            if ui.small_button("x").on_hover_text("Delete vertex").clicked() {
                del = Some(j);
            }
        });
    }
    if let Some(j) = del.filter(|_| pts.len() > min) {
        pts.remove(j);
    }
    if ui.small_button("+ vertex").clicked() {
        let l = pts.last().copied().unwrap_or([0.0, 0.0]);
        pts.push([l[0] + speed * 20.0, l[1]]);
    }
}

// ---------------------------------------------------------------- canvas

fn w2s(rect: Rect, vc: P, s: f64, p: P) -> Pos2 {
    pos2(rect.center().x + ((p[0] - vc[0]) * s) as f32, rect.center().y - ((p[1] - vc[1]) * s) as f32)
}

fn s2w(rect: Rect, vc: P, s: f64, q: Pos2) -> P {
    [vc[0] + (q.x - rect.center().x) as f64 / s, vc[1] - (q.y - rect.center().y) as f64 / s]
}

fn nice_step(min: f64) -> f64 {
    let e = 10f64.powf(min.log10().floor());
    for m in [1.0, 2.0, 5.0, 10.0] {
        if e * m >= min {
            return e * m;
        }
    }
    e * 10.0
}

fn fit(st: &mut Ed, g: &Geom2D, rect: Rect) {
    let (lo, hi) = g.bounds();
    let (w, h) = ((hi[0] - lo[0]).max(1e-9), (hi[1] - lo[1]).max(1e-9));
    if hi[0] - lo[0] <= 0.0 && hi[1] - lo[1] <= 0.0 {
        st.vc = [0.0, 0.0];
        st.scale = 200.0;
        return;
    }
    st.vc = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5];
    st.scale = ((rect.width() as f64 * 0.8) / w).min((rect.height() as f64 * 0.8) / h).clamp(1e-6, 1e9);
}

fn canvas(ui: &mut Ui, st: &mut Ed, g: &mut Geom2D) {
    let size = ui.available_size().max(vec2(200.0, 200.0));
    let (resp, painter) = ui.allocate_painter(size, Sense::click_and_drag());
    let rect = resp.rect;
    let vis = ui.visuals().clone();
    painter.rect_filled(rect, 0.0, vis.extreme_bg_color);
    let painter = painter.with_clip_rect(rect);
    if !st.fitted {
        fit(st, g, rect);
        st.fitted = true;
    }

    // zoom around the cursor
    if let Some(hp) = resp.hover_pos() {
        let (scroll, zoom) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
        let f = ((scroll * 0.002) as f64).exp() * zoom as f64;
        if (f - 1.0).abs() > 1e-9 {
            let cw = s2w(rect, st.vc, st.scale, hp);
            st.scale = (st.scale * f).clamp(1e-6, 1e9);
            st.vc = [cw[0] - (hp.x - rect.center().x) as f64 / st.scale, cw[1] + (hp.y - rect.center().y) as f64 / st.scale];
        }
    }
    let (vc, sc) = (st.vc, st.scale);

    // grid
    let step = nice_step(40.0 / sc);
    let gcol = vis.widgets.noninteractive.bg_stroke.color.gamma_multiply(0.5);
    let (w0, w1) = (s2w(rect, vc, sc, rect.left_bottom()), s2w(rect, vc, sc, rect.right_top()));
    let mut x = (w0[0] / step).floor() * step;
    while x <= w1[0] {
        let a = w2s(rect, vc, sc, [x, 0.0]).x;
        let major = ((x / step).round() as i64) % 5 == 0;
        painter.line_segment([pos2(a, rect.top()), pos2(a, rect.bottom())], Stroke::new(if major { 1.0 } else { 0.5 }, if major { gcol } else { gcol.gamma_multiply(0.5) }));
        if major {
            painter.text(pos2(a + 2.0, rect.bottom() - 2.0), Align2::LEFT_BOTTOM, format!("{x:.6}").trim_end_matches('0').trim_end_matches('.').to_string(), FontId::proportional(10.0), vis.weak_text_color());
        }
        x += step;
    }
    let mut y = (w0[1] / step).floor() * step;
    while y <= w1[1] {
        let b = w2s(rect, vc, sc, [0.0, y]).y;
        let major = ((y / step).round() as i64) % 5 == 0;
        painter.line_segment([pos2(rect.left(), b), pos2(rect.right(), b)], Stroke::new(if major { 1.0 } else { 0.5 }, if major { gcol } else { gcol.gamma_multiply(0.5) }));
        if major {
            painter.text(pos2(rect.left() + 2.0, b - 1.0), Align2::LEFT_BOTTOM, format!("{y:.6}").trim_end_matches('0').trim_end_matches('.').to_string(), FontId::proportional(10.0), vis.weak_text_color());
        }
        y += step;
    }
    let o = w2s(rect, vc, sc, [0.0, 0.0]);
    let acol = vis.widgets.noninteractive.fg_stroke.color.gamma_multiply(0.6);
    painter.line_segment([pos2(rect.left(), o.y), pos2(rect.right(), o.y)], Stroke::new(1.0, acol));
    painter.line_segment([pos2(o.x, rect.top()), pos2(o.x, rect.bottom())], Stroke::new(1.0, acol));

    // caches: outlines and mesh depend on the geometry revision and the zoom bucket
    let zb = (sc.log2() * 2.0).round() as i32;
    let tol = 0.5 / sc;
    let mkey = (st.rev, zb, if st.mesh_on { st.mesh_h.to_bits() } else { 0 });
    if st.cache_key != mkey {
        st.outlines = g.outlines_tagged(tol);
        st.mesh = if st.mesh_on && st.mesh_h > 0.0 { g.triangulate(st.mesh_h) } else { (Vec::new(), Vec::new()) };
        st.cache_key = mkey;
    }

    let accent = vis.hyperlink_color;
    let ink = vis.strong_text_color();
    // mesh preview
    if st.mesh_on {
        let (pts, tris) = &st.mesh;
        let fill = accent.gamma_multiply(0.10);
        let line = Stroke::new(0.7, accent.gamma_multiply(0.55));
        for t in tris {
            let q = [w2s(rect, vc, sc, pts[t[0]]), w2s(rect, vc, sc, pts[t[1]]), w2s(rect, vc, sc, pts[t[2]])];
            painter.add(egui::Shape::convex_polygon(q.to_vec(), fill, line));
        }
    }
    // result outlines
    for (pts, closed) in &st.outlines {
        let q: Vec<Pos2> = pts.iter().map(|&p| w2s(rect, vc, sc, p)).collect();
        if *closed {
            painter.add(egui::Shape::closed_line(q, Stroke::new(1.8, ink)));
        } else {
            painter.add(egui::Shape::line(q, Stroke::new(1.8, Color32::from_rgb(235, 150, 40))));
        }
    }
    // selected feature: own outline, control polygon and handles
    let sel = st.sel.filter(|&i| i < g.features.len());
    let mut handles: Vec<P> = Vec::new();
    if let Some(i) = sel {
        let f = &g.features[i];
        for (pts, closed) in f.shape.sample(tol) {
            let q: Vec<Pos2> = pts.iter().map(|&p| w2s(rect, vc, sc, p)).collect();
            if closed {
                painter.add(egui::Shape::closed_line(q, Stroke::new(2.2, accent)));
            } else {
                painter.add(egui::Shape::line(q, Stroke::new(2.2, accent)));
            }
        }
        handles = f.shape.handles();
        if let Shape::Sketch { start, segs, .. } = &f.shape {
            // dashed guides from on-curve points to their control points
            let mut cur = *start;
            for s in segs {
                let guide: Vec<(P, P)> = match s {
                    Seg::Quad { c, to } => vec![(cur, *c), (*c, *to)],
                    Seg::Cubic { c1, c2, to } => vec![(cur, *c1), (*c2, *to)],
                    _ => vec![],
                };
                for (a, b) in guide {
                    painter.line_segment([w2s(rect, vc, sc, a), w2s(rect, vc, sc, b)], Stroke::new(1.0, accent.gamma_multiply(0.5)));
                }
                cur = s.end();
            }
        }
        for (k, &p) in handles.iter().enumerate() {
            let q = w2s(rect, vc, sc, p);
            let on = st.drag == Some(k);
            painter.circle_filled(q, if on { 6.0 } else { 4.5 }, if on { Color32::WHITE } else { accent });
            painter.circle_stroke(q, if on { 6.0 } else { 4.5 }, Stroke::new(1.0, vis.extreme_bg_color));
        }
    }

    // interaction
    let snap = |p: P, on: bool, step: f64| -> P { if on && step > 0.0 { [(p[0] / step).round() * step, (p[1] / step).round() * step] } else { p } };
    let alt = ui.input(|i| i.modifiers.alt);
    let snap_on = st.snap_on != alt;
    if resp.drag_started_by(egui::PointerButton::Primary) {
        st.drag = None;
        if let Some(pp) = resp.interact_pointer_pos() {
            let mut best: Option<(usize, f32)> = None;
            for (k, &p) in handles.iter().enumerate() {
                let d = w2s(rect, vc, sc, p).distance(pp);
                if d < 10.0 && best.map_or(true, |(_, bd)| d < bd) {
                    best = Some((k, d));
                }
            }
            st.drag = best.map(|b| b.0);
        }
    }
    if resp.dragged_by(egui::PointerButton::Primary) {
        match (st.drag, sel, resp.interact_pointer_pos()) {
            (Some(k), Some(i), Some(pp)) => {
                let p = snap(s2w(rect, vc, sc, pp), snap_on, st.snap);
                g.features[i].shape.set_handle(k, p);
            }
            _ => {
                let d = resp.drag_delta();
                st.vc = [vc[0] - d.x as f64 / sc, vc[1] + d.y as f64 / sc];
            }
        }
    } else if resp.dragged_by(egui::PointerButton::Middle) || resp.dragged_by(egui::PointerButton::Secondary) {
        let d = resp.drag_delta();
        st.vc = [vc[0] - d.x as f64 / sc, vc[1] + d.y as f64 / sc];
    }
    if resp.drag_stopped() {
        st.drag = None;
    }
    if resp.clicked_by(egui::PointerButton::Primary) && st.add_points {
        if let (Some(i), Some(pp)) = (sel, resp.interact_pointer_pos()) {
            let p = snap(s2w(rect, vc, sc, pp), snap_on, st.snap);
            match &mut g.features[i].shape {
                Shape::Polygon { pts } | Shape::Polyline { pts, .. } => pts.push(p),
                Shape::Sketch { segs, .. } => segs.push(Seg::Line { to: p }),
                _ => {}
            }
        }
    }
    if resp.double_clicked() {
        st.fitted = false;
    }
    if let Some(hp) = resp.hover_pos() {
        let w = s2w(rect, st.vc, st.scale, hp);
        let w = snap(w, snap_on, st.snap);
        painter.text(rect.right_top() + vec2(-6.0, 6.0), Align2::RIGHT_TOP, format!("x {:.5}  y {:.5}  [m]", w[0], w[1]), FontId::monospace(11.0), vis.weak_text_color());
    }
    painter.text(rect.left_top() + vec2(6.0, 6.0), Align2::LEFT_TOP, "wheel: zoom   drag background: pan   drag points: edit   alt: toggle snap   double click: fit", FontId::proportional(10.0), vis.weak_text_color());
}
