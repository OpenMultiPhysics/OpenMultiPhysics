//! Model map: a 2D canvas on which components are placed and their ports wired together.
//! Connections are straight line segments through optional control points: drag anywhere
//! on a line to insert a control point and move it, double-click a control point to remove it.

use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};
use omp::library::{self, Domain, Side};
use omp::model::{PortRef, Project};
use omp::validate::Issue;

pub const BOX_W: f32 = 76.0;
pub const BOX_H: f32 = 60.0;

/// Box size of a component on the map (canvas units).
pub fn comp_size(c: &omp::model::Component) -> Vec2 {
    c.size.map(|s| Vec2::new(s[0], s[1])).unwrap_or(Vec2::new(BOX_W, BOX_H))
}

#[derive(Clone, Debug, PartialEq)]
pub enum Selection {
    Comp(u32),
    Conn(usize),
    Note(usize),
}

enum Drag {
    None,
    Pan,
    Move(u32),
    MoveNote(usize),
    Wire(PortRef, Pos2),
    /// control point `1` of connection `0`
    Ctrl(usize, usize),
    /// resizing a component box from its bottom-right corner
    Resize(u32),
}

pub struct Canvas {
    pub pan: Vec2,
    pub zoom: f32,
    pub selected: Option<Selection>,
    pub placing: Option<&'static str>,
    drag: Drag,
    pub message: Option<String>,
    pub fit_request: bool,
    /// user images of components: (content hash, texture)
    textures: std::collections::HashMap<u32, (u64, Option<egui::TextureHandle>)>,
}

impl Default for Canvas {
    fn default() -> Self {
        Canvas { pan: Vec2::new(40.0, 40.0), zoom: 1.0, selected: None, placing: None, drag: Drag::None, message: None, fit_request: true, textures: Default::default() }
    }
}

fn rgb(c: [u8; 3]) -> Color32 {
    Color32::from_rgb(c[0], c[1], c[2])
}

/// Port positions (canvas units) of a component placed at `pos` (box center). Ports keep their
/// default side unless moved by the user; the ports of each side are spread evenly along it
/// (one port sits in the middle).
pub fn port_positions(c: &omp::model::Component) -> Vec<(String, Pos2, Domain, bool, Vec2)> {
    let ports = library::ports_of(c);
    let center = Pos2::new(c.pos[0], c.pos[1]);
    let sz = comp_size(c);
    let (bw, bh) = (sz.x, sz.y);
    let mut out = vec![];
    // (port, side, order key)
    let mut placed: Vec<(&library::PortDef, Side, f32)> = vec![];
    for side in [Side::Left, Side::Right, Side::Top, Side::Bottom] {
        let def: Vec<_> = ports.iter().filter(|p| p.side == side).collect();
        let n = def.len();
        for (i, p) in def.into_iter().enumerate() {
            match c.port_places.get(&p.name) {
                Some(pl) => placed.push((p, pl.side, pl.order)),
                None => placed.push((p, side, (i as f32 + 1.0) / (n as f32 + 1.0))),
            }
        }
    }
    for side in [Side::Left, Side::Right, Side::Top, Side::Bottom] {
        let mut ps: Vec<_> = placed.iter().filter(|x| x.1 == side).collect();
        ps.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
        let n = ps.len();
        for (i, (p, _, _)) in ps.iter().enumerate() {
            let s = (i as f32 + 1.0) / (n as f32 + 1.0);
            let (pt, d) = match side {
                Side::Left => (Pos2::new(center.x - bw / 2.0, center.y - bh / 2.0 + s * bh), Vec2::new(-1.0, 0.0)),
                Side::Right => (Pos2::new(center.x + bw / 2.0, center.y - bh / 2.0 + s * bh), Vec2::new(1.0, 0.0)),
                Side::Top => (Pos2::new(center.x - bw / 2.0 + s * bw, center.y - bh / 2.0), Vec2::new(0.0, -1.0)),
                Side::Bottom => (Pos2::new(center.x - bw / 2.0 + s * bw, center.y + bh / 2.0), Vec2::new(0.0, 1.0)),
            };
            out.push((p.name.clone(), pt, p.domain, p.owner, d));
        }
    }
    out
}

fn seg_dist(p: Pos2, a: Pos2, b: Pos2) -> (f32, f32) {
    let ab = b - a;
    let l2 = ab.length_sq();
    let t = if l2 > 0.0 { ((p - a).dot(ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
    ((a + ab * t).distance(p), t)
}

impl Canvas {
    fn to_screen(&self, origin: Pos2, p: Pos2) -> Pos2 {
        origin + (p.to_vec2() * self.zoom) + self.pan
    }
    fn to_canvas(&self, origin: Pos2, s: Pos2) -> Pos2 {
        ((s - origin - self.pan) / self.zoom).to_pos2()
    }

    fn fit(&mut self, project: &Project, rect: Rect) {
        if project.components.is_empty() {
            self.pan = Vec2::new(40.0, 40.0);
            self.zoom = 1.0;
            return;
        }
        let mut lo = Pos2::new(f32::INFINITY, f32::INFINITY);
        let mut hi = Pos2::new(f32::NEG_INFINITY, f32::NEG_INFINITY);
        for c in &project.components {
            let z = comp_size(c);
            lo = lo.min(Pos2::new(c.pos[0] - z.x, c.pos[1] - z.y));
            hi = hi.max(Pos2::new(c.pos[0] + z.x, c.pos[1] + z.y + 20.0));
        }
        for n in &project.notes {
            lo = lo.min(Pos2::new(n.pos[0], n.pos[1]));
            hi = hi.max(Pos2::new(n.pos[0] + 200.0, n.pos[1] + 20.0));
        }
        for c in &project.connections {
            for p in &c.pts {
                lo = lo.min(Pos2::new(p[0], p[1]));
                hi = hi.max(Pos2::new(p[0], p[1]));
            }
        }
        let size = hi - lo;
        self.zoom = (rect.width() / size.x).min(rect.height() / size.y).clamp(0.3, 1.6);
        let center = (lo.to_vec2() + hi.to_vec2()) * 0.5;
        self.pan = rect.size() * 0.5 - center * self.zoom;
    }

    /// Draws and edits the model map. Returns true if the project changed.
    pub fn show(&mut self, ui: &mut egui::Ui, project: &mut Project, issues: &[Issue]) -> bool {
        let mut changed = false;
        let avail = ui.available_size();
        let (resp, painter) = ui.allocate_painter(avail, Sense::click_and_drag());
        let rect = resp.rect;
        let origin = rect.min;
        if self.fit_request {
            self.fit(project, rect);
            self.fit_request = false;
        }
        let dark = ui.visuals().dark_mode;
        let bg = if dark { Color32::from_rgb(30, 32, 38) } else { Color32::from_rgb(246, 247, 250) };
        let text_col = if dark { Color32::from_gray(225) } else { Color32::from_gray(30) };
        painter.rect_filled(rect, 0.0, bg);
        let painter = painter.with_clip_rect(rect);

        // grid
        let g = 40.0 * self.zoom;
        if g > 8.0 {
            let gc = if dark { Color32::from_gray(42) } else { Color32::from_gray(228) };
            let ox = (self.pan.x % g + g) % g;
            let oy = (self.pan.y % g + g) % g;
            let mut x = rect.left() + ox;
            while x < rect.right() {
                painter.line_segment([Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())], Stroke::new(1.0, gc));
                x += g;
            }
            let mut y = rect.top() + oy;
            while y < rect.bottom() {
                painter.line_segment([Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)], Stroke::new(1.0, gc));
                y += g;
            }
        }

        let pointer = resp.hover_pos().or_else(|| ui.input(|i| i.pointer.hover_pos()));

        // port screen positions
        let mut ports: Vec<(PortRef, Pos2, Domain, bool, Vec2)> = vec![];
        for c in &project.components {
            for (name, p, d, owner, dir) in port_positions(c) {
                ports.push((PortRef { comp: c.id, port: name }, self.to_screen(origin, p), d, owner, dir));
            }
        }
        let port_r = (5.0 * self.zoom).clamp(3.5, 8.0);
        let hit_port = |p: Pos2| -> Option<usize> {
            ports.iter().enumerate().filter(|(_, x)| x.1.distance(p) < port_r + 4.0).min_by(|a, b| a.1.1.distance(p).partial_cmp(&b.1.1.distance(p)).unwrap()).map(|(i, _)| i)
        };
        let comp_rects: Vec<(u32, Rect)> = project
            .components
            .iter()
            .map(|c| (c.id, Rect::from_center_size(self.to_screen(origin, Pos2::new(c.pos[0], c.pos[1])), comp_size(c) * self.zoom)))
            .collect();
        let hit_comp = |p: Pos2| -> Option<u32> { comp_rects.iter().rev().find(|(_, r)| r.contains(p)).map(|(id, _)| *id) };
        // bottom-right corner handle of a box
        let hit_corner = |p: Pos2| -> Option<u32> { comp_rects.iter().rev().find(|(_, r)| r.right_bottom().distance(p) < 9.0).map(|(id, _)| *id) };
        let find_port = |r: &PortRef| ports.iter().find(|x| &x.0 == r);
        // connection polylines (screen)
        let paths: Vec<Option<(Vec<Pos2>, Domain)>> = project
            .connections
            .iter()
            .map(|c| {
                let (a, b) = (find_port(&c.a)?, find_port(&c.b)?);
                let mut v = vec![a.1];
                v.extend(c.pts.iter().map(|p| self.to_screen(origin, Pos2::new(p[0], p[1]))));
                v.push(b.1);
                Some((v, a.2))
            })
            .collect();
        let hit_ctrl = |p: Pos2| -> Option<(usize, usize)> {
            paths.iter().enumerate().find_map(|(i, c)| {
                let (pts, _) = c.as_ref()?;
                (1..pts.len() - 1).find(|k| pts[*k].distance(p) < 7.0).map(|k| (i, k - 1))
            })
        };
        let hit_conn = |p: Pos2| -> Option<(usize, usize, f32)> {
            paths.iter().enumerate().find_map(|(i, c)| {
                let (pts, _) = c.as_ref()?;
                pts.windows(2).enumerate().find_map(|(s, w)| {
                    let (d, t) = seg_dist(p, w[0], w[1]);
                    (d < 6.0).then_some((i, s, t))
                })
            })
        };
        let zf = self.zoom.max(0.6);
        let note_rects: Vec<Rect> = project
            .notes
            .iter()
            .map(|n| Rect::from_min_size(self.to_screen(origin, Pos2::new(n.pos[0], n.pos[1])), Vec2::new(n.text.len() as f32 * 7.0 * zf, 18.0)))
            .collect();
        let hit_note = |p: Pos2| -> Option<usize> { note_rects.iter().position(|r| r.contains(p)) };

        // ---------------------------------------------------------------- interaction
        if resp.drag_started_by(egui::PointerButton::Primary) {
            if let Some(p) = resp.interact_pointer_pos() {
                if let Some(i) = hit_port(p) {
                    self.drag = Drag::Wire(ports[i].0.clone(), ports[i].1);
                } else if let Some(id) = hit_corner(p) {
                    self.selected = Some(Selection::Comp(id));
                    self.drag = Drag::Resize(id);
                } else if let Some((ci, k)) = hit_ctrl(p) {
                    self.selected = Some(Selection::Conn(ci));
                    self.drag = Drag::Ctrl(ci, k);
                } else if let Some(id) = hit_comp(p) {
                    self.selected = Some(Selection::Comp(id));
                    self.drag = Drag::Move(id);
                } else if let Some((ci, seg, _)) = hit_conn(p) {
                    // grabbing a line inserts a control point there
                    let cp = self.to_canvas(origin, p);
                    project.connections[ci].pts.insert(seg, [cp.x, cp.y]);
                    self.selected = Some(Selection::Conn(ci));
                    self.drag = Drag::Ctrl(ci, seg);
                    changed = true;
                } else if let Some(i) = hit_note(p) {
                    self.selected = Some(Selection::Note(i));
                    self.drag = Drag::MoveNote(i);
                } else {
                    self.drag = Drag::Pan;
                }
            }
        }
        if resp.dragged_by(egui::PointerButton::Middle) || resp.dragged_by(egui::PointerButton::Secondary) {
            self.pan += resp.drag_delta();
        }
        if resp.dragged_by(egui::PointerButton::Primary) {
            let d = resp.drag_delta();
            match &self.drag {
                Drag::Pan => self.pan += d,
                Drag::Move(id) => {
                    if let Some(c) = project.comp_mut(*id) {
                        c.pos[0] += d.x / self.zoom;
                        c.pos[1] += d.y / self.zoom;
                        changed = true;
                    }
                }
                Drag::Resize(id) => {
                    // the box keeps its top-left corner; width and height change independently
                    if let Some(c) = project.comp_mut(*id) {
                        let z = comp_size(c);
                        let nw = (z.x + d.x / self.zoom).max(36.0);
                        let nh = (z.y + d.y / self.zoom).max(30.0);
                        c.pos[0] += (nw - z.x) / 2.0;
                        c.pos[1] += (nh - z.y) / 2.0;
                        c.size = Some([nw, nh]);
                        changed = true;
                    }
                }
                Drag::MoveNote(i) => {
                    if let Some(n) = project.notes.get_mut(*i) {
                        n.pos[0] += d.x / self.zoom;
                        n.pos[1] += d.y / self.zoom;
                        changed = true;
                    }
                }
                Drag::Ctrl(ci, k) => {
                    if let Some(p) = project.connections.get_mut(*ci).and_then(|c| c.pts.get_mut(*k)) {
                        p[0] += d.x / self.zoom;
                        p[1] += d.y / self.zoom;
                        changed = true;
                    }
                }
                _ => {}
            }
        }
        if resp.drag_stopped() {
            if let Drag::Wire(from, _) = &self.drag {
                if let Some(p) = pointer {
                    let own = comp_rects.iter().find(|(id, _)| *id == from.comp).map(|x| x.1);
                    // releasing on another port of the same box also moves the port (reordering)
                    let on_port = hit_port(p).filter(|i| ports[*i].0.comp != from.comp);
                    if let (None, Some(r)) = (on_port, own.filter(|r| r.expand(18.0 * self.zoom).contains(p))) {
                        // released on (or next to) its own box: move the port to the nearest side
                        let (dl, dr, dt, db) = ((p.x - r.left()).abs(), (p.x - r.right()).abs(), (p.y - r.top()).abs(), (p.y - r.bottom()).abs());
                        let m = dl.min(dr).min(dt).min(db);
                        let (side, order) = if m == dl {
                            (Side::Left, (p.y - r.top()) / r.height())
                        } else if m == dr {
                            (Side::Right, (p.y - r.top()) / r.height())
                        } else if m == dt {
                            (Side::Top, (p.x - r.left()) / r.width())
                        } else {
                            (Side::Bottom, (p.x - r.left()) / r.width())
                        };
                        if let Some(c) = project.comp_mut(from.comp) {
                            c.port_places.insert(from.port.clone(), omp::model::PortPlace { side, order: order.clamp(0.0, 1.0) });
                            changed = true;
                        }
                        self.message = None;
                    } else if let Some(i) = on_port {
                        let to = ports[i].0.clone();
                        match omp::validate::check_connection(project, from, &to) {
                            Ok(()) => {
                                if project.connect((from.comp, &from.port), (to.comp, &to.port)) {
                                    changed = true;
                                }
                                self.message = None;
                            }
                            Err(e) => self.message = Some(format!("connection refused: {e}")),
                        }
                    }
                }
            }
            match self.drag {
                Drag::Move(id) => {
                    if let Some(c) = project.comp_mut(id) {
                        c.pos[0] = (c.pos[0] / 10.0).round() * 10.0;
                        c.pos[1] = (c.pos[1] / 10.0).round() * 10.0;
                    }
                }
                Drag::Resize(id) => {
                    if let Some(c) = project.comp_mut(id) {
                        if let Some(z) = c.size.as_mut() {
                            z[0] = (z[0] / 4.0).round() * 4.0;
                            z[1] = (z[1] / 4.0).round() * 4.0;
                        }
                    }
                }
                Drag::Ctrl(ci, k) => {
                    // snap, and drop control points that ended up on the straight line
                    if let Some(c) = project.connections.get_mut(ci) {
                        if let Some(p) = c.pts.get_mut(k) {
                            p[0] = (p[0] / 5.0).round() * 5.0;
                            p[1] = (p[1] / 5.0).round() * 5.0;
                        }
                    }
                }
                _ => {}
            }
            self.drag = Drag::None;
        }
        if resp.double_clicked() {
            if let Some(p) = resp.interact_pointer_pos() {
                if let Some((ci, k)) = hit_ctrl(p) {
                    project.connections[ci].pts.remove(k);
                    changed = true;
                }
            }
        }
        // components dragged from the library
        if let Some(kind) = resp.dnd_release_payload::<&'static str>() {
            if let Some(p) = pointer.filter(|p| rect.contains(*p)) {
                let cp = self.to_canvas(origin, p);
                let id = project.add(*kind, [(cp.x / 10.0).round() * 10.0, (cp.y / 10.0).round() * 10.0]);
                self.selected = Some(Selection::Comp(id));
                self.placing = None;
                changed = true;
            }
        }
        let dnd_hover = resp.dnd_hover_payload::<&'static str>().map(|k| *k);
        if resp.clicked() || resp.secondary_clicked() {
            if let Some(p) = resp.interact_pointer_pos() {
                if let Some(kind) = self.placing.take().filter(|_| resp.clicked()) {
                    let cp = self.to_canvas(origin, p);
                    let id = project.add(kind, [(cp.x / 10.0).round() * 10.0, (cp.y / 10.0).round() * 10.0]);
                    self.selected = Some(Selection::Comp(id));
                    changed = true;
                } else if let Some(id) = hit_comp(p) {
                    self.selected = Some(Selection::Comp(id));
                } else if let Some(i) = hit_note(p) {
                    self.selected = Some(Selection::Note(i));
                } else if let Some((ci, _)) = hit_ctrl(p) {
                    self.selected = Some(Selection::Conn(ci));
                } else if let Some((i, _, _)) = hit_conn(p) {
                    self.selected = Some(Selection::Conn(i));
                } else if resp.clicked() {
                    self.selected = None;
                }
            }
        }
        if resp.hovered() {
            let (scroll, zd) = ui.input(|i| (i.smooth_scroll_delta, i.zoom_delta()));
            let z = if zd != 1.0 { zd } else if ui.input(|i| i.modifiers.command) { (scroll.y * 0.003).exp() } else { 1.0 };
            if z != 1.0 {
                if let Some(p) = pointer {
                    let before = self.to_canvas(origin, p);
                    self.zoom = (self.zoom * z).clamp(0.25, 3.0);
                    let after = self.to_screen(origin, before);
                    self.pan += p - after;
                }
            } else if scroll != Vec2::ZERO {
                self.pan += scroll;
            }
            if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                self.placing = None;
                self.selected = None;
            }
        }
        let del = ui.input(|i| i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace)) && !ui.ctx().egui_wants_keyboard_input();
        if del && resp.hovered() {
            changed |= self.delete_selected(project);
        }
        resp.context_menu(|ui| match self.selected.clone() {
            Some(Selection::Comp(id)) => {
                if ui.button("Duplicate").clicked() {
                    if let Some(c) = project.comp(id).cloned() {
                        let nid = project.add(&c.kind, [c.pos[0] + 30.0, c.pos[1] + 30.0]);
                        if let Some(n) = project.comp_mut(nid) {
                            n.params = c.params.clone();
                            n.fe = c.fe.clone();
                        }
                        self.selected = Some(Selection::Comp(nid));
                        changed = true;
                    }
                    ui.close();
                }
                if project.comp(id).map(|c| !c.port_places.is_empty()).unwrap_or(false) && ui.button("Reset port positions").clicked() {
                    if let Some(c) = project.comp_mut(id) {
                        c.port_places.clear();
                        changed = true;
                    }
                    ui.close();
                }
                if ui.button("Set image…").on_hover_text("PNG or JPEG shown in the box (embedded in the model)").clicked() {
                    if let Some(path) = rfd::FileDialog::new().add_filter("Image", &["png", "jpg", "jpeg"]).pick_file() {
                        match std::fs::read(&path) {
                            Ok(bytes) if image::load_from_memory(&bytes).is_ok() => {
                                if let Some(c) = project.comp_mut(id) {
                                    c.image = Some(omp::model::base64_encode(&bytes));
                                    changed = true;
                                }
                            }
                            Ok(_) => self.message = Some("not a PNG / JPEG image".into()),
                            Err(e) => self.message = Some(format!("cannot read the image: {e}")),
                        }
                    }
                    ui.close();
                }
                if project.comp(id).map(|c| c.image.is_some()).unwrap_or(false) && ui.button("Remove image").clicked() {
                    if let Some(c) = project.comp_mut(id) {
                        c.image = None;
                        changed = true;
                    }
                    ui.close();
                }
                if project.comp(id).map(|c| c.size.is_some()).unwrap_or(false) && ui.button("Reset size").clicked() {
                    if let Some(c) = project.comp_mut(id) {
                        c.size = None;
                        changed = true;
                    }
                    ui.close();
                }
                if ui.button("Disconnect all ports").clicked() {
                    project.connections.retain(|c| c.a.comp != id && c.b.comp != id);
                    changed = true;
                    ui.close();
                }
                if ui.button("Delete").clicked() {
                    changed |= self.delete_selected(project);
                    ui.close();
                }
            }
            Some(Selection::Conn(i)) => {
                if ui.button("Straighten (remove control points)").clicked() {
                    if let Some(c) = project.connections.get_mut(i) {
                        c.pts.clear();
                        changed = true;
                    }
                    ui.close();
                }
                if ui.button("Delete").clicked() {
                    changed |= self.delete_selected(project);
                    ui.close();
                }
            }
            Some(Selection::Note(_)) => {
                if ui.button("Delete").clicked() {
                    changed |= self.delete_selected(project);
                    ui.close();
                }
            }
            None => {
                if ui.button("Add text note").clicked() {
                    let p = ui.ctx().input(|i| i.pointer.interact_pos()).unwrap_or(rect.center());
                    let cp = self.to_canvas(origin, p);
                    project.notes.push(omp::model::Note { pos: [cp.x, cp.y], text: "note".into() });
                    self.selected = Some(Selection::Note(project.notes.len() - 1));
                    changed = true;
                    ui.close();
                }
                if ui.button("Fit view").clicked() {
                    self.fit_request = true;
                    ui.close();
                }
            }
        });

        // ---------------------------------------------------------------- drawing
        let bad_conn: Vec<usize> = issues.iter().filter(|i| i.error).filter_map(|i| i.conn).collect();
        let hover_conn = pointer.and_then(|p| if hit_port(p).is_none() && hit_comp(p).is_none() { hit_conn(p).map(|x| x.0) } else { None });
        for (i, c) in paths.iter().enumerate() {
            let Some((pts, dom)) = c else { continue };
            let sel = self.selected == Some(Selection::Conn(i));
            let w = if sel { 3.5 } else { 2.2 } * self.zoom.sqrt();
            let col = if bad_conn.contains(&i) {
                Color32::from_rgb(235, 80, 70)
            } else if sel {
                Color32::from_rgb(255, 230, 90)
            } else {
                rgb(dom.color())
            };
            painter.add(egui::Shape::line(pts.clone(), Stroke::new(w, col)));
            if sel || hover_conn == Some(i) {
                for p in &pts[1..pts.len() - 1] {
                    let r = Rect::from_center_size(*p, Vec2::splat(7.0));
                    painter.rect_filled(r, 1.0, col);
                    painter.rect_stroke(r, 1.0, Stroke::new(1.0, bg), StrokeKind::Inside);
                }
            }
        }
        if let Drag::Wire(from, start) = &self.drag {
            if let Some(r) = comp_rects.iter().find(|(id, _)| *id == from.comp).map(|x| x.1) {
                if pointer.map(|p| r.expand(18.0 * self.zoom).contains(p) && hit_port(p).is_none()).unwrap_or(false) {
                    painter.rect_stroke(r.expand(3.0), 8.0, Stroke::new(1.5, Color32::from_rgb(120, 200, 255)), StrokeKind::Outside);
                }
            }
            if let Some(p) = pointer {
                let dom = ports.iter().find(|x| x.0 == *from).map(|x| x.2).unwrap_or(Domain::Mech);
                painter.line_segment([*start, p], Stroke::new(2.0, rgb(dom.color()).gamma_multiply(0.7)));
            }
        }
        let fs = (12.0 * self.zoom).clamp(7.0, 18.0);
        for c in &project.components {
            let Some(def) = library::def(&c.kind) else { continue };
            let r = Rect::from_center_size(self.to_screen(origin, Pos2::new(c.pos[0], c.pos[1])), comp_size(c) * self.zoom);
            let sel = self.selected == Some(Selection::Comp(c.id));
            let dc = rgb(def.dim.color());
            let fill = if dark { Color32::from_rgb(44, 47, 56) } else { Color32::WHITE };
            painter.rect_filled(r.translate(Vec2::new(2.0, 3.0)), CornerRadius::same(8), Color32::from_black_alpha(40));
            painter.rect_filled(r, CornerRadius::same(8), fill);
            let band = Rect::from_min_max(r.min, Pos2::new(r.max.x, r.min.y + 13.0 * self.zoom));
            painter.rect_filled(band, CornerRadius { nw: 8, ne: 8, sw: 0, se: 0 }, dc);
            painter.text(band.center(), Align2::CENTER_CENTER, def.dim.short(), FontId::proportional(9.0 * self.zoom.max(0.8)), Color32::WHITE);
            let body = Rect::from_min_max(Pos2::new(r.left() + 3.0, band.bottom() + 2.0), Pos2::new(r.right() - 3.0, r.bottom() - 3.0));
            match self.texture(ui.ctx(), c) {
                Some(tex) => {
                    // fit the image into the box, keeping its own aspect ratio
                    let ts = tex.size_vec2();
                    let k = (body.width() / ts.x).min(body.height() / ts.y);
                    let ir = Rect::from_center_size(body.center(), ts * k);
                    painter.image(tex.id(), ir, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
                }
                None => {
                    let fs_icon = (22.0 * self.zoom * (body.height() / (BOX_H - 15.0) / self.zoom.max(1e-3)).min(body.width() / (BOX_W - 6.0) / self.zoom.max(1e-3)).clamp(0.6, 4.0)).max(6.0);
                    painter.text(body.center(), Align2::CENTER_CENTER, def.icon, FontId::proportional(fs_icon), dc);
                }
            }
            painter.rect_stroke(r, CornerRadius::same(8), Stroke::new(if sel { 2.5 } else { 1.0 }, if sel { Color32::from_rgb(255, 210, 60) } else { dc.gamma_multiply(0.8) }), StrokeKind::Outside);
            // resize handle (selected box or hovered corner)
            let corner_hover = pointer.map(|p| r.right_bottom().distance(p) < 9.0).unwrap_or(false);
            if sel || corner_hover {
                let q = r.right_bottom();
                for k in [4.0, 8.0] {
                    painter.line_segment([q + Vec2::new(-k, -2.0), q + Vec2::new(-2.0, -k)], Stroke::new(1.2, dc));
                }
                if corner_hover {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeNwSe);
                }
            }
            painter.text(Pos2::new(r.center().x, r.bottom() + 3.0), Align2::CENTER_TOP, &c.name, FontId::proportional(fs), text_col);
            // validation badge
            let mine: Vec<&Issue> = issues.iter().filter(|i| i.comp == Some(c.id)).collect();
            if !mine.is_empty() {
                let err = mine.iter().any(|i| i.error);
                let col = if err { Color32::from_rgb(235, 80, 70) } else { Color32::from_rgb(240, 170, 50) };
                let bc = Pos2::new(r.right() - 2.0, r.top() + 2.0);
                painter.circle_filled(bc, 8.0, col);
                painter.text(bc, Align2::CENTER_CENTER, "!", FontId::proportional(12.0), Color32::WHITE);
                if pointer.map(|p| p.distance(bc) < 10.0 || r.contains(p)).unwrap_or(false) && matches!(self.drag, Drag::None) {
                    let t = mine.iter().map(|i| format!("{} {}", if i.error { "✖" } else { "⚠" }, i.msg)).collect::<Vec<_>>().join("\n");
                    let galley = painter.layout(t, FontId::proportional(12.0), text_col, 360.0);
                    let tr = Rect::from_min_size(r.right_top() + Vec2::new(10.0, -4.0), galley.size() + Vec2::splat(8.0));
                    painter.rect_filled(tr, 4.0, if dark { Color32::from_rgb(70, 40, 40) } else { Color32::from_rgb(255, 235, 230) });
                    painter.galley(tr.min + Vec2::splat(4.0), galley, text_col);
                }
            }
        }
        // ports
        let connected: std::collections::HashSet<&PortRef> = project.connections.iter().flat_map(|c| [&c.a, &c.b]).collect();
        let mut hovered_port: Option<String> = None;
        for (pr, p, dom, owner, _) in &ports {
            let col = rgb(dom.color());
            let is_con = connected.contains(pr);
            if *owner {
                let r = Rect::from_center_size(*p, Vec2::splat(port_r * 1.8));
                painter.rect_filled(r, 1.0, if is_con { col } else { bg });
                painter.rect_stroke(r, 1.0, Stroke::new(1.5, col), StrokeKind::Inside);
            } else {
                painter.circle_filled(*p, port_r, if is_con { col } else { bg });
                painter.circle_stroke(*p, port_r, Stroke::new(1.5, col));
            }
            if let Some(pp) = pointer {
                if pp.distance(*p) < port_r + 4.0 {
                    let cname = project.comp(pr.comp).map(|c| c.name.clone()).unwrap_or_default();
                    hovered_port = Some(format!(
                        "{cname} : {}\n{} · {}",
                        pr.port,
                        dom.name(),
                        if *owner { "owner port (body / shaft / node set)" } else { "connector port" }
                    ));
                }
            }
        }
        for (i, n) in project.notes.iter().enumerate() {
            let s = self.to_screen(origin, Pos2::new(n.pos[0], n.pos[1]));
            let sel = self.selected == Some(Selection::Note(i));
            painter.text(s, Align2::LEFT_TOP, &n.text, FontId::proportional((13.0 * self.zoom).clamp(8.0, 20.0)), if sel { Color32::from_rgb(255, 210, 60) } else { text_col.gamma_multiply(0.75) });
        }
        if let Some(t) = hovered_port {
            if let Some(p) = pointer {
                let galley = painter.layout_no_wrap(t, FontId::proportional(12.0), text_col);
                let r = Rect::from_min_size(p + Vec2::new(14.0, 10.0), galley.size() + Vec2::splat(8.0));
                painter.rect_filled(r, 4.0, if dark { Color32::from_rgb(55, 58, 68) } else { Color32::from_rgb(255, 255, 230) });
                painter.galley(r.min + Vec2::splat(4.0), galley, text_col);
            }
        }
        if let Some(k) = dnd_hover {
            if let Some(p) = pointer.filter(|p| rect.contains(*p)) {
                let r = Rect::from_center_size(p, Vec2::new(BOX_W, BOX_H) * self.zoom);
                painter.rect_filled(r, 8.0, Color32::from_rgba_unmultiplied(120, 170, 255, 40));
                painter.rect_stroke(r, 8.0, Stroke::new(1.5, Color32::from_rgb(120, 170, 255)), StrokeKind::Inside);
                painter.text(r.center(), Align2::CENTER_CENTER, library::def(k).map(|d| d.icon).unwrap_or("?"), FontId::proportional(22.0 * self.zoom), Color32::from_rgb(120, 170, 255));
            }
        }
        let hint = if let Some(k) = self.placing {
            format!("Click on the map to place a {} (Esc to cancel)", library::def(k).map(|d| d.name).unwrap_or(k))
        } else if let Some(m) = &self.message {
            m.clone()
        } else if project.components.is_empty() {
            "Drag a component from the library on the left onto the map (or click it, then click here). Drag from a port to another port to connect.".into()
        } else {
            "drag: move / pan · port→port: connect · drag a port onto a side of its box: move it · drag a box corner: resize · drag a line: add a bend point · double-click a bend point: remove · right-click: menu · Del: delete · ⌘/ctrl+scroll: zoom".into()
        };
        let hc = if self.message.is_some() && self.placing.is_none() { Color32::from_rgb(235, 110, 90) } else { Color32::GRAY };
        painter.text(rect.left_bottom() + Vec2::new(10.0, -8.0), Align2::LEFT_BOTTOM, hint, FontId::proportional(12.0), hc);
        if self.placing.is_some() {
            if let Some(p) = pointer {
                if rect.contains(p) {
                    painter.rect_stroke(Rect::from_center_size(p, Vec2::new(BOX_W, BOX_H) * self.zoom), 8.0, Stroke::new(1.0, Color32::GRAY), StrokeKind::Inside);
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
                }
            }
        }
        changed
    }

    /// Texture of a component's user image (decoded once, refreshed when the image changes).
    fn texture(&mut self, ctx: &egui::Context, c: &omp::model::Component) -> Option<egui::TextureHandle> {
        let Some(data) = &c.image else {
            self.textures.remove(&c.id);
            return None;
        };
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        data.hash(&mut h);
        let key = h.finish();
        if let Some((k, t)) = self.textures.get(&c.id) {
            if *k == key {
                return t.clone();
            }
        }
        let tex = omp::model::base64_decode(data).and_then(|b| image::load_from_memory(&b).ok()).map(|img| {
            let img = img.thumbnail(256, 256).to_rgba8();
            let ci = egui::ColorImage::from_rgba_unmultiplied([img.width() as usize, img.height() as usize], img.as_raw());
            ctx.load_texture(format!("comp_img_{}", c.id), ci, egui::TextureOptions::LINEAR)
        });
        self.textures.insert(c.id, (key, tex.clone()));
        tex
    }

    pub fn delete_selected(&mut self, project: &mut Project) -> bool {
        match self.selected.take() {
            Some(Selection::Comp(id)) => {
                project.remove(id);
                true
            }
            Some(Selection::Conn(i)) if i < project.connections.len() => {
                project.connections.remove(i);
                true
            }
            Some(Selection::Note(i)) if i < project.notes.len() => {
                project.notes.remove(i);
                true
            }
            _ => false,
        }
    }
}
