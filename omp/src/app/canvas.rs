//! Model map: a 2D canvas on which components are placed and their interfaces wired together.
//! Connections are straight line segments through optional control points: drag anywhere
//! on a line to insert a control point and move it, double-click a control point to remove it.

use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};
use omp::library::{self, Domain, Side};
use omp::model::{InterfacePlace, InterfaceRef, Project};
use std::collections::HashMap;
use omp::validate::Issue;

pub const BOX_W: f32 = library::MAP_BOX[0];
pub const BOX_H: f32 = library::MAP_BOX[1];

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
    Wire(InterfaceRef, Pos2),
    /// control point `1` of connection `0`
    Ctrl(usize, usize),
    /// resizing a component box from its bottom-right corner
    Resize(u32),
    /// drawing a connection from a component (its interface is chosen on release)
    WireComp(u32, Pos2),
    /// selection rectangle (shift + drag on the background), from this screen point
    Band(Pos2),
}

/// Work that changes the level shown or the component lists under the geometry computed for the frame: done after
/// drawing, like deletions.
enum Action {
    /// group the components into a new subassembly
    Group(Vec<u32>),
    /// open the inside of an instance
    Enter(u32),
    /// replace an instance by its contents
    Explode(u32),
    /// store an instance's subassembly in the user library
    SaveLibrary(u32),
    /// store an instance's subassembly in a file
    SaveFile(u32),
}

/// A connection waiting for the user to choose its interfaces (several valid interface pairs).
#[derive(Clone, Debug)]
pub struct PendingConn {
    pub a: u32,
    pub b: u32,
    /// valid (interface of a, interface of b) pairs, best first
    pub pairs: Vec<(String, String)>,
    pub pa: String,
    pub pb: String,
    pub ends: Option<[InterfacePlace; 2]>,
    pub auto_sides: bool,
}

pub struct Canvas {
    pub pan: Vec2,
    pub zoom: f32,
    pub selected: Option<Selection>,
    /// the "Model info" side panel is wanted (shown while nothing is selected)
    pub show_info: bool,
    /// bend point last clicked, as (connection, point): Del removes only it while its connection is selected
    bend: Option<(usize, usize)>,
    pub placing: Option<&'static str>,
    drag: Drag,
    pub message: Option<String>,
    pub fit_request: bool,
    /// user images of components: (content hash, texture)
    textures: std::collections::HashMap<u32, (u64, Option<egui::TextureHandle>)>,
    /// "Edit connections" mode: click a component, then another one, to connect them
    pub edit_conn: bool,
    /// first component picked in edit-connections mode
    pub pick: Option<u32>,
    /// connection waiting for the interface choice (popup)
    pub pending: Option<PendingConn>,
    /// several components selected (shift + click, or shift + drag a rectangle): 2 or more, else empty
    pub multi: Vec<u32>,
    /// subassembly whose instance is placed by the next click on the map
    pub placing_sub: Option<String>,
    /// note shown in the hint line (what the last action did)
    pub info: Option<String>,
}

impl Default for Canvas {
    fn default() -> Self {
        Canvas {
            pan: Vec2::new(40.0, 40.0),
            zoom: 1.0,
            selected: None,
            show_info: true,
            bend: None,
            placing: None,
            drag: Drag::None,
            message: None,
            fit_request: true,
            textures: Default::default(),
            edit_conn: false,
            pick: None,
            pending: None,
            multi: vec![],
            placing_sub: None,
            info: None,
        }
    }
}

impl Canvas {
    /// Forgets what refers to ids and indices of the model state that was replaced (undo / redo): the
    /// drag in progress, the bend point, the first pick of the connect mode and the interface-choice popup.
    pub fn reset_transient(&mut self) {
        self.drag = Drag::None;
        self.bend = None;
        self.pick = None;
        self.pending = None;
        self.multi.clear();
    }

    /// The level shown changed (a subassembly was entered or left): nothing selected, view fitted.
    pub fn after_level_change(&mut self) {
        self.selected = None;
        self.multi.clear();
        self.fit_request = true;
        self.reset_transient();
        self.show_info = true;
    }

    /// Opens the inside of the instance `id`. Do not call while the map of the frame is being drawn (use the context
    /// menu / double click of the canvas, which defer it).
    pub fn enter_instance(&mut self, project: &mut Project, id: u32) -> bool {
        match omp::subassembly::enter(project, id) {
            Ok(_) => {
                self.after_level_change();
                true
            }
            Err(e) => {
                self.message = Some(e);
                false
            }
        }
    }

    /// Closes open subassemblies until `depth` levels are open.
    pub fn leave_to(&mut self, project: &mut Project, depth: usize) -> bool {
        if project.nav.len() <= depth {
            return false;
        }
        omp::subassembly::exit_to(project, depth);
        self.after_level_change();
        true
    }

    /// Groups the components `ids` into a subassembly. Returns true when the model changed.
    pub fn group(&mut self, project: &mut Project, ids: &[u32]) -> bool {
        match omp::subassembly::group(project, ids, None) {
            Ok(g) => {
                self.multi.clear();
                self.selected = Some(Selection::Comp(g.instance));
                self.message = None;
                self.info = Some(format!(
                    "created subassembly '{}' with {} port(s) from {} components; double-click it to edit the inside{}",
                    g.def,
                    g.ports.len(),
                    ids.len(),
                    g.notes.iter().map(|n| format!(" · {n}")).collect::<String>()
                ));
                true
            }
            Err(e) => {
                self.message = Some(e);
                false
            }
        }
    }

    fn apply_action(&mut self, project: &mut Project, a: Action) -> bool {
        match a {
            Action::Group(ids) => self.group(project, &ids),
            Action::Enter(id) => self.enter_instance(project, id),
            Action::Explode(id) => match omp::subassembly::explode(project, id) {
                Ok(ids) => {
                    self.multi = if ids.len() >= 2 { ids.clone() } else { vec![] };
                    self.selected = if ids.len() == 1 { Some(Selection::Comp(ids[0])) } else { None };
                    self.info = Some(format!("ungrouped into {} components", ids.len()));
                    true
                }
                Err(e) => {
                    self.message = Some(e);
                    false
                }
            },
            Action::SaveLibrary(id) => {
                let def = project.comp(id).and_then(|c| c.sub.as_ref()).map(|s| s.def.clone());
                match def.map(|d| omp::subassembly::save_to_user_library(project, &d)) {
                    Some(Ok(path)) => self.info = Some(format!("saved to the subassembly library: {}", path.display())),
                    Some(Err(e)) => self.message = Some(e),
                    None => {}
                }
                false
            }
            Action::SaveFile(id) => {
                let def = project.comp(id).and_then(|c| c.sub.as_ref()).map(|s| s.def.clone());
                if let Some(d) = def
                    && let Some(path) = rfd::FileDialog::new().add_filter("Subassembly", &["json"]).set_file_name(format!("{}.{}", d.replace(' ', "_"), omp::subassembly::FILE_EXT)).save_file()
                {
                    match omp::subassembly::save_def(project, &d, &path) {
                        Ok(()) => self.info = Some(format!("saved {}", path.display())),
                        Err(e) => self.message = Some(e),
                    }
                }
                false
            }
        }
    }
}

fn rgb(c: [u8; 3]) -> Color32 {
    Color32::from_rgb(c[0], c[1], c[2])
}

/// Interface positions (canvas units) of a component placed at `pos` (box center). Interfaces keep their
/// default side unless moved by the user; the interfaces of each side are spread evenly along it
/// (one interface sits in the middle).
pub fn interface_positions(c: &omp::model::Component) -> Vec<(String, Pos2, Domain, bool, Vec2)> {
    library::interface_points(c).into_iter().map(|(p, pt, d)| (p.name, Pos2::new(pt[0], pt[1]), p.domain, p.owner, Vec2::new(d[0], d[1]))).collect()
}

/// Adds the connection with its line attachment.
fn finish_connection(project: &mut Project, a: u32, pa: &str, b: u32, pb: &str, ends: Option<[InterfacePlace; 2]>, auto_sides: bool) -> bool {
    if !project.connect((a, pa), (b, pb)) {
        return false;
    }
    if let Some(c) = project.connections.last_mut() {
        c.ends = ends;
        c.auto_sides = auto_sides;
    }
    true
}

fn seg_dist(p: Pos2, a: Pos2, b: Pos2) -> (f32, f32) {
    let ab = b - a;
    let l2 = ab.length_sq();
    let t = if l2 > 0.0 { ((p - a).dot(ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
    ((a + ab * t).distance(p), t)
}

/// Signal links of the PID controllers, as (from, to) component ids: measured component -> controller and
/// controller -> driven component. The names are read like `control.rs` does: 'Component | channel' /
/// 'Component | attribute', the part before the first '|' trimmed and compared with the component names.
/// Names that do not resolve (or point at the controller itself) give no link.
pub fn signal_links(project: &Project) -> Vec<(u32, u32)> {
    let mut out = vec![];
    for c in project.components.iter().filter(|c| c.kind == "ctl_pid") {
        for (key, into) in [("meas", true), ("target", false)] {
            let Some(omp::model::Value::Text(s)) = c.params.get(key) else { continue };
            let Some((name, _)) = s.split_once('|') else { continue };
            let name = name.trim();
            let Some(other) = project.components.iter().find(|x| x.name == name && x.id != c.id) else { continue };
            out.push(if into { (other.id, c.id) } else { (c.id, other.id) });
        }
    }
    out
}

/// Where the line from the center of `r` towards `to` leaves the box `r`.
fn rect_exit(r: Rect, to: Pos2) -> Pos2 {
    let d = to - r.center();
    let tx = if d.x.abs() > 1e-6 { r.width() * 0.5 / d.x.abs() } else { f32::INFINITY };
    let ty = if d.y.abs() > 1e-6 { r.height() * 0.5 / d.y.abs() } else { f32::INFINITY };
    let t = tx.min(ty);
    if t.is_finite() { r.center() + d * t } else { r.center() }
}

/// Thin dashed arrow from box `a` to box `b` (signal link: not a physical connection).
fn paint_signal_link(painter: &egui::Painter, a: Rect, b: Rect, col: Color32, zoom: f32) {
    let (ca, cb) = (a.center(), b.center());
    let dir = (cb - ca).normalized();
    if !dir.x.is_finite() || !dir.y.is_finite() {
        return;
    }
    // shifted to the right of the travel direction: the two links of a controller whose measured and driven
    // component are the same one then run side by side
    let off = Vec2::new(-dir.y, dir.x) * 3.0 * zoom.sqrt();
    let p0 = rect_exit(a, cb) + off;
    let p1 = rect_exit(b, ca) + off;
    let len = p0.distance(p1);
    if len < 8.0 || (p1 - p0).dot(dir) <= 0.0 {
        return;
    }
    let stroke = Stroke::new(1.2, col);
    let (dash, gap) = (6.0, 4.0);
    let mut s = 0.0;
    while s < len {
        let e = (s + dash).min(len);
        painter.line_segment([p0 + dir * s, p0 + dir * e], stroke);
        s += dash + gap;
    }
    let head = (7.0 * zoom.sqrt()).clamp(5.0, 10.0);
    let n = Vec2::new(-dir.y, dir.x);
    for sg in [-1.0_f32, 1.0] {
        painter.line_segment([p1, p1 - dir * head + n * (head * 0.45 * sg)], stroke);
    }
}

/// Box of a component on the map (canvas units).
pub fn comp_rect(c: &omp::model::Component) -> Rect {
    Rect::from_center_size(Pos2::new(c.pos[0], c.pos[1]), comp_size(c))
}

/// Point at `order` (0..1) along `side` of a box.
pub fn side_point(r: Rect, side: Side, order: f32) -> Pos2 {
    match side {
        Side::Left => Pos2::new(r.left(), r.top() + order * r.height()),
        Side::Right => Pos2::new(r.right(), r.top() + order * r.height()),
        Side::Top => Pos2::new(r.left() + order * r.width(), r.top()),
        Side::Bottom => Pos2::new(r.left() + order * r.width(), r.bottom()),
    }
}

/// Side of a box nearest to `p`, with the position of `p` along it.
pub fn nearest_side(r: Rect, p: Pos2) -> InterfacePlace {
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
    InterfacePlace { side, order: order.clamp(0.08, 0.92) }
}

/// Sides of two boxes that face each other (the shortest line between them).
pub fn facing_sides(a: Rect, b: Rect) -> (Side, Side) {
    let d = b.center() - a.center();
    // horizontal unless the boxes are clearly stacked vertically
    if d.x.abs() / (a.width() + b.width()) >= d.y.abs() / (a.height() + b.height()) {
        if d.x >= 0.0 { (Side::Right, Side::Left) } else { (Side::Left, Side::Right) }
    } else if d.y >= 0.0 {
        (Side::Bottom, Side::Top)
    } else {
        (Side::Top, Side::Bottom)
    }
}

/// Canvas points where each connection leaves its two boxes: at the interfaces, at the stored side
/// anchors, or (auto sides) on the facing sides, spread evenly when several lines share a side.
pub fn conn_points(project: &Project) -> Vec<Option<(Pos2, Pos2)>> {
    let rects: HashMap<u32, Rect> = project.components.iter().map(|c| (c.id, comp_rect(c))).collect();
    let mut interface_pos: HashMap<(u32, &str), Pos2> = HashMap::new();
    let interfaces: Vec<(u32, Vec<(String, Pos2, Domain, bool, Vec2)>)> = project.components.iter().map(|c| (c.id, interface_positions(c))).collect();
    for (id, ps) in &interfaces {
        for (n, p, ..) in ps {
            interface_pos.insert((*id, n.as_str()), *p);
        }
    }
    let mut out: Vec<Option<(Pos2, Pos2)>> = vec![None; project.connections.len()];
    // auto-side ends: (comp, side) → [(connection, end, sort key)]
    let mut groups: HashMap<(u32, u8), Vec<(usize, usize, f32)>> = HashMap::new();
    let mut sides: Vec<Option<(Side, Side)>> = vec![None; project.connections.len()];
    for (i, c) in project.connections.iter().enumerate() {
        let (Some(ra), Some(rb)) = (rects.get(&c.a.comp), rects.get(&c.b.comp)) else { continue };
        let (Some(pa), Some(pb)) = (interface_pos.get(&(c.a.comp, c.a.interface.as_str())), interface_pos.get(&(c.b.comp, c.b.interface.as_str()))) else { continue };
        if c.auto_sides {
            // with bend points, each end faces its nearest bend point
            let ta = c.pts.first().map(|p| Rect::from_center_size(Pos2::new(p[0], p[1]), Vec2::ZERO)).unwrap_or(*rb);
            let tb = c.pts.last().map(|p| Rect::from_center_size(Pos2::new(p[0], p[1]), Vec2::ZERO)).unwrap_or(*ra);
            let sa = facing_sides(*ra, ta).0;
            let sb = facing_sides(*rb, tb).0;
            sides[i] = Some((sa, sb));
            let key = |side: Side, other: Pos2| if matches!(side, Side::Left | Side::Right) { other.y } else { other.x };
            groups.entry((c.a.comp, sa as u8)).or_default().push((i, 0, key(sa, ta.center())));
            groups.entry((c.b.comp, sb as u8)).or_default().push((i, 1, key(sb, tb.center())));
            out[i] = Some((ra.center(), rb.center()));
        } else if let Some([ea, eb]) = c.ends {
            out[i] = Some((side_point(*ra, ea.side, ea.order), side_point(*rb, eb.side, eb.order)));
        } else {
            out[i] = Some((*pa, *pb));
        }
    }
    for ((comp, _), mut v) in groups {
        v.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
        let n = v.len();
        let r = rects[&comp];
        for (k, (i, end, _)) in v.into_iter().enumerate() {
            let Some((sa, sb)) = sides[i] else { continue };
            let side = if end == 0 { sa } else { sb };
            let pt = side_point(r, side, (k as f32 + 1.0) / (n as f32 + 1.0));
            if let Some(o) = out[i].as_mut() {
                if end == 0 {
                    o.0 = pt;
                } else {
                    o.1 = pt;
                }
            }
        }
    }
    out
}

/// Side and position of an interface on its box.
fn interface_place(c: &omp::model::Component, interface: &str) -> Option<InterfacePlace> {
    let (_, p, ..) = interface_positions(c).into_iter().find(|x| x.0 == interface)?;
    Some(nearest_side(comp_rect(c), p))
}

impl Canvas {
    /// Connects `a` and `b` (optionally with fixed interfaces): directly when the interface pair is
    /// obvious, else through the interface-choice popup. Returns true if the project changed.
    pub fn request_connection(&mut self, project: &mut Project, a: u32, pa: Option<&str>, b: u32, pb: Option<&str>, ends: Option<[InterfacePlace; 2]>, auto_sides: bool) -> bool {
        let names = |id: u32| project.comp(id).map(|c| c.name.clone()).unwrap_or_default();
        let pairs = omp::validate::interface_pairs(project, a, pa, b, pb);
        if pairs.is_empty() {
            // explain with the reason of the most likely pair
            let why = match (pa, pb) {
                (Some(x), Some(y)) => omp::validate::check_connection(project, &InterfaceRef { comp: a, interface: x.into() }, &InterfaceRef { comp: b, interface: y.into() }).err(),
                _ => None,
            };
            self.message = Some(match why {
                Some(e) => format!("connection refused: {e}"),
                None => format!("connection refused: no compatible interfaces between {} and {} (or they are already connected)", names(a), names(b)),
            });
            return false;
        }
        if let Some((x, y)) = omp::validate::obvious_pair(project, a, pa, b, pb) {
            self.message = None;
            return finish_connection(project, a, &x, b, &y, ends, auto_sides);
        }
        let (x, y) = pairs[0].clone();
        self.pending = Some(PendingConn { a, b, pairs, pa: x, pb: y, ends, auto_sides });
        self.message = None;
        false
    }

    /// Interface-choice popup of a pending connection. Returns true if the project changed.
    fn pending_window(&mut self, ctx: &egui::Context, project: &mut Project) -> bool {
        let Some(pc) = self.pending.as_mut() else { return false };
        let name = |id: u32| project.comp(id).map(|c| c.name.clone()).unwrap_or_default();
        let (na, nb) = (name(pc.a), name(pc.b));
        let mut done: Option<bool> = None;
        egui::Window::new("Choose the interfaces to connect").collapsible(false).resizable(false).anchor(Align2::CENTER_CENTER, Vec2::ZERO).show(ctx, |ui| {
            ui.label(format!("Several interfaces of {na} and {nb} can be connected. Choose the pair:"));
            ui.add_space(4.0);
            let mut a_interfaces: Vec<String> = vec![];
            for (x, _) in &pc.pairs {
                if !a_interfaces.contains(x) {
                    a_interfaces.push(x.clone());
                }
            }
            egui::Grid::new("pending_interfaces").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                ui.label(format!("{na} interface"));
                egui::ComboBox::from_id_salt("pa").selected_text(pc.pa.clone()).show_ui(ui, |ui| {
                    for x in &a_interfaces {
                        ui.selectable_value(&mut pc.pa, x.clone(), x);
                    }
                });
                ui.end_row();
                let b_interfaces: Vec<String> = pc.pairs.iter().filter(|(x, _)| *x == pc.pa).map(|(_, y)| y.clone()).collect();
                if !b_interfaces.contains(&pc.pb) {
                    pc.pb = b_interfaces.first().cloned().unwrap_or_default();
                }
                ui.label(format!("{nb} interface"));
                egui::ComboBox::from_id_salt("pb").selected_text(pc.pb.clone()).show_ui(ui, |ui| {
                    for y in &b_interfaces {
                        ui.selectable_value(&mut pc.pb, y.clone(), y);
                    }
                });
                ui.end_row();
            });
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if ui.button("Connect").clicked() || ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                    done = Some(true);
                }
                if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    done = Some(false);
                }
            });
        });
        match done {
            Some(true) => {
                let pc = self.pending.take().unwrap();
                finish_connection(project, pc.a, &pc.pa, pc.b, &pc.pb, pc.ends, pc.auto_sides)
            }
            Some(false) => {
                self.pending = None;
                false
            }
            None => false,
        }
    }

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
            let w = (n.text.chars().count() as f32 * 6.4).min(omp::demos::layout::NOTE_WRAP);
            hi = hi.max(Pos2::new(n.pos[0] + w, n.pos[1] + omp::demos::layout::note_lines(&n.text) as f32 * 16.0));
        }
        for c in &project.connections {
            for p in &c.pts {
                lo = lo.min(Pos2::new(p[0], p[1]));
                hi = hi.max(Pos2::new(p[0], p[1]));
            }
        }
        // margin: a line bend or a note at the edge of the content keeps clear of the panel border
        let (lo, hi) = (lo - Vec2::splat(24.0), hi + Vec2::splat(24.0));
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
        let shift = ui.input(|i| i.modifiers.shift);
        let mut action: Option<Action> = None;

        // interface screen positions
        let mut interfaces: Vec<(InterfaceRef, Pos2, Domain, bool, Vec2)> = vec![];
        for c in &project.components {
            for (name, p, d, owner, dir) in interface_positions(c) {
                interfaces.push((InterfaceRef { comp: c.id, interface: name }, self.to_screen(origin, p), d, owner, dir));
            }
        }
        let interface_r = (6.0 * self.zoom).clamp(4.5, 9.0);
        // generous pick radius: starting a connection should not need pixel precision
        let interface_hit = (interface_r + 7.0).max(12.0);
        let hit_interface = |p: Pos2| -> Option<usize> {
            interfaces.iter().enumerate().filter(|(_, x)| x.1.distance(p) < interface_hit).min_by(|a, b| a.1.1.distance(p).partial_cmp(&b.1.1.distance(p)).unwrap()).map(|(i, _)| i)
        };
        let comp_rects: Vec<(u32, Rect)> = project
            .components
            .iter()
            .map(|c| (c.id, Rect::from_center_size(self.to_screen(origin, Pos2::new(c.pos[0], c.pos[1])), comp_size(c) * self.zoom)))
            .collect();
        let hit_comp = |p: Pos2| -> Option<u32> { comp_rects.iter().rev().find(|(_, r)| r.contains(p)).map(|(id, _)| *id) };
        // the border band of a box: dragging from it starts a connection (any side)
        let hit_edge = |p: Pos2| -> Option<u32> {
            comp_rects.iter().rev().find(|(_, r)| r.expand(6.0).contains(p) && !r.shrink(7.0).contains(p)).map(|(id, _)| *id)
        };
        // bottom-right corner handle of a box
        let hit_corner = |p: Pos2| -> Option<u32> { comp_rects.iter().rev().find(|(_, r)| r.right_bottom().distance(p) < 9.0).map(|(id, _)| *id) };
        let find_interface = |r: &InterfaceRef| interfaces.iter().find(|x| &x.0 == r);
        // connection polylines (screen)
        let ends = conn_points(project);
        let paths: Vec<Option<(Vec<Pos2>, Domain)>> = project
            .connections
            .iter()
            .zip(&ends)
            .map(|(c, e)| {
                let a = find_interface(&c.a)?;
                find_interface(&c.b)?;
                let (pa, pb) = (*e)?;
                let mut v = vec![self.to_screen(origin, pa)];
                v.extend(c.pts.iter().map(|p| self.to_screen(origin, Pos2::new(p[0], p[1]))));
                v.push(self.to_screen(origin, pb));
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
        // notes wrap at a fixed width of the map (the example layouts reserve room for the wrapped text)
        let note_font = FontId::proportional((13.0 * self.zoom).clamp(8.0, 20.0));
        let note_wrap = omp::demos::layout::NOTE_WRAP * self.zoom;
        let note_rects: Vec<Rect> = project
            .notes
            .iter()
            .map(|n| {
                let sz = painter.layout(n.text.clone(), note_font.clone(), text_col, note_wrap).size();
                Rect::from_min_size(self.to_screen(origin, Pos2::new(n.pos[0], n.pos[1])), sz.max(Vec2::new(18.0, 18.0)))
            })
            .collect();
        let hit_note = |p: Pos2| -> Option<usize> { note_rects.iter().position(|r| r.contains(p)) };

        // ---------------------------------------------------------------- interaction
        if resp.drag_started_by(egui::PointerButton::Primary)
            && let Some(p) = resp.interact_pointer_pos() {
                self.bend = None;
                if let Some(i) = hit_interface(p) {
                    self.drag = Drag::Wire(interfaces[i].0.clone(), interfaces[i].1);
                } else if let Some(id) = hit_corner(p).filter(|_| !self.edit_conn) {
                    self.selected = Some(Selection::Comp(id));
                    self.drag = Drag::Resize(id);
                } else if let Some(id) = hit_comp(p).filter(|_| self.edit_conn).or_else(|| hit_edge(p)) {
                    // edit-connections mode: drag from anywhere on a box; otherwise from its border
                    self.drag = Drag::WireComp(id, p);
                } else if let Some((ci, k)) = hit_ctrl(p) {
                    self.selected = Some(Selection::Conn(ci));
                    self.bend = Some((ci, k));
                    self.drag = Drag::Ctrl(ci, k);
                } else if let Some(id) = hit_comp(p) {
                    self.selected = Some(Selection::Comp(id));
                    if !self.multi.contains(&id) {
                        self.multi.clear();
                    }
                    self.drag = Drag::Move(id);
                } else if let Some((ci, seg, _)) = hit_conn(p) {
                    // grabbing a line inserts a control point there
                    let cp = self.to_canvas(origin, p);
                    project.connections[ci].pts.insert(seg, [cp.x, cp.y]);
                    self.selected = Some(Selection::Conn(ci));
                    self.bend = Some((ci, seg));
                    self.drag = Drag::Ctrl(ci, seg);
                    changed = true;
                } else if let Some(i) = hit_note(p) {
                    self.selected = Some(Selection::Note(i));
                    self.drag = Drag::MoveNote(i);
                } else if shift {
                    self.drag = Drag::Band(p);
                } else {
                    self.drag = Drag::Pan;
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
                    // a component of the multiple selection takes the others along
                    let ids: Vec<u32> = if self.multi.contains(id) { self.multi.clone() } else { vec![*id] };
                    for i in ids {
                        if let Some(c) = project.comp_mut(i) {
                            c.pos[0] += d.x / self.zoom;
                            c.pos[1] += d.y / self.zoom;
                            changed = true;
                        }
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
            let start_drag = std::mem::replace(&mut self.drag, Drag::None);
            match &start_drag {
                Drag::Wire(_, _) | Drag::WireComp(_, _) if pointer.is_some() => {
                    let p = pointer.unwrap();
                    let (from_comp, from_interface, start) = match &start_drag {
                        Drag::Wire(f, s0) => (f.comp, Some(f.interface.clone()), *s0),
                        Drag::WireComp(c, s0) => (*c, None, *s0),
                        _ => unreachable!(),
                    };
                    let own = comp_rects.iter().find(|(id, _)| *id == from_comp).map(|x| x.1);
                    // releasing on another interface of the same box also moves the interface (reordering)
                    let on_interface = hit_interface(p).filter(|i| interfaces[*i].0.comp != from_comp);
                    let target = hit_comp(p).filter(|id| *id != from_comp);
                    if let (Some(interface), None, None, Some(r)) = (&from_interface, on_interface, target, own.filter(|r| r.expand(18.0 * self.zoom).contains(p))) {
                        // released on (or next to) its own box: move the interface to the nearest side
                        let pl = nearest_side(r, p);
                        if let Some(c) = project.comp_mut(from_comp) {
                            c.interface_places.insert(interface.clone(), InterfacePlace { side: pl.side, order: pl.order });
                            changed = true;
                        }
                        self.message = None;
                    } else if let Some(i) = on_interface {
                        // dropped on an interface: that interface is the other end
                        let to = interfaces[i].0.clone();
                        let ends = if from_interface.is_some() || self.edit_conn {
                            None
                        } else {
                            let ra = own.unwrap();
                            let a_place = nearest_side(Rect::from_min_max(self.to_canvas(origin, ra.min), self.to_canvas(origin, ra.max)), self.to_canvas(origin, start));
                            project.comp(to.comp).and_then(|c| interface_place(c, &to.interface)).map(|b_place| [a_place, b_place])
                        };
                        changed |= self.request_connection(project, from_comp, from_interface.as_deref(), to.comp, Some(&to.interface), ends, self.edit_conn);
                    } else if let Some(b) = target {
                        // dropped anywhere on another box: the line attaches where it was drawn
                        let crect = |id: u32| project.comp(id).map(comp_rect);
                        let ends = match (crect(from_comp), crect(b)) {
                            (Some(ra), Some(rb)) if !self.edit_conn => {
                                let a_place = match &from_interface {
                                    Some(interface) => project.comp(from_comp).and_then(|c| interface_place(c, interface)).unwrap_or(nearest_side(ra, self.to_canvas(origin, start))),
                                    None => nearest_side(ra, self.to_canvas(origin, start)),
                                };
                                Some([a_place, nearest_side(rb, self.to_canvas(origin, p))])
                            }
                            _ => None,
                        };
                        changed |= self.request_connection(project, from_comp, from_interface.as_deref(), b, None, ends, self.edit_conn);
                    }
                }
                Drag::Band(s0) => {
                    if let Some(p) = pointer {
                        let band = Rect::from_two_pos(*s0, p);
                        let ids: Vec<u32> = comp_rects.iter().filter(|(_, r)| band.intersects(*r)).map(|(id, _)| *id).collect();
                        match ids.len() {
                            0 => {
                                self.multi.clear();
                                self.selected = None;
                            }
                            1 => {
                                self.multi.clear();
                                self.selected = Some(Selection::Comp(ids[0]));
                            }
                            _ => {
                                self.multi = ids;
                                self.selected = None;
                                self.show_info = true;
                            }
                        }
                    }
                }
                _ => {}
            }
            self.drag = start_drag;
            match self.drag {
                Drag::Move(id) => {
                    let ids: Vec<u32> = if self.multi.contains(&id) { self.multi.clone() } else { vec![id] };
                    for i in ids {
                        if let Some(c) = project.comp_mut(i) {
                            c.pos[0] = (c.pos[0] / 10.0).round() * 10.0;
                            c.pos[1] = (c.pos[1] / 10.0).round() * 10.0;
                        }
                    }
                }
                Drag::Resize(id) => {
                    if let Some(c) = project.comp_mut(id)
                        && let Some(z) = c.size.as_mut() {
                            z[0] = (z[0] / 4.0).round() * 4.0;
                            z[1] = (z[1] / 4.0).round() * 4.0;
                        }
                }
                Drag::Ctrl(ci, k) => {
                    // snap, and drop control points that ended up on the straight line
                    if let Some(c) = project.connections.get_mut(ci)
                        && let Some(p) = c.pts.get_mut(k) {
                            p[0] = (p[0] / 5.0).round() * 5.0;
                            p[1] = (p[1] / 5.0).round() * 5.0;
                        }
                }
                _ => {}
            }
            self.drag = Drag::None;
        }
        if resp.double_clicked()
            && let Some(p) = resp.interact_pointer_pos() {
                if let Some((ci, k)) = hit_ctrl(p) {
                    project.connections[ci].pts.remove(k);
                    changed = true;
                } else if let Some(id) = hit_comp(p).filter(|id| project.comp(*id).is_some_and(|c| c.sub.is_some())) {
                    // double-click on a subassembly block: open its inside
                    action = Some(Action::Enter(id));
                }
            }
        // components dragged from the library
        if let Some(kind) = resp.dnd_release_payload::<&'static str>()
            && let Some(p) = pointer.filter(|p| rect.contains(*p)) {
                let cp = self.to_canvas(origin, p);
                let id = project.add(*kind, [(cp.x / 10.0).round() * 10.0, (cp.y / 10.0).round() * 10.0]);
                self.selected = Some(Selection::Comp(id));
                self.placing = None;
                changed = true;
            }
        let dnd_hover = resp.dnd_hover_payload::<&'static str>().map(|k| *k);
        if (resp.clicked() || resp.secondary_clicked())
            && let Some(p) = resp.interact_pointer_pos() {
                self.bend = None;
                if resp.clicked() {
                    self.info = None;
                }
                if let Some(def) = self.placing_sub.take().filter(|_| resp.clicked()) {
                    // an instance of a subassembly
                    let cp = self.to_canvas(origin, p);
                    match omp::subassembly::add_instance(project, &def, [(cp.x / 10.0).round() * 10.0, (cp.y / 10.0).round() * 10.0], None) {
                        Ok(id) => {
                            self.selected = Some(Selection::Comp(id));
                            self.message = None;
                            changed = true;
                        }
                        Err(e) => self.message = Some(e),
                    }
                } else if let Some(kind) = self.placing.take().filter(|_| resp.clicked()) {
                    let cp = self.to_canvas(origin, p);
                    let id = project.add(kind, [(cp.x / 10.0).round() * 10.0, (cp.y / 10.0).round() * 10.0]);
                    self.selected = Some(Selection::Comp(id));
                    changed = true;
                } else if let Some(id) = hit_comp(p).filter(|_| self.edit_conn && resp.clicked()) {
                    // edit-connections mode: first click picks, second click connects
                    match self.pick {
                        Some(a) if a != id => {
                            changed |= self.request_connection(project, a, None, id, None, None, true);
                            self.pick = None;
                            self.selected = Some(Selection::Comp(id));
                        }
                        Some(_) => self.pick = None,
                        None => {
                            self.pick = Some(id);
                            self.selected = Some(Selection::Comp(id));
                        }
                    }
                } else if let Some(id) = hit_comp(p) {
                    if shift && resp.clicked() {
                        // shift + click: add the component to (or take it from) the multiple selection
                        if self.multi.is_empty()
                            && let Some(Selection::Comp(first)) = self.selected {
                                self.multi.push(first);
                            }
                        match self.multi.iter().position(|x| *x == id) {
                            Some(k) => {
                                self.multi.remove(k);
                            }
                            None => self.multi.push(id),
                        }
                        match self.multi.len() {
                            0 => self.selected = None,
                            1 => {
                                self.selected = Some(Selection::Comp(self.multi[0]));
                                self.multi.clear();
                            }
                            _ => {
                                self.selected = None;
                                self.show_info = true;
                            }
                        }
                    } else {
                        // right-click inside a multiple selection keeps it (its menu groups the components)
                        if !(resp.secondary_clicked() && self.multi.contains(&id)) {
                            self.multi.clear();
                        }
                        self.selected = Some(Selection::Comp(id));
                    }
                } else if let Some(i) = hit_note(p) {
                    self.selected = Some(Selection::Note(i));
                } else if let Some((ci, k)) = hit_ctrl(p) {
                    self.selected = Some(Selection::Conn(ci));
                    // a double-click has just removed the point under the pointer
                    self.bend = Some((ci, k)).filter(|_| !resp.double_clicked());
                } else if let Some((i, _, _)) = hit_conn(p) {
                    self.selected = Some(Selection::Conn(i));
                } else if resp.clicked() {
                    self.selected = None;
                    self.multi.clear();
                    self.show_info = false;
                    self.pick = None;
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
            if ui.input(|i| i.key_pressed(egui::Key::Escape)) && self.pending.is_none() {
                if self.pick.is_some() {
                    self.pick = None;
                } else if self.edit_conn {
                    self.edit_conn = false;
                } else {
                    self.placing = None;
                    self.placing_sub = None;
                    self.selected = None;
                    self.multi.clear();
                }
            }
        }
        let del = ui.input(|i| i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace)) && !ui.ctx().egui_wants_keyboard_input();
        // removals shift the connection indices used by the geometry above: applied after drawing
        let mut delete_bend = None;
        let mut delete = false;
        let mut disconnect = None;
        if del && resp.hovered() {
            delete_bend = self.selected_bend(project);
            delete = delete_bend.is_none();
        }
        resp.context_menu(|ui| match self.selected.clone() {
            Some(Selection::Comp(id)) => {
                if self.multi.len() >= 2 && self.multi.contains(&id) {
                    if ui.button(format!("Create subassembly from the {} selected components", self.multi.len())).on_hover_text("Group them into one block; the connections that leave the group become its ports").clicked() {
                        action = Some(Action::Group(self.multi.clone()));
                        ui.close();
                    }
                    ui.separator();
                }
                if project.comp(id).is_some_and(|c| c.sub.is_some()) {
                    if ui.button("Enter subassembly").on_hover_text("Edit the inside (double-click the block)").clicked() {
                        action = Some(Action::Enter(id));
                        ui.close();
                    }
                    if ui.button("Explode (ungroup)").on_hover_text("Replace the block by its components").clicked() {
                        action = Some(Action::Explode(id));
                        ui.close();
                    }
                    if ui.button("Save to the library").on_hover_text("Store this subassembly in your library to insert it into other models").clicked() {
                        action = Some(Action::SaveLibrary(id));
                        ui.close();
                    }
                    if ui.button("Save to a file…").clicked() {
                        action = Some(Action::SaveFile(id));
                        ui.close();
                    }
                    ui.separator();
                }
                if ui.button("Duplicate").clicked() {
                    if let Some(c) = project.comp(id).cloned() {
                        let nid = project.add(&c.kind, [c.pos[0] + 30.0, c.pos[1] + 30.0]);
                        if let Some(n) = project.comp_mut(nid) {
                            n.params = c.params.clone();
                            n.fe = c.fe.clone();
                            if c.sub.is_some() {
                                n.sub = c.sub.clone();
                                n.size = c.size;
                            }
                        }
                        self.selected = Some(Selection::Comp(nid));
                        changed = true;
                    }
                    ui.close();
                }
                if project.comp(id).map(|c| !c.interface_places.is_empty()).unwrap_or(false) && ui.button("Reset interface positions").clicked() {
                    if let Some(c) = project.comp_mut(id) {
                        c.interface_places.clear();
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
                if ui.button("Disconnect all interfaces").clicked() {
                    disconnect = Some(id);
                    ui.close();
                }
                if ui.button("Delete").clicked() {
                    delete = true;
                    ui.close();
                }
            }
            Some(Selection::Conn(i)) => {
                if let Some(b) = self.selected_bend(project)
                    && ui.button("Delete bend point").clicked() {
                        delete_bend = Some(b);
                        ui.close();
                    }
                if ui.button("Straighten (remove control points)").clicked() {
                    if let Some(c) = project.connections.get_mut(i) {
                        c.pts.clear();
                        changed = true;
                    }
                    ui.close();
                }
                if ui.button("Delete connection").clicked() {
                    delete = true;
                    ui.close();
                }
            }
            Some(Selection::Note(_)) => {
                if ui.button("Delete").clicked() {
                    delete = true;
                    ui.close();
                }
            }
            None => {
                if self.multi.len() >= 2 && ui.button(format!("Create subassembly from the {} selected components", self.multi.len())).clicked() {
                    action = Some(Action::Group(self.multi.clone()));
                    ui.close();
                }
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
        // ends of side-attached lines, painted over the boxes so they stay visible:
        // (point, direction into the line, color, interface label)
        let mut end_marks: Vec<(Pos2, Vec2, Pos2, Color32, Option<String>)> = vec![];
        let hover_conn = pointer.and_then(|p| if hit_interface(p).is_none() && hit_comp(p).is_none() { hit_conn(p).map(|x| x.0) } else { None });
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
            // lines attached to a box side (not at the interface): dot + interface name on multi-interface boxes
            let conn = &project.connections[i];
            if conn.auto_sides || conn.ends.is_some() {
                for (end, r, q) in [(0usize, &conn.a, pts[1]), (1, &conn.b, pts[pts.len() - 2])] {
                    let at = if end == 0 { pts[0] } else { pts[pts.len() - 1] };
                    let multi = project.comp(r.comp).map(|c| library::interfaces_of(c).len() > 1).unwrap_or(false);
                    let center = comp_rects.iter().find(|x| x.0 == r.comp).map(|x| x.1.center()).unwrap_or(at);
                    end_marks.push((at, (q - at).normalized(), center, col, if multi && self.zoom > 0.55 { Some(r.interface.clone()) } else { None }));
                }
            }
            if sel || hover_conn == Some(i) {
                let bend = self.selected_bend(project);
                for (k, p) in pts[1..pts.len() - 1].iter().enumerate() {
                    let picked = bend == Some((i, k));
                    let r = Rect::from_center_size(*p, Vec2::splat(if picked { 10.0 } else { 7.0 }));
                    painter.rect_filled(r, 1.0, if picked { Color32::WHITE } else { col });
                    painter.rect_stroke(r, 1.0, Stroke::new(if picked { 2.0 } else { 1.0 }, if picked { text_col } else { bg }), StrokeKind::Inside);
                }
            }
        }
        // signal links of PID controllers (no interfaces: the measured channel and the driven input are named in the
        // attributes): thin dashed arrows plant -> controller and controller -> plant, under the boxes
        {
            let sig_col = if dark { Color32::from_rgb(150, 160, 185) } else { Color32::from_rgb(105, 115, 140) };
            for (a, b) in signal_links(project) {
                let (Some(ra), Some(rb)) = (comp_rects.iter().find(|x| x.0 == a).map(|x| x.1), comp_rects.iter().find(|x| x.0 == b).map(|x| x.1)) else { continue };
                paint_signal_link(&painter, ra, rb, sig_col, self.zoom);
            }
        }
        if let Drag::Wire(from, start) = &self.drag {
            if let Some(r) = comp_rects.iter().find(|(id, _)| *id == from.comp).map(|x| x.1)
                && pointer.map(|p| r.expand(18.0 * self.zoom).contains(p) && hit_interface(p).is_none() && hit_comp(p).is_none_or(|c| c == from.comp)).unwrap_or(false) {
                    painter.rect_stroke(r.expand(3.0), 8.0, Stroke::new(1.5, Color32::from_rgb(120, 200, 255)), StrokeKind::Outside);
                }
            if let Some(p) = pointer {
                let dom = interfaces.iter().find(|x| x.0 == *from).map(|x| x.2).unwrap_or(Domain::Mech);
                painter.line_segment([*start, p], Stroke::new(2.0, rgb(dom.color()).gamma_multiply(0.7)));
            }
        }
        let wiring_from = match &self.drag {
            Drag::Wire(f, _) => Some(f.comp),
            Drag::WireComp(c, _) => Some(*c),
            _ => None,
        };
        if let Drag::WireComp(_, start) = &self.drag
            && let Some(p) = pointer {
                painter.line_segment([*start, p], Stroke::new(2.0, Color32::from_rgb(120, 200, 255)));
            }
        // target box of a connection being drawn
        if let (Some(from), Some(p)) = (wiring_from, pointer)
            && let Some(r) = hit_comp(p).filter(|c| *c != from).and_then(|c| comp_rects.iter().find(|x| x.0 == c)).map(|x| x.1) {
                painter.rect_stroke(r.expand(3.0), 8.0, Stroke::new(2.0, Color32::from_rgb(110, 220, 140)), StrokeKind::Outside);
            }
        // component picked in edit-connections mode
        if let Some(r) = self.pick.and_then(|c| comp_rects.iter().find(|x| x.0 == c)).map(|x| x.1) {
            painter.rect_stroke(r.expand(4.0), 9.0, Stroke::new(2.5, Color32::from_rgb(110, 220, 140)), StrokeKind::Outside);
            if let Some(p) = pointer.filter(|p| !r.contains(*p)) {
                painter.line_segment([r.center(), p], Stroke::new(1.5, Color32::from_rgb(110, 220, 140).gamma_multiply(0.6)));
            }
        }
        let fs = (12.0 * self.zoom).clamp(7.0, 18.0);
        let mut issue_tip: Option<(Rect, Vec<(bool, String)>, bool)> = None;
        for c in &project.components {
            let def = library::def(&c.kind);
            // a subassembly block has its own colour and band text
            let (dc, tag) = match (&c.sub, def) {
                (Some(_), _) => (Color32::from_rgb(150, 110, 215), "SUBASSEMBLY"),
                (None, Some(d)) => (rgb(d.dim.color()), d.dim.short()),
                (None, None) => continue,
            };
            let r = Rect::from_center_size(self.to_screen(origin, Pos2::new(c.pos[0], c.pos[1])), comp_size(c) * self.zoom);
            let sel = self.selected == Some(Selection::Comp(c.id)) || self.multi.contains(&c.id);
            let fill = if dark { Color32::from_rgb(44, 47, 56) } else { Color32::WHITE };
            if c.sub.is_some() {
                // stacked sheets behind the block
                for k in [2.0_f32, 1.0] {
                    painter.rect_filled(r.translate(Vec2::new(4.0 * k, 4.0 * k)), CornerRadius::same(8), fill);
                    painter.rect_stroke(r.translate(Vec2::new(4.0 * k, 4.0 * k)), CornerRadius::same(8), Stroke::new(1.0, dc.gamma_multiply(0.6)), StrokeKind::Outside);
                }
            }
            painter.rect_filled(r.translate(Vec2::new(2.0, 3.0)), CornerRadius::same(8), Color32::from_black_alpha(40));
            painter.rect_filled(r, CornerRadius::same(8), fill);
            let band = Rect::from_min_max(r.min, Pos2::new(r.max.x, r.min.y + 13.0 * self.zoom));
            painter.rect_filled(band, CornerRadius { nw: 8, ne: 8, sw: 0, se: 0 }, dc);
            painter.text(band.center(), Align2::CENTER_CENTER, tag, FontId::proportional(9.0 * self.zoom.max(0.8)), Color32::WHITE);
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
                    if let Some(s) = &c.sub {
                        // definition name and size of the block; the ports are labelled at the sides
                        painter.text(body.center() + Vec2::new(0.0, -5.0 * self.zoom), Align2::CENTER_CENTER, s.def.clone(), FontId::proportional((12.5 * self.zoom).clamp(8.0, 20.0)), dc);
                        let sub = format!("{} port(s){}", s.ports.len(), if c.params.is_empty() { String::new() } else { format!(" · {} parameter(s)", c.params.len()) });
                        painter.text(body.center() + Vec2::new(0.0, 9.0 * self.zoom), Align2::CENTER_CENTER, sub, FontId::proportional((9.5 * self.zoom).clamp(7.0, 13.0)), text_col.gamma_multiply(0.6));
                    } else if let Some(def) = def {
                        let fs_icon = (22.0 * self.zoom * (body.height() / (BOX_H - 15.0) / self.zoom.max(1e-3)).min(body.width() / (BOX_W - 6.0) / self.zoom.max(1e-3)).clamp(0.6, 4.0)).max(6.0);
                        super::icons::paint(&painter, Rect::from_center_size(body.center(), Vec2::splat(1.25 * fs_icon)), super::icons::kind(def.kind), dc);
                    }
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
            // the name sits on a background patch: a line leaving the bottom side stays readable under it
            let name_galley = painter.layout_no_wrap(c.name.clone(), FontId::proportional(fs), text_col);
            let name_rect = Rect::from_min_size(Pos2::new(r.center().x - name_galley.size().x * 0.5, r.bottom() + 3.0), name_galley.size());
            painter.rect_filled(name_rect.expand2(Vec2::new(3.0, 0.0)), 2.0, bg.gamma_multiply(0.92));
            painter.galley(name_rect.min, name_galley, text_col);
            // validation badge
            let mine: Vec<&Issue> = issues.iter().filter(|i| i.comp == Some(c.id)).collect();
            if !mine.is_empty() {
                let err = mine.iter().any(|i| i.error);
                let col = if err { Color32::from_rgb(235, 80, 70) } else { Color32::from_rgb(240, 170, 50) };
                let bc = Pos2::new(r.right() - 2.0, r.top() + 2.0);
                painter.circle_filled(bc, 8.0, col);
                painter.text(bc, Align2::CENTER_CENTER, "!", FontId::proportional(12.0), Color32::WHITE);
                if pointer.map(|p| p.distance(bc) < 10.0 || r.contains(p)).unwrap_or(false) && matches!(self.drag, Drag::None) {
                    // painted last (over every box, line and interface) once all boxes are drawn
                    let t = mine.iter().map(|i| (i.error, i.msg.clone())).collect::<Vec<_>>();
                    issue_tip = Some((r, t, err));
                }
            }
        }
        if let (Drag::Band(s0), Some(p)) = (&self.drag, pointer) {
            let band = Rect::from_two_pos(*s0, p);
            painter.rect_filled(band, 0.0, Color32::from_rgba_unmultiplied(120, 170, 255, 30));
            painter.rect_stroke(band, 0.0, Stroke::new(1.0, Color32::from_rgb(120, 170, 255)), StrokeKind::Inside);
        }
        // line ends on top of the boxes
        for (at, dir, center, col, label) in &end_marks {
            let r = (3.2 * self.zoom.sqrt()).max(2.6);
            painter.circle_filled(*at, r + 1.2, bg);
            painter.circle_filled(*at, r, *col);
            if let Some(l) = label {
                // beside the line, on the side away from the box
                let perp = Vec2::new(dir.y, -dir.x);
                // a line leaving the bottom side runs past the name of the box: the label goes below the name
                let along = 14.0 * self.zoom.sqrt() + if dir.y > 0.5 { fs * 1.4 } else { 0.0 };
                let off = |sg: f32| *at + *dir * along + perp * 9.0 * sg;
                let lp = if off(1.0).distance(*center) >= off(-1.0).distance(*center) { off(1.0) } else { off(-1.0) };
                painter.text(lp, Align2::CENTER_CENTER, l, FontId::proportional((9.5 * self.zoom).clamp(7.0, 12.0)), text_col.gamma_multiply(0.75));
            }
        }
        // interfaces
        let connected: std::collections::HashSet<&InterfaceRef> = project.connections.iter().flat_map(|c| [&c.a, &c.b]).collect();
        let mut hovered_interface: Option<String> = None;
        let block_ids: std::collections::HashSet<u32> = project.components.iter().filter(|c| c.sub.is_some()).map(|c| c.id).collect();
        for (pr, p, dom, owner, dir) in &interfaces {
            let col = rgb(dom.color());
            let is_con = connected.contains(pr);
            if block_ids.contains(&pr.comp) && self.zoom > 0.55 {
                // port name inside the block, next to the port
                let (anchor, off) = if dir.x < -0.5 {
                    (Align2::LEFT_CENTER, Vec2::new(interface_r + 3.0, 0.0))
                } else if dir.x > 0.5 {
                    (Align2::RIGHT_CENTER, Vec2::new(-interface_r - 3.0, 0.0))
                } else if dir.y < -0.5 {
                    (Align2::CENTER_TOP, Vec2::new(0.0, interface_r + 3.0))
                } else {
                    (Align2::CENTER_BOTTOM, Vec2::new(0.0, -interface_r - 3.0))
                };
                painter.text(*p + off, anchor, &pr.interface, FontId::proportional((9.5 * self.zoom).clamp(7.0, 12.0)), text_col.gamma_multiply(0.8));
            }
            if *owner {
                let r = Rect::from_center_size(*p, Vec2::splat(interface_r * 1.8));
                painter.rect_filled(r, 1.0, if is_con { col } else { bg });
                painter.rect_stroke(r, 1.0, Stroke::new(1.5, col), StrokeKind::Inside);
            } else {
                painter.circle_filled(*p, interface_r, if is_con { col } else { bg });
                painter.circle_stroke(*p, interface_r, Stroke::new(1.5, col));
            }
            if let Some(pp) = pointer {
                if pp.distance(*p) < interface_hit && matches!(self.drag, Drag::None) {
                    painter.circle_stroke(*p, interface_r + 3.0, Stroke::new(1.5, col.gamma_multiply(0.6)));
                }
                if pp.distance(*p) < interface_hit {
                    let cname = project.comp(pr.comp).map(|c| c.name.clone()).unwrap_or_default();
                    hovered_interface = Some(format!(
                        "{cname} : {}\n{} · {}",
                        pr.interface,
                        dom.name(),
                        if *owner { "owner interface (body / shaft / node set)" } else { "connector interface" }
                    ));
                }
            }
        }
        for (i, n) in project.notes.iter().enumerate() {
            let s = self.to_screen(origin, Pos2::new(n.pos[0], n.pos[1]));
            let sel = self.selected == Some(Selection::Note(i));
            let galley = painter.layout(n.text.clone(), note_font.clone(), if sel { Color32::from_rgb(255, 210, 60) } else { text_col.gamma_multiply(0.75) }, note_wrap);
            painter.galley(s, galley, text_col);
        }
        if let Some(t) = hovered_interface
            && let Some(p) = pointer {
                let galley = painter.layout_no_wrap(t, FontId::proportional(12.0), text_col);
                let r = Rect::from_min_size(p + Vec2::new(14.0, 10.0), galley.size() + Vec2::splat(8.0));
                painter.rect_filled(r, 4.0, if dark { Color32::from_rgb(55, 58, 68) } else { Color32::from_rgb(255, 255, 230) });
                painter.galley(r.min + Vec2::splat(4.0), galley, text_col);
            }
        if let Some(k) = dnd_hover
            && let Some(p) = pointer.filter(|p| rect.contains(*p)) {
                let r = Rect::from_center_size(p, Vec2::new(BOX_W, BOX_H) * self.zoom);
                painter.rect_filled(r, 8.0, Color32::from_rgba_unmultiplied(120, 170, 255, 40));
                painter.rect_stroke(r, 8.0, Stroke::new(1.5, Color32::from_rgb(120, 170, 255)), StrokeKind::Inside);
                super::icons::paint(&painter, Rect::from_center_size(r.center(), Vec2::splat(27.0 * self.zoom)), super::icons::kind(k), Color32::from_rgb(120, 170, 255));
            }
        // validation messages of the hovered component, on top of everything and kept inside the map
        if let Some((r, t, err)) = issue_tip {
            let galleys: Vec<_> = t.iter().map(|(_, m)| painter.layout(m.clone(), FontId::proportional(12.0), text_col, 340.0)).collect();
            let size = Vec2::new(galleys.iter().map(|g| g.size().x).fold(0.0, f32::max) + 16.0, galleys.iter().map(|g| g.size().y).sum::<f32>()) + Vec2::splat(8.0);
            let mut min = r.right_top() + Vec2::new(10.0, -4.0);
            if min.x + size.x > rect.right() - 4.0 {
                // no room on the right: put it to the left of the box
                min.x = r.left() - 10.0 - size.x;
            }
            min.x = min.x.clamp(rect.left() + 4.0, (rect.right() - size.x - 4.0).max(rect.left() + 4.0));
            min.y = min.y.clamp(rect.top() + 4.0, (rect.bottom() - size.y - 4.0).max(rect.top() + 4.0));
            let tr = Rect::from_min_size(min, size);
            let (fill, edge) = match (err, dark) {
                (true, true) => (Color32::from_rgb(78, 38, 38), Color32::from_rgb(235, 80, 70)),
                (true, false) => (Color32::from_rgb(255, 235, 230), Color32::from_rgb(235, 80, 70)),
                (false, true) => (Color32::from_rgb(70, 58, 30), Color32::from_rgb(240, 170, 50)),
                (false, false) => (Color32::from_rgb(255, 246, 220), Color32::from_rgb(240, 170, 50)),
            };
            painter.rect_filled(tr.translate(Vec2::new(2.0, 3.0)), 4.0, Color32::from_black_alpha(50));
            painter.rect_filled(tr, 4.0, fill);
            painter.rect_stroke(tr, 4.0, Stroke::new(1.0, edge), StrokeKind::Inside);
            let mut y = tr.min.y + 4.0;
            for ((is_err, _), galley) in t.iter().zip(galleys) {
                let icon = if *is_err { super::icons::ui::ERROR } else { super::icons::ui::WARNING };
                super::icons::paint(&painter, Rect::from_min_size(Pos2::new(tr.min.x + 3.0, y + 0.5), Vec2::splat(12.0)), icon, edge);
                let h = galley.size().y;
                painter.galley(Pos2::new(tr.min.x + 4.0 + 14.0, y), galley, text_col);
                y += h;
            }
        }
        let hint = if self.edit_conn {
            if let Some(a) = self.pick.and_then(|c| project.comp(c)) {
                format!("Edit connections: click the component to connect {} to (Esc: cancel)", a.name)
            } else {
                "Edit connections: click a component, then another to connect them (or drag from one to the other) · click a line to edit its interfaces · Esc: leave the mode".into()
            }
        } else if let Some(k) = self.placing {
            format!("Click on the map to place a {} (Esc to cancel)", library::def(k).map(|d| d.name).unwrap_or(k))
        } else if let Some(k) = &self.placing_sub {
            format!("Click on the map to place an instance of the subassembly '{k}' (Esc to cancel)")
        } else if let Some(m) = &self.message {
            m.clone()
        } else if let Some(m) = &self.info {
            m.clone()
        } else if self.multi.len() >= 2 {
            format!("{} components selected: drag to move them together · right-click: create a subassembly · Del: delete · click the background to deselect", self.multi.len())
        } else if project.components.is_empty() {
            "Drag a component from the library on the left onto the map (or click it, then click here). Drag from an interface to another interface to connect.".into()
        } else {
            "drag: move / pan · shift+click or shift+drag: select several (right-click: create a subassembly) · double-click a subassembly block: edit its inside · drag from an interface or a box border onto another box: connect · drag an interface onto a side of its box: move it · drag a box corner: resize · drag a line: add a bend point · click a bend point + Del (or double-click it): remove it · right-click: menu · Del: delete · ⌘/ctrl+scroll: zoom".into()
        };
        changed |= self.pending_window(ui.ctx(), project);
        let hc = if self.message.is_some() && self.placing.is_none() { Color32::from_rgb(235, 110, 90) } else { Color32::GRAY };
        // on a backing pill so it stays readable when components lie underneath
        let hg = painter.layout(hint, FontId::proportional(12.0), hc, (rect.width() - 28.0).max(100.0));
        let hr = Rect::from_min_size(rect.left_bottom() + Vec2::new(6.0, -12.0 - hg.size().y), hg.size() + Vec2::splat(8.0));
        let warn = self.message.is_some() && self.placing.is_none();
        painter.rect_filled(hr, 4.0, if dark { Color32::from_rgba_unmultiplied(30, 32, 38, 235) } else { Color32::from_rgba_unmultiplied(250, 250, 250, 235) });
        if warn {
            painter.rect_stroke(hr, 4.0, Stroke::new(1.0, hc), StrokeKind::Inside);
        }
        painter.galley(hr.min + Vec2::splat(4.0), hg, hc);
        if (self.placing.is_some() || self.placing_sub.is_some())
            && let Some(p) = pointer
                && rect.contains(p) {
                    painter.rect_stroke(Rect::from_center_size(p, Vec2::new(BOX_W, BOX_H) * self.zoom), 8.0, Stroke::new(1.0, Color32::GRAY), StrokeKind::Inside);
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
                }
        if let Some(a) = action {
            // the geometry above refers to the components and connections of this level
            self.drag = Drag::None;
            self.bend = None;
            changed |= self.apply_action(project, a);
            ui.ctx().request_repaint();
            return changed;
        }
        if delete || delete_bend.is_some() || disconnect.is_some() {
            // a drag in progress holds indices into the lists that change here
            self.drag = Drag::None;
            self.bend = None;
            if let Some((ci, k)) = delete_bend {
                project.connections[ci].pts.remove(k);
                changed = true;
            }
            if let Some(id) = disconnect {
                project.connections.retain(|c| c.a.comp != id && c.b.comp != id);
                changed = true;
            }
            if delete {
                changed |= self.delete_selected(project);
            }
            ui.ctx().request_repaint();
        }
        changed
    }

    /// The clicked bend point, if its connection is still selected and the point still exists.
    fn selected_bend(&self, project: &Project) -> Option<(usize, usize)> {
        self.bend.filter(|&(ci, k)| self.selected == Some(Selection::Conn(ci)) && project.connections.get(ci).is_some_and(|c| k < c.pts.len()))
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
        if let Some((k, t)) = self.textures.get(&c.id)
            && *k == key {
                return t.clone();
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
        if self.multi.len() >= 2 {
            for id in std::mem::take(&mut self.multi) {
                project.remove(id);
            }
            self.selected = None;
            return true;
        }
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
