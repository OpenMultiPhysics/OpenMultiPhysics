//! Collapsible Model Tree overlay anchored to the left side of the Model Map.
//! Includes integrated search over placed components (highlighting matching components and dimming
//! non-matching ones on the map canvas), hierarchical folders for Geometries, Subassemblies,
//! component categories, Connections, and Notes.

use super::canvas::{Canvas, Selection, comp_color_and_tag, comp_matches_search, comp_rect, components_bounds};
use super::icons::{self, ui as ic};
use super::{theme, viewkit};
use eframe::egui::{self, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Vec2};
use omp::geom::GeomDim;
use omp::library::{self, Cat};
use omp::model::Project;
use omp::validate::Issue;
use std::collections::HashMap;

/// Deferred actions requested from the Model Tree (applied by the app after rendering).
#[derive(Default)]
pub struct TreeOut {
    /// open the Geometry Editor focused on this asset id
    pub open_geom: Option<u32>,
    /// enter a subassembly instance (double-clicked in the tree)
    pub enter_sub: Option<u32>,
    /// open Model Info panel
    pub open_model_info: bool,
}

fn cat_short_name(cat: Cat) -> &'static str {
    match cat {
        Cat::Rigid => "Rigid bodies",
        Cat::Flexible => "Flexible / FEA",
        Cat::Connection => "Joints & links",
        Cat::Boundary => "Loads & BCs",
        Cat::Analysis => "Analysis & fields",
        Cat::Vehicle => "Vehicle",
        Cat::Electric => "Electrical",
        Cat::Thermal => "Thermal",
        Cat::Gas => "Gas & engines",
        Cat::Chemistry => "Chemistry",
        Cat::Cfd => "CFD",
        Cat::Refrigeration => "Refrigeration",
        Cat::Valvetrain => "Valvetrain",
        Cat::Hydraulics => "Hydraulics",
        Cat::Magnetic => "Magnetics",
    }
}

/// Paints a small disclosure triangle (`▸` or `▾`).
fn paint_disclosure(painter: &egui::Painter, center: Pos2, open: bool, col: Color32) {
    let pts = if open {
        vec![center + Vec2::new(-3.5, -2.0), center + Vec2::new(3.5, -2.0), center + Vec2::new(0.0, 2.8)]
    } else {
        vec![center + Vec2::new(-2.0, -3.5), center + Vec2::new(2.8, 0.0), center + Vec2::new(-2.0, 3.5)]
    };
    painter.add(egui::Shape::convex_polygon(pts, col, Stroke::NONE));
}

struct RowRes {
    clicked: bool,
    double_clicked: bool,
    toggled: bool,
    geom_clicked: bool,
}

/// Renders one compact tree row (optional disclosure arrow, icon, truncated
/// label, optional right-side badge/action) with subtle pill backing and blue selection highlight.
fn tree_row(
    ui: &mut egui::Ui,
    indent_level: usize,
    expandable: Option<bool>,
    icon: super::icons::Icon,
    icon_col: Color32,
    label: &str,
    right_badge: Option<&str>,
    selected: bool,
    leaf_pill: bool,
    issue: Option<bool>, // Some(true) = error, Some(false) = warning
    has_geom_btn: bool,
    tooltip: Option<&str>,
) -> RowRes {
    let dark = ui.visuals().dark_mode;
    let h = theme::row_h();
    let avail_w = ui.available_width().max(120.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(avail_w, h), Sense::click());
    let hovered = resp.hovered();

    let indent = indent_level as f32 * 14.0;
    let tri_center = Pos2::new(rect.left() + indent + 7.0, rect.center().y);
    let tri_rect = Rect::from_center_size(tri_center, Vec2::splat(16.0));
    let pill_left = rect.left() + indent + 15.0;
    let pill_rect =
        Rect::from_min_max(Pos2::new(pill_left, rect.top() + 1.0), Pos2::new(rect.right() - 2.0, rect.bottom() - 1.0));

    let geom_btn_rect = if has_geom_btn {
        Some(Rect::from_center_size(Pos2::new(pill_rect.right() - 10.0, pill_rect.center().y), Vec2::new(16.0, 16.0)))
    } else {
        None
    };

    let painter = ui.painter();

    // Flat row with crisp selection fill + border or soft hover fill (no noisy boxed cards per leaf).
    let sel_bg = theme::sel_bg(dark);
    let sel_fg = theme::accent(dark);
    let _ = leaf_pill;
    if selected {
        painter.rect(
            pill_rect,
            theme::r_sm() as f32,
            sel_bg,
            Stroke::new(1.0, theme::sel_line(dark)),
            StrokeKind::Inside,
        );
    } else if hovered {
        painter.rect_filled(pill_rect, theme::r_sm() as f32, theme::hover_fill(dark));
    }

    let text_col = if selected { theme::ink_primary(dark) } else { theme::ink_primary(dark) };
    let tri_col = theme::ink_muted(dark);

    if let Some(open) = expandable {
        paint_disclosure(painter, tri_center, open, tri_col);
    }

    let icon_rect = Rect::from_center_size(Pos2::new(pill_rect.left() + 10.0, pill_rect.center().y), Vec2::splat(13.0));
    let ic_c = if selected { sel_fg } else { icon_col };
    icons::paint(painter, icon_rect, icon, ic_c);

    // Reserve space on the right for badge / issue icon / geometry shortcut
    let mut right_edge = pill_rect.right() - 5.0;
    let mut g_hov = false;
    if let Some(gr) = geom_btn_rect {
        g_hov = resp.hover_pos().is_some_and(|p| gr.contains(p));
        let gc = if selected {
            if g_hov { sel_fg } else { sel_fg.gamma_multiply(0.82) }
        } else if g_hov {
            theme::tree_accent_for(dark)
        } else {
            ui.visuals().weak_text_color()
        };
        icons::paint(painter, gr.shrink(2.0), ic::CUBE, gc);
        right_edge = gr.left() - 3.0;
    }
    if let Some(is_err) = issue {
        let (iss_icon, iss_col) =
            if is_err { (ic::ERROR, theme::error(dark)) } else { (ic::WARNING, theme::warn(dark)) };
        let ir = Rect::from_center_size(Pos2::new(right_edge - 6.0, pill_rect.center().y), Vec2::splat(12.0));
        icons::paint(painter, ir, iss_icon, iss_col);
        right_edge -= 14.0;
    }
    if let Some(badge) = right_badge {
        let bcol = if selected { sel_fg.gamma_multiply(0.85) } else { ui.visuals().weak_text_color() };
        let bgal = painter.layout_no_wrap(badge.to_string(), FontId::proportional(theme::FONT_MIN), bcol);
        let bx = right_edge - bgal.size().x;
        painter.galley(Pos2::new(bx, pill_rect.center().y - bgal.size().y * 0.5), bgal, bcol);
        right_edge = bx - 5.0;
    }

    let text_left = icon_rect.right() + 5.0;
    let max_text_w = (right_edge - text_left).max(16.0);
    let font = FontId::proportional(12.0);
    let clipped = clip_text(painter, label, &font, max_text_w);
    let galley = painter.layout_no_wrap(clipped, font, text_col);
    painter.galley(Pos2::new(text_left, pill_rect.center().y - galley.size().y * 0.5), galley, text_col);

    let mut toggled = false;
    let mut geom_clicked = false;
    let mut clicked = false;
    let mut double_clicked = false;
    if resp.double_clicked() {
        double_clicked = true;
    } else if resp.clicked() {
        let pos = resp.interact_pointer_pos();
        if expandable.is_some() && pos.is_some_and(|p| tri_rect.contains(p)) {
            toggled = true;
        } else if geom_btn_rect.is_some_and(|gr| pos.is_some_and(|p| gr.contains(p))) {
            geom_clicked = true;
        } else {
            clicked = true;
        }
    }
    if g_hov {
        resp.on_hover_text("Open bound geometry in Geometry Editor");
    } else if let Some(tip) = tooltip {
        resp.on_hover_text(tip);
    }
    RowRes { clicked, double_clicked, toggled, geom_clicked }
}

fn clip_text(painter: &egui::Painter, s: &str, font: &FontId, max_w: f32) -> String {
    let g = painter.layout_no_wrap(s.to_string(), font.clone(), Color32::WHITE);
    if g.size().x <= max_w {
        return s.to_string();
    }
    let mut out = String::new();
    for ch in s.chars() {
        let mut cand = out.clone();
        cand.push(ch);
        cand.push('…');
        if painter.layout_no_wrap(cand, font.clone(), Color32::WHITE).size().x > max_w {
            break;
        }
        out.push(ch);
    }
    out.push('…');
    out
}

fn folder_open_state(ctx: &egui::Context, id: egui::Id, default_open: bool, auto_expand: bool) -> bool {
    if auto_expand {
        ctx.data_mut(|d| d.insert_temp(id, true));
        return true;
    }
    ctx.data(|d| d.get_temp::<bool>(id)).unwrap_or(default_open)
}

fn toggle_folder(ctx: &egui::Context, id: egui::Id, cur: bool) {
    ctx.data_mut(|d| d.insert_temp(id, !cur));
}

fn floating_panel_frame(dark: bool) -> egui::Frame {
    egui::Frame::new()
        .fill(theme::panel_fill(dark))
        .stroke(Stroke::new(1.0, theme::border_default(dark)))
        .corner_radius(theme::r_lg())
        .shadow(theme::shadow_card(dark))
        .inner_margin(egui::Margin::symmetric(8, 7))
}

/// Draws the floating Navigator (minimap) overlay above the Model Tree in the same visual style.
/// Returns the bottom screen-Y coordinate of the rendered Navigator window.
fn show_navigator(
    ctx: &egui::Context,
    doc_id: u64,
    canvas: &mut Canvas,
    project: &Project,
    issues: &[Issue],
    map_rect: Rect,
    anchor: Pos2,
    panel_w: f32,
    query_lc: &str,
) -> f32 {
    let searching = !query_lc.is_empty();
    let zoom_pct = format!("{:.0}%", canvas.zoom * 100.0);
    let area = egui::Area::new(egui::Id::unique(("map_navigator_overlay", doc_id)))
        .order(egui::Order::Middle)
        .fade_in(false)
        .fixed_pos(anchor)
        .constrain_to(map_rect.shrink(4.0))
        .show(ctx, |ui| {
            let dark = ui.visuals().dark_mode;
            floating_panel_frame(dark).show(ui, |ui| {
                if !canvas.nav_open {
                    ui.set_max_width(panel_w);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        let toggle = ui
                            .add(
                                egui::Button::new((
                                    icons::atom_sized(ic::CHEVRON_RIGHT, 12.0),
                                    RichText::new("Navigator").strong().size(12.0),
                                    RichText::new(&zoom_pct).small().weak(),
                                ))
                                .frame_when_inactive(false),
                            )
                            .on_hover_text("Expand the Model Map Navigator");
                        if toggle.clicked() {
                            canvas.nav_open = true;
                        }
                    });
                    return;
                }

                ui.set_width(panel_w);
                ui.set_max_width(panel_w);

                // Header bar matching the Model Tree header style
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    if ui
                        .add(
                            egui::Button::new((
                                icons::atom_sized(ic::CHEVRON_DOWN, 12.0),
                                RichText::new("Navigator").strong().size(12.0),
                            ))
                            .frame_when_inactive(false),
                        )
                        .on_hover_text("Collapse Navigator")
                        .clicked()
                    {
                        canvas.nav_open = false;
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        if ui
                            .add(egui::Button::new(icons::atom_sized(ic::FIT, 12.0)).frame_when_inactive(false))
                            .on_hover_text("Fit entire model in view")
                            .clicked()
                        {
                            canvas.fit_request = true;
                        }
                        ui.label(RichText::new(&zoom_pct).small().weak());
                    });
                });

                ui.add_space(4.0);

                let mini_h = (map_rect.height() * 0.22).clamp(64.0, 124.0);
                let (resp, painter) = ui.allocate_painter(Vec2::new(panel_w, mini_h), Sense::click_and_drag());
                let mini_rect = resp.rect;

                let mini_bg = theme::canvas_fill(dark);
                let mini_border = theme::border_subtle(dark);
                painter.rect_filled(mini_rect, CornerRadius::same(theme::R_SM), mini_bg);
                painter.rect_stroke(
                    mini_rect,
                    CornerRadius::same(theme::R_SM),
                    Stroke::new(1.0, mini_border),
                    StrokeKind::Inside,
                );

                let view_world = canvas.view_world_rect(map_rect);
                let world = if let Some(b) = components_bounds(project) {
                    let pad = Vec2::new((b.width() * 0.12).max(40.0), (b.height() * 0.12).max(40.0));
                    b.expand2(pad).union(view_world)
                } else {
                    view_world.expand(40.0)
                };

                let inner = mini_rect.shrink(5.0);
                let scale = (inner.width() / world.width().max(1.0)).min(inner.height() / world.height().max(1.0));
                let world_center = world.center();
                let inner_center = inner.center();
                let to_mini = |p: Pos2| -> Pos2 { inner_center + (p - world_center) * scale };
                let to_world = |s: Pos2| -> Pos2 { world_center + (s - inner_center) / scale.max(1e-6) };

                let cpainter = painter.with_clip_rect(mini_rect.shrink(1.0));

                // Faint connection lines for topology context
                let conn_col = if dark {
                    Color32::from_rgba_unmultiplied(180, 192, 210, 75)
                } else {
                    Color32::from_rgba_unmultiplied(80, 95, 118, 85)
                };
                for conn in &project.connections {
                    if let (Some(ca), Some(cb)) = (project.comp(conn.a.comp), project.comp(conn.b.comp)) {
                        let pa = to_mini(Pos2::new(ca.pos[0], ca.pos[1]));
                        let pb = to_mini(Pos2::new(cb.pos[0], cb.pos[1]));
                        cpainter.line_segment([pa, pb], Stroke::new(0.8, conn_col));
                    }
                }

                // Component rectangles
                let sel_accent = theme::tree_accent_for(dark);
                for c in &project.components {
                    let cr = comp_rect(c);
                    let p0 = to_mini(cr.min);
                    let p1 = to_mini(cr.max);
                    let raw = Rect::from_min_max(p0, p1);
                    let sz = Vec2::new(raw.width().max(3.0), raw.height().max(2.2));
                    let mr = Rect::from_center_size(raw.center(), sz);

                    let mut col = if c.sub.is_some() {
                        theme::subassembly(dark)
                    } else if let Some(def) = library::def(&c.kind) {
                        comp_color_and_tag(canvas.color_mode, c, def, project, issues, dark).0
                    } else {
                        ui.visuals().weak_text_color()
                    };
                    if searching && !comp_matches_search(c, project, query_lc) {
                        col = col.gamma_multiply(0.28);
                    }
                    cpainter.rect_filled(mr, CornerRadius::same(1), col);

                    let is_sel = canvas.selected == Some(Selection::Comp(c.id)) || canvas.multi.contains(&c.id);
                    if is_sel {
                        cpainter.rect_stroke(
                            mr.expand(0.5),
                            CornerRadius::same(1),
                            Stroke::new(1.0, sel_accent),
                            StrokeKind::Outside,
                        );
                    }
                }

                // Current user viewport rectangle
                let v0 = to_mini(view_world.min);
                let v1 = to_mini(view_world.max);
                let vraw = Rect::from_min_max(v0, v1);
                let vsz = Vec2::new(vraw.width().max(6.0), vraw.height().max(6.0));
                let vrect = Rect::from_center_size(vraw.center(), vsz);
                let vp_fill = Color32::from_rgba_unmultiplied(
                    sel_accent.r(),
                    sel_accent.g(),
                    sel_accent.b(),
                    if dark { 42 } else { 34 },
                );
                cpainter.rect_filled(vrect, CornerRadius::same(2), vp_fill);
                cpainter.rect_stroke(vrect, CornerRadius::same(2), Stroke::new(1.5, sel_accent), StrokeKind::Inside);

                // Click or drag to pan the map
                if resp.dragged() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                } else if resp.hovered() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
                }
                if (resp.clicked() || resp.dragged())
                    && let Some(p) = resp.interact_pointer_pos()
                {
                    canvas.center_on_world(to_world(p), project, map_rect);
                }
                resp.on_hover_text("Click or drag to navigate the Model Map");
            });
        });

    area.response.rect.bottom()
}

/// Draws the collapsible Model Tree overlay (with the floating Navigator window directly above it)
/// anchored to the left side of the Model Map viewport (`canvas.last_rect`), including the live
/// component search bar.
pub fn show(ctx: &egui::Context, doc_id: u64, canvas: &mut Canvas, project: &Project, issues: &[Issue]) -> TreeOut {
    let mut out = TreeOut::default();
    let map_rect = canvas.last_rect;
    if !map_rect.is_positive() || map_rect.width() < 120.0 || map_rect.height() < 80.0 {
        return out;
    }

    // Cmd/Ctrl+F opens the Model Tree and focuses the map search input
    let mut focus_search = false;
    if ctx.input_mut(|i| i.consume_shortcut(&egui::KeyboardShortcut::new(egui::Modifiers::COMMAND, egui::Key::F))) {
        canvas.tree_open = true;
        focus_search = true;
    }

    let query_lc = canvas.search.trim().to_lowercase();
    let searching = !query_lc.is_empty();
    let last_q_id = egui::Id::unique(("mt_last_search", doc_id));
    let prev_q: Option<String> = ctx.data(|d| d.get_temp(last_q_id));
    let search_changed = prev_q.as_deref() != Some(query_lc.as_str());
    if search_changed {
        ctx.data_mut(|d| d.insert_temp(last_q_id, query_lc.clone()));
    }
    let auto_expand = searching && search_changed;
    let total_comps = project.components.len();
    let matched_count = if searching {
        project.components.iter().filter(|c| comp_matches_search(c, project, &query_lc)).count()
    } else {
        total_comps
    };

    let nav_anchor = map_rect.left_top() + Vec2::new(10.0, 10.0);
    let tree_w = 240.0_f32.min((map_rect.width() - 28.0).max(160.0));
    let nav_bottom = show_navigator(ctx, doc_id, canvas, project, issues, map_rect, nav_anchor, tree_w, &query_lc);

    let anchor = Pos2::new(nav_anchor.x, nav_bottom + 8.0);
    let bottom_margin = (canvas.last_hint_h + 10.0).max(42.0);
    let max_h = (map_rect.bottom() - anchor.y - bottom_margin).max(90.0);

    egui::Area::new(egui::Id::unique(("model_tree_overlay", doc_id)))
        .order(egui::Order::Middle)
        .fade_in(false)
        .fixed_pos(anchor)
        .constrain_to(map_rect.shrink(4.0))
        .show(ctx, |ui| {
            let dark = ui.visuals().dark_mode;
            let frame = floating_panel_frame(dark);

            frame.show(ui, |ui| {
                if !canvas.tree_open {
                    // Compact collapsed pill on the top-left of the map
                    ui.set_max_width(tree_w);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        let toggle = ui
                            .add(
                                egui::Button::new((
                                    icons::atom_sized(ic::CHEVRON_RIGHT, 12.0),
                                    RichText::new("Model Tree").strong().size(12.0),
                                    RichText::new(format!("({total_comps})")).small().weak(),
                                ))
                                .frame_when_inactive(false),
                            )
                            .on_hover_text("Expand the Model Tree & component search (⌘/Ctrl+F)");
                        if toggle.clicked() {
                            canvas.tree_open = true;
                        }
                        if searching {
                            ui.separator();
                            ui.add(
                                egui::Label::new(
                                    RichText::new(format!("\"{}\" · {matched_count}/{total_comps}", canvas.search.trim()))
                                        .small()
                                        .color(theme::tree_accent_for(dark)),
                                )
                                .truncate(),
                            );
                            if ui
                                .add(egui::Button::new(icons::atom_sized(ic::CLOSE, 11.0)).frame_when_inactive(false))
                                .on_hover_text("Clear search filter")
                                .clicked()
                            {
                                canvas.search.clear();
                            }
                        }
                    });
                    return;
                }

                ui.set_width(tree_w);
                ui.set_max_width(tree_w);
                ui.set_max_height(max_h);

                // ---- Header bar (collapse toggle + truncated model name)
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    let title = if project.name.trim().is_empty() { "Model Tree" } else { project.name.trim() };
                    let count_str = format!("{total_comps}");
                    let right_w = 22.0 + (count_str.len() as f32) * 7.5 + 8.0;
                    let title_w = (tree_w - right_w).max(60.0);
                    let hdr_tip = format!("{title}\nClick to collapse Model Tree");
                    ui.allocate_ui_with_layout(
                        Vec2::new(title_w, 20.0),
                        egui::Layout::left_to_right(egui::Align::Center),
                        |ui| {
                            ui.set_max_width(title_w);
                            let hdr = ui
                                .add(
                                    egui::Button::new((
                                        icons::atom_sized(ic::CHEVRON_DOWN, 12.0),
                                        RichText::new(title).strong().size(12.5),
                                    ))
                                    .truncate()
                                    .frame_when_inactive(false),
                                )
                                .on_hover_text(&hdr_tip);
                            if hdr.clicked() {
                                canvas.tree_open = false;
                            }
                        },
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(egui::Button::new(icons::atom_sized(ic::CHEVRON_LEFT, 12.0)).frame_when_inactive(false))
                            .on_hover_text("Collapse Model Tree")
                            .clicked()
                        {
                            canvas.tree_open = false;
                        }
                        ui.label(RichText::new(count_str).small().weak());
                    });
                });

                ui.add_space(3.0);

                // ---- Search box inside the Model Tree (highlights matching components and filters connections)
                let search_id = egui::Id::unique(("model_tree_search", doc_id));
                if focus_search {
                    ctx.memory_mut(|m| m.request_focus(search_id));
                }
                let match_lbl = searching.then(|| format!("{matched_count}/{total_comps}"));
                viewkit::search_box(
                    ui,
                    search_id,
                    &mut canvas.search,
                    "Search components & links…",
                    match_lbl.as_deref(),
                );

                ui.add_space(4.0);
                ui.separator();
                ui.add_space(2.0);

                // Map component issues: id -> (worst_is_error, issue_messages)
                let mut comp_issue: HashMap<u32, (bool, Vec<String>)> = HashMap::new();
                for is in issues {
                    if let Some(cid) = is.comp {
                        let e = comp_issue.entry(cid).or_insert_with(|| (false, Vec::new()));
                        e.0 |= is.error;
                        let tag = if is.error { "Error" } else { "Warning" };
                        e.1.push(format!("{tag}: {}", is.msg));
                    }
                }

                let scroll_h = (max_h - 86.0).max(60.0);
                egui::ScrollArea::vertical()
                    .id_salt(("model_tree_scroll", doc_id))
                    .max_height(scroll_h)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 1.5;

                        // 1. Document / Study summary row
                        if !searching {
                            let n_cases = project.cases.cases.len().max(1);
                            let study_lbl = format!(
                                "Study: {} · {} {}",
                                project.study.kind.name(),
                                n_cases,
                                if n_cases == 1 { "case" } else { "cases" }
                            );
                            let info_sel = !canvas.props_showing() && canvas.show_info;
                            let r = tree_row(
                                ui,
                                0,
                                None,
                                ic::SETTINGS,
                                ui.visuals().weak_text_color(),
                                &study_lbl,
                                None,
                                info_sel,
                                false,
                                None,
                                false,
                                Some("Click to view Model Info"),
                            );
                            if r.clicked {
                                out.open_model_info = true;
                            }
                        }

                        let mut any_shown = false;

                        // 2. Geometries folder
                        let matching_geoms: Vec<&omp::geom::GeometryAsset> = project
                            .geometries
                            .iter()
                            .filter(|g| !searching || g.name.to_lowercase().contains(&query_lc))
                            .collect();
                        if !matching_geoms.is_empty() {
                            any_shown = true;
                            let fid = egui::Id::unique(("mt_geoms", doc_id));
                            let open = folder_open_state(ctx, fid, true, auto_expand);
                            let cnt = format!("{}", matching_geoms.len());
                            let fr = tree_row(
                                ui,
                                0,
                                Some(open),
                                ic::CUBE,
                                theme::dim_badge(GeomDim::D3, dark).1,
                                "Geometries",
                                Some(&cnt),
                                false,
                                false,
                                None,
                                false,
                                Some("Project geometry assets (click an asset to open Geometry Editor)"),
                            );
                            if fr.toggled || fr.clicked {
                                toggle_folder(ctx, fid, open);
                            }
                            if open {
                                for g in &matching_geoms {
                                    let (dtag, dcol) = theme::dim_badge(g.dim, dark);
                                    let used_by: Vec<&str> = project
                                        .components
                                        .iter()
                                        .filter(|c| c.geom.as_ref().is_some_and(|gr| gr.asset_id == g.id))
                                        .map(|c| c.name.as_str())
                                        .collect();
                                    let tip = if used_by.is_empty() {
                                        format!("{} [{dtag}] (unused) — click to edit", g.name)
                                    } else {
                                        format!("{} [{dtag}] — used by: {} (click to edit)", g.name, used_by.join(", "))
                                    };
                                    let gname = if g.name.trim().is_empty() { "Geometry" } else { g.name.as_str() };
                                    let gr = tree_row(
                                        ui,
                                        1,
                                        None,
                                        ic::CUBE,
                                        dcol,
                                        gname,
                                        Some(dtag),
                                        false,
                                        true,
                                        None,
                                        false,
                                        Some(&tip),
                                    );
                                    if gr.clicked || gr.double_clicked {
                                        out.open_geom = Some(g.id);
                                    }
                                }
                            }
                        }

                        // 3. Subassemblies folder (placed instances on this level)
                        let sub_comps: Vec<&omp::model::Component> = project
                            .components
                            .iter()
                            .filter(|c| c.sub.is_some() && comp_matches_search(c, project, &query_lc))
                            .collect();
                        if !sub_comps.is_empty() {
                            any_shown = true;
                            let fid = egui::Id::unique(("mt_subs", doc_id));
                            let open = folder_open_state(ctx, fid, true, auto_expand);
                            let sub_col = theme::subassembly(dark);
                            let cnt = format!("{}", sub_comps.len());
                            let fr = tree_row(
                                ui,
                                0,
                                Some(open),
                                ic::FOLDER_OPEN,
                                sub_col,
                                "Subassemblies",
                                Some(&cnt),
                                false,
                                false,
                                None,
                                false,
                                Some("Placed subassembly instances at this level (double-click an instance to enter)"),
                            );
                            if fr.toggled || fr.clicked {
                                toggle_folder(ctx, fid, open);
                            }
                            if open {
                                for c in sub_comps {
                                    let def_name = c.sub.as_ref().map(|s| s.def.as_str()).unwrap_or("");
                                    let sub_def = project.subs.iter().find(|s| s.name == def_name);
                                    let has_children = sub_def.is_some_and(|s| !s.components.is_empty());
                                    let sid = egui::Id::unique(("mt_sub_item", doc_id, c.id));
                                    let sopen = has_children && folder_open_state(ctx, sid, false, false);
                                    let sel = canvas.selected == Some(Selection::Comp(c.id)) || canvas.multi.contains(&c.id);
                                    let mut tip = format!("Subassembly '{def_name}' — click to select, double-click to enter");
                                    if let Some((_, msgs)) = comp_issue.get(&c.id) {
                                        for m in msgs {
                                            tip.push_str(&format!("\n• {m}"));
                                        }
                                    }
                                    let sr = tree_row(
                                        ui,
                                        1,
                                        has_children.then_some(sopen),
                                        ic::FOLDER_OPEN,
                                        sub_col,
                                        &c.name,
                                        None,
                                        sel,
                                        true,
                                        comp_issue.get(&c.id).map(|x| x.0),
                                        false,
                                        Some(&tip),
                                    );
                                    if sr.toggled {
                                        toggle_folder(ctx, sid, sopen);
                                    } else if sr.double_clicked {
                                        out.enter_sub = Some(c.id);
                                    } else if sr.clicked {
                                        canvas.selected = Some(Selection::Comp(c.id));
                                        canvas.props_open = true;
                                        canvas.multi.clear();
                                        canvas.focus_comp = Some(c.id);
                                        canvas.focus_if_offscreen = true;
                                    }
                                    if sopen
                                        && let Some(sd) = sub_def
                                    {
                                        for inner in &sd.components {
                                            let ic_col = library::def(&inner.kind)
                                                .map(|d| super::canvas::comp_color_and_tag(canvas.color_mode, inner, d, project, issues, dark).0)
                                                .unwrap_or_else(|| ui.visuals().weak_text_color());
                                            let inner_r = tree_row(
                                                ui,
                                                2,
                                                None,
                                                icons::kind(&inner.kind),
                                                ic_col.gamma_multiply(0.8),
                                                &inner.name,
                                                None,
                                                false,
                                                true,
                                                None,
                                                false,
                                                Some("Inside subassembly — double-click parent to edit"),
                                            );
                                            if inner_r.double_clicked {
                                                out.enter_sub = Some(c.id);
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // 4. Components grouped by Category (folder hierarchy)
                        for cat in Cat::ALL {
                            let mut items: Vec<(&omp::model::Component, &'static omp::library::CompDef)> = project
                                .components
                                .iter()
                                .filter(|c| c.sub.is_none() && comp_matches_search(c, project, &query_lc))
                                .filter_map(|c| library::def(&c.kind).filter(|d| d.cat == cat).map(|d| (c, d)))
                                .collect();
                            if items.is_empty() {
                                continue;
                            }
                            items.sort_by(|a, b| a.0.name.to_lowercase().cmp(&b.0.name.to_lowercase()).then_with(|| a.0.id.cmp(&b.0.id)));
                            any_shown = true;

                            let fid = egui::Id::unique(("mt_cat", doc_id, cat));
                            let open = folder_open_state(ctx, fid, true, auto_expand);
                            let folder_col = items
                                .first()
                                .map(|(c, d)| super::canvas::comp_color_and_tag(canvas.color_mode, c, d, project, issues, dark).0)
                                .unwrap_or_else(|| ui.visuals().weak_text_color());
                            let cnt = format!("{}", items.len());
                            let fr = tree_row(
                                ui,
                                0,
                                Some(open),
                                ic::FOLDER_OPEN,
                                folder_col,
                                cat_short_name(cat),
                                Some(&cnt),
                                false,
                                false,
                                None,
                                false,
                                Some(cat.name()),
                            );
                            if fr.toggled || fr.clicked {
                                toggle_folder(ctx, fid, open);
                            }
                            if open {
                                for (c, def) in items {
                                    let sel = canvas.selected == Some(Selection::Comp(c.id)) || canvas.multi.contains(&c.id);
                                    let geom_aid = c.geom.as_ref().map(|g| g.asset_id);
                                    let mut tip = if let Some(aid) = geom_aid {
                                        let gname = project.geometry(aid).map(|a| a.name.as_str()).unwrap_or("geometry");
                                        format!("{} ({}) · Geometry: {gname}\nClick to select · Double-click to center · Cube icon edits geometry", def.name, def.dim.short())
                                    } else {
                                        format!("{} ({})\nClick to select · Double-click to center on map", def.name, def.dim.short())
                                    };
                                    if let Some((_, msgs)) = comp_issue.get(&c.id) {
                                        for m in msgs {
                                            tip.push_str(&format!("\n• {m}"));
                                        }
                                    }
                                    let cr = tree_row(
                                        ui,
                                        1,
                                        None,
                                        icons::kind(def.kind),
                                        super::canvas::comp_color_and_tag(canvas.color_mode, c, def, project, issues, dark).0,
                                        &c.name,
                                        None,
                                        sel,
                                        true,
                                        comp_issue.get(&c.id).map(|x| x.0),
                                        geom_aid.is_some(),
                                        Some(&tip),
                                    );
                                    if cr.geom_clicked
                                        && let Some(aid) = geom_aid
                                    {
                                        out.open_geom = Some(aid);
                                    } else if cr.double_clicked {
                                        canvas.selected = Some(Selection::Comp(c.id));
                                        canvas.props_open = true;
                                        canvas.multi.clear();
                                        canvas.focus_comp = Some(c.id);
                                        canvas.focus_if_offscreen = false;
                                    } else if cr.clicked {
                                        canvas.selected = Some(Selection::Comp(c.id));
                                        canvas.props_open = true;
                                        canvas.multi.clear();
                                        canvas.focus_comp = Some(c.id);
                                        canvas.focus_if_offscreen = true;
                                    }
                                }
                            }
                        }

                        // 5. Connections folder (default collapsed unless searching matches a connection)
                        let matching_conns: Vec<(usize, String, String)> = project
                            .connections
                            .iter()
                            .enumerate()
                            .filter_map(|(ci, conn)| {
                                let na = project.comp(conn.a.comp).map(|c| c.name.as_str()).unwrap_or("?");
                                let nb = project.comp(conn.b.comp).map(|c| c.name.as_str()).unwrap_or("?");
                                let lbl = format!("{na} — {nb}");
                                let tip = format!("{na}.{} ↔ {nb}.{}", conn.a.interface, conn.b.interface);
                                if !searching
                                    || lbl.to_lowercase().contains(&query_lc)
                                    || tip.to_lowercase().contains(&query_lc)
                                {
                                    Some((ci, lbl, tip))
                                } else {
                                    None
                                }
                            })
                            .collect();
                        if !matching_conns.is_empty() {
                            any_shown = true;
                            let fid = egui::Id::unique(("mt_conns", doc_id));
                            let open = folder_open_state(ctx, fid, false, auto_expand);
                            let cnt = format!("{}", matching_conns.len());
                            let fr = tree_row(
                                ui,
                                0,
                                Some(open),
                                ic::LINK,
                                ui.visuals().weak_text_color(),
                                "Connections",
                                Some(&cnt),
                                false,
                                false,
                                None,
                                false,
                                Some("Connections wired between components at this level"),
                            );
                            if fr.toggled || fr.clicked {
                                toggle_folder(ctx, fid, open);
                            }
                            if open {
                                for (ci, lbl, tip) in matching_conns {
                                    let sel = canvas.selected == Some(Selection::Conn(ci));
                                    let cr = tree_row(
                                        ui,
                                        1,
                                        None,
                                        ic::LINK,
                                        ui.visuals().weak_text_color(),
                                        &lbl,
                                        None,
                                        sel,
                                        true,
                                        None,
                                        false,
                                        Some(&tip),
                                    );
                                    if cr.clicked || cr.double_clicked {
                                        canvas.selected = Some(Selection::Conn(ci));
                                        canvas.props_open = true;
                                        canvas.multi.clear();
                                    }
                                }
                            }
                        }

                        // 6. Notes folder (if any)
                        let matching_notes: Vec<(usize, String, String)> = project
                            .notes
                            .iter()
                            .enumerate()
                            .filter_map(|(ni, n)| {
                                let first_line = n.text.lines().next().unwrap_or("Note").trim();
                                let lbl = if first_line.is_empty() { "Note" } else { first_line };
                                if !searching || n.text.to_lowercase().contains(&query_lc) {
                                    let full = n.text.trim();
                                    let tip = if full.is_empty() {
                                        "Empty note — click to select and edit".to_string()
                                    } else {
                                        format!("{full}\n\nClick to select and edit")
                                    };
                                    Some((ni, lbl.to_string(), tip))
                                } else {
                                    None
                                }
                            })
                            .collect();
                        if !matching_notes.is_empty() {
                            any_shown = true;
                            let fid = egui::Id::unique(("mt_notes", doc_id));
                            let open = folder_open_state(ctx, fid, false, auto_expand);
                            let cnt = format!("{}", matching_notes.len());
                            let fr = tree_row(
                                ui,
                                0,
                                Some(open),
                                ic::EDIT,
                                ui.visuals().weak_text_color(),
                                "Notes",
                                Some(&cnt),
                                false,
                                false,
                                None,
                                false,
                                Some("Text annotations placed on the Model Map"),
                            );
                            if fr.toggled || fr.clicked {
                                toggle_folder(ctx, fid, open);
                            }
                            if open {
                                for (ni, lbl, tip) in matching_notes {
                                    let sel = canvas.selected == Some(Selection::Note(ni));
                                    let nr = tree_row(
                                        ui,
                                        1,
                                        None,
                                        ic::EDIT,
                                        ui.visuals().weak_text_color(),
                                        &lbl,
                                        None,
                                        sel,
                                        true,
                                        None,
                                        false,
                                        Some(&tip),
                                    );
                                    if nr.clicked || nr.double_clicked {
                                        canvas.selected = Some(Selection::Note(ni));
                                        canvas.props_open = true;
                                        canvas.multi.clear();
                                    }
                                }
                            }
                        }

                        if !any_shown {
                            ui.add_space(6.0);
                            ui.vertical_centered(|ui| {
                                if searching {
                                    ui.label(RichText::new("No matching components").small().weak());
                                    if ui.small_button("Clear search").clicked() {
                                        canvas.search.clear();
                                    }
                                } else {
                                    ui.label(RichText::new("Empty model map").small().weak());
                                }
                            });
                        }
                    });
            });
        });

    out
}

/// Maps a component definition's category to our unified visual [`theme::Category`].
fn map_category(cat: Cat) -> theme::Category {
    match cat {
        Cat::Rigid | Cat::Vehicle => theme::Category::Body,
        Cat::Flexible => theme::Category::Flexible,
        Cat::Connection | Cat::Valvetrain => theme::Category::Constraint,
        Cat::Boundary => theme::Category::Boundary,
        Cat::Analysis => theme::Category::Analysis,
        Cat::Cfd | Cat::Gas | Cat::Refrigeration | Cat::Hydraulics | Cat::Thermal | Cat::Chemistry => {
            theme::Category::Drive
        }
        Cat::Electric | Cat::Magnetic => theme::Category::Control,
    }
}

fn cat_group_name(cat: theme::Category) -> &'static str {
    match cat {
        theme::Category::Body => "Bodies & parts",
        theme::Category::Flexible => "Flexible / FEA",
        theme::Category::Constraint => "Joints & constraints",
        theme::Category::Drive => "Thermal, fluids & drives",
        theme::Category::Boundary => "Loads & boundaries",
        theme::Category::Analysis => "Probes & analysis",
        theme::Category::Control => "Electrical & control",
    }
}

/// Unified persistent Project Tree (`264 px`) shown on the left across all 6 workspaces.
///
/// - Over canvas views (`Geometry`, `Model`, `Results 3D`, `Live`) with `PanelLayout::Floating`:
///   floats inside `stage_rect` with a subtle card shadow (so canvases bleed to the window edge).
/// - Beside page views (`Study`, `Optimize`, `Results` plots/tables) or when `PanelLayout::Docked`:
///   docks flush along the left edge (`egui::Panel::left`).
/// - Automatically collapses when viewport width `< 1240 px`, leaving a floating `"Project"` toggle
///   pill over canvases or a `40 px` rail beside pages.
pub fn show_project_tree(
    ui: &mut egui::Ui,
    d: &mut super::doc::Doc,
    open: &mut bool,
    auto_closed: &mut bool,
    is_canvas: bool,
    actions: &mut Vec<super::ribbon::RibbonAction>,
) -> TreeOut {
    use super::ribbon::{ActiveSheet, GeomSubView, InspectorPage, ModelSubView, OptSubView, RibbonAction, StudySubView, Workspace};
    let mut out = TreeOut::default();
    let ctx = ui.ctx().clone();
    let dark = ui.visuals().dark_mode;
    let win_w = ctx.content_rect().width();

    // Auto-collapse below 1240 px; restore automatically when widened back.
    if win_w < 1240.0 {
        if *open {
            *open = false;
            *auto_closed = true;
        }
    } else if *auto_closed {
        *open = true;
        *auto_closed = false;
    }

    let floating = is_canvas && theme::prefs().tree_layout == theme::PanelLayout::Floating;
    let search_id = egui::Id::unique(("proj_tree_search", d.id));
    if !ctx.egui_wants_keyboard_input()
        && ctx.input_mut(|i| i.consume_shortcut(&egui::KeyboardShortcut::new(egui::Modifiers::COMMAND, egui::Key::F)))
    {
        *open = true;
        *auto_closed = false;
        ctx.memory_mut(|m| m.request_focus(search_id));
    }

    if !*open {
        if floating {
            // Compact floating "Project" toggle pill at top-left of workspace stage.
            let stage_top = ui.available_rect_before_wrap().top();
            egui::Area::new(egui::Id::unique(("proj_tree_pill", d.id)))
                .order(egui::Order::Middle)
                .fixed_pos(Pos2::new(10.0, stage_top + 10.0))
                .show(&ctx, |ui| {
                    egui::Frame::new()
                        .fill(theme::panel_fill(dark))
                        .stroke(Stroke::new(1.0, theme::border_default(dark)))
                        .corner_radius(theme::r_md())
                        .shadow(theme::shadow_ctl(dark))
                        .inner_margin(egui::Margin::symmetric(8, 4))
                        .show(ui, |ui| {
                            if ui
                                .add(
                                    egui::Button::new((
                                        icons::atom_colored(ic::MAP, 14.0, theme::accent(dark)),
                                        theme::medium("Project").size(12.0),
                                    ))
                                    .frame_when_inactive(false),
                                )
                                .on_hover_text("Expand Project Tree (⌘/Ctrl+F)")
                                .clicked()
                            {
                                *open = true;
                                *auto_closed = false;
                            }
                        });
                });
        } else {
            // 40 px docked collapse rail beside page views.
            egui::Panel::left(egui::Id::unique("proj_tree_rail"))
                .exact_size(40.0)
                .resizable(false)
                .show_separator_line(true)
                .frame(egui::Frame::new().fill(theme::panel_fill(dark)).inner_margin(egui::Margin::symmetric(4, 8)))
                .show(ui, |ui| {
                    ui.vertical_centered(|ui| {
                        if ui
                            .add(
                                egui::Button::new(icons::atom_colored(ic::MAP, 16.0, theme::accent(dark)))
                                    .frame_when_inactive(false)
                                    .min_size(Vec2::splat(28.0)),
                            )
                            .on_hover_text("Expand Project Tree (⌘/Ctrl+F)")
                            .clicked()
                        {
                            *open = true;
                            *auto_closed = false;
                        }
                    });
                });
        }
        return out;
    }

    let mut body = |ui: &mut egui::Ui| {
        // Header row: "Project" + `+` quick-add menu + collapse chevron
        ui.horizontal(|ui| {
            ui.label(theme::semibold("Project").size(12.5).color(theme::ink_primary(dark)));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add(
                        egui::Button::new(icons::atom_sized(ic::CHEVRON_LEFT, 13.0))
                            .frame_when_inactive(false)
                            .min_size(Vec2::splat(22.0)),
                    )
                    .on_hover_text("Collapse Project Tree")
                    .clicked()
                {
                    *open = false;
                    *auto_closed = false;
                }
                let add_btn = ui
                    .add(
                        egui::Button::new(icons::atom_sized(ic::PLUS, 13.0))
                            .frame_when_inactive(false)
                            .min_size(Vec2::splat(22.0)),
                    )
                    .on_hover_text("Quick add to project");
                egui::Popup::menu(&add_btn).show(|ui| {
                    if ui.add(icons::button(ic::LIBRARY, "Add component…")).clicked() {
                        actions.push(RibbonAction::SwitchWorkspace(Workspace::Model));
                        actions.push(RibbonAction::ToggleInspector(InspectorPage::Library));
                        ui.close();
                    }
                    if ui.add(icons::button(super::icons::GEOM, "New / edit geometry…")).clicked() {
                        actions.push(RibbonAction::SwitchWorkspace(Workspace::Geometry));
                        ui.close();
                    }
                    if ui.add(icons::button(ic::BRUSH, "Materials…")).clicked() {
                        actions.push(RibbonAction::OpenSheet(ActiveSheet::Materials));
                        ui.close();
                    }
                    if ui.add(icons::button(ic::CASES, "Add study case")).clicked() {
                        actions.push(RibbonAction::AddCase);
                        ui.close();
                    }
                });
            });
        });
        ui.add_space(4.0);

        // Filter bar (Cmd/Ctrl+F)
        ui.horizontal(|ui| {
            let te_w = (ui.available_width() - if d.canvas.search.is_empty() { 0.0 } else { 22.0 }).max(80.0);
            ui.add(
                egui::TextEdit::singleline(&mut d.canvas.search)
                    .id(search_id)
                    .hint_text("Filter project…")
                    .desired_width(te_w),
            );
            if !d.canvas.search.is_empty()
                && ui
                    .add(egui::Button::new(icons::atom_sized(ic::CLOSE, 11.0)).frame_when_inactive(false))
                    .on_hover_text("Clear filter")
                    .clicked()
            {
                d.canvas.search.clear();
            }
        });
        ui.add_space(4.0);

        let query_lc = d.canvas.search.trim().to_lowercase();
        let searching = !query_lc.is_empty();
        let issues = &d.issues;
        let mut comp_issue: HashMap<u32, bool> = HashMap::new();
        for iss in issues {
            if let Some(cid) = iss.comp {
                let e = comp_issue.entry(cid).or_insert(false);
                if iss.error {
                    *e = true;
                }
            }
        }

        egui::ScrollArea::vertical()
            .id_salt(("proj_tree_scroll", d.id))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 1.0;

                // 1) Geometry
                let geom_count = d.project.geometries.len() + d.project.assemblies.len();
                let fid_g = egui::Id::unique(("pt_geom", d.id));
                let g_open = folder_open_state(&ctx, fid_g, geom_count > 0 && d.workspace == Workspace::Geometry, searching);
                let g_cnt = format!("{geom_count}");
                let gr = tree_row(
                    ui,
                    0,
                    Some(g_open),
                    super::icons::GEOM,
                    theme::category_color(theme::Category::Body, dark),
                    "Geometry",
                    Some(&g_cnt),
                    d.workspace == Workspace::Geometry && d.geom_editor.selected_asset.is_none(),
                    false,
                    None,
                    false,
                    Some("CAD parts, assemblies, and finite-element meshes"),
                );
                if gr.toggled {
                    toggle_folder(&ctx, fid_g, g_open);
                } else if gr.clicked {
                    actions.push(RibbonAction::SwitchWorkspace(Workspace::Geometry));
                }
                if g_open {
                    for g in &d.project.geometries {
                        if searching && !g.name.to_lowercase().contains(&query_lc) {
                            continue;
                        }
                        let dim_s = match g.dim {
                            GeomDim::D1 => "1D",
                            GeomDim::D2 => "2D",
                            GeomDim::D3 => "3D",
                        };
                        let sel = d.workspace == Workspace::Geometry && d.geom_editor.selected_asset == Some(g.id);
                        let rr = tree_row(
                            ui,
                            1,
                            None,
                            ic::CUBE,
                            theme::category_color(theme::Category::Body, dark),
                            &g.name,
                            Some(dim_s),
                            sel,
                            false,
                            None,
                            false,
                            Some("Open in Geometry workspace"),
                        );
                        if rr.clicked || rr.double_clicked {
                            out.open_geom = Some(g.id);
                            actions.push(RibbonAction::SetGeomSub(GeomSubView::Cad));
                        }
                    }
                    for asm in &d.project.assemblies {
                        if searching && !asm.name.to_lowercase().contains(&query_lc) {
                            continue;
                        }
                        let rr = tree_row(
                            ui,
                            1,
                            None,
                            ic::ASSEMBLY,
                            theme::category_color(theme::Category::Body, dark),
                            &asm.name,
                            Some("Asm"),
                            false,
                            false,
                            None,
                            false,
                            Some("Open CAD assembly"),
                        );
                        if rr.clicked || rr.double_clicked {
                            actions.push(RibbonAction::SetGeomSub(GeomSubView::Assembly));
                        }
                    }
                }

                // 2) Materials
                let mat_cnt = format!("{}", d.project.materials.len());
                let fid_m = egui::Id::unique(("pt_mats", d.id));
                let m_open = folder_open_state(&ctx, fid_m, false, searching);
                let mr = tree_row(
                    ui,
                    0,
                    Some(m_open),
                    ic::BRUSH,
                    theme::category_color(theme::Category::Drive, dark),
                    "Materials",
                    Some(&mat_cnt),
                    false,
                    false,
                    None,
                    false,
                    Some("Project materials and properties"),
                );
                if mr.toggled {
                    toggle_folder(&ctx, fid_m, m_open);
                } else if mr.clicked {
                    actions.push(RibbonAction::OpenSheet(ActiveSheet::Materials));
                }
                if m_open {
                    for mat in &d.project.materials {
                        if searching && !mat.name.to_lowercase().contains(&query_lc) {
                            continue;
                        }
                        let rr = tree_row(
                            ui,
                            1,
                            None,
                            ic::BRUSH,
                            theme::ink_secondary(dark),
                            &mat.name,
                            None,
                            false,
                            false,
                            None,
                            false,
                            Some("Edit material in Materials sheet"),
                        );
                        if rr.clicked || rr.double_clicked {
                            actions.push(RibbonAction::OpenSheet(ActiveSheet::Materials));
                        }
                    }
                }

                // 3) Components grouped by visual Category
                let mut by_cat: std::collections::BTreeMap<u8, (theme::Category, Vec<u32>)> = std::collections::BTreeMap::new();
                for c in &d.project.components {
                    if searching && !comp_matches_search(c, &d.project, &query_lc) {
                        continue;
                    }
                    let vc = library::def(&c.kind).map(|def| map_category(def.cat)).unwrap_or(theme::Category::Body);
                    by_cat.entry(vc as u8).or_insert_with(|| (vc, Vec::new())).1.push(c.id);
                }
                let comp_total: usize = by_cat.values().map(|(_, v)| v.len()).sum();
                let fid_c = egui::Id::unique(("pt_comps", d.id));
                let c_open = folder_open_state(&ctx, fid_c, true, searching);
                let c_cnt = format!("{comp_total}");
                let cr = tree_row(
                    ui,
                    0,
                    Some(c_open),
                    ic::MAP,
                    theme::accent(dark),
                    "Components",
                    Some(&c_cnt),
                    false,
                    false,
                    None,
                    false,
                    Some("Model components grouped by role"),
                );
                if cr.toggled || cr.clicked {
                    toggle_folder(&ctx, fid_c, c_open);
                }
                if c_open {
                    for (cat_key, (vcat, ids)) in by_cat {
                        let cat_col = theme::category_color(vcat, dark);
                        let cat_fid = egui::Id::unique(("pt_cat", d.id, cat_key));
                        let cat_open = folder_open_state(&ctx, cat_fid, true, searching);
                        let g_cnt = format!("{}", ids.len());
                        let g_err = ids.iter().filter_map(|id| comp_issue.get(id)).fold(None, |acc, &e| {
                            Some(acc.unwrap_or(false) || e)
                        });
                        let cat_r = tree_row(
                            ui,
                            1,
                            Some(cat_open),
                            ic::CUBE,
                            cat_col,
                            cat_group_name(vcat),
                            Some(&g_cnt),
                            false,
                            false,
                            g_err,
                            false,
                            None,
                        );
                        if cat_r.toggled || cat_r.clicked {
                            toggle_folder(&ctx, cat_fid, cat_open);
                        }
                        if cat_open {
                            for cid in ids {
                                let Some(c) = d.project.comp(cid) else { continue };
                                let sel = d.canvas.selected == Some(Selection::Comp(cid));
                                let has_geom = c.geom.is_some();
                                let row = tree_row(
                                    ui,
                                    2,
                                    None,
                                    super::icons::kind(&c.kind),
                                    cat_col,
                                    &c.name,
                                    None,
                                    sel,
                                    false,
                                    comp_issue.get(&cid).copied(),
                                    has_geom,
                                    library::def(&c.kind).map(|def| def.name),
                                );
                                if row.geom_clicked {
                                    if let Some(g) = &c.geom {
                                        out.open_geom = Some(g.asset_id);
                                    }
                                } else if row.double_clicked && c.sub.is_some() {
                                    out.enter_sub = Some(cid);
                                } else if row.clicked || row.double_clicked {
                                    d.canvas.selected = Some(Selection::Comp(cid));
                                    d.canvas.multi.clear();
                                    d.canvas.props_open = true;
                                    d.canvas.focus_comp = Some(cid);
                                    d.canvas.focus_if_offscreen = true;
                                    if d.workspace != Workspace::Model {
                                        actions.push(RibbonAction::SetModelSub(ModelSubView::Map));
                                    }
                                }
                            }
                        }
                    }
                }

                // 4) Connections (collapsed by default unless searching)
                let conn_cnt = format!("{}", d.project.connections.len());
                let fid_cn = egui::Id::unique(("pt_conns", d.id));
                let cn_open = folder_open_state(&ctx, fid_cn, false, searching);
                let cnr = tree_row(
                    ui,
                    0,
                    Some(cn_open),
                    ic::WIRE,
                    theme::ink_muted(dark),
                    "Connections",
                    Some(&conn_cnt),
                    false,
                    false,
                    None,
                    false,
                    Some("Physical and signal connections"),
                );
                if cnr.toggled || cnr.clicked {
                    toggle_folder(&ctx, fid_cn, cn_open);
                }
                if cn_open {
                    for (ci, conn) in d.project.connections.iter().enumerate() {
                        let na = d.project.comp(conn.a.comp).map(|c| c.name.as_str()).unwrap_or("?");
                        let nb = d.project.comp(conn.b.comp).map(|c| c.name.as_str()).unwrap_or("?");
                        let lbl = format!("{na} — {nb}");
                        if searching && !lbl.to_lowercase().contains(&query_lc) {
                            continue;
                        }
                        let sel = d.canvas.selected == Some(Selection::Conn(ci));
                        let rr = tree_row(
                            ui,
                            1,
                            None,
                            ic::LINK,
                            theme::ink_secondary(dark),
                            &lbl,
                            None,
                            sel,
                            false,
                            None,
                            false,
                            None,
                        );
                        if rr.clicked || rr.double_clicked {
                            d.canvas.selected = Some(Selection::Conn(ci));
                            d.canvas.props_open = true;
                            if d.workspace != Workspace::Model {
                                actions.push(RibbonAction::SetModelSub(ModelSubView::Map));
                            }
                        }
                    }
                }

                // 5) Study & Cases
                let cases_n = d.project.cases.cases.len().max(1);
                let st_cnt = format!("{cases_n}");
                let fid_st = egui::Id::unique(("pt_study", d.id));
                let st_open = folder_open_state(&ctx, fid_st, d.workspace == Workspace::Study, false);
                let str_row = tree_row(
                    ui,
                    0,
                    Some(st_open),
                    ic::SLIDERS,
                    theme::accent(dark),
                    "Study",
                    Some(&st_cnt),
                    d.workspace == Workspace::Study,
                    false,
                    None,
                    false,
                    Some("Solver, time span, and parametric cases"),
                );
                if str_row.toggled {
                    toggle_folder(&ctx, fid_st, st_open);
                } else if str_row.clicked {
                    actions.push(RibbonAction::SetStudySub(StudySubView::Run));
                }
                if st_open {
                    let s1 = tree_row(
                        ui,
                        1,
                        None,
                        ic::SLIDERS,
                        theme::ink_secondary(dark),
                        d.project.study.kind.name(),
                        None,
                        d.workspace == Workspace::Study && d.study_sub == StudySubView::Run,
                        false,
                        None,
                        false,
                        None,
                    );
                    if s1.clicked {
                        actions.push(RibbonAction::SetStudySub(StudySubView::Run));
                    }
                    for (ci, case) in d.project.cases.cases.iter().enumerate() {
                        let done = d.results.get(ci).is_some();
                        let tag = if done { "✓" } else if case.active { "○" } else { "–" };
                        let rr = tree_row(
                            ui,
                            1,
                            None,
                            ic::CASES,
                            if done { theme::success(dark) } else { theme::ink_secondary(dark) },
                            &case.name,
                            Some(tag),
                            d.workspace == Workspace::Study && d.study_sub == StudySubView::Cases,
                            false,
                            None,
                            false,
                            None,
                        );
                        if rr.clicked {
                            actions.push(RibbonAction::SetStudySub(StudySubView::Cases));
                        }
                    }
                }

                // 6) Optimization
                let has_opt = d.project.opt.as_ref().is_some_and(|o| !o.vars.is_empty());
                let opt_badge = if has_opt { Some("Ready") } else { None };
                let opt_r = tree_row(
                    ui,
                    0,
                    None,
                    super::icons::views::OPTIMIZE,
                    theme::category_color(theme::Category::Control, dark),
                    "Optimization",
                    opt_badge,
                    d.workspace == Workspace::Optimize,
                    false,
                    None,
                    false,
                    Some("Design exploration, optimization, and uncertainty"),
                );
                if opt_r.clicked {
                    actions.push(RibbonAction::SetOptSub(if d.opt_result.is_some() || !d.opt_results.is_empty() {
                        OptSubView::Designs
                    } else {
                        OptSubView::Problem
                    }));
                }

                // 7) Runs / Results
                let run_cnt = format!("{}", d.results.len());
                let fid_r = egui::Id::unique(("pt_runs", d.id));
                let r_open = folder_open_state(&ctx, fid_r, !d.results.is_empty() && d.workspace == Workspace::Results, false);
                let rr = tree_row(
                    ui,
                    0,
                    Some(r_open),
                    ic::CHART,
                    if d.results.is_empty() { theme::ink_muted(dark) } else { theme::success(dark) },
                    "Runs",
                    Some(&run_cnt),
                    d.workspace == Workspace::Results,
                    false,
                    None,
                    false,
                    Some("Completed simulation runs and result sets"),
                );
                if rr.toggled {
                    toggle_folder(&ctx, fid_r, r_open);
                } else if rr.clicked {
                    actions.push(RibbonAction::SwitchWorkspace(Workspace::Results));
                }
                if r_open {
                    for (ri, res) in d.results.iter().enumerate() {
                        let name = d
                            .project
                            .cases
                            .cases
                            .get(ri)
                            .map(|c| c.name.as_str())
                            .unwrap_or("Run");
                        let row = tree_row(
                            ui,
                            1,
                            None,
                            ic::CHECK,
                            theme::success(dark),
                            name,
                            Some(if res.error.is_some() { "err" } else { "ok" }),
                            d.workspace == Workspace::Results && d.rview.anim_case == ri,
                            false,
                            res.error.as_ref().map(|_| true),
                            false,
                            None,
                        );
                        if row.clicked {
                            d.rview.anim_case = ri;
                            actions.push(RibbonAction::SwitchWorkspace(Workspace::Results));
                        }
                    }
                }
            });
    };

    if floating {
        let stage_rect = ui.available_rect_before_wrap();
        let max_h = (stage_rect.height() - 24.0).max(180.0);
        egui::Area::new(egui::Id::unique(("proj_tree_float", d.id)))
            .order(egui::Order::Middle)
            .fixed_pos(Pos2::new(stage_rect.left() + 10.0, stage_rect.top() + 10.0))
            .show(&ctx, |ui| {
                floating_panel_frame(dark).show(ui, |ui| {
                    ui.set_width(theme::W_TREE - 16.0);
                    ui.set_max_height(max_h);
                    body(ui);
                });
            });
    } else {
        egui::Panel::left(egui::Id::unique("project_tree_docked"))
            .default_size(theme::W_TREE)
            .min_size(210.0)
            .max_size(340.0)
            .resizable(true)
            .show_separator_line(true)
            .frame(egui::Frame::new().fill(theme::panel_fill(dark)).inner_margin(egui::Margin::symmetric(8, 8)))
            .show(ui, |ui| {
                body(ui);
            });
    }

    out
}
