//! Reusable arrangement, sizing, draggable splitters, and panel visibility controls shared across
//! dedicated results viewers.
//!
//! State is stored per viewer ID in egui session memory so engineers can arrange panes
//! side-by-side or stacked, resize split ratios and card heights by dragging (double-click to
//! reset), hide or solo individual panels, adjust multi-column grid counts, and restore defaults
//! from the toolbar's `"Layout ▾"` popover.

use std::collections::BTreeMap;

use eframe::egui::{self, Align, Color32, CornerRadius, CursorIcon, Layout, Pos2, Rect, RichText, Sense, Stroke, Vec2};

use crate::app::{theme, viewkit};

/// Arrangement preference for viewers that display a diagram/primary pane alongside plots.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ArrangeMode {
    #[default]
    Auto,
    SideBySide,
    Stacked,
}

/// Declarative description of one toggleable panel inside a dedicated results viewer.
#[derive(Clone, Copy, Debug)]
pub struct PanelSpec {
    pub id: &'static str,
    pub label: &'static str,
    pub default_visible: bool,
}

impl PanelSpec {
    pub const fn new(id: &'static str, label: &'static str) -> Self {
        Self { id, label, default_visible: true }
    }

    pub const fn hidden_default(id: &'static str, label: &'static str) -> Self {
        Self { id, label, default_visible: false }
    }
}

/// Controls offered inside a viewer's `"Layout ▾"` popover.
#[derive(Clone, Copy, Debug)]
pub struct LayoutOpts {
    pub allow_arrange: bool,
    pub allow_columns: bool,
    pub allow_height: bool,
}

impl Default for LayoutOpts {
    fn default() -> Self {
        Self { allow_arrange: true, allow_columns: false, allow_height: true }
    }
}

/// Session-persisted layout customization for one results viewer.
#[derive(Clone, Debug, PartialEq)]
pub struct ViewerLayoutState {
    pub arrange: ArrangeMode,
    /// `0` = automatic responsive column count; `1..=3` = explicit column count.
    pub columns: u8,
    /// Global height multiplier for plots and resizable cards (`0.6..=2.0`).
    pub height_scale: f32,
    /// Saved horizontal split fractions keyed by split name (`0.15..=0.85`).
    pub splits: BTreeMap<String, f32>,
    /// Saved explicit card/plot heights keyed by card ID.
    pub card_heights: BTreeMap<String, f32>,
    /// Explicit per-panel visibility overrides (works for both default-on and default-off panels).
    pub visibility: BTreeMap<String, bool>,
    /// Optional single-panel solo focus ID.
    pub solo: Option<String>,
}

impl Default for ViewerLayoutState {
    fn default() -> Self {
        Self {
            arrange: ArrangeMode::Auto,
            columns: 0,
            height_scale: 1.0,
            splits: BTreeMap::new(),
            card_heights: BTreeMap::new(),
            visibility: BTreeMap::new(),
            solo: None,
        }
    }
}

impl ViewerLayoutState {
    pub fn is_panel_visible(&self, panel_id: &str, default_visible: bool) -> bool {
        if let Some(s) = self.solo.as_deref() {
            return s == panel_id;
        }
        self.visibility.get(panel_id).copied().unwrap_or(default_visible)
    }

    pub fn any_hidden(&self, panels: &[PanelSpec]) -> bool {
        self.solo.is_some() || panels.iter().any(|p| p.default_visible && !self.is_panel_visible(p.id, p.default_visible))
    }

    pub fn is_customized(&self) -> bool {
        self.arrange != ArrangeMode::Auto
            || self.columns != 0
            || (self.height_scale - 1.0).abs() > 1e-3
            || !self.splits.is_empty()
            || !self.card_heights.is_empty()
            || !self.visibility.is_empty()
            || self.solo.is_some()
    }
}

fn state_id(viewer_id: &str) -> egui::Id {
    egui::Id::unique("omp_viewer_layout").with(viewer_id)
}

fn row_h_id(viewer_id: &str, split_key: &str) -> egui::Id {
    egui::Id::unique("omp_viewer_split_h").with((viewer_id, split_key))
}

pub fn load(ctx: &egui::Context, viewer_id: &str) -> ViewerLayoutState {
    ctx.data(|d| d.get_temp::<ViewerLayoutState>(state_id(viewer_id))).unwrap_or_default()
}

pub fn save(ctx: &egui::Context, viewer_id: &str, state: ViewerLayoutState) {
    ctx.data_mut(|d| d.insert_temp(state_id(viewer_id), state));
}

pub fn reset(ctx: &egui::Context, viewer_id: &str) {
    ctx.data_mut(|d| d.remove::<ViewerLayoutState>(state_id(viewer_id)));
}

pub fn is_visible(ctx: &egui::Context, viewer_id: &str, panel_id: &str, default_visible: bool) -> bool {
    load(ctx, viewer_id).is_panel_visible(panel_id, default_visible)
}

pub fn set_visible(ctx: &egui::Context, viewer_id: &str, panel_id: &str, visible: bool) {
    let mut st = load(ctx, viewer_id);
    if visible && st.solo.as_deref().is_some_and(|s| s != panel_id) {
        st.solo = None;
    }
    st.visibility.insert(panel_id.to_string(), visible);
    save(ctx, viewer_id, st);
    ctx.request_repaint();
}

pub fn show_all(ctx: &egui::Context, viewer_id: &str) {
    let mut st = load(ctx, viewer_id);
    st.solo = None;
    st.visibility.clear();
    save(ctx, viewer_id, st);
    ctx.request_repaint();
}

pub fn grid_columns(ctx: &egui::Context, viewer_id: &str, count: usize, avail_w: f32, two_col_min_w: f32) -> usize {
    let st = load(ctx, viewer_id);
    let max_c = count.max(1);
    if (1..=3).contains(&st.columns) {
        return (st.columns as usize).min(max_c);
    }
    if count > 1 && avail_w >= two_col_min_w { 2 } else { 1 }
}

pub fn scaled_height(ctx: &egui::Context, viewer_id: &str, card_id: &str, base_h: f32, min_h: f32, max_h: f32) -> f32 {
    let st = load(ctx, viewer_id);
    if let Some(&h) = st.card_heights.get(card_id) {
        h.clamp(min_h, max_h)
    } else {
        (base_h * st.height_scale.clamp(0.6, 2.0)).clamp(min_h, max_h)
    }
}

pub fn split_ratio(ctx: &egui::Context, viewer_id: &str, split_key: &str, default_frac: f32) -> f32 {
    load(ctx, viewer_id)
        .splits
        .get(split_key)
        .copied()
        .unwrap_or(default_frac)
        .clamp(0.15, 0.85)
}

pub fn set_split_ratio(ctx: &egui::Context, viewer_id: &str, split_key: &str, frac: f32) {
    let mut st = load(ctx, viewer_id);
    st.splits.insert(split_key.to_string(), frac.clamp(0.15, 0.85));
    save(ctx, viewer_id, st);
}

pub fn clear_split_ratio(ctx: &egui::Context, viewer_id: &str, split_key: &str) {
    let mut st = load(ctx, viewer_id);
    st.splits.remove(split_key);
    save(ctx, viewer_id, st);
}

pub fn set_card_height(ctx: &egui::Context, viewer_id: &str, card_id: &str, h: f32, min_h: f32, max_h: f32) {
    let mut st = load(ctx, viewer_id);
    st.card_heights.insert(card_id.to_string(), h.clamp(min_h, max_h));
    save(ctx, viewer_id, st);
}

pub fn clear_card_height(ctx: &egui::Context, viewer_id: &str, card_id: &str) {
    let mut st = load(ctx, viewer_id);
    st.card_heights.remove(card_id);
    save(ctx, viewer_id, st);
}

/// Compact toolbar `"Layout ▾"` button + popover controlling arrangement, columns, plot size,
/// panel visibility, solo focus, and reset. Also shows a 1-click `"Show all"` chip when panels are
/// hidden or soloed.
pub fn layout_toolbar_button(ui: &mut egui::Ui, viewer_id: &str, panels: &[PanelSpec], opts: LayoutOpts) {
    let ctx = ui.ctx().clone();
    let mut st = load(&ctx, viewer_id);
    let shown = panels.iter().filter(|p| st.is_panel_visible(p.id, p.default_visible)).count();
    let total = panels.len();
    let any_hidden = st.any_hidden(panels);

    let btn_label = if let Some(solo_id) = st.solo.as_deref() {
        let lbl = panels.iter().find(|p| p.id == solo_id).map_or(solo_id, |p| p.label);
        format!("Layout · Solo: {lbl} ▾")
    } else if any_hidden && total > 0 {
        format!("Layout ({shown}/{total}) ▾")
    } else {
        "Layout ▾".to_string()
    };

    let custom = st.is_customized();
    let btn = ui
        .add(egui::Button::selectable(custom, btn_label))
        .on_hover_text("Arrange panels, adjust chart size, show/hide or solo diagrams, and reset layout");

    if any_hidden && ui.small_button("Show all").on_hover_text("Restore all hidden or soloed panels").clicked() {
        show_all(&ctx, viewer_id);
        st = load(&ctx, viewer_id);
    }

    let mut dirty = false;
    egui::Popup::from_toggle_button_response(&btn)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .show(|ui| {
            ui.set_min_width(250.0);
            let dark = ui.visuals().dark_mode;
            ui.spacing_mut().item_spacing.y = 6.0;

            if opts.allow_arrange {
                ui.label(RichText::new("Arrangement").small().strong().color(theme::ink_muted(dark)));
                let prev = st.arrange;
                viewkit::segmented(
                    ui,
                    &mut st.arrange,
                    &[
                        (ArrangeMode::Auto, "Auto"),
                        (ArrangeMode::SideBySide, "Side-by-side"),
                        (ArrangeMode::Stacked, "Stacked"),
                    ],
                );
                if st.arrange != prev {
                    dirty = true;
                }
            }

            if opts.allow_columns {
                ui.label(RichText::new("Grid columns").small().strong().color(theme::ink_muted(dark)));
                let prev = st.columns;
                viewkit::segmented(ui, &mut st.columns, &[(0u8, "Auto"), (1, "1"), (2, "2"), (3, "3")]);
                if st.columns != prev {
                    dirty = true;
                }
            }

            if opts.allow_height {
                ui.label(RichText::new("Plot / panel size").small().strong().color(theme::ink_muted(dark)));
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    for (lbl, v) in [("Compact", 0.75_f32), ("Normal", 1.0_f32), ("Tall", 1.35_f32)] {
                        let active = (st.height_scale - v).abs() < 0.02 && st.card_heights.is_empty();
                        if ui.selectable_label(active, lbl).clicked() {
                            st.height_scale = v;
                            st.card_heights.clear();
                            dirty = true;
                        }
                    }
                });
                let prev_s = st.height_scale;
                if ui
                    .add(egui::Slider::new(&mut st.height_scale, 0.6..=2.0).fixed_decimals(2).suffix("×"))
                    .changed()
                    && (st.height_scale - prev_s).abs() > 1e-4
                {
                    st.card_heights.clear();
                    dirty = true;
                }
            }

            if !panels.is_empty() {
                ui.separator();
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Panels").small().strong().color(theme::ink_muted(dark)));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if any_hidden && ui.small_button("Show all").clicked() {
                            st.solo = None;
                            st.visibility.clear();
                            dirty = true;
                        }
                    });
                });
                for p in panels {
                    let mut vis = st.is_panel_visible(p.id, p.default_visible);
                    let is_solo = st.solo.as_deref() == Some(p.id);
                    ui.horizontal(|ui| {
                        if ui.checkbox(&mut vis, p.label).changed() {
                            if vis && st.solo.as_deref().is_some_and(|s| s != p.id) {
                                st.solo = None;
                            }
                            st.visibility.insert(p.id.to_string(), vis);
                            dirty = true;
                        }
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let lbl = if is_solo { "Unsolo" } else { "Solo" };
                            if ui.add(egui::Button::selectable(is_solo, RichText::new(lbl).small())).clicked() {
                                st.solo = if is_solo { None } else { Some(p.id.to_string()) };
                                dirty = true;
                            }
                        });
                    });
                }
            }

            ui.separator();
            ui.horizontal(|ui| {
                if ui.add_enabled(st.is_customized(), egui::Button::new("Reset layout")).clicked() {
                    st = ViewerLayoutState::default();
                    dirty = true;
                }
                ui.label(RichText::new("Drag edges to resize").small().weak());
            });
        });

    if dirty {
        if st.is_customized() {
            save(&ctx, viewer_id, st);
        } else {
            reset(&ctx, viewer_id);
        }
        ctx.request_repaint();
    }
}

/// Renders two panes either side-by-side with a draggable vertical splitter bar or stacked
/// vertically, automatically hiding the splitter when one pane is hidden or returning a hint when
/// both are hidden.
#[allow(clippy::too_many_arguments)]
pub fn split_horizontal<FL, FR>(
    ui: &mut egui::Ui,
    viewer_id: &str,
    split_key: &str,
    avail_w: f32,
    stack_below_w: f32,
    default_frac: f32,
    min_left: f32,
    min_right: f32,
    show_left: bool,
    show_right: bool,
    add_left: FL,
    add_right: FR,
) where
    FL: FnOnce(&mut egui::Ui, f32),
    FR: FnOnce(&mut egui::Ui, f32),
{
    if !show_left && !show_right {
        ui.add_space(6.0);
        ui.label(RichText::new("All panels in this row are hidden — use Layout ▾ to restore.").small().weak());
        return;
    }
    if show_left && !show_right {
        add_left(ui, avail_w);
        return;
    }
    if !show_left && show_right {
        add_right(ui, avail_w);
        return;
    }

    let ctx = ui.ctx().clone();
    let st = load(&ctx, viewer_id);
    let side_by_side = match st.arrange {
        ArrangeMode::SideBySide => avail_w >= (min_left + min_right + 12.0).min(avail_w + 1.0) && avail_w >= 420.0,
        ArrangeMode::Stacked => false,
        ArrangeMode::Auto => avail_w >= stack_below_w,
    };

    if !side_by_side {
        add_left(ui, avail_w);
        ui.add_space(theme::SP_SM);
        add_right(ui, avail_w);
        return;
    }

    let gap = 10.0_f32;
    let usable = (avail_w - gap).max(120.0);
    let eff_min_l = min_left.min(usable * 0.45);
    let eff_min_r = min_right.min(usable * 0.45);
    let frac = st.splits.get(split_key).copied().unwrap_or(default_frac).clamp(0.15, 0.85);
    let left_w = (usable * frac).clamp(eff_min_l, (usable - eff_min_r).max(eff_min_l));
    let right_w = (usable - left_w).max(eff_min_r);
    let prev_h = ctx.data(|d| d.get_temp::<f32>(row_h_id(viewer_id, split_key))).unwrap_or(260.0).max(120.0);
    let dark = ui.visuals().dark_mode;

    let mut measured_h = 0.0_f32;
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;

        let left_out = ui.allocate_ui_with_layout(Vec2::new(left_w, 0.0), Layout::top_down(Align::Min), |ui| {
            ui.set_width(left_w);
            ui.set_max_width(left_w);
            add_left(ui, left_w);
        });
        measured_h = measured_h.max(left_out.response.rect.height());

        // Interactive draggable divider between left and right panes
        let (sep_rect, sep_resp) = ui.allocate_exact_size(Vec2::new(gap, prev_h), Sense::click_and_drag());
        let active = sep_resp.hovered() || sep_resp.dragged();
        if active {
            ui.ctx().set_cursor_icon(CursorIcon::ResizeHorizontal);
        }
        let grip_col = if sep_resp.dragged() {
            theme::accent(dark)
        } else if sep_resp.hovered() {
            theme::border_strong(dark)
        } else {
            theme::border_subtle(dark).gamma_multiply(0.85)
        };
        let cx = sep_rect.center().x;
        if active {
            let line_r = Rect::from_center_size(sep_rect.center(), Vec2::new(2.0, (prev_h - 16.0).max(40.0)));
            ui.painter().rect_filled(line_r, CornerRadius::same(1), grip_col.gamma_multiply(0.65));
        }
        // Subtle 3-dot grip centered vertically
        let cy = sep_rect.center().y;
        for dy in [-7.0_f32, 0.0, 7.0] {
            ui.painter().circle_filled(Pos2::new(cx, cy + dy), if active { 2.0 } else { 1.4 }, grip_col);
        }
        if sep_resp.dragged() {
            let next_left = (left_w + sep_resp.drag_delta().x).clamp(eff_min_l, (usable - eff_min_r).max(eff_min_l));
            set_split_ratio(&ctx, viewer_id, split_key, next_left / usable);
            ctx.request_repaint();
        }
        if sep_resp.double_clicked() {
            clear_split_ratio(&ctx, viewer_id, split_key);
            ctx.request_repaint();
        }
        sep_resp.on_hover_text("Drag to resize split · Double-click to reset");

        let right_out = ui.allocate_ui_with_layout(Vec2::new(right_w, 0.0), Layout::top_down(Align::Min), |ui| {
            ui.set_width(right_w);
            ui.set_max_width(right_w);
            add_right(ui, right_w);
        });
        measured_h = measured_h.max(right_out.response.rect.height());
    });

    if measured_h > 40.0 && (measured_h - prev_h).abs() > 1.5 {
        ctx.data_mut(|d| d.insert_temp(row_h_id(viewer_id, split_key), measured_h));
    }
}

/// Horizontal bottom-edge resize handle for a card or plot row. Drag vertically to set an explicit
/// height; double-click to clear the override and return to `default_h`.
pub fn resize_height_handle(
    ui: &mut egui::Ui,
    viewer_id: &str,
    card_id: &str,
    cur_h: f32,
    default_h: f32,
    min_h: f32,
    max_h: f32,
) {
    let w = ui.available_width().max(40.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 8.0), Sense::click_and_drag());
    let active = resp.hovered() || resp.dragged();
    let dark = ui.visuals().dark_mode;
    if active {
        ui.ctx().set_cursor_icon(CursorIcon::ResizeVertical);
    }
    let pill_col = if resp.dragged() {
        theme::accent(dark)
    } else if resp.hovered() {
        theme::border_strong(dark)
    } else {
        Color32::from_rgba_unmultiplied(theme::border_subtle(dark).r(), theme::border_subtle(dark).g(), theme::border_subtle(dark).b(), 120)
    };
    let pill = Rect::from_center_size(rect.center(), Vec2::new(if active { 48.0 } else { 32.0 }, if active { 3.0 } else { 2.0 }));
    ui.painter().rect_filled(pill, CornerRadius::same(2), pill_col);
    if active {
        ui.painter().line_segment(
            [Pos2::new(rect.left() + 8.0, rect.center().y), Pos2::new(rect.right() - 8.0, rect.center().y)],
            Stroke::new(1.0, pill_col.gamma_multiply(0.35)),
        );
    }
    if resp.dragged() {
        set_card_height(ui.ctx(), viewer_id, card_id, cur_h + resp.drag_delta().y, min_h, max_h);
        ui.ctx().request_repaint();
    }
    if resp.double_clicked() {
        let _ = default_h;
        clear_card_height(ui.ctx(), viewer_id, card_id);
        ui.ctx().request_repaint();
    }
    resp.on_hover_text("Drag to resize height · Double-click to reset");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visibility_and_solo_behave_for_both_defaults() {
        let mut st = ViewerLayoutState::default();
        assert!(st.is_panel_visible("plots", true));
        assert!(!st.is_panel_visible("waterfall", false));

        st.visibility.insert("plots".into(), false);
        st.visibility.insert("waterfall".into(), true);
        assert!(!st.is_panel_visible("plots", true));
        assert!(st.is_panel_visible("waterfall", false));

        st.solo = Some("smith".into());
        assert!(st.is_panel_visible("smith", true));
        assert!(!st.is_panel_visible("waterfall", false));
        assert!(!st.is_panel_visible("plots", true));
    }

    #[test]
    fn layout_state_helpers_clamp_and_reset() {
        let ctx = egui::Context::default();
        assert_eq!(grid_columns(&ctx, "t_grid", 4, 900.0, 760.0), 2);
        assert_eq!(grid_columns(&ctx, "t_grid", 4, 500.0, 760.0), 1);

        let mut st = load(&ctx, "t_grid");
        st.columns = 3;
        st.height_scale = 1.5;
        save(&ctx, "t_grid", st);
        assert_eq!(grid_columns(&ctx, "t_grid", 4, 500.0, 760.0), 3);
        assert_eq!(grid_columns(&ctx, "t_grid", 2, 900.0, 760.0), 2);
        assert!((scaled_height(&ctx, "t_grid", "c1", 200.0, 120.0, 260.0) - 260.0).abs() < 1e-4);

        set_card_height(&ctx, "t_grid", "c1", 180.0, 120.0, 400.0);
        assert!((scaled_height(&ctx, "t_grid", "c1", 200.0, 120.0, 400.0) - 180.0).abs() < 1e-4);

        set_split_ratio(&ctx, "t_grid", "s1", 0.99);
        assert!((split_ratio(&ctx, "t_grid", "s1", 0.5) - 0.85).abs() < 1e-4);

        reset(&ctx, "t_grid");
        assert!(!load(&ctx, "t_grid").is_customized());
        assert!((split_ratio(&ctx, "t_grid", "s1", 0.5) - 0.5).abs() < 1e-4);
    }
}
