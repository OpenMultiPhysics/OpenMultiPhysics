//! Painting helpers for 3D projected coils, 0D network symbols, device cross-sections, and plots.

use super::state::{PsiISeries, active_series_idx, bh_loop_area, place_label_rect};
use crate::app::theme as app_theme;
use crate::app::viewkit::{self, Hover, UnitSel, fmt2, theme};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Shape, Stroke, StrokeKind, Vec2,
};
use egui_plot::{LineStyle, PlotPoints, Points};
use omp::mag::viz::{CoreBhViz, MagCoil3dViz, MagDeviceFrame, MagDeviceViz, MagNetComp, ReluctanceBranchViz};
use wbm::render::Colormap;

pub(super) fn dashed_segment(painter: &egui::Painter, a: Pos2, b: Pos2, stroke: Stroke, dash: f32, gap: f32) {
    let d = b - a;
    let len = d.length();
    if len < 0.5 {
        return;
    }
    let dir = d / len;
    let step = (dash + gap).max(2.0);
    let mut s = 0.0f32;
    while s < len {
        let e = (s + dash).min(len);
        painter.line_segment([a + dir * s, a + dir * e], stroke);
        s += step;
    }
}

// =================================================================================================
// Painting Helpers: 3D Coils, 0D Symbols, Device Cross-Sections, B-H / ψ-i Plots, Breakdown Bars
// =================================================================================================

pub(super) fn paint_projected_coil3d(
    painter: &egui::Painter,
    bounds: Rect,
    coil: &MagCoil3dViz,
    na: usize,
    ua: usize,
    va: usize,
    plane_val: f32,
    axis_span: f32,
    zoom: f32,
    to_screen: &dyn Fn([f32; 2]) -> Pos2,
    dark: bool,
    pill_bg: Color32,
    tc: Color32,
    placed_labels: &mut Vec<Rect>,
) {
    let ax_n =
        (coil.axis[0] * coil.axis[0] + coil.axis[1] * coil.axis[1] + coil.axis[2] * coil.axis[2]).sqrt().max(1e-12);
    let ax = [coil.axis[0] / ax_n, coil.axis[1] / ax_n, coil.axis[2] / ax_n];
    let r_in = coil.radius.max(1e-4) as f32;
    let r_out = coil.r_outer.max(coil.radius * 1.12).max(r_in as f64 + 1e-4) as f32;
    let half_l = (0.5 * coil.length.max(coil.radius * 0.25)) as f32;
    let cu_stroke = app_theme::warn(dark);
    let cu_fill = cu_stroke.gamma_multiply(if dark { 0.48 } else { 0.35 });

    let cu = coil.center[ua] as f32;
    let cv = coil.center[va] as f32;
    let cn = coil.center[na] as f32;

    if ax[na].abs() > 0.72 {
        // Cut plane is roughly perpendicular to coil axis -> concentric rings
        let dist = (plane_val - cn).abs();
        let near = dist <= half_l + 0.15 * axis_span;
        let alpha = if near { 1.0 } else { 0.4 };
        let sp = to_screen([cu, cv]);
        painter.circle_stroke(sp, r_in * zoom, Stroke::new(1.8, cu_stroke.gamma_multiply(alpha)));
        painter.circle_stroke(sp, r_out * zoom, Stroke::new(1.8, cu_stroke.gamma_multiply(alpha)));
        let lcol = cu_stroke.gamma_multiply(alpha);
        let g = painter.layout_no_wrap(coil.name.clone(), FontId::proportional(app_theme::FONT_MIN), lcol);
        let desired = Rect::from_min_size(Pos2::new(sp.x + r_out * zoom + 4.0, sp.y - 0.5 * g.size().y), g.size());
        let lr = place_label_rect(desired, bounds, placed_labels);
        painter.rect_filled(lr.expand2(Vec2::new(3.0, 1.5)), CornerRadius::same(app_theme::R_SM), pill_bg);
        painter.galley(lr.min, g, lcol);
    } else {
        // Cut plane cuts across coil sides -> two copper cross-section blocks with ⊗ / ⊙
        let dist = (plane_val - cn).abs();
        if dist > r_out + 0.2 * axis_span {
            return;
        }
        let au = ax[ua] as f32;
        let av = ax[va] as f32;
        let alen = au.hypot(av).max(1e-6);
        let dir = [au / alen, av / alen];
        let perp = [-dir[1], dir[0]];
        for (side, sym) in [(-1.0f32, "⊗"), (1.0f32, "⊙")] {
            let corners = [
                [cu + perp[0] * side * r_in - dir[0] * half_l, cv + perp[1] * side * r_in - dir[1] * half_l],
                [cu + perp[0] * side * r_out - dir[0] * half_l, cv + perp[1] * side * r_out - dir[1] * half_l],
                [cu + perp[0] * side * r_out + dir[0] * half_l, cv + perp[1] * side * r_out + dir[1] * half_l],
                [cu + perp[0] * side * r_in + dir[0] * half_l, cv + perp[1] * side * r_in + dir[1] * half_l],
            ];
            let spts: Vec<Pos2> = corners.iter().map(|&p| to_screen(p)).collect();
            painter.add(Shape::convex_polygon(spts.clone(), cu_fill, Stroke::new(1.3, cu_stroke)));
            let mid =
                to_screen([cu + perp[0] * side * 0.5 * (r_in + r_out), cv + perp[1] * side * 0.5 * (r_in + r_out)]);
            painter.text(mid, Align2::CENTER_CENTER, sym, FontId::proportional(app_theme::FONT_MIN), tc);
        }
        let lbl_p = to_screen([cu + perp[0] * r_out, cv + perp[1] * r_out + dir[1] * half_l]);
        let g = painter.layout_no_wrap(coil.name.clone(), FontId::proportional(app_theme::FONT_MIN), cu_stroke);
        let desired = Rect::from_min_size(lbl_p + Vec2::new(4.0, -g.size().y), g.size());
        let lr = place_label_rect(desired, bounds, placed_labels);
        painter.rect_filled(lr.expand2(Vec2::new(3.0, 1.5)), CornerRadius::same(app_theme::R_SM), pill_bg);
        painter.galley(lr.min, g, cu_stroke);
    }
}

pub(super) fn format_branch_tip(ctx: &egui::Context, b: &ReluctanceBranchViz) -> String {
    let u_wb = UnitSel::get(ctx, "Wb");
    let u_b = UnitSel::get(ctx, "T");
    let u_h = UnitSel::get(ctx, "A/m");
    let u_e = UnitSel::get(ctx, "J");
    let u_f = UnitSel::get(ctx, "N");
    let flux_txt = if b.flux_im_wb.abs() > 1e-18 {
        viewkit::phasor_text([u_wb.v(b.flux_wb) as f32, u_wb.v(b.flux_im_wb) as f32], &u_wb.shown)
    } else {
        viewkit::fmt_unit(u_wb.v(b.flux_wb), &u_wb.shown)
    };
    let mut s = format!(
        "{} ({})\nΦ = {flux_txt}\nB = {} · H = {}\nW_m = {}",
        b.comp,
        b.kind,
        viewkit::fmt_unit(u_b.v(b.b_t), &u_b.shown),
        viewkit::fmt_unit(u_h.v(b.h_am), &u_h.shown),
        viewkit::fmt_unit(u_e.v(b.energy_j), &u_e.shown),
    );
    if b.force_n.abs() > 1e-9 {
        s.push_str(&format!("\nForce = {}", viewkit::fmt_unit(u_f.v(b.force_n), &u_f.shown)));
    }
    if b.kind == "mag_pm" || b.demagnetized {
        s.push_str(&format!(
            "\nDemag margin = {}{}",
            viewkit::fmt_pct(b.demag_margin_pct),
            if b.demagnetized { "  [DEMAGNETIZED]" } else { "" }
        ));
    }
    s
}

pub(super) fn format_device_tip(ctx: &egui::Context, dev: &MagDeviceViz, fr: &MagDeviceFrame) -> String {
    let u_i = UnitSel::get(ctx, "A");
    let u_v = UnitSel::get(ctx, "V");
    let u_wb = UnitSel::get(ctx, "Wb");
    let u_b = UnitSel::get(ctx, "T");
    let u_h = UnitSel::get(ctx, "A/m");
    let u_l = UnitSel::get(ctx, "H");
    let u_f = UnitSel::get(ctx, "N");
    let u_t = UnitSel::get(ctx, "N·m");
    let u_e = UnitSel::get(ctx, "J");
    let u_w = UnitSel::get(ctx, "W");
    let mut s = format!(
        "{} ({})\nI = {} · V = {}\nψ = {} · |B| = {}\nH = {} · L = {}\nW_m = {}",
        dev.comp,
        dev.kind.trim_start_matches("el_"),
        viewkit::fmt_unit(u_i.v(fr.current_a), &u_i.shown),
        viewkit::fmt_unit(u_v.v(fr.voltage_v), &u_v.shown),
        viewkit::fmt_unit(u_wb.v(fr.flux_wb), &u_wb.shown),
        viewkit::fmt_unit(u_b.v(fr.b_t.abs()), &u_b.shown),
        viewkit::fmt_unit(u_h.v(fr.h_am), &u_h.shown),
        viewkit::fmt_unit(u_l.v(fr.inductance_h), &u_l.shown),
        viewkit::fmt_unit(u_e.v(fr.energy_j), &u_e.shown),
    );
    if fr.force_n.abs() > 1e-9 {
        s.push_str(&format!("\nForce = {}", viewkit::fmt_unit(u_f.v(fr.force_n), &u_f.shown)));
    }
    if fr.torque_nm.abs() > 1e-9 {
        s.push_str(&format!("\nTorque = {}", viewkit::fmt_unit(u_t.v(fr.torque_nm), &u_t.shown)));
    }
    if fr.gap_m > 0.0 {
        s.push_str(&format!("\nAir gap = {}", viewkit::fmt_length(fr.gap_m)));
    }
    if fr.core_loss_w > 0.0 || fr.copper_loss_w > 0.0 {
        s.push_str(&format!(
            "\nLosses: core {} · Cu {}",
            viewkit::fmt_unit(u_w.v(fr.core_loss_w), &u_w.shown),
            viewkit::fmt_unit(u_w.v(fr.copper_loss_w), &u_w.shown),
        ));
    }
    s
}

pub(super) fn paint_mag_net_symbol(
    painter: &egui::Painter,
    c: &MagNetComp,
    r: Rect,
    br: Option<&ReluctanceBranchViz>,
    cm: &dyn Fn(f32) -> Color32,
    dark: bool,
    selected: bool,
    zoom: f32,
) {
    let (_, tc, wall) = theme(dark);
    let fill_base = if dark { Color32::from_gray(41) } else { Color32::from_rgb(238, 241, 246) };
    let border_col = if selected {
        app_theme::accent(dark)
    } else if br.is_some_and(|b| b.demagnetized) {
        app_theme::error(dark)
    } else {
        wall
    };
    let border_w = if selected { 2.4 } else { 1.4 };

    match c.kind.as_str() {
        "mag_mmf" => {
            painter.rect_filled(r, CornerRadius::same(6), fill_base);
            painter.rect_stroke(r, CornerRadius::same(6), Stroke::new(border_w, border_col), StrokeKind::Inside);
            // Coil winding loops + MMF arrow
            let cu = app_theme::warn(dark);
            let n_loops = 4;
            let x0 = r.left() + r.width() * 0.18;
            let x1 = r.right() - r.width() * 0.18;
            let step = (x1 - x0) / n_loops as f32;
            let rad = (step * 0.55).min(r.height() * 0.34);
            for i in 0..n_loops {
                let cx = x0 + (i as f32 + 0.5) * step;
                painter.circle_stroke(Pos2::new(cx, r.center().y - r.height() * 0.08), rad, Stroke::new(1.8, cu));
            }
            viewkit::arrow(
                painter,
                Pos2::new(x0, r.bottom() - r.height() * 0.2),
                Pos2::new(x1, r.bottom() - r.height() * 0.2),
                cu,
                1.5,
                5.0,
            );
            painter.text(
                Pos2::new(r.center().x, r.top() + 4.0),
                Align2::CENTER_TOP,
                "ℱ",
                FontId::proportional((11.0 * zoom.clamp(0.95, 1.3)).max(app_theme::FONT_MIN)),
                cu,
            );
        }
        "mag_core" => {
            let b_abs = br.map_or(0.0, |b| b.b_t.abs() as f32);
            let sat = (b_abs / 1.8).clamp(0.0, 1.0);
            let glow = viewkit::mix(fill_base, cm(b_abs), 0.25 + 0.45 * sat);
            painter.rect_filled(r, CornerRadius::same(3), glow);
            painter.rect_stroke(r, CornerRadius::same(3), Stroke::new(border_w, border_col), StrokeKind::Inside);
            // 3 parallel lamination bars
            let lam_col = app_theme::contrast_ink(glow).gamma_multiply(0.65);
            for f in [0.28f32, 0.50, 0.72] {
                let y = r.top() + f * r.height();
                painter.line_segment(
                    [Pos2::new(r.left() + 5.0, y), Pos2::new(r.right() - 5.0, y)],
                    Stroke::new(1.5, lam_col),
                );
            }
        }
        "mag_reluctance" => {
            painter.rect_filled(r, CornerRadius::same(4), fill_base.gamma_multiply(0.7));
            painter.rect_stroke(r, CornerRadius::same(4), Stroke::new(border_w, border_col), StrokeKind::Inside);
            // Two opposing pole faces separated by an air gap
            let pole_w = r.width() * 0.26;
            let pole_col = if dark { Color32::from_rgb(105, 118, 138) } else { Color32::from_rgb(120, 132, 150) };
            let left_pole = Rect::from_min_max(
                Pos2::new(r.left() + 4.0, r.top() + 5.0),
                Pos2::new(r.left() + 4.0 + pole_w, r.bottom() - 5.0),
            );
            let right_pole = Rect::from_min_max(
                Pos2::new(r.right() - 4.0 - pole_w, r.top() + 5.0),
                Pos2::new(r.right() - 4.0, r.bottom() - 5.0),
            );
            painter.rect_filled(left_pole, CornerRadius::same(2), pole_col);
            painter.rect_filled(right_pole, CornerRadius::same(2), pole_col);
            // Dashed flux lines across the air gap
            let gap_col = br.map(|b| cm(b.b_t.abs() as f32)).unwrap_or(tc);
            for f in [0.3f32, 0.5, 0.7] {
                let y = r.top() + f * r.height();
                dashed_segment(
                    painter,
                    Pos2::new(left_pole.right() + 2.0, y),
                    Pos2::new(right_pole.left() - 2.0, y),
                    Stroke::new(1.3, gap_col),
                    4.0,
                    3.0,
                );
            }
            if let Some(b) = br
                && b.force_n.abs() > 1e-6
            {
                let fy = r.center().y;
                viewkit::arrow(
                    painter,
                    Pos2::new(right_pole.center().x, fy),
                    Pos2::new(left_pole.right() + 3.0, fy),
                    app_theme::iface_active(dark),
                    1.8,
                    5.5,
                );
            }
        }
        "mag_pm" => {
            let mid_x = r.center().x;
            let n_rect = Rect::from_min_max(r.left_top(), Pos2::new(mid_x, r.bottom()));
            let s_rect = Rect::from_min_max(Pos2::new(mid_x, r.top()), r.right_bottom());
            let n_col = Color32::from_rgb(195, 58, 58);
            let s_col = Color32::from_rgb(52, 108, 198);
            painter.rect_filled(n_rect, CornerRadius::same(3), n_col);
            painter.rect_filled(s_rect, CornerRadius::same(3), s_col);
            painter.rect_stroke(r, CornerRadius::same(3), Stroke::new(border_w, border_col), StrokeKind::Inside);
            let fnt = FontId::proportional((11.0 * zoom.clamp(0.95, 1.3)).max(app_theme::FONT_MIN));
            painter.text(n_rect.center(), Align2::CENTER_CENTER, "N", fnt.clone(), app_theme::on_solid(n_col));
            painter.text(s_rect.center(), Align2::CENTER_CENTER, "S", fnt, app_theme::on_solid(s_col));
            if let Some(b) = br
                && (b.demagnetized || b.demag_margin_pct < 20.0)
            {
                let badge_col = if b.demagnetized { app_theme::error(dark) } else { app_theme::warn(dark) };
                let bp = Pos2::new(r.right() - 2.0, r.top() + 2.0);
                painter.circle_filled(bp, 7.5, badge_col);
                painter.text(
                    bp,
                    Align2::CENTER_CENTER,
                    "!",
                    FontId::proportional(app_theme::FONT_MIN),
                    app_theme::on_solid(badge_col),
                );
            }
        }
        "mag_flux_probe" => {
            let c0 = r.center();
            let rad = (r.width().min(r.height()) * 0.44).max(10.0);
            painter.circle_filled(c0, rad, fill_base);
            painter.circle_stroke(c0, rad, Stroke::new(border_w, border_col));
            painter.circle_stroke(c0, rad * 0.55, Stroke::new(1.2, app_theme::info(dark)));
            painter.line_segment(
                [c0 - Vec2::new(rad * 0.75, 0.0), c0 + Vec2::new(rad * 0.75, 0.0)],
                Stroke::new(1.0, tc.gamma_multiply(0.5)),
            );
            painter.line_segment(
                [c0 - Vec2::new(0.0, rad * 0.75), c0 + Vec2::new(0.0, rad * 0.75)],
                Stroke::new(1.0, tc.gamma_multiply(0.5)),
            );
            painter.circle_filled(c0, 3.0, app_theme::iface_active(dark));
        }
        "mag_ground" => {
            let c0 = r.center();
            let top = Pos2::new(c0.x, r.top() + 3.0);
            let bar_y = c0.y;
            let s = Stroke::new(border_w.max(1.8), border_col);
            painter.line_segment([top, Pos2::new(c0.x, bar_y)], s);
            let hw = r.width() * 0.38;
            painter.line_segment([Pos2::new(c0.x - hw, bar_y), Pos2::new(c0.x + hw, bar_y)], s);
            painter
                .line_segment([Pos2::new(c0.x - hw * 0.65, bar_y + 5.0), Pos2::new(c0.x + hw * 0.65, bar_y + 5.0)], s);
            painter.line_segment(
                [Pos2::new(c0.x - hw * 0.30, bar_y + 10.0), Pos2::new(c0.x + hw * 0.30, bar_y + 10.0)],
                s,
            );
        }
        _ => {
            painter.rect_filled(r, CornerRadius::same(4), fill_base);
            painter.rect_stroke(r, CornerRadius::same(4), Stroke::new(border_w, border_col), StrokeKind::Inside);
        }
    }
}

pub(super) fn paint_device_schematic(
    ctx: &egui::Context,
    painter: &egui::Painter,
    rect: Rect,
    dev: &MagDeviceViz,
    fr: &MagDeviceFrame,
    stamp: &str,
    dark: bool,
) {
    let (bg, tc, wall) = theme(dark);
    let pill_bg = app_theme::scrim_fill(dark);
    painter.rect_filled(rect, 4.0, bg);
    painter.rect_stroke(rect, 4.0, Stroke::new(1.0, wall.gamma_multiply(0.4)), StrokeKind::Inside);
    let painter = painter.with_clip_rect(rect);

    // Compute peak scaling values across device history
    let max_b = dev.frames.iter().map(|f| f.b_t.abs()).fold(1e-3f64, f64::max);
    let max_i = dev.frames.iter().map(|f| f.current_a.abs()).fold(1e-3f64, f64::max);
    let max_f = dev.frames.iter().map(|f| f.force_n.abs()).fold(1e-3f64, f64::max);
    let max_t = dev.frames.iter().map(|f| f.torque_nm.abs()).fold(1e-3f64, f64::max);
    let (min_gap, max_gap) = dev.frames.iter().fold((f64::INFINITY, 0.0f64), |(lo, hi), f| {
        if f.gap_m > 0.0 { (lo.min(f.gap_m), hi.max(f.gap_m)) } else { (lo, hi) }
    });
    let b_frac = (fr.b_t.abs() / max_b).clamp(0.0, 1.0) as f32;
    let i_frac = (fr.current_a.abs() / max_i).clamp(0.0, 1.0) as f32;
    let rgb = Colormap::Turbo.eval(b_frac as f64);
    let b_col = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
    let iron_base = if dark { Color32::from_gray(86) } else { Color32::from_rgb(138, 148, 164) };
    let iron_col = viewkit::mix(iron_base, b_col, 0.18 + 0.52 * b_frac);
    let cu_col = viewkit::mix(Color32::from_rgb(170, 96, 40), app_theme::warn(dark), i_frac);
    let cu_ink = app_theme::on_solid(cu_col);
    let force_col = app_theme::iface_active(dark);
    let gap_info_col = app_theme::info(dark);

    // Header title
    let title = format!("{} ({}) · {stamp}", dev.comp, dev.kind.trim_start_matches("el_"));
    painter.text(rect.left_top() + Vec2::new(10.0, 8.0), Align2::LEFT_TOP, title, FontId::proportional(13.0), tc);

    // Schematic area (left) and live callouts column (right, widened so labels/values never collide)
    let info_w = (rect.width() * 0.40).clamp(145.0, (rect.width() * 0.52).max(145.0));
    let draw_right = (rect.right() - info_w - 18.0).max(rect.left() + 110.0);
    let draw_r = Rect::from_min_max(
        Pos2::new(rect.left() + 10.0, rect.top() + 30.0),
        Pos2::new(draw_right, rect.bottom() - 10.0),
    );
    let info_r = Rect::from_min_max(
        Pos2::new(draw_r.right() + 10.0, rect.top() + 30.0),
        Pos2::new(rect.right() - 10.0, rect.bottom() - 10.0),
    );

    let draw_p = painter.with_clip_rect(draw_r);
    let u_b = UnitSel::get(ctx, "T");
    let u_f = UnitSel::get(ctx, "N");
    let u_t = UnitSel::get(ctx, "N·m");

    match dev.kind.as_str() {
        "el_solenoid" => {
            // Keep C-frame + plunger + force arrow comfortably inside draw_r
            let w = (draw_r.width() * 0.72).min(draw_r.height() * 1.45 * 0.80).max(60.0);
            let h = w * 0.62;
            let cx = draw_r.left() + draw_r.width() * 0.44;
            let cy = draw_r.center().y;
            let frame_r = Rect::from_center_size(Pos2::new(cx, cy), Vec2::new(w, h));
            let wall_t = (h * 0.16).max(10.0);

            // C-frame housing (top, bottom, left back-stop)
            let top_bar = Rect::from_min_max(frame_r.left_top(), Pos2::new(frame_r.right(), frame_r.top() + wall_t));
            let bot_bar =
                Rect::from_min_max(Pos2::new(frame_r.left(), frame_r.bottom() - wall_t), frame_r.right_bottom());
            let left_bar =
                Rect::from_min_max(frame_r.left_top(), Pos2::new(frame_r.left() + wall_t * 1.15, frame_r.bottom()));
            for bar in [top_bar, bot_bar, left_bar] {
                draw_p.rect_filled(bar, CornerRadius::same(2), iron_col);
                draw_p.rect_stroke(bar, CornerRadius::same(2), Stroke::new(1.2, wall), StrokeKind::Inside);
            }

            // Energizing coil windings (upper & lower blocks)
            let coil_h = (h * 0.17).max(11.0);
            let coil_l = left_bar.right() + 6.0;
            let coil_r = (frame_r.right() - 10.0).max(coil_l + 20.0);
            let top_coil = Rect::from_min_max(
                Pos2::new(coil_l, top_bar.bottom() + 3.0),
                Pos2::new(coil_r, top_bar.bottom() + 3.0 + coil_h),
            );
            let bot_coil = Rect::from_min_max(
                Pos2::new(coil_l, bot_bar.top() - 3.0 - coil_h),
                Pos2::new(coil_r, bot_bar.top() - 3.0),
            );
            for (cr, sym) in [(top_coil, "⊗"), (bot_coil, "⊙")] {
                draw_p.rect_filled(cr, CornerRadius::same(2), cu_col);
                draw_p.rect_stroke(cr, CornerRadius::same(2), Stroke::new(1.1, wall), StrokeKind::Inside);
                let n_turns = 5;
                let dx = cr.width() / n_turns as f32;
                for i in 0..n_turns {
                    draw_p.text(
                        Pos2::new(cr.left() + (i as f32 + 0.5) * dx, cr.center().y),
                        Align2::CENTER_CENTER,
                        sym,
                        FontId::proportional(app_theme::FONT_MIN),
                        cu_ink,
                    );
                }
            }

            // Sliding ferromagnetic plunger constrained strictly inside draw_r
            let gap_frac = if max_gap > min_gap + 1e-9 && fr.gap_m > 0.0 {
                ((fr.gap_m - min_gap) / (max_gap - min_gap)).clamp(0.0, 1.0) as f32
            } else if max_gap > 1e-9 {
                (fr.gap_m / max_gap).clamp(0.15, 1.0) as f32
            } else {
                0.5
            };
            let max_gap_px = (w * 0.22).max(14.0);
            let gap_px = 6.0 + gap_frac * max_gap_px;
            let pl_l = (left_bar.right() + gap_px).min(draw_r.right() - 48.0);
            let pl_r = (frame_r.right() + w * 0.10).min(draw_r.right() - 8.0).max(pl_l + 30.0);
            let pl_h = (bot_coil.top() - top_coil.bottom() - 8.0).max(16.0);
            let plunger = Rect::from_min_max(Pos2::new(pl_l, cy - 0.5 * pl_h), Pos2::new(pl_r, cy + 0.5 * pl_h));
            draw_p.rect_filled(plunger, CornerRadius::same(3), iron_col);
            draw_p.rect_stroke(
                plunger,
                CornerRadius::same(3),
                Stroke::new(1.5, tc.gamma_multiply(0.8)),
                StrokeKind::Inside,
            );
            draw_p.text(
                plunger.center(),
                Align2::CENTER_CENTER,
                "Plunger",
                FontId::proportional(app_theme::FONT_MIN),
                app_theme::contrast_ink(iron_col),
            );

            // Air gap dimension bracket
            let gy = cy - 0.5 * pl_h - 4.0;
            draw_p.line_segment([Pos2::new(left_bar.right(), gy), Pos2::new(pl_l, gy)], Stroke::new(1.3, gap_info_col));
            if fr.gap_m > 0.0 {
                let gtxt = format!("g={}", viewkit::fmt_length(fr.gap_m));
                let gg = draw_p.layout_no_wrap(gtxt, FontId::proportional(app_theme::FONT_MIN), gap_info_col);
                let gpos = Pos2::new(
                    (0.5 * (left_bar.right() + pl_l) - 0.5 * gg.size().x)
                        .clamp(draw_r.left() + 4.0, draw_r.right() - gg.size().x - 4.0),
                    (gy - gg.size().y - 2.0).max(draw_r.top() + 2.0),
                );
                let gr = Rect::from_min_size(gpos, gg.size());
                draw_p.rect_filled(gr.expand2(Vec2::new(3.0, 1.0)), CornerRadius::same(app_theme::R_SM), pill_bg);
                draw_p.galley(gpos, gg, gap_info_col);
            }

            // Flux loop arrows scaled by |B|
            if b_frac > 0.02 {
                let fc = b_col;
                let fw = 1.4 + 1.8 * b_frac;
                let top_y = top_bar.center().y;
                let bot_y = bot_bar.center().y;
                viewkit::arrow(&draw_p, Pos2::new(coil_l, top_y), Pos2::new(coil_r, top_y), fc, fw, 6.0);
                viewkit::arrow(&draw_p, Pos2::new(coil_r, bot_y), Pos2::new(coil_l, bot_y), fc, fw, 6.0);
                viewkit::arrow(&draw_p, Pos2::new(pl_l + 14.0, cy), Pos2::new(left_bar.right() - 2.0, cy), fc, fw, 6.0);
            }

            // EM pull force arrow — placed below frame inside draw_r so it never overflows into info_r
            if fr.force_n.abs() > 1e-6 {
                let f_frac = (fr.force_n.abs() / max_f).clamp(0.25, 1.0) as f32;
                let max_arrow = (draw_r.width() * 0.34).max(20.0);
                let flen = (18.0 + 34.0 * f_frac).min(max_arrow);
                let dir = if fr.force_n >= 0.0 { -1.0 } else { 1.0 };
                let fy = (frame_r.bottom() + 14.0).min(draw_r.bottom() - 12.0);
                let mid_x =
                    plunger.center().x.clamp(draw_r.left() + flen * 0.5 + 8.0, draw_r.right() - flen * 0.5 - 8.0);
                let a = Pos2::new(mid_x - dir * flen * 0.5, fy);
                let b = Pos2::new(mid_x + dir * flen * 0.5, fy);
                viewkit::arrow(&draw_p, a, b, force_col, 2.4, 7.0);
                let ftxt = format!("F = {}", viewkit::fmt_unit(u_f.v(fr.force_n), &u_f.shown));
                let fg = draw_p.layout_no_wrap(ftxt, FontId::proportional(app_theme::FONT_MIN), force_col);
                let fpos = Pos2::new(
                    (mid_x - 0.5 * fg.size().x)
                        .clamp(draw_r.left() + 4.0, (draw_r.right() - fg.size().x - 4.0).max(draw_r.left() + 4.0)),
                    (fy - fg.size().y - 5.0).max(draw_r.top() + 2.0),
                );
                let fr_box = Rect::from_min_size(fpos, fg.size());
                draw_p.rect_filled(fr_box.expand2(Vec2::new(3.0, 1.0)), CornerRadius::same(app_theme::R_SM), pill_bg);
                draw_p.galley(fpos, fg, force_col);
            }
        }
        "el_saturable_inductor" | "el_transformer" | "el_coupled_inductors" | "el_inductor" => {
            let is_xfmr = matches!(dev.kind.as_str(), "el_transformer" | "el_coupled_inductors");
            let cx = draw_r.center().x;
            let cy = draw_r.center().y;
            let w = draw_r.width().min(draw_r.height() * 1.4) * 0.78;
            let h = w * 0.72;
            let core_r = Rect::from_center_size(Pos2::new(cx, cy), Vec2::new(w, h));
            let leg = (w * 0.22).max(14.0);
            let win_r = core_r.shrink(leg);

            // Outer core frame with hollow center window
            draw_p.rect_filled(core_r, CornerRadius::same(4), iron_col);
            draw_p.rect_stroke(core_r, CornerRadius::same(4), Stroke::new(1.4, wall), StrokeKind::Inside);
            draw_p.rect_filled(win_r, CornerRadius::same(2), bg);
            draw_p.rect_stroke(win_r, CornerRadius::same(2), Stroke::new(1.2, wall), StrokeKind::Inside);

            // Primary winding on left leg
            let w1 = Rect::from_min_max(
                Pos2::new(core_r.left() - 6.0, win_r.top() + 4.0),
                Pos2::new(win_r.left() + 6.0, win_r.bottom() - 4.0),
            );
            draw_p.rect_filled(w1, CornerRadius::same(3), cu_col);
            draw_p.rect_stroke(w1, CornerRadius::same(3), Stroke::new(1.2, wall), StrokeKind::Inside);
            for i in 1..=4 {
                let y = w1.top() + i as f32 * w1.height() / 5.0;
                draw_p.line_segment(
                    [Pos2::new(w1.left() + 2.0, y), Pos2::new(w1.right() - 2.0, y)],
                    Stroke::new(1.0, Color32::from_black_alpha(120)),
                );
            }
            draw_p.circle_filled(Pos2::new(w1.left() - 6.0, w1.top() + 5.0), 3.0, tc);

            // Secondary winding on right leg for transformers / coupled inductors
            if is_xfmr {
                let w2 = Rect::from_min_max(
                    Pos2::new(win_r.right() - 6.0, win_r.top() + 4.0),
                    Pos2::new(core_r.right() + 6.0, win_r.bottom() - 4.0),
                );
                let cu2 = app_theme::info(dark);
                draw_p.rect_filled(w2, CornerRadius::same(3), cu2);
                draw_p.rect_stroke(w2, CornerRadius::same(3), Stroke::new(1.2, wall), StrokeKind::Inside);
                for i in 1..=4 {
                    let y = w2.top() + i as f32 * w2.height() / 5.0;
                    draw_p.line_segment(
                        [Pos2::new(w2.left() + 2.0, y), Pos2::new(w2.right() - 2.0, y)],
                        Stroke::new(1.0, Color32::from_black_alpha(120)),
                    );
                }
                draw_p.circle_filled(Pos2::new(w2.right() + 6.0, w2.top() + 5.0), 3.0, tc);
            }

            // Circulating flux loop arrows inside core legs
            if b_frac > 0.02 {
                let fw = 1.5 + 1.8 * b_frac;
                let ty = 0.5 * (core_r.top() + win_r.top());
                let by = 0.5 * (core_r.bottom() + win_r.bottom());
                let rx = 0.5 * (win_r.right() + core_r.right());
                viewkit::arrow(&draw_p, Pos2::new(win_r.left(), ty), Pos2::new(win_r.right(), ty), b_col, fw, 6.0);
                viewkit::arrow(&draw_p, Pos2::new(win_r.right(), by), Pos2::new(win_r.left(), by), b_col, fw, 6.0);
                if !is_xfmr {
                    viewkit::arrow(&draw_p, Pos2::new(rx, win_r.top()), Pos2::new(rx, win_r.bottom()), b_col, fw, 6.0);
                }
            }
            draw_p.text(
                win_r.center(),
                Align2::CENTER_CENTER,
                format!("|B|={}", viewkit::fmt_unit(u_b.v(fr.b_t.abs()), &u_b.shown)),
                FontId::proportional(app_theme::FONT_MIN),
                tc,
            );
        }
        "el_voice_coil" => {
            let cx = draw_r.center().x;
            let cy = draw_r.center().y;
            let w = draw_r.width().min(draw_r.height() * 1.5) * 0.80;
            let h = w * 0.62;
            let box_r = Rect::from_center_size(Pos2::new(cx, cy), Vec2::new(w, h));
            // Permanent magnet N / S outer poles
            let pm_h = h * 0.24;
            let top_pm = Rect::from_min_max(box_r.left_top(), Pos2::new(box_r.right(), box_r.top() + pm_h));
            let bot_pm = Rect::from_min_max(Pos2::new(box_r.left(), box_r.bottom() - pm_h), box_r.right_bottom());
            let n_col = Color32::from_rgb(195, 58, 58);
            let s_col = Color32::from_rgb(52, 108, 198);
            draw_p.rect_filled(top_pm, CornerRadius::same(3), n_col);
            draw_p.rect_filled(bot_pm, CornerRadius::same(3), s_col);
            draw_p.text(
                top_pm.center(),
                Align2::CENTER_CENTER,
                "N",
                FontId::proportional(app_theme::FONT_MIN),
                app_theme::on_solid(n_col),
            );
            draw_p.text(
                bot_pm.center(),
                Align2::CENTER_CENTER,
                "S",
                FontId::proportional(app_theme::FONT_MIN),
                app_theme::on_solid(s_col),
            );
            // Air-gap vertical flux arrows
            for f in [0.25f32, 0.5, 0.75] {
                let x = box_r.left() + f * box_r.width();
                viewkit::arrow(
                    &draw_p,
                    Pos2::new(x, top_pm.bottom() + 3.0),
                    Pos2::new(x, bot_pm.top() - 3.0),
                    b_col,
                    1.4,
                    5.0,
                );
            }
            // Moving voice-coil bobbin
            let max_pos = dev.frames.iter().map(|f| f.position_m.abs()).fold(1e-3f64, f64::max);
            let dx = ((fr.position_m / max_pos).clamp(-1.0, 1.0) as f32) * (w * 0.16);
            let coil_r = Rect::from_center_size(Pos2::new(cx + dx, cy), Vec2::new(w * 0.44, h * 0.32));
            draw_p.rect_filled(coil_r, CornerRadius::same(3), cu_col);
            draw_p.rect_stroke(coil_r, CornerRadius::same(3), Stroke::new(1.3, wall), StrokeKind::Inside);
            draw_p.text(
                coil_r.center(),
                Align2::CENTER_CENTER,
                "Voice Coil",
                FontId::proportional(app_theme::FONT_MIN),
                cu_ink,
            );
            if fr.force_n.abs() > 1e-6 {
                let f_frac = (fr.force_n.abs() / max_f).clamp(0.25, 1.0) as f32;
                let flen = 18.0 + 30.0 * f_frac;
                let dir = if fr.force_n >= 0.0 { 1.0 } else { -1.0 };
                let a = Pos2::new(coil_r.center().x, coil_r.center().y);
                let b = Pos2::new(a.x + dir * flen, a.y);
                viewkit::arrow(&draw_p, a, b, force_col, 2.4, 7.0);
            }
        }
        _ => {
            // Rotating machine / generic magnetic gauge visual
            let c0 = draw_r.center();
            let rad = (draw_r.width().min(draw_r.height()) * 0.36).max(28.0);
            draw_p.circle_filled(c0, rad, iron_col);
            draw_p.circle_stroke(c0, rad, Stroke::new(1.5, wall));
            draw_p.circle_filled(c0, rad * 0.68, bg);
            draw_p.circle_stroke(c0, rad * 0.68, Stroke::new(1.2, wall));
            draw_p.circle_filled(c0, rad * 0.56, iron_base);
            draw_p.circle_stroke(c0, rad * 0.56, Stroke::new(1.2, tc.gamma_multiply(0.6)));
            // Flux vector arrow
            let ang = (fr.t * 4.0) as f32;
            let flen = rad * (0.25 + 0.65 * b_frac);
            let tip_p = c0 + Vec2::new(ang.cos(), -ang.sin()) * flen;
            viewkit::arrow(&draw_p, c0, tip_p, b_col, 2.4, 7.0);
            // Torque arc indicator
            if fr.torque_nm.abs() > 1e-9 {
                let t_frac = (fr.torque_nm.abs() / max_t).clamp(0.15, 1.0) as f32;
                let r_arc = rad * 1.12;
                let a0 = -0.7f32;
                let sweep = (1.4 * t_frac) * if fr.torque_nm >= 0.0 { 1.0 } else { -1.0 };
                let segs = 16;
                for i in 0..segs {
                    let t0 = a0 + sweep * (i as f32 / segs as f32);
                    let t1 = a0 + sweep * ((i + 1) as f32 / segs as f32);
                    draw_p.line_segment(
                        [c0 + Vec2::new(t0.cos(), -t0.sin()) * r_arc, c0 + Vec2::new(t1.cos(), -t1.sin()) * r_arc],
                        Stroke::new(2.4, force_col),
                    );
                }
                let ttxt = format!("T_em = {}", viewkit::fmt_unit(u_t.v(fr.torque_nm), &u_t.shown));
                let tg = draw_p.layout_no_wrap(ttxt, FontId::proportional(app_theme::FONT_MIN), force_col);
                let tpos =
                    Pos2::new(c0.x - 0.5 * tg.size().x, (c0.y + rad + 6.0).min(draw_r.bottom() - tg.size().y - 2.0));
                let tr = Rect::from_min_size(tpos, tg.size());
                draw_p.rect_filled(tr.expand2(Vec2::new(3.0, 1.0)), CornerRadius::same(app_theme::R_SM), pill_bg);
                draw_p.galley(tpos, tg, force_col);
            }
        }
    }

    // Live callout table on right side of schematic card (UnitSel-aware, wraps when narrow)
    let u_i = UnitSel::get(ctx, "A");
    let u_v = UnitSel::get(ctx, "V");
    let u_wb = UnitSel::get(ctx, "Wb");
    let u_h = UnitSel::get(ctx, "A/m");
    let u_l = UnitSel::get(ctx, "H");
    let u_e = UnitSel::get(ctx, "J");
    let u_w = UnitSel::get(ctx, "W");
    let rows: Vec<(&str, String)> = vec![
        ("Current I", viewkit::fmt_unit(u_i.v(fr.current_a), &u_i.shown)),
        ("Voltage V", viewkit::fmt_unit(u_v.v(fr.voltage_v), &u_v.shown)),
        ("Flux ψ", viewkit::fmt_unit(u_wb.v(fr.flux_wb), &u_wb.shown)),
        ("Field B", viewkit::fmt_unit(u_b.v(fr.b_t), &u_b.shown)),
        ("Field H", viewkit::fmt_unit(u_h.v(fr.h_am), &u_h.shown)),
        ("Inductance L", viewkit::fmt_unit(u_l.v(fr.inductance_h), &u_l.shown)),
        ("Force F", viewkit::fmt_unit(u_f.v(fr.force_n), &u_f.shown)),
        ("Torque T", viewkit::fmt_unit(u_t.v(fr.torque_nm), &u_t.shown)),
        ("Energy W_m", viewkit::fmt_unit(u_e.v(fr.energy_j), &u_e.shown)),
        ("Core Loss", viewkit::fmt_unit(u_w.v(fr.core_loss_w), &u_w.shown)),
        ("Copper Loss", viewkit::fmt_unit(u_w.v(fr.copper_loss_w), &u_w.shown)),
        ("Air Gap", if fr.gap_m > 0.0 { viewkit::fmt_length(fr.gap_m) } else { "–".into() }),
    ];
    let info_p = painter.with_clip_rect(info_r);
    let font = FontId::proportional(app_theme::FONT_MIN);
    let mut y = info_r.top() + 2.0;
    let lh = 16.0f32;
    for (lbl, val) in rows {
        if val == "–" {
            continue;
        }
        let gl = info_p.layout_no_wrap(lbl.to_string(), font.clone(), tc.gamma_multiply(0.72));
        let gv = info_p.layout_no_wrap(val, font.clone(), tc);
        let fits_one_line = gl.size().x + gv.size().x + 8.0 <= info_r.width();
        let row_h = if fits_one_line { lh } else { lh * 1.85 };
        if y + row_h > info_r.bottom() {
            break;
        }
        info_p.galley(Pos2::new(info_r.left(), y), gl, tc.gamma_multiply(0.72));
        if fits_one_line {
            info_p.galley(Pos2::new(info_r.right() - gv.size().x, y), gv, tc);
        } else {
            info_p.galley(Pos2::new(info_r.left() + 6.0, y + lh * 0.85), gv, tc);
        }
        y += row_h;
    }
}

pub(super) fn paint_stacked_bar(ui: &mut egui::Ui, segs: &[(String, f64, Color32, Color32)], unit: &str, dark: bool) {
    let total: f64 = segs.iter().map(|(_, v, _, _)| (*v).max(0.0)).sum();
    if total <= 0.0 {
        return;
    }
    let w = ui.available_width().max(120.0);
    let (resp, painter) = ui.allocate_painter(Vec2::new(w, 18.0), Sense::hover());
    let r = resp.rect;
    let bg = if dark { Color32::from_gray(42) } else { Color32::from_gray(224) };
    painter.rect_filled(r, CornerRadius::same(3), bg);
    let mut x = r.left();
    for (_, v, col, _) in segs {
        let frac = ((*v).max(0.0) / total) as f32;
        let sw = frac * r.width();
        if sw > 0.5 {
            let sr = Rect::from_min_max(Pos2::new(x, r.top()), Pos2::new((x + sw).min(r.right()), r.bottom()));
            painter.rect_filled(sr, CornerRadius::same(2), *col);
            x += sw;
        }
    }
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        for (lbl, v, _, txt_col) in segs {
            let pct = 100.0 * (*v).max(0.0) / total;
            ui.label(
                RichText::new(format!("■ {lbl}: {} ({}%)", viewkit::fmt_unit(*v, unit), fmt2(pct)))
                    .small()
                    .color(*txt_col),
            );
        }
    });
}

pub(super) fn paint_demag_status(ui: &mut egui::Ui, demag: bool, margin_pct: f64, dark: bool) {
    if demag {
        ui.label(RichText::new("DEMAGNETIZED").strong().color(app_theme::error(dark)));
    } else if margin_pct < 20.0 {
        ui.label(RichText::new("Low Margin").strong().color(app_theme::warn(dark)));
    } else {
        ui.label(RichText::new("OK").strong().color(app_theme::success(dark)));
    }
}

pub(super) fn paint_bh_plot(ui: &mut egui::Ui, core: &CoreBhViz, k: usize, cur_t: f64, w: f32, h: f32) {
    let dark = ui.visuals().dark_mode;
    let ts: Vec<f64> = core.history.iter().map(|s| s.t).collect();
    let end_idx = active_series_idx(&ts, k, cur_t);
    let mut cur_pt: Option<[f64; 2]> = None;
    let mut traj: Vec<[f64; 2]> = Vec::new();
    if !core.history.is_empty() {
        for s in &core.history[..=end_idx] {
            traj.push([s.h, s.b]);
            cur_pt = Some([s.h, s.b]);
        }
    }
    let full_pts: Vec<[f64; 2]> = core.history.iter().map(|s| [s.h, s.b]).collect();
    let loop_area = bh_loop_area(&full_pts);

    let ctx = ui.ctx().clone();
    let xs = UnitSel::get(&ctx, "A/m");
    let ys = UnitSel::get(&ctx, "T");

    ui.allocate_ui(Vec2::new(w, h), |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(format!("B-H: {}", core.comp)).strong().small());
            if let Some([hv, bv]) = cur_pt {
                ui.label(
                    RichText::new(format!(
                        "H={}, B={}",
                        viewkit::fmt_unit(xs.v(hv), &xs.shown),
                        viewkit::fmt_unit(ys.v(bv), &ys.shown),
                    ))
                    .small(),
                );
            }
            if let Some(area) = loop_area {
                ui.label(RichText::new(format!("· ∮ H dB ≈ {} J/m³", fmt2(area))).small().weak());
            }
        });
        let resp = viewkit::with_legend(
            ui,
            viewkit::plot(("mag_bh_plot", &core.comp, &xs.shown, &ys.shown)).width(w).height((h - 22.0).max(100.0)),
        )
        .show(ui, |pu| {
            let mut hv = Hover::begin(pu, None);
            if !core.curve.is_empty() {
                let ref_pts = ys.xy(&xs, core.curve.iter().map(|p| (p[0] as f64, p[1] as f64)));
                hv.line(
                    pu,
                    "Material B-H",
                    viewkit::pal_for(7, dark),
                    1.6,
                    LineStyle::dashed_dense(),
                    &ys.shown,
                    ref_pts,
                );
            }
            if !traj.is_empty() {
                let tr_pts = ys.xy(&xs, traj.iter().map(|p| (p[0], p[1])));
                hv.line(pu, "Trajectory", viewkit::pal_for(0, dark), 2.0, LineStyle::Solid, &ys.shown, tr_pts);
            }
            if let Some(pt) = cur_pt {
                pu.points(
                    Points::new("Current (H, B)", PlotPoints::from(vec![[xs.v(pt[0]), ys.v(pt[1])]]))
                        .color(app_theme::warn(dark))
                        .radius(5.5),
                );
            }
            hv
        });
        resp.inner.paint(ui, &resp.transform, "H", &xs.shown);
        viewkit::axis_chips(ui, &resp.response, &resp.transform, Some(("H", "A/m")), Some(("B", "T")));
    });
}

pub(super) fn paint_psi_i_plot(ui: &mut egui::Ui, s: &PsiISeries, k: usize, cur_t: f64, w: f32, h: f32) {
    let dark = ui.visuals().dark_mode;
    let ctx = ui.ctx().clone();
    let xs = UnitSel::get(&ctx, "A");
    let ys = UnitSel::get(&ctx, "Wb");
    let idx = active_series_idx(&s.t, k, cur_t).min(s.i.len().saturating_sub(1));
    let cur_pt = (idx < s.i.len()).then(|| [s.i[idx], s.psi[idx]]);

    ui.allocate_ui(Vec2::new(w, h), |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(format!("ψ(i): {}", s.comp)).strong().small());
            if let Some([iv, pv]) = cur_pt {
                ui.label(
                    RichText::new(format!(
                        "i={}, ψ={}",
                        viewkit::fmt_unit(xs.v(iv), &xs.shown),
                        viewkit::fmt_unit(ys.v(pv), &ys.shown),
                    ))
                    .small(),
                );
            }
        });
        let resp = viewkit::with_legend(
            ui,
            viewkit::plot(("mag_psi_i_plot", &s.comp, &xs.shown, &ys.shown)).width(w).height((h - 22.0).max(100.0)),
        )
        .show(ui, |pu| {
            let mut hv = Hover::begin(pu, None);
            let pts = ys.xy(&xs, s.i.iter().copied().zip(s.psi.iter().copied()));
            hv.line(pu, "ψ(i)", viewkit::pal_for(2, dark), 2.0, LineStyle::Solid, &ys.shown, pts);
            if let Some(pt) = cur_pt {
                pu.points(
                    Points::new("Current (i, ψ)", PlotPoints::from(vec![[xs.v(pt[0]), ys.v(pt[1])]]))
                        .color(app_theme::warn(dark))
                        .radius(5.5),
                );
            }
            hv
        });
        resp.inner.paint(ui, &resp.transform, "i", &xs.shown);
        viewkit::axis_chips(ui, &resp.response, &resp.transform, Some(("i", "A")), Some(("ψ", "Wb")));
    });
}

pub(super) fn paint_l_diff_plot(ui: &mut egui::Ui, s: &PsiISeries, k: usize, cur_t: f64, w: f32, h: f32) {
    let dark = ui.visuals().dark_mode;
    let ctx = ui.ctx().clone();
    let xs = UnitSel::get(&ctx, "A");
    let ys = UnitSel::get(&ctx, "H");
    let idx = active_series_idx(&s.t, k, cur_t).min(s.i.len().saturating_sub(1));
    let cur_pt = (idx < s.i.len()).then(|| [s.i[idx], s.l_diff[idx]]);

    ui.allocate_ui(Vec2::new(w, h), |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(format!("L_diff(i): {}", s.comp)).strong().small());
            if let Some([iv, lv]) = cur_pt {
                ui.label(
                    RichText::new(format!(
                        "i={}, L={}",
                        viewkit::fmt_unit(xs.v(iv), &xs.shown),
                        viewkit::fmt_unit(ys.v(lv), &ys.shown),
                    ))
                    .small(),
                );
            }
        });
        let resp = viewkit::with_legend(
            ui,
            viewkit::plot(("mag_ldiff_plot", &s.comp, &xs.shown, &ys.shown)).width(w).height((h - 22.0).max(100.0)),
        )
        .show(ui, |pu| {
            let mut hv = Hover::begin(pu, None);
            let pts = ys.xy(&xs, s.i.iter().copied().zip(s.l_diff.iter().copied()));
            hv.line(pu, "L_diff(i)", viewkit::pal_for(3, dark), 2.0, LineStyle::Solid, &ys.shown, pts);
            if let Some(pt) = cur_pt {
                pu.points(
                    Points::new("Current (i, L)", PlotPoints::from(vec![[xs.v(pt[0]), ys.v(pt[1])]]))
                        .color(app_theme::warn(dark))
                        .radius(5.5),
                );
            }
            hv
        });
        resp.inner.paint(ui, &resp.transform, "i", &xs.shown);
        viewkit::axis_chips(ui, &resp.response, &resp.transform, Some(("i", "A")), Some(("L_diff", "H")));
    });
}
