//! Light and dark styles of the application, and the semantic color / spacing tokens that go with them.
//!
//! Both theme slots of the egui context are configured once at start-up; the active one follows the
//! system appearance unless the person picks Light or Dark in the settings menu. All chrome surfaces
//! use pure neutral greys (`R == G == B`, zero blue hue drift), text colors are chosen for at least
//! 4.5:1 contrast (WCAG 2.1 AA), non-text UI / series colors hit at least 3.0:1, and the smallest
//! text style is 11 pt (egui's default of 9 pt is below the 10 pt desktop minimum).

#![allow(dead_code)]

use eframe::egui::{self, Color32, CornerRadius, FontId, Margin, Stroke, TextStyle, Theme, Visuals, vec2};

// ------------------------------------------------------------------------ spacing, radii & type floor

/// Minimum readable text size across the application (in points).
pub const FONT_MIN: f32 = 11.0;

/// Extra-small spacing step (4 pt).
pub const SP_XS: f32 = 4.0;
/// Small spacing step (8 pt).
pub const SP_SM: f32 = 8.0;
/// Medium spacing step (12 pt).
pub const SP_MD: f32 = 12.0;
/// Large spacing step (16 pt).
pub const SP_LG: f32 = 16.0;

/// Small corner radius for chips, badges and inputs (4 pt).
pub const R_SM: u8 = 4;
/// Medium corner radius for cards, popovers and windows (6 pt).
pub const R_MD: u8 = 6;
/// Large corner radius for hero cards and callouts (10 pt).
pub const R_LG: u8 = 10;

// ------------------------------------------------------------------------ WCAG 2.1 luminance helpers

fn srgb_channel_to_linear(c: u8) -> f64 {
    let s = c as f64 / 255.0;
    if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
}

/// WCAG 2.1 relative luminance in `[0.0, 1.0]`.
pub fn relative_luminance(col: Color32) -> f64 {
    let [r, g, b, _] = col.to_srgba_unmultiplied();
    0.2126 * srgb_channel_to_linear(r) + 0.7152 * srgb_channel_to_linear(g) + 0.0722 * srgb_channel_to_linear(b)
}

/// WCAG 2.1 contrast ratio between two opaque colors (range `[1.0, 21.0]`).
pub fn contrast_ratio(a: Color32, b: Color32) -> f64 {
    let (la, lb) = (relative_luminance(a), relative_luminance(b));
    let (hi, lo) = if la >= lb { (la, lb) } else { (lb, la) };
    (hi + 0.05) / (lo + 0.05)
}

/// High-contrast ink color (white or near-black) for text / icons painted over `bg`.
pub fn contrast_ink(bg: Color32) -> Color32 {
    let light = Color32::WHITE;
    let dark = Color32::from_gray(24);
    if contrast_ratio(light, bg) >= contrast_ratio(dark, bg) { light } else { dark }
}

/// Foreground ink color for solid-filled buttons, badges and pills.
pub fn on_solid(bg: Color32) -> Color32 {
    contrast_ink(bg)
}

// ------------------------------------------------------------------------ chrome surfaces & borders

/// Fill of the title bar (tabs, menus and run controls).
pub fn bar_fill(dark: bool) -> Color32 {
    if dark { Color32::from_gray(19) } else { Color32::from_gray(220) }
}

/// Fill of the home page's navigation sidebar (pure neutral grey in both themes).
pub fn sidebar_fill(dark: bool) -> Color32 {
    if dark { Color32::from_gray(24) } else { Color32::from_gray(234) }
}

/// Fill of schematic, diagram and plot canvases (pure neutral grey).
pub fn canvas_fill(dark: bool) -> Color32 {
    if dark { Color32::from_gray(22) } else { Color32::from_gray(250) }
}

/// Fill of cards and tables, and when hovered.
pub fn card_fill(dark: bool, hovered: bool) -> Color32 {
    match (dark, hovered) {
        (true, false) => Color32::from_gray(33),
        (true, true) => Color32::from_gray(40),
        (false, false) => Color32::from_gray(253),
        (false, true) => Color32::WHITE,
    }
}

/// Outline of cards and tables.
pub fn card_stroke(dark: bool) -> Color32 {
    border_default(dark)
}

/// Fill of assistant / chat message bubbles (distinct from the panel fill in both themes).
pub fn bubble_fill(dark: bool) -> Color32 {
    if dark { Color32::from_gray(38) } else { Color32::from_gray(234) }
}

/// Translucent background of floating tooltips, hover readouts and popovers.
pub fn popover_fill(dark: bool) -> Color32 {
    if dark {
        Color32::from_rgba_unmultiplied(28, 28, 28, 240)
    } else {
        Color32::from_rgba_unmultiplied(255, 255, 255, 244)
    }
}

/// Border of floating tooltips, hover readouts and popovers.
pub fn popover_stroke(dark: bool) -> Color32 {
    if dark { Color32::from_gray(72) } else { Color32::from_gray(188) }
}

/// Translucent backdrop plate behind 3D / plot HUD pills and colorbars.
pub fn scrim_fill(dark: bool) -> Color32 {
    if dark {
        Color32::from_rgba_unmultiplied(20, 20, 20, 212)
    } else {
        Color32::from_rgba_unmultiplied(250, 250, 250, 224)
    }
}

/// Subtle structural hairline / divider stroke.
pub fn border_subtle(dark: bool) -> Color32 {
    if dark { Color32::from_gray(48) } else { Color32::from_gray(216) }
}

/// Default outline stroke for cards, frames and widgets.
pub fn border_default(dark: bool) -> Color32 {
    if dark { Color32::from_gray(64) } else { Color32::from_gray(198) }
}

/// High-emphasis outline stroke for focused / hovered containers.
pub fn border_strong(dark: bool) -> Color32 {
    if dark { Color32::from_gray(96) } else { Color32::from_gray(156) }
}

// ------------------------------------------------------------------------ status & semantic accents

/// Error text and icons: >= 4.5:1 on panels, cards and the title bar in both themes.
pub fn error(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(240, 108, 92) } else { Color32::from_rgb(175, 30, 25) }
}

/// Warning text and icons: >= 4.5:1 on panels, cards and the title bar in both themes.
pub fn warn(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(235, 175, 70) } else { Color32::from_rgb(132, 74, 0) }
}

/// Unsaved-changes marker (non-text, >= 3.0:1 on the title bar).
pub fn unsaved(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(235, 170, 60) } else { Color32::from_rgb(152, 84, 0) }
}

/// Primary accent color for selected / primary items and hyperlinks (>= 4.5:1 on panels, cards and bar).
pub fn accent(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(96, 162, 248) } else { Color32::from_rgb(24, 84, 178) }
}

/// Informational / status text color (geometry editor status bar, hints).
pub fn info(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(140, 192, 250) } else { Color32::from_rgb(24, 78, 162) }
}

/// Positive / success / "+ Add" color (>= 4.5:1 on panels, cards and bar).
pub fn success(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(90, 210, 120) } else { Color32::from_rgb(18, 112, 48) }
}

/// Subassembly accent color (>= 4.5:1 on panels, cards and bar).
pub fn subassembly(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(175, 135, 240) } else { Color32::from_rgb(108, 58, 175) }
}

/// Subtle tinted banner / callout background for errors (paired with [`error`]).
pub fn error_bg(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(56, 26, 24) } else { Color32::from_rgb(253, 234, 232) }
}

/// Subtle tinted banner / callout background for warnings (paired with [`warn`]).
pub fn warn_bg(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(54, 42, 20) } else { Color32::from_rgb(254, 244, 218) }
}

/// Subtle tinted banner / callout background for success messages (paired with [`success`]).
pub fn success_bg(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(22, 50, 30) } else { Color32::from_rgb(228, 246, 233) }
}

/// Subtle tinted banner / callout background for informational notices (paired with [`info`]).
pub fn info_bg(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(24, 42, 66) } else { Color32::from_rgb(230, 241, 253) }
}

/// Solid error button / badge fill (pair with [`on_solid`]).
pub fn solid_error_bg(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(196, 48, 42) } else { Color32::from_rgb(185, 36, 30) }
}

/// Solid success button / badge fill (pair with [`on_solid`]).
pub fn solid_success_bg(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(32, 134, 62) } else { Color32::from_rgb(24, 122, 54) }
}

/// Solid primary-accent button / badge fill (pair with [`on_solid`]).
pub fn solid_accent_bg(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(40, 108, 206) } else { Color32::from_rgb(28, 92, 186) }
}

// ------------------------------------------------------------------------ selection & model tree

/// Selection highlight background wired into `Visuals::selection.bg_fill`.
pub fn sel_bg(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(30, 50, 82) } else { Color32::from_rgb(214, 232, 252) }
}

/// Model Tree selected-row background (paired with [`tree_sel_fg`]).
pub fn tree_sel_bg_for(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(38, 104, 198) } else { Color32::from_rgb(212, 230, 252) }
}

/// Model Tree selected-row foreground text (>= 4.5:1 on [`tree_sel_bg_for`]).
pub fn tree_sel_fg(dark: bool) -> Color32 {
    if dark { Color32::WHITE } else { Color32::from_rgb(18, 56, 120) }
}

/// Model Tree accent color (icons, active filters, match counts).
pub fn tree_accent_for(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(104, 172, 252) } else { Color32::from_rgb(24, 84, 178) }
}

/// Box-select overlay fill (theme-aware).
pub fn sel_box_fill_for(dark: bool) -> Color32 {
    if dark {
        Color32::from_rgba_unmultiplied(96, 168, 255, 48)
    } else {
        Color32::from_rgba_unmultiplied(24, 96, 204, 38)
    }
}

/// Box-select overlay stroke (theme-aware).
pub fn sel_box_stroke_for(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(96, 168, 255) } else { Color32::from_rgb(24, 88, 192) }
}

// ------------------------------------------------------------------------ geometry, domain & dimension tokens

/// Spatial dimension badge label (`"1D"`, `"2D"`, `"3D"`) and theme-aware color (>= 4.5:1 on bar and panel).
pub fn dim_badge(dim: omp::geom::GeomDim, dark: bool) -> (&'static str, Color32) {
    match (dim, dark) {
        (omp::geom::GeomDim::D1, true) => ("1D", Color32::from_rgb(95, 175, 240)),
        (omp::geom::GeomDim::D1, false) => ("1D", Color32::from_rgb(20, 86, 172)),
        (omp::geom::GeomDim::D2, true) => ("2D", Color32::from_rgb(100, 200, 140)),
        (omp::geom::GeomDim::D2, false) => ("2D", Color32::from_rgb(18, 112, 56)),
        (omp::geom::GeomDim::D3, true) => ("3D", Color32::from_rgb(230, 165, 85)),
        (omp::geom::GeomDim::D3, false) => ("3D", Color32::from_rgb(142, 74, 8)),
    }
}

/// Library component dimension color (`0D`, `1D`, `2D`, `3D`), >= 4.5:1 text contrast in both themes.
pub fn dim_color(dim: omp::library::Dim, dark: bool) -> Color32 {
    match (dim, dark) {
        (omp::library::Dim::D0, true) => Color32::from_rgb(230, 162, 76),
        (omp::library::Dim::D0, false) => Color32::from_rgb(142, 74, 8),
        (omp::library::Dim::D1, true) => Color32::from_rgb(100, 198, 112),
        (omp::library::Dim::D1, false) => Color32::from_rgb(20, 112, 44),
        (omp::library::Dim::D2, true) => Color32::from_rgb(92, 178, 228),
        (omp::library::Dim::D2, false) => Color32::from_rgb(16, 96, 144),
        (omp::library::Dim::D3, true) => Color32::from_rgb(178, 140, 235),
        (omp::library::Dim::D3, false) => Color32::from_rgb(104, 58, 168),
    }
}

/// Physical interface domain color (>= 3.0:1 UI contrast on canvas in both themes).
pub fn domain_color(dom: omp::library::Domain, dark: bool) -> Color32 {
    use omp::library::Domain;
    match (dom, dark) {
        (Domain::Mech, true) => Color32::from_rgb(120, 175, 255),
        (Domain::Mech, false) => Color32::from_rgb(32, 98, 196),
        (Domain::Shaft, true) => Color32::from_rgb(245, 172, 65),
        (Domain::Shaft, false) => Color32::from_rgb(176, 98, 0),
        (Domain::Vehicle, true) => Color32::from_rgb(105, 210, 148),
        (Domain::Vehicle, false) => Color32::from_rgb(22, 134, 72),
        (Domain::Acoustic, true) => Color32::from_rgb(198, 134, 250),
        (Domain::Acoustic, false) => Color32::from_rgb(132, 62, 192),
        (Domain::Electric, true) => Color32::from_rgb(242, 106, 102),
        (Domain::Electric, false) => Color32::from_rgb(192, 42, 42),
        (Domain::Magnetic, true) => Color32::from_rgb(76, 198, 182),
        (Domain::Magnetic, false) => Color32::from_rgb(14, 128, 116),
        (Domain::Signal, true) => Color32::from_rgb(158, 162, 172),
        (Domain::Signal, false) => Color32::from_rgb(94, 98, 108),
        (Domain::Heat, true) => Color32::from_rgb(250, 128, 56),
        (Domain::Heat, false) => Color32::from_rgb(196, 74, 12),
        (Domain::Gas, true) => Color32::from_rgb(84, 202, 224),
        (Domain::Gas, false) => Color32::from_rgb(14, 124, 148),
        (Domain::Fluid, true) => Color32::from_rgb(88, 154, 244),
        (Domain::Fluid, false) => Color32::from_rgb(26, 94, 196),
        (Domain::Refrigerant, true) => Color32::from_rgb(62, 196, 168),
        (Domain::Refrigerant, false) => Color32::from_rgb(14, 128, 104),
        (Domain::Valvetrain, true) => Color32::from_rgb(204, 162, 102),
        (Domain::Valvetrain, false) => Color32::from_rgb(144, 96, 36),
        (Domain::Liquid, true) => Color32::from_rgb(96, 148, 240),
        (Domain::Liquid, false) => Color32::from_rgb(34, 84, 192),
        (Domain::Duct, true) => Color32::from_rgb(242, 134, 198),
        (Domain::Duct, false) => Color32::from_rgb(178, 52, 128),
    }
}

/// Geometry preview base colors (1D curve, 2D open curve, 3D shaded solid).
pub fn geom_line_preview(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(90, 175, 240) } else { Color32::from_rgb(25, 105, 195) }
}

pub fn geom_open_curve(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(235, 150, 40) } else { Color32::from_rgb(175, 92, 0) }
}

pub fn geom_solid_preview(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(165, 178, 196) } else { Color32::from_rgb(112, 126, 144) }
}

/// Interface node / selector highlight colors.
pub fn iface_active(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(255, 215, 70) } else { Color32::from_rgb(180, 100, 0) }
}

pub fn iface_palette(index: usize, dark: bool) -> Color32 {
    const DARK_PALETTE: [Color32; 6] = [
        Color32::from_rgb(255, 120, 80),
        Color32::from_rgb(90, 220, 120),
        Color32::from_rgb(110, 160, 255),
        Color32::from_rgb(240, 210, 70),
        Color32::from_rgb(220, 110, 220),
        Color32::from_rgb(80, 220, 220),
    ];
    const LIGHT_PALETTE: [Color32; 6] = [
        Color32::from_rgb(205, 70, 35),
        Color32::from_rgb(25, 145, 65),
        Color32::from_rgb(35, 100, 210),
        Color32::from_rgb(175, 115, 0),
        Color32::from_rgb(155, 45, 165),
        Color32::from_rgb(15, 138, 148),
    ];
    if dark { DARK_PALETTE[index % DARK_PALETTE.len()] } else { LIGHT_PALETTE[index % LIGHT_PALETTE.len()] }
}

/// Selector gizmo colors (Plane, Box, Sphere).
pub fn gizmo_plane(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(90, 200, 255) } else { Color32::from_rgb(20, 118, 200) }
}

pub fn gizmo_box(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(110, 225, 145) } else { Color32::from_rgb(22, 136, 66) }
}

pub fn gizmo_sphere(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(225, 140, 240) } else { Color32::from_rgb(148, 42, 172) }
}

// ------------------------------------------------------------------------ chart & plot palette

/// Colorblind-safe Okabe-Ito / Tol derived trace stroke palette (>= 3.0:1 on canvas in both themes).
pub fn series_line(index: usize, dark: bool) -> Color32 {
    const DARK: [Color32; 8] = [
        Color32::from_rgb(86, 168, 245),  // blue
        Color32::from_rgb(240, 146, 62),  // orange
        Color32::from_rgb(72, 198, 146),  // bluish green
        Color32::from_rgb(216, 122, 186), // reddish purple
        Color32::from_rgb(234, 206, 78),  // yellow
        Color32::from_rgb(96, 202, 236),  // sky blue
        Color32::from_rgb(232, 104, 86),  // vermillion
        Color32::from_rgb(168, 152, 240), // lavender
    ];
    const LIGHT: [Color32; 8] = [
        Color32::from_rgb(0, 102, 188),  // blue
        Color32::from_rgb(196, 94, 0),   // orange
        Color32::from_rgb(0, 130, 92),   // bluish green
        Color32::from_rgb(170, 56, 134), // reddish purple
        Color32::from_rgb(148, 114, 0),  // ochre
        Color32::from_rgb(0, 126, 168),  // sky cyan
        Color32::from_rgb(194, 52, 28),  // vermillion
        Color32::from_rgb(102, 74, 188), // indigo
    ];
    if dark { DARK[index % DARK.len()] } else { LIGHT[index % LIGHT.len()] }
}

/// Matching trace label / table text palette (>= 4.5:1 on cards and panels in both themes).
pub fn series_text(index: usize, dark: bool) -> Color32 {
    const LIGHT: [Color32; 8] = [
        Color32::from_rgb(0, 92, 172),
        Color32::from_rgb(162, 74, 0),
        Color32::from_rgb(0, 112, 78),
        Color32::from_rgb(152, 44, 118),
        Color32::from_rgb(124, 94, 0),
        Color32::from_rgb(0, 108, 146),
        Color32::from_rgb(174, 40, 20),
        Color32::from_rgb(92, 64, 176),
    ];
    if dark { series_line(index, true) } else { LIGHT[index % LIGHT.len()] }
}

/// Adjusts an arbitrary color (e.g. a legacy dark-tuned curve color) so its contrast against `bg`
/// reaches at least `min_cr`, preserving hue and alpha.
fn adapt_against(col: Color32, bg: Color32, dark: bool, min_cr: f64) -> Color32 {
    let [r, g, b, a] = col.to_srgba_unmultiplied();
    let opaque = Color32::from_rgb(r, g, b);
    if contrast_ratio(opaque, bg) >= min_cr {
        return col;
    }
    let (rf, gf, bf) = (r as f64, g as f64, b as f64);
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    if !dark {
        // Darken toward black until contrast >= min_cr
        for _ in 0..14 {
            let mid = 0.5 * (lo + hi);
            let cand = Color32::from_rgb((rf * mid).round() as u8, (gf * mid).round() as u8, (bf * mid).round() as u8);
            if contrast_ratio(cand, bg) >= min_cr {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Color32::from_rgba_unmultiplied((rf * lo).round() as u8, (gf * lo).round() as u8, (bf * lo).round() as u8, a)
    } else {
        // Lighten toward white until contrast >= min_cr
        for _ in 0..14 {
            let mid = 0.5 * (lo + hi);
            let cand = Color32::from_rgb(
                (rf + (255.0 - rf) * mid).round() as u8,
                (gf + (255.0 - gf) * mid).round() as u8,
                (bf + (255.0 - bf) * mid).round() as u8,
            );
            if contrast_ratio(cand, bg) >= min_cr {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        Color32::from_rgba_unmultiplied(
            (rf + (255.0 - rf) * hi).round() as u8,
            (gf + (255.0 - gf) * hi).round() as u8,
            (bf + (255.0 - bf) * hi).round() as u8,
            a,
        )
    }
}

/// Adapts a curve / marker / stroke color for readability on the active theme's plot canvas (>= 3.2:1).
pub fn adapt_for_theme(col: Color32, dark: bool) -> Color32 {
    adapt_against(col, canvas_fill(dark), dark, 3.2)
}

/// Adapts a colored label / table text color for WCAG AA readability on the active theme's panel (>= 4.6:1).
pub fn adapt_text_for_theme(col: Color32, dark: bool) -> Color32 {
    let bg = if dark { card_fill(true, false) } else { Color32::from_gray(246) };
    adapt_against(col, bg, dark, 4.6)
}

/// Animation "now" cursor line on plots (>= 3.0:1 on canvas in both themes).
pub fn cursor_now(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(245, 202, 68) } else { Color32::from_rgb(176, 104, 0) }
}

/// Fundamental / harmonic order line on spectrum plots (>= 3.0:1 on canvas in both themes).
pub fn order_line(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(240, 172, 64) } else { Color32::from_rgb(166, 92, 0) }
}

// ------------------------------------------------------------------------ 3D viewport tokens

/// 3D viewport background fill (pure neutral grey).
pub fn vp_bg(dark: bool) -> Color32 {
    if dark { Color32::from_gray(22) } else { Color32::from_gray(244) }
}

/// 3D viewport minor ground-grid line color.
pub fn vp_grid_minor(dark: bool) -> Color32 {
    if dark { Color32::from_gray(38) } else { Color32::from_gray(224) }
}

/// 3D viewport major ground-grid line color.
pub fn vp_grid_major(dark: bool) -> Color32 {
    if dark { Color32::from_gray(58) } else { Color32::from_gray(196) }
}

/// 3D viewport selection outline / highlight color.
pub fn vp_select(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(255, 210, 72) } else { Color32::from_rgb(196, 108, 0) }
}

/// 3D viewport coordinate-axis color (`0 = X`, `1 = Y`, `2 = Z`; >= 3.0:1 on [`vp_bg`]).
pub fn vp_axis(axis: usize, dark: bool) -> Color32 {
    match (axis % 3, dark) {
        (0, true) => Color32::from_rgb(235, 92, 82),
        (0, false) => Color32::from_rgb(192, 42, 34),
        (1, true) => Color32::from_rgb(88, 206, 112),
        (1, false) => Color32::from_rgb(24, 134, 54),
        (_, true) => Color32::from_rgb(92, 160, 248),
        (_, false) => Color32::from_rgb(28, 92, 194),
    }
}

// ------------------------------------------------------------------------ egui Visuals, install & picker

fn visuals(dark: bool) -> Visuals {
    let mut v = if dark { Visuals::dark() } else { Visuals::light() };
    // Pure neutral greys (R == G == B, zero blue hue drift) in both themes.
    // Dark: body 195 / weak 144 (5.04:1 on card 33, 5.40:1 on panel 27).
    // Light: body 38 / weak 92 (6.19:1 on panel 246, 6.57:1 on card 253).
    if dark {
        v.panel_fill = Color32::from_gray(27);
        v.window_fill = Color32::from_gray(27);
        v.extreme_bg_color = Color32::from_gray(15);
        v.faint_bg_color = Color32::from_gray(32);
        v.code_bg_color = Color32::from_gray(44);
        v.window_stroke = Stroke::new(1.0, border_default(true));
        v.widgets.noninteractive.bg_fill = Color32::from_gray(27);
        v.widgets.noninteractive.weak_bg_fill = Color32::from_gray(27);
        v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, border_subtle(true));
        v.widgets.noninteractive.fg_stroke.color = Color32::from_gray(195);
        v.widgets.inactive.bg_fill = Color32::from_gray(48);
        v.widgets.inactive.weak_bg_fill = Color32::from_gray(48);
        v.widgets.hovered.bg_fill = Color32::from_gray(66);
        v.widgets.hovered.weak_bg_fill = Color32::from_gray(66);
        v.widgets.active.bg_fill = Color32::from_gray(75);
        v.widgets.active.weak_bg_fill = Color32::from_gray(75);
        v.widgets.open.bg_fill = Color32::from_gray(40);
        v.widgets.open.weak_bg_fill = Color32::from_gray(40);
        v.weak_text_color = Some(Color32::from_gray(144));
    } else {
        v.panel_fill = Color32::from_gray(246);
        v.window_fill = Color32::from_gray(248);
        v.extreme_bg_color = Color32::from_gray(255);
        v.faint_bg_color = Color32::from_gray(238);
        v.code_bg_color = Color32::from_gray(236);
        v.window_stroke = Stroke::new(1.0, border_default(false));
        v.widgets.noninteractive.bg_fill = Color32::from_gray(246);
        v.widgets.noninteractive.weak_bg_fill = Color32::from_gray(246);
        v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, border_subtle(false));
        v.widgets.noninteractive.fg_stroke.color = Color32::from_gray(38);
        v.widgets.inactive.bg_fill = Color32::from_gray(232);
        v.widgets.inactive.weak_bg_fill = Color32::from_gray(232);
        v.widgets.inactive.fg_stroke.color = Color32::from_gray(38);
        v.widgets.hovered.bg_fill = Color32::from_gray(220);
        v.widgets.hovered.weak_bg_fill = Color32::from_gray(220);
        v.widgets.hovered.fg_stroke.color = Color32::from_gray(24);
        v.widgets.active.bg_fill = Color32::from_gray(208);
        v.widgets.active.weak_bg_fill = Color32::from_gray(208);
        v.widgets.active.fg_stroke.color = Color32::from_gray(18);
        v.widgets.open.bg_fill = Color32::from_gray(228);
        v.widgets.open.weak_bg_fill = Color32::from_gray(228);
        v.widgets.open.fg_stroke.color = Color32::from_gray(24);
        v.weak_text_color = Some(Color32::from_gray(92));
    }
    v.error_fg_color = error(dark);
    v.warn_fg_color = warn(dark);
    v.hyperlink_color = accent(dark);
    v.selection.bg_fill = sel_bg(dark);
    v.selection.stroke = Stroke::new(1.0, accent(dark));
    v.window_corner_radius = CornerRadius::same(R_MD);
    v.menu_corner_radius = CornerRadius::same(R_MD);
    v
}

/// Configures the dark and light styles; call once when the app starts.
pub fn install(ctx: &egui::Context) {
    for theme in [Theme::Dark, Theme::Light] {
        ctx.set_visuals_of(theme, visuals(theme == Theme::Dark));
        ctx.style_mut_of(theme, |s| {
            s.text_styles.insert(TextStyle::Small, FontId::proportional(FONT_MIN));
            s.text_styles.insert(TextStyle::Body, FontId::proportional(13.0));
            s.text_styles.insert(TextStyle::Button, FontId::proportional(13.0));
            s.text_styles.insert(TextStyle::Monospace, FontId::monospace(12.0));
            s.text_styles.insert(TextStyle::Heading, FontId::proportional(17.0));
            // tooltips (the info buttons next to inputs) appear after 0.15 s instead of egui's 0.5 s
            s.interaction.tooltip_delay = 0.15;
            s.spacing.window_margin = Margin::same(SP_MD as i8);
            s.spacing.button_padding = vec2(SP_SM, SP_XS);
            s.spacing.item_spacing = vec2(SP_SM, 6.0);
            s.spacing.scroll = egui::style::ScrollStyle {
                bar_width: 8.0,
                handle_min_length: 24.0,
                ..egui::style::ScrollStyle::thin()
            };
        });
    }
    if let Ok(t) = std::env::var("OMP_THEME") {
        match t.to_ascii_lowercase().as_str() {
            "light" => ctx.set_theme(egui::ThemePreference::Light),
            "dark" => ctx.set_theme(egui::ThemePreference::Dark),
            _ => {}
        }
    }
}

/// Theme picker for the settings menu: System (default), Light or Dark.
pub fn picker(ui: &mut egui::Ui) {
    let current = ui.ctx().options(|o| o.theme_preference);
    let sys_label = if current == egui::ThemePreference::System {
        match ui.ctx().theme() {
            Theme::Dark => "System (Dark)",
            Theme::Light => "System (Light)",
        }
    } else {
        "System"
    };
    for (pref, label) in [
        (egui::ThemePreference::System, sys_label),
        (egui::ThemePreference::Light, "Light"),
        (egui::ThemePreference::Dark, "Dark"),
    ] {
        if ui.selectable_label(current == pref, label).clicked() {
            ui.ctx().set_theme(pref);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use omp::geom::GeomDim;
    use omp::library::{Dim, Domain};

    fn assert_aa_text(name: &str, fg: Color32, bg: Color32) {
        let r = contrast_ratio(fg, bg);
        assert!(r >= 4.5, "{name}: contrast {r:.2}:1 < 4.5:1 (fg={fg:?}, bg={bg:?})");
    }

    fn assert_aa_ui(name: &str, fg: Color32, bg: Color32) {
        let r = contrast_ratio(fg, bg);
        assert!(r >= 3.0, "{name}: contrast {r:.2}:1 < 3.0:1 (fg={fg:?}, bg={bg:?})");
    }

    #[test]
    fn chrome_surfaces_are_pure_neutral_grey() {
        for dark in [true, false] {
            let v = visuals(dark);
            for (name, c) in [
                ("panel_fill", v.panel_fill),
                ("window_fill", v.window_fill),
                ("extreme_bg_color", v.extreme_bg_color),
                ("faint_bg_color", v.faint_bg_color),
                ("code_bg_color", v.code_bg_color),
                ("bar_fill", bar_fill(dark)),
                ("sidebar_fill", sidebar_fill(dark)),
                ("canvas_fill", canvas_fill(dark)),
                ("card_fill", card_fill(dark, false)),
                ("bubble_fill", bubble_fill(dark)),
                ("vp_bg", vp_bg(dark)),
            ] {
                assert_eq!(c.r(), c.g(), "{name} (dark={dark}) has R!=G: {c:?}");
                assert_eq!(c.g(), c.b(), "{name} (dark={dark}) has G!=B: {c:?}");
            }
            assert_ne!(bubble_fill(dark), v.panel_fill, "bubble_fill must differ from panel_fill (dark={dark})");
        }
    }

    #[test]
    fn text_tokens_meet_wcag_aa() {
        for dark in [true, false] {
            let v = visuals(dark);
            let hardest_bg = if dark { card_fill(true, false) } else { bar_fill(false) };
            let panel = v.panel_fill;
            let card = card_fill(dark, false);

            assert_aa_text("body on panel", v.text_color(), panel);
            assert_aa_text("body on card", v.text_color(), card);
            assert_aa_text("body on bar", v.text_color(), bar_fill(dark));
            assert_aa_text("weak on panel", v.weak_text_color(), panel);
            assert_aa_text("weak on card", v.weak_text_color(), card);

            assert_aa_text("error", error(dark), hardest_bg);
            assert_aa_text("warn", warn(dark), hardest_bg);
            assert_aa_text("success", success(dark), hardest_bg);
            assert_aa_text("info", info(dark), hardest_bg);
            assert_aa_text("accent", accent(dark), hardest_bg);
            assert_aa_text("subassembly", subassembly(dark), hardest_bg);
            assert_aa_text("tree_accent", tree_accent_for(dark), hardest_bg);
            assert_aa_text("tree_sel_fg on tree_sel_bg", tree_sel_fg(dark), tree_sel_bg_for(dark));
            assert_aa_text("accent on sel_bg", accent(dark), sel_bg(dark));

            assert_aa_text("error on error_bg", error(dark), error_bg(dark));
            assert_aa_text("warn on warn_bg", warn(dark), warn_bg(dark));
            assert_aa_text("success on success_bg", success(dark), success_bg(dark));
            assert_aa_text("info on info_bg", info(dark), info_bg(dark));

            for (name, bg) in [
                ("solid_error_bg", solid_error_bg(dark)),
                ("solid_success_bg", solid_success_bg(dark)),
                ("solid_accent_bg", solid_accent_bg(dark)),
            ] {
                assert_aa_text(name, on_solid(bg), bg);
            }

            for gd in [GeomDim::D1, GeomDim::D2, GeomDim::D3] {
                let (tag, c) = dim_badge(gd, dark);
                assert_aa_text(&format!("dim_badge({tag}, dark={dark})"), c, hardest_bg);
            }
            for d in Dim::ALL {
                assert_aa_text(&format!("dim_color({d:?}, dark={dark})"), dim_color(d, dark), hardest_bg);
            }
            for i in 0..8 {
                assert_aa_text(
                    &format!("series_text({i}, dark={dark})"),
                    series_text(i, dark),
                    if dark { card } else { panel },
                );
            }
        }
    }

    #[test]
    fn ui_and_series_tokens_meet_wcag_aa_non_text() {
        let all_domains = [
            Domain::Mech,
            Domain::Shaft,
            Domain::Vehicle,
            Domain::Acoustic,
            Domain::Electric,
            Domain::Magnetic,
            Domain::Signal,
            Domain::Heat,
            Domain::Gas,
            Domain::Fluid,
            Domain::Refrigerant,
            Domain::Valvetrain,
            Domain::Liquid,
            Domain::Duct,
        ];
        for dark in [true, false] {
            let v = visuals(dark);
            let canvas = canvas_fill(dark);

            assert_aa_ui("unsaved on bar", unsaved(dark), bar_fill(dark));
            assert_aa_ui("iface_active on panel", iface_active(dark), v.panel_fill);
            assert_aa_ui("geom_line_preview on canvas", geom_line_preview(dark), canvas);
            assert_aa_ui("geom_open_curve on canvas", geom_open_curve(dark), canvas);
            assert_aa_ui("geom_solid_preview on canvas", geom_solid_preview(dark), canvas);
            assert_aa_ui("sel_box_stroke on canvas", sel_box_stroke_for(dark), canvas);
            assert_aa_ui("gizmo_plane on canvas", gizmo_plane(dark), canvas);
            assert_aa_ui("gizmo_box on canvas", gizmo_box(dark), canvas);
            assert_aa_ui("gizmo_sphere on canvas", gizmo_sphere(dark), canvas);
            assert_aa_ui("cursor_now on canvas", cursor_now(dark), canvas);
            assert_aa_ui("order_line on canvas", order_line(dark), canvas);
            assert_aa_ui("vp_select on vp_bg", vp_select(dark), vp_bg(dark));

            for axis in 0..3 {
                assert_aa_ui(&format!("vp_axis({axis}, dark={dark})"), vp_axis(axis, dark), vp_bg(dark));
            }
            for i in 0..8 {
                assert_aa_ui(&format!("series_line({i}, dark={dark})"), series_line(i, dark), canvas);
            }
            for i in 0..6 {
                assert_aa_ui(&format!("iface_palette({i}, dark={dark})"), iface_palette(i, dark), canvas);
            }
            for dom in all_domains {
                assert_aa_ui(&format!("domain_color({dom:?}, dark={dark})"), domain_color(dom, dark), canvas);
            }
        }
    }

    #[test]
    fn adapt_for_theme_raises_low_contrast_colors() {
        let bright_yellow = Color32::from_rgb(230, 200, 70);
        let adapted_line = adapt_for_theme(bright_yellow, false);
        assert_aa_ui("adapted yellow line on light canvas", adapted_line, canvas_fill(false));
        let adapted_text = adapt_text_for_theme(bright_yellow, false);
        assert_aa_text("adapted yellow text on light panel", adapted_text, visuals(false).panel_fill);

        let dark_navy = Color32::from_rgb(20, 40, 90);
        let adapted_dark = adapt_for_theme(dark_navy, true);
        assert_aa_ui("adapted navy line on dark canvas", adapted_dark, canvas_fill(true));
    }
}
