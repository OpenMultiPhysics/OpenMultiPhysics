//! Shared light and dark design tokens, appearance preferences, WCAG 2.1 contrast helpers,
//! plot series palettes, and egui `Visuals` construction for `omp` and `omp-web`.
//!
//! All structural surfaces share one neutral pure-grey ramp by default (`ChromeStyle::Neutral`,
//! `R == G == B`), with an optional cool-slate ramp (`ChromeStyle::Slate`). Text tokens meet
//! WCAG 2.1 AA (>= 4.5:1), non-text UI / series / category colors meet >= 3.0:1, and the
//! smallest text style is 11 pt (`FONT_MIN`).

use std::sync::{OnceLock, RwLock};

use egui::{
    self, Color32, CornerRadius, FontId, Margin, Shadow, Stroke, TextStyle, Theme, ThemePreference, Visuals, vec2,
};
use serde::{Deserialize, Serialize};

// ------------------------------------------------------------------------ spacing, radii & type floor

/// Minimum readable text size across applications (in points).
pub const FONT_MIN: f32 = 11.0;

/// Extra-small spacing step (4 pt).
pub const SP_XS: f32 = 4.0;
/// Small spacing step (8 pt).
pub const SP_SM: f32 = 8.0;
/// Medium spacing step (12 pt).
pub const SP_MD: f32 = 12.0;
/// Large spacing step (16 pt).
pub const SP_LG: f32 = 16.0;

/// Base small corner radius for chips, badges and inputs (4 pt before corner scaling).
pub const R_SM: u8 = 4;
/// Base medium corner radius for cards, popovers and windows (6 pt before corner scaling).
pub const R_MD: u8 = 6;
/// Base large corner radius for hero cards and callouts (10 pt before corner scaling).
pub const R_LG: u8 = 10;

/// Layout chrome heights and widths (in logical points).
pub const H_APP: f32 = 30.0;
pub const H_TABS: f32 = 24.0;
pub const H_GROUPS_FULL: f32 = 72.0;
pub const H_GROUPS_COMPACT: f32 = 32.0;
pub const H_STATUS: f32 = 26.0;
pub const H_TRANSPORT: f32 = 42.0;
pub const H_DRAWER: f32 = 216.0;
pub const W_STUDY_BLOCK: f32 = 92.0;
pub const W_TREE: f32 = 264.0;
pub const W_INSPECTOR: f32 = 324.0;
/// Widest column of a form page.
pub const W_PAGE: f32 = 960.0;
/// Label and field columns of a form row.
pub const W_FORM_LABEL: f32 = 170.0;
pub const W_FORM_FIELD: f32 = 150.0;
pub const FLOAT_MARGIN: f32 = 10.0;
pub const NARROW_TREE_BREAKPOINT: f32 = 1240.0;

// ------------------------------------------------------------------------ appearance preferences

/// Structural surface hue family.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChromeStyle {
    /// Pure neutral greys (`R == G == B`).
    #[default]
    Neutral,
    /// Cool low-chroma slate surfaces with a dark app bar in both themes.
    Slate,
}

/// Primary accent color ramp.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum AccentStyle {
    /// Balanced engineering blue (`#236EAD` light / `#3276CC` dark).
    #[default]
    Blue,
    /// Classic deeper blue (`#1C5CBA` light / `#3276CC` dark).
    Current,
    /// Teal accent (`#0F766E` light / `#17847A` dark).
    Teal,
}

/// Control and row spacing density.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Density {
    /// 24 px controls, 23 px rows, 12.5 px body, 10 px padding, 6 px gap.
    #[default]
    Compact,
    /// 28 px controls, 26 px rows, 13 px body, 12 px padding, 8 px gap.
    Regular,
    /// 32 px controls, 30 px rows, 13.5 px body, 16 px padding, 10 px gap.
    Roomy,
}

/// Corner rounding multiplier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CornerStyle {
    /// Crisp 0.4× radii (`2 / 2 / 4 px`).
    #[default]
    Tight,
    /// Standard 1.0× radii (`4 / 6 / 10 px`).
    Regular,
    /// Softer 1.5× radii (`6 / 9 / 15 px`).
    Round,
}

/// Workflow ribbon display mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum RibbonMode {
    /// Full two-row ribbon (tabs + 86 px command groups).
    #[default]
    Full,
    /// Compact single-row command bar (tabs + 42 px command strip).
    Compact,
    /// Tabs only (click a tab to temporarily show commands, double-click to toggle).
    TabsOnly,
}

/// Project tree layout over canvases.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PanelLayout {
    /// Floats over canvases with a 10 px inset; docks flush beside setup/chart pages.
    #[default]
    Floating,
    /// Always docked flush beside the main area.
    Docked,
}

/// Inspector placement over canvases.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum InspectorPlacement {
    /// Floating at the right edge of the canvas.
    #[default]
    Right,
    /// Floating immediately to the right of the project tree.
    ByTree,
    /// Docked flush on the right edge.
    Docked,
}

/// Model map component node rendering style.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum MapNodeStyle {
    /// Colored top category band with centered symbol and label.
    #[default]
    Band,
    /// Quiet tinted tile with duotone symbol and name below.
    Tile,
    /// Outlined wireframe tile with thin category border.
    Outline,
}

/// 3D viewport colorbar legend placement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum LegendPos {
    /// Horizontal colorbar centered at the bottom of the free viewport area.
    #[default]
    Bottom,
    /// Vertical colorbar along the right edge of the free viewport area.
    Right,
}

/// 3D viewport background style.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum VpBackdrop {
    /// Subtle vertical studio gradient (`vp_bg` → `vp_bg_bottom`).
    #[default]
    Gradient,
    /// Flat solid fill (`vp_bg`).
    Flat,
}

/// User-configurable appearance and workspace chrome preferences.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppearancePrefs {
    pub chrome: ChromeStyle,
    pub accent: AccentStyle,
    pub density: Density,
    pub corners: CornerStyle,
    pub ribbon: RibbonMode,
    pub tree_layout: PanelLayout,
    pub inspector: InspectorPlacement,
    pub map_node: MapNodeStyle,
    pub legend_pos: LegendPos,
    pub vp_backdrop: VpBackdrop,
}

impl Default for AppearancePrefs {
    fn default() -> Self {
        Self {
            chrome: ChromeStyle::Neutral,
            accent: AccentStyle::Blue,
            density: Density::Compact,
            corners: CornerStyle::Tight,
            ribbon: RibbonMode::Full,
            tree_layout: PanelLayout::Floating,
            inspector: InspectorPlacement::Right,
            map_node: MapNodeStyle::Band,
            legend_pos: LegendPos::Bottom,
            vp_backdrop: VpBackdrop::Gradient,
        }
    }
}

static PREFS: OnceLock<RwLock<AppearancePrefs>> = OnceLock::new();
static PREFS_LOADER: OnceLock<fn() -> AppearancePrefs> = OnceLock::new();

/// Registers an optional host-side loader (e.g. disk persistence on desktop) called once before
/// the first read of [`prefs`]. Safe to omit on WASM.
pub fn set_prefs_loader(loader: fn() -> AppearancePrefs) {
    let _ = PREFS_LOADER.set(loader);
}

fn prefs_lock() -> &'static RwLock<AppearancePrefs> {
    PREFS.get_or_init(|| {
        let initial = PREFS_LOADER.get().map_or_else(AppearancePrefs::default, |f| f());
        RwLock::new(initial)
    })
}

/// Active appearance preferences.
pub fn prefs() -> AppearancePrefs {
    prefs_lock().read().map(|g| *g).unwrap_or_default()
}

/// Replaces the in-memory active appearance preferences and returns `true` if they changed.
pub fn replace_prefs(next: AppearancePrefs) -> bool {
    if let Ok(mut g) = prefs_lock().write() {
        if *g == next {
            return false;
        }
        *g = next;
        true
    } else {
        false
    }
}

/// Updates in-memory appearance preferences and immediately reapplies egui visuals.
pub fn set_prefs(ctx: &egui::Context, next: AppearancePrefs) {
    if replace_prefs(next) {
        apply_styles(ctx);
    }
}

// ------------------------------------------------------------------------ dynamic density & radius tokens

pub fn body_size() -> f32 {
    match prefs().density {
        Density::Compact => 12.5,
        Density::Regular => 13.0,
        Density::Roomy => 13.5,
    }
}

pub fn ctl_h() -> f32 {
    match prefs().density {
        Density::Compact => 24.0,
        Density::Regular => 28.0,
        Density::Roomy => 32.0,
    }
}

pub fn row_h() -> f32 {
    match prefs().density {
        Density::Compact => 23.0,
        Density::Regular => 26.0,
        Density::Roomy => 30.0,
    }
}

pub fn pad() -> f32 {
    match prefs().density {
        Density::Compact => 10.0,
        Density::Regular => 12.0,
        Density::Roomy => 16.0,
    }
}

pub fn gap() -> f32 {
    match prefs().density {
        Density::Compact => 6.0,
        Density::Regular => 8.0,
        Density::Roomy => 10.0,
    }
}

pub fn corner_scale() -> f32 {
    match prefs().corners {
        CornerStyle::Tight => 0.4,
        CornerStyle::Regular => 1.0,
        CornerStyle::Round => 1.5,
    }
}

pub fn r_sm() -> u8 {
    ((R_SM as f32 * corner_scale()).round() as u8).max(1)
}

pub fn r_md() -> u8 {
    ((R_MD as f32 * corner_scale()).round() as u8).max(2)
}

pub fn r_lg() -> u8 {
    ((R_LG as f32 * corner_scale()).round() as u8).max(3)
}

pub fn ribbon_groups_h() -> f32 {
    match prefs().ribbon {
        RibbonMode::Full => H_GROUPS_FULL,
        RibbonMode::Compact => H_GROUPS_COMPACT,
        RibbonMode::TabsOnly => 0.0,
    }
}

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

fn chrome_for(dark: bool) -> (ChromeStyle, bool) {
    (prefs().chrome, dark)
}

/// Fill of the top application bar (`--app`).
pub fn bar_fill(dark: bool) -> Color32 {
    bar_fill_for(prefs().chrome, dark)
}

pub fn bar_fill_for(chrome: ChromeStyle, dark: bool) -> Color32 {
    match (chrome, dark) {
        (ChromeStyle::Neutral, true) => Color32::from_gray(0x13),
        (ChromeStyle::Neutral, false) => Color32::from_gray(0xDC),
        (ChromeStyle::Slate, true) => Color32::from_rgb(0x1C, 0x1F, 0x26),
        (ChromeStyle::Slate, false) => Color32::from_rgb(0x34, 0x38, 0x40),
    }
}

/// True when the top application bar uses a dark surface (always in dark mode, and in Slate light mode).
pub fn bar_is_dark(dark: bool) -> bool {
    dark || prefs().chrome == ChromeStyle::Slate
}

/// Primary text and icons on the top application bar (`--app-ink`).
pub fn bar_ink(dark: bool) -> Color32 {
    bar_ink_for(prefs().chrome, dark)
}

pub fn bar_ink_for(chrome: ChromeStyle, dark: bool) -> Color32 {
    match (chrome, dark) {
        (ChromeStyle::Neutral, false) => Color32::from_gray(0x26),
        _ => Color32::from_rgb(0xE6, 0xEA, 0xF2),
    }
}

/// Inactive document tab text on the top application bar (`--app-dim`).
pub fn bar_dim(dark: bool) -> Color32 {
    bar_dim_for(prefs().chrome, dark)
}

pub fn bar_dim_for(chrome: ChromeStyle, dark: bool) -> Color32 {
    match (chrome, dark) {
        (ChromeStyle::Neutral, false) => Color32::from_gray(0x5C),
        (ChromeStyle::Slate, false) => Color32::from_rgb(0xAE, 0xB6, 0xC4),
        (_, true) => Color32::from_rgb(0x9A, 0xA3, 0xB2),
    }
}

/// Active document tab fill on the top application bar (`--app-tab`).
pub fn bar_tab(dark: bool) -> Color32 {
    match chrome_for(dark) {
        (ChromeStyle::Neutral, true) => Color32::from_gray(0x2A),
        (ChromeStyle::Neutral, false) => Color32::from_gray(0xF6),
        (ChromeStyle::Slate, true) => Color32::from_rgb(0x35, 0x3B, 0x47),
        (ChromeStyle::Slate, false) => Color32::from_rgb(0x4A, 0x50, 0x5C),
    }
}

/// Hover overlay fill on the top application bar (`--app-hover`).
pub fn bar_hover(dark: bool) -> Color32 {
    if bar_is_dark(dark) {
        Color32::from_rgba_unmultiplied(255, 255, 255, if dark { 23 } else { 28 })
    } else {
        Color32::from_rgba_unmultiplied(0, 0, 0, 18)
    }
}

/// Background fill of setup pages, model map canvas, and Home (`--page`).
pub fn page_fill(dark: bool) -> Color32 {
    page_fill_for(prefs().chrome, dark)
}

pub fn page_fill_for(chrome: ChromeStyle, dark: bool) -> Color32 {
    match (chrome, dark) {
        (ChromeStyle::Neutral, true) => Color32::from_gray(0x18),
        (ChromeStyle::Neutral, false) => Color32::from_gray(0xF0),
        (ChromeStyle::Slate, true) => Color32::from_rgb(0x1F, 0x23, 0x2B),
        (ChromeStyle::Slate, false) => Color32::from_rgb(0xF3, 0xF5, 0xF8),
    }
}

/// Primary elevated surface for ribbon, project tree, inspector, and cards (`--panel`).
pub fn panel_fill(dark: bool) -> Color32 {
    panel_fill_for(prefs().chrome, dark)
}

pub fn panel_fill_for(chrome: ChromeStyle, dark: bool) -> Color32 {
    match (chrome, dark) {
        (ChromeStyle::Neutral, true) => Color32::from_gray(0x21),
        (ChromeStyle::Neutral, false) => Color32::from_gray(0xFD),
        (ChromeStyle::Slate, true) => Color32::from_rgb(0x27, 0x2B, 0x34),
        (ChromeStyle::Slate, false) => Color32::WHITE,
    }
}

/// Secondary panel surface for table headers, footers, and ribbon wells (`--panel-2`).
pub fn panel_alt_fill(dark: bool) -> Color32 {
    panel_alt_fill_for(prefs().chrome, dark)
}

pub fn panel_alt_fill_for(chrome: ChromeStyle, dark: bool) -> Color32 {
    match (chrome, dark) {
        (ChromeStyle::Neutral, true) => Color32::from_gray(0x28),
        (ChromeStyle::Neutral, false) => Color32::from_gray(0xF4),
        (ChromeStyle::Slate, true) => Color32::from_rgb(0x2F, 0x34, 0x3E),
        (ChromeStyle::Slate, false) => Color32::from_rgb(0xF4, 0xF6, 0xF9),
    }
}

/// Recessed track fill for segmented controls, sliders, and code blocks (`--well`).
pub fn well_fill(dark: bool) -> Color32 {
    well_fill_for(prefs().chrome, dark)
}

pub fn well_fill_for(chrome: ChromeStyle, dark: bool) -> Color32 {
    match (chrome, dark) {
        (ChromeStyle::Neutral, true) => Color32::from_gray(0x1A),
        (ChromeStyle::Neutral, false) => Color32::from_gray(0xEE),
        (ChromeStyle::Slate, true) => Color32::from_rgb(0x20, 0x24, 0x2C),
        (ChromeStyle::Slate, false) => Color32::from_rgb(0xEE, 0xF1, 0xF5),
    }
}

/// Interactive hover fill (`--hover`).
pub fn hover_fill(dark: bool) -> Color32 {
    hover_fill_for(prefs().chrome, dark)
}

pub fn hover_fill_for(chrome: ChromeStyle, dark: bool) -> Color32 {
    match (chrome, dark) {
        (ChromeStyle::Neutral, true) => Color32::from_gray(0x30),
        (ChromeStyle::Neutral, false) => Color32::from_gray(0xED),
        (ChromeStyle::Slate, true) => Color32::from_rgb(0x36, 0x3D, 0x4A),
        (ChromeStyle::Slate, false) => Color32::from_rgb(0xED, 0xF1, 0xF6),
    }
}

/// Interactive pressed fill (`--press`).
pub fn press_fill(dark: bool) -> Color32 {
    match chrome_for(dark) {
        (ChromeStyle::Neutral, true) => Color32::from_gray(0x3A),
        (ChromeStyle::Neutral, false) => Color32::from_gray(0xE0),
        (ChromeStyle::Slate, true) => Color32::from_rgb(0x40, 0x48, 0x57),
        (ChromeStyle::Slate, false) => Color32::from_rgb(0xE1, 0xE7, 0xEF),
    }
}

/// Input field background (`--field`).
pub fn field_fill(dark: bool) -> Color32 {
    field_fill_for(prefs().chrome, dark)
}

pub fn field_fill_for(chrome: ChromeStyle, dark: bool) -> Color32 {
    match (chrome, dark) {
        (ChromeStyle::Neutral, true) => Color32::from_gray(0x13),
        (ChromeStyle::Neutral, false) => Color32::WHITE,
        (ChromeStyle::Slate, true) => Color32::from_rgb(0x1C, 0x1F, 0x26),
        (ChromeStyle::Slate, false) => Color32::WHITE,
    }
}

/// Fill of the home page's navigation sidebar (aligned with `page_fill`).
pub fn sidebar_fill(dark: bool) -> Color32 {
    page_fill(dark)
}

/// Fill of schematic, diagram and plot canvases (aligned with `page_fill`).
pub fn canvas_fill(dark: bool) -> Color32 {
    page_fill(dark)
}

/// Fill of cards and tables, and when hovered.
pub fn card_fill(dark: bool, hovered: bool) -> Color32 {
    if hovered { hover_fill(dark) } else { panel_fill(dark) }
}

/// Outline of cards and tables.
pub fn card_stroke(dark: bool) -> Color32 {
    border_default(dark)
}

/// Fill of assistant / chat message bubbles (distinct from `panel_fill` in both themes).
pub fn bubble_fill(dark: bool) -> Color32 {
    if dark { panel_alt_fill(true) } else { well_fill(false) }
}

/// Translucent background of floating tooltips, hover readouts and popovers (`--scrim`).
pub fn popover_fill(dark: bool) -> Color32 {
    let p = panel_fill(dark);
    Color32::from_rgba_unmultiplied(p.r(), p.g(), p.b(), 238)
}

/// Border of floating tooltips, hover readouts and popovers.
pub fn popover_stroke(dark: bool) -> Color32 {
    border_default(dark)
}

/// Translucent backdrop plate behind 3D / plot HUD pills and colorbars (`--scrim`).
pub fn scrim_fill(dark: bool) -> Color32 {
    popover_fill(dark)
}

/// Primary body text color (`--ink`).
pub fn ink_primary(dark: bool) -> Color32 {
    ink_primary_for(prefs().chrome, dark)
}

pub fn ink_primary_for(chrome: ChromeStyle, dark: bool) -> Color32 {
    match (chrome, dark) {
        (ChromeStyle::Neutral, true) => Color32::from_gray(0xE0),
        (ChromeStyle::Neutral, false) => Color32::from_gray(0x26),
        (ChromeStyle::Slate, true) => Color32::from_rgb(0xDE, 0xE2, 0xE8),
        (ChromeStyle::Slate, false) => Color32::from_rgb(0x1B, 0x24, 0x30),
    }
}

/// Secondary label text color (`--ink2`).
pub fn ink_secondary(dark: bool) -> Color32 {
    ink_secondary_for(prefs().chrome, dark)
}

pub fn ink_secondary_for(chrome: ChromeStyle, dark: bool) -> Color32 {
    match (chrome, dark) {
        (ChromeStyle::Neutral, true) => Color32::from_gray(0xBA),
        (ChromeStyle::Neutral, false) => Color32::from_gray(0x4C),
        (ChromeStyle::Slate, true) => Color32::from_rgb(0xB4, 0xBB, 0xC8),
        (ChromeStyle::Slate, false) => Color32::from_rgb(0x4A, 0x58, 0x68),
    }
}

/// Muted caption / unit / counter text color (`--ink3`).
pub fn ink_muted(dark: bool) -> Color32 {
    ink_muted_for(prefs().chrome, dark)
}

pub fn ink_muted_for(chrome: ChromeStyle, dark: bool) -> Color32 {
    match (chrome, dark) {
        (ChromeStyle::Neutral, true) => Color32::from_gray(0x99),
        (ChromeStyle::Neutral, false) => Color32::from_gray(0x66),
        (ChromeStyle::Slate, true) => Color32::from_rgb(0xA6, 0xAE, 0xBB),
        (ChromeStyle::Slate, false) => Color32::from_rgb(0x5F, 0x6B, 0x7A),
    }
}

/// Subtle structural hairline / divider stroke inside cards (`--rule`).
pub fn border_subtle(dark: bool) -> Color32 {
    match chrome_for(dark) {
        (ChromeStyle::Neutral, true) => Color32::from_gray(0x30),
        (ChromeStyle::Neutral, false) => Color32::from_gray(0xE6),
        (ChromeStyle::Slate, true) => Color32::from_rgb(0x35, 0x3B, 0x47),
        (ChromeStyle::Slate, false) => Color32::from_rgb(0xE6, 0xEA, 0xF0),
    }
}

/// Default outline stroke for cards, panels, and frames (`--border`).
pub fn border_default(dark: bool) -> Color32 {
    match chrome_for(dark) {
        (ChromeStyle::Neutral, true) => Color32::from_gray(0x3A),
        (ChromeStyle::Neutral, false) => Color32::from_gray(0xD8),
        (ChromeStyle::Slate, true) => Color32::from_rgb(0x3F, 0x45, 0x52),
        (ChromeStyle::Slate, false) => Color32::from_rgb(0xD5, 0xDB, 0xE3),
    }
}

/// Control outline stroke (`--ctl-border`).
pub fn border_strong(dark: bool) -> Color32 {
    match chrome_for(dark) {
        (ChromeStyle::Neutral, true) => Color32::from_gray(0x48),
        (ChromeStyle::Neutral, false) => Color32::from_gray(0xC6),
        (ChromeStyle::Slate, true) => Color32::from_rgb(0x4A, 0x52, 0x62),
        (ChromeStyle::Slate, false) => Color32::from_rgb(0xC3, 0xCB, 0xD6),
    }
}

/// Elevation shadow for small controls (`--sh1`).
pub fn shadow_ctl(dark: bool) -> Shadow {
    Shadow {
        offset: [0, 1],
        blur: 2,
        spread: 0,
        color: if dark { Color32::from_black_alpha(76) } else { Color32::from_rgba_unmultiplied(20, 30, 45, 20) },
    }
}

/// Elevation shadow for floating cards, project tree, and inspector (`--sh2`).
pub fn shadow_card(dark: bool) -> Shadow {
    Shadow {
        offset: [0, 4],
        blur: 16,
        spread: 0,
        color: if dark { Color32::from_black_alpha(88) } else { Color32::from_rgba_unmultiplied(20, 30, 45, 34) },
    }
}

/// Elevation shadow for sheets, popovers, and modal dialogs (`--sh3`).
pub fn shadow_sheet(dark: bool) -> Shadow {
    Shadow {
        offset: [0, 14],
        blur: 36,
        spread: 0,
        color: if dark { Color32::from_black_alpha(140) } else { Color32::from_rgba_unmultiplied(20, 30, 45, 66) },
    }
}

// ------------------------------------------------------------------------ status & semantic accents

/// Error text and icons (`--err`): >= 4.5:1 on panels, cards and hover in both themes.
pub fn error(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(0xF5, 0x90, 0x89) } else { Color32::from_rgb(0xB3, 0x26, 0x1E) }
}

/// Warning text and icons (`--warn`): >= 4.5:1 on panels, cards and hover in both themes.
pub fn warn(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(0xEC, 0xAA, 0x46) } else { Color32::from_rgb(0x8A, 0x52, 0x00) }
}

/// Unsaved-changes marker (uses dark-theme brightness when painted on a dark app bar).
pub fn unsaved(dark: bool) -> Color32 {
    if bar_is_dark(dark) { Color32::from_rgb(0xEC, 0xAA, 0x46) } else { Color32::from_rgb(0x8A, 0x52, 0x00) }
}

/// Primary accent text, active tab indicator, and ribbon icons (`--accent-ink`).
pub fn accent(dark: bool) -> Color32 {
    match (prefs().accent, dark) {
        (AccentStyle::Blue, true) => Color32::from_rgb(0x9C, 0xC7, 0xF5),
        (AccentStyle::Blue, false) => Color32::from_rgb(0x1A, 0x50, 0x7F),
        (AccentStyle::Current, true) => Color32::from_rgb(0x9C, 0xC7, 0xF5),
        (AccentStyle::Current, false) => Color32::from_rgb(0x18, 0x54, 0xB2),
        (AccentStyle::Teal, true) => Color32::from_rgb(0x7F, 0xDA, 0xCE),
        (AccentStyle::Teal, false) => Color32::from_rgb(0x0B, 0x5D, 0x57),
    }
}

/// Informational / status text color (aligned with `--accent-ink`).
pub fn info(dark: bool) -> Color32 {
    accent(dark)
}

/// Positive / success / ready color (`--ok`): >= 4.5:1 on panels, cards, hover, and ok-soft.
pub fn success(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(0x6F, 0xD0, 0x8C) } else { Color32::from_rgb(0x1B, 0x72, 0x38) }
}

/// Subassembly and expression contextual violet (`--ctx-violet`).
pub fn subassembly(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(0xB3, 0x9B, 0xEE) } else { Color32::from_rgb(0x6C, 0x3A, 0xAF) }
}

/// Expression contextual violet (`--ctx-violet`).
pub fn ctx_expr(dark: bool) -> Color32 {
    subassembly(dark)
}

/// Expression contextual soft fill (`--ctx-violet-soft`).
pub fn ctx_expr_bg(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(0x37, 0x2F, 0x4F) } else { Color32::from_rgb(0xEF, 0xE7, 0xFA) }
}

/// Sketch contextual green (`--ctx-green`).
pub fn ctx_sketch(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(0x46, 0xBE, 0x78) } else { Color32::from_rgb(0x05, 0x7A, 0x42) }
}

/// Sketch contextual soft fill (`--ctx-green-soft`).
pub fn ctx_sketch_bg(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(0x1F, 0x3B, 0x2B) } else { Color32::from_rgb(0xE2, 0xF4, 0xEA) }
}

/// Reserved contextual orange (`--ctx-orange`).
pub fn ctx_caution(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(0xE6, 0x9A, 0x55) } else { Color32::from_rgb(0xA4, 0x50, 0x00) }
}

/// Reserved contextual orange soft fill (`--ctx-orange-soft`).
pub fn ctx_caution_bg(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(0x45, 0x33, 0x1E) } else { Color32::from_rgb(0xFB, 0xEB, 0xD8) }
}

/// Subtle tinted banner / callout background for errors (`--err-soft`).
pub fn error_bg(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(0x44, 0x28, 0x2B) } else { Color32::from_rgb(0xFC, 0xE9, 0xE7) }
}

/// Subtle tinted banner / callout background for warnings (`--warn-soft`).
pub fn warn_bg(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(0x3D, 0x32, 0x20) } else { Color32::from_rgb(0xFD, 0xF1, 0xDA) }
}

/// Subtle tinted banner / callout background for success messages (`--ok-soft`).
pub fn success_bg(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(0x1F, 0x3A, 0x2B) } else { Color32::from_rgb(0xE2, 0xF3, 0xE7) }
}

/// Subtle tinted banner / callout background for informational notices (`--accent-soft`).
pub fn info_bg(dark: bool) -> Color32 {
    sel_bg(dark)
}

/// Solid error button / badge fill (pair with [`on_solid`]).
pub fn solid_error_bg(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(0xC4, 0x30, 0x2A) } else { Color32::from_rgb(0xB9, 0x24, 0x1E) }
}

/// Solid Run / success button fill (`--run`, pair with [`on_solid`]).
pub fn solid_success_bg(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(0x25, 0x81, 0x3F) } else { Color32::from_rgb(0x1F, 0x84, 0x43) }
}

/// Solid Run button hover fill (`--run-h`).
pub fn solid_success_hover(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(0x2D, 0x94, 0x49) } else { Color32::from_rgb(0x19, 0x70, 0x3A) }
}

/// Solid primary-accent button / slider / switch fill (`--accent`, pair with [`on_solid`]).
pub fn solid_accent_bg(dark: bool) -> Color32 {
    match (prefs().accent, dark) {
        (AccentStyle::Blue, true) => Color32::from_rgb(0x32, 0x76, 0xCC),
        (AccentStyle::Blue, false) => Color32::from_rgb(0x23, 0x6E, 0xAD),
        (AccentStyle::Current, true) => Color32::from_rgb(0x32, 0x76, 0xCC),
        (AccentStyle::Current, false) => Color32::from_rgb(0x1C, 0x5C, 0xBA),
        (AccentStyle::Teal, true) => Color32::from_rgb(0x17, 0x84, 0x7A),
        (AccentStyle::Teal, false) => Color32::from_rgb(0x0F, 0x76, 0x6E),
    }
}

// ------------------------------------------------------------------------ selection & project tree

/// Selection highlight and pressed ribbon button fill (`--accent-soft`).
pub fn sel_bg(dark: bool) -> Color32 {
    match (prefs().accent, dark) {
        (AccentStyle::Blue, true) => Color32::from_rgb(0x2A, 0x46, 0x6E),
        (AccentStyle::Blue, false) => Color32::from_rgb(0xE3, 0xEE, 0xF9),
        (AccentStyle::Current, true) => Color32::from_rgb(0x2A, 0x46, 0x6E),
        (AccentStyle::Current, false) => Color32::from_rgb(0xD6, 0xE8, 0xFC),
        (AccentStyle::Teal, true) => Color32::from_rgb(0x1D, 0x45, 0x41),
        (AccentStyle::Teal, false) => Color32::from_rgb(0xDC, 0xF1, 0xEE),
    }
}

/// Outline of a pressed/selected ribbon button or chip (`--accent-line`).
pub fn sel_line(dark: bool) -> Color32 {
    match (prefs().accent, dark) {
        (AccentStyle::Blue, true) => Color32::from_rgb(0x4F, 0x7F, 0xB8),
        (AccentStyle::Blue, false) => Color32::from_rgb(0x8F, 0xBD, 0xE3),
        (AccentStyle::Current, true) => Color32::from_rgb(0x4F, 0x7F, 0xB8),
        (AccentStyle::Current, false) => Color32::from_rgb(0x8D, 0xB4, 0xE8),
        (AccentStyle::Teal, true) => Color32::from_rgb(0x3B, 0x91, 0x8A),
        (AccentStyle::Teal, false) => Color32::from_rgb(0x7F, 0xC4, 0xBC),
    }
}

/// Project Tree selected-row background (paired with [`tree_sel_fg`]).
pub fn tree_sel_bg_for(dark: bool) -> Color32 {
    sel_bg(dark)
}

/// Project Tree selected-row foreground text (>= 4.5:1 on [`tree_sel_bg_for`]).
pub fn tree_sel_fg(dark: bool) -> Color32 {
    if dark { Color32::WHITE } else { accent(false) }
}

/// Project Tree accent color (icons, active filters, match counts).
pub fn tree_accent_for(dark: bool) -> Color32 {
    accent(dark)
}

/// Box-select overlay fill (theme-aware).
pub fn sel_box_fill_for(dark: bool) -> Color32 {
    let a = solid_accent_bg(dark);
    Color32::from_rgba_unmultiplied(a.r(), a.g(), a.b(), if dark { 48 } else { 38 })
}

/// Box-select overlay stroke (theme-aware).
pub fn sel_box_stroke_for(dark: bool) -> Color32 {
    accent(dark)
}

// ------------------------------------------------------------------------ component category & geometry tokens

/// Semantic component category for project tree icons and map coloring.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Category {
    Body,
    Constraint,
    Drive,
    Boundary,
    Flexible,
    Analysis,
    Control,
}

impl Category {
    pub const ALL: [Category; 7] = [
        Category::Body,
        Category::Constraint,
        Category::Drive,
        Category::Boundary,
        Category::Flexible,
        Category::Analysis,
        Category::Control,
    ];
}

/// Component category color (`--c-*`, >= 3.0:1 on page and panel in both themes).
pub fn category_color(cat: Category, dark: bool) -> Color32 {
    match (cat, dark) {
        (Category::Body, true) => Color32::from_rgb(0x6F, 0xAE, 0xF2),
        (Category::Body, false) => Color32::from_rgb(0x2B, 0x76, 0xC4),
        (Category::Constraint, true) => Color32::from_rgb(0xE8, 0xA6, 0x4A),
        (Category::Constraint, false) => Color32::from_rgb(0xB4, 0x69, 0x0E),
        (Category::Drive, true) => Color32::from_rgb(0xF0, 0x7A, 0x74),
        (Category::Drive, false) => Color32::from_rgb(0xC2, 0x3B, 0x36),
        (Category::Boundary, true) => Color32::from_rgb(0xB7, 0x94, 0xF0),
        (Category::Boundary, false) => Color32::from_rgb(0x7C, 0x49, 0xBE),
        (Category::Flexible, true) => Color32::from_rgb(0x4C, 0xC6, 0xA8),
        (Category::Flexible, false) => Color32::from_rgb(0x12, 0x80, 0x6B),
        (Category::Analysis, true) => Color32::from_rgb(0x62, 0xC0, 0xDE),
        (Category::Analysis, false) => Color32::from_rgb(0x1C, 0x7F, 0xA0),
        (Category::Control, true) => Color32::from_rgb(0xAA, 0xB2, 0xC0),
        (Category::Control, false) => Color32::from_rgb(0x5B, 0x64, 0x72),
    }
}

/// Geometry preview base colors (1D curve, 2D open curve, 3D shaded solid).
pub fn geom_line_preview(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(90, 175, 240) } else { Color32::from_rgb(25, 105, 195) }
}

pub fn geom_open_curve(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(235, 150, 40) } else { Color32::from_rgb(175, 92, 0) }
}

/// Uncolored shaded 3D solid base tint (`--mesh`).
pub fn geom_solid_preview(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(0x8A, 0x95, 0xA5) } else { Color32::from_rgb(0x70, 0x7E, 0x90) }
}

/// Feature and mesh edge color (`--edge`).
pub fn vp_edge(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(0x10, 0x14, 0x1A) } else { Color32::from_rgb(0x28, 0x30, 0x3C) }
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

/// Colorblind-safe Okabe-Ito / Tol derived trace stroke palette (>= 3.0:1 on page and panel in both themes).
pub fn series_line(index: usize, dark: bool) -> Color32 {
    const DARK: [Color32; 8] = [
        Color32::from_rgb(0x3D, 0x8F, 0xE0), // blue
        Color32::from_rgb(0xD9, 0x76, 0x1C), // orange
        Color32::from_rgb(0x2F, 0xB5, 0x8C), // bluish green
        Color32::from_rgb(0xB9, 0x4F, 0x95), // reddish purple
        Color32::from_rgb(0xB8, 0x96, 0x14), // gold
        Color32::from_rgb(0x24, 0x99, 0xC4), // sky cyan
        Color32::from_rgb(0xD9, 0x51, 0x3F), // vermillion
        Color32::from_rgb(0x8B, 0x78, 0xE0), // lavender
    ];
    const LIGHT: [Color32; 8] = [
        Color32::from_rgb(0x00, 0x66, 0xBC), // blue
        Color32::from_rgb(0xC4, 0x5E, 0x00), // orange
        Color32::from_rgb(0x00, 0x82, 0x5C), // bluish green
        Color32::from_rgb(0xAA, 0x38, 0x86), // reddish purple
        Color32::from_rgb(0x94, 0x72, 0x00), // ochre
        Color32::from_rgb(0x00, 0x7E, 0xA8), // sky cyan
        Color32::from_rgb(0xC2, 0x34, 0x1C), // vermillion
        Color32::from_rgb(0x66, 0x4A, 0xBC), // indigo
    ];
    if dark { DARK[index % DARK.len()] } else { LIGHT[index % LIGHT.len()] }
}

/// Matching trace label / table text palette (>= 4.5:1 on cards and panels in both themes).
pub fn series_text(index: usize, dark: bool) -> Color32 {
    const DARK: [Color32; 8] = [
        Color32::from_rgb(86, 168, 245),
        Color32::from_rgb(240, 146, 62),
        Color32::from_rgb(72, 198, 146),
        Color32::from_rgb(224, 134, 196),
        Color32::from_rgb(234, 206, 78),
        Color32::from_rgb(96, 202, 236),
        Color32::from_rgb(240, 118, 100),
        Color32::from_rgb(174, 160, 244),
    ];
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
    if dark { DARK[index % DARK.len()] } else { LIGHT[index % LIGHT.len()] }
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
    adapt_against(col, panel_fill(dark), dark, 4.6)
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

/// 3D viewport top background fill (`--vp1`).
pub fn vp_bg(dark: bool) -> Color32 {
    vp_bg_for(prefs().chrome, dark)
}

pub fn vp_bg_for(chrome: ChromeStyle, dark: bool) -> Color32 {
    match (chrome, dark) {
        (ChromeStyle::Neutral, true) => Color32::from_gray(0x2A),
        (ChromeStyle::Neutral, false) => Color32::from_gray(0xF6),
        (ChromeStyle::Slate, true) => Color32::from_rgb(0x33, 0x3A, 0x47),
        (ChromeStyle::Slate, false) => Color32::from_rgb(0xF0, 0xF3, 0xF7),
    }
}

/// 3D viewport bottom gradient fill (`--vp2`); equals `vp_bg` when `VpBackdrop::Flat` is selected.
pub fn vp_bg_bottom(dark: bool) -> Color32 {
    if prefs().vp_backdrop == VpBackdrop::Flat {
        return vp_bg(dark);
    }
    match chrome_for(dark) {
        (ChromeStyle::Neutral, true) => Color32::from_gray(0x1B),
        (ChromeStyle::Neutral, false) => Color32::from_gray(0xE2),
        (ChromeStyle::Slate, true) => Color32::from_rgb(0x23, 0x28, 0x31),
        (ChromeStyle::Slate, false) => Color32::from_rgb(0xCF, 0xD6, 0xE0),
    }
}

/// 3D viewport minor ground-grid / map dot / plot gridline color (`--grid`).
pub fn vp_grid_minor(dark: bool) -> Color32 {
    match chrome_for(dark) {
        (ChromeStyle::Neutral, true) => Color32::from_gray(0x2A),
        (ChromeStyle::Neutral, false) => Color32::from_gray(0xE0),
        (ChromeStyle::Slate, true) => Color32::from_rgb(0x2E, 0x34, 0x3F),
        (ChromeStyle::Slate, false) => Color32::from_rgb(0xDD, 0xE2, 0xE9),
    }
}

/// 3D viewport major ground-grid / plot axis line color (`--grid2`).
pub fn vp_grid_major(dark: bool) -> Color32 {
    match chrome_for(dark) {
        (ChromeStyle::Neutral, true) => Color32::from_gray(0x3A),
        (ChromeStyle::Neutral, false) => Color32::from_gray(0xCC),
        (ChromeStyle::Slate, true) => Color32::from_rgb(0x3D, 0x44, 0x51),
        (ChromeStyle::Slate, false) => Color32::from_rgb(0xC9, 0xD0, 0xDA),
    }
}

/// 3D viewport selection outline / highlight color.
pub fn vp_select(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(255, 210, 72) } else { Color32::from_rgb(196, 108, 0) }
}

/// 3D viewport coordinate-axis color (`0 = X`, `1 = Y`, `2 = Z`; >= 3.0:1 on [`vp_bg`]).
pub fn vp_axis(axis: usize, dark: bool) -> Color32 {
    match (axis % 3, dark) {
        (0, true) => Color32::from_rgb(0xEB, 0x5C, 0x52),
        (0, false) => Color32::from_rgb(0xC0, 0x2A, 0x22),
        (1, true) => Color32::from_rgb(0x58, 0xCE, 0x70),
        (1, false) => Color32::from_rgb(0x18, 0x86, 0x36),
        (_, true) => Color32::from_rgb(0x5C, 0xA0, 0xF8),
        (_, false) => Color32::from_rgb(0x1C, 0x5C, 0xC2),
    }
}

// ------------------------------------------------------------------------ egui Visuals, install & picker

pub fn visuals(dark: bool) -> Visuals {
    visuals_for(prefs(), dark)
}

pub fn visuals_for(p: AppearancePrefs, dark: bool) -> Visuals {
    let mut v = if dark { Visuals::dark() } else { Visuals::light() };
    let chrome = p.chrome;
    let panel = panel_fill_for(chrome, dark);
    let panel2 = panel_alt_fill_for(chrome, dark);
    let well = well_fill_for(chrome, dark);
    let hover = hover_fill_for(chrome, dark);
    let press = match (chrome, dark) {
        (ChromeStyle::Neutral, true) => Color32::from_gray(0x3A),
        (ChromeStyle::Neutral, false) => Color32::from_gray(0xE0),
        (ChromeStyle::Slate, true) => Color32::from_rgb(0x40, 0x48, 0x57),
        (ChromeStyle::Slate, false) => Color32::from_rgb(0xE1, 0xE7, 0xEF),
    };
    let field = field_fill_for(chrome, dark);
    let border = match (chrome, dark) {
        (ChromeStyle::Neutral, true) => Color32::from_gray(0x3A),
        (ChromeStyle::Neutral, false) => Color32::from_gray(0xD8),
        (ChromeStyle::Slate, true) => Color32::from_rgb(0x3F, 0x45, 0x52),
        (ChromeStyle::Slate, false) => Color32::from_rgb(0xD5, 0xDB, 0xE3),
    };
    let rule = match (chrome, dark) {
        (ChromeStyle::Neutral, true) => Color32::from_gray(0x30),
        (ChromeStyle::Neutral, false) => Color32::from_gray(0xE6),
        (ChromeStyle::Slate, true) => Color32::from_rgb(0x35, 0x3B, 0x47),
        (ChromeStyle::Slate, false) => Color32::from_rgb(0xE6, 0xEA, 0xF0),
    };
    let ctl_border = match (chrome, dark) {
        (ChromeStyle::Neutral, true) => Color32::from_gray(0x48),
        (ChromeStyle::Neutral, false) => Color32::from_gray(0xC6),
        (ChromeStyle::Slate, true) => Color32::from_rgb(0x4A, 0x52, 0x62),
        (ChromeStyle::Slate, false) => Color32::from_rgb(0xC3, 0xCB, 0xD6),
    };
    let ink = ink_primary_for(chrome, dark);
    let muted = ink_muted_for(chrome, dark);

    let rk = match p.corners {
        CornerStyle::Tight => 0.4,
        CornerStyle::Regular => 1.0,
        CornerStyle::Round => 1.5,
    };
    let r_small = ((R_SM as f32 * rk).round() as u8).max(1);
    let r_med = ((R_MD as f32 * rk).round() as u8).max(2);
    let r_large = ((R_LG as f32 * rk).round() as u8).max(3);

    v.panel_fill = panel;
    v.window_fill = panel;
    v.extreme_bg_color = field;
    v.faint_bg_color = panel2;
    v.code_bg_color = well;
    v.window_stroke = Stroke::new(1.0, border);
    v.window_corner_radius = CornerRadius::same(r_large);
    v.window_shadow = shadow_sheet(dark);
    v.popup_shadow = shadow_card(dark);

    v.widgets.noninteractive.bg_fill = panel;
    v.widgets.noninteractive.weak_bg_fill = panel;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, rule);
    v.widgets.noninteractive.fg_stroke.color = ink;
    v.widgets.noninteractive.corner_radius = CornerRadius::same(r_small);

    v.widgets.inactive.bg_fill = panel2;
    v.widgets.inactive.weak_bg_fill = panel2;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, ctl_border);
    v.widgets.inactive.fg_stroke.color = ink;
    v.widgets.inactive.corner_radius = CornerRadius::same(r_small);

    v.widgets.hovered.bg_fill = hover;
    v.widgets.hovered.weak_bg_fill = hover;
    v.widgets.hovered.bg_stroke = Stroke::new(1.0, ctl_border);
    v.widgets.hovered.fg_stroke.color = ink;
    v.widgets.hovered.corner_radius = CornerRadius::same(r_small);

    v.widgets.active.bg_fill = press;
    v.widgets.active.weak_bg_fill = press;
    v.widgets.active.bg_stroke = Stroke::new(1.0, accent(dark));
    v.widgets.active.fg_stroke.color = ink;
    v.widgets.active.corner_radius = CornerRadius::same(r_small);

    v.widgets.open.bg_fill = hover;
    v.widgets.open.weak_bg_fill = hover;
    v.widgets.open.bg_stroke = Stroke::new(1.0, ctl_border);
    v.widgets.open.fg_stroke.color = ink;
    v.widgets.open.corner_radius = CornerRadius::same(r_small);

    v.weak_text_color = Some(muted);
    v.error_fg_color = error(dark);
    v.warn_fg_color = warn(dark);
    v.hyperlink_color = accent(dark);
    v.selection.bg_fill = sel_bg(dark);
    v.selection.stroke = Stroke::new(1.0, accent(dark));
    v.handle_shape = egui::style::HandleShape::Circle;
    v.slider_trailing_fill = true;
    v.window_corner_radius = CornerRadius::same(r_med);
    v.menu_corner_radius = CornerRadius::same(r_med);
    v
}

/// Applies the active appearance preferences to both dark and light egui styles, using `heading`
/// for `TextStyle::Heading`.
pub fn apply_styles_with_heading(ctx: &egui::Context, heading: FontId) {
    let p = prefs();
    let bs = body_size();
    let g = gap();
    let pd = pad();
    let ch = ctl_h();
    for theme in [Theme::Dark, Theme::Light] {
        ctx.set_visuals_of(theme, visuals_for(p, theme == Theme::Dark));
        ctx.style_mut_of(theme, |s| {
            s.text_styles.insert(TextStyle::Small, FontId::proportional(FONT_MIN));
            s.text_styles.insert(TextStyle::Body, FontId::proportional(bs));
            s.text_styles.insert(TextStyle::Button, FontId::proportional(bs));
            s.text_styles.insert(TextStyle::Monospace, FontId::monospace(12.0));
            s.text_styles.insert(TextStyle::Heading, heading.clone());
            s.interaction.tooltip_delay = 0.15;
            s.spacing.window_margin = Margin::same(pd as i8);
            s.spacing.button_padding = vec2(g + 2.0, ((ch - bs) * 0.32).clamp(2.5, 6.0));
            s.spacing.item_spacing = vec2(g, (g - 1.0).max(4.0));
            s.spacing.interact_size.y = ch;
            s.spacing.scroll = egui::style::ScrollStyle {
                bar_width: 8.0,
                handle_min_length: 24.0,
                ..egui::style::ScrollStyle::thin()
            };
        });
    }
}

/// Applies the active appearance preferences using egui's default proportional heading font.
pub fn apply_styles(ctx: &egui::Context) {
    apply_styles_with_heading(ctx, FontId::proportional(17.0));
}

/// Configures dark and light styles with default fonts (suitable for `omp-web` / WASM).
pub fn install(ctx: &egui::Context) {
    apply_styles(ctx);
}

/// Compact Light / Dark / System theme picker combo box.
pub fn picker_combo(ui: &mut egui::Ui, id_salt: &str) {
    let current = ui.ctx().options(|o| o.theme_preference);
    let label = match current {
        ThemePreference::System => "Theme: Auto",
        ThemePreference::Light => "Theme: Light",
        ThemePreference::Dark => "Theme: Dark",
    };
    egui::ComboBox::from_id_salt(id_salt).selected_text(label).width(104.0).show_ui(ui, |ui| {
        for (pref, text) in
            [(ThemePreference::System, "System"), (ThemePreference::Light, "Light"), (ThemePreference::Dark, "Dark")]
        {
            if ui.selectable_label(current == pref, text).clicked() {
                ui.ctx().set_theme(pref);
            }
        }
    });
}
