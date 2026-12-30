//! Desktop light and dark theme adapter over [`omp_ui::theme`].
//!
//! Adds bundled Ubuntu / IBM Plex Mono typography, disk-persisted appearance preferences,
//! `OMP_THEME` env override, `omp::library` / `omp::geom` color mappings, and embedded CAD UI
//! kit palette synchronization.

#![allow(dead_code)]

use std::path::PathBuf;

use eframe::egui::{self, Color32, FontData, FontDefinitions, FontFamily, FontId, RichText, Theme};

pub use omp_ui::theme::{
    AccentStyle, AppearancePrefs, Category, ChromeStyle, CornerStyle, Density, FONT_MIN, H_DRAWER, H_STATUS, H_TABS,
    H_TRANSPORT, InspectorPlacement, LegendPos, MapNodeStyle, PanelLayout, R_LG, R_MD, R_SM, RibbonMode, SP_LG,
    SP_MD, SP_SM, SP_XS, VpBackdrop, W_FORM_FIELD, W_FORM_LABEL, W_INSPECTOR, W_PAGE, W_STUDY_BLOCK, W_TREE, accent, adapt_for_theme,
    adapt_text_for_theme, bar_dim, bar_fill, bar_hover, bar_ink, bar_is_dark, bar_tab, body_size, border_default,
    border_strong, border_subtle, canvas_fill, card_fill, card_stroke, category_color, contrast_ink, ctl_h,
    ctx_caution, ctx_expr, ctx_expr_bg, ctx_sketch, ctx_sketch_bg, cursor_now, error, error_bg, field_fill, gap,
    geom_line_preview, geom_solid_preview, gizmo_box, gizmo_plane, gizmo_sphere, hover_fill, iface_active,
    iface_palette, info, info_bg, ink_muted, ink_primary, ink_secondary, on_solid, order_line, pad, page_fill,
    panel_alt_fill, panel_fill, popover_fill, popover_stroke, press_fill, r_lg, r_md, r_sm, relative_luminance,
    ribbon_groups_h, row_h, scrim_fill, sel_bg, sel_box_fill_for, sel_box_stroke_for, sel_line, series_line,
    series_text, shadow_card, shadow_ctl, shadow_sheet, solid_accent_bg, solid_error_bg, solid_success_bg,
    solid_success_hover, subassembly, success, success_bg, tree_accent_for, tree_sel_bg_for, tree_sel_fg, unsaved,
    vp_axis, vp_bg, vp_bg_bottom, vp_edge, vp_grid_major, vp_grid_minor, vp_select, warn, warn_bg, well_fill,
};

// ------------------------------------------------------------------------ disk-persisted appearance prefs

fn prefs_path() -> PathBuf {
    omp::mcp::config::config_dir().join("appearance.json")
}

fn load_prefs_from_disk() -> AppearancePrefs {
    if cfg!(test) {
        return AppearancePrefs::default();
    }
    std::fs::read_to_string(prefs_path())
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn save_prefs_to_disk(p: &AppearancePrefs) {
    if cfg!(test) {
        return;
    }
    let path = prefs_path();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(p) {
        let _ = std::fs::write(path, json);
    }
}

/// Active appearance preferences (lazily loaded from the user config dir on desktop).
pub fn prefs() -> AppearancePrefs {
    omp_ui::theme::set_prefs_loader(load_prefs_from_disk);
    omp_ui::theme::prefs()
}

/// Updates appearance preferences, saves them to disk, and immediately reapplies egui visuals.
pub fn set_prefs(ctx: &egui::Context, next: AppearancePrefs) {
    omp_ui::theme::set_prefs_loader(load_prefs_from_disk);
    if !omp_ui::theme::replace_prefs(next) {
        return;
    }
    save_prefs_to_disk(&next);
    apply_styles(ctx);
}

/// Mutates active appearance preferences via `f`, persists, and reapplies egui visuals if changed.
pub fn update_prefs(ctx: &egui::Context, f: impl FnOnce(&mut AppearancePrefs)) {
    let mut p = prefs();
    f(&mut p);
    set_prefs(ctx, p);
}

// ------------------------------------------------------------------------ bundled font weights

const FONT_FAMILY_MEDIUM: &str = "ubuntu-medium";
const FONT_FAMILY_SEMIBOLD: &str = "ubuntu-bold";

/// Medium-weight font ID at `size` pt.
pub fn font_medium(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(FONT_FAMILY_MEDIUM.into()))
}

/// Semibold/bold-weight font ID at `size` pt.
pub fn font_semibold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(FONT_FAMILY_SEMIBOLD.into()))
}

/// Medium-weight `RichText` using the bundled Ubuntu Medium typeface.
pub fn medium(text: impl Into<String>) -> RichText {
    RichText::new(text).family(FontFamily::Name(FONT_FAMILY_MEDIUM.into()))
}

/// Semibold/bold-weight `RichText` using the bundled Ubuntu Bold typeface.
pub fn semibold(text: impl Into<String>) -> RichText {
    RichText::new(text).family(FontFamily::Name(FONT_FAMILY_SEMIBOLD.into()))
}

fn install_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    fonts.font_data.insert(
        "ubuntu_regular".into(),
        FontData::from_static(include_bytes!("../../assets/fonts/Ubuntu-Regular.ttf")).into(),
    );
    fonts.font_data.insert(
        "ubuntu_medium".into(),
        FontData::from_static(include_bytes!("../../assets/fonts/Ubuntu-Medium.ttf")).into(),
    );
    fonts.font_data.insert(
        "ubuntu_bold".into(),
        FontData::from_static(include_bytes!("../../assets/fonts/Ubuntu-Bold.ttf")).into(),
    );
    fonts.font_data.insert(
        "plex_mono".into(),
        FontData::from_static(include_bytes!("../../assets/fonts/IBMPlexMono-Regular.ttf")).into(),
    );

    let prop_fallbacks = fonts.families.get(&FontFamily::Proportional).cloned().unwrap_or_default();
    let mono_fallbacks = fonts.families.get(&FontFamily::Monospace).cloned().unwrap_or_default();

    let mut reg_list = vec!["ubuntu_regular".to_owned()];
    reg_list.extend(prop_fallbacks.iter().cloned());
    fonts.families.insert(FontFamily::Proportional, reg_list);

    let mut med_list = vec!["ubuntu_medium".to_owned(), "ubuntu_regular".to_owned()];
    med_list.extend(prop_fallbacks.iter().cloned());
    fonts.families.insert(FontFamily::Name(FONT_FAMILY_MEDIUM.into()), med_list);

    let mut bold_list = vec!["ubuntu_bold".to_owned(), "ubuntu_medium".to_owned(), "ubuntu_regular".to_owned()];
    bold_list.extend(prop_fallbacks);
    fonts.families.insert(FontFamily::Name(FONT_FAMILY_SEMIBOLD.into()), bold_list);

    for (name, weight) in [
        ("ui-medium", FONT_FAMILY_MEDIUM),
        ("ui-semibold", FONT_FAMILY_SEMIBOLD),
        ("ui-bold", FONT_FAMILY_SEMIBOLD),
    ] {
        if let Some(list) = fonts.families.get(&FontFamily::Name(weight.into())).cloned() {
            fonts.families.insert(FontFamily::Name(name.into()), list);
        }
    }

    let mut mono_list = vec!["plex_mono".to_owned()];
    mono_list.extend(mono_fallbacks);
    fonts.families.insert(FontFamily::Monospace, mono_list);

    ctx.set_fonts(fonts);
}

// ------------------------------------------------------------------------ omp-core domain & dimension tokens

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

// ------------------------------------------------------------------------ embedded CAD UI kit palette sync

/// Synchronizes the embedded CAD UI kit (`solidcraft_embed_ui::theme`) with the active app palette so
/// the Geometry tab, CAD ribbon, and timeline match the rest of the workspace.
pub fn sync_solidcraft(dark: bool) {
    solidcraft_embed_ui::sync_theme(dark);
    let mut t = if dark { solidcraft_embed_ui::theme::Tokens::dark() } else { solidcraft_embed_ui::theme::Tokens::light() };
    t.app_bar = bar_fill(dark);
    t.app_bar_separator = border_subtle(dark);
    t.toolbar = panel_fill(dark);
    t.panel = panel_fill(dark);
    t.panel_header = panel_alt_fill(dark);
    t.border = border_default(dark);
    t.text = ink_primary(dark);
    t.text_dim = ink_muted(dark);
    t.accent = solid_accent_bg(dark);
    t.accent_soft = sel_bg(dark);
    t.on_accent = on_solid(t.accent);
    t.sketch_accent = ctx_sketch(dark);
    t.sketch_ink = ctx_sketch(dark);
    t.sketch_soft = ctx_sketch_bg(dark);
    t.error = error(dark);
    t.warning = warn(dark);
    t.icon = ink_primary(dark);
    t.timeline = panel_alt_fill(dark);
    t.hover = hover_fill(dark);
    t.control_height = ctl_h();
    t.control_radius = r_sm();
    t.radius_sm = r_sm();
    t.radius_md = r_md();
    t.radius_lg = r_lg();
    t.form_ink = ink_primary(dark);
    t.form_dim = ink_muted(dark);
    t.form_primary = accent(dark);
    t.form_primary_fill = solid_accent_bg(dark);
    t.form_error = error(dark);
    t.form_error_fill = error_bg(dark);
    t.form_success = success(dark);
    t.form_success_fill = success_bg(dark);
    t.axis_x = vp_axis(0, dark);
    t.axis_y = vp_axis(1, dark);
    t.axis_z = vp_axis(2, dark);
    solidcraft_embed_ui::theme::set_custom(Some(solidcraft_embed_ui::theme::Custom { dark, tokens: t }));
}

/// Applies the active appearance preferences to both dark and light egui styles and syncs the CAD UI kit.
pub fn apply_styles(ctx: &egui::Context) {
    omp_ui::theme::set_prefs_loader(load_prefs_from_disk);
    omp_ui::theme::apply_styles_with_heading(ctx, font_semibold(17.0));
    sync_solidcraft(ctx.style_of(ctx.theme()).visuals.dark_mode);
}

/// Configures bundled fonts and dark/light styles; call once when the app starts.
pub fn install(ctx: &egui::Context) {
    install_fonts(ctx);
    apply_styles(ctx);
    if let Ok(t) = std::env::var("OMP_THEME") {
        match t.to_ascii_lowercase().as_str() {
            "light" => ctx.set_theme(egui::ThemePreference::Light),
            "dark" => ctx.set_theme(egui::ThemePreference::Dark),
            _ => {}
        }
    }
    sync_solidcraft(ctx.style_of(ctx.theme()).visuals.dark_mode);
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
    let mut pref = current;
    let options = [
        (egui::ThemePreference::System, sys_label),
        (egui::ThemePreference::Light, "Light"),
        (egui::ThemePreference::Dark, "Dark"),
    ];
    if super::viewkit::segmented(ui, &mut pref, &options) {
        ui.ctx().set_theme(pref);
        sync_solidcraft(ui.ctx().style_of(ui.ctx().theme()).visuals.dark_mode);
    }
}

/// Category of a component kind: the one rule behind the colors of the model map, the project tree,
/// the component library and the map legend (see [`category_color`]).
pub fn component_category(d: &omp::library::CompDef) -> Category {
    use omp::library::Cat;
    let k = d.kind;
    if omp::control::is_control(k) {
        return Category::Control;
    }
    if d.cat == Cat::Analysis
        || k.contains("probe")
        || k.ends_with("_mic")
        || k.starts_with("ac_")
        || k.starts_with("wbm_")
    {
        return Category::Analysis;
    }
    if k.starts_with("motor_")
        || k.contains("actuator")
        || matches!(
            k,
            "force"
                | "torque_source"
                | "applied_torque"
                | "engine"
                | "prescribed_motion"
                | "vehicle_driver"
                | "el_vsource"
                | "el_isource"
                | "el_clock"
                | "el_pattern"
                | "el_foc"
                | "el_dc_ctrl"
                | "el_vhz"
                | "mag_mmf"
                | "th_heat"
                | "gas_source"
                | "vt_actuator"
        )
    {
        return Category::Drive;
    }
    if d.cat == Cat::Boundary
        || k.ends_with("_bc")
        || matches!(
            k,
            "fix" | "ground"
                | "el_ground"
                | "el_gnd"
                | "mag_ground"
                | "th_amb"
                | "gas_ambient"
                | "cfd_inlet"
                | "cfd_outlet"
                | "vehicle_terrain"
        )
    {
        return Category::Boundary;
    }
    if d.cat == Cat::Flexible || d.is_family("fe") || k == "peri_solid" {
        return Category::Flexible;
    }
    let link = ["valve", "pipe", "duct", "spring", "damper", "gear", "clutch", "brake", "bushing"];
    if d.cat == Cat::Connection
        || link.iter().any(|w| k.contains(w))
        || matches!(
            k,
            "th_cond"
                | "th_conv"
                | "th_rad"
                | "el_r"
                | "el_l"
                | "el_c"
                | "el_switch"
                | "el_diode"
                | "mag_reluctance"
                | "mag_core"
                | "mag_pm"
                | "mag_motion_link"
                | "mag_winding"
        )
    {
        return Category::Constraint;
    }
    Category::Body
}

#[cfg(test)]
mod tests {
    use super::*;
    use omp::geom::GeomDim;
    use omp::library::{Dim, Domain};
    use omp_ui::theme::{
        bar_dim_for, bar_fill_for, bar_ink_for, bubble_fill, contrast_ratio, geom_open_curve, hover_fill_for,
        ink_secondary_for, page_fill_for, panel_alt_fill_for, panel_fill_for, visuals, visuals_for, vp_bg_for,
        well_fill_for,
    };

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
        let p = AppearancePrefs { chrome: ChromeStyle::Neutral, ..AppearancePrefs::default() };
        for dark in [true, false] {
            let v = visuals_for(p, dark);
            for (name, c) in [
                ("panel_fill", v.panel_fill),
                ("window_fill", v.window_fill),
                ("extreme_bg_color", v.extreme_bg_color),
                ("faint_bg_color", v.faint_bg_color),
                ("code_bg_color", v.code_bg_color),
                ("bar_fill", bar_fill_for(ChromeStyle::Neutral, dark)),
                ("page_fill", page_fill_for(ChromeStyle::Neutral, dark)),
                ("panel_alt_fill", panel_alt_fill_for(ChromeStyle::Neutral, dark)),
                ("well_fill", well_fill_for(ChromeStyle::Neutral, dark)),
                ("hover_fill", hover_fill_for(ChromeStyle::Neutral, dark)),
                ("vp_bg", vp_bg_for(ChromeStyle::Neutral, dark)),
            ] {
                assert_eq!(c.r(), c.g(), "{name} (dark={dark}) has R!=G: {c:?}");
                assert_eq!(c.g(), c.b(), "{name} (dark={dark}) has G!=B: {c:?}");
            }
            assert_ne!(bubble_fill(dark), v.panel_fill, "bubble_fill must differ from panel_fill (dark={dark})");
        }
    }

    #[test]
    fn slate_chrome_shares_low_chroma_cool_hue() {
        let p = AppearancePrefs { chrome: ChromeStyle::Slate, ..AppearancePrefs::default() };
        for dark in [true, false] {
            let v = visuals_for(p, dark);
            for (name, c) in [
                ("panel_fill", v.panel_fill),
                ("faint_bg_color", v.faint_bg_color),
                ("code_bg_color", v.code_bg_color),
                ("bar_fill", bar_fill_for(ChromeStyle::Slate, dark)),
                ("page_fill", page_fill_for(ChromeStyle::Slate, dark)),
                ("hover_fill", hover_fill_for(ChromeStyle::Slate, dark)),
                ("vp_bg", vp_bg_for(ChromeStyle::Slate, dark)),
            ] {
                assert!(c.b() >= c.g() && c.g() >= c.r(), "{name} (dark={dark}) is not cool-tinted: {c:?}");
                assert!(c.b() - c.r() <= 24, "{name} (dark={dark}) chroma too high: {c:?}");
            }
            assert_aa_text(
                "slate bar_ink on bar_fill",
                bar_ink_for(ChromeStyle::Slate, dark),
                bar_fill_for(ChromeStyle::Slate, dark),
            );
            assert_aa_text(
                "slate bar_dim on bar_fill",
                bar_dim_for(ChromeStyle::Slate, dark),
                bar_fill_for(ChromeStyle::Slate, dark),
            );
        }
    }

    #[test]
    fn text_tokens_meet_wcag_aa() {
        for chrome in [ChromeStyle::Neutral, ChromeStyle::Slate] {
            let p = AppearancePrefs { chrome, ..AppearancePrefs::default() };
            for dark in [true, false] {
                let v = visuals_for(p, dark);
                let panel = panel_fill_for(chrome, dark);
                let panel2 = panel_alt_fill_for(chrome, dark);
                let page = page_fill_for(chrome, dark);
                let hover = hover_fill_for(chrome, dark);
                let hardest_bg = hover;

                assert_aa_text("body on panel", v.text_color(), panel);
                assert_aa_text("body on panel2", v.text_color(), panel2);
                assert_aa_text("body on page", v.text_color(), page);
                assert_aa_text("body on hover", v.text_color(), hover);
                assert_aa_text("secondary on panel", ink_secondary_for(chrome, dark), panel);
                assert_aa_text("secondary on hover", ink_secondary_for(chrome, dark), hover);
                assert_aa_text("weak on panel", v.weak_text_color(), panel);
                assert_aa_text("weak on panel2", v.weak_text_color(), panel2);
                assert_aa_text("weak on hover", v.weak_text_color(), hover);
                assert_aa_text("bar_ink on bar", bar_ink_for(chrome, dark), bar_fill_for(chrome, dark));
                assert_aa_text("bar_dim on bar", bar_dim_for(chrome, dark), bar_fill_for(chrome, dark));

                assert_aa_text("error", error(dark), hardest_bg);
                assert_aa_text("warn", warn(dark), hardest_bg);
                assert_aa_text("success", success(dark), hardest_bg);
                assert_aa_text("info", info(dark), hardest_bg);
                assert_aa_text("accent", accent(dark), hardest_bg);
                assert_aa_text("subassembly", subassembly(dark), hardest_bg);
                assert_aa_text("ctx_sketch", ctx_sketch(dark), panel);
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
                    assert_aa_text(&format!("dim_badge({tag}, dark={dark})"), c, panel);
                }
                for d in Dim::ALL {
                    assert_aa_text(&format!("dim_color({d:?}, dark={dark})"), dim_color(d, dark), panel);
                }
                for i in 0..8 {
                    assert_aa_text(&format!("series_text({i}, dark={dark})"), series_text(i, dark), panel);
                }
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
                assert_aa_ui(&format!("series_line({i}, dark={dark}) on panel"), series_line(i, dark), v.panel_fill);
            }
            for cat in Category::ALL {
                assert_aa_ui(&format!("category_color({cat:?}, dark={dark})"), category_color(cat, dark), v.panel_fill);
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
