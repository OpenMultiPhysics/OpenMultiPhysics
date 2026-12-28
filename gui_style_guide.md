# OpenMultiPhysics GUI style guide

This guide documents the visual design language, color system, typography, spacing, iconography, layout chrome, interaction patterns, and companion UI surfaces of the OpenMultiPhysics (`omp`) desktop application.

The desktop application is built with **Rust**, **eframe / egui**, and **wgpu** (`omp/src/app/`). Every token, dimension, font, and shortcut below is sourced directly from the codebase so designers, contributors, and reviewers share one unambiguous reference.

---

## Contents

1. [Design principles](#1-design-principles)
2. [Brand identity and visual assets](#2-brand-identity-and-visual-assets)
3. [Theme architecture and accessibility](#3-theme-architecture-and-accessibility)
4. [Color tokens](#4-color-tokens)
5. [Typography and number formatting](#5-typography-and-number-formatting)
6. [Density, spacing, corner radii, elevation, and scrollbars](#6-density-spacing-corner-radii-elevation-and-scrollbars)
7. [Procedural vector icon system](#7-procedural-vector-icon-system)
8. [Window chrome, workflow ribbon, status bar, and layout](#8-window-chrome-workflow-ribbon-status-bar-and-layout)
9. [Navigation, inspector, sheets, and preferences](#9-navigation-inspector-sheets-and-preferences)
10. [Shared UI primitives, study cards, and form controls](#10-shared-ui-primitives-study-cards-and-form-controls)
11. [2D Model Map canvas](#11-2d-model-map-canvas)
12. [3D viewports, rendering HUDs, and scientific colormaps](#12-3d-viewports-rendering-huds-and-scientific-colormaps)
13. [Results workspace and 2D plotting](#13-results-workspace-and-2d-plotting)
14. [Geometry workspace and sheets](#14-geometry-workspace-and-sheets)
15. [Assistant and Markdown styling](#15-assistant-and-markdown-styling)
16. [Keyboard shortcuts and interaction conventions](#16-keyboard-shortcuts-and-interaction-conventions)
17. [Companion surfaces (`omp-web`, HTML 3D, reports, telemetry HUD)](#17-companion-surfaces-omp-web-html-3d-reports-telemetry-hud)
18. [Contributor checklist for new GUI work](#18-contributor-checklist-for-new-gui-work)

---

## 1. Design principles

1. **Pure neutral chrome, saturated data**
   All structural surfaces (application bar, workflow ribbon, panels, sidebars, cards, canvases, and 3D viewports) use pure neutral greys (`R == G == B`) by default, with an optional cool low-chroma Slate chrome in Advanced appearance. Color is reserved for engineering semantics: physics domains, component categories, contextual modes (sketch green, expression and sub-assembly violet), plot series, scientific colormaps, selection state, and diagnostics.
2. **Dual-theme parity and guaranteed contrast**
   Both Dark and Light themes are configured simultaneously at startup (`omp/src/app/theme.rs`) and updated live when appearance preferences change. Automated unit tests enforce **WCAG 2.1 AA** contrast ratios across Neutral and Slate chrome:
   - Text and semantic labels: `>= 4.5:1` against panels, cards, hover fills, and application bars.
   - Non-text UI strokes, domain wires, categories, axes, and plot series: `>= 3.0:1` against canvases and viewports.
3. **Dense engineering clarity without cramping**
   Compact density (`24 px` controls, `23 px` rows, `12.5 px` body) and tight corners (`2 / 2 / 4 px`) maximize canvas area in every workspace, while forms stay in one readable column of at most `960 px`. Canvases bleed edge-to-edge under floating panels, ribbon command groups collapse right-to-left without crowding Run, and the `Model` Project Tree auto-collapses below `1240 px` down to the `1000 × 640` minimum window size.
4. **Resolution-independent consistency**
   Every UI and component icon is rendered procedurally on a shared `24 × 24` vector grid with uniform stroke weight (`1.75` grid units), round caps/joins, and automatic 16%-alpha duotone fills on closed primary shapes at `>= 18 px`, ensuring identical crispness across macOS, Linux, Windows, and arbitrary zoom levels.
5. **Non-destructive, reversible feedback**
   Numeric fields validate on commit (Enter or focus loss) rather than mid-typing, invalid inputs retain the draft with clear red framing while preserving the last valid model value, expression-driven values highlight in contextual violet (`ctx_expr` / `ctx_expr_bg`), and alignment snapping can be toggled globally or bypassed temporarily by holding `Alt`.

---

## 2. Brand identity and visual assets

All brand files live in `assets/` (usage policy in `TRADEMARKS.md`):

| Asset | Dimensions / format | Role |
| :--- | :--- | :--- |
| `assets/logo.svg` | `512 × 512` SVG | Four-element multiphysics crest (Water, Earth, Fire, Air) inside a deep ocean-blue ring (`#155799 → #0F3F7A → #0B2E59`). |
| `assets/logo-icon.svg` | `512 × 512` SVG | Rounded-square (`rx=108`) dark navy/teal app tile (`#0D1E42 → #0D3B66 → #0E6D8C`) with silver-white crest ring. |
| `assets/logo-wordmark-dark.svg` | `1062 × 182` SVG | Crest + wordmark (`Open` weight 500 + `MultiPhysics` weight 700, `#F8FAFC`) for dark backgrounds. |
| `assets/logo-wordmark-light.svg` | `1062 × 182` SVG | Crest + wordmark (`#0F223D`) for light backgrounds. |
| `assets/icon.png` / `icon-1024.png` | `512 × 512` / `1024 × 1024` PNG | Window/taskbar icon embedded in `omp/src/main.rs` and painted at `20 × 20 px` in the application bar and Home sidebar. |
| `assets/omp.ico` | Multi-size Windows ICO | Native Windows executable/taskbar icon (7 resolutions from `16 × 16` upward). |
| `assets/hdri/` | 4 × 1K `.hdr` environments | Embedded environment maps for Enhanced and Path traced 3D rendering. |

### Elemental crest palette (brand only, not UI chrome)
- **Water (Fluids)**: `#0369A1` → `#0EA5E9` → `#38BDF8` / `#7DD3FC`
- **Earth (Structures / Mechanics)**: `#047857` → `#059669` → `#22C55E` → `#86EFAC`
- **Fire (Thermal / Combustion)**: `#EA580C` → `#F97316` → `#FBBF24` → `#FEF08A`
- **Air (Gas / Acoustics)**: Dark mode `#60A5FA → #CBD5E1 → #F8FAFC`; Light mode `#334155 → #64748B → #CBD5E1`

---

## 3. Theme architecture and accessibility

Source of truth: `omp/src/app/theme.rs`.

- **Startup installation (`theme::install`)**: Loads bundled fonts (`install_fonts`), applies active `AppearancePrefs` to both `Theme::Dark` and `Theme::Light` slots on `egui::Context` (`apply_styles`), honors `OMP_THEME=light` or `OMP_THEME=dark`, and synchronizes the embedded SolidCraft CAD UI kit (`sync_solidcraft`).
- **Persisted appearance preferences (`AppearancePrefs`)**: Stored in `<config_dir>/appearance.json` and applied live via `theme::set_prefs` / `theme::update_prefs`:
  - `chrome`: `ChromeStyle::Neutral` (default) or `ChromeStyle::Slate`
  - `accent`: `AccentStyle::Blue` (default), `AccentStyle::Current` (labeled **Cobalt**), or `AccentStyle::Teal`
  - `density`: `Density::Compact` (default), `Density::Regular`, or `Density::Roomy`
  - `corners`: `CornerStyle::Tight` (default), `CornerStyle::Regular`, or `CornerStyle::Round`
  - `ribbon`: `RibbonMode::Full` (default), `RibbonMode::Compact`, or `RibbonMode::TabsOnly`
  - `tree_layout`: `PanelLayout::Floating` (default) or `PanelLayout::Docked`
  - `inspector`: `InspectorPlacement::Right` (default), `InspectorPlacement::ByTree`, or `InspectorPlacement::Docked`
  - `map_node`: `MapNodeStyle::Band` (default), `MapNodeStyle::Tile`, or `MapNodeStyle::Outline`
  - `legend_pos`: `LegendPos::Bottom` (default) or `LegendPos::Right`
  - `vp_backdrop`: `VpBackdrop::Gradient` (default) or `VpBackdrop::Flat`
- **Theme selection (`theme::picker`)**: Defaults to `ThemePreference::System` (displays `System (Dark)` or `System (Light)` when active), with manual `Light` and `Dark` overrides in Preferences.
- **Runtime contrast helpers**:
  - `theme::relative_luminance(col)` and `theme::contrast_ratio(a, b)` — WCAG 2.1 sRGB linearization.
  - `theme::contrast_ink(bg)` / `theme::on_solid(bg)` — selects `#FFFFFF` or `gray(24)` (`#181818`), whichever yields higher contrast on a solid fill.
  - `theme::adapt_for_theme(col, dark)` — binary-searches luminance until curve/stroke contrast against `canvas_fill` reaches `>= 3.2:1`.
  - `theme::adapt_text_for_theme(col, dark)` — adapts colored text/table labels until contrast against `panel_fill` reaches `>= 4.6:1`.

---

## 4. Color tokens

### 4.1 Structural chrome surfaces

The default desktop theme uses `ChromeStyle::Neutral` (pure grey `R == G == B`). Optional `ChromeStyle::Slate` uses cool low-chroma slate surfaces with a dark application bar in both Light and Dark themes (`bar_is_dark(dark) == true`). Companion web and HTML 3D surfaces use the companion Neutral tokens listed in [Section 17](#17-companion-surfaces-omp-web-html-3d-reports-telemetry-hud).

| Token (`theme::*` / `Visuals`) | Neutral Dark | Neutral Light | Slate Dark | Slate Light | Usage |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `bar_fill` (`--app`) | `#131313` | `#DCDCDC` | `#1C1F26` | `#343840` | Top application bar (`38 px`) |
| `bar_ink` (`--app-ink`) | `#E6EAF2` | `#262626` | `#E6EAF2` | `#E6EAF2` | Primary text and icons on application bar |
| `bar_dim` (`--app-dim`) | `#9AA3B2` | `#5C5C5C` | `#9AA3B2` | `#AEB6C4` | Inactive document tab text on application bar |
| `bar_tab` (`--app-tab`) | `#2A2A2A` | `#F6F6F6` | `#353B47` | `#4A505C` | Active document tab and active bar button fill |
| `bar_hover` (`--app-hover`) | `rgba(255,255,255,23)` | `rgba(0,0,0,18)` | `rgba(255,255,255,23)` | `rgba(255,255,255,28)` | Application bar hover fill |
| `page_fill` / `canvas_fill` / `sidebar_fill` (`--page`) | `#181818` | `#F0F0F0` | `#1F232B` | `#F3F5F8` | Setup pages, Model Map canvas, 2D plots, Home sidebar |
| `panel_fill` / `window_fill` (`--panel`) | `#212121` | `#FDFDFD` | `#272B34` | `#FFFFFF` | Workflow ribbon, Project Tree, Inspector, sheets, cards |
| `panel_alt_fill` / `faint_bg_color` (`--panel-2`) | `#282828` | `#F4F4F4` | `#2F343E` | `#F4F6F9` | Table headers, sheet headers, status bar, resting widget fill |
| `well_fill` / `code_bg_color` (`--well`) | `#1A1A1A` | `#EEEEEE` | `#20242C` | `#EEF1F5` | Recessed tracks, search pill, switch tracks, code blocks |
| `hover_fill` (`--hover`) | `#303030` | `#EDEDED` | `#363D4A` | `#EDF1F6` | Hovered rows, cards, ribbon buttons, open menus |
| `press_fill` (`--press`) | `#3A3A3A` | `#E0E0E0` | `#404857` | `#E1E7EF` | Pressed control fill |
| `field_fill` / `extreme_bg_color` (`--field`) | `#131313` | `#FFFFFF` | `#1C1F26` | `#FFFFFF` | Text inputs, numeric fields, 2D sketch canvas |
| `bubble_fill` | `#282828` (`panel_alt_fill`) | `#EEEEEE` (`well_fill`) | `#2F343E` | `#EEF1F5` | Assistant user message bubbles (distinct from `panel_fill`) |
| `popover_fill` / `scrim_fill` (`--scrim`) | `panel_fill` @ alpha `238` | `panel_fill` @ alpha `238` | `panel_fill` @ alpha `238` | `panel_fill` @ alpha `238` | Floating tooltips, hover readouts, HUD plates, interface callouts |

### 4.2 Borders and text ink

| Token (`theme::*`) | Neutral Dark | Neutral Light | Slate Dark | Slate Light | Usage |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `border_subtle` (`--rule`) | `#303030` | `#E6E6E6` | `#353B47` | `#E6EAF0` | Internal hairlines, row dividers, ribbon group separators |
| `border_default` / `card_stroke` / `popover_stroke` (`--border`) | `#3A3A3A` | `#D8D8D8` | `#3F4552` | `#D5DBE3` | Card, panel, floating overlay, and sheet outlines |
| `border_strong` (`--ctl-border`) | `#484848` | `#C6C6C6` | `#4A5262` | `#C3CBD6` | Control outlines (`inactive` / `hovered` / `open` widgets) |
| `ink_primary` (`--ink`) | `#E0E0E0` | `#262626` | `#DEE2E8` | `#1B2430` | Primary body copy, widget labels, headings |
| `ink_secondary` (`--ink2`) | `#BABABA` | `#4C4C4C` | `#B4BBC8` | `#4A5868` | Form labels, inactive ribbon tabs, table headers |
| `ink_muted` (`--ink3` / `weak_text_color`) | `#999999` | `#666666` | `#A6AEBB` | `#5F6B7A` | Captions, units, counters, status hints (`>= 4.5:1` AA) |

### 4.3 Accent ramps (`AccentStyle`)

| Accent option (Preferences label) | Token | Dark Theme | Light Theme | Usage |
| :--- | :--- | :--- | :--- | :--- |
| **Blue** (`AccentStyle::Blue`, default) | `solid_accent_bg` (`--accent`) | `#3276CC` | `#236EAD` | Primary CTAs, switches, progress fills (pair with `on_solid`) |
| | `accent` / `info` (`--accent-ink`) | `#9CC7F5` | `#1A507F` | Active tab indicator, ribbon icons, links, focus stroke |
| | `sel_bg` (`--accent-soft`) | `#2A466E` | `#E3EEF9` | Selected rows, pressed ribbon toggles, `info_bg` |
| | `sel_line` (`--accent-line`) | `#4F7FB8` | `#8FBDE3` | Selected button/card border, map selection halo |
| **Cobalt** (`AccentStyle::Current`) | `solid_accent_bg` | `#3276CC` | `#1C5CBA` | Classic deeper blue solid accent |
| | `accent` / `info` | `#9CC7F5` | `#1854B2` | Text/icon accent |
| | `sel_bg` / `sel_line` | `#2A466E` / `#4F7FB8` | `#D6E8FC` / `#8DB4E8` | Selection fill and border |
| **Teal** (`AccentStyle::Teal`) | `solid_accent_bg` | `#17847A` | `#0F766E` | Teal solid accent |
| | `accent` / `info` | `#7FDACE` | `#0B5D57` | Text/icon accent |
| | `sel_bg` / `sel_line` | `#1D4541` / `#3B918A` | `#DCF1EE` / `#7FC4BC` | Selection fill and border |

### 4.4 Semantic, status, and contextual accents

| Token (`theme::*`) | Dark Theme | Light Theme | Usage |
| :--- | :--- | :--- | :--- |
| `success` / `success_bg` | `#6FD08C` / `#1F3A2B` | `#1B7238` / `#E2F3E7` | Ready state, healthy checks, live indicator dot, meets-criterion badges |
| `solid_success_bg` / `solid_success_hover` | `#25813F` / `#2D9449` | `#1F8443` / `#19703A` | Run split button fill and hover fill (`--run` / `--run-h`) |
| `warn` / `warn_bg` | `#ECAA46` / `#3D3220` | `#8A5200` / `#FDF1DA` | Warnings, search match highlights, caution banners |
| `unsaved` | `#ECAA46` (when `bar_is_dark`) | `#8A5200` | Unsaved-changes dot (`r = 3.0 px`) on document tabs |
| `error` / `error_bg` | `#F59089` / `#44282B` | `#B3261E` / `#FCE9E7` | Validation errors, invalid numeric field frames, error banners |
| `solid_error_bg` | `#C4302A` | `#B9241E` | `Stop` button, destructive CTAs, frameless Close hover |
| `ctx_expr` / `subassembly` (`--ctx-violet`) | `#B39BEE` | `#6C3AAF` | Expression-driven inputs, evaluated `= value` readouts, Sub-assembly tab & blocks |
| `ctx_expr_bg` (`--ctx-violet-soft`) | `#372F4F` | `#EFE7FA` | Soft violet tint on expression fields and Sub-assembly contextual tab |
| `ctx_sketch` / `ctx_sketch_bg` (`--ctx-green`) | `#46BE78` / `#1F3B2B` | `#057A42` / `#E2F4EA` | Active Sketch contextual tab and Finish sketch group |
| `ctx_caution` / `ctx_caution_bg` (`--ctx-orange`) | `#E69A55` / `#45331E` | `#A45000` / `#FBEBD8` | Reserved contextual caution accent |
| `tree_sel_bg_for` / `tree_sel_fg` | `sel_bg(true)` / `#FFFFFF` | `sel_bg(false)` / `accent(false)` | Project Tree selected row background and foreground |
| `sel_box_fill_for` / `sel_box_stroke_for` | `solid_accent_bg` @ alpha `48` / `accent` | `solid_accent_bg` @ alpha `38` / `accent` | Shift-drag marquee box selection on Model Map |

### 4.5 Component category palette (`theme::category_color`)

Used in the Project Tree, component icons, and `MapColorMode::PartType` (`>= 3.0:1` on `page_fill` and `panel_fill`):

| Category (`theme::Category`) | Dark Theme | Light Theme | Project Tree group |
| :--- | :--- | :--- | :--- |
| `Body` | `#6FAEF2` | `#2B76C4` | Bodies & parts |
| `Constraint` | `#E8A64A` | `#B4690E` | Joints & constraints |
| `Drive` | `#F07A74` | `#C23B36` | Thermal, fluids & drives |
| `Boundary` | `#B794F0` | `#7C49BE` | Loads & boundaries |
| `Flexible` | `#4CC6A8` | `#12806B` | Flexible / FEA |
| `Analysis` | `#62C0DE` | `#1C7FA0` | Probes & analysis |
| `Control` | `#AAB2C0` | `#5B6472` | Electrical & control |

### 4.6 Physical interface domains (`theme::domain_color`)

Used for interface markers (squares for owners, circles for connectors) and connection wires on the Model Map (`>= 3.0:1` UI contrast on `canvas_fill`):

| Domain | Dark Theme | Light Theme |
| :--- | :--- | :--- |
| `Mech` | `#78AFFF` `rgb(120,175,255)` | `#2062C4` `rgb(32,98,196)` |
| `Shaft` | `#F5AC41` `rgb(245,172,65)` | `#B06200` `rgb(176,98,0)` |
| `Vehicle` | `#69D294` `rgb(105,210,148)` | `#168648` `rgb(22,134,72)` |
| `Acoustic` | `#C686FA` `rgb(198,134,250)` | `#843EC0` `rgb(132,62,192)` |
| `Electric` | `#F26A66` `rgb(242,106,102)` | `#C02A2A` `rgb(192,42,42)` |
| `Magnetic` | `#4CC6B6` `rgb(76,198,182)` | `#0E8074` `rgb(14,128,116)` |
| `Signal` | `#9EA2AC` `rgb(158,162,172)` | `#5E626C` `rgb(94,98,108)` |
| `Heat` | `#FA8038` `rgb(250,128,56)` | `#C44A0C` `rgb(196,74,12)` |
| `Gas` | `#54CAE0` `rgb(84,202,224)` | `#0E7C94` `rgb(14,124,148)` |
| `Fluid` | `#589AF4` `rgb(88,154,244)` | `#1A5EC4` `rgb(26,94,196)` |
| `Refrigerant` | `#3EC4A8` `rgb(62,196,168)` | `#0E8068` `rgb(14,128,104)` |
| `Valvetrain` | `#CCA266` `rgb(204,162,102)` | `#906024` `rgb(144,96,36)` |
| `Liquid` | `#6094F0` `rgb(96,148,240)` | `#2254C0` `rgb(34,84,192)` |
| `Duct` | `#F286C6` `rgb(242,134,198)` | `#B23480` `rgb(178,52,128)` |

### 4.7 Dimensionality, geometry, and 3D viewport tokens

- **Component Library dimensionality (`theme::dim_color`)**:
  - `0D`: `#E6A24C` (dark) / `#8E4A08` (light)
  - `1D`: `#64C670` (dark) / `#14702C` (light)
  - `2D`: `#5CB2E4` (dark) / `#106090` (light)
  - `3D`: `#B28CEB` (dark) / `#683AA8` (light)
- **Geometry dimension badges (`theme::dim_badge`)**:
  - `1D`: `#5FAFF0` / `#1456AC`; `2D`: `#64C88C` / `#127038`; `3D`: `#E6A555` / `#8E4A08`.
- **Geometry previews and selector gizmos**:
  - Line preview: `#5AAFF0` / `#1969C3`; Open curve: `#EB9628` / `#AF5C00`; Solid preview (`--mesh`): `#8A95A5` / `#707E90`; Feature/mesh edges (`vp_edge`): `#10141A` / `#28303C`.
  - Active interface highlight (`iface_active`): `#FFD746` / `#B46400`; 6-color `iface_palette` for multi-interface highlighting.
  - Selector gizmos: Plane `#5AC8FF` / `#1476C8`, Box `#6EE191` / `#168842`, Sphere `#E18CF0` / `#942AAC`.
- **3D viewport studio backdrop, ground grid, selection, and axes**:
  - Studio backdrop gradient (`vp_bg` → `vp_bg_bottom`, or flat `vp_bg` when `VpBackdrop::Flat`):
    - Neutral: `#2A2A2A` → `#1B1B1B` (dark); `#F6F6F6` → `#E2E2E2` (light).
    - Slate: `#333A47` → `#232831` (dark); `#F0F3F7` → `#CFD6E0` (light).
  - Ground grid minor / major (`vp_grid_minor` / `vp_grid_major`): Neutral `#2A2A2A` / `#3A3A3A` (dark), `#E0E0E0` / `#CCCCCC` (light); Slate `#2E343F` / `#3D4451` (dark), `#DDE2E9` / `#C9D0DA` (light).
  - Selection outline (`vp_select`): `#FFD248` / `#C46C00`.
  - Axes (`vp_axis`): **X** `#EB5C52` / `#C02A22`, **Y** `#58CE70` / `#188636`, **Z** `#5CA0F8` / `#1C5CC2`.

### 4.8 Plot series palette (colorblind-safe Okabe-Ito / Tol derived)

`theme::series_line(i, dark)` provides 8 dark-mode readable categorical trace strokes (`>= 3.0:1` on `page_fill` and `panel_fill`); `theme::series_text(i, dark)` provides matching high-contrast label inks (`>= 4.5:1` on panels and cards):

| Index | Hue | Dark Line (`series_line`) | Dark Text (`series_text`) | Light Line (`series_line`) | Light Text (`series_text`) |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 0 | Blue | `#3D8FE0` | `#56A8F5` | `#0066BC` | `#005CAC` |
| 1 | Orange | `#D9761C` | `#F0923E` | `#C45E00` | `#A24A00` |
| 2 | Bluish green | `#2FB58C` | `#48C692` | `#00825C` | `#00704E` |
| 3 | Reddish purple | `#B94F95` | `#E086C4` | `#AA3886` | `#982C76` |
| 4 | Gold / Ochre | `#B89614` | `#EACE4E` | `#947200` | `#7C5E00` |
| 5 | Sky cyan | `#2499C4` | `#60CAEC` | `#007EA8` | `#006C92` |
| 6 | Vermillion | `#D9513F` | `#F07664` | `#C2341C` | `#AE2814` |
| 7 | Lavender / Indigo | `#8B78E0` | `#AEA0F4` | `#664ABC` | `#5C40B0` |

Special plot guides: Animation playhead `cursor_now` `#F5CA44` / `#B06800`; Harmonic order line `order_line` `#F0AC40` / `#A65C00`.

---

## 5. Typography and number formatting

### 5.1 Bundled typefaces

Fonts are embedded at compile time from `omp/assets/fonts/` in `theme::install_fonts` and prepended ahead of egui's built-in fallback symbol/emoji fonts:

| File | Family / weight | Registered egui family | License |
| :--- | :--- | :--- | :--- |
| `omp/assets/fonts/Ubuntu-Regular.ttf` | Ubuntu Regular | `FontFamily::Proportional` | Ubuntu Font Licence 1.0 (Copyright 2011 Canonical Ltd.) |
| `omp/assets/fonts/Ubuntu-Medium.ttf` | Ubuntu Medium | `FontFamily::Name("ubuntu-medium")` (`theme::medium` / `font_medium`) | Ubuntu Font Licence 1.0 (Copyright 2011 Canonical Ltd.) |
| `omp/assets/fonts/Ubuntu-Bold.ttf` | Ubuntu Bold | `FontFamily::Name("ubuntu-bold")` (`theme::semibold` / `font_semibold`) | Ubuntu Font Licence 1.0 (Copyright 2011 Canonical Ltd.) |
| `omp/assets/fonts/IBMPlexMono-Regular.ttf` | IBM Plex Mono Regular | `FontFamily::Monospace` | SIL Open Font License 1.1 (Copyright 2017 IBM Corp.) |

See `THIRD_PARTY_NOTICES.md` and `licenses/fonts/` for complete font license texts.

### 5.2 Type scale

A strict **`FONT_MIN = 11.0 pt`** floor applies to all UI copy:

| Style / role | Family | Size (pt) | Where used |
| :--- | :--- | :---: | :--- |
| `TextStyle::Small` (`FONT_MIN`) | Ubuntu Regular | `11.0` | Badges, colorbar ticks, ribbon group labels, axis chips, status metadata |
| `TextStyle::Monospace` | IBM Plex Mono | `12.0` | Numeric tables, code blocks, expression readouts, HUD overlays, shortcuts, file paths |
| `TextStyle::Body` | Ubuntu Regular | `12.5` / `13.0` / `13.5` | Default labels, inspector rows, descriptions (tracks `Density::Compact` / `Regular` / `Roomy`) |
| `TextStyle::Button` | Ubuntu Regular | `12.5` / `13.0` / `13.5` | Standard buttons, chips, menu items (tracks `Density`) |
| `TextStyle::Heading` | Ubuntu Bold | `17.0` | Section headings, Preferences page headers, primary dialog titles |
| Ribbon tabs & card titles | Ubuntu Medium / Bold | `12.5` | Workspace tabs, Project Tree header, card headers, filter card headers |
| KPI values | IBM Plex Mono | `15.0` | `viewkit::kpi_card` primary metric readouts |
| Sheet, modal & dialog titles | Ubuntu Bold | `13.5` / `13.0` | Unified `panel_alt_fill` header bars (`detach::modal_sheet`, `detach::styled_modal` at `13.5 pt`; `detach::styled_window` at `13.0 pt`) |
| Page titles | Ubuntu Bold | `28.0` | Home Start / Recent / Examples top headings |
| Markdown headings (`#`–`####`) | Proportional | `1.55×`, `1.30×`, `1.12×`, `1.04×` | Relative to base body font, with rules under H1 and H2 |

### 5.3 Engineering number formatting

- **Display and plot ticks (`viewkit::fmt2` / `fmt_tick` / `fmt_unit` / `fmt_time` / `fmt_length`)**: Up to 2 decimal places in `[1e-2, 1e5)`, compact scientific notation (`3.4e-3`, `1.23e5`) outside that range, trailing zeros trimmed, `-0` normalized to `0`, `NaN` rendered as `–`, infinities as `∞` / `-∞`. Times auto-scale across `s`, `ms`, `µs`, `ns`; lengths across `m`, `mm`, `µm`, `nm`. Log axes format decades cleanly (`1e-3`, `1e2`, or `0.01`..`100` in `omp-web`).
- **Editable numeric inputs (`fmt_sci` / `parse_sci`)**: Preserves up to 9 significant digits; accepts plain decimals, `e`/`E` notation, Unicode minus `−`, underscores, and `1x10^-6` / `1×10^-6` expressions; rejects `NaN`/`Inf`.

---

## 6. Density, spacing, corner radii, elevation, and scrollbars

All base constants and dynamic getters live in `omp/src/app/theme.rs`.

### 6.1 Density presets (`theme::Density`)

| Preset | Control height (`ctl_h`) | Row height (`row_h`) | Body size (`body_size`) | Window margin (`pad`) | Widget gap (`gap`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Compact** (default) | `24.0 px` | `23.0 px` | `12.5 pt` | `10.0 px` | `6.0 px` |
| **Regular** | `28.0 px` | `26.0 px` | `13.0 pt` | `12.0 px` | `8.0 px` |
| **Roomy** | `32.0 px` | `30.0 px` | `13.5 pt` | `16.0 px` | `10.0 px` |

Base spacing steps remain available as `SP_XS = 4.0`, `SP_SM = 8.0`, `SP_MD = 12.0`, `SP_LG = 16.0`. Global `tooltip_delay` is `0.15 s`.

### 6.2 Corner radius presets (`theme::CornerStyle`)

Base radii are `R_SM = 4`, `R_MD = 6`, `R_LG = 10` scaled dynamically by `corner_scale()` (`r_sm()`, `r_md()`, `r_lg()`):

| Preset | Scale | `r_sm()` (controls, chips, badges) | `r_md()` (cards, popovers, windows) | `r_lg()` (sheets, floating panels, hero cards) |
| :--- | :---: | :---: | :---: | :---: |
| **Tight** (default) | `0.4×` | `2 px` | `2 px` | `4 px` |
| **Regular** | `1.0×` | `4 px` | `6 px` | `10 px` |
| **Round** | `1.5×` | `6 px` | `9 px` | `15 px` |

### 6.3 Elevation shadows and scrollbars

| Token | Offset / blur / spread | Dark color | Light color | Usage |
| :--- | :---: | :--- | :--- | :--- |
| `shadow_ctl` (`--sh1`) | `[0, 1]`, blur `2`, spread `0` | `rgba(0,0,0,76)` | `rgba(20,30,45,20)` | Floating collapsed toggle pills, compact elevated controls |
| `shadow_card` (`--sh2`) | `[0, 4]`, blur `16`, spread `0` | `rgba(0,0,0,88)` | `rgba(20,30,45,34)` | Floating Project Tree, Inspector, Navigator, popups |
| `shadow_sheet` (`--sh3`) | `[0, 14]`, blur `36`, spread `0` | `rgba(0,0,0,140)` | `rgba(20,30,45,66)` | Centered modal sheets and dialogs |

- **Scrollbars (`ScrollStyle`)**: `bar_width = 8.0 px`, `handle_min_length = 24.0 px`, built on `ScrollStyle::thin()`.

---

## 7. Procedural vector icon system

Source: `omp/src/app/icons/` (`mod.rs`, `pen.rs`, `ui.rs`, `views.rs`, `comp_mech.rs`, `comp_phys.rs`).

### 7.1 Construction and duotone rules
- **Canvas**: `24.0 × 24.0` coordinate grid (`GRID = 24.0`, origin top-left, `+y` down).
- **Stroke weight**: Uniform `STROKE = 1.75` grid units. Secondary detail (hatching, schematic ticks, internal lines) uses `Pen::thin(...)` at `0.6 × STROKE = 1.05`.
- **Primitives (`Pen`)**: `line`, `poly`, `closed`, `rect`, `fill_rect`, `circle`, `ellipse`, `arc`, `ellipse_arc`, `bezier`, `quad`, `wave`, `zigzag`, `head`, `arrow`, `fill`, `dot`.
- **Automatic duotone fill (`icons::paint` / `icons::paint_duotone`)**:
  - At `>= 18.0 px` (or explicitly via `icons::paint_duotone`, used in large `24 px` ribbon icons, the Study block, and `MapNodeStyle::Tile`), every closed primary outline (`Op::Path { closed: true, w >= 0.85 * STROKE }`) and primary circle (`Op::Circle`) automatically receives an ear-clipped **16% alpha** tint fill of the icon's foreground color before strokes are painted.
  - Below `18.0 px`, icons render as crisp single-color line art so small controls and tree rows stay uncluttered.
- **Scaling and rendering**:
  - Scales by `k = min(w, h) / 24.0`; clamps primary strokes to `>= 1.0 px`, thin strokes to `>= 0.75 px`, and dots to `>= 1.05 px`.
  - Below `13.0 px`, thin strokes dim by `gamma_multiply(0.78)`.
  - Round caps and sharp-corner joins (`dot < 0.95`) are synthesized for opaque strokes (`alpha == 255`) and skipped for translucent strokes to prevent alpha double-blending knots.
  - Tessellated `Op` lists are cached per icon name in a global `OnceLock<RwLock<HashMap>>`.
  - `icons::to_svg_for_kit` converts any app `Icon` into a `64 × 64` SVG with `#93c5fd` closed-shape fill for embedded SolidCraft CAD UI kit registration.

### 7.2 Icon modules and sizes
- **`ui.rs`**: Application chrome, navigation, file actions, run/media controls, CAD operations, status glyphs, physics domain badges (`PHYS_*`), and generic fallback.
- **`views.rs`**: Result viewer tabs, playback controls (`SKIP_START`, `LOOP`), 3D filter glyphs (`SECTION`, `SLICE_SQUARE`, `ISO`, `VECTOR`, `STREAM`, `DEFORM`), optimization glyphs (`PARETO`, `COMPARE`, `SURFACE`, `TOPOLOGY`, `HIST`).
- **`comp_mech.rs`** and **`comp_phys.rs`**: Component-kind symbols across all physics domains (`icons::kind(kind)`).
- **Standard sizes**: `24 px` large ribbon commands and Study block (duotone); `16 px` default inline (`icons::SIZE`) and app bar icons; `14 px` small ribbon rows, filter cards, and search inputs; `13 px` Project Tree rows and sheet header buttons; `11–12 px` disclosure chevrons and close icons.
- **Safety net**: Unit tests verify every component in `library()` has a mapped icon and every glyph stays inside `[0, 24]`. Unknown names fall back to `MISSING` (rounded square with `?`).

---

## 8. Window chrome, workflow ribbon, status bar, and layout

Sources: `omp/src/main.rs`, `omp/src/app/titlebar.rs`, `omp/src/app/ribbon.rs`, `omp/src/app/model_info.rs`, `omp/src/app/mod.rs`.

### 8.1 Main window (`omp/src/main.rs`)
- **Default size**: `1600 × 980` (overridable via `OMP_WINDOW_SIZE=WxH`); **minimum size**: `1000 × 640`.
- **Platform framing**:
  - **macOS**: Native decorations with `fullsize_content_view(true)` and hidden OS titlebar/title; native traffic lights sit inside the custom `30 px` application bar (`MAC_PAD = 76.0 px` leading inset).
  - **Windows / Linux**: Frameless (`decorations = false`), custom `1 px` outer border hairline, 8 invisible resize zones (`edge = 5 px`, `corner = 12 px`), and right-aligned `46 px` wide, full-height minimize / maximize-restore / close buttons (close hover fills `solid_error_bg`).

### 8.2 Top application bar (`titlebar.rs`, `H_APP = 30.0 px`)
- Fill: `theme::bar_fill(dark)` with a `1 px` bottom hairline. Dragging empty bar space moves the window; double-clicking maximizes/restores.
- **Left-to-right**:
  1. Brand/Home button (`20 × 20 px` icon + `"OpenMultiPhysics"` wordmark; collapses to `32 px` icon-only below `1400 px`).
  2. `File` menu (`40 px`) + Save, Undo, Redo icon buttons (full bar height) + `1 × 18 px` divider.
  3. **Document tab strip**: Tabs stand on the bottom edge of the bar (top radius `r_md()`, square bottom) and size proportionally in `[72, 200] px`; overflow enables `18 px` left/right scroll arrows. Active tab fills with `bar_tab(dark)` and a `2 px` top `accent` indicator bar. Tabs display a `12 px` spinner while running, a `3.0 px` `unsaved` dot when dirty, truncated title, and hover/active `17 × 17 px` close button.
  4. `+` New tab button.
- **Right-to-left**: Window controls (Win/Linux) → `Help` menu (`30 px`) → `Preferences` gear (`30 px`, toggles Preferences sheet) → `Assistant` toggle (`92 px`, collapses to `30 px` below `1400 px`, opens Assistant in the right Inspector) → active `pyomp` script recording dot (when recording).

### 8.3 Three-part workflow ribbon (`ribbon.rs`, hidden on Home)
Total height is `H_TABS + ribbon_groups_h() + 1 px`, where `H_TABS = 24.0 px` and `ribbon_groups_h()` is `72.0 px` (`RibbonMode::Full`), `32.0 px` (`RibbonMode::Compact`), or `0.0 px` (`RibbonMode::TabsOnly`):

1. **Left: Workflow selector (`W_WORKFLOW_BLOCK = 100.0 px`)**. It shows the icon and name of the active workflow and opens a menu with a one-line description of each. The workflow decides which workspace tabs are shown and which run modes the Run button offers:

   | Workflow | Workspace tabs, in order | Run modes |
   | :--- | :--- | :--- |
   | **Analysis** (default) | Geometry, Model, Study, Case setup, Results | Study |
   | **Live** | Geometry, Model, Study, Live, Results | Live, Study |
   | **Optimize** | Geometry, Model, Case setup, Optimize, Results | Optimization, DOE, Monte Carlo, Study |
   | **Lifecycle** | Geometry, Model, Study, Lifecycle, Results | Study, Monte Carlo |
   | **ROM / PINN** | Model, Case setup, ROM / PINN, Results | DOE, Study |
   | **Integrate** | Model, Study, Integrate, Results | Study |

   - `Geometry` is shown only when the model has geometry or its workspace is open.
   - The workflow is stored in the model file, so a model opens where it was left. It is a view setting: choosing another workflow does **not** mark the model as changed and is not an undo step.
   - A command that needs another workflow (palette, tree, link in a banner) switches to the workflow that owns the target tab.
2. **Center: tab strip (`24 px`) and command groups (`72 / 32 / 0 px`)**:
   - `Cmd/Ctrl+1..n` follow the **visible** tabs from left to right, never a fixed list. Double-clicking a tab toggles between `Full` and `TabsOnly`.
   - A contextual **`Sub-assembly`** tab (`subassembly` / `ctx_expr_bg` violet) appears while a sub-assembly is edited. Sketching has no app tab of its own; the CAD editor shows its contextual tools inside the Geometry workspace.
   - The **`Search app`** pill (`184 px`, icon only when the ribbon is narrow) opens the Command Palette.
   - **Groups** combine large vertical buttons (`24 px` duotone icon) with columns of small buttons above an `11 pt` muted group label. Groups collapse **from right to left** into dropdown buttons when the width runs out, so nothing is clipped at `1000 px`.
   - Every ribbon command is also in the Command Palette, with the same label, shortcut and reason when it is disabled. A unit test checks this.
   - **One command, one place**: a command appears once per tab. There is no second button for it in a toolbar, a transport bar or a card.
   - A disabled command says why in its tooltip ("Run the model first"). It never does nothing silently.
3. **Right: Run / Stop split button (never collapses)**: `solid_success_bg` (`Run`) or `solid_error_bg` (`Stop`). It starts the run mode that belongs to the open page (the Optimize page runs the optimization, the uncertainty page Monte Carlo); the dropdown offers the other modes of the workflow. Pages have no Run button of their own; only empty states offer one.

### 8.4 Bottom status bar and collapsible drawer (`ribbon.rs`, `model_info.rs`)

- **Bottom status bar (`H_STATUS = 26.0 px`)**: Fill `panel_alt_fill(dark)` with a `1 px` top `border_default` hairline.
  - **Left**: `Model check` (`Model ready` in `success`, or error/warning count in `error`/`warn`), `Log`, and `Jobs` drawer toggle buttons; while running, adds a spinner, `96 × 6 px` progress bar (`solid_accent_bg` on `well_fill`), and monospace percentage.
  - **Center**: Contextual one-line workspace hint (`status_hint(d)`, truncated cleanly if narrow, hidden below `120 px` available width). Modifier keys are written for the platform: `⌘+scroll` on macOS, `Ctrl+scroll` elsewhere (`viewkit::cmd_key`).
  - **Right**: `SI units` and hardware summary (`hw_label`).
- **Collapsible bottom drawer (`H_DRAWER = 216.0 px`, resizable `120 px..45%`)**: Docks directly above the status bar when toggled from the status bar or ribbon, with four tabs: `Model check`, `Log`, `Jobs`, and `Open models`.

### 8.5 Workspace layout overview

```text
+-----------------------------------------------------------------------------+
| Application bar (30 px): Home | File | Save/Undo/Redo | Model tabs | + |... |
+----------+---------------------------------------------------------+--------+
| Workflow | Workspace tabs of the workflow (24 px)  [Search app ⌘K] |  Run   |
| selector | Command groups (72/32/0 px, collapse right to left)     |  split |
| (100 px) |                                                         |        |
+----------+--+--------------------------------------------+---------+--------+
| Left panel  | Central stage                              | Inspector        |
| - Model:    | - Geometry stages, model map / split / 3D  | (324 px)         |
|   tree      | - forms: one centered column, <= 960 px    | Selection|Library|
| - Results:  | - tables, charts, 3D: full width           | Assistant|Info   |
|   selector  |                                            |                  |
|   and cards |                                            |                  |
+-------------+--------------------------------------------+------------------+
| Bottom drawer (216 px): [Model check] [Log] [Jobs] [Open models]            |
+-----------------------------------------------------------------------------+
| Status bar (26 px): Check | Log | Jobs | Progress | Hint | SI units · HW    |
+-----------------------------------------------------------------------------+
```

---

## 9. Navigation, inspector, sheets, and preferences

### 9.1 Project Tree (`model_tree.rs`, `W_TREE = 264.0 px`, `Model` workspace)
- Shown **only when the `Model` tab is active**, giving `Geometry`, `Study`, `Optimize`, `Results`, and `Live` full viewport width or their dedicated left controls without competing sidebars. Unifies `Geometry`, `Materials`, `Components` (grouped by the 7 `theme::Category` roles), `Connections` (collapsed by default unless filtering), `Study` (active study + cases with status tags), `Optimization`, and `Runs`.
- Header includes `"Project"`, a `+` quick-add menu (`Add component…`, `New / edit geometry…`, `Materials…`, `Add study case`), a collapse chevron, and a `Cmd/Ctrl+F` filter input (`"Filter project…"`).
- **Floating vs docked placement**:
  - Over the `Model` canvas with `PanelLayout::Floating` (default): floats at `10 px` inset with `panel_fill`, `border_default`, `r_lg()`, and `shadow_card`.
  - When `PanelLayout::Docked`: docks flush as a resizable `egui::Panel::left` (`210..340 px`, default `264 px`).
- **Auto-collapse breakpoint (`NARROW_TREE_BREAKPOINT = 1240.0 px`)**: Automatically collapses when window width `< 1240 px` (restoring when widened back), leaving a floating `"Project"` toggle pill (`shadow_ctl`) over the canvas or a `40 px` vertical toggle rail when docked.
- **Model Split view**: When `Model` shows Map and 3D Preview side-by-side, a user-draggable horizontal divider with a centered hover grip handle resizes the two panes smoothly.
- Note: `model_tree.rs` also retains the collapsible Navigator minimap (`64..124 px` tall, `0.8 px` wires, `1.5 px` `tree_accent_for` viewport rectangle) and legacy map tree helper.

### 9.2 Single right Inspector (`W_INSPECTOR = 324.0 px`)
A single right-hand inspector (`InspectorPage`) prevents competing sidebars and switches cleanly between four roles:
- **`Selection`**: Properties of the active Model Map component/connection or CAD feature. (Results controls and the 3D Results inspector live consistently on the left side of the `Results` workspace.)
- **`Library`**: Component library browser with live search, grouping, dimension/physics filters, and click-to-place or drag-and-drop onto the Model Map.
- **`Assistant`**: Inline AI assistant chat and MCP info with a header pop-out button to detach into a standalone window.
- **`ModelInfo`**: Model title, description, and statistics.

Placement over canvases is configurable in Advanced appearance (`Right` floating default, `ByTree`, or `Docked`). `viewkit::free_canvas_rect` reserves space for open floating panels so Fit-to-View centers geometry and maps in the unobstructed area.

### 9.3 Sheets, floating dialogs, and centered modals (`detach.rs`)
- **Full-height inline Sheets (`detach::modal_sheet`, `ActiveSheet`)**: Secondary editors open as centered inline Sheets over a dismissible backdrop scrim (`rgba(0,0,0,112)` dark / `rgba(0,0,0,64)` light) with `r_lg()` corners, `shadow_sheet`, a `panel_alt_fill` header bar, a **`Pop out`** button (`ic::POP_OUT`) to detach into a native OS window (`detach::native_window`, or embedded fallback with `OMP_EMBED_WINDOWS=1`), and `Esc` dismissal. Default sizes are listed in the table below.
- **Floating dialog windows (`detach::styled_window`) and centered modals (`detach::styled_modal`)**: Every floating dialog (expression editors, function/signal editor, magnetic regions editor, semiconductor importer, subassembly exposure, render export, 3D CFD inspector) and confirmation/action modal uses the shared `detach::styled_window` / `detach::styled_modal` framing — a `panel_alt_fill` header bar with `theme::semibold` sentence-case title, crisp `ic::CLOSE` button, draggable header on floating windows, no egui collapse triangle, `1 px` `border_subtle` header divider, `panel_fill` body, `border_default` outline, `r_lg()` radius, and `shadow_sheet`. Primary confirmation buttons use `solid_accent_bg` + `on_solid` (destructive actions use `solid_error_bg` + `on_solid`).

| Sheet (`ActiveSheet`) | Default size | First-item auto-selection |
| :--- | :---: | :--- |
| **Materials** (`Materials`) | `1000 × 680 px` | Auto-selects the first visible material (`first_visible_material`) |
| **Tables** (`Tables`) | `940 × 640 px` | Auto-selects the first table when none is selected |
| **PLC and code** (`Code`) | `980 × 660 px` | Auto-selects the first code asset or inline script |
| **Export** (`Export`) | `660 × 560 px` | Opens at the kind the command asked for |
| **Preferences** (`Preferences`) | `880 × 620 px` | Opens to the requested `PrefsTab` (default `Appearance`) |
| **Manual** (`Manual`) | Dedicated viewer | Opens to section 0 or requested help section |

#### Export sheet (`export_menu.rs`)
The Export sheet is the **only** place that exports a model or its results. Every other export command (ribbon, File menu, palette) opens this sheet at the right kind.
- **Kinds**: results as CSV, report, image or video, VTU, HTML 3D, glTF, FMU, reduced-order model, SPICE, Touchstone, `pyomp` script, topology.
- A kind that cannot be used now stays visible and disabled; one banner says why.
- **A single chart** is exported from the `⋯` menu of its card (`viewkit::chart_menu`: copy image, save image, save CSV). This menu is only for the data shown in the card.
- Reports carry the V&V / professional-engineer review disclaimer.

#### Confirmations (`detach::confirm`)
- `Cancel` stands at the left, the primary button at the right, an optional second choice beside it.
- `Esc` and the close button always cancel. `Enter` chooses the primary button only when that is not destructive.
- Buttons name the action (`Save`, `Don't save`, `Stop and close`), never `Yes` / `No` / `OK`.
- Closing a tab or quitting asks when changes **or results** are unsaved, or when a run is active, and names what would be lost.
- Deleting a row in a list uses the two-step inline button `viewkit::confirm_action`, not a dialog.

#### Keyboard focus behind sheets
While a sheet, dialog or popup is open, shortcuts of the view behind it are blocked (`detach::blocks_shortcuts`). `Delete` in the Materials sheet must never delete a component on the map.

### 9.4 Preferences (`PrefsTab`)
Five tabs: `Appearance`, `Canvas`, `Hardware`, `Shortcuts`, and `Remote workers`. The Shortcuts tab is generated from the command registry (`ribbon::shortcut_rows`).
- **Primary Appearance controls** (always visible, minimal):
  1. **Theme** (`System`, `Light`, `Dark`)
  2. **Interface scale** (egui zoom controls + current percentage)
  3. **Ribbon mode** (`Full`, `Compact`, `Tabs only`)
  4. **Density** (`Compact`, `Regular`, `Roomy`)
- **`Advanced appearance…` disclosure** (collapsed by default):
  - `Chrome palette` (`Neutral grey`, `Slate (dark app bar)`)
  - `Accent` (`Blue`, `Cobalt`, `Teal`)
  - `Corner radius` (`Tight`, `Regular`, `Round`)
  - `Project tree` (`Floating over canvas`, `Docked`)
  - `Inspector placement` (`Right (floating)`, `Beside tree`, `Docked`)
  - `Model map node style` (`Category band`, `Icon tile`, `Outline`)
  - `Colorbar legend position` (`Bottom center`, `Right vertical`)
  - `3D viewport backdrop` (`Studio gradient`, `Flat`)
  - `Reset appearance to defaults` button

### 9.5 Home screen (`omp/src/app/home.rs`)
- **Left navigation (`236 px` fixed, `sidebar_fill`)**: Back-to-model row with `"Esc"` keycap badge, nav items (`Start`, `Recent`, `Examples`, file actions, `Documentation`, `Assistant`), and bottom-pinned logo + version footer.
- **Main content (`max_width = 1240 px`)**: Start action cards, recent models table, and Examples browser with pill filters (`Physics`, `Dimension`, `Complexity`, `Category`, `Components`) and split detail pane with `solid_accent_bg` `"Open example"` CTA.

---

## 10. Shared UI primitives, study cards, and form controls

Sources: `omp/src/app/viewkit.rs`, `omp/src/app/numfield.rs`, `omp/src/app/props/`.

### 10.1 Standard reusable widgets (`viewkit.rs`)
- **`card(ui, title, subtitle, add_body)` / `chart_card(...)`**: Bordered `panel_fill` container with `1 px` `border_default` outline, `r_md()` corners, `10 × 8 px` margin, `12.5 pt` semibold title, and optional right-aligned header controls or monospace unit badge.
- **`page_column(ui, add)` / `page_header(ui, title, subtitle)`**: Every form page is one centered column of at most `W_PAGE = 960 px` with a title and a one-line subtitle. Only tables, charts and 3D views use the full width.
- **`form_row(ui, label, tip, unit, add_field)`**: One row of a form with fixed columns: label `W_FORM_LABEL = 170 px`, field `W_FORM_FIELD = 150 px`, unit. In narrow panels the label takes its own line.
- **`segmented(ui, &mut value, options)`**: One of a few exclusive choices (up to about five). Use a combo box for more. Never build it from selectable labels.
- **`toggle_chip(ui, &mut on, label, tip)`** and **`log_chip`**: On / off pills of card headers and toolbars.
- **`row_action(ui, icon, tip)`**: Frameless `22 px` icon button for the actions of a row, always with a tooltip.
- **`confirm_action(...)`**: Two-step inline confirmation of a destructive action; it returns to normal after 6 s.
- **`rename_field(...)`**: Commits on `Enter` or when focus leaves, `Esc` restores the old name and does not close the sheet around it.
- **`fit_button`**, **`nav_hint(mode)`**, **`opacity_slider`**, **`plural(n, noun)`**, **`cmd_key()`**: The one form of the Fit button, navigation hint, opacity control, counts ("1 case", "2 cases") and modifier key.
- **`filter_card(ui, id_salt, icon, title, enabled, default_open, add_body)`**: Collapsible card with disclosure chevron, `14 px` icon, `12.5 pt` semibold title, and right-aligned `28 × 15 px` pill toggle switch (`solid_accent_bg` when enabled, `sel_line` card border). Toggling on automatically expands the card.
- **`clean_table_header(ui, cols)`**: `row_h()` table header strip (`panel_alt_fill`, top `r_sm()` corners, `1 px` bottom `border_default` rule) paired with `1 px` `border_subtle` row dividers and **no zebra striping**.
- **`status_banner(ui, Severity, msg)`**: Full-width alert (`Info`, `Success`, `Warn`, `Error`), `r_md()` radius, semantic `*_bg` fill, `1 px` border, `15 px` severity icon + wrapped message.
- **`empty_state(ui, icon, title, hint)`**: Centered card (`max_width = 380 px`), `card_fill`, `card_stroke`, `r_lg()`, `28 px` weak icon, `14 pt` bold title, weak wrapped hint. **`empty_state_cta(...)`** adds one button that leads out of the state (run the study, open the setup page). An empty page always says what is missing and offers this step.
- **`error_state(ui, headline, error)`**: Panel of a failed case with the solver message and a `Show log` button.
- **`QSel`**: The shared quantity selector on the left of every result viewer: a filter, one node per component with check boxes, a "Zero value" section, and colors that stay the same in all plots. By default it checks at most two quantities, state variables first (position, speed, force, voltage, current, temperature, pressure). Checks survive a change of the shown case.
- **`kpi_card(ui, label, value, unit, accent)`**: `card_fill`, `card_stroke`, `r_md()`, `small().weak()` label, `15 pt` monospace value (`adapt_text_for_theme`), unit, and optional `2.5 px` left accent bar.
- **`search_box(ui, id, query, hint, match_label)`**: Full-width search input with `14 px` `ui::SEARCH` icon (`accent` when active), single-line `TextEdit`, optional match count badge, and `13 px` clear button (`Esc` while focused clears query).
- **`tip(painter, rect, pos, text, dark)`**: Floating canvas/plot tooltip (`12 pt`, `6 px` padding, `R_SM`, `popover_fill`, `1 px` `popover_stroke`), offset `(+16, +12)` and clamped to all four edges.

### 10.2 Uniform Study and Optimize pages (`props/run_setup.rs`, `props/case_setup.rs`)
- Study (`Solver and time`, `Outputs`), Case setup and Optimize (`Problem`) pages organize configuration into **bordered cards** (`viewkit::card`) inside `viewkit::page_column`, with the summary of the run beside them on wide windows and below them on narrow ones.
- Transient studies default to `Auto-adaptive` (`Standard` accuracy preset), surfaced under `"Time stepping"` and summarized in the right `"What will run"` rail; `"Per-physics time steps (multi-rate)"` stays collapsed by default unless opened or customized.
- Form rows use `viewkit::form_row`, with hover tooltips attached directly to labels and controls (no trailing inline info icons), `1 px` `border_subtle` dividers, right-aligned monospace numbers, and **no zebra striping**.

### 10.3 Property Inspector, deferred validation, and expressions (`props/`, `numfield.rs`)
- **Inspector rows**: Modified attributes show a leading `accent` dot; numeric fields pair with a unit switcher (`omp::units::alternatives`) and parameter action menu (Promote to Case Parameter, Write Expression, Design/Uncertain Variable, Reset to Default).
- **Deferred validation (`numfield.rs`)**: Uses `DragValue::update_while_editing(false)` so partial scientific input (`1e-`, `-0.`) is never clamped mid-typing. Out-of-range commits preserve the last valid model value, keep the draft text, and paint a `1.5 px` outer `error` stroke, top-right circular `!` badge (`r = 5.5 px`), and allowed-range tooltip.
- **Expression accent (`ctx_expr` / `ctx_expr_bg`)**: Fields bound to a `[param]` or mathematical expression tint their input background with `ctx_expr_bg`, frame the field with `ctx_expr`, and display the live evaluated `= value` readout in monospace `ctx_expr`. The full expression editor modal (`props/expr_editor.rs`) adds token-level syntax highlighting and verdict framing.

---

## 11. 2D Model Map canvas

Source: `omp/src/app/canvas.rs`.

### 11.1 Canvas and grid
- Background: `theme::canvas_fill(dark)` (`page_fill`).
- Orthogonal grid lines every `40.0 * zoom` world units, automatically hidden when spacing drops `<= 8.0 px`.
- Zoom range: `0.25×` to `3.0×` (cursor-anchored via `Cmd/Ctrl + wheel` or trackpad pinch).

### 11.2 Component nodes (`MapNodeStyle`)
- **Footprint**: `76.0 × 60.0` canvas units (`MAP_BOX = [76.0, 60.0]`), resizable from `36.0 × 30.0` up to `600 × 600`; subtle drop shadow `(0, +1.5)`.
- **Three node styles** (selectable in Advanced appearance):
  1. **`Band` (Category band, default)**: `panel_fill` body with a colored top band (`(5 * zoom).clamp(3.5, 8.0) px`) in the active `MapColorMode` color (`PartType` default, `Physics`, `Dimensionality`, `Solver`, or `Status`), centered `28 * zoom` vector icon, and `1.0 px` `border_default` outline.
  2. **`Tile` (Icon tile)**: Softly tinted body (`mix(panel_fill, category_color, 0.14 dark / 0.09 light)`), centered duotone vector icon (`icons::paint_duotone`), and category-tinted `1.0 px` border.
  3. **`Outline`**: Clean `panel_fill` body with a crisp `1.5 px` category-colored border and centered vector icon.
- **Sub-assemblies**: Paint two stacked backing sheets offset by `(+4, +4)` and `(+8, +8)` in `theme::subassembly`, showing definition name, interface count, and parameter count.
- **Selection and badges**: Selected nodes receive a `2.0 px` `accent` border plus an outer `2.0 px` `sel_line` halo (`+2.5 px` expand). Component names render below each box on a subtle `canvas_fill` pill (`alpha 228`) deferred above wires and interfaces. Validation issues show a top-right circular `!` badge (`r = 8 px`, `error` or `warn` fill with `contrast_ink`).

### 11.3 Interfaces, crossing under-strokes, wires, and snapping
- **Interfaces (`interface_r = 6.0 * zoom`)**:
  - **Owner interface**: Rounded square (`1.8 × r`).
  - **Connector interface**: Circle (`r`).
  - **Connected vs open**: Solid `domain_color` fill when connected; `canvas_fill` with `1.5 * zoom` `domain_color` stroke when unconnected.
- **Hover-only interface callouts (`iface_callouts`)**: Interface name pills (`popover_fill`, domain-tinted `1 px` border) stay hidden at rest to keep diagrams clean and appear only when `zoom > 0.45` and the user hovers a component, selects a component or connection, hovers a wire, or is actively wiring (`pointer` within `160 px`). Bottom-edge callouts tuck just inside the bottom edge so they never collide with the component name below.
- **Wires and crossing under-strokes**:
  - Orthogonal routing by default (`STUB = 20.0`, auto-facing sides when `tidy_lines` is enabled); stroke width `(2.2` resting / `3.5` selected`) * sqrt(zoom)`.
  - **`paint_wire_understroke`**: Every wire paints a `canvas_fill` crossing under-stroke (`(6.0 * sqrt(zoom)).max(w + 3.0) px` wide) beneath its polyline, trimmed `7.0 * zoom.clamp(0.5, 2.0) px` at both endpoints so wires fanning out from one interface never erase each other while crossing wires separate cleanly.
  - Import-only value links use dashed strokes (`7.5 / 4.5 * sqrt(zoom)`) with midpoint badges when length `>= 38 px`, selected, or hovered.
- **Alignment snapping (`SNAP_THRESHOLD_PX = 7.0 px`)**: Aligns edges and centers with `1.25 px` dashed magenta guides (`#F052A5` dark / `#D2287D` light); temporarily bypassed by holding `Alt`.
- **Real-Time Live Overlay (RLT)**: Tints node bodies (`0.22` dark / `0.16` light) toward live values, attaches numeric badges, and anchors a colorbar legend.

---

## 12. 3D viewports, rendering HUDs, and scientific colormaps

Sources: `omp/src/app/view3d.rs`, `view3d_gpu.rs`, `geom_nav.rs`, `render_panel.rs`, `viewkit.rs`, `omp-core/src/colormap.rs`.

### 12.1 Studio backdrop and 3D engine
- **Studio backdrop (`viewkit::paint_viewport_backdrop`)**: Vertical studio gradient from `vp_bg` at top to `vp_bg_bottom` at bottom (`VpBackdrop::Gradient` default) or solid `vp_bg` (`VpBackdrop::Flat`).
- **GPU raster (`view3d_gpu.rs`)**: `Rgba8Unorm` color, `Rg32Uint` entity/face/edge/vertex pick buffer, reversed `Depth32Float`, `4× MSAA`, 3-light GGX studio PBR with AgX tonemapping, analytic sphere impostors, anti-aliased capsule lines, and physical translucent liquid shading.
- **Live render presets**: `Raster`, `Enhanced` (real-time GPU PBR + reflections/shadows/AO), and `Path traced` (progressive GPU Monte Carlo path tracer with Woodcock delta tracking and Dammertz à-trous + EMA denoiser).

### 12.2 Viewport HUD and floating colorbar legend
All viewport overlays float on translucent plates clamped inside the unobstructed viewport rectangle:

| Region | Overlay element | Notes |
| :--- | :--- | :--- |
| **Top-left** | Unified render mode controls (`Raster \| Enhanced \| Path traced` + settings popover), `Persp/Ortho`, view presets | Exposes quality/SPP/denoise, Tone mode (`Data-faithful`, `Data-flat`, `Cinematic AgX`), EV, and HDRI environment. |
| **Top-right** | Camera tracking/following pill immediately to the left of the tri-axis orbit orientation compass (`arm = 30 px`) + Home chip + `Fit` / `Zoom sel` buttons | Click an axis handle to snap view; drag `> 4 px` to orbit. Camera tracking/following sits directly beside the compass (no bottom-right view tools pill). |
| **Bottom-center (default) or Right edge** | Floating Colorbar Legend (`LegendPos::Bottom` `264 × 44 px` horizontal pill; `LegendPos::Right` `72 × 186 px` vertical card) | Switches in Preferences or legend popover; interactive legend configures Colormap, Range (`Auto`/`Global`/`Manual`), and Scale (`Linear`/`Log`). |
| **Bottom-right** | Monospace performance status pill (`render_panel::status_line`) | `preset \| tier \| geom \| spp \| ms \| res% \| converged/refining` (performance telemetry only; no view tools pill). |

**Navigation** is the same in every 3D view, and `viewkit::nav_hint` is the only text that describes it:

| Input | 3D results, interfaces, mesh | CAD editor |
| :--- | :--- | :--- |
| Drag | Orbit | Select or sketch |
| Right-drag | Pan | Pan |
| `Shift` + drag | Pan | |
| Middle-drag | | Orbit |
| Wheel | Zoom | Zoom |
| Double-click, `F` | Fit | |

A right-**click** without dragging still opens the context menu.

- The same part has the same shading and edge color in all geometry stages. Feature edges are always drawn; mesh edges only when `Mesh edges` is on.
- Text on the scene (badges, axis names) uses dark ink with a colored border in the light theme, never the bright trace color as ink.
- While geometry is evaluated the viewport keeps its normal backdrop and shows a spinner with a text.
- `Reset views` restores cameras and zoom only. It never clears checked quantities or display settings.

### 12.3 Unified scientific colormaps (`omp-core/src/colormap.rs`)

Shared identically across 2D/3D renderers, CFD/FE slices, glTF exports, and HTML 3D viewers (`Colormap::ALL`). Initial automatic selection uses **`Viridis`** for unsigned/magnitude scalar fields and **`Coolwarm`** for signed/diverging fields (e.g., pressure delta, velocity component, Q-criterion, real/imaginary harmonic parts) unless overridden manually:

| Identifier | Display label | Type | Best for |
| :--- | :--- | :--- | :--- |
| `viridis` | Viridis | Perceptually uniform sequential 11-stop | Default for positive/magnitude fields; colorblind-safe |
| `coolwarm` | Coolwarm | Diverging 5-stop (Moreland 2009, neutral grey midpoint) | Default for signed fields centered near zero without harsh white blowout |
| `plasma` | Plasma | Perceptually uniform sequential 5-stop | Thermal, intensity, and energy fields |
| `diverging` | Diverging | Diverging 9-stop (RdBu, neutral white midpoint) | High-contrast signed fields |
| `turbo` | Turbo | High-contrast rainbow 10-stop (Mikhailov) | Fine local gradients requiring wide dynamic contrast |
| `phase` | Phase (cyclic) | Cyclic 7-stop (wraps at `0` and `2π`) | Phase angles and periodic orientations |
| `default` | Default | Sequential 5-stop (blue → cyan → green → yellow → red) | General scalar fields |

---

## 13. Results workspace and 2D plotting

Sources: `omp/src/app/results/`, `omp/src/app/viewkit.rs`, `omp/src/app/cfd3d.rs`, `omp/src/app/render_export.rs`.

### 13.1 Results 3D inspector, filter cards, and shared transport bar
- **Ribbon `Viewers` group**: Surfaces the viewers that have data in the current run, with a `Viewers ▾` menu that lists all of them under `"In this run"` and `"Needs other components"`. `Alt+[` and `Alt+]` step through them.
- **Left side**: every viewer has its selector on the left: `QSel` for plots and domain viewers, cards for 3D views.
- **Left Results controls & collapsible filter cards (`results/tree.rs`)**: All Results controls — including the 3D Results inspector — live consistently on the left side of the Results workspace. In Results 3D views, the left inspector hosts `viewkit::filter_card` cards with inline toggle switches (collapsed by default where secondary to avoid clutter):
  - `Field & display` (open by default: field selector, 7-colormap picker + `Auto (match field)`, follow camera, labels, ground, joint axes/glyphs)
  - `Slices` (CFD 3D slice planes)
  - `Particles` (tracer and Lagrangian particles)
  - `Iso-surface & volume` (3D isosurface and live volume transfer function)
  - `Streamlines` (3D flow streamlines)
  - `Vectors` (unified CFD velocity arrows and mechanical joint/contact forces and moments)
  - `Section cut` (3D magnetics cut plane)
  - `Deformation` (harmonic, modal, and FEA displacement scaling)
  - `Parts tree` (hierarchical visibility tree with tri-state checkboxes, swatches, search filter, isolate/focus/follow menu, synced across Raster, Enhanced, Path traced, and offline Render Export)
- **Cards on demand**: slices, iso-surfaces, streamlines, particles and vectors are added with `Add` and each has reset and remove actions, so only what is used takes room.
- **Shared 42 px bottom transport bar (`H_TRANSPORT = 42.0 px`, `results/anim.rs`)**: Docked along the bottom of 3D and animated views (`panel_fill`, `1 px` top `border_default` hairline), consolidating `Skip Start`, `Step Back`, `Play / Pause` (`Space`), `Step Forward`, `Loop`, speed selector, dynamic-width frame scrubber, time/phase readout, and camera controls. There is one transport bar per view, and it has no export button.

### 13.2 2D plot conventions (`viewkit.rs` and `results/`)
- **Chart cards and strokes**: Plots sit inside `viewkit::chart_card` containers on `canvas_fill` with `1.8 px` traces from `series_line`, `1.0 px` synchronized vertical hover hairline, `5.5 / 3.6 px` point markers, and a clamped readout popover (max 12 rows + `+N more`).
- **Ticks**: `viewkit::plot` places labelled ticks at 1-2-5 steps, about 3 to 7 per axis at any size. No two ticks may show the same label; add decimals instead.
- **Legends**: a small legend sits inside the plot. When it would cover more than a quarter of the plot, or there are more than four curves in a small plot, it becomes a wrapped row of color keys below the plot; a click hides or shows a curve. Never show both, and show none when the header already names the curves.
- **Key figures** (`viewkit::kpi_strip`) state what they are: `now` at the playhead, `run peak`, `mean` or `final`.
- **Direct axis manipulation**: `18 px` bottom X-axis strip and `56 px` left Y-axis strip show resize cursors; dragging scales that axis while keeping `0` visible where appropriate; scrolling zooms/pans.
- **Interactive unit chips (`axis_chips`)**: Floating `11 pt` `scrim_fill` pills switch display units in-place.
- **Analysis overlays**: `Y vs Time`, `X vs Y`, `Split Subplots`, `Log Y`, dual `A` (`accent`) / `B` (`warn`) measurement cursors (`Δx`, `Δy`), `FFT` + harmonic order lines, `RMS/THD` table, 2D contour maps (`81 × 61` heatmap + marching squares), and Bode / Nyquist / Phasor views.

---

## 14. Geometry workspace and sheets

### 14.1 Geometry workspace (`omp/src/app/geom_editor/`, `solidcraft_ui.rs`)
- First workspace tab of the workflows that use geometry, with four stages in the ribbon: **`Design`**, **`Physics setup`**, **`Interfaces and regions`**, and **`Mesh`**, plus optional detached window support.
- **Design** hosts the embedded SolidCraft editor. Its first tab is `Solid`; its own search is hidden, because `Search app` covers it. It receives the palette and density of the app through `theme::sync_solidcraft(dark)` (chrome, accent, sketch green, control height `ctl_h()`, radii `r_sm / r_md / r_lg`).
- **Physics setup** assigns materials, physics roles and joints. **Interfaces and regions** names faces, edges and points for binding to components. **Mesh** covers sizing, refinement and quality; quality histograms scroll into view when opened.
- Map shortcuts (duplicate, delete, copy) do not act on the model while Geometry is open.

### 14.2 Materials, Tables, and PLC/Code sheets
- **Materials (`materials_editor.rs`)**: Opened as a `1000 × 680 px` Sheet with pop-out, auto-selecting the first visible material. Includes `Library` and `Assignments` tabs, 7 physics filters, `12 × 12 px` swatches (with checkerboard behind translucent materials `alpha < 245`), `96 × 96 px` PBR preview sphere (GPU path-traced at `160 × 160` / `64 spp` debounced `300 ms`), finish/IOR presets, texture slots, and temperature-dependent tables.
- Changes to a library material are written to the user library at once; a backup of the previous file is kept.
- **Tables (`tables_window.rs`)** and **PLC and code (`code_editor.rs`)**: Opened as inline Sheets (`940 × 640 px` and `980 × 660 px`) with pop-out and first-item auto-selection so users land immediately on editable content rather than an empty detail pane.

---

## 15. Assistant and Markdown styling

Sources: `omp/src/app/assistant.rs`, `omp/src/app/markdown.rs`.

- **Inspector integration**: Opens inside the single `324 px` right Inspector (`InspectorPage::Assistant`) from the application bar toggle, with a header `Pop out` button to detach into a standalone window.
- **Message differentiation**:
  - **User messages**: Rounded card (`r_md()`, `8 px` margin, `card_stroke`) filled with `theme::bubble_fill(dark)` — explicitly distinct from `panel_fill` — with `96 px` attachment thumbnails.
  - **Assistant messages**: Unboxed panel flow headed by a `small().weak()` `"Assistant"` label and rendered through `markdown::show`.
- **Tool call cards**: Collapsible cards with semantic status icons (`CHECK` `success`, `ERROR` `error`, spinner, `DOT` weak), one-line argument summaries, expandable formatted JSON Arguments/Output blocks with `Copy` buttons, and clickable file chips. Reasoning steps and loaded-model pills use `ctx_expr` / `ctx_expr_bg`.
- **Markdown and math (`markdown.rs`)**:
  - Inline `$...$` / `\(...\)` and display `$$...$$` / `\[...\]` (`1.15×` scale with optional right-aligned equation numbers) rendered into Unicode math/subscripts/superscripts.
  - **Blockquotes**: `faint_bg_color`, `r_sm()`, `10 × 6 px` margin, and a `3.0 px` vertical left `accent` bar.
  - **Code blocks**: `code_bg_color`, `1 px` `card_stroke`, `r_sm()`, header strip with weak monospace language tag + right-aligned `Copy` button, horizontally scrollable monospace body.
  - **In-page search**: Matches highlighted in `warn_bg` with `warn` stroke; active match highlighted in solid `warn` with `contrast_ink`.

---

## 16. Keyboard shortcuts and interaction conventions

### 16.1 Keyboard shortcuts

Source: `omp/src/app/ribbon.rs`. Command shortcuts live in one registry (`app_commands`, plus `other_keys` for map, viewport and Live keys). Menus, tooltips, the Command Palette and `Preferences > Shortcuts` all read it, so add a shortcut there and nowhere else, and never write one into a label by hand.

| Scope | Shortcut | Action |
| :--- | :--- | :--- |
| **Global** | `Cmd/Ctrl + K` | Command Palette and quick insert |
| | `Cmd/Ctrl + N` / `O` / `W` | New model / Open / Close tab |
| | `Cmd/Ctrl + S` / `Cmd/Ctrl + Shift + S` | Save / Save as |
| | `Ctrl + Tab` / `Ctrl + Shift + Tab` | Next / previous model tab |
| | `Cmd/Ctrl + 1..n` | Workspace tabs, in the order shown |
| | `F5` | Run the mode of the open page |
| | `Cmd/Ctrl + Z` / `Cmd/Ctrl + Shift + Z` (`Cmd/Ctrl + Y`) | Undo / Redo |
| | `Cmd/Ctrl + F` | Filter the project tree (search in the Manual) |
| **Model map** | `F` | Fit to view |
| | `Cmd/Ctrl + C` / `V` / `D` | Copy / Paste / Duplicate components |
| | `Cmd/Ctrl + G` / `Cmd/Ctrl + A` | Group into a sub-assembly / Select all |
| | `Delete` / `Backspace` | Delete the selection |
| | `Shift + drag` | Box select |
| | `Alt` while dragging | Drag without snapping |
| **3D views** | `F` | Fit |
| **Results** | `Space` | Play or pause |
| | `Left` / `Right`, `Home` / `End` | Previous / next frame, first / last frame |
| | `Alt + [` / `Alt + ]` | Previous / next viewer |
| **Live** | Arrow keys or `W A S D` | Drive |
| | `Space`, `P`, `R`, `X` | Pause or brake, pause the session, reset, release the controls |
| **Sketch** | `D` | Add a dimension |

### 16.2 Dismissal and focus rules
- **`Esc` precedence (`handle_keys`)**:
  1. **Text field being edited** (restores the old value)
  2. **Open popup or menu**
  3. **Command Palette** (`cmd_palette_open`)
  4. **Modal dialog** (confirmation, import; same as `Cancel`)
  5. **Active Sheet** (`ActiveSheet`)
  6. **Home screen** (returns to the active model)
  7. **Active canvas / sketch tool** (`pick` → `edit_conn` → placement/selection)
- One press of `Esc` undoes one level only.
- **Errors**: a failed open, save or export shows a red banner with `Show log`, on Home as well. A message in the log alone is not enough.
- **Single Inspector**: Clicking empty canvas background clears selection and closes `Selection` / `ModelInfo` unless pinned. Switching inspector tabs (`Library`, `Assistant`, `ModelInfo`) replaces the previous inspector content cleanly.
- **Popovers and menus**: Colorbar configuration popovers and ribbon menus use `CloseOnClickOutside` except where iterative adjustments are expected (such as offline render export quality settings).

---

## 17. Companion surfaces (`omp-web`, HTML 3D, reports, telemetry HUD)

### 17.1 Companion neutral token parity (`omp-web` and HTML 3D)

Both `web/src/theme.rs` (+ `web/index.html`) and `omp-core/src/html3d/viewer.css` share an identical Neutral grey + Blue accent + Tight corner (`2 / 4 px`) + Ubuntu / IBM Plex Mono token set aligned with desktop Neutral Chrome (with a slightly higher-contrast neutral ramp tuned for browser viewports):

| Token | Dark Theme | Light Theme | `web/src/theme.rs` / `viewer.css` |
| :--- | :--- | :--- | :--- |
| App bar | `#131313` | `#DCDCDC` | `bar_fill` / `--bg-app` / `--app` |
| Page / canvas | `#1D1D1D` | `#F5F5F5` | `page_fill` / `--bg` |
| Panel / card | `#252525` | `#FFFFFF` | `panel_fill` / `--bg-panel` / `--card` |
| Panel alt | `#202020` | `#EFEFEF` | `panel_alt_fill` / `--bg-panel-alt` |
| Well / code | `#2D2D2D` | `#E8E8E8` | `well_fill` / `--bg-well` |
| Border | `#3A3A3A` | `#D9D9D9` | `card_stroke` / `--border` |
| Primary ink | `#EBEBEB` | `#1A1A1A` | `noninteractive.fg` / `--text` / `--fg` |
| Muted ink | `#8C8C8C` | `#6E6E6E` | `weak_text_color` / `--text-dim` / `--muted` |
| Solid accent | `#3276CC` | `#236EAD` | `solid_accent_bg` / `--accent` |
| Accent ink | `#5698F5` | `#236EAD` | `accent` / `--accent-ink` |
| Status (`ok` / `warn` / `err`) | `#6FD08C` / `#ECAA46` / `#F59089` | `#1B7238` / `#8A5200` / `#B3261E` | Matches desktop verbatim |
| Viewport gradient (`top → bot`) | `#202020` → `#161616` | `#EBEBEB` → `#DFDFDF` | `--vp-top` → `--vp-bot` |
| Corner radii (`sm` / `md`) | `2 px` / `4 px` | `2 px` / `4 px` | Matches desktop Tight corners |

- **8-series companion palette** (`web/src/theme.rs` and `viewer.css`):
  - Dark: `#5698F5`, `#E89242`, `#4DC47E`, `#EC6C6C`, `#AD8AF5`, `#3EBDC7`, `#DFAA35`, `#E87AB3`
  - Light: `#0066BC`, `#C45E00`, `#00825C`, `#C2341C`, `#664ABC`, `#007EA8`, `#947200`, `#AA3886`
- **`omp-web` (`web/src/theme.rs`, `web/index.html`)**: Uses `12.5 pt` body/button, `11 pt` font floor, `24 px` `interact_size.y`, `0.15 s` tooltip delay, and unit test `web_theme_tokens_meet_wcag_aa`. `web/index.html` pre-styles the loading screen with the exact `--bg` / `--card` / `--accent` tokens to prevent flash on startup.
- **Standalone HTML 3D export (`omp-core/src/html3d/viewer.css`)**: Self-contained Three.js + optional ray-traced HTML viewer with `38 px` `#topbar`, `306 px` collapsible `#sidebar` (overlay drawer `<= 780 px`), `42 px` `#bottombar`, `22 px` `#footer-disclaimer`, bottom-left `#colorbar-stack` using `omp::colormap` LUTs, bottom-right `92 × 92 px` `#gizmo-canvas`, and centered `320 px` `#export-overlay` modal.

### 17.2 Static HTML simulation reports (`omp-core/src/report.rs`)
- Print-friendly light document layout (`sans-serif`, `max-width: 60em`, `margin: 2em auto`, `#bbb` table rules, `#eee` headers, `#f3f3f3` metric blocks) carrying the V&V / professional-engineer review disclaimer.
- Embedded SVG/PNG charts (`720 × 400`, `#e0e0e0` gridlines, `#888` frame, `#333` ink) use a 6-color high-contrast light palette (`#1F77B4`, `#D62728`, `#2CA02C`, `#FF7F0E`, `#9467BD`, `#17BECF`).

### 17.3 Offline rendered telemetry PiP / HUD (`omp-render/src/hud.rs`)
- Pure-Rust RGBA8 compositor for synchronized video overlays (default opacity `0.84`, four corner `HudAnchor` slots): title/timestamp bar, time-series plot with playhead and threshold line (default trace `#FFAC30`), PLC ladder/I/O status badges, top-down LiDAR/AMR trajectory map, and camera inspection PiP insets.

---

## 18. Contributor checklist for new GUI work

When adding or modifying any screen, panel, or widget in `omp/src/app/`:

- [ ] **Use `theme::*` tokens — never hardcode chrome greys or dark-only colors.** Verify visually in both Light and Dark themes (and with `ChromeStyle::Slate`), or launch with `OMP_THEME=light` / `OMP_THEME=dark`.
- [ ] **Respect pure neutral chrome (`R == G == B`)** under `ChromeStyle::Neutral`; reserve color for semantic states, component categories, interface domains, contextual modes, plots, and scientific colormaps.
- [ ] **Meet WCAG 2.1 AA contrast**: `>= 4.5:1` for text and `>= 3.0:1` for strokes/markers. Use `theme::on_solid(bg)` on filled pills/buttons and `theme::adapt_for_theme` / `theme::adapt_text_for_theme` for dynamic colors.
- [ ] **Stay at or above `FONT_MIN` (`11.0 pt`)** and use `theme::body_size()`, `theme::ctl_h()`, `theme::row_h()`, `theme::r_sm()` / `r_md()` / `r_lg()` so Compact / Regular / Roomy density and Tight / Regular / Round corners scale uniformly.
- [ ] **Use `viewkit::*` primitives** (`card`, `chart_card`, `filter_card`, `clean_table_header`, `page_column`, `form_row`, `segmented`, `row_action`, `confirm_action`, `status_banner`, `empty_state_cta`, `error_state`, `kpi_card`, `search_box`, `plot`, `paint_viewport_backdrop`, `paint_floating_legend`, `tip`) and avoid zebra-striped setup tables.
- [ ] **Use `detach::styled_window` / `detach::styled_modal` (or `detach::modal_sheet`)** for every floating dialog, popup editor, and confirmation modal — never raw `egui::Window::new` or `egui::Modal::new` — so all dialogs share the unified `panel_alt_fill` header bar, semibold sentence-case title, and close button without egui's collapse triangle.
- [ ] **Draw new icons with `icons::Pen` on the `24 × 24` grid (`STROKE = 1.75`)** rather than embedding raster icons or raw emoji/Unicode symbols, and register them in `ALL` / `BY_KIND`. Use closed primary paths so `>= 18 px` icons gain automatic 16% duotone fills cleanly.
- [ ] **Use `numfield::*` for bounded numeric inputs** and `ctx_expr` / `ctx_expr_bg` for expression-driven parameters.
- [ ] **Use "interfaces" (never "ports")** in UI copy and docs, sentence case for labels, and `"meets criterion"` (never regulatory pass/fail verdicts) in V&V readouts.
- [ ] **Register commands in `ribbon.rs`** so that ribbon, palette and shortcut list agree, and give a reason (`enabled_or`) when a command can be disabled.
- [ ] **Never call `ctx` methods inside a `ctx.data` / `ctx.input` / `ctx.memory` closure** (`viewport_id`, `memory`, helpers that call them): the context lock is not reentrant and the app freezes. Read the value first.
- [ ] **Send exports to the Export sheet**; a card may only offer its own chart through `chart_menu`.
- [ ] **Guard against horizontal overflow** in ribbon groups, toolbars, and overlays, and verify layout down to `1000 × 640` (including Project Tree auto-collapse `< 1240 px`).
- [ ] **Keep `theme.rs`, `web/src/theme.rs`, and `icons/mod.rs` unit tests green** when adding new tokens, domains, or component icons.
