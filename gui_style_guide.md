# OpenMultiPhysics GUI Style Guide

This guide documents the visual design language, color system, typography, spacing, iconography, layout chrome, interaction patterns, and companion UI surfaces of the OpenMultiPhysics (`omp`) desktop application.

The desktop app is built with **Rust**, **eframe / egui**, and **wgpu** (`omp/src/app/`). Every token and convention below is sourced directly from the codebase so designers, contributors, and reviewers share one unambiguous reference.

---

## Contents

1. [Design Principles](#1-design-principles)
2. [Brand Identity & Visual Assets](#2-brand-identity--visual-assets)
3. [Theme Architecture & Accessibility](#3-theme-architecture--accessibility)
4. [Color Tokens](#4-color-tokens)
5. [Typography & Number Formatting](#5-typography--number-formatting)
6. [Spacing, Radii, Elevation & Scrollbars](#6-spacing-radii-elevation--scrollbars)
7. [Procedural Vector Icon System](#7-procedural-vector-icon-system)
8. [Window Chrome, Title Bar & Workspace Layout](#8-window-chrome-title-bar--workspace-layout)
9. [Shared UI Primitives & Form Controls](#9-shared-ui-primitives--form-controls)
10. [Home Screen, Component Library & Model Tree](#10-home-screen-component-library--model-tree)
11. [2D Model Map Canvas](#11-2d-model-map-canvas)
12. [3D Viewports, Rendering HUDs & Scientific Colormaps](#12-3d-viewports-rendering-huds--scientific-colormaps)
13. [Results Workspace & 2D Plotting](#13-results-workspace--2d-plotting)
14. [CAD / Geometry Editor & Materials Manager](#14-cad--geometry-editor--materials-manager)
15. [Assistant & Markdown Styling](#15-assistant--markdown-styling)
16. [Keyboard Shortcuts & Interaction Conventions](#16-keyboard-shortcuts--interaction-conventions)
17. [Companion Surfaces (`omp-web`, HTML3D, Reports, Telemetry HUD)](#17-companion-surfaces-omp-web-html3d-reports-telemetry-hud)
18. [Contributor Checklist for New GUI Work](#18-contributor-checklist-for-new-gui-work)

---

## 1. Design Principles

1. **Pure Neutral Chrome, Saturated Data**
   All structural surfaces (title bar, panels, sidebars, cards, canvases, 3D viewports) use strict neutral greys (`R == G == B`, zero blue or warm hue drift). Color is reserved for engineering semantics: physics domains, dimensional badges, plot series, scientific colormaps, selection state, and diagnostics.
2. **Dual-Theme Parity & Guaranteed Contrast**
   Both Dark and Light themes are first-class citizens configured simultaneously at startup (`omp/src/app/theme.rs`). Automated unit tests enforce **WCAG 2.1 AA** contrast ratios:
   - Text & semantic labels: `>= 4.5:1` against panels, cards, and title bars.
   - Non-text UI strokes, domain wires, axes, and plot series: `>= 3.0:1` against canvases and viewports.
3. **Dense Engineering Clarity Without Cramping**
   The workspace prioritizes maximum viewport area (Model Map, 3D Animation, Plots, CAD) with compact single-row toolbars, collapsible sidebars (collapsed by default where numerous), translucent HUD scrims, and responsive breakpoints down to the `1000 × 640` minimum window size.
4. **Resolution-Independent Consistency**
   Every UI and component icon is rendered procedurally on a shared `24 × 24` vector grid with uniform stroke weight (`1.75` grid units) and round caps/joins, guaranteeing identical crispness across macOS, Linux, Windows, and arbitrary zoom levels.
5. **Non-Destructive, Reversible Feedback**
   Numeric fields validate on commit (Enter / focus loss) rather than mid-typing, invalid inputs retain the user's draft with clear red framing while preserving the last valid model value, and alignment snapping can be toggled globally or bypassed temporarily by holding `Alt`.

---

## 2. Brand Identity & Visual Assets

All brand files live in `assets/` (usage policy in `TRADEMARKS.md`):

| Asset | Dimensions / Format | Role |
| :--- | :--- | :--- |
| `assets/logo.svg` | `512 × 512` SVG | Four-element multiphysics crest (Water, Earth, Fire, Air) inside a deep ocean-blue ring (`#155799 → #0F3F7A → #0B2E59`). |
| `assets/logo-icon.svg` | `512 × 512` SVG | Rounded-square (`rx=108`) dark navy/teal app tile (`#0D1E42 → #0D3B66 → #0E6D8C`) with silver-white crest ring. |
| `assets/logo-wordmark-dark.svg` | `1062 × 182` SVG | Crest + wordmark (`Open` weight 500 + `MultiPhysics` weight 700, `#F8FAFC`) for dark backgrounds. |
| `assets/logo-wordmark-light.svg` | `1062 × 182` SVG | Crest + wordmark (`#0F223D`) for light backgrounds. |
| `assets/icon.png` / `icon-1024.png` | `512 × 512` / `1024 × 1024` PNG | Window/taskbar icon embedded in `omp/src/main.rs` and painted at `22 × 22` px in the title bar and Home sidebar. |
| `assets/omp.ico` | Multi-size Windows ICO | Native Windows executable/taskbar icon (7 resolutions from `16 × 16` upward). |
| `assets/hdri/` | 4 × 1K `.hdr` environments | Embedded environment maps for Enhanced and Path Traced 3D rendering. |

### Elemental Crest Palette (Brand Only — Not UI Chrome)
- **Water (Fluids)**: `#0369A1` → `#0EA5E9` → `#38BDF8` / `#7DD3FC`
- **Earth (Structures / Mechanics)**: `#047857` → `#059669` → `#22C55E` → `#86EFAC`
- **Fire (Thermal / Combustion)**: `#EA580C` → `#F97316` → `#FBBF24` → `#FEF08A`
- **Air (Gas / Acoustics)**: Dark mode `#60A5FA → #CBD5E1 → #F8FAFC`; Light mode `#334155 → #64748B → #CBD5E1`
- **Wordmark Typography**: `'Inter', 'SF Pro Display', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif`, `letter-spacing: -1.2` at `68 px`.

---

## 3. Theme Architecture & Accessibility

Source of truth: `omp/src/app/theme.rs`.

- **Startup installation (`theme::install`)**: Configures both `Theme::Dark` and `Theme::Light` slots on `egui::Context` once at launch.
- **Theme selection (`theme::picker`)**: Defaults to `ThemePreference::System` (displays `System (Dark)` or `System (Light)` when active), with manual `Light` and `Dark` overrides in Settings (`ic::SETTINGS`) and Preferences.
- **Environment override**: `OMP_THEME=light` or `OMP_THEME=dark` overrides the initial preference at startup (useful for automated screenshots and testing).
- **Runtime contrast helpers**:
  - `theme::relative_luminance(col)` & `theme::contrast_ratio(a, b)` — WCAG 2.1 sRGB linearization.
  - `theme::contrast_ink(bg)` / `theme::on_solid(bg)` — selects `#FFFFFF` or `gray(24)` (`#181818`), whichever yields higher contrast on a solid fill.
  - `theme::adapt_for_theme(col, dark)` — darkens (light mode) or lightens (dark mode) arbitrary curve/stroke colors via binary search until contrast against `canvas_fill` reaches `>= 3.2:1`.
  - `theme::adapt_text_for_theme(col, dark)` — adapts colored text/table labels until contrast reaches `>= 4.6:1` against card/panel fill.

---

## 4. Color Tokens

### 4.1 Neutral Chrome Surfaces (`R == G == B`)

| Token (`theme::*` / `Visuals`) | Dark Theme | Light Theme | Usage |
| :--- | :--- | :--- | :--- |
| `extreme_bg_color` | `#0F0F0F` `rgb(15,15,15)` | `#FFFFFF` `rgb(255,255,255)` | Recessed tracks, segmented control wells, text inputs, 2D geometry canvas |
| `bar_fill` | `#131313` `rgb(19,19,19)` | `#DCDCDC` `rgb(220,220,220)` | Top title bar (`38 px`) |
| `canvas_fill` | `#161616` `rgb(22,22,22)` | `#FAFAFA` `rgb(250,250,250)` | Model Map canvas, schematic & 2D plot backgrounds |
| `vp_bg` | `#161616` `rgb(22,22,22)` | `#F4F4F4` `rgb(244,244,244)` | 3D viewport background |
| `sidebar_fill` | `#181818` `rgb(24,24,24)` | `#EAEAEA` `rgb(234,234,234)` | Home screen left navigation sidebar (`236 px`) |
| `panel_fill` | `#1B1B1B` `rgb(27,27,27)` | `#F6F6F6` `rgb(246,246,246)` | Primary side panels, view bar, active titlebar tab fill |
| `window_fill` | `#1B1B1B` `rgb(27,27,27)` | `#F8F8F8` `rgb(248,248,248)` | Floating windows and modal dialogs |
| `faint_bg_color` | `#202020` `rgb(32,32,32)` | `#EEEEEE` `rgb(238,238,238)` | Alternating striped table rows, markdown blockquotes |
| `card_fill(hovered=false)` | `#212121` `rgb(33,33,33)` | `#FDFDFD` `rgb(253,253,253)` | Cards, KPI tiles, table frames, empty states |
| `card_fill(hovered=true)` | `#282828` `rgb(40,40,40)` | `#FFFFFF` `rgb(255,255,255)` | Hovered cards and interactive rows |
| `bubble_fill` | `#262626` `rgb(38,38,38)` | `#EAEAEA` `rgb(234,234,234)` | Assistant user chat bubbles (distinct from `panel_fill`) |
| `code_bg_color` | `#2C2C2C` `rgb(44,44,44)` | `#ECECEC` `rgb(236,236,236)` | Inline code spans and fenced code blocks |
| `popover_fill` | `rgba(28,28,28,240)` | `rgba(255,255,255,244)` | Floating tooltips, plot hover readouts, Model Tree & Navigator cards |
| `scrim_fill` | `rgba(20,20,20,212)` | `rgba(250,250,250,224)` | Translucent backdrop behind 3D HUD pills, legends, and plot axis chips |

### 4.2 Borders, Widget States & Text Ink

| Token | Dark Theme | Light Theme | Usage |
| :--- | :--- | :--- | :--- |
| `border_subtle` | `#303030` `gray(48)` | `#D8D8D8` `gray(216)` | Structural hairlines, panel dividers, noninteractive borders |
| `border_default` / `card_stroke` | `#404040` `gray(64)` | `#C6C6C6` `gray(198)` | Default card, window, and frame outlines |
| `popover_stroke` | `#484848` `gray(72)` | `#BCBCBC` `gray(188)` | Popover, tooltip, and HUD pill borders |
| `border_strong` | `#606060` `gray(96)` | `#9C9C9C` `gray(156)` | Focused / high-emphasis container borders |
| Body text (`noninteractive.fg`) | `#C3C3C3` `gray(195)` | `#262626` `gray(38)` | Primary body copy and labels |
| Weak text (`weak_text_color`) | `#909090` `gray(144)` | `#5C5C5C` `gray(92)` | Secondary captions, units, metadata (`>= 4.5:1` AA verified) |
| Widget `inactive.bg_fill` | `#303030` `gray(48)` | `#E8E8E8` `gray(232)` | Resting buttons, checkboxes, combo boxes |
| Widget `hovered.bg_fill` | `#424242` `gray(66)` | `#DCDCDC` `gray(220)` | Hovered controls (light fg darkens to `gray(24)`) |
| Widget `active.bg_fill` | `#4B4B4B` `gray(75)` | `#D0D0D0` `gray(208)` | Pressed controls (light fg darkens to `gray(18)`) |
| Widget `open.bg_fill` | `#282828` `gray(40)` | `#E4E4E4` `gray(228)` | Expanded menus / combo triggers |

### 4.3 Semantic, Status & Selection Accents

| Token | Dark Theme | Light Theme | Usage |
| :--- | :--- | :--- | :--- |
| `accent` | `#60A2F8` `rgb(96,162,248)` | `#1854B2` `rgb(24,84,178)` | Primary selection stroke, active tab bar, hyperlinks, search match |
| `solid_accent_bg` | `#286CCE` `rgb(40,108,206)` | `#1C5CBA` `rgb(28,92,186)` | Primary CTA buttons (e.g., Open example, Convert) — pair with `on_solid` |
| `info` / `info_bg` | `#8CC0FA` / `#182A42` | `#184EA2` / `#E6F1FD` | Informational banners, status hints, resolved 3D coordinates |
| `success` / `success_bg` | `#5AD278` / `#16321E` | `#127030` / `#E4F6E9` | Passed checks, healthy/wired status, live indicators |
| `solid_success_bg` | `#20863E` `rgb(32,134,62)` | `#187A36` `rgb(24,122,54)` | Ready-to-run `Run` split button fill |
| `warn` / `warn_bg` | `#EBAF46` / `#362A14` | `#844A00` / `#FEF4DA` | Warnings, conflict notices, search match highlights |
| `unsaved` | `#EBAA3C` `rgb(235,170,60)` | `#985400` `rgb(152,84,0)` | Unsaved-changes dot (`r = 3.2 px`) on model tabs |
| `error` / `error_bg` | `#F06C5C` / `#381A18` | `#AF1E19` / `#FDEAE8` | Validation errors, invalid field borders, failed steps |
| `solid_error_bg` | `#C4302A` `rgb(196,48,42)` | `#B9241E` `rgb(185,36,30)` | `Stop` button, destructive confirm CTAs, frameless Close hover |
| `subassembly` | `#AF87F0` `rgb(175,135,240)` | `#6C3AAF` `rgb(108,58,175)` | Subassembly blocks, breadcrumbs, CMOS standard cells |
| `sel_bg` | `#1E3252` `rgb(30,50,82)` | `#D6E8FC` `rgb(214,232,252)` | `Visuals::selection.bg_fill` (selected text / controls) |
| `tree_sel_bg_for` / `tree_sel_fg` | `#2668C6` / `#FFFFFF` | `#D4E6FC` / `#123878` | Model Tree selected row background and foreground text |
| `tree_accent_for` | `#68ACFC` `rgb(104,172,252)` | `#1854B2` `rgb(24,84,178)` | Model Tree icons, Navigator viewport box, active filter indicators |
| `sel_box_fill_for` / `sel_box_stroke_for` | `rgba(96,168,255,48)` / `#60A8FF` | `rgba(24,96,204,38)` / `#1858C0` | Shift-drag marquee box selection on Model Map |

### 4.4 Physical Interface Domains (`theme::domain_color`)

Used for port circles/squares and connection wires on the Model Map (`>= 3.0:1` UI contrast on `canvas_fill`):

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

### 4.5 Dimensionality, Geometry & 3D Viewport Tokens

- **Component Library Dimensionality (`theme::dim_color`)**:
  - `0D`: `#E6A24C` (dark) / `#8E4A08` (light)
  - `1D`: `#64C670` (dark) / `#14702C` (light)
  - `2D`: `#5CB2E4` (dark) / `#106090` (light)
  - `3D`: `#B28CEB` (dark) / `#683AA8` (light)
- **Geometry Editor Dimension Badges (`theme::dim_badge`)**:
  - `1D`: `#5FAFF0` / `#1456AC`; `2D`: `#64C88C` / `#127038`; `3D`: `#E6A555` / `#8E4A08`.
- **Geometry Previews & Selector Gizmos**:
  - Line preview: `#5AAFF0` / `#1969C3`; Open curve: `#EB9628` / `#AF5C00`; Solid preview: `#A5B2C4` / `#707E90`.
  - Active interface highlight (`iface_active`): `#FFD746` / `#B46400`; 6-color `iface_palette` for multi-interface highlighting.
  - Selector gizmos: Plane `#5AC8FF` / `#1476C8`, Box `#6EE191` / `#168842`, Sphere `#E18CF0` / `#942AAC`.
- **3D Viewport Ground Grid, Selection & Axes**:
  - Grid minor: `#262626` / `#E0E0E0`; Grid major: `#3A3A3A` / `#C4C4C4`.
  - Selection outline (`vp_select`): `#FFD248` / `#C46C00`.
  - Axes (`vp_axis`): **X** `#EB5C52` / `#C02A22`, **Y** `#58CE70` / `#188636`, **Z** `#5CA0F8` / `#1C5CC2`.

### 4.6 Plot Series Palette (Colorblind-Safe Okabe-Ito / Tol Derived)

`theme::series_line(i, dark)` provides 8 categorical trace colors (`>= 3.0:1` on `canvas_fill`); `theme::series_text(i, dark)` provides darkened light-mode inks (`>= 4.5:1` on panels/cards):

| Index | Hue | Dark Line & Text | Light Line | Light Text |
| :---: | :--- | :--- | :--- | :--- |
| 0 | Blue | `#56A8F5` `rgb(86,168,245)` | `#0066BC` `rgb(0,102,188)` | `#005CAC` `rgb(0,92,172)` |
| 1 | Orange | `#F0923E` `rgb(240,146,62)` | `#C45E00` `rgb(196,94,0)` | `#A24A00` `rgb(162,74,0)` |
| 2 | Bluish green | `#48C692` `rgb(72,198,146)` | `#00825C` `rgb(0,130,92)` | `#00704E` `rgb(0,112,78)` |
| 3 | Reddish purple | `#D87ABA` `rgb(216,122,186)` | `#AA3886` `rgb(170,56,134)` | `#982C76` `rgb(152,44,118)` |
| 4 | Yellow / Ochre | `#EACE4E` `rgb(234,206,78)` | `#947200` `rgb(148,114,0)` | `#7C5E00` `rgb(124,94,0)` |
| 5 | Sky blue / Cyan | `#60CAEC` `rgb(96,202,236)` | `#007EA8` `rgb(0,126,168)` | `#006C92` `rgb(0,108,146)` |
| 6 | Vermillion | `#E86856` `rgb(232,104,86)` | `#C2341C` `rgb(194,52,28)` | `#AE2814` `rgb(174,40,20)` |
| 7 | Lavender / Indigo | `#A898F0` `rgb(168,152,240)` | `#664ABC` `rgb(102,74,188)` | `#5C40B0` `rgb(92,64,176)` |

Special plot guides: Animation playhead `cursor_now` `#F5CA44` / `#B06800`; Harmonic order line `order_line` `#F0AC40` / `#A65C00`.

---

## 5. Typography & Number Formatting

### 5.1 Type Scale

The app uses egui's built-in proportional and monospace fonts (no external font bundle required) with a strict **`FONT_MIN = 11.0 pt`** floor (raising egui's `9 pt` default `Small` style to meet desktop legibility guidelines).

| Style / Role | Family | Size (pt) | Where Used |
| :--- | :--- | :---: | :--- |
| `TextStyle::Small` (`FONT_MIN`) | Proportional | `11.0` | Badges, colorbar ticks, axis chips, perf HUD, compact metadata |
| `TextStyle::Monospace` | Monospace | `12.0` | Numeric tables, code blocks, expression readouts, HUD overlays, file paths |
| `TextStyle::Body` | Proportional | `13.0` | Default labels, descriptions, inspector rows, tabs |
| `TextStyle::Button` | Proportional | `13.0` | Standard buttons, chips, menu items |
| `TextStyle::Heading` | Proportional | `17.0` | Home section headings, primary dialog headers |
| Navigation / Bar Labels | Proportional | `14.0`–`14.5` | Title bar & view bar buttons, Home sidebar links, empty-state titles |
| KPI Values | Monospace Bold | `15.0` | `viewkit::kpi_card` primary metric readouts |
| Action Card / Detail Titles | Proportional | `15.5`–`20.0` | Home action cards (`15.5`), Example detail titles (`20.0`) |
| Page Titles | Proportional | `28.0` | Home Start / Recent / Examples top headings |
| Markdown Headings (`#`–`####`) | Proportional | `1.55×`, `1.30×`, `1.12×`, `1.04×` | Relative to base body font (`13 pt`), with rules under H1 & H2 |
| Canvas Zoomed Tags | Proportional | `10.0`–`18.0` | Scaled by canvas zoom, clamped (`10–13` band tags, `10–18` node labels) |

### 5.2 Engineering Number Formatting

- **Display / Plot ticks (`fmt2` / `fmt_tick`)**: Up to 2 decimal places in `[1e-2, 1e5)`, compact scientific notation (`1.25e-4`, `3.4e6`) outside that range, trailing zeros trimmed, `-0` normalized to `0`, `NaN` rendered as `–`, infinities as `∞` / `-∞`. Log axes format integer powers cleanly (`0.01`, `0.1`, `1`, `10`, `100`, `1e3`).
- **Editable numeric inputs (`fmt_sci` / `parse_sci`)**: Preserves up to 9 significant digits; accepts plain decimals, `e`/`E` notation, Unicode minus `−`, underscores, and `1x10^-6` / `1×10^-6` expressions; rejects `NaN`/`Inf`.

---

## 6. Spacing, Radii, Elevation & Scrollbars

All scale tokens are defined in `omp/src/app/theme.rs`:

| Category | Token | Value | Typical Usage |
| :--- | :--- | :---: | :--- |
| **Spacing** | `SP_XS` | `4.0 px` | Tight inline gaps, vertical button padding, playback bar gaps |
| | `SP_SM` | `8.0 px` | Default horizontal `item_spacing`, horizontal `button_padding`, card gutters |
| | `SP_MD` | `12.0 px` | `window_margin`, panel internal padding, section spacing |
| | `SP_LG` | `16.0 px` | Major page gutters, empty-state padding |
| **Defaults** | `item_spacing` | `(8.0, 6.0)` | Global widget spacing |
| | `button_padding` | `(8.0, 4.0)` | Global button internal padding |
| | `tooltip_delay` | `0.15 s` | Fast hover help response (vs egui's `0.5 s` default) |
| **Corner Radii** | `R_SM` | `4 px` | Chips, badges, tooltips, numeric frames, axis chips, colorbar pills, split Run button outer corners |
| | `R_MD` | `6 px` | Cards, KPI tiles, popovers, chat bubbles, `window_corner_radius`, `menu_corner_radius` |
| | `R_LG` | `10 px` | Hero action cards, Home table frames, empty-state cards |
| | Special | `7 px` / `8 px` | Model tabs (`nw/ne = 7`, `sw/se = 0`), segmented view switcher (`7`), canvas component cards (`8`) |
| **Scrollbars** | `ScrollStyle` | `bar_width = 8.0`, `handle_min_length = 24.0` | Built on `ScrollStyle::thin()` for unobtrusive slim tracks |
| **Elevation** | Shadows | `0, 3` blur `10` (floating panels); `2, 3` `alpha 40` (canvas nodes) | Subtle depth only for floating map overlays and canvas nodes; flat hairlines elsewhere |

---

## 7. Procedural Vector Icon System

Source: `omp/src/app/icons/` (`mod.rs`, `pen.rs`, `ui.rs`, `views.rs`, `comp_mech.rs`, `comp_phys.rs`).

### 7.1 Construction Rules
- **Canvas**: `24.0 × 24.0` coordinate grid (`GRID = 24.0`, origin top-left, `+y` down).
- **Stroke weight**: Uniform `STROKE = 1.75` grid units. Secondary detail (hatching, schematic ticks, internal lines) uses `Pen::thin(...)` at `0.6 × STROKE = 1.05`.
- **Primitives (`Pen`)**: `line`, `poly`, `closed`, `rect`, `fill_rect`, `circle`, `ellipse`, `arc`, `ellipse_arc`, `bezier`, `quad`, `wave`, `zigzag`, `head`, `arrow`, `fill`, `dot`.
- **Scaling & Rendering (`icons::paint`)**:
  - Scales by `k = min(w, h) / 24.0`; clamps primary strokes to `>= 1.0 px`, thin strokes to `>= 0.75 px`, and dots to `>= 1.05 px`.
  - When rendered smaller than `13.0 px`, thin strokes dim by `gamma_multiply(0.78)` so tiny icons stay visually balanced.
  - Round caps and sharp-corner joins (`dot < 0.95`) are synthesized for opaque strokes (`alpha == 255`) and intentionally skipped for translucent strokes to prevent alpha double-blending knots.
  - Tessellated `Op` vectors are cached once per icon name in a global `OnceLock<RwLock<HashMap>>`.

### 7.2 Icon Modules & Sizes
- **`ui.rs`** (70 icons): Window chrome, navigation, file actions, media/run controls, status glyphs, physics domain badges (`PHYS_*`), and generic `"component"` fallback.
- **`views.rs`** (26 unique icons + 7 aliases): Result viewer tabs, playback controls (`SKIP_START`, `LOOP`), slice shapes, vector/moment marks, thermal diagram symbols.
- **`comp_mech.rs`** (100 icons, 126 component-kind mappings): Multibody, FEA, joints, BCs, vehicles, acoustics.
- **`comp_phys.rs`** (151 icons, 151 mappings): Circuits, magnetics, thermal, gas, chemistry, CFD/SPH, refrigeration, hydraulics, controls, life monitors, ducts, PDE/FVM/topopt, valvetrain, electrochemistry, MHD, RF, soft mechanics.
- **Standard sizes**: `16.0 pt` default (`icons::SIZE`); `28 pt` empty states; `26 pt` inspector header; `20 pt` window controls; `18 pt` title bar icon buttons; `15 pt` banners & command palette; `13–14 pt` search boxes & tree rows; `11–12 pt` chevrons & inline action icons.
- **Tinting**: Use `icons::atom(ic)` so icons automatically inherit the active widget's foreground text color across resting/hover/active/disabled states. Use `icons::atom_colored` or `icons::paint` only when semantic or domain tinting is intentional.
- **Safety net**: Unit tests verify every component in `library()` has a mapped icon and every icon stays within `[0, 24]` bounds. Unknown icon names fall back to `MISSING` (rounded square with `?`).

---

## 8. Window Chrome, Title Bar & Workspace Layout

### 8.1 Main Window (`omp/src/main.rs`)
- **Default size**: `1600 × 980` (overridable via `OMP_WINDOW_SIZE=WxH`); **minimum size**: `1000 × 640`.
- **Platform framing**:
  - **macOS**: Native decorations with `fullsize_content_view(true)` and hidden OS titlebar/title; native traffic lights sit inside the custom `38 px` title bar (`MAC_PAD = 76.0 px` leading inset).
  - **Windows / Linux**: Frameless (`decorations = false`), custom `1 px` outer border hairline, 8 invisible resize zones (`edge = 5 px`, `corner = 12 px`), and right-aligned `46 × 38 px` minimize / maximize-restore / close buttons (close hover fills `solid_error_bg`).

### 8.2 Top Title Bar (`omp/src/app/titlebar.rs`, `BAR_H = 38.0 px`)
- Fill: `theme::bar_fill(dark)` with a `1 px` bottom hairline (`border_subtle`). Dragging empty bar space moves the window; double-clicking maximizes/restores.
- **Left-to-right**:
  1. App logo (`22 × 22` px, opens Home) + Home button (`32 × 38` px, `18 px` icon).
  2. Menus: `File` (`44 px`), `Scripting` (`76 px`, expands to `92 px` with a `10 px` red recording dot while recording `pyomp` actions).
  3. Vertical divider (`1 × 18 px`) + Undo / Redo buttons (`28 × 38 px`).
  4. **Model Tab Strip**: Tabs span `bar.top() + 6` to `bar.bottom()` (`32 px` tall, top radius `7 px`, square bottom) and resize proportionally in `[72, 200]` px; overflow activates `18 px` left/right scroll arrows. The active tab fills with `panel_fill` and a `2 px` top `accent` bar (inset `7 px`) so it visually merges into the view bar below. Tabs show a `13 px` spinner while running, a `3.2 px` amber `unsaved` dot when dirty, truncated title, and hover/active `18 × 18` close button.
  5. `+` New tab button (`30 × 38 px`).
- **Right-to-left**: Window controls (Win/Linux) → Help menu → Settings menu → Command Palette (`ic::SEARCH`) → `Assistant` → `Examples` (text labels collapse to icon-only below `1400 px` width).

### 8.3 View Bar (`OmpApp::view_bar`, hidden on Home)
Responsive breakpoints: `compact < 1360 px`, `tiny < 1180 px`, `narrow < 1080 px`.
- **Left**: Segmented primary view switcher inside an `extreme_bg_color` pill (`R = 7`, `2 px` inner margin): `Model Map`, `Case Setup`, `Run Setup`, `Results`, and conditional `Real-Time` (with green live indicator dot).
- **Center**: Context tools (`3D preview`, `Geometry`, `Materials`, `Tables`, `Tools ▾`, or Results `Export glTF` / `Export HTML 3D` / `Explorer`), progressively folding into `Tools ▾` on narrower windows.
- **Right**: `Model info` toggle, clickable Study Type badge (`accent`), and **Run Controls**:
  - Split Run button: `[ ▶ Run ][ ▾ ]` (`58 × 24` + `22 × 24`, `1 px` gap, `R_SM` outer corners). Fill is `solid_success_bg` when zero errors exist, or `error_bg` with `1 px` `error` stroke when blocked. Chevron menu offers Regular Run (`F5`), Real-Time Run, Optimization Run, and Monte Carlo Run.
  - While running: `ProgressBar` (`120 × 14 px`, `70 px` on `tiny`) + red `Stop` button (`solid_error_bg`).
  - Diagnostics triggers: Run Log icon (`views::LOG`) and `check_badge` (error/warning icons + counts).

### 8.4 Workspace Dock Regions (`omp/src/app/mod.rs`)

```text
+-----------------------------------------------------------------------------+
| Title Bar (38 px): Logo | Home | File | Scripting | Undo/Redo | Tabs | + |  |
+-----------------------------------------------------------------------------+
| View Bar: [Map|Cases|Run|Results] | Tools...            | Run ▾ | Log | ⚠/✖ |
+--------------------+-------------------------------------+------------------+
| Component Library  | Central Panel                       | Properties /     |
| Panel::left        | - Map toolbar + Subassembly crumb   | Model Info       |
| 270 px (210..40%)  | - 2D Model Map Canvas               | Panel::right     |
| (Map view, toggle) |   + Floating Navigator & Model Tree | 420 px (240..45%)|
|                    |   + Bottom-left hint pill           | (Map, pinnable)  |
+--------------------+-------------------------------------+------------------+
| Diagnostics & Console Drawer — Panel::bottom, 195 px (110..45%), resizable  |
| Tabs: [Model Check] [Run Log] [All Models]                                  |
+-----------------------------------------------------------------------------+
```

- **No OS-style bottom status bar**: Global status lives in the View Bar badges and canvas bottom-left floating hint pill.
- **Persistent panel widths**: Side panels use stable IDs (`library`, `props_side_panel`, `diagnostics_drawer`) so user-dragged widths persist across component selections.
- **Detached Windows (`omp/src/app/detach.rs`)**: Secondary tools (3D Preview, Geometry Editor, Materials Manager, Tables, Export Center, Preferences, Manual, Action Recorder, AI Assistant, etc.) open in native OS viewports via `detach::native_window` (minimum `320 × 220`), with an `OMP_EMBED_WINDOWS=1` fallback to draggable embedded `egui::Window` frames.

---

## 9. Shared UI Primitives & Form Controls

Source: `omp/src/app/viewkit.rs`, `omp/src/app/numfield.rs`, `omp/src/app/props/`.

### 9.1 Standard Reusable Widgets (`viewkit.rs`)
- **`status_banner(ui, Severity, msg)`**: Full-width alert (`Info`, `Success`, `Warn`, `Error`), `R_MD` (`6 px`) radius, `10 × 7 px` margin, semantic `*_bg` fill, `1 px` border (`fg * 0.45`), `15 px` severity icon + wrapped message.
- **`empty_state(ui, icon, title, hint)`**: Centered card (`max_width = 380 px`), `card_fill`, `card_stroke`, `R_LG` (`10 px`), `20 × 16 px` margin, `28 px` weak icon, `14 pt` bold title, weak wrapped hint.
- **`kpi_card(ui, label, value, unit, accent)`**: `card_fill`, `card_stroke`, `R_MD`, `10 × 8 px` margin, `small().weak()` label, `15 pt` bold monospace value (`adapt_text_for_theme`), `small().weak()` unit, and optional `2.5 px` left vertical accent bar (inset `4 px` top/bottom).
- **`search_box(ui, id, query, hint, match_label)`**: Full-width search bar (`>= 22 px` tall) with `14 px` `ui::SEARCH` icon (`accent` when active, weak when empty), single-line `TextEdit`, optional match count badge, and `13 px` clear button (`Esc` while focused clears query).
- **`tip(painter, rect, pos, text, dark)`**: Floating canvas/plot tooltip (`12 pt`, `6 px` padding, `R_SM`, `popover_fill`, `1 px` `popover_stroke`), offset `(+16, +12)` and clamped to all 4 edges of its host rect.

### 9.2 Property Inspector & Numeric Inputs (`props/`, `numfield.rs`)
- **Inspector Layout**: Header with `26 px` domain/dim-colored icon, editable component name (`100–220 px`), Doc/Pin/Close actions, parameter search box + Expand/Collapse All, and grouped `CollapsingHeader`s (primary groups open by default; collapsed secondary groups display `"(N modified)"`).
- **2-Column Striped Attribute Grid**: `egui::Grid::num_columns(2).spacing([8.0, 6.0]).striped(true)`. Modified attributes show a leading `accent` dot (`●`), label, and `13 px` `ic::INFO` tooltip icon (`max_width = 380 px`).
- **Units & Parameter Actions**: Numeric fields pair with a `42 px` unit switcher `ComboBox` (`omp::units::alternatives`) and a `12.5 px` `ic::SLIDERS` action menu (Promote to Case Parameter, Write Expression, Design/Uncertain Variable, Reset to Default).
- **Deferred Validation (`numfield.rs`)**:
  - Uses `DragValue::update_while_editing(false)` so users can type partial expressions (`1e-`, `-0.`) without fighting premature clamping.
  - Out-of-range commits leave the model unchanged, retain the draft text in widget-local temp state, and invoke `mark_invalid`: paints a `1.5 px` outer `error` stroke (`radius = 3 px`), a top-right circular `!` badge (`r = 5.5 px`, `error` fill, `on_solid` glyph), and an allowed-range tooltip in active display units.
- **Expression Editor (`props/expr_editor.rs`)**: Token-level syntax highlighting (Parameters green, Unknown parameters violet, Functions/Constants info blue, Units purple, Errors/Bad units red underlined) with verdict-colored outer frame (`1.0–1.5 px`, `radius = 3 px`) and live active-case preview in the `540 px` expression modal.

---

## 10. Home Screen, Component Library & Model Tree

### 10.1 Home Screen (`omp/src/app/home.rs`)
- **Left Navigation (`236 px` fixed, `sidebar_fill`)**: Back-to-model row (`36 px` tall with `32 × 20 px` `"Esc"` keycap badge), `34 px` rounded (`7 px`) nav items (`Start`, `Recent`, `Examples`, file actions, `Documentation`, `Assistant`), and bottom-pinned logo + version footer.
- **Main Content (`max_width = 1240 px`, margins `36 / 28 / 26 / 0`)**:
  - **Start**: 1–4 column `74 px` action cards (`R_LG`, `40 × 40` icon tiles; `"New model"` uses tinted `accent` fill and `1.5 px` accent border), recent table (`5` rows, `R_LG` frame), and featured example cards (`1.6` aspect thumbnails, `R_MD`).
  - **Recent**: `300 px` search box, `"Forget N missing"`, `52 px` rows with hover-revealed forget button.
  - **Examples**: Pill filter chips (`26 px` tall, `R = 13`: Physics, Dimension, Complexity, Category menu, multi-select Components tree menu) above a split list (`62 px` rows) + resizable right detail pane (`42%`, `320..560 px`) with thumbnail, physics badges, primary `solid_accent_bg` `"Open example"` CTA, and markdown overview.

### 10.2 Component Library (`omp/src/app/comp_library.rs`)
- Docked left (`270 px` default) on `View::Map` with live search (`search_box`), 3-way grouping (`Physics` | `Dimension` | `Workflow`), and dimension/physics filter chips.
- Every leaf supports both **click-to-place** and **drag-and-drop** (`egui::dnd_drag_source`) — including while search or filters are active — rendering a snapped ghost preview box on the Model Map.

### 10.3 Floating Navigator & Model Tree (`omp/src/app/model_tree.rs`)
- Rendered as two stacked translucent `egui::Area` cards (`width = 240 px`, `popover_fill`, `popover_stroke`, `R_MD`, drop shadow `[0, 3]` blur `10`, anchored at `map_rect.top_left + (10, 10)`).
- **Navigator Minimap**: Collapsible, height `22%` of canvas (`64..124 px`), displays world bounds, `0.8 px` wires, colored component blocks, and live `1.5 px` `tree_accent_for` viewport rectangle (click/drag pans canvas).
- **Model Tree**: Collapsible, `21 px` rows (`13 px` indent/level, `3 px` pill radius), `Cmd/Ctrl+F` search that auto-expands matches and dims non-matching nodes on the canvas, plus direct geometry-editor shortcut buttons (`ic::CUBE`).

---

## 11. 2D Model Map Canvas

Source: `omp/src/app/canvas.rs`.

### 11.1 Canvas & Grid
- Background: `theme::canvas_fill(dark)`.
- Orthogonal grid lines every `40.0 * zoom` world units (`1.0 px`, `gray(42)` dark / `gray(228)` light), automatically hidden when spacing drops `<= 8.0 px`.
- Zoom range: `0.25×` to `3.0×` (cursor-anchored via `Cmd/Ctrl + wheel` or trackpad pinch).

### 11.2 Component Nodes
- Default size: `76.0 × 60.0` canvas units (resizable down to `36.0 × 30.0`, up to `600 × 600`), corner radius `8 px`, drop shadow `(+2, +3)` `alpha 40`.
- Body fill: `gray(46)` (dark) / `#FFFFFF` (light); header band `(15 * zoom).clamp(14, 0.45*h)` colored by active `MapColorMode` (`PartType` default, `Physics`, `Dimensionality`, `Solver`, or `Status`) with `contrast_ink` uppercase tag.
- Centered `22 * zoom` vector icon (or custom user image thumbnail). Subassemblies paint two offset stacked backing sheets (`+4, +4` and `+8, +8`) in `theme::subassembly`.
- Border weights: `1.0 px` default (`0.8×` band color), `2.5 px` `iface_active` when selected, `2.2 px` `accent` on wire-connect hover, `2.4 px` `accent` + `5.5 px` outer glow on search match.
- Bottom-centered name pill (`rgba(bg, 228)`, `R = 3 px`) drawn deferred above wires; top-right circular `!` validation badge (`r = 8 px`) when issues exist.

### 11.3 Ports, Wires & Snapping
- **Ports (`interface_r = 6.0 * zoom`)**:
  - **Owner / parent port**: Rounded square (`1.8 × r`).
  - **Connector port**: Circle (`r`).
  - **Connected vs open**: Solid `domain_color` fill when connected; canvas background fill with `1.5 * zoom` `domain_color` stroke when unconnected.
- **Wires**: Orthogonal routing by default (`STUB = 20.0`, auto-facing sides when `tidy_lines` is on); stroke width `(2.2` resting / `3.5` selected`) * sqrt(zoom)`. Free-angle segments in `Edit connections` mode use dashed `6/4` strokes with amber diamond handles (`#F5AF41` / `#D77D14`). Signal links use dashed `6/4` `1.2 px` neutral slate lines with open arrowheads.
- **Alignment Snapping (`SNAP_THRESHOLD_PX = 7.0 px`)**:
  - Toggleable from the canvas toolbar (`Snap`) and temporarily bypassed by holding `Alt`.
  - Aligns left, horizontal center, right, top, vertical center, and bottom edges against neighboring components during move, placement, and resize.
  - Active snaps paint `1.25 px` dashed (`5/3`) magenta guides (`#F052A5` dark / `#D2287D` light) with `2.5 px` endpoint dots. Unsnapped coordinates quantize cleanly on release (`2.0` drag, `10.0` new placement, `5.0` wire bends).
- **Real-Time Live Overlay (RLT)**: Tints node bodies (`0.22` dark / `0.16` light) toward the live colormap value, attaches `R_SM` numeric value badges, and anchors a `220 × 60 px` colorbar legend bottom-right.

---

## 12. 3D Viewports, Rendering HUDs & Scientific Colormaps

Sources: `omp/src/app/view3d.rs`, `view3d_gpu.rs`, `geom_nav.rs`, `render_panel.rs`, `omp/src/colormap.rs`.

### 12.1 3D Viewport Engine & Presets
- **GPU Raster (`view3d_gpu.rs`)**: `Rgba8Unorm` color, `Rg32Uint` entity/face/edge/vertex pick buffer, reversed `Depth32Float`, `4× MSAA`, 3-light GGX studio PBR with AgX tonemapping, analytic sphere impostors, anti-aliased capsule lines, and physical translucent liquid shading.
- **Live Render Presets (`render_panel::overlay`)**: `Raster`, `Enhanced` (real-time GPU PBR + reflections/shadows/AO), and `Path traced` (progressive GPU Monte Carlo path tracer with variance-reduced volume/transparency integration and temporal/spatial denoiser).

### 12.2 Viewport HUD Layout
All viewport overlays float on `scrim_fill` plates (`R_SM`/`R_MD`, `1 px` `popover_stroke`) and are clamped strictly inside the visible viewport clip rect so nothing overflows off-screen:

| Corner / Edge | Overlay Element | Notes |
| :--- | :--- | :--- |
| **Top-left** | Render preset pill (`Raster / Enhanced / Path traced` `104 px` ComboBox + gear popover `268 px` wide) + `Persp/Ortho` & `View` presets + telemetry text block | Popover exposes quality/SPP/denoise, Tone mode (`Data-faithful`, `Data-flat`, `Cinematic AgX`), EV, and HDRI environment. |
| **Top-right** | Tri-axis orientation gizmo (`center = right - 62, top + 62`, arm `30 px`, `+axis` `r = 8.5`, `-axis` `r = 7.2`) + Home chip (`r = 9.5` at `-38, -38`) + `Fit` / `Zoom sel` buttons | Click axis handle to snap view; drag `> 4 px` to orbit. |
| **Right edge** | Stacked collapsible Colorbar Legends (`width <= 112 px`, `14 px` gradient bar, `11 pt` title & min/mid/max pills, `▸ Hide` collapse to `24 px` tab) | Interactive variant (`viewkit::legend_interactive`) opens a `210 px` popover for Colormap, Range (`Auto`/`Global`/`Manual`), and Scale (`Linear`/`Log`). |
| **Bottom-left** | Compact interaction hint pill (`FONT_MIN`) | Orbit / pan / zoom shortcuts. |
| **Bottom-right** | Monospace performance status pill (`render_panel::status_line`) | `preset | tier | geom | spp | ms | res% | converged/refining`. |

### 12.3 Unified Scientific Colormaps (`omp/src/colormap.rs`)

Shared identically across 2D/3D renderers, CFD/FE slices, glTF exports, and HTML3D viewers (`Colormap::ALL`):

| Identifier | Display Label | Type | Best For |
| :--- | :--- | :--- | :--- |
| `default` | Default | Sequential 5-stop (blue → cyan → green → yellow → red) | General positive scalar fields |
| `diverging` | Diverging | Diverging 9-stop (ColorBrewer RdBu, neutral white midpoint) | Signed fields centered at zero (pressure Δ, displacement, charge) |
| `viridis` | Viridis | Perceptually uniform sequential 11-stop (matplotlib) | Publication-grade, colorblind-safe scalar magnitude |
| `turbo` | Turbo | High-contrast rainbow 10-stop (Mikhailov) | Fine local gradients requiring high dynamic contrast |
| `phase` | Phase (cyclic) | Cyclic 7-stop (wraps cleanly at `0` and `2π`) | Phase angles, periodic orientations |
| `coolwarm` | Coolwarm | Diverging 5-stop (Moreland 2009, neutral grey midpoint) | Signed fields over light or dark surfaces without harsh white blowout |
| `plasma` | Plasma | Perceptually uniform sequential 5-stop (matplotlib) | Thermal / intensity / energy fields |

---

## 13. Results Workspace & 2D Plotting

Sources: `omp/src/app/results.rs`, `omp/src/app/viewkit.rs`, `omp/src/app/cfd3d.rs`, `omp/src/app/render_export.rs`.

### 13.1 Results Layout & Controls
- **Result Tabs (`RTab`)**: Contextual tab bar (`item_spacing (4, 3)`, `button_padding (6, 3)`) showing only tabs relevant to the active study (up to 25 specialized domains: `Plots`, `Animation`, `Vehicle`, `Flow`, `Engine`, `CFD`, `Nozzle`, `PDE`, `Magnetics`, `Circuit`, `Timing`, `PLC`, `Motor`, `Mechanics`, `Thermal`, `Chemistry`, `Modes`, `Spectra`, `Curves`, `Fields`, `Sensors`, `Audio`, `Table`, `Log`, `Design Space`).
- **Left Inspector Sidebar (`Panel::left("res_tree")`, `290 px` default)**:
  - `Cases` list (`max_height = 180 px`) at top.
  - All Animation sidebar sections (**Parts**, **Color by**, **Display**, **Vectors**, **CFD domains**, **Rocket nozzle**, **Magnetics**, **Sensors**, **Robotics & Continuum**) use **bold collapsible headers collapsed by default** to prevent vertical clutter.
  - **Parts Tree**: Hierarchical category & subassembly tree with tri-state visibility checkboxes, `9 × 9 px` color swatches, instance counts, `Show all` / `Hide all`, search filter (shown when `> 6` parts), hover highlight (Raster), and right-click menu (`Isolate`, `Show all`, `Focus camera here`, `Follow with camera`). Visibility propagates identically to Raster, Enhanced, Path Traced, and offline Render Export.
- **Single-Row Playback Bar (`playback_with` / `viewkit::playback_bar`)**:
  - Consolidates camera controls (`Follow`, `Fit`), transport (`Play/Pause` via `Space`, `Skip Start`, `Loop`), speed control, dynamic-width frame slider (computed from remaining line width `row_right - cursor.x` to prevent horizontal overflow), time readout, and `Export…` into a single horizontal row.
- **Offline Rendered Animation Exporter (`render_export.rs`)**:
  - Supports active slice export toggle (CFD + 3D magnetics), `Use current camera` offset capture for follow-body shots, video-only MP4/GIF output (keeps intermediate PNG frames off by default), full-quality screen capture, and mid-render cancellation (`Esc` / Stop).

### 13.2 2D Plot Conventions (`viewkit.rs` & `results.rs`)
- **Canvas & Lines**: Background `canvas_fill`, `1.8 px` series strokes from `series_line`, `1.0 px` vertical synchronized hover hairline with `5.5 / 3.6 px` point markers and `11.5 pt` readout popover (max 12 rows + `+N more`).
- **Direct Axis Manipulation**: `18 px` bottom X-axis strip and `56 px` left Y-axis strip show resize cursors (`ResizeHorizontal` / `ResizeVertical`); drag scales that axis while keeping `0` visible when appropriate; wheel across zooms, wheel along pans.
- **Interactive Unit Chips (`axis_chips`)**: Floating `11 pt` `scrim_fill` pills (`R_SM`) at bottom-right (X) and top-left (Y) switch display units in-place without leaving the plot.
- **Analysis Overlays**: Supports `Y vs Time`, `X vs Y`, `Split Subplots`, `Log Y`, dual `A` (`accent`) / `B` (`warn`) measurement cursors (`Δx`, `Δy`), `FFT` + harmonic order lines, `RMS/THD` table, `2D Contour Maps` (`81 × 61` heatmap + marching squares), and Bode / Nyquist / Phasor views.

---

## 14. CAD / Geometry Editor & Materials Manager

### 14.1 Geometry Editor (`omp/src/app/geom_editor.rs`, `solidcraft_ui.rs`)
- **Window**: Detached `1240 × 760` viewport with a `38 px` custom title bar matching the main app.
- **3-Stage Segmented Workflow**: `1. CAD` (embedded SolidCraft parametric CAD) → `2. Assembly & Materials` → `3. Meshing & Interfaces`.
- **Stage 1 CAD Chrome**: Top tool ribbon, bottom `36 px` feature timeline (with right-click Edit / Roll / Suppress / Delete menu), right docked inspector (`316 px`, `250..420 px` when active), and top-left frosted **Floating Part Tree** card (`268 px` wide, `alpha 234`, `shadow blur 10`) over a full-bleed `View3D`.
- **Stage 3 2D/3D Picking**: Left `180 px` assets rail, `300 px` inspector, and 3D face/edge/point picker or 2D profile editor (`extreme_bg_color` canvas, `1.8 px` closed ink curves, `2.0 px` amber open curves, `2.2 px` `accent` selected features, `4.5 / 6.0 px` circle drag handles, `7 × 7 px` locked squares).

### 14.2 Materials Manager (`omp/src/app/materials_editor.rs`)
- **Window**: Detached `1000 × 700` viewport with `Library` and `Assignments` tabs (both supporting direct custom property editing).
- **Left Rail (`300 px`)**: Search box, Type/Source filters, 7 Physics toggles (`Mech`, `Ther`, `Elec`, `Mag`, `Flow`, `Acou`, `Opt`), and collapsible categories with `12 × 12 px` circular swatches (`2 × 2` checkerboard behind translucent materials with `alpha < 245`) + color-coded single-letter physics tags.
- **Detail Inspector**: `96 × 96 px` PBR material preview sphere (GPU path-traced at `160 × 160` / `64 spp` debounced `300 ms`, with procedural lit-sphere fallback), Finish presets (`Matte`, `Satin`, `Brushed Metal`, `Polished`, `Glass`), IOR presets, 4 texture slots, and temperature-dependent property tables.

---

## 15. Assistant & Markdown Styling

Sources: `omp/src/app/assistant.rs`, `omp/src/app/markdown.rs`.

- **Message Differentiation**:
  - **User messages**: Rounded card (`R_MD`, `8 px` margin, `card_stroke`) filled with `theme::bubble_fill(dark)` (`gray(38)` dark / `gray(234)` light) — explicitly distinct from `panel_fill` — with `96 px` attachment thumbnails.
  - **Assistant messages**: Clean unboxed panel flow headed by a `small().weak()` `"Assistant"` label and rendered through `markdown::show`.
- **Tool Call Cards**: Grouped collapsible cards with semantic status icons (`CHECK` `success`, `ERROR` `error`, animated `BUSY` spinner, `DOT` weak), one-line argument summaries, expandable formatted JSON Arguments/Output blocks with `Copy` buttons, and clickable file chips.
- **Markdown & Math (`markdown.rs`)**:
  - Inline `$...$` / `\(...\)` and display `$$...$$` / `\[...\]` (`1.15×` scale with optional right-aligned equation numbers) rendered cleanly into Unicode math/subscripts/superscripts.
  - **Blockquotes**: `faint_bg_color`, `R_SM`, `10 × 6 px` margin, and a **`3.0 px` vertical left `accent` bar**.
  - **Code Blocks**: `code_bg_color`, `1 px` `card_stroke`, `R_SM`, top header strip with weak monospace language tag + right-aligned `Copy` button, horizontally scrollable monospace body.
  - **Tables**: Horizontally scrollable `egui::Grid::striped(true)` with bold header row and separator rule.
  - **In-page Search**: Matches highlighted in `warn_bg` with `warn` stroke; active match highlighted in solid `warn` with `contrast_ink`.

---

## 16. Keyboard Shortcuts & Interaction Conventions

### 16.1 Keyboard Shortcuts

| Scope | Shortcut | Action |
| :--- | :--- | :--- |
| **Global** | `Cmd/Ctrl + K` | Toggle Command Palette & Quick Insert |
| | `Cmd/Ctrl + N` | New model tab |
| | `Cmd/Ctrl + O` | Open model file |
| | `Cmd/Ctrl + S` / `Cmd/Ctrl + Shift + S` | Save / Save As |
| | `Cmd/Ctrl + W` | Close active tab |
| | `Ctrl + Tab` / `Ctrl + Shift + Tab` | Next / Previous model tab |
| | `Esc` (on Home) | Return to active model |
| **Workspace** | `F5` | Run active study |
| | `Cmd/Ctrl + 1..4` | Switch view (`Map`, `Cases`, `Run Setup`, `Results`) |
| | `Cmd/Ctrl + Z` / `Cmd/Ctrl + Shift + Z` (`Ctrl + Y`) | Undo / Redo |
| | `Cmd/Ctrl + F` | Open Model Tree & focus search (or Manual search in Manual window) |
| **Model Map** | `F` | Fit Model Map to viewport |
| | `Cmd/Ctrl + A` | Select all components at current level |
| | `Cmd/Ctrl + D` | Duplicate selection (`+30, +30` offset) |
| | `Cmd/Ctrl + G` | Group selection into a Subassembly |
| | `Delete` / `Backspace` | Delete selected bend point, component(s), wire, or note |
| | `Shift + Drag` | Marquee box select (`Cmd/Ctrl` merges/toggles) |
| | `Hold Alt` (while dragging/resizing) | Temporarily bypass alignment & grid snapping |
| | `Esc` | Clear wire pick → exit connection edit → cancel placement & deselect |
| **Results** | `Space` | Play / Pause animation (when no text input or popup has focus) |
| | `Esc` | Cancel active offline render export |

### 16.2 Dismissal & Focus Rules
- **Right Properties / Model Info panel**: Clicking empty canvas background clears selection and closes the right panel unless pinned (`ic::PIN`). Opening Properties replaces Model Info cleanly.
- **Popovers & Menus**: Colorbar configuration popovers and action menus use `CloseOnClickOutside` except where iterative adjustments are expected (such as video export quality settings, which stay open while tweaking controls).
- **Escape key hierarchy**: Dismisses active modal or popup first, then clears search box if focused, then steps down canvas modes (`pick` → `edit_conn` → `placing`/selection), then returns from Home to the active model.

---

## 17. Companion Surfaces (`omp-web`, HTML3D, Reports, Telemetry HUD)

### 17.1 Web Companion (`web/src/theme.rs`, `web/index.html`)
- Mirrors the desktop app's pure neutral grey surfaces, `11 pt` font floor, `0.15 s` tooltip delay, and WCAG AA contrast tests (`web_theme_tokens_meet_wcag_aa`).
- Minor surface delta: light `panel_fill` is `gray(242)` (`#F2F2F2`) vs desktop `gray(246)` (`#F6F6F6`); `web/index.html` pre-styles the loading spinner with `#F6F6F6` / `#1B1B1B` CSS variables to avoid theme flash on startup.

### 17.2 Standalone 3D HTML Export (`omp/src/html3d/viewer.css`)
- Self-contained Three.js + optional ray-traced HTML viewer styled with a dark-slate / crisp-light CSS token set:
  - Dark: `--bg: #11141a`, `--bg-panel: #181c24`, `--bg-viewport: #141821`, `--accent: #4c8dff`.
  - Light: `--bg: #eef2f7`, `--bg-panel: #ffffff`, `--accent: #2563eb`.
- Chrome geometry: `42 px` `#topbar`, `306 px` collapsible `#sidebar` (switches to overlay drawer `<= 780 px`), `44 px` `#bottombar`, `22 px` status bar, bottom-left `#colorbar-stack` using `omp::colormap` LUTs, bottom-right `92 × 92 px` `#gizmo-canvas`, and centered `320 px` `#export-overlay` modal with `backdrop-filter: blur(4px)`.

### 17.3 Static HTML Simulation Reports (`omp/src/report.rs`)
- Print-friendly light document layout (`sans-serif`, `max-width: 60em`, `margin: 2em auto`, `#bbb` table rules, `#eee` headers, `#f3f3f3` metric blocks).
- Embedded SVG/PNG charts (`720 × 400`, `#e0e0e0` gridlines, `#888` frame, `#333` ink) use a 6-color high-contrast light palette (`#1F77B4`, `#D62728`, `#2CA02C`, `#FF7F0E`, `#9467BD`, `#17BECF`).

### 17.4 Offline Rendered Telemetry PiP / HUD (`omp/src/render/hud.rs`)
- Pure-Rust RGBA8 compositor for synchronized video overlays (default opacity `0.84`, four corner `HudAnchor` slots): title/timestamp bar, time-series plot with red playhead and threshold line (default trace `#FFAC30`), PLC ladder/I/O status badges (green/amber/grey), top-down LiDAR/AMR trajectory map, and camera inspection PiP insets.

---

## 18. Contributor Checklist for New GUI Work

When adding or modifying any screen, panel, or widget in `omp/src/app/`:

- [ ] **Use `theme::*` tokens — never hardcode chrome greys or dark-only colors.** Test visually in **both Light and Dark modes** (or launch with `OMP_THEME=light` / `OMP_THEME=dark`).
- [ ] **Respect pure neutral chrome (`R == G == B`)** for backgrounds, cards, and borders; apply color only for semantic states, physics domains, plots, and scientific colormaps.
- [ ] **Meet WCAG 2.1 AA contrast**: `>= 4.5:1` for text and `>= 3.0:1` for strokes/markers. Use `theme::on_solid(bg)` on filled pills/buttons and `theme::adapt_for_theme` / `theme::adapt_text_for_theme` for dynamic colors.
- [ ] **Stay at or above `FONT_MIN` (`11.0 pt`)** for all readable UI text.
- [ ] **Use `theme::SP_*` and `theme::R_*` constants** (`4 / 8 / 12 / 16 px` spacing; `4 / 6 / 10 px` corner radii) and prefer existing `viewkit::*` primitives (`status_banner`, `empty_state`, `kpi_card`, `search_box`, `playback_bar`, `legend_interactive`, `tip`) over ad-hoc duplicates.
- [ ] **Draw new icons with `icons::Pen` on the `24 × 24` grid (`STROKE = 1.75`)** rather than embedding raster icons or raw emoji/Unicode symbols, and register them in `ALL` / `BY_KIND`.
- [ ] **Use `numfield::*` for bounded numeric inputs** so validation happens on commit with consistent error styling and unit conversion.
- [ ] **Guard against horizontal overflow** in toolbars and overlays: compute remaining row width (`row_right - ui.cursor().min.x`) inside `horizontal_wrapped` rows and clamp floating HUDs to `ui.clip_rect()`.
- [ ] **Default dense sidebar sections to bold collapsible headers (collapsed by default)** so high-density workspaces remain scannable at `1000 × 640`.
- [ ] **Keep `theme.rs` and `icons/mod.rs` unit tests green** when adding new tokens, domains, or component icons.
