//! Application chrome icons: title bar, menus, dialogs, assistant, physics types.

use super::pen::{Icon, Pen};

pub const HOME: Icon = Icon("home");
pub const SAVE: Icon = Icon("save");
pub const PLUS: Icon = Icon("plus");
pub const CLOSE: Icon = Icon("close");
pub const WIN_MIN: Icon = Icon("win_min");
pub const WIN_MAX: Icon = Icon("win_max");
pub const WIN_RESTORE: Icon = Icon("win_restore");

// Shared icons: drawn here, also used by the result viewers (`views`).
pub const PLAY: Icon = Icon("play");
pub const PAUSE: Icon = Icon("pause");
pub const STOP: Icon = Icon("stop");
pub const SETTINGS: Icon = Icon("settings");
pub const WARNING: Icon = Icon("warning");
pub const ERROR: Icon = Icon("error");
pub const CHECK: Icon = Icon("check");
pub const INFO: Icon = Icon("info");
pub const HELP: Icon = Icon("help");
pub const TRASH: Icon = Icon("trash");
pub const FOLDER_OPEN: Icon = Icon("folder_open");
pub const IMPORT: Icon = Icon("import");
pub const EXPORT: Icon = Icon("export");
pub const BOOK: Icon = Icon("book");
pub const CHART: Icon = Icon("chart");
pub const COPY: Icon = Icon("copy");
pub const RELOAD: Icon = Icon("reload");
pub const UNDO: Icon = Icon("undo");
pub const REDO: Icon = Icon("redo");
pub const SEARCH: Icon = Icon("search");
pub const CHEVRON_UP: Icon = Icon("chevron_up");
pub const CHEVRON_DOWN: Icon = Icon("chevron_down");
pub const CHEVRON_LEFT: Icon = Icon("chevron_left");
pub const CHEVRON_RIGHT: Icon = Icon("chevron_right");
pub const POP_OUT: Icon = Icon("pop_out");
pub const CUBE: Icon = Icon("cube");
/// Geometry Editor toolbar icon.
pub const GEOM: Icon = Icon("geom");
pub const EDIT: Icon = Icon("edit");
pub const LINK: Icon = Icon("link");
pub const BUSY: Icon = Icon("busy");
pub const FIT: Icon = Icon("fit");
pub const EYE: Icon = Icon("eye");
pub const EYE_OFF: Icon = Icon("eye_off");
pub const FILTER: Icon = Icon("filter");
pub const PIN: Icon = Icon("pin");
pub const SUN: Icon = Icon("sun");
pub const MOON: Icon = Icon("moon");
pub const MAXIMIZE: Icon = Icon("maximize");
pub const COPY_CHECK: Icon = Icon("copy_check");
pub const SLIDERS: Icon = Icon("sliders");
pub const RESET: Icon = Icon("reset");

// Chrome-only icons.
pub const ASSISTANT: Icon = Icon("assistant");
pub const CHAT: Icon = Icon("chat");
pub const LIBRARY: Icon = Icon("library");
pub const MAP: Icon = Icon("map");
pub const CASES: Icon = Icon("cases");
pub const SEND: Icon = Icon("send");
pub const BRUSH: Icon = Icon("brush");
pub const ARROW_UP: Icon = Icon("arrow_up");
pub const MINUS: Icon = Icon("minus");
pub const MENU: Icon = Icon("menu");
pub const DOT: Icon = Icon("dot");
pub const MORE: Icon = Icon("more");
pub const VEHICLE: Icon = Icon("vehicle");
pub const PHYS_ACOUSTICS: Icon = Icon("phys_acoustics");
pub const PHYS_CHEMISTRY: Icon = Icon("phys_chemistry");
pub const PHYS_ELECTRIC: Icon = Icon("phys_electric");
pub const PHYS_FLUIDS: Icon = Icon("phys_fluids");
pub const PHYS_CFD: Icon = Icon("phys_cfd");
pub const PHYS_MAGNETIC: Icon = Icon("phys_magnetic");
pub const PHYS_MECHANICS: Icon = Icon("phys_mechanics");
pub const PHYS_THERMAL: Icon = Icon("phys_thermal");

// Workflow, CAD, and tool icons.
pub const SKETCH: Icon = Icon("x_sketch");
pub const EXTRUDE: Icon = Icon("x_extrude");
pub const REVOLVE: Icon = Icon("x_revolve");
pub const HOLE: Icon = Icon("x_hole");
pub const FILLET: Icon = Icon("x_fillet");
pub const CHAMFER: Icon = Icon("x_chamfer");
pub const SHELL: Icon = Icon("x_shell");
pub const PATTERN: Icon = Icon("x_pattern");
pub const MESH: Icon = Icon("x_mesh");
pub const MEASURE: Icon = Icon("x_measure");
pub const ASSEMBLY: Icon = Icon("x_assembly");
pub const SPLIT: Icon = Icon("x_split");
pub const PARAM: Icon = Icon("x_param");
pub const WIRE: Icon = Icon("x_wire");
pub const TIDY: Icon = Icon("x_tidy");
pub const COMPUTE: Icon = Icon("x_compute");
pub const GAMEPAD: Icon = Icon("x_gamepad");
pub const RECORD: Icon = Icon("x_record");
pub const VIDEO: Icon = Icon("x_video");
pub const CAMERA: Icon = Icon("x_camera");
pub const REPORT: Icon = Icon("x_report");

/// Every icon of this module (icon gallery and tests).
pub const ALL: &[Icon] = &[
    HOME,
    SAVE,
    PLUS,
    CLOSE,
    WIN_MIN,
    WIN_MAX,
    WIN_RESTORE,
    PLAY,
    PAUSE,
    STOP,
    SETTINGS,
    SLIDERS,
    WARNING,
    ERROR,
    CHECK,
    INFO,
    HELP,
    TRASH,
    FOLDER_OPEN,
    IMPORT,
    EXPORT,
    BOOK,
    CHART,
    COPY,
    COPY_CHECK,
    RELOAD,
    RESET,
    UNDO,
    REDO,
    SEARCH,
    CHEVRON_UP,
    CHEVRON_DOWN,
    CHEVRON_LEFT,
    CHEVRON_RIGHT,
    POP_OUT,
    CUBE,
    GEOM,
    EDIT,
    LINK,
    BUSY,
    FIT,
    EYE,
    EYE_OFF,
    FILTER,
    PIN,
    SUN,
    MOON,
    MAXIMIZE,
    ASSISTANT,
    CHAT,
    LIBRARY,
    MAP,
    CASES,
    SEND,
    BRUSH,
    ARROW_UP,
    MINUS,
    MENU,
    DOT,
    MORE,
    VEHICLE,
    Icon("component"),
    PHYS_ACOUSTICS,
    PHYS_CHEMISTRY,
    PHYS_ELECTRIC,
    PHYS_CFD,
    PHYS_FLUIDS,
    PHYS_MAGNETIC,
    PHYS_MECHANICS,
    PHYS_THERMAL,
    SKETCH,
    EXTRUDE,
    REVOLVE,
    HOLE,
    FILLET,
    CHAMFER,
    SHELL,
    PATTERN,
    MESH,
    MEASURE,
    ASSEMBLY,
    SPLIT,
    PARAM,
    WIRE,
    TIDY,
    COMPUTE,
    GAMEPAD,
    RECORD,
    VIDEO,
    CAMERA,
    REPORT,
];

/// Draws icon `name` if this module owns it.
pub fn draw(name: &str, p: &mut Pen) -> bool {
    match name {
        "home" => {
            p.poly(&[[3.0, 11.0], [12.0, 3.5], [21.0, 11.0]]);
            p.poly(&[[5.5, 9.0], [5.5, 20.0], [18.5, 20.0], [18.5, 9.0]]);
            p.poly(&[[10.0, 20.0], [10.0, 14.5], [14.0, 14.5], [14.0, 20.0]]);
        }
        "save" => {
            p.poly(&[
                [4.0, 6.0],
                [4.0, 18.0],
                [6.0, 20.0],
                [18.0, 20.0],
                [20.0, 18.0],
                [20.0, 8.0],
                [16.0, 4.0],
                [6.0, 4.0],
                [4.0, 6.0],
            ]);
            p.poly(&[[8.0, 4.0], [8.0, 8.5], [15.0, 8.5], [15.0, 4.0]]);
            p.rect(7.5, 13.0, 16.5, 20.0, 1.0);
        }
        "plus" => {
            p.line([12.0, 5.0], [12.0, 19.0]);
            p.line([5.0, 12.0], [19.0, 12.0]);
        }
        "close" => {
            p.line([6.0, 6.0], [18.0, 18.0]);
            p.line([18.0, 6.0], [6.0, 18.0]);
        }
        "win_min" => p.thin(|p| p.line([6.0, 12.0], [18.0, 12.0])),
        "win_max" => p.thin(|p| p.rect(6.5, 6.5, 17.5, 17.5, 0.5)),
        "win_restore" => p.thin(|p| {
            p.rect(5.5, 8.5, 15.5, 18.5, 0.5);
            p.poly(&[[8.5, 8.5], [8.5, 5.5], [18.5, 5.5], [18.5, 15.5], [15.5, 15.5]]);
        }),
        "play" => {
            let t = [[8.0, 5.0], [19.0, 12.0], [8.0, 19.0]];
            p.closed(&t);
            p.fill(&t);
        }
        "pause" => {
            p.fill_rect(7.0, 5.5, 10.5, 18.5, 1.0);
            p.fill_rect(13.5, 5.5, 17.0, 18.5, 1.0);
        }
        "stop" => p.fill_rect(6.0, 6.0, 18.0, 18.0, 2.0),
        // settings = sliders (the gear is phys_mechanics)
        "settings" | "sliders" => {
            p.line([4.0, 6.0], [7.0, 6.0]);
            p.line([11.0, 6.0], [20.0, 6.0]);
            p.circle([9.0, 6.0], 2.0);
            p.line([4.0, 12.0], [12.5, 12.0]);
            p.line([16.5, 12.0], [20.0, 12.0]);
            p.circle([14.5, 12.0], 2.0);
            p.line([4.0, 18.0], [6.0, 18.0]);
            p.line([10.0, 18.0], [20.0, 18.0]);
            p.circle([8.0, 18.0], 2.0);
        }
        "warning" => {
            p.closed(&[[12.0, 3.5], [21.5, 20.0], [2.5, 20.0]]);
            p.line([12.0, 9.5], [12.0, 14.0]);
            p.dot([12.0, 16.8], 1.0);
        }
        "error" => {
            p.circle([12.0, 12.0], 9.0);
            p.line([8.5, 8.5], [15.5, 15.5]);
            p.line([15.5, 8.5], [8.5, 15.5]);
        }
        "check" => p.poly(&[[5.0, 12.5], [10.0, 17.5], [19.0, 7.0]]),
        "info" => {
            p.circle([12.0, 12.0], 9.0);
            p.dot([12.0, 7.8], 1.1);
            p.line([12.0, 11.0], [12.0, 16.5]);
        }
        "help" => {
            p.circle([12.0, 12.0], 9.0);
            p.arc([12.0, 10.0], 2.6, 180.0, 405.0);
            p.line([12.0, 12.6], [12.0, 13.8]);
            p.dot([12.0, 16.5], 1.0);
        }
        "trash" => {
            p.line([4.0, 6.5], [20.0, 6.5]);
            p.poly(&[[9.0, 6.5], [9.0, 4.0], [15.0, 4.0], [15.0, 6.5]]);
            p.poly(&[[6.0, 6.5], [7.0, 20.0], [17.0, 20.0], [18.0, 6.5]]);
            p.thin(|p| {
                p.line([10.0, 10.0], [10.0, 16.5]);
                p.line([14.0, 10.0], [14.0, 16.5]);
            });
        }
        "folder_open" => {
            p.poly(&[[3.0, 19.0], [3.0, 5.5], [9.0, 5.5], [11.5, 8.0], [18.0, 8.0], [18.0, 10.0]]);
            p.poly(&[[3.0, 19.0], [6.0, 10.0], [21.5, 10.0], [18.5, 19.0], [3.0, 19.0]]);
        }
        "import" => {
            p.poly(&[[4.0, 15.0], [4.0, 20.0], [20.0, 20.0], [20.0, 15.0]]);
            p.arrow([12.0, 3.5], [12.0, 15.0], 4.5);
        }
        "export" => {
            p.poly(&[[4.0, 15.0], [4.0, 20.0], [20.0, 20.0], [20.0, 15.0]]);
            p.arrow([12.0, 15.0], [12.0, 3.5], 4.5);
        }
        "book" => {
            p.rect(5.0, 3.5, 19.0, 20.5, 1.5);
            p.line([9.0, 3.5], [9.0, 20.5]);
            p.thin(|p| {
                p.line([12.0, 8.0], [16.0, 8.0]);
                p.line([12.0, 11.5], [16.0, 11.5]);
            });
        }
        "chart" => {
            p.poly(&[[4.0, 4.0], [4.0, 20.0], [20.5, 20.0]]);
            p.poly(&[[8.0, 15.5], [12.0, 10.5], [15.0, 13.5], [20.0, 6.5]]);
        }
        "copy" => {
            p.rect(9.0, 9.0, 20.0, 20.0, 2.5);
            p.poly(&[
                [9.0, 15.0],
                [6.0, 15.0],
                [4.0, 13.0],
                [4.0, 6.0],
                [6.0, 4.0],
                [13.0, 4.0],
                [15.0, 6.0],
                [15.0, 9.0],
            ]);
        }
        "copy_check" => {
            p.rect(8.5, 8.5, 20.0, 20.0, 2.0);
            p.poly(&[
                [8.5, 15.0],
                [6.0, 15.0],
                [4.0, 13.0],
                [4.0, 6.0],
                [6.0, 4.0],
                [13.0, 4.0],
                [15.0, 6.0],
                [15.0, 8.5],
            ]);
            p.poly(&[[11.3, 14.5], [13.4, 16.6], [17.3, 12.2]]);
        }
        "reload" => {
            p.arc([12.0, 12.0], 8.0, -50.0, 250.0);
            p.head([9.3, 4.5], 340.0, 4.2);
        }
        "reset" => {
            p.arc([12.0, 12.0], 8.0, -70.0, 230.0);
            p.head([14.7, 4.5], 200.0, 4.2);
        }
        "undo" => {
            p.line([5.0, 9.5], [14.0, 9.5]);
            p.arc([14.0, 15.0], 5.5, -90.0, 90.0);
            p.line([14.0, 20.5], [9.0, 20.5]);
            p.head([4.5, 9.5], 180.0, 4.5);
        }
        "redo" => {
            p.line([19.0, 9.5], [10.0, 9.5]);
            p.arc([10.0, 15.0], 5.5, 90.0, 270.0);
            p.line([10.0, 20.5], [15.0, 20.5]);
            p.head([19.5, 9.5], 0.0, 4.5);
        }
        "search" => {
            p.circle([10.5, 10.5], 6.5);
            p.line([15.5, 15.5], [20.5, 20.5]);
        }
        "chevron_up" => p.poly(&[[6.0, 15.0], [12.0, 9.0], [18.0, 15.0]]),
        "chevron_down" => p.poly(&[[6.0, 9.0], [12.0, 15.0], [18.0, 9.0]]),
        "chevron_left" => p.poly(&[[15.0, 6.0], [9.0, 12.0], [15.0, 18.0]]),
        "chevron_right" => p.poly(&[[9.0, 6.0], [15.0, 12.0], [9.0, 18.0]]),
        "pop_out" => {
            p.poly(&[
                [10.5, 5.0],
                [6.0, 5.0],
                [5.0, 6.0],
                [5.0, 18.0],
                [6.0, 19.0],
                [18.0, 19.0],
                [19.0, 18.0],
                [19.0, 13.5],
            ]);
            p.line([11.0, 13.0], [20.0, 4.0]);
            p.poly(&[[14.5, 4.0], [20.0, 4.0], [20.0, 9.5]]);
        }
        "cube" => {
            p.closed(&[[12.0, 3.0], [20.0, 7.5], [20.0, 16.5], [12.0, 21.0], [4.0, 16.5], [4.0, 7.5]]);
            p.poly(&[[4.0, 7.5], [12.0, 12.0], [20.0, 7.5]]);
            p.line([12.0, 12.0], [12.0, 21.0]);
        }
        "geom" => {
            // Isometric prism with highlighted top vertex/edges
            draw("cube", p);
            p.dot([12.0, 12.0], 1.4);
        }
        "edit" => {
            p.closed(&[[15.5, 4.5], [19.5, 8.5], [9.0, 19.0], [4.5, 19.5], [5.0, 15.0]]);
            p.line([13.0, 7.0], [17.0, 11.0]);
        }
        "link" => {
            p.line([9.5, 14.5], [14.5, 9.5]);
            // lower left and upper right half links
            p.arc([8.0, 16.0], 3.5, 45.0, 225.0);
            p.line([10.47, 18.47], [12.6, 16.35]);
            p.line([5.53, 13.53], [7.65, 11.4]);
            p.arc([16.0, 8.0], 3.5, 225.0, 405.0);
            p.line([13.53, 5.53], [11.4, 7.65]);
            p.line([18.47, 10.47], [16.35, 12.6]);
        }
        "busy" => {
            p.line([6.5, 3.5], [17.5, 3.5]);
            p.line([6.5, 20.5], [17.5, 20.5]);
            p.poly(&[[7.5, 3.5], [7.5, 7.0], [12.0, 12.0], [7.5, 17.0], [7.5, 20.5]]);
            p.poly(&[[16.5, 3.5], [16.5, 7.0], [12.0, 12.0], [16.5, 17.0], [16.5, 20.5]]);
        }
        "fit" => {
            p.poly(&[[4.0, 9.0], [4.0, 4.0], [9.0, 4.0]]);
            p.poly(&[[15.0, 4.0], [20.0, 4.0], [20.0, 9.0]]);
            p.poly(&[[20.0, 15.0], [20.0, 20.0], [15.0, 20.0]]);
            p.poly(&[[9.0, 20.0], [4.0, 20.0], [4.0, 15.0]]);
            p.rect(9.5, 9.5, 14.5, 14.5, 0.5);
        }
        "eye" => {
            p.bezier([2.5, 12.0], [6.5, 4.5], [17.5, 4.5], [21.5, 12.0]);
            p.bezier([2.5, 12.0], [6.5, 19.5], [17.5, 19.5], [21.5, 12.0]);
            p.circle([12.0, 12.0], 2.8);
        }
        "eye_off" => {
            draw("eye", p);
            p.line([4.0, 4.0], [20.0, 20.0]);
        }
        "filter" => {
            p.closed(&[[3.5, 4.5], [20.5, 4.5], [14.0, 12.5], [14.0, 19.5], [10.0, 17.5], [10.0, 12.5]]);
        }
        "pin" => {
            p.line([8.0, 4.0], [16.0, 4.0]);
            p.poly(&[[9.5, 4.0], [9.5, 10.0], [6.0, 13.5], [18.0, 13.5], [14.5, 10.0], [14.5, 4.0]]);
            p.line([12.0, 13.5], [12.0, 20.5]);
        }
        "sun" => {
            p.circle([12.0, 12.0], 4.0);
            for k in 0..8 {
                let t = (k as f32 * 45.0).to_radians();
                p.line([12.0 + 7.0 * t.cos(), 12.0 + 7.0 * t.sin()], [12.0 + 9.5 * t.cos(), 12.0 + 9.5 * t.sin()]);
            }
        }
        "moon" => {
            p.arc([12.0, 12.0], 8.0, 15.0, 255.0);
            p.arc([16.24, 7.76], 7.21, 61.1, 208.9);
        }
        "maximize" => {
            p.poly(&[[14.0, 4.0], [20.0, 4.0], [20.0, 10.0]]);
            p.line([20.0, 4.0], [13.5, 10.5]);
            p.poly(&[[10.0, 20.0], [4.0, 20.0], [4.0, 14.0]]);
            p.line([4.0, 20.0], [10.5, 13.5]);
        }
        "assistant" => {
            p.rect(4.0, 8.0, 20.0, 20.0, 3.0);
            p.line([12.0, 8.0], [12.0, 4.5]);
            p.dot([12.0, 3.8], 1.1);
            p.dot([9.0, 13.5], 1.2);
            p.dot([15.0, 13.5], 1.2);
            p.line([9.5, 17.0], [14.5, 17.0]);
        }
        "chat" => {
            p.closed(&[
                [6.0, 4.5],
                [18.0, 4.5],
                [20.0, 6.5],
                [20.0, 14.5],
                [18.0, 16.5],
                [10.5, 16.5],
                [6.0, 20.5],
                [6.0, 16.5],
                [4.0, 14.5],
                [4.0, 6.5],
            ]);
            p.thin(|p| {
                p.line([8.0, 9.0], [16.0, 9.0]);
                p.line([8.0, 12.0], [13.0, 12.0]);
            });
        }
        "library" => {
            p.rect(3.5, 5.0, 8.5, 20.0, 1.0);
            p.rect(10.0, 5.0, 15.0, 20.0, 1.0);
            p.closed(&[[16.5, 6.5], [19.5, 5.5], [22.0, 18.5], [18.5, 19.5]]);
        }
        "map" => {
            p.closed(&[
                [3.0, 6.0],
                [9.0, 4.0],
                [15.0, 6.0],
                [21.0, 4.0],
                [21.0, 18.0],
                [15.0, 20.0],
                [9.0, 18.0],
                [3.0, 20.0],
            ]);
            p.line([9.0, 4.0], [9.0, 18.0]);
            p.line([15.0, 6.0], [15.0, 20.0]);
        }
        "cases" => {
            p.rect(3.5, 4.5, 20.5, 19.5, 2.0);
            p.line([3.5, 9.5], [20.5, 9.5]);
            p.line([3.5, 14.5], [20.5, 14.5]);
            p.line([9.5, 4.5], [9.5, 19.5]);
        }
        "send" => {
            p.closed(&[[3.0, 11.0], [21.0, 3.0], [14.0, 21.0], [11.0, 13.5]]);
            p.line([11.0, 13.5], [21.0, 3.0]);
        }
        "brush" => {
            p.line([20.0, 4.0], [11.5, 12.5]);
            p.closed(&[[10.0, 11.5], [13.0, 14.5], [10.5, 18.0], [5.0, 19.5], [6.0, 14.5]]);
        }
        "arrow_up" => p.arrow([12.0, 19.0], [12.0, 5.0], 5.0),
        "minus" => p.line([5.0, 12.0], [19.0, 12.0]),
        "menu" => {
            for y in [6.5, 12.0, 17.5] {
                p.line([4.5, y], [19.5, y]);
            }
        }
        "dot" => p.dot([12.0, 12.0], 5.0),
        "more" => {
            for x in [5.0, 12.0, 19.0] {
                p.dot([x, 12.0], 1.8);
            }
        }
        "vehicle" => return super::comp_mech::draw("car", p),
        "phys_acoustics" => {
            p.closed(&[[3.5, 9.5], [7.5, 9.5], [12.5, 5.0], [12.5, 19.0], [7.5, 14.5], [3.5, 14.5]]);
            p.arc([12.5, 12.0], 4.5, -48.0, 48.0);
            p.arc([12.5, 12.0], 8.5, -48.0, 48.0);
        }
        "phys_chemistry" => {
            p.poly(&[
                [9.5, 3.5],
                [9.5, 10.0],
                [4.5, 18.5],
                [5.5, 20.5],
                [18.5, 20.5],
                [19.5, 18.5],
                [14.5, 10.0],
                [14.5, 3.5],
            ]);
            p.line([8.0, 3.5], [16.0, 3.5]);
            p.thin(|p| p.line([7.5, 15.0], [16.5, 15.0]));
        }
        "phys_electric" => {
            p.closed(&[[13.5, 3.0], [6.0, 13.5], [11.5, 13.5], [10.5, 21.0], [18.0, 10.0], [12.5, 10.0]]);
        }
        "phys_cfd" => {
            // streamlines around a cylinder
            p.circle([13.0, 12.0], 3.2);
            p.bezier([2.5, 12.0], [7.0, 12.0], [8.0, 6.5], [13.0, 6.5]);
            p.bezier([13.0, 6.5], [18.0, 6.5], [19.0, 12.0], [21.5, 12.0]);
            p.bezier([2.5, 12.0], [7.0, 12.0], [8.0, 17.5], [13.0, 17.5]);
            p.bezier([13.0, 17.5], [18.0, 17.5], [19.0, 12.0], [21.5, 12.0]);
            p.line([2.5, 3.5], [21.5, 3.5]);
            p.line([2.5, 20.5], [21.5, 20.5]);
        }
        "phys_fluids" => {
            p.bezier([12.0, 3.0], [13.0, 8.0], [18.5, 10.5], [18.5, 15.0]);
            p.arc([12.0, 15.0], 6.5, 0.0, 180.0);
            p.bezier([5.5, 15.0], [5.5, 10.5], [11.0, 8.0], [12.0, 3.0]);
        }
        "phys_magnetic" => {
            p.arc([12.0, 11.5], 6.5, 180.0, 360.0);
            p.line([5.5, 11.5], [5.5, 19.5]);
            p.line([18.5, 11.5], [18.5, 19.5]);
            p.line([9.5, 11.5], [9.5, 19.5]);
            p.line([14.5, 11.5], [14.5, 19.5]);
            p.arc([12.0, 11.5], 2.5, 180.0, 360.0);
            p.line([5.5, 19.5], [9.5, 19.5]);
            p.line([14.5, 19.5], [18.5, 19.5]);
            p.thin(|p| {
                p.line([5.5, 16.0], [9.5, 16.0]);
                p.line([14.5, 16.0], [18.5, 16.0]);
            });
        }
        "phys_mechanics" => {
            let mut v = vec![];
            for i in 0..8 {
                let a = i as f32 * 45.0;
                for (da, r) in [(-14.0, 6.8), (-8.0, 9.2), (8.0, 9.2), (14.0, 6.8)] {
                    let t = (a + da).to_radians();
                    v.push([12.0 + r * t.cos(), 12.0 + r * t.sin()]);
                }
            }
            p.closed(&v);
            p.circle([12.0, 12.0], 2.8);
        }
        "phys_thermal" => {
            super::comp_mech::draw("thermometer_bc", p);
            p.line([17.5, 6.0], [19.5, 6.0]);
            p.line([17.5, 9.5], [19.5, 9.5]);
        }
        // generic component (fallback of an unmapped component kind)
        "component" => {
            p.rect(4.5, 6.0, 19.5, 18.0, 2.5);
            p.line([2.0, 12.0], [4.5, 12.0]);
            p.line([19.5, 12.0], [22.0, 12.0]);
        }
        // CAD & workflow icons (24 x 24 grid)
        "x_sketch" => {
            p.closed(&[[5.0, 18.0], [8.0, 6.0], [19.0, 9.0], [16.0, 19.0]]);
            for q in [[5.0, 18.0], [8.0, 6.0], [19.0, 9.0], [16.0, 19.0]] {
                p.dot(q, 1.5);
            }
        }
        "x_extrude" => {
            p.closed(&[[4.0, 14.0], [12.0, 10.0], [20.0, 14.0], [12.0, 18.0]]);
            p.poly(&[[4.0, 14.0], [4.0, 17.0], [12.0, 21.0], [20.0, 17.0], [20.0, 14.0]]);
            p.line([12.0, 10.0], [12.0, 2.5]);
            p.poly(&[[9.0, 5.5], [12.0, 2.5], [15.0, 5.5]]);
        }
        "x_revolve" => {
            p.closed(&[[12.0, 8.0], [19.0, 11.0], [19.0, 17.0], [12.0, 14.0]]);
            p.line([12.0, 3.0], [12.0, 21.0]);
            p.bezier([8.0, 8.0], [2.5, 10.0], [2.5, 15.0], [8.0, 17.0]);
            p.poly(&[[5.0, 17.5], [8.0, 17.0], [6.5, 14.2]]);
        }
        "x_hole" => {
            p.closed(&[[3.0, 12.0], [12.0, 7.0], [21.0, 12.0], [12.0, 17.0]]);
            p.ellipse([12.0, 12.0], 3.6, 2.0);
            p.poly(&[[3.0, 12.0], [3.0, 15.0], [12.0, 20.0], [21.0, 15.0], [21.0, 12.0]]);
        }
        "x_fillet" => {
            let mut v = vec![[4.0, 20.0], [4.0, 11.0]];
            for i in 1..=8 {
                let a = (180.0 + 90.0 * i as f32 / 8.0).to_radians();
                v.push([11.0 + 7.0 * a.cos(), 11.0 + 7.0 * a.sin()]);
            }
            v.extend_from_slice(&[[20.0, 4.0], [20.0, 20.0]]);
            p.closed(&v);
            p.thin(|p| {
                p.line([9.0, 20.0], [9.0, 14.0]);
                p.arc([14.0, 14.0], 5.0, 180.0, 270.0);
                p.line([14.0, 9.0], [20.0, 9.0]);
            });
        }
        "x_chamfer" => {
            p.closed(&[[4.0, 20.0], [4.0, 11.0], [11.0, 4.0], [20.0, 4.0], [20.0, 20.0]]);
            p.thin(|p| p.poly(&[[9.0, 20.0], [9.0, 13.5], [13.5, 9.0], [20.0, 9.0]]));
        }
        "x_shell" => {
            p.rect(4.0, 5.0, 20.0, 19.0, 0.0);
            p.poly(&[[8.0, 5.0], [8.0, 15.0], [16.0, 15.0], [16.0, 5.0]]);
        }
        "x_pattern" => {
            p.rect(4.0, 4.0, 9.0, 9.0, 0.5);
            p.rect(15.0, 4.0, 20.0, 9.0, 0.5);
            p.rect(4.0, 15.0, 9.0, 20.0, 0.5);
            p.rect(15.0, 15.0, 20.0, 20.0, 0.5);
        }
        "x_mesh" => {
            p.closed(&[[3.0, 18.0], [10.0, 4.0], [21.0, 8.0], [18.0, 20.0]]);
            p.thin(|p| {
                p.poly(&[[3.0, 18.0], [14.0, 12.0], [21.0, 8.0]]);
                p.poly(&[[10.0, 4.0], [14.0, 12.0], [18.0, 20.0]]);
            });
        }
        "x_measure" => {
            p.closed(&[[3.0, 16.0], [16.0, 3.0], [21.0, 8.0], [8.0, 21.0]]);
            p.thin(|p| {
                p.line([7.0, 12.0], [9.0, 14.0]);
                p.line([10.0, 9.0], [13.0, 12.0]);
                p.line([13.0, 6.0], [15.0, 8.0]);
            });
        }
        "x_assembly" => {
            p.closed(&[[12.0, 3.0], [17.0, 5.8], [17.0, 11.0], [12.0, 13.8], [7.0, 11.0], [7.0, 5.8]]);
            p.line([3.0, 14.0], [7.0, 12.0]);
            p.line([21.0, 14.0], [17.0, 12.0]);
            p.poly(&[[3.0, 14.0], [3.0, 18.0], [8.0, 21.0], [12.0, 18.5], [16.0, 21.0], [21.0, 18.0], [21.0, 14.0]]);
        }
        "x_split" => {
            p.rect(3.0, 4.0, 12.0, 20.0, 0.5);
            p.poly(&[[12.0, 4.0], [21.0, 4.0], [21.0, 20.0], [12.0, 20.0]]);
        }
        "x_param" => {
            p.bezier([5.0, 20.0], [8.0, 20.0], [8.0, 4.0], [12.0, 4.0]);
            p.line([5.0, 10.0], [12.0, 10.0]);
            p.line([14.0, 11.0], [20.0, 19.0]);
            p.line([20.0, 11.0], [14.0, 19.0]);
        }
        "x_wire" => {
            p.rect(2.5, 9.0, 8.0, 15.0, 0.5);
            p.rect(16.0, 4.0, 21.5, 10.0, 0.5);
            p.poly(&[[8.0, 12.0], [12.0, 12.0], [12.0, 7.0], [16.0, 7.0]]);
        }
        "x_tidy" => {
            p.rect(3.0, 4.0, 9.0, 9.0, 0.5);
            p.rect(15.0, 4.0, 21.0, 9.0, 0.5);
            p.rect(9.0, 15.0, 15.0, 20.0, 0.5);
            p.poly(&[[6.0, 9.0], [6.0, 12.0], [18.0, 12.0], [18.0, 9.0]]);
            p.line([12.0, 12.0], [12.0, 15.0]);
        }
        "x_compute" => {
            p.rect(6.0, 6.0, 18.0, 18.0, 1.0);
            for a in [9.0, 15.0] {
                p.line([a, 2.5], [a, 6.0]);
                p.line([a, 18.0], [a, 21.5]);
                p.line([2.5, a], [6.0, a]);
                p.line([18.0, a], [21.5, a]);
            }
        }
        "x_gamepad" => {
            p.closed(&[
                [7.0, 7.0],
                [17.0, 7.0],
                [20.5, 11.0],
                [20.5, 16.5],
                [18.5, 18.0],
                [15.0, 15.0],
                [9.0, 15.0],
                [5.5, 18.0],
                [3.5, 16.5],
                [3.5, 11.0],
            ]);
            p.line([8.0, 9.5], [8.0, 12.5]);
            p.line([6.5, 11.0], [9.5, 11.0]);
            p.dot([15.0, 10.0], 1.1);
            p.dot([17.0, 12.0], 1.1);
        }
        "x_record" => {
            p.circle([12.0, 12.0], 8.5);
            p.dot([12.0, 12.0], 4.0);
        }
        "x_video" => {
            p.rect(3.0, 6.0, 15.0, 18.0, 1.5);
            p.poly(&[[15.0, 11.0], [21.0, 7.0], [21.0, 17.0], [15.0, 13.0]]);
        }
        "x_camera" => {
            p.closed(&[[3.0, 7.0], [8.0, 7.0], [10.0, 4.0], [14.0, 4.0], [16.0, 7.0], [21.0, 7.0], [21.0, 19.0], [3.0, 19.0]]);
            p.circle([12.0, 13.0], 3.5);
        }
        "x_report" => {
            p.closed(&[[5.0, 3.0], [15.0, 3.0], [19.0, 7.0], [19.0, 21.0], [5.0, 21.0]]);
            p.line([8.0, 17.0], [8.0, 14.0]);
            p.line([11.5, 17.0], [11.5, 11.0]);
            p.line([15.0, 17.0], [15.0, 13.0]);
        }
        _ => return false,
    }
    true
}
