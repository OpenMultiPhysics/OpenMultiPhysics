//! `pcb_report`: the physics review of one board in one call, for the command line (`omp-cli pcb`). It loads a board file
//! (or the built-in reference board), builds the design intent, evaluates the board at the chosen fidelity and prints the
//! severity-ranked review, or the board summary, evaluation and review as JSON.
//!
//! The MCP tools `import_pcb` and `review_pcb` do the same in two calls on a board kept in a session (`review_pcb`
//! replies with the same review text); this operation keeps no session and starts from an empty evaluation cache, so a
//! run is independent of earlier calls.

use super::args::{b_arg, f_arg, s_arg, str_list};
use super::ctx::Access;
use super::effect::Effect;
use super::registry::{CliAlias, CliMeta, Needs, OpEntry, RunCtl};
use super::target::pretty_line;
use serde_json::{Value as Json, json};
use std::path::Path;

fn load_board(target: Option<&str>) -> Result<crate::pcb::board::BoardModel, String> {
    match target {
        None | Some("sample_mixed_signal") | Some("mixed_signal") | Some("default") => {
            Ok(crate::pcb::board::BoardModel::sample_4layer_mixed_signal())
        }
        Some(p) => {
            let path = Path::new(p);
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
            if ext == "xml" || ext == "cvg" {
                crate::pcb::ipc2581::read_ipc2581_file(path)
            } else {
                crate::pcb::kicad::read_kicad_pcb_file(path)
            }
        }
    }
}

pub fn pcb_report(_acc: &dyn Access, a: &Json, ctl: &RunCtl) -> Result<String, String> {
    let fidelity = crate::pcb::Fidelity::parse(s_arg(a, "fidelity").unwrap_or("L1"))?;
    let board = load_board(s_arg(a, "target"))?;
    let board_type_s = s_arg(a, "board_type").unwrap_or("mixed_signal");
    let board_type = match board_type_s.trim().to_ascii_lowercase().as_str() {
        "general" | "mixed_signal" | "power" | "rf" | "high_speed" => crate::pcb::intent::BoardType::parse(board_type_s),
        other => {
            return Err(format!(
                "unknown --board-type '{other}'; expected general, mixed_signal, power, rf, or high_speed"
            ));
        }
    };
    let intent = match s_arg(a, "intent") {
        Some(ip) => {
            let txt = std::fs::read_to_string(ip).map_err(|e| format!("failed to read DesignIntent '{ip}': {e}"))?;
            crate::pcb::intent::DesignIntent::from_json(&txt)?
        }
        None => crate::pcb::intent::DesignIntent::from_board_defaults(&board, board_type),
    };
    let wall_budget_s = f_arg(a, "wall_budget_s")?.unwrap_or(30.0);
    if !wall_budget_s.is_finite() || wall_budget_s < 0.0 {
        return Err(format!("--wall-budget must be finite and non-negative (got '{wall_budget_s}')"));
    }
    let opts = crate::pcb::EvalOptions {
        fidelity,
        nets: str_list(a, "nets", ',')?.unwrap_or_default(),
        rails: str_list(a, "rails", ',')?.unwrap_or_default(),
        wall_budget_s,
    };
    if ctl.cancelled() {
        return Err("cancelled".into());
    }
    let mut cache = crate::pcb::PcbCache::new();
    let eval = crate::pcb::evaluate_pcb(&board, &intent, &opts, &mut cache)?;
    let review = crate::pcb::review::build_review_report(&eval, &intent);
    if b_arg(a, "json")?.unwrap_or(false) {
        return pretty_line(&json!({
            "board": {
                "name": board.name,
                "source_format": board.source_format,
                "board_hash": board.board_hash(),
                "layers": board.stackup.layers.len(),
                "nets": board.nets.len(),
                "footprints": board.footprints.len(),
                "tracks": board.tracks.len(),
                "vias": board.vias.len(),
                "zones": board.zones.len(),
            },
            "eval": eval,
            "review": review,
        }));
    }
    let mut s = format!(
        "Board: {} (format: {}, hash: {}, layers: {}, nets: {}, footprints: {}, tracks: {}, vias: {}, zones: {})\n\n",
        board.name,
        board.source_format,
        board.board_hash(),
        board.stackup.layers.len(),
        board.nets.len(),
        board.footprints.len(),
        board.tracks.len(),
        board.vias.len(),
        board.zones.len(),
    );
    s.push_str(&review.to_markdown());
    if !s.ends_with('\n') {
        s.push('\n');
    }
    Ok(s)
}

static CLI: CliMeta = CliMeta {
    aliases: &[CliAlias {
        command: "pcb",
        positionals: &["target"],
        flag_map: &[("--wall-budget", "wall_budget_s"), ("-o", "out")],
        fixed: &[],
        purpose: "PCB physics review (L0-L3) of a board file or the reference board",
    }],
    synopsis: "[<board.kicad_pcb|board.xml|board.cvg|sample_mixed_signal>] [--fidelity L0..L3] [--board-type T] [--nets a,b] [--json] [--out <file>]",
    examples: &["omp-cli pcb board.kicad_pcb --fidelity L2", "omp-cli pcb --json --out review.json"],
    status: None,
};

/// The operations of this module (command line only: the MCP tools are `import_pcb` and `review_pcb`).
pub fn entries() -> Vec<OpEntry> {
    vec![
        OpEntry::direct_ctl(
            "pcb_report",
            Effect::ReadOnly,
            "Physics review of a PCB layout in one call: loads a KiCad 7-9 (.kicad_pcb) or open XML IPC-2581 (.xml/.cvg) file, or the built-in reference board ('sample_mixed_signal', the default), builds the design intent (a DesignIntent JSON file or the checklist of the board type), evaluates it at fidelity L0-L3 and returns the severity-ranked review (the text of review_pcb, after a one-line board summary), or with 'json' the board summary, the evaluation and the review as JSON. No session is kept: every call starts from an empty evaluation cache.",
            crate::mcp_tool_args! {
                target: string => "board file (.kicad_pcb, .xml, .cvg) or 'sample_mixed_signal' (default)",
                fidelity: string => "L0 | L1 | L2 | L3 (default L1)",
                board_type: string => "general | mixed_signal | power | rf | high_speed (default mixed_signal)",
                intent: string => "path of a DesignIntent JSON file",
                nets: array(string) => "net names to evaluate (default: all)",
                rails: array(string) => "power rail names to evaluate (default: all)",
                wall_budget_s: number => "wall-time budget [s] (default 30)",
                review: boolean => "accepted for compatibility: the review is always produced",
                json: boolean => "write the board summary, evaluation and review as JSON (default false)",
            },
            pcb_report,
        )
        .with_cli(Needs::None, None, &CLI)
        .command_line_only(),
    ]
}
