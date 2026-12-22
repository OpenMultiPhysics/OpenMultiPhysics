//! `omp-cli` help and listing forms that scripts and coding agents read: the top-level help is one line per command,
//! the full text of a command is under `help <command>` and `<command> --help`, and `list` has two machine-readable
//! forms (`--ids`: one example id per line; `--json`: an array of objects) that honor the same filters as the table.
//!
//! Checks: the top-level help stays short (under 10 kB; the per-command texts add up to more than that) and still
//! names every command the old help named; `help render` holds render options that the top level no longer prints;
//! `help` of an unknown command exits 2; the ids of `list --ids --dim 0D` are exactly the ids of
//! `list --json --dim 0D`, every JSON entry has the six documented keys and a dim that includes 0D, and the unfiltered id list is a
//! strict superset; the two forms together are refused with exit code 2; `info` names the compiled linear-algebra
//! backend, and `info --require-mkl` exits 8 exactly when that backend is not MKL; `omp-cli mcp | server | worker |
//! stream --help` print the help of the service tool without a separate executable.

use crate::cli_support::*;
use serde_json::Value as Json;

#[test]
fn top_level_help_is_short_and_command_help_holds_the_details() {
    let dir = scratch("cli-help");
    let d = dir.as_path();

    let top = cli(d, &["--help"]);
    top.succeeds(&["usage: omp-cli <command>", "help <command>"]);
    assert!(top.stdout.len() < 10_000, "top-level help is {} bytes", top.stdout.len());
    for cmd in ["list", "info", "check", "run", "render", "export", "diff", "scorecard", "rom", "pcb", "topopt", "stream"] {
        assert!(
            top.stdout.lines().any(|l| l.trim_start().split_whitespace().next() == Some(cmd)),
            "top-level help should have a line for {cmd:?}\n{}",
            top.stdout
        );
    }
    assert!(!top.stdout.contains("--camera-path"), "render options belong to `help render`\n{}", top.stdout);

    let render = cli(d, &["help", "render"]);
    render.succeeds(&["--camera-path", "--spp", "--preset"]);
    let render_flag = cli(d, &["render", "--help"]);
    render_flag.succeeds(&["--camera-path"]);

    let unknown = cli(d, &["help", "frobnicate"]);
    assert_eq!(unknown.code, 2, "{}{}", unknown.stdout, unknown.stderr);
}

/// The service tools are reachable as subcommands of `omp-cli` even when no `omp-mcp` / `omp-server` /
/// `omp-worker` / `omp-stream` executable is installed next to it (a build tree has only `omp-cli`): each prints
/// its own help, which names the tool.
#[test]
fn service_tools_run_as_subcommands() {
    let dir = scratch("cli-service-tools");
    let d = dir.as_path();
    for (tool, needle) in [("mcp", "omp-mcp"), ("server", "omp-server"), ("worker", "omp-worker"), ("stream", "omp-stream")] {
        let out = cli(d, &[tool, "--help"]);
        assert_eq!(out.code, 0, "omp-cli {tool} --help\nstdout: {}\nstderr: {}", out.stdout, out.stderr);
        assert!(
            out.stdout.contains(needle) || out.stderr.contains(needle),
            "omp-cli {tool} --help should print the help of {needle}\nstdout: {}\nstderr: {}",
            out.stdout,
            out.stderr
        );
    }
}

#[test]
fn list_ids_and_json_agree_and_honor_filters() {
    let dir = scratch("cli-list");
    let d = dir.as_path();

    let ids = cli(d, &["list", "--ids", "--dim", "0D"]);
    ids.succeeds(&[]);
    let id_lines: Vec<&str> = ids.stdout.lines().collect();
    assert!(id_lines.len() > 10, "0D examples expected, got {}", id_lines.len());
    for l in &id_lines {
        assert!(
            !l.is_empty() && l.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'),
            "an id line holds only the id: {l:?}"
        );
    }

    let js = cli(d, &["list", "--json", "--dim", "0D"]);
    js.succeeds(&[]);
    let arr: Vec<Json> = serde_json::from_str(&js.stdout).expect("list --json prints one JSON array");
    assert_eq!(arr.len(), id_lines.len(), "--json and --ids list the same examples");
    for (e, id) in arr.iter().zip(&id_lines) {
        for key in ["id", "dim", "topic", "title", "physics", "complexity"] {
            assert!(e.get(key).is_some(), "entry lacks {key:?}: {e}");
        }
        assert_eq!(e["id"].as_str(), Some(*id));
        // the dimension filter also keeps mixed-dimension examples ("0D+3D")
        assert!(e["dim"].as_str().is_some_and(|dim| dim.split('+').any(|p| p == "0D")), "dim of {e}");
    }

    let all = cli(d, &["list", "--ids"]);
    all.succeeds(&[]);
    let all_ids: std::collections::HashSet<&str> = all.stdout.lines().collect();
    assert!(all_ids.len() > id_lines.len(), "the unfiltered list is longer than the 0D list");
    assert!(id_lines.iter().all(|i| all_ids.contains(i)), "every 0D id is in the unfiltered list");

    let both = cli(d, &["list", "--ids", "--json"]);
    assert_eq!(both.code, 2, "{}{}", both.stdout, both.stderr);
}

#[test]
fn info_names_the_linear_algebra_backend_and_require_mkl_follows_it() {
    let dir = scratch("cli-info-backend");
    let d = dir.as_path();

    let info = cli(d, &["info"]);
    info.succeeds(&["omp-sparse-accel", "compiled"]);
    let line = info.stdout.lines().find(|l| l.contains("omp-sparse-accel")).unwrap();
    let has_mkl = line.contains("compiled mkl");
    assert!(
        has_mkl || line.contains("compiled accelerate") || line.contains("compiled faer"),
        "backend id expected in {line:?}"
    );

    let req = cli(d, &["info", "--require-mkl"]);
    if has_mkl {
        assert_eq!(req.code, 0, "{}{}", req.stdout, req.stderr);
    } else {
        req.fails(8, &["--require-mkl"]);
    }
}
