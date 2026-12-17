//! Error-path and multi-call forwarding tests for `omp-shim` and `omp-gui-shim`.
//!
//! Copies the compiled shim binaries into an isolated temporary directory so tests verify:
//! 1. **Missing-sibling error path:** launching either `omp-shim` or `omp-gui-shim` when no
//!    sibling `omp-cli` executable exists exits with code `1` and writes an actionable diagnostic
//!    naming the missing target path to stderr.
//! 2. **Multi-call stem dispatch, argument forwarding, and exit-code propagation (Unix):**
//!    placing an executable mock `omp-cli` sibling alongside renamed copies (`omp-mcp`,
//!    `OMP-Worker`, and `omp-gui-shim`) verifies `OMP_MULTICALL` is set to the lowercased stem
//!    (or `"gui"` for `omp-gui-shim`), CLI arguments are forwarded verbatim, and the child exit
//!    status is propagated accurately.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static DIR_SEQ: AtomicUsize = AtomicUsize::new(0);

fn fresh_temp_dir(tag: &str) -> PathBuf {
    let n = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("omp_shim_test_{}_{}_{n}", std::process::id(), tag));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn copy_bin(src: &str, dst: &Path) {
    fs::copy(src, dst).unwrap_or_else(|e| panic!("copy {src} -> {}: {e}", dst.display()));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(dst).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(dst, perms).unwrap();
    }
}

#[test]
fn missing_sibling_omp_cli_returns_error_code_and_diagnostic() {
    let ext = if cfg!(windows) { ".exe" } else { "" };

    // 1. Console multi-call shim (`omp-shim` copied as `omp-mcp`).
    let dir_cli = fresh_temp_dir("missing_cli");
    let shim_copy = dir_cli.join(format!("omp-mcp{ext}"));
    copy_bin(env!("CARGO_BIN_EXE_omp-shim"), &shim_copy);

    let out = Command::new(&shim_copy).arg("--version").output().expect("execute omp-shim copy");
    assert_eq!(out.status.code(), Some(1), "missing sibling omp-cli must exit with code 1");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("omp-shim: failed to launch") && stderr.contains("omp-cli"),
        "expected diagnostic naming missing omp-cli, got stderr: {stderr:?}"
    );
    let _ = fs::remove_dir_all(&dir_cli);

    // 2. GUI launcher shim (`omp-gui-shim` copied as `omp`).
    let dir_gui = fresh_temp_dir("missing_gui");
    let gui_copy = dir_gui.join(format!("omp{ext}"));
    copy_bin(env!("CARGO_BIN_EXE_omp-gui-shim"), &gui_copy);

    let out_gui = Command::new(&gui_copy).output().expect("execute omp-gui-shim copy");
    assert_eq!(out_gui.status.code(), Some(1), "missing sibling omp-cli for gui shim must exit 1");
    let stderr_gui = String::from_utf8_lossy(&out_gui.stderr);
    assert!(
        stderr_gui.contains("omp: failed to launch") && stderr_gui.contains("omp-cli"),
        "expected gui shim diagnostic naming missing omp-cli, got stderr: {stderr_gui:?}"
    );
    let _ = fs::remove_dir_all(&dir_gui);
}

#[cfg(unix)]
#[test]
fn shims_forward_multicall_env_arguments_and_exit_code() {
    use std::os::unix::fs::PermissionsExt;

    let dir = fresh_temp_dir("forward");
    let mock_cli = dir.join("omp-cli");
    fs::write(
        &mock_cli,
        "#!/bin/sh\nprintf 'MODE=%s ARGS=%s\\n' \"$OMP_MULTICALL\" \"$*\"\nexit 42\n",
    )
    .expect("write mock omp-cli");
    let mut perms = fs::metadata(&mock_cli).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&mock_cli, perms).unwrap();

    // 1. Standard lowercase stem (`omp-mcp` -> OMP_MULTICALL=omp-mcp).
    let mcp = dir.join("omp-mcp");
    copy_bin(env!("CARGO_BIN_EXE_omp-shim"), &mcp);
    let out_mcp = Command::new(&mcp).args(["--port", "8080"]).output().expect("run omp-mcp shim");
    assert_eq!(out_mcp.status.code(), Some(42), "child exit code must propagate");
    let stdout_mcp = String::from_utf8_lossy(&out_mcp.stdout);
    assert_eq!(stdout_mcp.trim(), "MODE=omp-mcp ARGS=--port 8080");

    // 2. Mixed-case stem folds to ASCII lowercase (`OMP-Worker` -> OMP_MULTICALL=omp-worker).
    let worker = dir.join("OMP-Worker");
    copy_bin(env!("CARGO_BIN_EXE_omp-shim"), &worker);
    let out_w = Command::new(&worker).args(["serve", "fast"]).output().expect("run OMP-Worker shim");
    assert_eq!(out_w.status.code(), Some(42), "child exit code must propagate");
    let stdout_w = String::from_utf8_lossy(&out_w.stdout);
    assert_eq!(stdout_w.trim(), "MODE=omp-worker ARGS=serve fast");

    // 3. GUI shim always sets OMP_MULTICALL=gui regardless of binary stem.
    let gui = dir.join("omp-desktop");
    copy_bin(env!("CARGO_BIN_EXE_omp-gui-shim"), &gui);
    let out_g = Command::new(&gui).arg("model.omp.json").output().expect("run omp-gui-shim");
    assert_eq!(out_g.status.code(), Some(42), "gui shim must propagate child exit code");
    let stdout_g = String::from_utf8_lossy(&out_g.stdout);
    assert_eq!(stdout_g.trim(), "MODE=gui ARGS=model.omp.json");

    let _ = fs::remove_dir_all(&dir);
}
