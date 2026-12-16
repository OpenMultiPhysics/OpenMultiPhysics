//! Zero-dependency GUI-subsystem launcher shim for OpenMultiPhysics on Windows.
//!
//! Packaged in portable Windows archives as `omp.exe` (~150 KB, `windows_subsystem = "windows"`,
//! with `assets/omp.ico` embedded). Spawns the sibling single-core `omp-cli.exe` with
//! `OMP_MULTICALL=gui` and `CREATE_NO_WINDOW` so double-clicking `omp.exe` opens the desktop GUI
//! without flashing a console window and without shipping a second ~450 MB copy of the solver core.

#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

use std::path::PathBuf;
use std::process::{Command, ExitCode};

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

fn main() -> ExitCode {
    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("omp: cannot locate current executable: {e}");
            return ExitCode::from(1);
        }
    };
    let target_name = if cfg!(windows) { "omp-cli.exe" } else { "omp-cli" };
    let target: PathBuf = exe.with_file_name(target_name);
    let mut cmd = Command::new(&target);
    cmd.env("OMP_MULTICALL", "gui");
    cmd.args(std::env::args_os().skip(1));
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    match cmd.status() {
        Ok(status) => match status.code() {
            Some(c) => ExitCode::from((c & 0xff) as u8),
            None => ExitCode::from(1),
        },
        Err(e) => {
            eprintln!("omp: failed to launch {}: {e}", target.display());
            ExitCode::from(1)
        }
    }
}
