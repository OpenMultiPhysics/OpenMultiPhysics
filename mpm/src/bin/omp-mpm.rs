//! `omp-mpm` standalone CubeCL MLS-MPM solver executable (`mpm/PROTOCOL.md`).

use std::io::ErrorKind;
use std::process::ExitCode;

fn print_usage() {
    println!(
        "omp-mpm {} (OpenMultiPhysics MLS-MPM Continuum & Granular Engine)\n\
         \n\
         USAGE:\n\
         \tomp-mpm [OPTIONS]\n\
         \n\
         Without options, runs the JSON-line stdin/stdout co-simulation loop \
         (commands: hello, init, step, particles, get_particles, quit).\n\
         \n\
         OPTIONS:\n\
         \t--info              Print active CubeCL compute runtimes and devices\n\
         \t--selftest          Run 3D Drucker-Prager sand slump check on CPU and GPU(s)\n\
         \t--require-device    With --selftest, fail if no GPU compute device is found\n\
         \t--version           Print version information and exit\n\
         \t-h, --help          Print this help message and exit",
        mpm::VERSION
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut info = false;
    let mut selftest = false;
    let mut require_device = false;

    for arg in &args {
        match arg.as_str() {
            "--info" => info = true,
            "--selftest" => selftest = true,
            "--require-device" => require_device = true,
            "--version" | "-V" => {
                println!("omp-mpm {}", mpm::VERSION);
                return ExitCode::SUCCESS;
            }
            "--help" | "-h" => {
                print_usage();
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("omp-mpm: unknown option '{other}'");
                print_usage();
                return ExitCode::from(2);
            }
        }
    }

    if require_device && !selftest {
        eprintln!("omp-mpm: --require-device must be paired with --selftest");
        return ExitCode::from(2);
    }

    if info {
        return match mpm::selftest::print_info() {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("omp-mpm --info failed: {err}");
                ExitCode::FAILURE
            }
        };
    }

    if selftest {
        return match mpm::selftest::run_selftest(require_device) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("omp-mpm --selftest failed: {err}");
                ExitCode::FAILURE
            }
        };
    }

    match mpm::protocol::run_stdio_loop() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) if err.kind() == ErrorKind::BrokenPipe => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("omp-mpm I/O error: {err}");
            ExitCode::FAILURE
        }
    }
}
