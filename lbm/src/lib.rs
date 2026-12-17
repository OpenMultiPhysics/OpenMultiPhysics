//! Lattice Boltzmann engine (`omp-lbm`) built on CubeCL `0.11.4`, an independent implementation
//! written from the published lattice Boltzmann literature listed below.
//!
//! References:
//! - T. Krüger et al., "The Lattice Boltzmann Method: Principles and Practice,"
//!   Springer, 2017.
//! - M. Lehmann et al., "Accuracy and performance of the lattice Boltzmann method
//!   with 64-bit, 32-bit, and customized 16-bit number formats,"
//!   Phys. Rev. E 106, 015308, 2022.
//! - M. Lehmann, "Esoteric Pull and Esoteric Push: Two Simple In-Place Streaming
//!   Schemes for the Lattice Boltzmann Method on GPUs," Computation 10(6), 92, 2022.

pub mod domain;
pub mod flags;
pub mod fp16s;
pub mod gpu;
pub mod host;
pub mod kernels;
pub mod lattice;
pub mod protocol;
pub mod shm;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_usage() {
    println!(
        "omp-lbm {} (OpenMultiPhysics Lattice Boltzmann Engine)\n\
         \n\
         USAGE:\n\
         \tomp-lbm [OPTIONS]\n\
         \n\
         Without options, runs the Protocol v3 binary-safe stdin/stdout command loop.\n\
         \n\
         OPTIONS:\n\
         \t--fp16s             Default INIT distribution storage to FP16S unless fp= is given\n\
         \t--selftest          Run GPU kernel self-tests on all enumerated devices\n\
         \t--require-device    With --selftest, fail if zero compute devices are found\n\
         \t--version           Print version information and exit\n\
         \t-h, --help          Print this help message and exit",
        VERSION
    );
}

/// Shared CLI entry point used by both the standalone `omp-lbm` executable and the unified
/// multi-call `omp-gpu` helper (`omp-gpu lbm ...`).
pub fn run_cli(args: &[String]) -> std::process::ExitCode {
    use std::io::ErrorKind;
    use std::process::ExitCode;

    crate::gpu::runtime::init_cubecl_cache();

    let mut selftest = false;
    let mut require_device = false;
    let mut default_fp16s = false;

    for arg in args {
        match arg.as_str() {
            "--fp16s" => default_fp16s = true,
            "--selftest" => selftest = true,
            "--require-device" => require_device = true,
            "--version" | "-V" => {
                println!("omp-lbm {VERSION}");
                return ExitCode::SUCCESS;
            }
            "--help" | "-h" => {
                print_usage();
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("omp-lbm: unknown option '{other}'");
                print_usage();
                return ExitCode::from(2);
            }
        }
    }

    if require_device && !selftest {
        eprintln!("omp-lbm: --require-device must be paired with --selftest");
        return ExitCode::from(2);
    }

    if selftest {
        return match crate::kernels::selftest::run_selftest(require_device) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("omp-lbm --selftest failed: {err}");
                ExitCode::FAILURE
            }
        };
    }

    let opts = crate::protocol::ProtocolOpts { default_fp16s };
    match crate::protocol::run_stdio_loop_with_opts(opts) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) if err.kind() == ErrorKind::BrokenPipe => ExitCode::SUCCESS,
        Err(err) if err.kind() == ErrorKind::InvalidData => ExitCode::from(2),
        Err(err) => {
            eprintln!("omp-lbm I/O error: {err}");
            ExitCode::FAILURE
        }
    }
}
