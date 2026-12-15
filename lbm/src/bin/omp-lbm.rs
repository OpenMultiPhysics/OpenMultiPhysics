//! `omp-lbm` standalone Lattice Boltzmann engine executable (`lbm/PROTOCOL.md`).

use std::io::ErrorKind;
use std::process::ExitCode;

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
        lbm::VERSION
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut selftest = false;
    let mut require_device = false;
    let mut default_fp16s = false;

    for arg in &args {
        match arg.as_str() {
            "--fp16s" => default_fp16s = true,
            "--selftest" => selftest = true,
            "--require-device" => require_device = true,
            "--version" | "-V" => {
                println!("omp-lbm {}", lbm::VERSION);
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
        return match lbm::kernels::selftest::run_selftest(require_device) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("omp-lbm --selftest failed: {err}");
                ExitCode::FAILURE
            }
        };
    }

    let opts = lbm::protocol::ProtocolOpts { default_fp16s };
    match lbm::protocol::run_stdio_loop_with_opts(opts) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) if err.kind() == ErrorKind::BrokenPipe => ExitCode::SUCCESS,
        Err(err) if err.kind() == ErrorKind::InvalidData => ExitCode::from(2),
        Err(err) => {
            eprintln!("omp-lbm I/O error: {err}");
            ExitCode::FAILURE
        }
    }
}
