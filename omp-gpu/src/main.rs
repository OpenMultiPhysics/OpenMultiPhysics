//! `omp-gpu` — unified multi-call GPU solver helper for OpenMultiPhysics.
//!
//! Combines `lbm` (`omp-lbm`), `mpm` (`omp-mpm`), and `vbd` (`omp-vbd`) into a single executable so
//! the CubeCL / wgpu / cudarc runtime is linked once instead of three times.
//!
//! Dispatch order:
//! 1. `OMP_GPU_MODE` environment variable (`lbm` | `mpm` | `vbd` or `omp-lbm` | `omp-mpm` | `omp-vbd`)
//! 2. `argv[0]` file stem (`omp-lbm` | `omp-mpm` | `omp-vbd`, e.g. via symlink or hardlink)
//! 3. First CLI argument subcommand (`lbm` | `mpm` | `vbd`), forwarding remaining arguments
//! 4. Unified options (`--info`, `--selftest [--require-device]`, `--version`, `--help`)

use std::path::Path;
use std::process::ExitCode;

const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SolverMode {
    Lbm,
    Mpm,
    Vbd,
}

impl SolverMode {
    fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "lbm" | "omp-lbm" => Some(Self::Lbm),
            "mpm" | "omp-mpm" => Some(Self::Mpm),
            "vbd" | "omp-vbd" => Some(Self::Vbd),
            _ => None,
        }
    }

    fn parse_argv0(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "omp-lbm" => Some(Self::Lbm),
            "omp-mpm" => Some(Self::Mpm),
            "omp-vbd" => Some(Self::Vbd),
            _ => None,
        }
    }

    fn dispatch(self, args: &[String]) -> ExitCode {
        match self {
            Self::Lbm => lbm::run_cli(args),
            Self::Mpm => mpm::run_cli(args),
            Self::Vbd => vbd::run_cli(args),
        }
    }
}

fn print_usage() {
    println!(
        "omp-gpu {VERSION} (OpenMultiPhysics Unified GPU Solver Helper)\n\
         \n\
         USAGE:\n\
         \tomp-gpu <lbm|mpm|vbd> [SOLVER OPTIONS]\n\
         \tomp-gpu [OPTIONS]\n\
         \n\
         DISPATCH:\n\
         \t1. OMP_GPU_MODE=<lbm|mpm|vbd>   Select solver via environment variable\n\
         \t2. argv[0] = omp-{{lbm,mpm,vbd}}  Multi-call symlink / alias dispatch\n\
         \t3. Subcommand <lbm|mpm|vbd>      Forward remaining arguments to the solver\n\
         \n\
         SOLVERS:\n\
         \tlbm                 Lattice Boltzmann CFD engine (v{})\n\
         \tmpm                 MLS-MPM continuum & granular engine (v{})\n\
         \tvbd                 Unified Vertex Block Descent deformable engine (v{})\n\
         \n\
         OPTIONS:\n\
         \t--info              Report all three solver versions, runtimes, and compute devices\n\
         \t--selftest          Run LBM, MPM, and VBD self-tests sequentially\n\
         \t--require-device    With --selftest, fail if no GPU compute device is found\n\
         \t-V, --version       Print version information and exit\n\
         \t-h, --help          Print this help message and exit",
        lbm::VERSION,
        mpm::VERSION,
        vbd::VERSION
    );
}

fn run_info() -> bool {
    println!("omp-gpu {VERSION} (lbm {}, mpm {}, vbd {})", lbm::VERSION, mpm::VERSION, vbd::VERSION);

    let mut failed = false;

    // 1. LBM runtimes & devices
    let lbm_runtimes = lbm::gpu::runtime::available_runtimes();
    match lbm::gpu::devices::enumerate_devices() {
        Ok(devs) => {
            println!("omp-lbm v{}: runtimes=[{}], devices={}", lbm::VERSION, lbm_runtimes.join(","), devs.len());
            for d in &devs {
                println!(
                    "  device[{}]: name={:?} runtime={} backend={} mem={}MB cu={} is_gpu={} discrete={} fp16={}",
                    d.id,
                    d.name,
                    d.runtime,
                    d.backend,
                    d.memory_mb,
                    d.compute_units,
                    d.is_gpu as u8,
                    d.is_discrete as u8,
                    d.capabilities.shader_f16
                );
            }
        }
        Err(err) => {
            eprintln!("omp-gpu --info (lbm) failed: {err}");
            failed = true;
        }
    }

    // 2. MPM runtimes & devices
    if let Err(err) = mpm::selftest::print_info() {
        eprintln!("omp-gpu --info (mpm) failed: {err}");
        failed = true;
    }

    // 3. VBD runtimes & devices
    let vbd_runtimes = vbd::gpu::available_runtimes();
    match vbd::gpu::enumerate_devices() {
        Ok(devs) => {
            println!("omp-vbd v{}: runtimes=[{}], devices={}", vbd::VERSION, vbd_runtimes.join(","), devs.len());
            for d in &devs {
                println!(
                    "  device[{}]: name={:?} runtime={} backend={} mem={}MB is_gpu={} discrete={}",
                    d.id,
                    d.name,
                    d.runtime.as_str(),
                    d.backend.as_str(),
                    d.memory_mb,
                    d.is_gpu as u8,
                    d.is_discrete as u8
                );
            }
        }
        Err(err) => {
            eprintln!("omp-gpu --info (vbd) failed: {err}");
            failed = true;
        }
    }

    !failed
}

fn run_all_selftests(require_device: bool) -> ExitCode {
    let mut any_failed = false;

    println!("=== omp-gpu --selftest [1/3: lbm] ===");
    if let Err(err) = lbm::kernels::selftest::run_selftest(require_device) {
        eprintln!("omp-gpu --selftest [lbm] FAILED: {err}");
        any_failed = true;
    } else {
        println!("omp-gpu --selftest [lbm] OK");
    }

    println!("=== omp-gpu --selftest [2/3: mpm] ===");
    if let Err(err) = mpm::selftest::run_selftest(require_device) {
        eprintln!("omp-gpu --selftest [mpm] FAILED: {err}");
        any_failed = true;
    } else {
        println!("omp-gpu --selftest [mpm] OK");
    }

    println!("=== omp-gpu --selftest [3/3: vbd] ===");
    if let Err(err) = vbd::gpu::run_selftest(require_device) {
        eprintln!("omp-gpu --selftest [vbd] FAILED: {err}");
        any_failed = true;
    } else {
        println!("omp-gpu --selftest [vbd] OK");
    }

    if any_failed { ExitCode::FAILURE } else { ExitCode::SUCCESS }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();

    // 1. Explicit environment variable dispatch
    if let Ok(raw) = std::env::var("OMP_GPU_MODE") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return match SolverMode::parse(trimmed) {
                Some(mode) => mode.dispatch(&args),
                None => {
                    eprintln!("omp-gpu: invalid OMP_GPU_MODE '{trimmed}' (expected lbm, mpm, or vbd)");
                    ExitCode::from(2)
                }
            };
        }
    }

    // 2. Multi-call argv[0] stem dispatch (omp-lbm / omp-mpm / omp-vbd symlink or alias)
    if let Some(arg0) = std::env::args_os().next()
        && let Some(stem) = Path::new(&arg0).file_stem().and_then(|s| s.to_str())
        && let Some(mode) = SolverMode::parse_argv0(stem)
    {
        return mode.dispatch(&args);
    }

    // 3. Subcommand dispatch (`omp-gpu lbm ...`, `omp-gpu mpm ...`, `omp-gpu vbd ...`)
    if let Some(first) = args.first()
        && let Some(mode) = match first.as_str() {
            "lbm" => Some(SolverMode::Lbm),
            "mpm" => Some(SolverMode::Mpm),
            "vbd" => Some(SolverMode::Vbd),
            _ => None,
        }
    {
        return mode.dispatch(&args[1..]);
    }

    // 4. Unified omp-gpu CLI options
    if args.is_empty() {
        print_usage();
        return ExitCode::from(2);
    }

    let mut info = false;
    let mut selftest = false;
    let mut require_device = false;

    for arg in &args {
        match arg.as_str() {
            "--info" => info = true,
            "--selftest" => selftest = true,
            "--require-device" => require_device = true,
            "--version" | "-V" => {
                println!("omp-gpu {VERSION} (lbm {}, mpm {}, vbd {})", lbm::VERSION, mpm::VERSION, vbd::VERSION);
                return ExitCode::SUCCESS;
            }
            "--help" | "-h" => {
                print_usage();
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("omp-gpu: unknown subcommand or option '{other}'");
                print_usage();
                return ExitCode::from(2);
            }
        }
    }

    if require_device && !selftest {
        eprintln!("omp-gpu: --require-device must be paired with --selftest");
        return ExitCode::from(2);
    }

    if info {
        let ok = run_info();
        if !ok {
            return ExitCode::FAILURE;
        }
        if !selftest {
            return ExitCode::SUCCESS;
        }
    }

    if selftest {
        return run_all_selftests(require_device);
    }

    print_usage();
    ExitCode::from(2)
}
