//! Unified Vertex Block Descent (VBD / AVBD) solver crate (`omp-vbd`) built on
//! CubeCL `0.11.4` (`wgpu` Metal/Vulkan/DX12 and `cuda`) and multi-core CPU (`rayon`).
//!
//! References:
//! - A. H. Chen, Z. Liu, Y. Yang, C. Yuksel, "Vertex Block Descent," ACM Trans. Graph. 43(4),
//!   SIGGRAPH 2024.
//! - B. Smith, F. de Goes, T. Kim, "Stable Neo-Hookean Flesh Simulation," ACM Trans. Graph.
//!   37(2), 2018.
//! - A. Van Gelder, "Approximate Simulation of Elastic Membranes by Triangulated Spring Meshes,"
//!   J. Graphics Tools 3(2), 21–41, 1998.
//! - E. Grinspun, A. N. Hirani, M. Desbrun, P. Schröder, "Discrete Shells," ACM SIGGRAPH /
//!   Eurographics Symposium on Computer Animation (SCA), 2003.
//! - M. Li, Z. Ferguson, T. Schneider, T. Langlois, D. Zorin, D. Panozzo, C. Jiang, D. M. Kaufman,
//!   "Incremental Potential Contact: Intersection- and Inversion-Free, Large-Deformation
//!   Dynamics," ACM Trans. Graph. 39(4), 2020.

pub mod coloring;
pub mod constraints;
pub mod cpu;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod protocol;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Shared CLI entry point used by both the standalone `omp-vbd` executable and the unified
/// multi-call `omp-gpu` helper (`omp-gpu vbd ...`).
#[cfg(feature = "gpu")]
pub fn run_cli(args: &[String]) -> std::process::ExitCode {
    use std::io::ErrorKind;
    use std::process::ExitCode;

    crate::gpu::init_cubecl_cache();

    if args.is_empty() {
        return match crate::protocol::run_stdio_loop() {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) if e.kind() == ErrorKind::BrokenPipe => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("omp-vbd: protocol I/O error: {e}");
                ExitCode::FAILURE
            }
        };
    }

    let mut require_device = false;
    let mut mode: Option<&str> = None;
    for arg in args {
        match arg.as_str() {
            "--info" => mode = Some("info"),
            "--selftest" => mode = Some("selftest"),
            "--require-device" => require_device = true,
            "--version" | "-V" => {
                println!("omp-vbd {VERSION}");
                return ExitCode::SUCCESS;
            }
            "--help" | "-h" => {
                println!(
                    "omp-vbd {VERSION}\nUsage:\n  omp-vbd [--info] [--selftest [--require-device]] [--version]\n\nWithout flags, reads JSON-line co-simulation commands (hello, devices, init, step, state, get_positions, quit) from stdin."
                );
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("omp-vbd: unknown option `{other}` (use --help)");
                return ExitCode::from(2);
            }
        }
    }

    match mode {
        Some("info") => {
            let runtimes = crate::gpu::available_runtimes();
            match crate::gpu::enumerate_devices() {
                Ok(devs) => {
                    println!("omp-vbd {VERSION} (runtimes: [{}])", runtimes.join(", "));
                    if devs.is_empty() {
                        println!("  No CubeCL GPU/compute devices detected (CPU Rayon always available).");
                    } else {
                        for d in devs {
                            println!(
                                "  [{}] {} | runtime={} backend={} gpu={} discrete={} vram={} MB",
                                d.id,
                                d.name,
                                d.runtime.as_str(),
                                d.backend.as_str(),
                                d.is_gpu,
                                d.is_discrete,
                                d.memory_mb
                            );
                        }
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("omp-vbd --info failed: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Some("selftest") => match crate::gpu::run_selftest(require_device) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("omp-vbd --selftest failed: {e}");
                ExitCode::FAILURE
            }
        },
        _ => {
            eprintln!("omp-vbd: --require-device must be paired with --selftest");
            ExitCode::from(2)
        }
    }
}
