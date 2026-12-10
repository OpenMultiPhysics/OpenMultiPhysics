//! `omp-vbd` — standalone GPU/CPU Unified Vertex Block Descent solver helper for OpenMultiPhysics.

use std::process;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        if let Err(e) = vbd::protocol::run_stdio_loop() {
            eprintln!("omp-vbd: protocol I/O error: {e}");
            process::exit(1);
        }
        return;
    }

    let mut require_device = false;
    let mut mode: Option<&str> = None;
    for arg in &args {
        match arg.as_str() {
            "--info" => mode = Some("info"),
            "--selftest" => mode = Some("selftest"),
            "--require-device" => require_device = true,
            "--version" | "-V" => {
                println!("omp-vbd {}", vbd::VERSION);
                return;
            }
            "--help" | "-h" => {
                println!(
                    "omp-vbd {}\nUsage:\n  omp-vbd [--info] [--selftest [--require-device]] [--version]\n\nWithout flags, reads JSON-line co-simulation commands (hello, devices, init, step, state, get_positions, quit) from stdin.",
                    vbd::VERSION
                );
                return;
            }
            other => {
                eprintln!("omp-vbd: unknown option `{other}` (use --help)");
                process::exit(2);
            }
        }
    }

    match mode {
        Some("info") => {
            let runtimes = vbd::gpu::available_runtimes();
            match vbd::gpu::enumerate_devices() {
                Ok(devs) => {
                    println!(
                        "omp-vbd {} (runtimes: [{}])",
                        vbd::VERSION,
                        runtimes.join(", ")
                    );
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
                }
                Err(e) => {
                    eprintln!("omp-vbd --info failed: {e}");
                    process::exit(1);
                }
            }
        }
        Some("selftest") => {
            if let Err(e) = vbd::gpu::run_selftest(require_device) {
                eprintln!("omp-vbd --selftest failed: {e}");
                process::exit(1);
            }
        }
        _ => {
            eprintln!("omp-vbd: --require-device must be paired with --selftest");
            process::exit(2);
        }
    }
}
