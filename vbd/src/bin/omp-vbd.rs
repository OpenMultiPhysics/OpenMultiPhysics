//! `omp-vbd` — standalone GPU/CPU Unified Vertex Block Descent solver helper for OpenMultiPhysics.

fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    vbd::run_cli(&args)
}
