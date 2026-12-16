//! `omp-mpm` standalone CubeCL MLS-MPM solver executable (`mpm/PROTOCOL.md`).

fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    mpm::run_cli(&args)
}
