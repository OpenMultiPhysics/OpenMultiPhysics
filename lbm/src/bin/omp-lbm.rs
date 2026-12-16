//! `omp-lbm` standalone Lattice Boltzmann engine executable (`lbm/PROTOCOL.md`).

fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    lbm::run_cli(&args)
}
