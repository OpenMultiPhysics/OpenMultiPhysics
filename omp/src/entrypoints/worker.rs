//! `omp-worker`: stateless HTTP/JSON daemon that runs models for remote clients (study fan-out, `omp-server`).
//! Protocol: JSON over HTTP under `/v1` (health, model upload by SHA-256, jobs, results), documented in
//! `crate::cloud::worker`. Options: `omp-worker --help`.

pub fn main() {
    crate::platform::init(); // first: bundled libraries on the search path (Windows)
    wbm::sparse::init_runtime(); // before MKL loads: Intel OpenMP busy-wait
    crate::platform::preload();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{}", crate::cloud::worker::usage());
        return;
    }
    if args.iter().any(|a| a == "--version") {
        println!("omp-worker {}", crate::VERSION);
        return;
    }
    std::process::exit(crate::cloud::worker::run_cli(&args));
}
