//! `omp-server`: single-user local web front end (REST API under `/api/v1` plus the static browser front end of
//! `web/`). One bearer token, no accounts, roles or multi-tenant isolation. API: `omp::cloud::portal`.
//! Options: `omp-server --help`.

fn main() {
    omp::platform::init(); // first: bundled libraries on the search path (Windows)
    wbm::sparse::init_runtime(); // before MKL loads: Intel OpenMP busy-wait
    omp::platform::preload();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--version") {
        println!("omp-server {}", omp::VERSION);
        return;
    }
    std::process::exit(omp::cloud::portal::run_cli(&args));
}
