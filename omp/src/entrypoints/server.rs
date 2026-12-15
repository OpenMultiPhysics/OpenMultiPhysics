//! `omp-server`: single-user local web front end (REST API under `/api/v1` plus the static browser front end of
//! `web/`). One bearer token, no accounts, roles or multi-tenant isolation. API: `crate::cloud::portal`.
//! Options: `omp-server --help`.

pub fn main() {
    crate::platform::init(); // first: bundled libraries on the search path (Windows)
    wbm::sparse::init_runtime(); // before MKL loads: Intel OpenMP busy-wait
    crate::platform::preload();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--version") {
        println!("omp-server {}", crate::VERSION);
        return;
    }
    std::process::exit(crate::cloud::portal::run_cli(&args));
}
