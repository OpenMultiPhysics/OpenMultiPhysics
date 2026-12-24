//! `omp-mcp`: MCP server (stdio, JSON-RPC 2.0) for AI assistants (Claude Desktop / Code, Antigravity, Cursor, …).
//!
//! Uses the running OpenMultiPhysics app when there is one (edits its open model live) and an
//! in-memory model otherwise. Options: `--headless` (never connect to the app), `--connect PORT`,
//! `--print-config` (config snippets for MCP clients), `--help`. See `omp/README.md`.

use crate::mcp::{bridge::Auto, server, setup};
use std::sync::Arc;

pub fn main() {
    crate::platform::init(); // first: bundled libraries on the search path (Windows)
    wbm::sparse::init_runtime(); // before MKL loads: Intel OpenMP busy-wait
    crate::platform::preload();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!(
            "omp-mcp: OpenMultiPhysics MCP server (stdio)\n\n  --headless        never connect to the running app; work on an in-memory model\n  --compact         expose core tools with compact schemas + omp_help/omp_call (fits <16 KB eager MCP budgets)\n  --connect PORT    connect to the app's MCP endpoint on this port (default: found automatically)\n  --schema-envelope list the reserved arguments `session` and `background` in the tool schemas (hidden by default)\n  --print-config    print setup instructions for MCP clients\n  --version\n\nEnvironment: OMP_MCP_PORT, OMP_MCP_TOKEN, OMP_MCP_COMPACT, OMP_CONFIG_DIR"
        );
        return;
    }
    if args.iter().any(|a| a == "--version") {
        println!("omp-mcp {}", crate::VERSION);
        return;
    }
    if args.iter().any(|a| a == "--print-config") {
        print!("{}", setup::plain(&setup::mcp_command()));
        return;
    }
    let headless = args.iter().any(|a| a == "--headless");
    crate::mcp::tools::set_schema_envelope(args.iter().any(|a| a == "--schema-envelope"));
    let compact = args.iter().any(|a| a == "--compact")
        || std::env::var("OMP_MCP_COMPACT").ok().is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let explicit = args.iter().position(|a| a == "--connect").and_then(|i| args.get(i + 1)).map(|v| {
        // accept PORT or HOST:PORT (the app only listens on loopback)
        let port = v.rsplit(':').next().and_then(|p| p.parse::<u16>().ok()).unwrap_or_else(|| {
            eprintln!("omp-mcp: --connect expects a port (or 127.0.0.1:PORT)");
            std::process::exit(2);
        });
        (port, None)
    });
    let backend = Arc::new(Auto::new(headless, explicit));
    // started for the app's built-in assistant: end with the app, even when the agent between them outlives it
    #[cfg(unix)]
    if let Some(app) = std::env::var("OMP_APP_PID").ok().and_then(|v| v.parse::<libc::pid_t>().ok()).filter(|p| *p > 1)
    {
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(std::time::Duration::from_secs(2));
                let gone = unsafe { libc::kill(app, 0) } != 0
                    && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH);
                if gone {
                    eprintln!("omp-mcp: the app (pid {app}) has ended; exiting");
                    std::process::exit(0);
                }
            }
        });
    }
    eprintln!(
        "omp-mcp {}: serving MCP on stdio ({})",
        crate::VERSION,
        if headless { "headless" } else { "the running app when available" }
    );
    let stdin = std::io::stdin();
    if let Err(e) = server::serve_with_compact(backend, stdin.lock(), std::io::stdout(), compact) {
        eprintln!("omp-mcp: {e}");
        std::process::exit(1);
    }
}
