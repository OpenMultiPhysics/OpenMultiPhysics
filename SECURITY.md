# Security Policy

## Supported Versions

Security fixes are backported to the current minor release series on `master`. Older minor versions are not maintained.

| Version | Supported |
|---|---|
| `0.6.x` (current) | Yes |
| `< 0.6.0` | No |

## Reporting a Vulnerability

Please do **not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately through GitHub's Private Vulnerability Reporting:

* **Private advisory:** <https://github.com/OpenMultiPhysics/OpenMultiPhysics/security/advisories/new>

When reporting, please include:

1. A clear description of the vulnerability and its potential impact.
2. Affected component(s) or binary (`omp`, `omp-cli`, `omp-mcp`, `omp-server`, `omp-stream`, `omp-worker`, `omp-fmu`, `pyomp`, `omp-web`, `omp-core`, `omp-render`, or a native helper/submodule).
3. Minimal reproduction steps, model JSON / input file, or proof of concept.
4. Any suggested remediation or workaround, if known.

### Response & Coordinated Disclosure

* **Acknowledgment:** Maintainers aim to acknowledge private reports within 5 business days.
* **Assessment & fix:** After reproducing and confirming impact, maintainers will prepare a fix in a private advisory branch and coordinate a disclosure timeline with the reporter.
* **Credit:** Reporters will be credited in the advisory and release notes unless they prefer to remain anonymous.

## Security Model & Scope Notes

When evaluating potential security issues, note the intended trust boundaries of OpenMultiPhysics:

* **WebAssembly user code (`omp-core/src/usercode/`):** `.wasm` and `.wat` plugins run inside the pure-Rust `wasmi` interpreter with no host imports (no filesystem, network, clock, or environment access), bounded linear memory (16 MiB), and per-call instruction fuel limits. Escaping this sandbox or bypassing memory/fuel limits is in scope.
* **Native user-code plugins & FMUs (`OMP_ALLOW_NATIVE_USERCODE=1`, `ctl_fmu`):** Native shared libraries (`.so`, `.dylib`, `.dll`) and external `.fmu` binaries execute with the privileges of the host process by design. Only load native plugins and FMUs from trusted sources.
* **Single-user `omp-server` and `omp-web`:** `omp-server` is a single-user local web front end with one optional bearer token, no accounts or multi-tenant isolation, and plain HTTP transport. Exposing `omp-server` beyond loopback requires a user-supplied TLS proxy or SSH tunnel (see [`web/README.md`](web/README.md)).
* **Untrusted model / CAD / mesh / DAQ files:** Memory-safety bugs, crashes, or arbitrary file writes triggered by opening untrusted `.omp.json`, `.ompr`, STEP/IGES/STL/OBJ/USD, `.fmu`, or DAQ files are in scope.
* **Third-party dependencies & submodules:** Vulnerabilities in upstream submodules (`chrono/`, `cantera/`, `solidcraft/`) or bundled libraries (listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)) should also be reported so maintainers can coordinate upstream fixes and update pinned commits.
