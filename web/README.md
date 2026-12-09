# omp-web: single-user browser front end

An `egui` front end (eframe, WebGL2 through `glow`) that runs in the browser and talks to a local
`omp-server` over its REST API (`/api/v1`; the routes are in `omp/src/cloud/portal.rs`). The model author
exposes case parameters, and the page shows only those as the inputs of an app.

It is for one person. `omp-server` has a single bearer token and no accounts, roles or multi-tenant
isolation. A *session* is an open model held in memory (for example one per browser tab), not a user; every
client that has the token sees every session. The server speaks plain HTTP: reach it from another machine
through an SSH tunnel or a TLS proxy of your own.

The crate does **not** depend on `omp` (no Chrono, no C++). All physics runs on the server.

## What it does

* **Examples**: gallery of the server's example library, with search and topic filter; *Open* creates a session.
* **Open file**: uploads a model JSON (`POST /sessions {"model": ...}`).
* **Parameters**: the model's case parameters (one value per case; numbers and choices), edited in place and
  sent with `PATCH /sessions/{sid}/params` before the run.
* **Check and study**: `Check` lists the model errors and warnings (`GET /check`); the study's end time, step and
  output step are editable and sent with `PUT /study` before the run.
* **Map**: the model map drawn from `GET /map` (component boxes and connection wires; hover for kind).
* **Run**: queues a run, polls `/runs/{rid}` every 0.5 s and shows state, progress, log tail and errors.
* **Results**: channel list with filter, time-series plot (`egui_plot`, same as the desktop app), channel
  table (final / min / max) with metrics, raw data table, case selector, and a Curves tab for spectra and sweeps
  (`GET /cases/{case}/curves/{k}`).
* **Download**: CSV and JSON of the case (server-side export, full resolution) and the `.ompr` file.

Server URL and bearer token (`omp-server --token`) can be changed in the top bar. In the browser the
server URL defaults to the page origin, so no setting is needed when `omp-server` serves the bundle.

## Build

One-time setup:

```sh
rustup target add wasm32-unknown-unknown
```

### With trunk (recommended)

```sh
cargo install trunk
cd web
trunk build --release        # writes web/dist
trunk serve                  # dev server on :8081, proxies /api/ to http://127.0.0.1:8080
```

### With wasm-bindgen-cli

```sh
cargo install wasm-bindgen-cli --version <version of wasm-bindgen in Cargo.lock>
web/build.sh                 # writes web/dist (uses index.bindgen.html; wasm-opt is applied if installed)
```

### Serve

```sh
omp-server --bind 127.0.0.1:8080 --static-dir web/dist
```

then open <http://127.0.0.1:8080/>. `web/dist` is the server's default static directory.

### Native build

The same UI also compiles and runs as a desktop program, which is what CI checks and is handy for
development against a running server:

```sh
cargo build -p omp-web          # CI check
cargo run --release -p omp-web  # server URL defaults to http://127.0.0.1:8080
```

Natively, downloads are written to the working directory instead of the browser's download folder.

## Layout

* `src/main.rs`: native `main` (`eframe::run_native`) and wasm `main` (`WebRunner` on `<canvas id="omp_canvas">`).
* `src/net.rs`: HTTP (`fetch` in the browser, `ureq` natively), file picker (`rfd`), downloads.
* `src/api.rs`: typed parsing of the server's JSON; every assumption about the API shape lives here.
* `src/app.rs`: the UI.
* `index.html` (trunk), `index.bindgen.html` + `build.sh` (wasm-bindgen-cli), `Trunk.toml`.
