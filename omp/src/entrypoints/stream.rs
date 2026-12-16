//! `omp-stream`: runs a Transient model in real time and streams its result channels; values received on the input
//! topics drive the live controls of the model (hardware-in-the-loop, dashboards, digital twin).
//!
//! `omp-stream <example id | number | model.json> [--case N] [--endpoint URI]... [--rate HZ] [--speed X]
//! [--format json|bin|cdr] [--prefix P] [--t-end S] [--max-wall S] [--per-channel] [--assimilate cfg.json] [--list]`
//!
//! Endpoints (several allowed, default `ws-listen://127.0.0.1:8765`): see `crate::stream::endpoint::USAGE`. The message
//! schema is in `crate::stream::codec` (JSON, a little-endian binary frame, ROS 2 CDR) and the topics are
//! `<prefix>/y` (outputs), `<prefix>/hello` (channel list), `<prefix>/u` (inputs), `<prefix>/meas` and `<prefix>/r`
//! (measurements and variances) and `<prefix>/ctl` (pause / resume / reset / stop). Stops at `--t-end`, `--max-wall`, a `stop` command from
//! a client, or Ctrl+C. With `--assimilate`, measurement frames on `<prefix>/meas` (and variances on `<prefix>/r`)
//! correct a Kalman / EnKF / ETKF / UKF estimate whose states (and ROM outputs) are appended to every data frame as
//! `est | <name>` channels; the configuration format is in `crate::assimilate::config`.

use crate::model::Project;
use crate::stream::endpoint;
use crate::stream::{Format, MultiTransport, StreamConfig, Topics, Transport};
use std::path::Path;
use std::sync::atomic::AtomicBool;
#[cfg(unix)]
use std::sync::atomic::Ordering;

static STOP: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn on_signal(_sig: libc::c_int) {
    STOP.store(true, Ordering::Relaxed);
}

fn install_signal_handlers() {
    #[cfg(unix)]
    unsafe {
        libc::signal(libc::SIGINT, on_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, on_signal as *const () as libc::sighandler_t);
    }
}

const USAGE: &str = "usage: omp-stream <example id | number | model.json> [--case N] [--endpoint URI]... [--rate HZ] [--speed X] \
[--format json|bin|cdr] [--prefix P] [--t-end S] [--max-wall S] [--per-channel] [--assimilate cfg.json] [--list]\n\
  --endpoint   where to stream (repeatable), default ws-listen://127.0.0.1:8765\n\
  --rate       frames per wall second (default 50)\n\
  --speed      simulated seconds per wall second (default 1 = real time, 0 = as fast as possible)\n\
  --format     json (default), bin (compact little-endian frames) or cdr (ROS 2 Float64MultiArray)\n\
  --prefix     topic prefix (default omp)\n\
  --t-end      stop at this simulation time [s] (default: the end of the study; 0 = never)\n\
  --max-wall   stop after this wall time [s]\n\
  --per-channel  also publish every channel on <prefix>/y/<channel>\n\
  --assimilate  filter configuration (JSON: filter kf|enkf|etkf|ukf, model linear or rom, measured channels, r, q, x0, p0);\n\
               measurements arrive on <prefix>/meas, estimates are published as 'est | <name>' channels\n\
  --list       print the inputs and outputs of the model and exit\n";

fn load(arg: &str) -> Result<(Project, String), String> {
    let from_file = |path: &Path| -> Result<Project, String> {
        let (mut p, ..) = crate::run::load_file_full(path)?;
        for m in crate::migrate::migrate(&mut p) {
            eprintln!("migrated: {m}");
        }
        Ok(p)
    };
    if Path::new(arg).is_file() {
        let name = Path::new(arg).file_stem().and_then(|s| s.to_str()).unwrap_or("model").to_string();
        return from_file(Path::new(arg)).map(|p| (p, name)).map_err(|e| format!("cannot load '{arg}': {e}"));
    }
    let demos = crate::demos::demos();
    if let Ok(i) = arg.parse::<usize>() {
        return demos.get(i).map(|d| ((d.build)(), d.id.to_string())).ok_or_else(|| format!("no example {i}"));
    }
    if let Some(d) = demos.iter().find(|d| d.id == arg) {
        return Ok(((d.build)(), d.id.to_string()));
    }
    from_file(Path::new(arg))
        .map(|p| (p, arg.to_string()))
        .map_err(|e| format!("cannot load '{arg}': {e} (an example number or id, or a model file)"))
}

fn fail(msg: impl std::fmt::Display) -> ! {
    eprintln!("omp-stream: {msg}");
    std::process::exit(2)
}

pub fn main() {
    crate::platform::init();
    wbm::sparse::init_runtime();
    crate::platform::preload();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}\nendpoints: {}", endpoint::USAGE);
        return;
    }
    let mut model: Option<String> = None;
    let mut case = 0usize;
    let mut endpoints: Vec<String> = Vec::new();
    let mut cfg = StreamConfig::default();
    let mut t_end: Option<f64> = None;
    let mut list = false;
    let mut assim_cfg: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let value = |i: &mut usize| -> String {
            *i += 1;
            args.get(*i).cloned().unwrap_or_else(|| fail(format!("{a} needs a value")))
        };
        let num = |s: String| -> f64 { s.parse::<f64>().unwrap_or_else(|_| fail(format!("'{s}' is not a number"))) };
        match a {
            "--case" => case = value(&mut i).parse().unwrap_or_else(|_| fail("--case needs a number")),
            "--endpoint" => endpoints.push(value(&mut i)),
            "--rate" => cfg.rate_hz = num(value(&mut i)),
            "--speed" => cfg.speed = num(value(&mut i)),
            "--format" => {
                let f = value(&mut i);
                cfg.format =
                    Format::parse(&f).unwrap_or_else(|| fail(format!("unknown format '{f}' (json, bin, cdr)")));
            }
            "--prefix" => cfg.prefix = value(&mut i),
            "--t-end" => t_end = Some(num(value(&mut i))),
            "--max-wall" => cfg.max_wall_s = Some(num(value(&mut i))),
            "--per-channel" => cfg.per_channel = true,
            "--list" => list = true,
            "--assimilate" => assim_cfg = Some(value(&mut i)),
            s if s.starts_with("--") => fail(format!("unknown option '{s}'\n{USAGE}")),
            s => {
                if model.replace(s.to_string()).is_some() {
                    fail("more than one model given");
                }
            }
        }
        i += 1;
    }
    let Some(model) = model else { fail(format!("no model given\n{USAGE}")) };
    let (project, name) = load(&model).unwrap_or_else(|e| fail(e));
    let mut sim = crate::cosim::CoSim::open(&project, case).unwrap_or_else(|e| fail(e));
    cfg.model = name;
    cfg.t_end = match t_end {
        Some(t) if t <= 0.0 => None,
        Some(t) => Some(t),
        None => Some(sim.t_end()),
    };

    if list {
        println!("dt = {} s, t_end = {} s", sim.dt(), sim.t_end());
        println!("inputs ({}):", sim.inputs().len());
        for (i, c) in sim.inputs().iter().enumerate() {
            println!("  u[{i}] {} [{}]  range {} .. {}  initial {}", c.name, c.unit, c.min, c.max, c.initial);
        }
        println!("outputs ({}):", sim.outputs().len());
        for (i, c) in sim.outputs().iter().enumerate() {
            println!("  y[{i}] {} [{}]", c.name, c.unit);
        }
        return;
    }

    if endpoints.is_empty() {
        endpoints.push("ws-listen://127.0.0.1:8765".into());
    }
    let topics = Topics::new(&cfg.prefix);
    let mut backends: Vec<Box<dyn Transport>> = Vec::new();
    for e in &endpoints {
        match endpoint::open(e, &topics) {
            Ok(t) => {
                eprintln!("omp-stream: {}", t.name());
                backends.push(t);
            }
            Err(err) => fail(format!("{e}: {err}")),
        }
    }
    let mut tx = MultiTransport::new(backends);
    install_signal_handlers();
    eprintln!(
        "omp-stream: '{}' dt = {} s, {} input(s), {} output(s), {} Hz frames, speed {}, {:?} format; Ctrl+C to stop",
        cfg.model,
        sim.dt(),
        sim.inputs().len(),
        sim.outputs().len(),
        cfg.rate_hz,
        cfg.speed,
        cfg.format
    );
    // online data assimilation: a filter fed by the measurement frames, its estimates appended to the data frames
    let mut assim: Option<Box<dyn crate::stream::assim::Assimilate>> = match &assim_cfg {
        Some(path) => {
            let c = crate::assimilate::config::AssimConfig::load(Path::new(path)).unwrap_or_else(|e| fail(e));
            let outputs = crate::stream::Plant::outputs(&sim);
            let a = crate::stream::assim::from_config(&c, &outputs).unwrap_or_else(|e| fail(format!("{path}: {e}")));
            eprintln!(
                "omp-stream: assimilation '{}' on {} measured channel(s), {} estimate channel(s)",
                c.filter,
                c.measured.len(),
                a.estimate_info().len()
            );
            Some(a)
        }
        None => None,
    };
    let result = crate::stream::run(
        &mut sim,
        &mut tx,
        &cfg,
        assim.as_mut().map(|a| &mut **a as &mut dyn crate::stream::assim::Assimilate),
        &STOP,
        &mut |l| eprintln!("{l}"),
    );
    if let Some(a) = assim.as_ref() {
        eprintln!("omp-stream: {} assimilation update(s)", a.updates());
    }
    tx.close();
    for l in sim.take_log() {
        eprintln!("{l}");
    }
    match result {
        Ok(s) => eprintln!(
            "omp-stream: {} steps, {:.3} s simulated in {:.3} s (x{:.2}), {} frames, {} overrun(s), max lag {:.1} ms, {} input(s) applied, {} rejected, {} dropped",
            s.steps,
            s.sim_s,
            s.wall_s,
            s.rtf,
            s.frames,
            s.overruns,
            s.max_lag_s * 1e3,
            s.inputs_applied,
            s.rejected,
            s.dropped
        ),
        Err(e) => fail(e),
    }
}
