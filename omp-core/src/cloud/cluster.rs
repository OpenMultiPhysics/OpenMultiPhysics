//! Slurm launcher for a personal pool of `omp-worker` daemons on a cluster you already have an allocation on, for
//! example a university HPC system. `omp-cli cluster slurm ...` writes one `sbatch` array script (one worker per
//! array task) and optionally submits it with `sbatch`; the bearer token is never written into the script, it is read
//! from `OMP_WORKER_TOKEN` at submit time.
//!
//! This is a single-user script generator, not an operator: it has no queues, quotas, accounting, autoscaling or
//! resource management of its own; the scheduler of the cluster does all of that. Pools on container platforms
//! (Kubernetes, Ray) are fleet deployment and are not part of this build; `omp-cli cluster k8s|ray` says so.
//!
//! The clients find the workers through `OMP_REMOTE_WORKERS` (see [`super::remote_pool`]); the Slurm launcher
//! tells how to build that list (`omp-cli cluster endpoints <dir>`).
//!
//! [`ClusterSpec`], [`Launcher`] and the quoting and validation helpers are public so that a separate crate can build
//! other launchers on the same settings.

use std::path::{Path, PathBuf};

/// Pool settings.
#[derive(Clone, Debug)]
pub struct ClusterSpec {
    /// Pool / job name (lower case letters, digits, `-`).
    pub name: String,
    /// Number of workers (array tasks).
    pub workers: usize,
    /// Jobs a worker runs at the same time (`omp-worker --jobs`).
    pub jobs: usize,
    /// CPU cores per worker.
    pub cpus: usize,
    /// Memory per worker (`32G`), launcher specific text.
    pub mem: String,
    /// Slurm wall time `HH:MM:SS`.
    pub time: String,
    pub partition: Option<String>,
    pub account: Option<String>,
    /// Path or name of the `omp-worker` executable on the workers.
    pub exe: String,
    /// First port; worker `i` listens on `port + i` where several share a host.
    pub port: u16,
    /// Folder (shared file system) where the workers leave their URL for the clients.
    pub endpoints_dir: String,
    /// Output folder of the generated files.
    pub out: PathBuf,
}

impl Default for ClusterSpec {
    fn default() -> Self {
        ClusterSpec {
            name: "omp-worker".into(),
            workers: 4,
            jobs: 1,
            cpus: 8,
            mem: String::new(),
            time: "04:00:00".into(),
            partition: None,
            account: None,
            exe: "omp-worker".into(),
            port: 7878,
            endpoints_dir: "$HOME/.omp-workers".into(),
            out: PathBuf::from("."),
        }
    }
}

/// What a launcher produced.
#[derive(Clone, Debug)]
pub struct Launcher {
    /// (file name, content) to write into `ClusterSpec::out`.
    pub files: Vec<(String, String)>,
    /// The command that submits the main file (program, arguments; relative to `out`).
    pub submit: Vec<String>,
    /// How the clients learn the worker URLs.
    pub hint: String,
}

/// Single-quotes `s` for a POSIX shell.
pub fn shq(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

/// Whether `s` is a name of lower case letters, digits and `-` (at most 52 characters, no leading or trailing `-`).
pub fn ident_ok(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 52
        && s.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
        && !s.starts_with('-')
        && !s.ends_with('-')
}

/// Whether `s` has only characters that are safe in a script line (letters, digits and `- _ . : / @ = , $ ~ +`).
pub fn plain_ok(s: &str) -> bool {
    s.chars().all(|c| {
        c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | ':' | '/' | '@' | '=' | ',' | '$' | '~' | '+')
    })
}

impl ClusterSpec {
    /// Checks the settings against the limits of the launchers (names, counts, characters that are allowed).
    pub fn check(&self) -> Result<(), String> {
        if !ident_ok(&self.name) {
            return Err(format!(
                "the name '{}' must be lower case letters, digits and '-' (at most 52 characters)",
                self.name
            ));
        }
        if self.workers == 0 || self.workers > 100_000 {
            return Err("--workers must be between 1 and 100000".into());
        }
        if self.cpus == 0 || self.jobs == 0 {
            return Err("--cpus and --jobs must be at least 1".into());
        }
        for (what, v) in [
            ("--mem", &self.mem),
            ("--time", &self.time),
            ("--exe", &self.exe),
            ("--endpoints-dir", &self.endpoints_dir),
        ] {
            if !plain_ok(v) {
                return Err(format!(
                    "{what} '{v}' has characters that are not allowed (letters, digits and - _ . : / @ = , $ ~ +)"
                ));
            }
        }
        for (what, v) in [("--partition", &self.partition), ("--account", &self.account)] {
            if let Some(v) = v
                && !plain_ok(v)
            {
                return Err(format!("{what} '{v}' has characters that are not allowed"));
            }
        }
        Ok(())
    }
}

/// The Slurm array script: one worker per array task, each on its own port, URL written to `endpoints_dir`.
pub fn slurm(s: &ClusterSpec) -> Result<Launcher, String> {
    s.check()?;
    let mut h = String::new();
    h.push_str("#!/bin/bash\n");
    h.push_str(&format!("#SBATCH --job-name={}\n", s.name));
    h.push_str(&format!("#SBATCH --array=0-{}\n", s.workers - 1));
    h.push_str("#SBATCH --nodes=1\n#SBATCH --ntasks=1\n");
    h.push_str(&format!("#SBATCH --cpus-per-task={}\n", s.cpus));
    if !s.mem.is_empty() {
        h.push_str(&format!("#SBATCH --mem={}\n", s.mem));
    }
    h.push_str(&format!("#SBATCH --time={}\n", s.time));
    if let Some(p) = &s.partition {
        h.push_str(&format!("#SBATCH --partition={p}\n"));
    }
    if let Some(a) = &s.account {
        h.push_str(&format!("#SBATCH --account={a}\n"));
    }
    h.push_str(&format!("#SBATCH --output={}-%A_%a.log\n", s.name));
    let script = format!(
        r#"{h}
# omp-worker pool: one worker per array task. Submit with the token in the environment:
#   OMP_WORKER_TOKEN=<secret> sbatch {name}.sbatch
# Collect the URLs with:   eval "$(omp-cli cluster endpoints {dir})"   (sets OMP_REMOTE_WORKERS)
set -euo pipefail
: "${{OMP_WORKER_TOKEN:?set OMP_WORKER_TOKEN when submitting (sbatch --export=ALL passes it on)}}"
export OMP_WORKER_TOKEN
export OMP_NUM_THREADS={cpus}
PORT=$(( {port} + SLURM_ARRAY_TASK_ID ))
HOST=$(hostname -f 2>/dev/null || hostname)
ENDPOINTS_DIR={dir_q}
ENDPOINTS_DIR=$(eval echo "$ENDPOINTS_DIR")
mkdir -p "$ENDPOINTS_DIR"
URL_FILE="$ENDPOINTS_DIR/{name}-${{SLURM_ARRAY_JOB_ID}}-${{SLURM_ARRAY_TASK_ID}}.url"
echo "http://$HOST:$PORT" > "$URL_FILE"
trap 'rm -f "$URL_FILE"' EXIT
{exe} --bind "0.0.0.0:$PORT" --jobs {jobs}
"#,
        h = h,
        name = s.name,
        dir = s.endpoints_dir,
        dir_q = shq(&s.endpoints_dir),
        cpus = s.cpus,
        port = s.port,
        exe = shq(&s.exe),
        jobs = s.jobs,
    );
    Ok(Launcher {
        files: vec![(format!("{}.sbatch", s.name), script)],
        submit: vec!["sbatch".into(), format!("{}.sbatch", s.name)],
        hint: format!(
            "clients: eval \"$(omp-cli cluster endpoints {})\" ; export OMP_REMOTE_TOKEN=$OMP_WORKER_TOKEN",
            s.endpoints_dir
        ),
    })
}

/// The `export OMP_REMOTE_WORKERS=...` line for the `*.url` files of a folder.
pub fn endpoints_export(dir: &Path) -> Result<String, String> {
    let rd = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut urls: Vec<String> = rd
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "url"))
        .filter_map(|p| std::fs::read_to_string(p).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| s.starts_with("http"))
        .collect();
    urls.sort();
    urls.dedup();
    if urls.is_empty() {
        return Err(format!("no worker URLs in {} (the workers write them when they start)", dir.display()));
    }
    Ok(format!("export OMP_REMOTE_WORKERS={}", shq(&urls.join(","))))
}

pub fn usage() -> &'static str {
    "usage: omp-cli cluster slurm [options]      write (and optionally submit) an sbatch array script for a personal pool of omp-worker daemons\n\
     \x20      omp-cli cluster endpoints <dir>       print `export OMP_REMOTE_WORKERS=...` from the worker URL files of <dir>\n\
     \n\
     A single-user script generator, not an operator: no queues, quotas or autoscaling (the cluster scheduler does that).\n\
     \n\
     options:\n\
     \x20 --workers N        number of workers (default 4)\n\
     \x20 --cpus N           CPU cores per worker (default 8)\n\
     \x20 --jobs N           jobs a worker runs at the same time (default 1)\n\
     \x20 --mem M            memory per worker (for example 32G)\n\
     \x20 --time HH:MM:SS    wall time (default 04:00:00)\n\
     \x20 --partition P --account A   Slurm partition / account\n\
     \x20 --exe PATH         omp-worker executable on the workers (default omp-worker)\n\
     \x20 --port N           first worker port (default 7878)\n\
     \x20 --endpoints-dir D  shared folder for worker URL files (default $HOME/.omp-workers)\n\
     \x20 --name NAME        job name (default omp-worker)\n\
     \x20 --out DIR          where to write the files (default .)\n\
     \x20 --submit           run sbatch after writing\n\
     \n\
     The token is read from OMP_WORKER_TOKEN when the pool starts; it is never written into the generated files.\n\
     Kubernetes and Ray launchers are not part of this build."
}

/// `omp-cli cluster ...`: returns the text to print.
pub fn cli(args: &[String]) -> Result<String, String> {
    let Some(kind) = args.first().map(|s| s.as_str()) else { return Err(usage().to_string()) };
    if kind == "endpoints" {
        let dir = args.get(1).ok_or("usage: omp-cli cluster endpoints <dir>")?;
        let dir = if let Some(rest) = dir.strip_prefix("$HOME/") {
            PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(rest)
        } else {
            PathBuf::from(dir)
        };
        return endpoints_export(&dir);
    }
    if matches!(kind, "k8s" | "kubernetes" | "ray") {
        return Err(format!(
            "the {kind} launcher is not part of this build (pools on container platforms are fleet deployment); \
             use `omp-cli cluster slurm`, or start `omp-worker` yourself and set OMP_REMOTE_WORKERS"
        ));
    }
    let mut s = ClusterSpec::default();
    let mut submit = false;
    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--submit" {
            submit = true;
            i += 1;
            continue;
        }
        let v = args.get(i + 1).ok_or_else(|| format!("{a} needs a value"))?.clone();
        let num = |what: &str| v.parse::<usize>().map_err(|_| format!("{what} needs a number"));
        match a {
            "--workers" => s.workers = num("--workers")?,
            "--cpus" => s.cpus = num("--cpus")?,
            "--jobs" => s.jobs = num("--jobs")?,
            "--port" => s.port = v.parse().map_err(|_| "--port needs a port number".to_string())?,
            "--mem" => s.mem = v.clone(),
            "--time" => s.time = v.clone(),
            "--partition" => s.partition = Some(v.clone()),
            "--account" => s.account = Some(v.clone()),
            "--exe" => s.exe = v.clone(),
            "--endpoints-dir" => s.endpoints_dir = v.clone(),
            "--name" => s.name = v.clone(),
            "--out" => s.out = PathBuf::from(&v),
            other => return Err(format!("unknown option '{other}'\n{}", usage())),
        }
        i += 2;
    }
    let l = match kind {
        "slurm" => slurm(&s)?,
        other => return Err(format!("unknown launcher '{other}' (slurm)\n{}", usage())),
    };
    std::fs::create_dir_all(&s.out).map_err(|e| format!("{}: {e}", s.out.display()))?;
    let mut out = String::new();
    for (name, content) in &l.files {
        let p = s.out.join(name);
        std::fs::write(&p, content).map_err(|e| format!("{}: {e}", p.display()))?;
        out.push_str(&format!("wrote {}\n", p.display()));
    }
    out.push_str(&format!("submit: {}\n{}\n", l.submit.join(" "), l.hint));
    if submit {
        let cmd_args: Vec<String> = l.submit[1..].to_vec();
        // the job inherits this environment: a multi-call mode of this process must not reach omp tools run by it
        let run = std::process::Command::new(&l.submit[0])
            .args(&cmd_args)
            .current_dir(&s.out)
            .env_remove("OMP_MULTICALL")
            .output();
        let o = run.map_err(|e| format!("cannot run {}: {e}", l.submit[0]))?;
        out.push_str(&String::from_utf8_lossy(&o.stdout));
        out.push_str(&String::from_utf8_lossy(&o.stderr));
        if !o.status.success() {
            return Err(format!("{}\n{} failed ({})", out, l.submit[0], o.status));
        }
    }
    Ok(out)
}
