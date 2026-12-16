//! The Slurm batch script of `omp-cli cluster slurm`, compared line for line with the expected text for a full set of
//! options and for the defaults, plus the rules that keep a user's input from becoming shell code: names and values with
//! characters outside the allowed set are refused, the exe path is single-quoted, and the bearer token is never written
//! into the script (it is read from the environment when the job starts). Any change of the script text is a decision of
//! the maintainers (a cluster user's submit script depends on it) and shows up here as a diff.

use omp::cloud::cluster::{ClusterSpec, cli, shq, slurm};
use std::path::PathBuf;

const FULL: &str = "#!/bin/bash
#SBATCH --job-name=rc-pool
#SBATCH --array=0-2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --partition=short
#SBATCH --account=proj-1
#SBATCH --output=rc-pool-%A_%a.log

# omp-worker pool: one worker per array task. Submit with the token in the environment:
#   OMP_WORKER_TOKEN=<secret> sbatch rc-pool.sbatch
# Collect the URLs with:   eval \"$(omp-cli cluster endpoints $HOME/.omp-workers)\"   (sets OMP_REMOTE_WORKERS)
set -euo pipefail
: \"${OMP_WORKER_TOKEN:?set OMP_WORKER_TOKEN when submitting (sbatch --export=ALL passes it on)}\"
export OMP_WORKER_TOKEN
export OMP_NUM_THREADS=4
PORT=$(( 7900 + SLURM_ARRAY_TASK_ID ))
HOST=$(hostname -f 2>/dev/null || hostname)
ENDPOINTS_DIR='$HOME/.omp-workers'
ENDPOINTS_DIR=$(eval echo \"$ENDPOINTS_DIR\")
mkdir -p \"$ENDPOINTS_DIR\"
URL_FILE=\"$ENDPOINTS_DIR/rc-pool-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}.url\"
echo \"http://$HOST:$PORT\" > \"$URL_FILE\"
trap 'rm -f \"$URL_FILE\"' EXIT
'/opt/omp/bin/omp-worker' --bind \"0.0.0.0:$PORT\" --jobs 2
";

fn full_spec() -> ClusterSpec {
    ClusterSpec {
        name: "rc-pool".into(),
        workers: 3,
        jobs: 2,
        cpus: 4,
        mem: "16G".into(),
        time: "01:30:00".into(),
        partition: Some("short".into()),
        account: Some("proj-1".into()),
        exe: "/opt/omp/bin/omp-worker".into(),
        port: 7900,
        endpoints_dir: "$HOME/.omp-workers".into(),
        out: PathBuf::from("."),
    }
}

#[test]
fn script_text_is_the_expected_one() {
    let l = slurm(&full_spec()).expect("a valid spec");
    assert_eq!(l.files.len(), 1);
    assert_eq!(l.files[0].0, "rc-pool.sbatch");
    assert_eq!(l.files[0].1, FULL);
    assert_eq!(l.submit, vec!["sbatch".to_string(), "rc-pool.sbatch".to_string()]);
    assert!(
        l.hint.contains("omp-cli cluster endpoints $HOME/.omp-workers") && l.hint.contains("OMP_REMOTE_TOKEN"),
        "{}",
        l.hint
    );

    // the defaults: no memory, partition or account line; four workers on port 7878; the name is the job and file name
    let d = slurm(&ClusterSpec::default()).unwrap();
    let t = &d.files[0].1;
    assert_eq!(d.files[0].0, "omp-worker.sbatch");
    assert!(t.starts_with("#!/bin/bash\n#SBATCH --job-name=omp-worker\n#SBATCH --array=0-3\n#SBATCH --nodes=1\n#SBATCH --ntasks=1\n#SBATCH --cpus-per-task=8\n#SBATCH --time=04:00:00\n#SBATCH --output=omp-worker-%A_%a.log\n"), "{t}");
    for absent in ["--mem", "--partition", "--account"] {
        assert!(!t.contains(absent), "{absent} only appears when it is set:\n{t}");
    }
    assert!(
        t.contains("PORT=$(( 7878 + SLURM_ARRAY_TASK_ID ))")
            && t.contains("'omp-worker' --bind \"0.0.0.0:$PORT\" --jobs 1\n"),
        "{t}"
    );
    assert!(t.ends_with("--jobs 1\n"), "the worker is the last command, so the job ends with it: {t}");
}

#[test]
fn token_stays_out_of_the_script_and_input_cannot_inject_code() {
    // the script only refers to the token variable by name
    let t = slurm(&full_spec()).unwrap().files.remove(0).1;
    assert_eq!(
        t.matches("OMP_WORKER_TOKEN").count(),
        4,
        "named in the usage comment, twice in the check and in the export, and nowhere else:\n{t}"
    );
    assert!(!t.contains("--token"), "no token argument on the command line:\n{t}");

    let bad = |f: &dyn Fn(&mut ClusterSpec)| {
        let mut s = full_spec();
        f(&mut s);
        slurm(&s).expect_err("must be refused")
    };
    assert!(bad(&|s| s.name = "Bad_Name".into()).contains("lower case letters, digits and '-'"));
    assert!(bad(&|s| s.name = "-lead".into()).contains("'-lead'"));
    assert!(bad(&|s| s.name = "a".repeat(53)).contains("at most 52"));
    assert!(bad(&|s| s.workers = 0).contains("--workers must be between 1 and 100000"));
    assert!(bad(&|s| s.workers = 100_001).contains("--workers"));
    assert!(bad(&|s| s.cpus = 0).contains("--cpus and --jobs must be at least 1"));
    assert!(bad(&|s| s.exe = "omp-worker; rm -rf ~".into()).contains("--exe"));
    assert!(bad(&|s| s.mem = "16G\n#SBATCH --wrap=x".into()).contains("--mem"));
    assert!(bad(&|s| s.partition = Some("a b".into())).contains("--partition"));
    assert!(bad(&|s| s.account = Some("`id`".into())).contains("--account"));
    assert!(bad(&|s| s.endpoints_dir = "$(id)".into()).contains("--endpoints-dir"));

    // single-quoting keeps a quote inside a value from ending the quote
    assert_eq!(shq("a b"), "'a b'");
    assert_eq!(shq("it's"), "'it'\\''s'");
}

#[test]
fn command_line_writes_the_script_and_reports_bad_options() {
    let dir = std::env::temp_dir().join(format!(
        "omp-test-slurm-{}-{}",
        std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
    ));
    let args = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let out = cli(&args(&[
        "slurm",
        "--name",
        "rc-pool",
        "--workers",
        "3",
        "--jobs",
        "2",
        "--cpus",
        "4",
        "--mem",
        "16G",
        "--time",
        "01:30:00",
        "--partition",
        "short",
        "--account",
        "proj-1",
        "--exe",
        "/opt/omp/bin/omp-worker",
        "--port",
        "7900",
        "--out",
        dir.to_str().unwrap(),
    ]))
    .expect("slurm");
    let written = std::fs::read_to_string(dir.join("rc-pool.sbatch")).expect("the script file");
    assert_eq!(written, FULL, "the command line gives the same text as the library call");
    assert!(out.contains("rc-pool.sbatch") && out.contains("submit: sbatch rc-pool.sbatch"), "{out}");
    std::fs::remove_dir_all(&dir).ok();

    let err = |v: &[&str]| cli(&args(v)).expect_err("must fail");
    assert!(err(&["slurm", "--workers", "many"]).contains("--workers needs a number"));
    assert!(err(&["slurm", "--workers"]).contains("--workers needs a value"));
    let unknown = err(&["slurm", "--bogus", "1"]);
    assert!(
        unknown.contains("unknown option '--bogus'") && unknown.contains("usage: omp-cli cluster slurm"),
        "{unknown}"
    );
    assert!(err(&["k8s"]).contains("not part of this build"));
    assert!(err(&["frobnicate"]).contains("unknown launcher 'frobnicate'"));
    assert!(err(&[]).contains("usage: omp-cli cluster slurm"));
}
