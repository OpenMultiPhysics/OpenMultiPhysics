//! `omp-cli run` and `omp-cli show` on an input that cannot be loaded: a missing file, an example id that does not exist,
//! corrupt JSON and a cut `.ompr`. Like `check` and `export`, the commands must exit with 1 and say which input could not
//! be loaded (so that a script with several inputs can tell), and `run` must say what a valid argument is (an example id
//! from `omp-cli list` or a model file).

use crate::cli_support::*;

#[test]
fn run_and_show_name_the_input_they_could_not_load() {
    let dir = scratch("cli-run-show-errors");
    let d = dir.as_path();

    let missing = path_str(d, "nofile.json");
    cli(d, &["run", &missing]).fails(1, &["nofile.json"]);
    cli(d, &["run", "not_an_example"]).fails(1, &["not_an_example", "omp-cli list"]);

    let bad = path_str(d, "bad.json");
    std::fs::write(&bad, "{\"name\": \"x\", \"components\": [").unwrap();
    cli(d, &["run", &bad]).fails(1, &["bad.json"]);

    let good = path_str(d, "good.ompr");
    cli(d, &["run", "el_rc_step", "--save", &good]).succeeds(&["saved model"]);
    let bytes = std::fs::read(&good).unwrap();
    let cut = path_str(d, "cut.ompr");
    std::fs::write(&cut, &bytes[..300]).unwrap();

    cli(d, &["show", &path_str(d, "nofile.ompr")]).fails(1, &["nofile.ompr", "usage: omp-cli show"]);
    cli(d, &["show", &cut]).fails(1, &["cut.ompr", "truncated", "usage: omp-cli show"]);
    cli(d, &["show", &bad]).fails(1, &["bad.json"]);

    std::fs::remove_dir_all(&dir).ok();
}
