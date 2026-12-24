//! Collects the models of the tests for the "Tests" page of the app, see `omp::demos::test_models`.

use omp::geom::ImportSource;
use omp::model::Project;
use serde_json::Value as Json;
use std::path::{Path, PathBuf};

/// Folder in which the models are saved. The variable is set by `scripts/update_test_models.sh` only.
const FOLDER: &str = "OMP_SAVE_TEST_MODELS";

/// Whether the tests save their models instead of running them.
pub fn active() -> bool {
    std::env::var_os(FOLDER).is_some()
}

/// Called where a test starts to run `p`. Normally it does nothing. If `OMP_SAVE_TEST_MODELS` is set, it saves the model
/// to that folder as `<module>/<test path>.json`, together with the temporary files that the test made for it, and ends the
/// test, so that nothing is computed.
pub fn save_instead_of_run(p: &Project, case: usize) {
    let Some(folder) = std::env::var_os(FOLDER) else { return };
    // the test harness names the thread of a test after it; models that a test runs in threads of its own are left out
    if let Some(test) = std::thread::current().name().filter(|n| *n != "main") {
        let folder = Path::new(&folder).join(env!("CARGO_CRATE_NAME"));
        let model = serde_json::to_value(p).unwrap();
        let mut paths = Vec::new();
        temporary_files(&model, &mut paths);
        let files: Vec<_> = paths.iter().map(|f| (f, embedded(f))).collect();
        let text = serde_json::to_vec(&serde_json::json!({ "case": case, "model": model, "files": files })).unwrap();
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join(format!("{}.json", test.replace("::", "."))), text).unwrap();
    }
    std::panic::resume_unwind(Box::new("the model is saved"));
}

/// Collects the texts in `v` that are paths of files in the folder for temporary files.
fn temporary_files(v: &Json, out: &mut Vec<PathBuf>) {
    match v {
        Json::String(s) => {
            let path = PathBuf::from(s);
            if path.starts_with(std::env::temp_dir()) && path.is_file() && !out.contains(&path) {
                out.push(path);
            }
        }
        Json::Array(a) => a.iter().for_each(|x| temporary_files(x, out)),
        Json::Object(o) => o.values().for_each(|x| temporary_files(x, out)),
        _ => {}
    }
}

fn embedded(path: &Path) -> ImportSource {
    let extension = path.extension().unwrap_or_default().to_string_lossy();
    ImportSource::from_embedded(format!("file.{extension}"), &std::fs::read(path).unwrap())
}
