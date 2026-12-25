//! Packs the models of the integration tests for the app. `scripts/update_test_models.sh` saves the models and runs this.

use std::path::Path;

fn main() -> Result<(), String> {
    let saved = std::env::args().nth(1).ok_or("which folder has the saved models?")?;
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    let (bytes, left_out) = omp::demos::test_models::make(Path::new(&saved), &here.join("tests"))?;
    let file = here.join("../omp-demos/src/test_models.json.gz");
    std::fs::write(&file, &bytes).map_err(|e| format!("{}: {e}", file.display()))?;
    for line in &left_out {
        println!("left out: {line}");
    }
    println!("{} kB", bytes.len() / 1024);
    Ok(())
}
