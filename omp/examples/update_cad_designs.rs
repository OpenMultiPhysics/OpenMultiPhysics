//! Remakes the CAD designs of the example parts: `cargo run --release -p omp --example update_cad_designs`.

fn main() -> Result<(), String> {
    let file = concat!(env!("CARGO_MANIFEST_DIR"), "/../omp-demos/src/cad_designs.json.gz");
    let (bytes, left_out) = omp::demos::cad_designs::make()?;
    std::fs::write(file, &bytes).map_err(|e| format!("{file}: {e}"))?;
    for line in &left_out {
        println!("left out: {line}");
    }
    println!("{} kB", bytes.len() / 1024);
    Ok(())
}
