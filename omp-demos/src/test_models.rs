//! Models of the integration tests, for the "Tests" page of the app.
//!
//! A test builds its model in code, checks it against theory and is compiled only for a test run. The models are therefore
//! collected ahead of time by `scripts/update_test_models.sh`, which starts the tests in a mode that saves the model
//! instead of running it, and kept in `test_models.json.gz`. Each test function gives the first model that it runs; tests
//! that run no model are not included.

use omp_core::geom::ImportSource;
use omp_core::geom::eval::materialize_import_file;
use omp_core::model::Project;
use serde::{Deserialize, Serialize};
use serde_json::Value as Json;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The model of one test.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TestModel {
    /// Physics module of the test: folder in `omp/tests`.
    pub module: String,
    /// Source file in that folder, without the extension.
    pub file: String,
    /// Path of the test function in the file.
    pub test: String,
    /// Readable name.
    pub name: String,
    /// What the test checks, and against what: the comments at the head of the file and of the test function (Markdown).
    pub about: String,
    /// Case of the model that the test runs first.
    pub case: usize,
    pub components: usize,
    pub connections: usize,
    model: Source,
    /// Files that the model reads. In the model, the text [`file_mark`] stands for the path of each.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    files: Vec<ImportSource>,
}

fn file_mark(k: usize) -> String {
    format!("file-of-test-model-{k}")
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum Source {
    /// The test runs this example as it is.
    Example(String),
    /// The model as JSON text.
    Json(String),
}

impl TestModel {
    /// ID of the example that the test runs unchanged.
    pub fn example(&self) -> Option<&str> {
        match &self.model {
            Source::Example(id) => Some(id),
            Source::Json(_) => None,
        }
    }

    /// The model with a tidy map; what the test checks becomes its description.
    pub fn build(&self) -> Result<Project, String> {
        let mut p = match &self.model {
            Source::Example(id) => return example(id).ok_or_else(|| format!("there is no example '{id}'")),
            Source::Json(text) => {
                let mut text = text.clone();
                for (k, file) in self.files.iter().enumerate() {
                    let path = Json::from(materialize_import_file(file)?).to_string();
                    text = text.replace(&Json::from(file_mark(k)).to_string(), &path);
                }
                serde_json::from_str::<Project>(&text).map_err(|e| e.to_string())?
            }
        };
        p.name.clone_from(&self.name);
        if !self.about.is_empty() {
            p.description.clone_from(&self.about);
        }
        Ok(super::layout::arrange(p))
    }
}

/// Example `id` as the registry gives it to tests and to the app.
fn example(id: &str) -> Option<Project> {
    super::demos().iter().find(|d| d.id == id).map(|d| (d.build)())
}

/// All test models, by module and then by name. The first call unpacks them.
pub fn test_models() -> &'static [TestModel] {
    static MODELS: OnceLock<Vec<TestModel>> = OnceLock::new();
    MODELS.get_or_init(|| {
        let mut text = String::new();
        let mut file = flate2::read::GzDecoder::new(include_bytes!("test_models.json.gz").as_slice());
        match file.read_to_string(&mut text) {
            Ok(_) => serde_json::from_str(&text).unwrap_or_default(),
            Err(_) => Vec::new(),
        }
    })
}

/// Largest model that is included [bytes of JSON]: models with whole meshes or recorded data in them are left out.
const MAX_JSON: usize = 2_000_000;

/// Makes the contents of `test_models.json.gz` from the models saved in `saved` (`<module>/<test path>.json`) and the
/// test sources in `tests`. Also returns one line for each model that is left out.
pub fn make(saved: &Path, tests: &Path) -> Result<(Vec<u8>, Vec<String>), String> {
    let mut examples: HashMap<String, Vec<(&'static str, Json)>> = HashMap::new();
    for e in super::all_entries() {
        // tests run examples as the registry gives them
        let p = example(e.id).ok_or("an example can't be built")?;
        let json = serde_json::to_value(&p).map_err(|e| e.to_string())?;
        examples.entry(p.name.clone()).or_default().push((e.id, json));
    }
    // paths that exist on this computer only
    let temp = std::env::temp_dir().to_string_lossy().into_owned();
    let home = std::env::home_dir().map_or_else(String::new, |h| h.to_string_lossy().into_owned());
    let repository = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap_or(Path::new("/")).to_string_lossy();
    let mut models: Vec<TestModel> = Vec::new();
    let mut left_out = Vec::new();
    for path in json_files(saved)? {
        let module = path.parent().and_then(Path::file_name).unwrap_or_default().to_string_lossy().into_owned();
        let test_path = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        let (file, test) = test_path.split_once('.').unwrap_or(("main", &test_path));
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut json: Json = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let model = json["model"].take();
        let p: Project = serde_json::from_value(model.clone()).map_err(|e| format!("{}: {e}", path.display()))?;
        let example = examples.get(&p.name).and_then(|same_name| same_name.iter().find(|(_, j)| *j == model));
        let source = match example {
            Some((id, _)) => Source::Example((*id).into()),
            None => Source::Json(model.to_string()),
        };
        let mut files = Vec::new();
        let source = match source {
            Source::Json(mut text) => {
                let saved: Vec<(String, ImportSource)> =
                    serde_json::from_value(json["files"].take()).map_err(|e| format!("{}: {e}", path.display()))?;
                for (k, (file, content)) in saved.into_iter().enumerate() {
                    text = text.replace(&Json::from(file).to_string(), &Json::from(file_mark(k)).to_string());
                    files.push(content);
                }
                Source::Json(text)
            }
            example => example,
        };
        if let Source::Json(t) = &source {
            let size = t.len() + files.iter().filter_map(|f| f.embedded_b64.as_ref()).map(String::len).sum::<usize>();
            let why = if p.components.is_empty() {
                "it has no components".to_string()
            } else if t.contains(&temp) || t.contains(&*repository) || (!home.is_empty() && t.contains(&home)) {
                "it reads a file of this computer".to_string()
            } else if size > MAX_JSON {
                format!("it has {} kB", size / 1000)
            } else {
                String::new()
            };
            if !why.is_empty() {
                left_out.push(format!("{module}/{test_path}: {why}"));
                continue;
            }
        }
        let code = std::fs::read_to_string(tests.join(&module).join(format!("{file}.rs"))).unwrap_or_default();
        models.push(TestModel {
            name: readable_name(file, test),
            about: about(&code, test),
            module,
            file: file.into(),
            test: test.replace('.', "::"),
            case: json["case"].as_u64().unwrap_or(0) as usize,
            components: p.components.len(),
            connections: p.connections.len(),
            model: source,
            files,
        });
    }
    models.retain(|m| match m.build() {
        Ok(_) => true,
        Err(e) => {
            left_out.push(format!("{}/{}.{}: {e}", m.module, m.file, m.test));
            false
        }
    });
    models.sort_by(|a, b| (&a.module, &a.name, &a.test).cmp(&(&b.module, &b.name, &b.test)));
    let text = serde_json::to_vec(&models).map_err(|e| e.to_string())?;
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
    gz.write_all(&text).map_err(|e| e.to_string())?;
    Ok((gz.finish().map_err(|e| e.to_string())?, left_out))
}

fn json_files(root: &Path) -> Result<Vec<PathBuf>, String> {
    let list = |dir: &Path| -> Result<Vec<PathBuf>, String> {
        let entries = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        Ok(entries.filter_map(|e| Some(e.ok()?.path())).collect())
    };
    let mut out = Vec::new();
    for module in list(root)?.iter().filter(|p| p.is_dir()) {
        out.extend(list(module)?.into_iter().filter(|p| p.extension().is_some_and(|x| x == "json")));
    }
    out.sort();
    Ok(out)
}

/// "damped_oscillator" → "Damped oscillator". The name of the test function is used alone if it is a phrase, else it
/// follows the file name.
fn readable_name(file: &str, test: &str) -> String {
    const ABBREVIATIONS: &[&str] = &[
        "0d", "1d", "2d", "3d", "ac", "adc", "ancf", "apgd", "bem", "bh", "bjt", "cad", "cfd", "cfl", "cht", "cmos",
        "cms", "co2", "cpu", "csg", "csm", "cvt", "czm", "dab", "dac", "dae", "dc", "dff", "dof", "emf", "ev", "fe",
        "fea", "fmu", "foc", "fsi", "fvm", "gpu", "hcci", "hht", "hmmwv", "iga", "igbt", "imep", "imu", "ipm", "lbm",
        "lfp", "lpbf", "lti", "lvrt", "mbd", "mems", "mhd", "mlp", "mosfet", "mpm", "nafems", "nbti", "nmos", "nsc",
        "ode", "ohv", "pcb", "pcm", "pde", "pid", "plc", "pll", "pmos", "pmsm", "psd", "pv", "pwl", "pwm", "rbe2",
        "rbe3", "rc", "rl", "rlc", "rms", "rsda", "rve", "sdof", "smc", "sofc", "sph", "spl", "sram", "sst", "swt",
        "tddb", "tdpf", "tpms", "tsda", "vbd", "vof", "wbm", "wcsph",
    ];
    let words = |s: &str| {
        let up = |w: &str| if ABBREVIATIONS.contains(&w) { w.to_uppercase() } else { w.to_owned() };
        s.split('_').map(up).collect::<Vec<_>>().join(" ")
    };
    let function = test.rsplit('.').next().unwrap_or(test);
    let name = if function == file || function.split('_').count() > 3 {
        words(function)
    } else {
        format!("{}: {}", words(file), words(function))
    };
    let mut c = name.chars();
    c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default()
}

/// Joins the lines of each paragraph and list item, which the source code wraps at its line width.
fn unwrap_lines(text: &str) -> String {
    let is_item = |l: &str| {
        let number = l.trim_start_matches(|c: char| c.is_ascii_digit());
        ["* ", "- ", "+ "].iter().any(|b| l.starts_with(b))
            || number.len() < l.len() && (number.starts_with(". ") || number.starts_with(") "))
    };
    let mut out: Vec<String> = Vec::new();
    let mut code = false;
    let mut joins = false;
    for line in text.lines() {
        let l = line.trim();
        let fence = l.starts_with("```");
        let own_line = code || fence || l.is_empty() || l.starts_with(['|', '#', '>']);
        match out.last_mut() {
            Some(last) if joins && !own_line && !is_item(l) => {
                last.push(' ');
                last.push_str(l);
            }
            _ => out.push(line.trim_end().to_owned()),
        }
        code ^= fence;
        joins = !own_line;
    }
    out.join("\n")
}

/// Comments at the head of the source file (`//!`) and in front of the test function (`///`).
fn about(code: &str, test: &str) -> String {
    let head: Vec<&str> = code
        .lines()
        .skip_while(|l| !l.starts_with("//!"))
        .take_while(|l| l.starts_with("//!"))
        .map(|l| l[3..].strip_prefix(' ').unwrap_or(&l[3..]))
        .collect();
    let function = format!("fn {}(", test.rsplit('.').next().unwrap_or(test));
    let lines: Vec<&str> = code.lines().map(str::trim).collect();
    let mut own: Vec<&str> = Vec::new();
    if let Some(k) = lines.iter().position(|l| l.trim_start_matches("pub ").starts_with(&function)) {
        let before = lines[..k].iter().rev().take_while(|l| l.starts_with("#[") || l.starts_with("///"));
        own = before.filter_map(|l| l.strip_prefix("///")).map(|l| l.strip_prefix(' ').unwrap_or(l)).collect();
        own.reverse();
    }
    let parts = [own.join("\n"), head.join("\n")];
    unwrap_lines(&parts.iter().map(|s| s.trim()).filter(|s| !s.is_empty()).collect::<Vec<_>>().join("\n\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_description_comes_from_the_comments() {
        let code = "//! Head.\n//! * item\n\nuse x;\n\n/// Own.\n#[test]\nfn one() {}\n\n#[test]\nfn two() {}\n";
        assert_eq!(about(code, "one"), "Own.\n\nHead.\n* item");
        assert_eq!(about(code, "inner.two"), "Head.\n* item");
        assert_eq!(readable_name("damped_oscillator", "damped_oscillator"), "Damped oscillator");
        assert_eq!(readable_name("pendulum", "m.small_swing"), "Pendulum: small swing");
        assert_eq!(readable_name("cfd_wall", "vof_load_on_fe_slab"), "VOF load on FE slab");
    }

    #[test]
    fn wrapped_lines_are_joined() {
        let text = "One\ntwo.\n\n1. a\n   b\n2. c\n* d\n```text\nx\ny\n```\nend\nhere";
        assert_eq!(unwrap_lines(text), "One two.\n\n1. a b\n2. c\n* d\n```text\nx\ny\n```\nend here");
    }

    /// Every model can be opened, and each module has its models in one block.
    #[test]
    fn all_test_models_open() {
        let all = test_models();
        assert!(!all.is_empty());
        assert!(all.is_sorted_by_key(|m| (&m.module, &m.name, &m.test)));
        for m in all {
            let p = m.build().unwrap_or_else(|e| panic!("{}/{}: {e}", m.module, m.name));
            assert_eq!(p.components.len(), m.components, "{}/{}", m.module, m.name);
        }
    }
}
