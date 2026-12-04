//! A model with subassemblies survives saving and loading: the file stores the definitions and the instances, the
//! loaded model equals the saved one and runs to the same result, and a model saved while a subassembly is open
//! contains the whole model. A subassembly file (one definition) can be inserted into another model, where its
//! instance gives the same circuit.

use crate::common::*;
use omp::subassembly as sub;

fn tmp(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("omp_subassembly_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

#[test]
fn subassembly_save_load_roundtrip() {
    let p = demo_id("subassembly_rc_bank");

    // model file: plain JSON with the definitions
    let path = tmp("bank.json");
    omp::run::save_file(&path, &p, None).expect("save");
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains("\"subs\""), "definitions are stored in the model file");
    let (q, _) = omp::run::load_file(&path).expect("load");
    assert_eq!(p, q, "the loaded model equals the saved one");
    assert_eq!(q.format, omp::model::FORMAT);
    // the interface cache of the instances is rebuilt on load
    let inst = q.components.iter().find(|c| c.sub.is_some()).unwrap();
    let ports: Vec<String> = sub::interfaces(inst).into_iter().map(|x| x.name).collect();
    assert_eq!(ports, vec!["in".to_string(), "ref".to_string()]);
    let (r0, r1) = (run(&p, 0), run(&q, 0));
    for name in ["Branch 1/C", "Branch 2/C", "Branch 3/C"] {
        assert_eq!(channel(&r0, name, "voltage"), channel(&r1, name, "voltage"), "{name}");
    }

    // saved while a subassembly is open: the file still has the whole model
    let mut open = p.clone();
    let first = open.components.iter().find(|c| c.sub.is_some()).unwrap().id;
    sub::enter(&mut open, first).expect("enter");
    assert!(!open.nav.is_empty());
    let path2 = tmp("bank_open.json");
    omp::run::save_file(&path2, &open, None).expect("save while open");
    let (q2, _) = omp::run::load_file(&path2).expect("load");
    assert_eq!(q2, p, "an open level is written back to its place");

    // results too (.ompr)
    let path3 = tmp("bank.ompr");
    omp::run::save_file(&path3, &p, Some(std::slice::from_ref(&r0))).expect("save with results");
    let (q3, res) = omp::run::load_file(&path3).expect("load with results");
    assert_eq!(q3, p);
    assert_eq!(res.len(), 1);

    // subassembly file: one definition into a model of its own
    let sub_path = tmp("rc_branch.ompsub.json");
    sub::save_def(&p, "RC branch", &sub_path).expect("save definition");
    let file = sub::read_file(&sub_path).expect("read definition");
    assert_eq!(file.main, "RC branch");
    let mut other = B::new("other", "").p;
    let v = other.add("el_vsource", [0.0, 0.0]);
    other.set(v, "wave", ch("Pulse"));
    other.set(v, "v2", n(5.0));
    other.set(v, "width", n(1.0));
    other.set(v, "period", n(0.0));
    let gnd = other.add("el_ground", [0.0, 100.0]);
    let name = sub::import(&mut other, file).expect("import");
    assert_eq!(name, "RC branch");
    // importing it again finds the same definition
    let again = sub::read_file(&sub_path).unwrap();
    assert_eq!(sub::import(&mut other, again).unwrap(), "RC branch");
    assert_eq!(other.subs.len(), 1);
    let id = sub::add_instance(&mut other, "RC branch", [200.0, 0.0], Some("Branch")).expect("instance");
    other.set(id, "R", n(1e3));
    other.set(id, "C", n(1e-6));
    other.connect((v, "p"), (id, "in"));
    other.connect((id, "ref"), (gnd, "p"));
    other.connect((v, "n"), (gnd, "p"));
    other.study.t_end = 5e-3;
    other.study.dt = 1e-5;
    other.study.out_dt = 1e-4;
    let r = run(&other, 0);
    let vc = channel(&r, "Branch/C", "voltage");
    for (t, y) in r.time.iter().zip(&vc) {
        let exact = 5.0 * (1.0 - (-t / 1e-3).exp());
        assert!((y - exact).abs() < 0.01, "t = {t}: {y} vs {exact}");
    }
    for f in [path, path2, path3, sub_path] {
        let _ = std::fs::remove_file(f);
    }
}
