//! Models saved before format 1 load with the renamed attributes, interfaces and choice values: gas interfaces
//! (`port` → `node`, `block` → `housing`), temperature keys (`t_…` → `T_…`), chemistry pressures in Pa, the Wiebe
//! parameters of the spark-ignition cylinder, the specific heat of FE parts (`c` → `cp`), the moving mass of a voice
//! coil (`j` → `mms`), reworded choices and the engine speed channel of an ECU measured by a control block. Migrating
//! a second time changes nothing.

use omp::model::{Project, Value};

/// A format-0 model (no `format` key) with the old names.
const OLD: &str = r#"{"name":"old names","components":[
    {"id":1,"kind":"gas_ambient","name":"Air","pos":[0,0],"params":{},
     "interface_places":{"port":{"side":"Right","order":0.5}}},
    {"id":2,"kind":"gas_pipe","name":"Pipe","pos":[100,0],"params":{"t_wall":{"Num":400.0},"heat":{"Choice":"Wall temperature (Dittus–Boelter)"}}},
    {"id":3,"kind":"chem_reactor","name":"Reactor","pos":[0,100],"params":{"p0":{"Num":5.0},"t_wall":{"Num":350.0}}},
    {"id":4,"kind":"gas_cylinder","name":"Cyl","pos":[200,0],"params":{"comb":{"Choice":"Spark ignition (spark plug / ECU)"},"wiebe_a_si":{"Num":7.0},"wiebe_m_si":{"Num":1.5},"wiebe_a":{"Num":5.0}}},
    {"id":5,"kind":"gas_cylinder","name":"Cyl2","pos":[200,100],"params":{"comb":{"Choice":"Wiebe (prescribed burn rate)"},"wiebe_a_si":{"Num":9.0},"wiebe_a":{"Num":6.0}}},
    {"id":6,"kind":"gas_valve","name":"Valve","pos":[300,0],"params":{"control":{"Choice":"Crank angle (cycle, crank port)"}}},
    {"id":7,"kind":"fe_solid","name":"Slab","pos":[0,200],"params":{"c":{"Num":460.0}}},
    {"id":8,"kind":"gas_ecu","name":"ECU","pos":[300,100],"params":{}},
    {"id":9,"kind":"ctl_pid","name":"Speed","pos":[400,100],"params":{"meas":{"Text":"ECU | engine speed"}}},
    {"id":10,"kind":"body","name":"Block","pos":[200,200],"params":{}},
    {"id":11,"kind":"ref_condenser","name":"Cond","pos":[0,300],"params":{"t_in":{"Func":{"Const":{"v":300.0}}}},"units":{"t_in":"°C"}},
    {"id":12,"kind":"el_voice_coil","name":"Coil","pos":[100,300],"params":{"j":{"Num":0.02},"t_ref":{"Num":20.0}}},
    {"id":13,"kind":"chem_equilibrium","name":"Sweep","pos":[300,300],"params":{"p0":{"Num":1.01325},"p_a":{"Num":1.0},"p_b":{"Num":20.0}}}],
    "connections":[
      {"a":{"comp":1,"port":"port"},"b":{"comp":2,"port":"a"}},
      {"a":{"comp":4,"port":"block"},"b":{"comp":10,"port":"frame"}}],
    "study":{"kind":"Modal","t_end":1,"dt":0.001,"out_dt":0.01,"integrator":"Hht","max_iters":10,"tol":0,"gravity":[0,0,0],"n_modes":4,"damped_modal":false,"modal_preload":false,"static_nonlinear":true},"next_id":14}"#;

fn num(p: &Project, id: u32, key: &str) -> Option<f64> {
    match p.comp(id)?.params.get(key)? {
        Value::Num(v) => Some(*v),
        _ => None,
    }
}

#[test]
fn migrate_renamed_inputs() {
    let mut p: Project = serde_json::from_str(OLD).unwrap();
    assert_eq!(p.format, 0);
    let log = omp::migrate::migrate(&mut p);
    assert!(log.iter().any(|l| l.contains("renamed")), "log: {log:?}");
    assert_eq!(p.format, omp::model::FORMAT);

    // interfaces: gas_ambient 'port' → 'node' (connections and moved positions), gas_cylinder 'block' → 'housing'
    assert!(
        p.connections.iter().any(|k| k.a.comp == 1 && k.a.interface == "node" && k.b.comp == 2 && k.b.interface == "a")
    );
    assert!(
        p.connections
            .iter()
            .any(|k| k.a.comp == 4 && k.a.interface == "housing" && k.b.comp == 10 && k.b.interface == "frame")
    );
    assert!(!p.connections.iter().any(|k| k.a.interface == "port" || k.a.interface == "block"));
    let air = p.comp(1).unwrap();
    assert!(air.interface_places.contains_key("node") && !air.interface_places.contains_key("port"));

    // temperatures are T_…
    assert_eq!(num(&p, 2, "T_wall"), Some(400.0));
    assert_eq!(num(&p, 3, "T_wall"), Some(350.0));
    assert!(p.comp(2).unwrap().params.get("t_wall").is_none() && p.comp(3).unwrap().params.get("t_wall").is_none());
    let cond = p.comp(11).unwrap();
    assert!(matches!(cond.params.get("T_in"), Some(Value::Func(_))) && !cond.params.contains_key("t_in"));
    assert_eq!(cond.units.get("T_in").map(String::as_str), Some("°C"));
    assert_eq!(num(&p, 12, "T_ref"), Some(20.0));

    // chemistry pressures: bar → Pa
    assert_eq!(num(&p, 3, "p0"), Some(5.0e5));
    let rel = |a: f64, b: f64| (a - b).abs() / b.abs();
    assert!(rel(num(&p, 13, "p0").unwrap(), 101325.0) < 1e-12);
    assert!(rel(num(&p, 13, "p_a").unwrap(), 1.0e5) < 1e-12 && rel(num(&p, 13, "p_b").unwrap(), 2.0e6) < 1e-12);

    // Wiebe parameters: the spark-ignition copy wins in the spark-ignition mode, is dropped otherwise
    assert_eq!((num(&p, 4, "wiebe_a"), num(&p, 4, "wiebe_m")), (Some(7.0), Some(1.5)));
    assert_eq!(num(&p, 5, "wiebe_a"), Some(6.0));
    for id in [4, 5] {
        let c = p.comp(id).unwrap();
        assert!(!c.params.contains_key("wiebe_a_si") && !c.params.contains_key("wiebe_m_si"));
    }

    // reworded choice value, specific heat of the FE part, moving mass of the voice coil
    assert_eq!(
        p.comp(6).unwrap().params.get("control"),
        Some(&Value::Choice("Crank angle (cycle, crank interface)".into()))
    );
    assert_eq!(num(&p, 7, "cp"), Some(460.0));
    assert!(p.comp(7).unwrap().params.get("c").is_none());
    assert_eq!(num(&p, 12, "mms"), Some(0.02));
    assert!(p.comp(12).unwrap().params.get("j").is_none());

    // the control block measures the renamed ECU channel
    assert_eq!(p.comp(9).unwrap().params.get("meas"), Some(&Value::Text("ECU | engine speed (rpm)".into())));

    // a second migration changes nothing
    let once = p.clone();
    let log2 = omp::migrate::migrate(&mut p);
    assert_eq!(p, once);
    assert!(!log2.iter().any(|l| l.contains("renamed")), "log: {log2:?}");
}
