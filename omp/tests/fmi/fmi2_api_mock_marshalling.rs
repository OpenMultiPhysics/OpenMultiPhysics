//! The FMI 2.0 call sequence and argument marshalling of the importer, against a mock FMU written as `extern "C"`
//! functions (a first-order lag), so no shared library is needed.

use omp::fmu_export::FmiVersion;
use omp::fmu_import::{
    Fmi2Api, Fmi2CallbackFunctions, Fmi2Slave, FmuUnit, ModelDescription, file_uri_to_path, path_to_file_uri,
};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;
use std::sync::Mutex;

static CALLS: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn note(s: String) {
    CALLS.lock().unwrap().push(s);
}

struct Mock {
    u: f64,
    y: f64,
    tau: f64,
    k: f64,
    mode: CString,
}

unsafe extern "C" fn instantiate(
    name: *const c_char,
    ty: c_int,
    guid: *const c_char,
    res: *const c_char,
    cb: *const Fmi2CallbackFunctions,
    _visible: c_int,
    _logging: c_int,
) -> *mut c_void {
    let (name, guid, res) = unsafe {
        (
            CStr::from_ptr(name).to_str().unwrap(),
            CStr::from_ptr(guid).to_str().unwrap(),
            CStr::from_ptr(res).to_str().unwrap(),
        )
    };
    let cb = unsafe { &*cb };
    note(format!(
        "instantiate {name} type={ty} guid={guid} res={res} alloc={} free={}",
        cb.allocate_memory.is_some(),
        cb.free_memory.is_some()
    ));
    Box::into_raw(Box::new(Mock { u: 0.0, y: 0.0, tau: 1.0, k: 1.0, mode: CString::new("lag").unwrap() }))
        as *mut c_void
}
unsafe extern "C" fn free_instance(c: *mut c_void) {
    note("free".into());
    drop(unsafe { Box::from_raw(c as *mut Mock) });
}
unsafe extern "C" fn setup_experiment(
    _c: *mut c_void,
    tol_def: c_int,
    tol: f64,
    start: f64,
    stop_def: c_int,
    stop: f64,
) -> c_int {
    note(format!("setup tol={tol_def}:{tol} start={start} stop={stop_def}:{stop}"));
    0
}
unsafe extern "C" fn enter_init(_c: *mut c_void) -> c_int {
    note("enter_init".into());
    0
}
unsafe extern "C" fn exit_init(c: *mut c_void) -> c_int {
    note("exit_init".into());
    let m = unsafe { &mut *(c as *mut Mock) };
    m.y = 0.0;
    0
}
unsafe extern "C" fn terminate(_c: *mut c_void) -> c_int {
    note("terminate".into());
    0
}
unsafe extern "C" fn set_real(c: *mut c_void, vr: *const u32, n: usize, v: *const f64) -> c_int {
    let (m, vr, v) =
        unsafe { (&mut *(c as *mut Mock), std::slice::from_raw_parts(vr, n), std::slice::from_raw_parts(v, n)) };
    note(format!("set_real {vr:?} {v:?}"));
    for (r, x) in vr.iter().zip(v) {
        match r {
            0 => m.u = *x,
            2 => m.tau = *x,
            3 => m.k = *x,
            _ => return 3,
        }
    }
    0
}
unsafe extern "C" fn get_real(c: *mut c_void, vr: *const u32, n: usize, v: *mut f64) -> c_int {
    let (m, vr, v) =
        unsafe { (&*(c as *mut Mock), std::slice::from_raw_parts(vr, n), std::slice::from_raw_parts_mut(v, n)) };
    for (r, o) in vr.iter().zip(v.iter_mut()) {
        *o = match r {
            0 => m.u,
            1 => m.y,
            2 => m.tau,
            3 => m.k,
            _ => return 3,
        };
    }
    0
}
unsafe extern "C" fn set_integer(_c: *mut c_void, _vr: *const u32, _n: usize, _v: *const c_int) -> c_int {
    3
}
unsafe extern "C" fn set_boolean(_c: *mut c_void, _vr: *const u32, _n: usize, _v: *const c_int) -> c_int {
    3
}
unsafe extern "C" fn set_string(c: *mut c_void, vr: *const u32, n: usize, v: *const *const c_char) -> c_int {
    let (m, vr, v) =
        unsafe { (&mut *(c as *mut Mock), std::slice::from_raw_parts(vr, n), std::slice::from_raw_parts(v, n)) };
    for (r, s) in vr.iter().zip(v) {
        if *r != 4 {
            return 3;
        }
        let s = unsafe { CStr::from_ptr(*s) };
        note(format!("set_string {r} {}", s.to_str().unwrap()));
        m.mode = s.to_owned();
    }
    0
}
unsafe extern "C" fn get_string(c: *mut c_void, vr: *const u32, n: usize, v: *mut *const c_char) -> c_int {
    let (m, vr, v) =
        unsafe { (&*(c as *mut Mock), std::slice::from_raw_parts(vr, n), std::slice::from_raw_parts_mut(v, n)) };
    for (r, o) in vr.iter().zip(v.iter_mut()) {
        if *r != 4 {
            return 3;
        }
        *o = m.mode.as_ptr();
    }
    0
}
unsafe extern "C" fn do_step(c: *mut c_void, t: f64, h: f64, no_set_prior: c_int) -> c_int {
    note(format!("do_step t={t} h={h} noSetFMUStatePriorToCurrentPoint={no_set_prior}"));
    let m = unsafe { &mut *(c as *mut Mock) };
    m.y += (m.k * m.u - m.y) * (1.0 - (-h / m.tau).exp());
    0
}

const XML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<fmiModelDescription fmiVersion="2.0" modelName="mock lag" guid="{mock-guid}">
  <CoSimulation modelIdentifier="mock_lag"/>
  <DefaultExperiment startTime="0" stopTime="40" stepSize="0.5" tolerance="1e-6"/>
  <ModelVariables>
    <ScalarVariable name="u" valueReference="0" causality="input" variability="continuous"><Real start="0"/></ScalarVariable>
    <ScalarVariable name="y" valueReference="1" causality="output" variability="continuous"><Real/></ScalarVariable>
    <ScalarVariable name="tau" valueReference="2" causality="parameter" variability="fixed"><Real start="1" unit="s"/></ScalarVariable>
    <ScalarVariable name="k" valueReference="3" causality="parameter" variability="fixed"><Real start="1"/></ScalarVariable>
    <ScalarVariable name="mode" valueReference="4" causality="parameter" variability="fixed"><String start="lag"/></ScalarVariable>
  </ModelVariables>
</fmiModelDescription>"#;

fn api() -> Fmi2Api {
    Fmi2Api {
        instantiate,
        free_instance,
        setup_experiment,
        enter_initialization_mode: enter_init,
        exit_initialization_mode: exit_init,
        terminate,
        set_real,
        get_real,
        set_integer,
        set_boolean,
        set_string,
        get_string,
        do_step,
    }
}

#[test]
fn importer_calls_the_fmi2_functions_in_order_with_the_right_arguments() {
    CALLS.lock().unwrap().clear();
    let md = ModelDescription::parse(XML).unwrap();
    assert_eq!(md.version, FmiVersion::V2);
    let uri = path_to_file_uri(Path::new("/tmp/my fmu/resources"));
    assert_eq!(uri, "file:///tmp/my%20fmu/resources");
    assert_eq!(file_uri_to_path(&uri), Path::new("/tmp/my fmu/resources"));
    let slave = Fmi2Slave::new(api(), None, "inst", &md.guid, &uri).unwrap();
    let (stop, tol) = (md.stop_time, md.tolerance);
    let mut unit = FmuUnit::from_slave(md, Box::new(slave));
    unit.begin(0.0, stop, tol).unwrap();
    unit.set_start_values("tau=4; k=2; mode=lag").unwrap();
    unit.exit_initialization().unwrap();
    let (u, y) = (unit.real_vr("u").unwrap(), unit.real_vr("y").unwrap());
    unit.set_reals(&[u], &[3.0]).unwrap();
    let mut t = 0.0;
    for _ in 0..40 {
        unit.do_step(t, 0.5).unwrap();
        t += 0.5;
    }
    // y(20) = k u (1 - exp(-t/tau)) with k u = 6, tau = 4
    let got = unit.get_reals(&[y]).unwrap()[0];
    assert!((got - 6.0 * (1.0 - (-5.0f64).exp())).abs() < 1e-9, "{got}");
    let mode_vr = unit.variable("mode").unwrap().vr;
    assert_eq!(unit.get_strings(&[mode_vr]).unwrap(), vec!["lag".to_string()]);
    assert!(unit.set_named("y", "1").is_err(), "the mock refuses to set an output (status error)");
    unit.terminate().unwrap();
    drop(unit);

    let calls = CALLS.lock().unwrap().clone();
    assert_eq!(
        calls[0], "instantiate inst type=1 guid={mock-guid} res=file:///tmp/my%20fmu/resources alloc=true free=true",
        "Co-Simulation instance, GUID and resource location"
    );
    assert_eq!(calls[1], "setup tol=1:0.000001 start=0 stop=1:40");
    assert_eq!(calls[2], "enter_init");
    assert_eq!(calls[3], "set_real [2] [4.0]");
    assert_eq!(calls[4], "set_real [3] [2.0]");
    assert_eq!(calls[5], "set_string 4 lag");
    assert_eq!(calls[6], "exit_init");
    assert_eq!(calls[7], "set_real [0] [3.0]");
    assert_eq!(calls[8], "do_step t=0 h=0.5 noSetFMUStatePriorToCurrentPoint=1");
    assert!(calls.iter().filter(|c| c.starts_with("do_step")).count() == 40);
    let tail = &calls[calls.len() - 2..];
    assert_eq!(tail, ["terminate", "free"], "terminated once, then freed: {tail:?}");
}
