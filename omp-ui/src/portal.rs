//! Typed DTOs and tolerant JSON parsers for the single-user local `omp-server` REST API (`/api/v1`).
//!
//! Shared between the browser front end (`omp-web`) and desktop/server tooling without pulling in
//! `omp-core`, `wgpu`, or any C++ library.

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const API: &str = "/api/v1";

fn str_of<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}

fn array<'a>(v: &'a Value, key: &str) -> &'a [Value] {
    v.get(key).and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[])
}

pub fn parse_json(bytes: &[u8]) -> Result<Value, String> {
    serde_json::from_slice(bytes).map_err(|e| format!("bad JSON from server: {e}"))
}

// ---------------------------------------------------------------- examples

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Example {
    pub id: String,
    pub name: String,
    pub topic: String,
    /// "3D · Basic · mechanics, circuit"
    pub info: String,
}

/// `GET /examples` -> `{"examples":[{id,name,topic,dim,complexity,physics:[..]}]}`, sorted by name.
pub fn examples(v: &Value) -> Vec<Example> {
    let mut out: Vec<Example> = array(v, "examples")
        .iter()
        .filter_map(|e| {
            let id = str_of(e, "id")?.to_owned();
            let physics: Vec<&str> = array(e, "physics").iter().filter_map(Value::as_str).collect();
            let info: Vec<String> = [
                str_of(e, "dim").unwrap_or("").to_owned(),
                str_of(e, "complexity").unwrap_or("").to_owned(),
                physics.join(", "),
            ]
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
            Some(Example {
                name: str_of(e, "name").unwrap_or(&id).to_owned(),
                topic: str_of(e, "topic").unwrap_or("").to_owned(),
                info: info.join(" \u{b7} "),
                id,
            })
        })
        .collect();
    out.sort_by_key(|e| e.name.to_lowercase());
    out
}

// ---------------------------------------------------------------- sessions + case parameters

/// Session summary: (id, name).
pub fn session(v: &Value) -> Option<(String, String)> {
    let id = str_of(v, "session")?.to_owned();
    Some((id, str_of(v, "name").unwrap_or("").to_owned()))
}

/// Study settings of a session summary (`study`: kind, t_end, dt, out_dt).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Study {
    pub kind: String,
    pub t_end: f64,
    pub dt: f64,
    pub out_dt: f64,
}

impl Study {
    /// True when this study kind uses time-stepping fields (`t_end`, `dt`, `out_dt`).
    pub fn is_time_stepping(&self) -> bool {
        self.kind.is_empty() || self.kind.eq_ignore_ascii_case("transient")
    }

    /// Human-readable label for the study kind.
    pub fn display_kind(&self) -> &str {
        match self.kind.to_ascii_lowercase().as_str() {
            "" | "transient" => "Transient (time domain)",
            "static" => "Static equilibrium",
            "modal" => "Modal analysis",
            "frequency" => "Frequency domain",
            "dcsweep" | "dc_sweep" => "DC sweep",
            "buckling" => "Linear buckling",
            _ => &self.kind,
        }
    }
}

pub fn study(v: &Value) -> Option<Study> {
    let s = v.get("study")?;
    let num = |k: &str| s.get(k).and_then(Value::as_f64).unwrap_or(0.0);
    Some(Study {
        kind: str_of(s, "kind").unwrap_or("").to_owned(),
        t_end: num("t_end"),
        dt: num("dt"),
        out_dt: num("out_dt"),
    })
}

/// Body of `PUT /sessions/{sid}/study` for the editable fields.
pub fn study_body(s: &Study) -> String {
    serde_json::json!({ "t_end": s.t_end, "dt": s.dt, "out_dt": s.out_dt }).to_string()
}

/// One case parameter with one value per case.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Param {
    pub name: String,
    pub unit: String,
    pub description: String,
    pub value: Values,
    pub server: Values,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Values {
    Num(Vec<f64>),
    /// Selected option per case and the options.
    Choice(Vec<String>, Vec<String>),
}

impl Param {
    pub fn dirty(&self) -> bool {
        self.value != self.server
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Params {
    pub params: Vec<Param>,
    pub cases: Vec<String>,
}

/// `GET /sessions/{sid}/params` -> `{params:[{name,unit,description,values}], choice_params:[{name,options,values}], cases:[{name}]}`.
/// Sorted by name.
pub fn params(v: &Value) -> Params {
    let mut params: Vec<Param> = array(v, "params")
        .iter()
        .filter_map(|p| {
            let vals: Vec<f64> = array(p, "values").iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect();
            let value = Values::Num(vals);
            Some(Param {
                name: str_of(p, "name")?.to_owned(),
                unit: str_of(p, "unit").unwrap_or("").to_owned(),
                description: str_of(p, "description").unwrap_or("").to_owned(),
                server: value.clone(),
                value,
            })
        })
        .collect();
    params.extend(array(v, "choice_params").iter().filter_map(|p| {
        let options: Vec<String> = array(p, "options").iter().filter_map(|o| o.as_str().map(str::to_owned)).collect();
        let vals: Vec<String> = array(p, "values").iter().filter_map(|o| o.as_str().map(str::to_owned)).collect();
        let value = Values::Choice(vals, options);
        Some(Param {
            name: str_of(p, "name")?.to_owned(),
            unit: String::new(),
            description: str_of(p, "description").unwrap_or("").to_owned(),
            server: value.clone(),
            value,
        })
    }));
    params.sort_by_key(|p| p.name.to_lowercase());
    let cases = array(v, "cases")
        .iter()
        .enumerate()
        .map(|(i, c)| str_of(c, "name").map(str::to_owned).unwrap_or_else(|| format!("Case {}", i + 1)))
        .collect();
    Params { params, cases }
}

/// Body of `PATCH /sessions/{sid}/params`: `{"set": {name: [one value per case]}}` for the edited parameters.
pub fn patch_body(ps: &[Param]) -> String {
    let set: serde_json::Map<String, Value> = ps
        .iter()
        .filter(|p| p.dirty())
        .map(|p| {
            let v = match &p.value {
                Values::Num(x) => Value::Array(
                    x.iter()
                        .map(|f| serde_json::Number::from_f64(*f).map(Value::Number).unwrap_or(Value::Null))
                        .collect(),
                ),
                Values::Choice(x, _) => Value::Array(x.iter().cloned().map(Value::String).collect()),
            };
            (p.name.clone(), v)
        })
        .collect();
    serde_json::json!({ "set": set }).to_string()
}

// ---------------------------------------------------------------- runs

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RunState {
    Running,
    Done,
    Failed,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunStatus {
    pub state: RunState,
    pub label: String,
    /// 0..1, `None` when absent.
    pub progress: Option<f32>,
    pub error: String,
    pub log_tail: Vec<String>,
}

/// `POST /sessions/{sid}/runs` -> `{"run":"r-..","state":"queued"}`.
pub fn run_id(v: &Value) -> Option<String> {
    str_of(v, "run").map(str::to_owned)
}

/// `GET /runs/{rid}` -> `{state, progress, cases:[{error}], log_tail, error}`. States: queued, running, done, failed, cancelled.
pub fn run_status(v: &Value) -> RunStatus {
    let label = str_of(v, "state").unwrap_or("running").to_owned();
    let state = match label.as_str() {
        "done" => RunState::Done,
        "failed" | "cancelled" => RunState::Failed,
        _ => RunState::Running,
    };
    let progress = v.get("progress").and_then(Value::as_f64).map(|p| p.clamp(0.0, 1.0) as f32);
    let mut errs: Vec<String> = Vec::new();
    if let Some(e) = str_of(v, "error") {
        errs.push(e.to_owned());
    }
    for c in array(v, "cases") {
        if let Some(e) = str_of(c, "error") {
            errs.push(format!("{}: {e}", str_of(c, "name").unwrap_or("case")));
        }
    }
    let log_tail = array(v, "log_tail").iter().filter_map(|l| l.as_str().map(str::to_owned)).collect();
    RunStatus { state, label, progress, error: errs.join("; "), log_tail }
}

// ---------------------------------------------------------------- results

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Channel {
    /// Index within the case, the key of the series endpoint.
    pub index: usize,
    pub component: String,
    pub name: String,
    pub unit: String,
    pub last: Option<f64>,
    pub min: Option<f64>,
    pub max: Option<f64>,
}

impl Channel {
    pub fn label(&self) -> String {
        if self.component.is_empty() { self.name.clone() } else { format!("{} | {}", self.component, self.name) }
    }
    pub fn label_unit(&self) -> String {
        if self.unit.is_empty() { self.label() } else { format!("{} [{}]", self.label(), self.unit) }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Metric {
    pub component: String,
    pub name: String,
    pub value: Option<f64>,
    pub unit: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CaseResult {
    pub index: usize,
    pub name: String,
    pub error: String,
    pub samples: u64,
    /// Sorted by label.
    pub channels: Vec<Channel>,
    pub metrics: Vec<Metric>,
}

/// `GET /runs/{rid}/results` -> `{cases:[{case,name,samples,error,channels:[{index,component,name,unit,final,min,max}],metrics:[...]}]}`.
pub fn results(v: &Value) -> Vec<CaseResult> {
    array(v, "cases")
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let mut channels: Vec<Channel> = array(c, "channels")
                .iter()
                .enumerate()
                .map(|(k, ch)| Channel {
                    index: ch.get("index").and_then(Value::as_u64).map(|x| x as usize).unwrap_or(k),
                    component: str_of(ch, "component").unwrap_or("").to_owned(),
                    name: str_of(ch, "name").unwrap_or("").to_owned(),
                    unit: str_of(ch, "unit").unwrap_or("").to_owned(),
                    last: ch.get("final").and_then(Value::as_f64),
                    min: ch.get("min").and_then(Value::as_f64),
                    max: ch.get("max").and_then(Value::as_f64),
                })
                .collect();
            channels.sort_by_key(|c| c.label().to_lowercase());
            let mut metrics: Vec<Metric> = array(c, "metrics")
                .iter()
                .map(|m| Metric {
                    component: str_of(m, "component").unwrap_or("").to_owned(),
                    name: str_of(m, "name").unwrap_or("").to_owned(),
                    value: m.get("value").and_then(Value::as_f64),
                    unit: str_of(m, "unit").unwrap_or("").to_owned(),
                })
                .collect();
            metrics.sort_by_key(|m| (m.component.to_lowercase(), m.name.to_lowercase()));
            CaseResult {
                index: c.get("case").and_then(Value::as_u64).map(|x| x as usize).unwrap_or(i),
                name: str_of(c, "name").unwrap_or("").to_owned(),
                error: str_of(c, "error").unwrap_or("").to_owned(),
                samples: c.get("samples").and_then(Value::as_u64).unwrap_or(0),
                channels,
                metrics,
            }
        })
        .collect()
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Series {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
}

/// `GET /runs/{rid}/cases/{case}/series?channels=..` -> `{time:[..], series:[{index, data:[..]}]}`; null samples become NaN.
pub fn series(v: &Value) -> Vec<(usize, Series)> {
    let floats = |a: &[Value]| -> Vec<f64> { a.iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect() };
    let time = floats(array(v, "time"));
    array(v, "series")
        .iter()
        .filter_map(|s| {
            let index = s.get("index")?.as_u64()? as usize;
            let y = floats(array(s, "data"));
            let n = time.len().min(y.len());
            Some((index, Series { x: time[..n].to_vec(), y: y[..n].to_vec() }))
        })
        .collect()
}

// ---------------------------------------------------------------- model check

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Issue {
    pub error: bool,
    #[allow(dead_code)]
    pub component: Option<u64>,
    pub text: String,
}

/// `GET /sessions/{sid}/check` -> `{errors, warnings, issues:[{error, component, text}]}`; errors first.
pub fn check(v: &Value) -> Vec<Issue> {
    let mut out: Vec<Issue> = array(v, "issues")
        .iter()
        .map(|i| Issue {
            error: i.get("error").and_then(Value::as_bool).unwrap_or(false),
            component: i.get("component").and_then(Value::as_u64),
            text: str_of(i, "text").unwrap_or("").to_owned(),
        })
        .collect();
    out.sort_by_key(|i| !i.error);
    out
}

// ---------------------------------------------------------------- curves

/// Curve entry of the case summary (`curves`); `index` is the key of the curves endpoint.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CurveInfo {
    pub index: usize,
    pub component: String,
    pub name: String,
    #[allow(dead_code)]
    pub x_name: String,
    #[allow(dead_code)]
    pub x_unit: String,
    pub unit: String,
}

impl CurveInfo {
    pub fn label(&self) -> String {
        let n =
            if self.component.is_empty() { self.name.clone() } else { format!("{} | {}", self.component, self.name) };
        if self.unit.is_empty() { n } else { format!("{n} [{}]", self.unit) }
    }
}

/// Curves of every case from `GET /runs/{rid}/results`, by case index, sorted by label.
pub fn curve_infos(v: &Value) -> Vec<(usize, Vec<CurveInfo>)> {
    array(v, "cases")
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let case = c.get("case").and_then(Value::as_u64).map(|x| x as usize).unwrap_or(i);
            let mut list: Vec<CurveInfo> = array(c, "curves")
                .iter()
                .enumerate()
                .map(|(k, x)| CurveInfo {
                    index: k,
                    component: str_of(x, "component").unwrap_or("").to_owned(),
                    name: str_of(x, "name").unwrap_or("").to_owned(),
                    x_name: str_of(x, "x_name").unwrap_or("").to_owned(),
                    x_unit: str_of(x, "x_unit").unwrap_or("").to_owned(),
                    unit: str_of(x, "unit").unwrap_or("").to_owned(),
                })
                .collect();
            list.sort_by_key(|c| c.label().to_lowercase());
            (case, list)
        })
        .collect()
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Curve {
    pub x_name: String,
    pub x_unit: String,
    pub name: String,
    pub unit: String,
    pub pts: Vec<[f64; 2]>,
    pub log_x: bool,
    pub log_y: bool,
}

/// `GET /runs/{rid}/cases/{case}/curves/{k}` -> `{x_name,x_unit,name,unit,x:[..],y:[..],log_x,log_y}`; non-finite points are dropped.
pub fn curve(v: &Value) -> Curve {
    let floats = |k: &str| -> Vec<f64> { array(v, k).iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect() };
    let (x, y) = (floats("x"), floats("y"));
    Curve {
        x_name: str_of(v, "x_name").unwrap_or("").to_owned(),
        x_unit: str_of(v, "x_unit").unwrap_or("").to_owned(),
        name: str_of(v, "name").unwrap_or("").to_owned(),
        unit: str_of(v, "unit").unwrap_or("").to_owned(),
        pts: x.iter().zip(&y).filter(|(a, b)| a.is_finite() && b.is_finite()).map(|(a, b)| [*a, *b]).collect(),
        log_x: v.get("log_x").and_then(Value::as_bool).unwrap_or(false),
        log_y: v.get("log_y").and_then(Value::as_bool).unwrap_or(false),
    }
}

// ---------------------------------------------------------------- model map

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MapComp {
    pub id: u64,
    pub kind: String,
    pub name: String,
    /// Box centre in canvas units.
    pub pos: [f32; 2],
    pub size: [f32; 2],
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelMap {
    pub comps: Vec<MapComp>,
    /// Polylines of the connections (canvas units): end point on `a`, control points, end point on `b`.
    pub wires: Vec<Vec<[f32; 2]>>,
    pub notes: Vec<([f32; 2], String)>,
}

fn pt(v: &Value) -> Option<[f32; 2]> {
    let a = v.as_array()?;
    Some([a.first()?.as_f64()? as f32, a.get(1)?.as_f64()? as f32])
}

/// Default box of a component on the model map.
const MAP_BOX: [f32; 2] = [76.0, 60.0];

/// `GET /sessions/{sid}/map`. Interface positions are not part of the answer, so a wire runs from the
/// centre of one component through its control points to the centre of the other, drawn under the boxes.
pub fn model_map(v: &Value) -> ModelMap {
    let comps: Vec<MapComp> = array(v, "components")
        .iter()
        .filter_map(|c| {
            Some(MapComp {
                id: c.get("id")?.as_u64()?,
                kind: str_of(c, "kind").unwrap_or("").to_owned(),
                name: str_of(c, "name").unwrap_or("").to_owned(),
                pos: pt(c.get("pos")?)?,
                size: c.get("size").and_then(pt).unwrap_or(MAP_BOX),
            })
        })
        .collect();
    let centre = |id: u64| comps.iter().find(|c| c.id == id).map(|c| c.pos);
    let wires = array(v, "connections")
        .iter()
        .filter_map(|w| {
            let id = |side: &str| w.get(side)?.get("comp")?.as_u64();
            let mut line = vec![centre(id("a")?)?];
            line.extend(array(w, "pts").iter().filter_map(pt));
            line.push(centre(id("b")?)?);
            Some(line)
        })
        .collect();
    let notes = array(v, "notes")
        .iter()
        .filter_map(|n| Some((pt(n.get("pos")?)?, str_of(n, "text").unwrap_or("").to_owned())))
        .collect();
    ModelMap { comps, wires, notes }
}
