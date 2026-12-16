//! Development dump of a multi-dimensional nozzle run (environment variable `OMP_NOZZLE_DUMP=<dir>`), so that
//! another implementation of the solver (a GPU port) can replay it open-loop and compare. Off when the variable is
//! unset or empty. Layout:
//!
//! `<dir>/<component>_c<case>/` with little-endian raw arrays without headers (grid, initial and final state),
//! `header.json` (sizes, scheme constants, mechanism thermodynamics), `steps.jsonl` (one line per study step: the
//! boundary conditions of the network), `final.json` (totals of the run).

use super::grid::{BND, Bc, Grid, IDX, NBR};
use super::solver::{Acc, Ambient, Inflow, Solver};
use crate::gas::thermo::{Mech, RU};
use serde_json::{Value, json};
use std::io::Write;
use std::path::PathBuf;

/// Version of the dump format.
pub const FORMAT: u32 = 1;

/// Code of a boundary condition in `b_kind.u8`.
fn bc_code(b: Bc) -> u8 {
    match b {
        Bc::Inlet => 0,
        Bc::Wall => 1,
        Bc::Outlet => 2,
        Bc::Wedge => 3,
        Bc::Base => 4,
        Bc::Far => 5,
    }
}

fn f64s(v: impl Iterator<Item = f64>) -> Vec<u8> {
    v.flat_map(|x| x.to_le_bytes()).collect()
}

fn u32s(v: impl Iterator<Item = u32>) -> Vec<u8> {
    v.flat_map(|x| x.to_le_bytes()).collect()
}

/// An open dump of one nozzle of one case.
pub struct Dump {
    root: PathBuf,
    dir: Option<PathBuf>,
    steps: Option<std::fs::File>,
    failed: bool,
    /// totals of the boundary integrals over the run (computed sector, not multiplied by `rev`)
    tot: Acc,
    retries: usize,
    flow_steps: usize,
}

impl Dump {
    /// The dump when `OMP_NOZZLE_DUMP` names a directory.
    pub fn from_env() -> Option<Dump> {
        let root = std::env::var_os("OMP_NOZZLE_DUMP").filter(|v| !v.is_empty())?;
        Some(Dump {
            root: root.into(),
            dir: None,
            steps: None,
            failed: false,
            tot: Acc::default(),
            retries: 0,
            flow_steps: 0,
        })
    }

    pub fn started(&self) -> bool {
        self.dir.is_some() || self.failed
    }

    fn fail(&mut self, what: &str, e: impl std::fmt::Display) {
        if !self.failed {
            eprintln!("nozzle_fv dump: {what}: {e} (dump stopped)");
        }
        self.failed = true;
        self.steps = None;
    }

    fn write(&mut self, name: &str, bytes: &[u8]) {
        if self.failed {
            return;
        }
        if let Some(d) = &self.dir {
            if let Err(e) = std::fs::write(d.join(name), bytes) {
                self.fail(name, e);
            }
        }
    }

    /// Creates `<root>/<comp>_c<case>` (the next free index if it exists) and writes the grid, the state at the
    /// start of the first study step and the header.
    pub fn start(&mut self, comp: &str, case: usize, s: &Solver, mut header: Value) {
        if self.started() {
            return;
        }
        let safe: String =
            comp.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect();
        if let Err(e) = std::fs::create_dir_all(&self.root) {
            return self.fail("create the dump directory", e);
        }
        let mut k = case;
        let dir = loop {
            let d = self.root.join(format!("{safe}_c{k}"));
            match std::fs::create_dir(&d) {
                Ok(()) => break d,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && k < case + 1000 => k += 1,
                Err(e) => return self.fail("create the case directory", e),
            }
        };
        self.dir = Some(dir.clone());
        let g: &Grid = &s.g;
        self.write("vol.f64", &f64s(g.vol.iter().copied()));
        self.write("cen.f64", &f64s(g.cen.iter().flatten().copied()));
        self.write("h.f64", &f64s(g.h.iter().copied()));
        self.write("lsq.f64", &f64s(g.lsq.iter().flatten().copied()));
        self.write("f_own.u32", &u32s(g.f_own.iter().copied()));
        self.write("f_nb.u32", &u32s(g.f_nb.iter().copied()));
        self.write("f_a.f64", &f64s(g.f_a.iter().flatten().copied()));
        self.write("f_c.f64", &f64s(g.f_c.iter().flatten().copied()));
        self.write("b_own.u32", &u32s(g.b_own.iter().copied()));
        self.write("b_kind.u8", &g.b_kind.iter().map(|b| bc_code(*b)).collect::<Vec<u8>>());
        self.write("b_a.f64", &f64s(g.b_a.iter().flatten().copied()));
        self.write("b_c.f64", &f64s(g.b_c.iter().flatten().copied()));
        self.write("cf_ptr.u32", &u32s(g.cf_ptr.iter().copied()));
        self.write("cf.u32", &u32s(g.cf.iter().copied()));
        let exit: &[u32] = g.station.get(g.ni).map(|v| v.as_slice()).unwrap_or(&[]);
        self.write("station_exit.u32", &u32s(exit.iter().copied()));
        self.write("u0.f64", &f64s(s.u.iter().copied()));
        self.write("t0.f64", &f64s(s.t.iter().copied()));
        if let Value::Object(m) = &mut header {
            m.insert("case".into(), json!(case));
            m.insert("dir_index".into(), json!(k));
        }
        match serde_json::to_string_pretty(&header) {
            Ok(t) => self.write("header.json", t.as_bytes()),
            Err(e) => self.fail("header.json", e),
        }
        if !self.failed {
            match std::fs::File::create(dir.join("steps.jsonl")) {
                Ok(f) => self.steps = Some(f),
                Err(e) => self.fail("steps.jsonl", e),
            }
        }
    }

    /// One line of `steps.jsonl`: the boundary conditions of a study step.
    pub fn step(&mut self, t: f64, dt: f64, inflow: &Inflow, amb: &Ambient, v_cap: f64, t_cap: f64) {
        let line = json!({
            "t": t,
            "dt": dt,
            "inflow": {"p0": inflow.p0, "t0": inflow.t0, "y": inflow.y},
            "ambient": {"p": amb.p, "t": amb.t, "y": amb.y, "vel": amb.vel, "asym": amb.asym, "dir": amb.dir, "push": amb.push},
            "v_cap": v_cap,
            "t_cap": t_cap,
        });
        let r = match self.steps.as_mut() {
            Some(f) => writeln!(f, "{line}"),
            None => Ok(()),
        };
        if let Err(e) = r {
            self.fail("steps.jsonl", e);
        }
    }

    /// Adds the boundary integrals of a study step to the totals.
    pub fn add(&mut self, acc: &Acc) {
        let t = &mut self.tot;
        t.t += acc.t;
        t.m_in += acc.m_in;
        t.m_out += acc.m_out;
        t.h_out += acc.h_out;
        t.m_far += acc.m_far;
        t.h_far += acc.h_far;
        for d in 0..3 {
            t.force[d] += acc.force[d];
            t.moment[d] += acc.moment[d];
            t.exit[d] += acc.exit[d];
        }
        self.retries += acc.retries;
        self.flow_steps += acc.steps;
    }

    /// `final.json`, `u_final.f64`, `t_final.f64` at the end of the run.
    pub fn finish(&mut self, s: &Solver, mut extra: Value) {
        if self.dir.is_none() || self.failed {
            return;
        }
        self.write("u_final.f64", &f64s(s.u.iter().copied()));
        self.write("t_final.f64", &f64s(s.t.iter().copied()));
        let t = &self.tot;
        let v = json!({
            "flow_steps": self.flow_steps,
            "retries": self.retries,
            "flow_time": t.t,
            "units": "boundary integrals and mass of the computed sector (multiply by rev of header.json for the full nozzle); time integrals over the run [kg], [J], [N s], [N m s]",
            "acc": {"m_in": t.m_in, "m_out": t.m_out, "h_out": t.h_out, "force": t.force, "moment": t.moment, "exit": t.exit, "m_far": t.m_far, "h_far": t.h_far},
            "mass": s.mass(),
            "floored": s.floored,
            "capped": s.capped,
            "precision": prec_name(s),
            "fixed_audit": s.fixed_audit().map(|(dm, de, sm, se, em)| json!({"mass_residual_units": dm.to_string(), "energy_residual_units": de.to_string(), "s_mass": sm, "s_energy": se, "energy_changed_in_cells": em})),
        });
        if let (Value::Object(m), Value::Object(e)) = (&mut extra, v) {
            m.extend(e);
        }
        match serde_json::to_string_pretty(&extra) {
            Ok(txt) => self.write("final.json", txt.as_bytes()),
            Err(e) => self.fail("final.json", e),
        }
        self.steps = None;
    }
}

/// Name of the precision mode of the solver (`OMP_NOZZLE_PREC`).
pub fn prec_name(s: &Solver) -> &'static str {
    match (s.prec.fixed, s.prec.work, s.prec.state) {
        (true, _, _) => "fixed",
        (false, false, _) => "f64",
        (false, true, true) => "f32",
        (false, true, false) => "mixed",
    }
}

/// The mechanism thermodynamics as `Mech` holds it.
pub fn thermo_json(mech: &Mech) -> Value {
    let (breaks, coef, inv_w) = mech.tables();
    json!({
        "file": mech.file,
        "phase": mech.phase,
        "RU": RU,
        "species": mech.names(),
        "W": mech.species.iter().map(|s| s.w).collect::<Vec<f64>>(),
        "inv_w": inv_w,
        "breaks": breaks,
        "coef": coef,
        "coef_layout": "coef[interval][species][9] = a / W (NASA-9 form, per kg): cp = RU (a0/T^2 + a1/T + a2 + a3 T + a4 T^2 + a5 T^3 + a6 T^4); h = RU (-a0/T + a1 ln T + a2 T + a3 T^2/2 + a4 T^3/3 + a5 T^4/4 + a6 T^5/5 + a7) (with the heat of formation); s0 = RU (-a0/(2 T^2) - a1/T + a2 ln T + a3 T + a4 T^2/2 + a5 T^3/3 + a6 T^4/4 + a8); interval i holds T <= breaks[i] (the last interval everything above); mixture: coefficients sum_k Y_k coef[i][k], R = RU sum_k Y_k inv_w[k]; e = h - R T",
    })
}

/// Bit layout of `cf.u32`.
pub fn bits_json() -> Value {
    json!({"BND": BND, "NBR": NBR, "IDX": IDX, "meaning": "cf entry: face index = e & IDX; BND set: boundary face (index into b_*), else interior face; NBR set: the cell is the neighbour (f_nb) of the interior face, else its owner"})
}
