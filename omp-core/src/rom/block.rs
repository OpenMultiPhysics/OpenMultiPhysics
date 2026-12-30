//! Runtime of a reduced-order model inside the 0D/1D signal graph (the `ctl_rom` control block):
//! wired inputs drive the reduced system, its outputs (or, for a field ROM, selected field values at
//! the parameters given by the inputs) leave on the output interfaces (`out1`, `out2`, ...).
//!
//! * dynamic ROM (`RomFile::System`): `x̂` advances over every sample interval with the inputs held
//!   (zero-order hold), outputs `y = y₀ + C x̂ + D u` at the new instant;
//! * field ROM (`RomFile::Field`): static map from the inputs (the design parameters, in the order of the
//!   ROM) to the field values at the degrees of freedom `probe` (`out1..`), plus their standard deviation
//!   when asked.

use super::field_rom::FieldRom;
use super::io::{RomFile, from_bytes, read_gz_json};
use super::opinf::ReducedSystem;
use super::pino::PinoModel;
use std::path::{Path, PathBuf};

/// Most input and output interfaces of a `ctl_rom` block.
pub const ROM_BLOCK_INTERFACES: usize = 6;

/// Finds a ROM file: as given, or relative to the folder in `OMP_ROM_DIR`.
pub fn resolve_rom_path(spec: &str) -> Result<PathBuf, String> {
    let p = PathBuf::from(spec.trim());
    if p.exists() {
        return Ok(p);
    }
    if let Ok(dir) = std::env::var("OMP_ROM_DIR") {
        let q = Path::new(&dir).join(spec.trim());
        if q.exists() {
            return Ok(q);
        }
    }
    Err(format!(
        "ROM file '{}' not found (a relative path is looked up in the working folder and in OMP_ROM_DIR)",
        spec.trim()
    ))
}

#[derive(Clone, Debug)]
enum Inner {
    System { sys: ReducedSystem, x: Vec<f64>, started: bool },
    Field { rom: Box<FieldRom>, probes: Vec<usize>, with_std: bool },
    Pino { rom: Box<PinoModel>, probes: Vec<usize> },
}

/// A loaded ROM stepped by the signal graph.
#[derive(Clone, Debug)]
pub struct RomBlock {
    inner: Inner,
    pub n_in: usize,
    pub out_names: Vec<String>,
    pub out_units: Vec<String>,
}

impl RomBlock {
    /// Loads `file`. `probes`: field degrees of freedom for a field ROM (`"12; 40; 977"`, empty: the
    /// first [`ROM_BLOCK_INTERFACES`] values); `with_std`: a field ROM also emits the standard deviation of
    /// every probe (on the following output interfaces).
    pub fn load(file: &str, probes: &str, with_std: bool) -> Result<RomBlock, String> {
        let path = resolve_rom_path(file)?;
        Self::from_rom_file(read_gz_json(&path)?, probes, with_std)
    }

    /// From the JSON of a ROM stored in the model (the JSON text of a .omprom file); `probes` and
    /// `with_std` as in [`RomBlock::load`].
    pub fn load_embedded(data: &str, probes: &str, with_std: bool) -> Result<RomBlock, String> {
        if data.trim().is_empty() {
            return Err("no embedded ROM: set 'Embedded ROM (JSON)' or use a ROM file".into());
        }
        Self::from_rom_file(from_bytes(data.trim().as_bytes())?, probes, with_std)
    }

    /// From a ROM of either type.
    pub fn from_rom_file(rf: RomFile, probes: &str, with_std: bool) -> Result<RomBlock, String> {
        match rf {
            RomFile::System(sys) => Self::from_system(sys),
            RomFile::Field(f) => {
                let rom = FieldRom::from_file(f)?;
                let probes = parse_probes(probes, rom.n_dof())?;
                Self::from_field(rom, probes, with_std)
            }
            RomFile::Pino(pf) => {
                let rom = PinoModel::from_file(pf)?;
                let n_dof = rom.grid().len() * rom.config().out_channels;
                let probes = parse_probes(probes, n_dof)?;
                Self::from_pino(rom, probes)
            }
        }
    }

    /// From a reduced system.
    pub fn from_system(sys: ReducedSystem) -> Result<RomBlock, String> {
        if sys.m > ROM_BLOCK_INTERFACES || sys.outputs.c.rows > ROM_BLOCK_INTERFACES {
            return Err(format!(
                "a ctl_rom block has at most {ROM_BLOCK_INTERFACES} inputs and outputs (the ROM has {} inputs, {} outputs)",
                sys.m, sys.outputs.c.rows
            ));
        }
        let out_names = sys.outputs.names.clone();
        let out_units =
            (0..sys.outputs.c.rows).map(|k| sys.outputs.units.get(k).cloned().unwrap_or_default()).collect();
        let x = sys.x0.clone();
        Ok(RomBlock { n_in: sys.m, out_names, out_units, inner: Inner::System { sys, x, started: false } })
    }

    /// From a field ROM with probe degrees of freedom.
    pub fn from_field(rom: FieldRom, probes: Vec<usize>, with_std: bool) -> Result<RomBlock, String> {
        let n_out = probes.len() * if with_std { 2 } else { 1 };
        if rom.param_names().len() > ROM_BLOCK_INTERFACES || n_out > ROM_BLOCK_INTERFACES {
            return Err(format!(
                "a ctl_rom block has at most {ROM_BLOCK_INTERFACES} inputs and outputs (the ROM has {} parameters, {n_out} outputs)",
                rom.param_names().len()
            ));
        }
        let name = rom.meta().name.clone();
        let unit = rom.meta().unit.clone();
        let mut out_names: Vec<String> = probes.iter().map(|i| format!("{name}[{i}]")).collect();
        if with_std {
            out_names.extend(probes.iter().map(|i| format!("std {name}[{i}]")));
        }
        let out_units = vec![unit; out_names.len()];
        Ok(RomBlock {
            n_in: rom.param_names().len(),
            out_names,
            out_units,
            inner: Inner::Field { rom: Box::new(rom), probes, with_std },
        })
    }

    /// From a PINO neural operator ROM with probe degrees of freedom.
    pub fn from_pino(rom: PinoModel, probes: Vec<usize>) -> Result<RomBlock, String> {
        let n_in = rom.param_names().len().max(rom.config().in_channels);
        if n_in > ROM_BLOCK_INTERFACES || probes.len() > ROM_BLOCK_INTERFACES {
            return Err(format!(
                "a ctl_rom block has at most {ROM_BLOCK_INTERFACES} inputs and outputs (the PINO ROM has {n_in} inputs, {} outputs)",
                probes.len()
            ));
        }
        let name = rom.meta().name.clone();
        let unit = rom.meta().unit.clone();
        let out_names = probes.iter().map(|i| format!("{name}[{i}]")).collect();
        let out_units = vec![unit; probes.len()];
        Ok(RomBlock { n_in, out_names, out_units, inner: Inner::Pino { rom: Box::new(rom), probes } })
    }

    /// Sets the inputs of this instant, advances over `dt` [s] (time since the previous sample; the first
    /// call only evaluates) and returns the outputs.
    pub fn step(&mut self, dt: f64, u: &[f64]) -> Vec<f64> {
        match &mut self.inner {
            Inner::System { sys, x, started } => {
                let uu: Vec<f64> = (0..sys.m).map(|k| u.get(k).copied().unwrap_or(0.0)).collect();
                if *started && dt > 0.0 {
                    sys.step(x, &uu, dt);
                }
                *started = true;
                let y = sys.output(x, &uu);
                y.into_iter().map(|v| if v.is_finite() { v } else { 0.0 }).collect()
            }
            Inner::Field { rom, probes, with_std } => {
                let p: Vec<f64> = (0..rom.param_names().len())
                    .map(|k| u.get(k).copied().unwrap_or_else(|| rom.defaults()[k]))
                    .collect();
                let (f, s) = rom.predict(&p);
                let mut y: Vec<f64> = probes.iter().map(|&i| f[i]).collect();
                if *with_std {
                    y.extend(probes.iter().map(|&i| s.as_ref().map(|s| s[i]).unwrap_or(0.0)));
                }
                y
            }
            Inner::Pino { rom, probes } => {
                let n_in = rom.param_names().len().max(rom.config().in_channels);
                let p: Vec<f64> = (0..n_in)
                    .map(|k| {
                        u.get(k).copied().unwrap_or_else(|| {
                            rom.bounds().get(k).map(|&(lo, hi)| 0.5 * (lo + hi)).unwrap_or(0.0)
                        })
                    })
                    .collect();
                let (f, _) = rom.predict_from_params(&p);
                probes.iter().map(|&i| f.get(i).copied().unwrap_or(0.0)).collect()
            }
        }
    }

    /// Back to the initial state.
    pub fn reset(&mut self) {
        if let Inner::System { sys, x, started } = &mut self.inner {
            *x = sys.x0.clone();
            *started = false;
        }
    }
}

fn parse_probes(text: &str, n: usize) -> Result<Vec<usize>, String> {
    let items: Vec<&str> = text.split([';', ',', ' ', '\n']).map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
    if items.is_empty() {
        return Ok((0..n.min(ROM_BLOCK_INTERFACES)).collect());
    }
    items
        .iter()
        .map(|s| {
            let i: usize = s.parse().map_err(|_| format!("probe '{s}' is not a field index"))?;
            if i >= n {
                return Err(format!("probe {i} is outside the field ({n} values)"));
            }
            Ok(i)
        })
        .collect()
}
