//! Online data assimilation: measured sensor streams correct a digital twin (EnKF / UKF of `crate::assimilate`).
//!
//! The filters live in `crate::assimilate`; this file codes against the two methods it needs ([`Filter`]), with `y`
//! the measurement vector and `r` the measurement error variances [unit of y squared], same length. Every
//! `crate::assimilate::Filter` (Kalman, EnKF / ETKF, UKF) implements [`Filter`]; an infinite variance (channel not
//! measured in this update) is passed to it as [`UNMEASURED_VARIANCE`], which gives that row a vanishing gain.
//!
//! # How a measurement stream is applied
//!
//! A client publishes `meas` frames (and optionally `r` frames with variances) addressing the *model output channels*
//! it measures (a thermocouple on the channel `Motor | Temperature`). The [`Assimilator`] is created with the list of
//! output channels the filter's measurement vector `y` consists of, in that order. Each plant step:
//!
//! 1. `filter.predict(dt)`;
//! 2. if at least one measurement arrived since the last update: `filter.update(&y, &r)` with the latest value of every
//!    measured channel in `y`, and `r[i]` the variance of the new measurement (the configured default when the message
//!    carries none). **Channels that did not get a new value in this update get `r[i] = f64::INFINITY`** (no
//!    information; their `y[i]` is the last value, 0 if there never was one), so asynchronous sensors with different
//!    rates need no special handling by the filter. A filter that cannot take an infinite variance must be wrapped.
//!
//! The corrected state estimate is read through the `readout` closure after the update and published as extra output
//! channels (`est | <name>`) at the end of every data frame; the twin itself (the Chrono / circuit model of the
//! [`super::runner::Plant`]) keeps running open loop, the filter estimates what the plant cannot measure and the
//! parameters it cannot know (typically with a reduced-order or lumped model inside the filter, so that the filter stays generic and
//! does not touch the plant; writing the estimate back into the full model is not done).

use super::codec::ChannelInfo;

/// The measurement-update interface of the assimilation filters (see the module documentation).
pub trait Filter {
    /// Propagates the state estimate and its covariance (or ensemble) over `dt` seconds.
    fn predict(&mut self, dt: f64);
    /// Corrects the estimate with measurements `y` of variances `r` (an infinite variance: not measured now).
    fn update(&mut self, y: &[f64], r: &[f64]);
    /// Sets the input of the filter's model held by the following `predict` calls (default: the model has none).
    fn set_input(&mut self, _u: &[f64]) {}
}

/// Finite stand-in for an infinite measurement variance (the filters of `crate::assimilate` need positive finite
/// variances): the Kalman gain of that row is of the order P / 1e150, i.e. zero, and no product overflows.
pub const UNMEASURED_VARIANCE: f64 = 1e150;

impl<T: crate::assimilate::Filter> Filter for T {
    fn predict(&mut self, dt: f64) {
        crate::assimilate::Filter::predict(self, dt);
    }

    fn update(&mut self, y: &[f64], r: &[f64]) {
        let r: Vec<f64> = r.iter().map(|&v| if v.is_finite() && v > 0.0 { v } else { UNMEASURED_VARIANCE }).collect();
        if let Err(e) = crate::assimilate::Filter::update(self, y, &r) {
            eprintln!("omp-stream: assimilation update skipped: {e}");
        }
    }

    fn set_input(&mut self, u: &[f64]) {
        crate::assimilate::Filter::set_input(self, u);
    }
}

/// What the stream runner needs from an assimilation filter; object safe. [`Assimilator`] implements it for a [`Filter`].
pub trait Assimilate: Send {
    /// The extra output channels (state estimates) appended to every data frame.
    fn estimate_info(&self) -> Vec<ChannelInfo>;
    /// A measurement of plant output channel `plant_out`; `var` overrides the default variance for this value. `false`:
    /// the channel is not one the filter measures (or the value is not finite) and the value was ignored.
    fn measure(&mut self, plant_out: usize, value: f64, var: Option<f64>) -> bool;
    /// Sets the default variance of the measurement of plant output channel `plant_out`; `false` if not measured.
    fn set_variance(&mut self, plant_out: usize, var: f64) -> bool;
    /// One plant step of `dt`: predict, and update if measurements arrived.
    fn step(&mut self, dt: f64);
    /// Current estimate, [`Assimilate::estimate_info`] long.
    fn estimate(&self) -> Vec<f64>;
    /// Number of updates done.
    fn updates(&self) -> u64;
    /// Plant output channels the filter's model takes as its input `u` (empty: none; the runner then does not sample
    /// the plant for it).
    fn input_channels(&self) -> &[usize] {
        &[]
    }
    /// The plant outputs of the step just taken (called before [`Assimilate::step`] when
    /// [`Assimilate::input_channels`] is not empty).
    fn plant_sample(&mut self, _y: &[f64]) {}
}

type Readout<F> = Box<dyn Fn(&F) -> Vec<f64> + Send>;

/// Connects a [`Filter`] to the measurement frames of the stream.
pub struct Assimilator<F: Filter + Send> {
    filter: F,
    /// plant output channel of every entry of the measurement vector
    channels: Vec<usize>,
    y: Vec<f64>,
    r_default: Vec<f64>,
    r_new: Vec<Option<f64>>,
    fresh: Vec<bool>,
    info: Vec<ChannelInfo>,
    readout: Readout<F>,
    updates: u64,
    /// plant output channels forming the model input `u`
    inputs: Vec<usize>,
}

impl<F: Filter + Send> Assimilator<F> {
    /// `channels`: plant output indices forming the measurement vector `y` of the filter; `r_default`: their default
    /// variances; `info` / `readout`: names of the published estimate channels and the function reading them from the
    /// filter.
    pub fn new(
        filter: F,
        channels: Vec<usize>,
        r_default: Vec<f64>,
        info: Vec<ChannelInfo>,
        readout: impl Fn(&F) -> Vec<f64> + Send + 'static,
    ) -> Result<Self, String> {
        if channels.len() != r_default.len() {
            return Err(format!("{} measured channels but {} default variances", channels.len(), r_default.len()));
        }
        if let Some(bad) = r_default.iter().find(|r| !(r.is_finite() && **r > 0.0)) {
            return Err(format!("measurement variances must be positive and finite, got {bad}"));
        }
        let n = channels.len();
        Ok(Assimilator {
            filter,
            channels,
            y: vec![0.0; n],
            r_default,
            r_new: vec![None; n],
            fresh: vec![false; n],
            info,
            readout: Box::new(readout),
            updates: 0,
            inputs: vec![],
        })
    }

    /// Plant output channels fed to the filter's model as its input `u` at every step.
    pub fn with_inputs(mut self, inputs: Vec<usize>) -> Self {
        self.inputs = inputs;
        self
    }

    /// The wrapped filter (to read its state).
    pub fn filter(&self) -> &F {
        &self.filter
    }

    fn slot(&self, plant_out: usize) -> Option<usize> {
        self.channels.iter().position(|&c| c == plant_out)
    }
}

impl<F: Filter + Send> Assimilate for Assimilator<F> {
    fn estimate_info(&self) -> Vec<ChannelInfo> {
        self.info.clone()
    }

    fn measure(&mut self, plant_out: usize, value: f64, var: Option<f64>) -> bool {
        let Some(i) = self.slot(plant_out) else { return false };
        if !value.is_finite() {
            // a sensor drop-out is not information
            return false;
        }
        self.y[i] = value;
        self.r_new[i] = var.filter(|v| v.is_finite() && *v > 0.0);
        self.fresh[i] = true;
        true
    }

    fn set_variance(&mut self, plant_out: usize, var: f64) -> bool {
        match self.slot(plant_out) {
            Some(i) if var.is_finite() && var > 0.0 => {
                self.r_default[i] = var;
                true
            }
            _ => false,
        }
    }

    fn step(&mut self, dt: f64) {
        self.filter.predict(dt);
        if self.fresh.iter().any(|&f| f) {
            let r: Vec<f64> = (0..self.y.len())
                .map(|i| if self.fresh[i] { self.r_new[i].unwrap_or(self.r_default[i]) } else { f64::INFINITY })
                .collect();
            self.filter.update(&self.y, &r);
            self.fresh.iter_mut().for_each(|f| *f = false);
            self.r_new.iter_mut().for_each(|v| *v = None);
            self.updates += 1;
        }
    }

    fn estimate(&self) -> Vec<f64> {
        (self.readout)(&self.filter)
    }

    fn updates(&self) -> u64 {
        self.updates
    }

    fn input_channels(&self) -> &[usize] {
        &self.inputs
    }

    fn plant_sample(&mut self, y: &[f64]) {
        if self.inputs.is_empty() {
            return;
        }
        let u: Vec<f64> = self.inputs.iter().map(|&i| y.get(i).copied().unwrap_or(0.0)).collect();
        self.filter.set_input(&u);
    }
}

/// Index of a plant output channel by name (exact, then ignoring case and spaces around `|`).
fn find_channel(outputs: &[ChannelInfo], name: &str) -> Option<usize> {
    let norm = |s: &str| s.split('|').map(|p| p.trim().to_lowercase()).collect::<Vec<String>>().join("|");
    outputs.iter().position(|c| c.name == name).or_else(|| {
        let n = norm(name);
        outputs.iter().position(|c| norm(&c.name) == n)
    })
}

/// Builds the assimilation of an `omp-stream --assimilate` configuration for a plant with the output channels
/// `outputs`: the filter of [`crate::assimilate::config::build`], the measured and input channels bound by name, and
/// the published estimates: every state (`<name>`, `<name> std`) and, for a ROM model, every ROM output.
pub fn from_config(
    cfg: &crate::assimilate::config::AssimConfig,
    outputs: &[ChannelInfo],
) -> Result<Box<dyn Assimilate>, String> {
    let bind = |names: &[String], what: &str| -> Result<Vec<usize>, String> {
        names
            .iter()
            .map(|n| {
                find_channel(outputs, n).ok_or_else(|| {
                    format!("{what} channel '{n}' is not an output of the model (omp-stream --list shows them)")
                })
            })
            .collect()
    };
    let measured = bind(&cfg.measured, "measured")?;
    let inputs = bind(&cfg.inputs, "input")?;
    let built = crate::assimilate::config::build(cfg)?;
    let mut info: Vec<ChannelInfo> = vec![];
    for n in &built.state_names {
        info.push(ChannelInfo::new(n.clone(), ""));
    }
    for n in &built.state_names {
        info.push(ChannelInfo::new(format!("{n} std"), ""));
    }
    for (n, u) in &built.rom_outputs {
        info.push(ChannelInfo::new(n.clone(), u.clone()));
    }
    let rom = built.rom.clone();
    let readout = move |f: &Box<dyn crate::assimilate::Filter>| -> Vec<f64> {
        let x = crate::assimilate::Filter::mean(f.as_ref()).to_vec();
        let mut v = x.clone();
        v.extend(crate::assimilate::Filter::std(f.as_ref()));
        if let Some(r) = rom.as_ref() {
            v.extend(r.outputs(&x));
        }
        v
    };
    let a = Assimilator::new(built.filter, measured, cfg.r.clone(), info, readout)?.with_inputs(inputs);
    Ok(Box::new(a))
}
