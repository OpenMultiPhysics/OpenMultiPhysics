//! Lumped thermal node of an electrically heated component (resistor, inductor winding, motor winding).
//!
//! The dissipated electrical power `P` heats a thermal mass `C` that loses heat to the ambient through
//! a thermal resistance `R_th`:  C·dT/dt = P − (T − T_amb)/R_th.  The node is advanced with the exact
//! exponential solution for the power of the step, so any step size is stable.  The copper / resistive
//! element value follows the temperature, R(T) = R_ref·(1 + α·(T − T_ref)), which closes the
//! electro-thermal loop (positive α: self-limiting heater, negative α: NTC, thermal runaway possible).

/// Hard ceiling of the node temperature [°C] (keeps a runaway case finite).
pub const T_CEIL: f64 = 1500.0;

#[derive(Clone, Copy, Debug)]
pub struct Heat {
    /// heat capacity [J/K]
    pub c: f64,
    /// thermal resistance to ambient [K/W]
    pub rth: f64,
    /// relative temperature coefficient of the resistance [1/K]
    pub tc: f64,
    /// temperature at which the nominal resistance applies [°C]
    pub t_ref: f64,
    /// current temperature [°C]
    pub t: f64,
    /// peak temperature [°C]
    pub t_max: f64,
    /// last dissipated power [W]
    pub p: f64,
    /// dissipated heat energy [J]
    pub e: f64,
    /// temperature imposed by a thermal network wired to the component's heat interface: the node does
    /// not integrate its own temperature, the losses since the last read are collected in `e_step`
    pub ext: bool,
    pub e_step: f64,
    /// thermistor B constant [K]: R = R_ref·exp(B·(1/T − 1/T_ref)) instead of the linear law (0: linear)
    pub beta: f64,
    /// thermostat: the resistance switches between two values with the temperature (hysteresis)
    pub hyst: Option<Hyst>,
}

/// Switching law of a thermostat (bimetal switch, thermal cut-out): contacts closed (factor `f_on`) or open
/// (`f_off`) with a hysteresis band between the lower and the upper switching temperature [°C].
#[derive(Clone, Copy, Debug)]
pub struct Hyst {
    pub t_lo: f64,
    pub t_hi: f64,
    /// true: the contacts open above `t_hi` and close again below `t_lo` (heating control, cut-out);
    /// false: they close above `t_hi` and open below `t_lo` (cooling / fan control)
    pub open_on_rise: bool,
    /// manual reset: once open, the contacts stay open (one-shot cut-out)
    pub latch: bool,
    pub closed: bool,
    pub f_on: f64,
    pub f_off: f64,
    /// number of switching operations
    pub ops: u64,
    /// the run has started (first step taken): state changes before that are the initialization of the contacts to the
    /// starting temperature and are not counted as switching operations
    pub live: bool,
}

impl Hyst {
    /// Updates the contact state at the temperature `t` [°C].
    pub fn update(&mut self, t: f64) {
        let was = self.closed;
        if self.open_on_rise {
            if self.closed && t >= self.t_hi {
                self.closed = false;
            } else if !self.closed && t <= self.t_lo && !self.latch {
                self.closed = true;
            }
        } else if self.closed && t <= self.t_lo {
            self.closed = false;
        } else if !self.closed && t >= self.t_hi {
            self.closed = true;
        }
        if was != self.closed && self.live {
            self.ops += 1;
        }
    }
}

impl Heat {
    /// `dt0`: initial temperature rise above the ambient [K] (the ambient is added by [`Heat::init`]).
    pub fn new(c: f64, rth: f64, tc: f64, t_ref: f64, dt0: f64) -> Heat {
        Heat { c, rth, tc, t_ref, t: dt0, t_max: dt0, p: 0.0, e: 0.0, ext: false, e_step: 0.0, beta: 0.0, hyst: None }
    }

    /// Places the node at the ambient temperature plus its initial rise.
    pub fn init(&mut self, t_amb: f64) {
        self.t += t_amb;
        self.t_max = self.t;
        if let Some(h) = &mut self.hyst {
            h.update(self.t);
        }
    }

    /// Resistance multiplier at the current temperature (kept positive).
    pub fn factor(&self) -> f64 {
        if let Some(h) = &self.hyst {
            return if h.closed { h.f_on } else { h.f_off };
        }
        if self.beta > 0.0 {
            const K0: f64 = 273.15;
            return (self.beta * (1.0 / (self.t + K0).max(1.0) - 1.0 / (self.t_ref + K0).max(1.0)))
                .exp()
                .clamp(1e-4, 1e4);
        }
        (1.0 + self.tc * (self.t - self.t_ref)).max(0.05)
    }

    /// Temperature imposed from outside (thermal network) [°C].
    pub fn set_temp(&mut self, t: f64) {
        self.t = t.min(T_CEIL);
        self.t_max = self.t_max.max(self.t);
        if let Some(h) = &mut self.hyst {
            h.update(self.t);
        }
    }

    /// Advances the node by `h` with the dissipated power `p` [W] and returns the new resistance multiplier.
    pub fn step(&mut self, p: f64, h: f64, t_amb: f64) -> f64 {
        if let Some(hy) = &mut self.hyst {
            hy.live = true;
        }
        self.p = p;
        self.e += p * h;
        if self.ext {
            self.e_step += p * h;
            return self.factor();
        }
        let rth = self.rth.max(1e-9);
        let t_ss = t_amb + p * rth;
        let tau = (rth * self.c).max(1e-12);
        let a = (-h / tau).exp();
        self.t = (t_ss + (self.t - t_ss) * a).min(T_CEIL);
        self.t_max = self.t_max.max(self.t);
        if let Some(h) = &mut self.hyst {
            h.update(self.t);
        }
        self.factor()
    }
}
