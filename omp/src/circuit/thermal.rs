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
    /// temperature imposed by a thermal network wired to the component's heat port: the node does
    /// not integrate its own temperature, the losses since the last read are collected in `e_step`
    pub ext: bool,
    pub e_step: f64,
}

impl Heat {
    /// `dt0`: initial temperature rise above the ambient [K] (the ambient is added by [`Heat::init`]).
    pub fn new(c: f64, rth: f64, tc: f64, t_ref: f64, dt0: f64) -> Heat {
        Heat { c, rth, tc, t_ref, t: dt0, t_max: dt0, p: 0.0, e: 0.0, ext: false, e_step: 0.0 }
    }

    /// Places the node at the ambient temperature plus its initial rise.
    pub fn init(&mut self, t_amb: f64) {
        self.t += t_amb;
        self.t_max = self.t;
    }

    /// Resistance multiplier at the current temperature (kept positive).
    pub fn factor(&self) -> f64 {
        (1.0 + self.tc * (self.t - self.t_ref)).max(0.05)
    }

    /// Temperature imposed from outside (thermal network) [°C].
    pub fn set_temp(&mut self, t: f64) {
        self.t = t.min(T_CEIL);
        self.t_max = self.t_max.max(self.t);
    }

    /// Advances the node by `h` with the dissipated power `p` [W] and returns the new resistance multiplier.
    pub fn step(&mut self, p: f64, h: f64, t_amb: f64) -> f64 {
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
        self.factor()
    }
}
