use super::el_ev_charger::{charger, Load};
use crate::prelude::*;

/// The EV charger power stage with a constant-current load and a stepped output voltage setpoint 400 V → 1000 V → 150 V.
pub fn build() -> Project {
    let mut p = charger(
        "EV DC fast charger - output voltage setpoint steps (150-1000 V)",
        "Same power stage as 'EV DC fast charger: active front end and dual active bridge' (3-phase 480 V / 60 Hz grid, active front-end rectifier regulating an 800 V DC link, isolated dual active bridge with phase-shift control, 50 µH series inductance, turns ratio 0.8), here with a 50 A constant-current load on the 1 mF output capacitor so that the output voltage can be moved freely: the setpoint of the DAB controller is 400 V at the start, ramps to 1000 V between 30 and 60 ms and down to 150 V between 90 and 120 ms (the 28 V/ms ramps keep the capacitor current within the 80 A limit of the controller). The output power follows the voltage (20 kW → 50 kW → 7.5 kW) and the front end absorbs the load steps from the grid at unity power factor while holding the DC link near 800 V. Read the output voltage (Cout), the DC link voltage (Cdc), the phase shift of the secondary bridge (DAB_Ctrl), the grid power and the d / q currents (AFE_Ctrl). Result: during the ramps the DC link stays between 785 and 832 V (about -15 V on the up ramp, +32 V on the down ramp) and the output settles within 1 V of the setpoint on the plateaus.",
        n(400.0),
        Load::Sink { amps: 50.0, v0: 400.0 },
        Some(FnSpec::Table { pts: vec![[0.0, 400.0], [0.03, 400.0], [0.06, 1000.0], [0.09, 1000.0], [0.12, 150.0]] }),
    );
    p.study.t_end = 0.14;
    p
}
