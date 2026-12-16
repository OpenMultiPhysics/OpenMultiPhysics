//! Safe Rust wrapper over the Cantera C ABI in `bridge/omp_cantera.cpp` (kinetics, thermodynamics, transport,
//! equilibrium, constant-volume reactors, flame speed). Without Cantera built in (`scripts/build_cantera.sh`)
//! [`available`] is false and every call fails with an explanatory message.

use std::ffi::CString;
use std::os::raw::{c_char, c_double, c_int};
use std::path::PathBuf;
use std::sync::Once;

unsafe extern "C" {
    fn omp_ct_available() -> c_int;
    fn omp_ct_version(buf: *mut c_char, len: c_int);
    fn omp_ct_add_data_dir(dir: *const c_char);
    fn omp_ct_gas_new(file: *const c_char, phase: *const c_char, err: *mut c_char, errlen: c_int) -> c_int;
    fn omp_ct_gas_free(h: c_int);
    fn omp_ct_nsp(h: c_int) -> c_int;
    fn omp_ct_species_name(h: c_int, k: c_int, buf: *mut c_char, len: c_int) -> c_int;
    fn omp_ct_equilibrate(
        h: c_int,
        mode: *const c_char,
        t: c_double,
        p_or_rho: c_double,
        y: *mut c_double,
        t_out: *mut c_double,
        err: *mut c_char,
        errlen: c_int,
    ) -> c_int;
    fn omp_ct_react_uv(
        h: c_int,
        t: *mut c_double,
        rho: c_double,
        y: *mut c_double,
        dt: c_double,
        rtol: c_double,
        atol: c_double,
        err: *mut c_char,
        errlen: c_int,
    ) -> c_int;
    fn omp_ct_transport(
        h: c_int,
        t: c_double,
        p: c_double,
        y: *const c_double,
        mu: *mut c_double,
        lambda: *mut c_double,
        err: *mut c_char,
        errlen: c_int,
    ) -> c_int;
    fn omp_ct_ignition_delay(
        h: c_int,
        t: c_double,
        p: c_double,
        y: *const c_double,
        t_max: c_double,
        tau: *mut c_double,
        err: *mut c_char,
        errlen: c_int,
    ) -> c_int;
    fn omp_ct_flame_speed(
        h: c_int,
        t: c_double,
        p: c_double,
        y: *const c_double,
        transport: c_int,
        ratio: c_double,
        slope: c_double,
        curve: c_double,
        sl: *mut c_double,
        err: *mut c_char,
        errlen: c_int,
    ) -> c_int;
    fn omp_ct_ignition_delay_mode(
        h: c_int,
        mode: c_int,
        t: c_double,
        p: c_double,
        y: *const c_double,
        t_max: c_double,
        rtol: c_double,
        atol: c_double,
        rise: c_double,
        tau: *mut c_double,
        err: *mut c_char,
        errlen: c_int,
    ) -> c_int;
    fn omp_ct_props(
        h: c_int,
        t: c_double,
        p: c_double,
        y: *const c_double,
        out: *mut c_double,
        err: *mut c_char,
        errlen: c_int,
    ) -> c_int;
    fn omp_ct_mix_diff(
        h: c_int,
        t: c_double,
        p: c_double,
        y: *const c_double,
        d: *mut c_double,
        err: *mut c_char,
        errlen: c_int,
    ) -> c_int;
    fn omp_ct_reactor_run(
        h: c_int,
        mode: c_int,
        t: c_double,
        p_or_rho: c_double,
        y: *const c_double,
        n: c_int,
        t_out: *const c_double,
        rtol: c_double,
        atol: c_double,
        t_res: *mut c_double,
        p_res: *mut c_double,
        rho_res: *mut c_double,
        y_out: *mut c_double,
        err: *mut c_char,
        errlen: c_int,
    ) -> c_int;
    fn omp_ct_reactor_step(
        h: c_int,
        mode: c_int,
        t: *mut c_double,
        p_or_rho: c_double,
        y: *mut c_double,
        dt: c_double,
        ua: c_double,
        t_wall: c_double,
        rtol: c_double,
        atol: c_double,
        p_out: *mut c_double,
        rho_out: *mut c_double,
        de: *mut c_double,
        err: *mut c_char,
        errlen: c_int,
    ) -> c_int;
    fn omp_ct_rxn_path(
        h: c_int,
        t: c_double,
        p: c_double,
        y: *const c_double,
        element: *const c_char,
        cap: c_int,
        from: *mut c_int,
        to: *mut c_int,
        flux: *mut c_double,
        n_edges: *mut c_int,
        err: *mut c_char,
        errlen: c_int,
    ) -> c_int;
    fn omp_ct_pure_state(
        h: c_int,
        mode: *const c_char,
        a: c_double,
        b: c_double,
        out: *mut c_double,
        err: *mut c_char,
        errlen: c_int,
    ) -> c_int;
    fn omp_ct_pure_crit(h: c_int, out: *mut c_double, err: *mut c_char, errlen: c_int) -> c_int;
}

const ERRLEN: usize = 2048;

fn cstr(s: &str) -> Result<CString, String> {
    CString::new(s).map_err(|_| format!("string contains NUL: {s:?}"))
}

fn buf_to_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).trim().to_string()
}

/// Run an FFI call that takes an error buffer; non-zero status becomes `Err(message)`.
fn call(f: impl FnOnce(*mut c_char, c_int) -> c_int) -> Result<(), String> {
    let mut err = vec![0u8; ERRLEN];
    let rc = f(err.as_mut_ptr() as *mut c_char, ERRLEN as c_int);
    if rc == 0 {
        Ok(())
    } else {
        let m = buf_to_string(&err);
        Err(if m.is_empty() { "Cantera call failed".to_string() } else { m })
    }
}

/// True when Cantera is linked into the C bridge.
pub fn available() -> bool {
    unsafe { omp_ct_available() != 0 }
}

/// Cantera version, or "" when not available.
pub fn version() -> String {
    if !available() {
        return String::new();
    }
    let mut buf = vec![0u8; 64];
    unsafe { omp_ct_version(buf.as_mut_ptr() as *mut c_char, buf.len() as c_int) };
    buf_to_string(&buf)
}

/// Directory with the Cantera mechanism files (`*.yaml`): `OMP_CANTERA_DATA` if set, else `data/cantera` next
/// to the executable (portable package; for the macOS app bundle next to the `.app`; older packages used
/// `cantera-data`), else the directory found at build time, else "".
pub fn data_dir() -> String {
    if let Ok(d) = std::env::var("OMP_CANTERA_DATA")
        && !d.is_empty()
    {
        return d;
    }
    for dir in crate::platform::roots() {
        for rel in ["data/cantera", "cantera-data", "../Resources/data/cantera"] {
            let p: PathBuf = dir.join(rel);
            if p.is_dir() {
                return p.display().to_string();
            }
        }
    }
    option_env!("OMP_CANTERA_DATA_DIR").unwrap_or("").to_string()
}

static INIT: Once = Once::new();

fn init() {
    INIT.call_once(|| {
        let d = data_dir();
        if !d.is_empty()
            && let Ok(c) = CString::new(d)
        {
            unsafe { omp_ct_add_data_dir(c.as_ptr()) };
        }
    });
}

/// One Cantera phase (a gas mixture with its kinetics and transport). The handle names a C++ object whose
/// thermodynamic state every call (also the `&self` ones: equilibrium, properties, ignition delay ...) sets and
/// reads, so concurrent calls on one phase would race: `Gas` is `Send` (a case moves with its thread) but
/// not `Sync`, a shared reference cannot cross threads. Threads load their own phase.
pub struct Gas {
    h: i32,
    n: usize,
    /// opts out of the automatic `Sync` (`Cell` is `Send` but not `Sync`)
    _not_sync: std::marker::PhantomData<std::cell::Cell<()>>,
}

unsafe impl Send for Gas {}

impl Gas {
    /// Load a phase from a Cantera YAML mechanism (`phase` = "" for the first phase in the file).
    pub fn new(file: &str, phase: &str) -> Result<Gas, String> {
        init();
        let (f, p) = (cstr(file)?, cstr(phase)?);
        let mut h: c_int = -1;
        call(|e, l| {
            h = unsafe { omp_ct_gas_new(f.as_ptr(), p.as_ptr(), e, l) };
            if h >= 0 { 0 } else { -1 }
        })?;
        let n = unsafe { omp_ct_nsp(h) }.max(0) as usize;
        Ok(Gas { h, n, _not_sync: std::marker::PhantomData })
    }

    pub fn n_species(&self) -> usize {
        self.n
    }

    pub fn species_names(&self) -> Vec<String> {
        (0..self.n)
            .map(|k| {
                let mut buf = vec![0u8; 128];
                unsafe { omp_ct_species_name(self.h, k as c_int, buf.as_mut_ptr() as *mut c_char, buf.len() as c_int) };
                buf_to_string(&buf)
            })
            .collect()
    }

    fn check_len(&self, y: &[f64]) -> Result<(), String> {
        if y.len() == self.n {
            Ok(())
        } else {
            Err(format!("composition has {} entries, the mechanism has {} species", y.len(), self.n))
        }
    }

    /// Chemical equilibrium. `mode`: "TP", "HP", "SP" (second argument is pressure) or "UV", "TV" (second argument
    /// is density). Returns the equilibrium temperature and mass fractions.
    pub fn equilibrate(&self, mode: &str, t: f64, p_or_rho: f64, y: &[f64]) -> Result<(f64, Vec<f64>), String> {
        self.check_len(y)?;
        let m = cstr(mode)?;
        let mut yo = y.to_vec();
        let mut t_out = t;
        call(|e, l| unsafe { omp_ct_equilibrate(self.h, m.as_ptr(), t, p_or_rho, yo.as_mut_ptr(), &mut t_out, e, l) })?;
        Ok((t_out, yo))
    }

    /// Adiabatic constant-volume reaction for `dt` seconds from (`t`, `rho`, `y`); updates `y`, returns the new T.
    /// `rtol` / `atol` <= 0 select the defaults (1e-8 / 1e-15).
    pub fn react_uv(&mut self, t: f64, rho: f64, y: &mut [f64], dt: f64, rtol: f64, atol: f64) -> Result<f64, String> {
        self.check_len(y)?;
        let mut tt = t;
        call(|e, l| unsafe { omp_ct_react_uv(self.h, &mut tt, rho, y.as_mut_ptr(), dt, rtol, atol, e, l) })?;
        Ok(tt)
    }

    /// Mixture viscosity [Pa s] and thermal conductivity [W/m/K].
    pub fn transport(&self, t: f64, p: f64, y: &[f64]) -> Result<(f64, f64), String> {
        self.check_len(y)?;
        let (mut mu, mut lam) = (0.0, 0.0);
        call(|e, l| unsafe { omp_ct_transport(self.h, t, p, y.as_ptr(), &mut mu, &mut lam, e, l) })?;
        Ok((mu, lam))
    }

    /// Constant-volume ignition delay [s] (time of the steepest temperature rise), None when the mixture does not
    /// ignite (T rise < 400 K) within `t_max`.
    pub fn ignition_delay(&self, t: f64, p: f64, y: &[f64], t_max: f64) -> Result<Option<f64>, String> {
        self.check_len(y)?;
        let mut tau = -1.0;
        call(|e, l| unsafe { omp_ct_ignition_delay(self.h, t, p, y.as_ptr(), t_max, &mut tau, e, l) })?;
        Ok(if tau > 0.0 { Some(tau) } else { None })
    }

    /// Laminar flame speed [m/s] of a freely propagating 1D premixed flame (mixture-averaged transport).
    /// Transport model and grid refinement criteria (ratio, slope, curve) from the Run Setup.
    pub fn flame_speed(&self, t: f64, p: f64, y: &[f64], set: &crate::model::ChemSettings) -> Result<f64, String> {
        self.check_len(y)?;
        let mut sl = 0.0;
        call(|e, l| unsafe {
            omp_ct_flame_speed(
                self.h,
                t,
                p,
                y.as_ptr(),
                set.flame_transport.code(),
                set.flame_ratio,
                set.flame_slope,
                set.flame_curve,
                &mut sl,
                e,
                l,
            )
        })?;
        Ok(sl)
    }

    /// Constant-volume (`constant_p` false) or constant-pressure adiabatic ignition delay [s] (steepest temperature
    /// rise), None when the mixture does not ignite (T rise < 400 K) within `t_max`.
    /// ODE tolerances and ignition temperature rise from the Run Setup (<= 0: defaults).
    pub fn ignition_delay_mode(
        &self,
        constant_p: bool,
        t: f64,
        p: f64,
        y: &[f64],
        t_max: f64,
        set: &crate::model::ChemSettings,
    ) -> Result<Option<f64>, String> {
        self.check_len(y)?;
        let mut tau = -1.0;
        call(|e, l| unsafe {
            omp_ct_ignition_delay_mode(
                self.h,
                constant_p as c_int,
                t,
                p,
                y.as_ptr(),
                t_max,
                set.rtol,
                set.atol,
                set.ign_rise,
                &mut tau,
                e,
                l,
            )
        })?;
        Ok(if tau > 0.0 { Some(tau) } else { None })
    }

    /// Thermodynamic state functions of the mixture (per unit mass, SI) at (`t`, `p`, `y`).
    pub fn props(&self, t: f64, p: f64, y: &[f64]) -> Result<Props, String> {
        self.check_len(y)?;
        let mut o = [0.0f64; 8];
        call(|e, l| unsafe { omp_ct_props(self.h, t, p, y.as_ptr(), o.as_mut_ptr(), e, l) })?;
        Ok(Props { rho: o[0], cp: o[1], cv: o[2], h: o[3], s: o[4], w: o[5], gamma: o[6], sound: o[7] })
    }

    /// Mixture-averaged diffusion coefficients [m²/s] of all species.
    pub fn mix_diff(&self, t: f64, p: f64, y: &[f64]) -> Result<Vec<f64>, String> {
        self.check_len(y)?;
        let mut d = vec![0.0; self.n];
        call(|e, l| unsafe { omp_ct_mix_diff(self.h, t, p, y.as_ptr(), d.as_mut_ptr(), e, l) })?;
        Ok(d)
    }

    /// Time history of an adiabatic reactor at the (increasing, from 0) output times `times`: constant pressure
    /// (`constant_p`, `p_or_rho` is the pressure) or constant volume (`p_or_rho` is the density).
    /// `rtol` / `atol` <= 0 select the defaults (1e-9 / 1e-15).
    pub fn reactor(
        &self,
        constant_p: bool,
        t: f64,
        p_or_rho: f64,
        y: &[f64],
        times: &[f64],
        rtol: f64,
        atol: f64,
    ) -> Result<ReactorHistory, String> {
        self.check_len(y)?;
        let n = times.len();
        let mut r =
            ReactorHistory { t: vec![0.0; n], p: vec![0.0; n], rho: vec![0.0; n], y: vec![vec![0.0; self.n]; n] };
        let mut yy = vec![0.0; n * self.n];
        call(|e, l| unsafe {
            omp_ct_reactor_run(
                self.h,
                constant_p as c_int,
                t,
                p_or_rho,
                y.as_ptr(),
                n as c_int,
                times.as_ptr(),
                rtol,
                atol,
                r.t.as_mut_ptr(),
                r.p.as_mut_ptr(),
                r.rho.as_mut_ptr(),
                yy.as_mut_ptr(),
                e,
                l,
            )
        })?;
        for (i, row) in r.y.iter_mut().enumerate() {
            row.copy_from_slice(&yy[i * self.n..(i + 1) * self.n]);
        }
        Ok(r)
    }
}

/// State at the end of a [`Gas::reactor_step`].
#[derive(Clone, Copy, Debug)]
pub struct StepOut {
    /// temperature [K]
    pub t: f64,
    /// pressure [Pa]
    pub p: f64,
    /// density [kg/m³]
    pub rho: f64,
    /// change over the step of the specific internal energy (constant volume) or enthalpy (constant pressure) [J/kg]:
    /// what a closed reactor gains through its wall, per unit mass
    pub de: f64,
}

/// Net element flux between species (one reaction-path graph, see [`Gas::rxn_path`]).
#[derive(Clone, Debug, Default)]
pub struct PathEdges {
    /// donor and receiver species (mechanism indices) and the flux [kmol of atoms/(m³·s)] of every edge, largest first
    pub from: Vec<usize>,
    pub to: Vec<usize>,
    pub flux: Vec<f64>,
    /// edges the mechanism has (more than the ones returned when it exceeds the cap asked for)
    pub total: usize,
}

impl Gas {
    /// One step of `dt` seconds of a closed reactor whose wall exchanges heat with a reservoir at `t_wall`: the heat
    /// into the gas is `ua·(t_wall − T)`, with `ua` [W/K] per m³ of the gas at the state given (a reactor of volume V
    /// and wall conductance h·A has ua = h·A / V). `constant_p`: `p_or_rho` is the pressure (the volume follows),
    /// else the density (the volume is fixed). `y` is the composition (updated). `ua = 0` is the adiabatic reactor.
    /// `rtol` / `atol` <= 0 select the defaults (1e-9 / 1e-15).
    pub fn reactor_step(
        &mut self,
        constant_p: bool,
        t: f64,
        p_or_rho: f64,
        y: &mut [f64],
        dt: f64,
        ua: f64,
        t_wall: f64,
        rtol: f64,
        atol: f64,
    ) -> Result<StepOut, String> {
        self.check_len(y)?;
        let (mut tt, mut p, mut rho, mut de) = (t, 0.0, 0.0, 0.0);
        call(|e, l| unsafe {
            omp_ct_reactor_step(
                self.h,
                constant_p as c_int,
                &mut tt,
                p_or_rho,
                y.as_mut_ptr(),
                dt,
                ua,
                t_wall,
                rtol,
                atol,
                &mut p,
                &mut rho,
                &mut de,
                e,
                l,
            )
        })?;
        Ok(StepOut { t: tt, p, rho, de })
    }

    /// Reaction-path graph of `element` ("C", "H", "O", "N", …) at the state (`t`, `p`, `y`): the net flux of the element
    /// from species to species by the reactions of the mechanism (Cantera ReactionPathDiagram). At most `cap` edges, the
    /// largest ones, are returned.
    pub fn rxn_path(&self, t: f64, p: f64, y: &[f64], element: &str, cap: usize) -> Result<PathEdges, String> {
        self.check_len(y)?;
        let el = cstr(element)?;
        let cap = cap.max(1);
        let (mut from, mut to, mut flux) = (vec![0 as c_int; cap], vec![0 as c_int; cap], vec![0.0f64; cap]);
        let mut n: c_int = 0;
        call(|e, l| unsafe {
            omp_ct_rxn_path(
                self.h,
                t,
                p,
                y.as_ptr(),
                el.as_ptr(),
                cap as c_int,
                from.as_mut_ptr(),
                to.as_mut_ptr(),
                flux.as_mut_ptr(),
                &mut n,
                e,
                l,
            )
        })?;
        let total = n.max(0) as usize;
        let m = total.min(cap);
        Ok(PathEdges {
            from: from[..m].iter().map(|k| *k as usize).collect(),
            to: to[..m].iter().map(|k| *k as usize).collect(),
            flux: flux[..m].to_vec(),
            total,
        })
    }
}

impl Gas {
    /// State of a pure fluid phase (Cantera PureFluidPhase) from a property pair: "TP", "HP", "SP" (`a` = T / h / s,
    /// `b` = p), "PX" (saturated at p = `a`, vapor fraction `b`), "TX" (saturated at T = `a`), "TD" (T, density).
    pub fn pure_state(&self, mode: &str, a: f64, b: f64) -> Result<PureState, String> {
        let m = cstr(mode)?;
        let mut o = [0.0f64; 6];
        call(|e, l| unsafe { omp_ct_pure_state(self.h, m.as_ptr(), a, b, o.as_mut_ptr(), e, l) })?;
        Ok(PureState { t: o[0], p: o[1], rho: o[2], h: o[3], s: o[4], x: o[5] })
    }

    /// Critical temperature [K], pressure [Pa] and density [kg/m³] of a pure fluid phase.
    pub fn pure_crit(&self) -> Result<(f64, f64, f64), String> {
        let mut o = [0.0f64; 3];
        call(|e, l| unsafe { omp_ct_pure_crit(self.h, o.as_mut_ptr(), e, l) })?;
        Ok((o[0], o[1], o[2]))
    }
}

/// State of a pure fluid (per unit mass, SI; `x` vapor fraction, -1 when undefined).
#[derive(Clone, Copy, Debug)]
pub struct PureState {
    pub t: f64,
    pub p: f64,
    pub rho: f64,
    pub h: f64,
    pub s: f64,
    pub x: f64,
}

/// Mixture state functions per unit mass (SI).
#[derive(Clone, Copy, Debug)]
pub struct Props {
    pub rho: f64,
    pub cp: f64,
    pub cv: f64,
    /// specific enthalpy [J/kg]
    pub h: f64,
    /// specific entropy [J/kg/K]
    pub s: f64,
    /// mean molecular weight [kg/kmol]
    pub w: f64,
    pub gamma: f64,
    /// frozen speed of sound [m/s]
    pub sound: f64,
}

/// Reactor time history: temperature, pressure, density and mass fractions at every output time.
pub struct ReactorHistory {
    pub t: Vec<f64>,
    pub p: Vec<f64>,
    pub rho: Vec<f64>,
    pub y: Vec<Vec<f64>>,
}

impl Drop for Gas {
    fn drop(&mut self) {
        unsafe { omp_ct_gas_free(self.h) };
    }
}
