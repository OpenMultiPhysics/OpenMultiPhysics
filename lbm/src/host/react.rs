//! Arrhenius global one-step reactions (`REACT`, `CHEM`) host state, validation, packed table
//! construction (`omp_ch_react`), and CPU reference evaluator matching `omp/cfd/omp_fluidx3d.cpp`
//! and `omp/cfd/omp_ibm.cl`.

pub const CH_MAX_REACTIONS: u32 = 4;
pub const CH_NT: usize = 64;
pub const CH_HEADER_LEN: usize = 8;
pub const CH_MAX_SUBSTEPS: i64 = 4096;
pub const GAS_CONSTANT_SI: f32 = 8314.462_618;

/// Host state for one-step Arrhenius chemical kinetics (`REACT`, `CHEM`).
#[derive(Clone, Debug, Default)]
pub struct ReactState {
    pub nr: u32,
    pub p_pa: f32,
    pub dt_sec: f32,
    pub cap: f32,
    pub th_lo: f32,
    pub th_hi: f32,
    pub winv_rest: f32,
    pub smax: u32,
    /// Packed GPU table matching `omp_ibm.cl:754-756`:
    /// `[0] nr, [1] p, [2] dt_sec, [3] cap, [4] th_lo, [5] th_hi, [6] winv_rest, [7] smax,`
    /// `[8..72) T(theta), [72..72+ns) 1/W_k, then nr rows of (10 + ns) floats`.
    pub packed_table: Vec<f32>,
    pub dirty: bool,
    pub ran: bool,
    pub burned: Vec<f64>,
    pub sub_max: f32,
}

impl ReactState {
    /// Expected float count for the binary payload of `REACT`.
    #[inline]
    pub const fn expected_payload_len(nr: u32, ns: u32) -> usize {
        if nr == 0 {
            0
        } else {
            CH_NT + (ns as usize) + (nr as usize) * (10 + (ns as usize))
        }
    }

    pub fn clear_for_scalars_reset(&mut self) {
        self.nr = 0;
        self.packed_table.clear();
        self.dirty = false;
        self.ran = false;
        self.burned.clear();
        self.sub_max = 0.0;
    }

    pub fn begin_step_call(&mut self) {
        self.burned.clear();
        self.burned.resize(self.nr as usize, 0.0);
        self.sub_max = 0.0;
    }

    /// Validates and installs a `REACT` command + float32 payload
    /// (`omp/cfd/omp_fluidx3d.cpp:2767-2801`).
    #[allow(clippy::too_many_arguments)]
    pub fn configure(
        &mut self,
        nr: i64,
        p_pa: f32,
        dt_sec: f32,
        cap: f32,
        th_lo: f32,
        th_hi: f32,
        winv_rest: f32,
        smax: i64,
        payload: &[f32],
        sc_ns: u32,
        fs: bool,
    ) -> Result<(), String> {
        if fs {
            return Err("REACT: reactions are not supported with free surface (fs=1)".to_string());
        }
        if !(0..=CH_MAX_REACTIONS as i64).contains(&nr) {
            return Err(format!(
                "REACT: the number of reactions must be 0 ... {CH_MAX_REACTIONS}"
            ));
        }
        let nr_u = nr as u32;
        let expected = Self::expected_payload_len(nr_u, sc_ns);
        if payload.len() != expected {
            return Err(format!(
                "REACT: expected {expected} floats in payload, got {}",
                payload.len()
            ));
        }
        if nr_u > 0 && sc_ns < 2 {
            return Err("REACT needs SCALARS with at least the fuel and O2 as species".to_string());
        }
        if payload.iter().any(|v| !v.is_finite()) {
            return Err("REACT: the payload contains a non-finite number".to_string());
        }

        if nr_u > 0 {
            if !p_pa.is_finite()
                || !dt_sec.is_finite()
                || !cap.is_finite()
                || !th_lo.is_finite()
                || !th_hi.is_finite()
                || !winv_rest.is_finite()
                || p_pa <= 0.0
                || dt_sec <= 0.0
                || cap <= 0.0
                || !(th_hi > th_lo)
                || winv_rest < 0.0
            {
                return Err(
                    "REACT: needs p > 0, dt > 0, cap > 0, th_hi > th_lo, winv_rest >= 0"
                        .to_string(),
                );
            }
            if !(1..=CH_MAX_SUBSTEPS).contains(&smax) {
                return Err(format!("REACT: smax must be 1 ... {CH_MAX_SUBSTEPS}"));
            }
            for &t_k in &payload[..CH_NT] {
                if t_k <= 0.0 {
                    return Err("REACT: the table temperatures must be positive".to_string());
                }
            }
            for &wk_inv in &payload[CH_NT..CH_NT + sc_ns as usize] {
                if wk_inv <= 0.0 {
                    return Err("REACT: 1/W of every species must be positive".to_string());
                }
            }
            let row_len = 10 + sc_ns as usize;
            let rows = &payload[CH_NT + sc_ns as usize..];
            for q in 0..nr as usize {
                let r = &rows[q * row_len..(q + 1) * row_len];
                let i_f = r[4] as i64;
                let i_o = r[5] as i64;
                if r[4] != (i_f as f32)
                    || r[5] != (i_o as f32)
                    || i_f < 0
                    || i_o < 0
                    || i_f >= sc_ns as i64
                    || i_o >= sc_ns as i64
                    || i_f == i_o
                {
                    return Err(format!("REACT: reaction {q}: bad species indices"));
                }
                if r[1] < 0.0 || r[6] <= 0.0 || r[7] <= 0.0 || r[8] <= 0.0 {
                    return Err(format!(
                        "REACT: reaction {q}: needs Ta >= 0, W_F > 0, W_O > 0, s_O > 0"
                    ));
                }
            }
        }

        self.nr = nr_u;
        self.p_pa = p_pa;
        self.dt_sec = dt_sec;
        self.cap = cap;
        self.th_lo = th_lo;
        self.th_hi = th_hi;
        self.winv_rest = winv_rest;
        self.smax = smax.max(0) as u32;
        self.packed_table.clear();
        if nr_u > 0 {
            self.packed_table.reserve(CH_HEADER_LEN + payload.len());
            self.packed_table.extend_from_slice(&[
                nr_u as f32,
                p_pa,
                dt_sec,
                cap,
                th_lo,
                th_hi,
                winv_rest,
                self.smax as f32,
            ]);
            self.packed_table.extend_from_slice(payload);
        }
        self.dirty = true;
        Ok(())
    }

    /// Accumulates per-reaction burned fuel masses and max substep count from device reduction
    /// buffers (`omp/cfd/omp_fluidx3d.cpp:1851-1865`).
    pub fn collect_device_sums(&mut self, acc: &[f32], smax_bits: i32) {
        self.ran = false;
        if self.burned.len() < self.nr as usize {
            self.burned.resize(self.nr as usize, 0.0);
        }
        for q in 0..self.nr as usize {
            if let Some(&v) = acc.get(q) {
                self.burned[q] += v as f64;
            }
        }
        let s = f32::from_bits(smax_bits as u32);
        if s.is_finite() {
            self.sub_max = self.sub_max.max(s);
        }
    }
}

/// Linearly interpolates physical temperature $T(\theta)$ [K] from `tab[8..72]`
/// (`omp/cfd/omp_ibm.cl:757-762`).
#[inline]
pub fn table_temperature_k(theta: f32, tab: &[f32]) -> f32 {
    let u = ((theta - tab[4]) / (tab[5] - tab[4]) * 63.0).clamp(0.0, 62.999);
    let i = u as usize;
    let f = u - (i as f32);
    tab[8 + i] * (1.0 - f) + tab[9 + i] * f
}

/// Computes ideal-gas density $\rho_g = p / (R \cdot T \cdot \sum_k Y_k / W_k)$ [kg/m^3]
/// (`omp/cfd/omp_ibm.cl:763-768`).
#[inline]
pub fn ideal_gas_density(y: &[f32], ns: usize, temp_k: f32, tab: &[f32]) -> f32 {
    let mut rest = 1.0_f32;
    let mut inv = 0.0_f32;
    for k in 0..ns {
        rest -= y[k];
        inv += y[k] * tab[72 + k];
    }
    inv += rest.max(0.0) * tab[6];
    tab[1] / (GAS_CONSTANT_SI * temp_k.max(50.0) * inv.max(1e-6))
}

#[inline]
fn reaction_lambda(y: &[f32], temp_k: f32, rho_g: f32, r: &[f32]) -> f32 {
    let y_f = y[r[4] as usize].max(1e-12);
    let y_o = y[r[5] as usize].max(1e-12 * r[8]);
    let z = y_f.min(y_o / r[8]);
    let l = r[0] - r[1] / temp_k.max(50.0)
        + r[2] * (rho_g * y_f / r[6]).ln()
        + r[3] * (rho_g * y_o / r[7]).ln()
        + (r[6] / (rho_g * z)).ln();
    l.min(69.0).exp()
}

#[inline]
fn limiting_fuel(y: &[f32], r: &[f32]) -> f32 {
    y[r[4] as usize].min(y[r[5] as usize] / r[8]).max(0.0)
}

fn apply_burns(
    y: &mut [f32],
    theta: &mut f32,
    dz: &mut [f32],
    ns: usize,
    nr: usize,
    rows: &[f32],
    rl: usize,
) {
    let mut scale = [1.0_f32; CH_MAX_REACTIONS as usize];
    for k in 0..ns {
        let mut demand = 0.0_f32;
        for q in 0..nr {
            demand += (-rows[q * rl + 10 + k]).max(0.0) * dz[q];
        }
        if demand > y[k] {
            let f = y[k].max(0.0) / demand;
            for q in 0..nr {
                if rows[q * rl + 10 + k] < 0.0 {
                    scale[q] = scale[q].min(f);
                }
            }
        }
    }
    for q in 0..nr {
        dz[q] *= scale[q];
    }
    for k in 0..ns {
        let mut delta = 0.0_f32;
        for q in 0..nr {
            delta += rows[q * rl + 10 + k] * dz[q];
        }
        y[k] = (y[k] + delta).max(0.0);
    }
    let mut dth = 0.0_f32;
    for q in 0..nr {
        dth += rows[q * rl + 9] * dz[q];
    }
    *theta += dth;
}

/// CPU reference implementation of single-cell Westbrook-Dryer + midpoint exponential substepping
/// (`omp/cfd/omp_ibm.cl:803-835`). Adds burned fuel mass fractions per reaction into `burned_out`
/// and returns the number of substeps taken.
pub fn cpu_react_cell(
    y: &mut [f32],
    theta: &mut f32,
    ns: usize,
    dts: f32,
    tab: &[f32],
    burned_out: &mut [f32],
) -> u32 {
    let nr = tab[0] as usize;
    let rl = 10 + ns;
    let smax = tab[7] as u32;
    let rows = &tab[72 + ns..];
    let cap = tab[3];

    let mut yh = [0.0_f32; 16];
    let mut lam = [0.0_f32; CH_MAX_REACTIONS as usize];
    let mut zz = [0.0_f32; CH_MAX_REACTIONS as usize];
    let mut dz = [0.0_f32; CH_MAX_REACTIONS as usize];

    let mut left = dts;
    let mut it = 0_u32;
    while left > 0.0 && it < smax {
        it += 1;
        let t_k = table_temperature_k(*theta, tab);
        let rho = ideal_gas_density(y, ns, t_k, tab);
        let mut h = left;
        for q in 0..nr {
            let r = &rows[q * rl..(q + 1) * rl];
            lam[q] = reaction_lambda(y, t_k, rho, r);
            zz[q] = limiting_fuel(y, r);
            let qz = zz[q] * r[9];
            if it < smax && qz > cap && lam[q] > 0.0 {
                h = h.min(-(-cap / qz).ln_1p() / lam[q]);
            }
        }

        yh[..ns].copy_from_slice(&y[..ns]);
        let mut thh = *theta;
        for q in 0..nr {
            dz[q] = zz[q] * (1.0 - (-lam[q] * 0.5 * h).exp());
        }
        apply_burns(&mut yh[..ns], &mut thh, &mut dz, ns, nr, rows, rl);

        let th_k = table_temperature_k(thh, tab);
        let rhoh = ideal_gas_density(&yh[..ns], ns, th_k, tab);
        for q in 0..nr {
            let r = &rows[q * rl..(q + 1) * rl];
            dz[q] = zz[q] * (1.0 - (-reaction_lambda(&yh[..ns], th_k, rhoh, r) * h).exp());
        }
        apply_burns(y, theta, &mut dz, ns, nr, rows, rl);

        for q in 0..nr {
            burned_out[q] += dz[q];
        }
        left -= h;
        if left < 1e-6 * dts {
            left = 0.0;
        }
    }
    it
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn react_validation_and_midpoint_chemistry() {
        // 2 species: Fuel (idx 0, W=16, 1/W=0.0625), O2 (idx 1, W=32, 1/W=0.03125).
        // Stoich: F + 2 O2 -> products => s_O = 4.0 kg O2 / kg F, dtheta = 10.0, s_0 = -1, s_1 = -4.
        let mut payload = vec![300.0_f32; CH_NT];
        for i in 0..CH_NT {
            payload[i] = 300.0 + (i as f32) * 30.0;
        }
        payload.push(0.0625); // 1/W_F
        payload.push(0.03125); // 1/W_O2
        // Row: ln_A, Ta, m, n, iF, iO, W_F, W_O, s_O, dtheta, s_0, s_1
        payload.extend_from_slice(&[
            12.0, 2000.0, 1.0, 1.0, 0.0, 1.0, 16.0, 32.0, 4.0, 10.0, -1.0, -4.0,
        ]);

        let mut rs = ReactState::default();
        assert!(rs
            .configure(1, 101_325.0, 1e-4, 0.5, 0.0, 10.0, 0.035, 64, &payload, 2, true)
            .is_err());
        rs.configure(1, 101_325.0, 1e-4, 0.5, 0.0, 10.0, 0.035, 64, &payload, 2, false)
            .unwrap();
        assert_eq!(rs.packed_table.len(), 8 + 64 + 2 + 12);

        let mut y = [0.05_f32, 0.25_f32];
        let mut theta = 1.0_f32;
        let mut burned = [0.0_f32];
        let substeps = cpu_react_cell(&mut y, &mut theta, 2, 1e-3, &rs.packed_table, &mut burned);
        assert!(substeps >= 1);
        assert!(burned[0] > 0.0);
        assert!(y[0] >= 0.0 && y[1] >= 0.0);
        assert!((y[0] + burned[0] - 0.05).abs() < 1e-6);
        assert!((y[1] + 4.0 * burned[0] - 0.25).abs() < 1e-5);
        assert!((theta - (1.0 + 10.0 * burned[0])).abs() < 1e-5);
    }
}
