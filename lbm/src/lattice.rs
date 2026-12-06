//! Clean-room comptime velocity tables for hydrodynamic (`D2Q9`, `D3Q19`, `D3Q27`)
//! and thermal advection-diffusion (`D2Q5`, `D3Q7`) lattices.
//!
//! All velocity sets use the unified axis-first, opposite-paired index convention
//! (`docs/design/lbm_engine.md` §2):
//! - Index `0` is the rest velocity `(0, 0, 0)`.
//! - Non-rest directions `1..Q` appear in consecutive opposite pairs `(2k-1, 2k)`
//!   with `c[2k] = -c[2k-1]` and `w[2k] = w[2k-1]`, giving `opposite(i)` branch-free.
//! - The first `2*D` non-rest directions are always the Cartesian axis links
//!   `(±x, ±y, [±z])`.
//!
//! References:
//! - T. Krüger, H. Kusumaatmaja, A. Kuzmin, O. Shardt, G. Silva, E. M. Viggen,
//!   "The Lattice Boltzmann Method: Principles and Practice," Springer, 2017
//!   (Ch. 3 hydrodynamic velocity sets and isotropy; Ch. 8 advection-diffusion).

use cubecl::prelude::*;

/// Hydrodynamic lattice speed of sound squared: `c_s^2 = 1 / 3`.
pub const CS2: f32 = 1.0 / 3.0;

/// Inverse hydrodynamic lattice speed of sound squared: `1 / c_s^2 = 3`.
pub const INV_CS2: f32 = 3.0;

/// Thermal advection-diffusion lattice speed of sound squared (`D2Q5` / `D3Q7`): `c_{s,T}^2 = 1 / 4`.
pub const CS2_THERMAL: f32 = 0.25;

/// Inverse thermal lattice speed of sound squared: `1 / c_{s,T}^2 = 4`.
pub const INV_CS2_THERMAL: f32 = 4.0;

/// Supported hydrodynamic velocity sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LatticeKind {
    D2Q9,
    D3Q19,
    D3Q27,
}

/// Supported thermal advection-diffusion velocity sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ThermalLatticeKind {
    D2Q5,
    D3Q7,
}

impl LatticeKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::D2Q9 => "D2Q9",
            Self::D3Q19 => "D3Q19",
            Self::D3Q27 => "D3Q27",
        }
    }

    pub const fn q(self) -> usize {
        match self {
            Self::D2Q9 => D2Q9_Q,
            Self::D3Q19 => D3Q19_Q,
            Self::D3Q27 => D3Q27_Q,
        }
    }

    pub const fn dim(self) -> usize {
        match self {
            Self::D2Q9 => 2,
            Self::D3Q19 | Self::D3Q27 => 3,
        }
    }

    pub const fn naxes(self) -> usize {
        self.dim() * 2
    }

    pub const fn cs2(self) -> f32 {
        CS2
    }

    pub const fn velocities(self) -> &'static [[i32; 3]] {
        match self {
            Self::D2Q9 => &D2Q9_C,
            Self::D3Q19 => &D3Q19_C,
            Self::D3Q27 => &D3Q27_C,
        }
    }

    pub const fn weights(self) -> &'static [f32] {
        match self {
            Self::D2Q9 => &D2Q9_W,
            Self::D3Q19 => &D3Q19_W,
            Self::D3Q27 => &D3Q27_W,
        }
    }

    pub const fn thermal_counterpart(self) -> ThermalLatticeKind {
        match self {
            Self::D2Q9 => ThermalLatticeKind::D2Q5,
            Self::D3Q19 | Self::D3Q27 => ThermalLatticeKind::D3Q7,
        }
    }
}

impl ThermalLatticeKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::D2Q5 => "D2Q5",
            Self::D3Q7 => "D3Q7",
        }
    }

    pub const fn q(self) -> usize {
        match self {
            Self::D2Q5 => D2Q5_Q,
            Self::D3Q7 => D3Q7_Q,
        }
    }

    pub const fn dim(self) -> usize {
        match self {
            Self::D2Q5 => 2,
            Self::D3Q7 => 3,
        }
    }

    pub const fn cs2(self) -> f32 {
        CS2_THERMAL
    }

    pub const fn velocities(self) -> &'static [[i32; 3]] {
        match self {
            Self::D2Q5 => &D2Q5_C,
            Self::D3Q7 => &D3Q7_C,
        }
    }

    pub const fn weights(self) -> &'static [f32] {
        match self {
            Self::D2Q5 => &D2Q5_W,
            Self::D3Q7 => &D3Q7_W,
        }
    }
}

/// Branch-free opposite direction index under the opposite-paired convention.
#[inline]
pub const fn opposite(i: usize) -> usize {
    if i == 0 {
        0
    } else if i % 2 == 1 {
        i + 1
    } else {
        i - 1
    }
}

/// Device-side opposite direction index under the opposite-paired convention.
#[cube]
pub fn opposite_u32(i: u32) -> u32 {
    if i == 0u32 {
        0u32
    } else if (i & 1u32) == 1u32 {
        i + 1u32
    } else {
        i - 1u32
    }
}

/// Returns discrete velocity component `(cx, cy, cz)` for any hydrodynamic lattice on host.
#[inline]
pub const fn c_i(kind: LatticeKind, i: usize) -> [i32; 3] {
    kind.velocities()[i]
}

/// Returns discrete lattice weight `w_i` for any hydrodynamic lattice on host.
#[inline]
pub const fn w_i(kind: LatticeKind, i: usize) -> f32 {
    kind.weights()[i]
}

// ============================================================================
// D2Q9
// ============================================================================

pub const D2Q9_Q: usize = 9;

pub const D2Q9_C: [[i32; 3]; D2Q9_Q] = [
    [0, 0, 0],   // 0
    [1, 0, 0],   // 1
    [-1, 0, 0],  // 2
    [0, 1, 0],   // 3
    [0, -1, 0],  // 4
    [1, 1, 0],   // 5
    [-1, -1, 0], // 6
    [1, -1, 0],  // 7
    [-1, 1, 0],  // 8
];

pub const D2Q9_W: [f32; D2Q9_Q] = [
    4.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
];

// ============================================================================
// D3Q19
// ============================================================================

pub const D3Q19_Q: usize = 19;

pub const D3Q19_C: [[i32; 3]; D3Q19_Q] = [
    [0, 0, 0],   // 0
    [1, 0, 0],   // 1
    [-1, 0, 0],  // 2
    [0, 1, 0],   // 3
    [0, -1, 0],  // 4
    [0, 0, 1],   // 5
    [0, 0, -1],  // 6
    [1, 1, 0],   // 7
    [-1, -1, 0], // 8
    [1, -1, 0],  // 9
    [-1, 1, 0],  // 10
    [1, 0, 1],   // 11
    [-1, 0, -1], // 12
    [1, 0, -1],  // 13
    [-1, 0, 1],  // 14
    [0, 1, 1],   // 15
    [0, -1, -1], // 16
    [0, 1, -1],  // 17
    [0, -1, 1],  // 18
];

pub const D3Q19_W: [f32; D3Q19_Q] = [
    1.0 / 3.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
];

// ============================================================================
// D3Q27
// ============================================================================

pub const D3Q27_Q: usize = 27;

pub const D3Q27_C: [[i32; 3]; D3Q27_Q] = [
    [0, 0, 0],    // 0
    [1, 0, 0],    // 1
    [-1, 0, 0],   // 2
    [0, 1, 0],    // 3
    [0, -1, 0],   // 4
    [0, 0, 1],    // 5
    [0, 0, -1],   // 6
    [1, 1, 0],    // 7
    [-1, -1, 0],  // 8
    [1, -1, 0],   // 9
    [-1, 1, 0],   // 10
    [1, 0, 1],    // 11
    [-1, 0, -1],  // 12
    [1, 0, -1],   // 13
    [-1, 0, 1],   // 14
    [0, 1, 1],    // 15
    [0, -1, -1],  // 16
    [0, 1, -1],   // 17
    [0, -1, 1],   // 18
    [1, 1, 1],    // 19
    [-1, -1, -1], // 20
    [1, 1, -1],   // 21
    [-1, -1, 1],  // 22
    [1, -1, 1],   // 23
    [-1, 1, -1],  // 24
    [-1, 1, 1],   // 25
    [1, -1, -1],  // 26
];

pub const D3Q27_W: [f32; D3Q27_Q] = [
    8.0 / 27.0,
    2.0 / 27.0,
    2.0 / 27.0,
    2.0 / 27.0,
    2.0 / 27.0,
    2.0 / 27.0,
    2.0 / 27.0,
    1.0 / 54.0,
    1.0 / 54.0,
    1.0 / 54.0,
    1.0 / 54.0,
    1.0 / 54.0,
    1.0 / 54.0,
    1.0 / 54.0,
    1.0 / 54.0,
    1.0 / 54.0,
    1.0 / 54.0,
    1.0 / 54.0,
    1.0 / 54.0,
    1.0 / 216.0,
    1.0 / 216.0,
    1.0 / 216.0,
    1.0 / 216.0,
    1.0 / 216.0,
    1.0 / 216.0,
    1.0 / 216.0,
    1.0 / 216.0,
];

// ============================================================================
// D2Q5 and D3Q7 (Thermal Advection-Diffusion)
// ============================================================================

pub const D2Q5_Q: usize = 5;

pub const D2Q5_C: [[i32; 3]; D2Q5_Q] = [
    [0, 0, 0],  // 0
    [1, 0, 0],  // 1
    [-1, 0, 0], // 2
    [0, 1, 0],  // 3
    [0, -1, 0], // 4
];

pub const D2Q5_W: [f32; D2Q5_Q] = [0.5, 0.125, 0.125, 0.125, 0.125];

pub const D3Q7_Q: usize = 7;

pub const D3Q7_C: [[i32; 3]; D3Q7_Q] = [
    [0, 0, 0],  // 0
    [1, 0, 0],  // 1
    [-1, 0, 0], // 2
    [0, 1, 0],  // 3
    [0, -1, 0], // 4
    [0, 0, 1],  // 5
    [0, 0, -1], // 6
];

pub const D3Q7_W: [f32; D3Q7_Q] = [0.25, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125];

#[cfg(test)]
mod tests {
    use super::*;

    fn verify_hydro_isotropy(kind: LatticeKind) {
        let c = kind.velocities();
        let w = kind.weights();
        let d = kind.dim();
        let q = kind.q();
        assert_eq!(c.len(), q);
        assert_eq!(w.len(), q);

        for i in 0..q {
            let opp = opposite(i);
            assert_eq!(c[opp], [-c[i][0], -c[i][1], -c[i][2]]);
            assert!((w[opp] - w[i]).abs() < 1e-7);
        }

        let sum_w: f64 = w.iter().map(|&x| x as f64).sum();
        assert!((sum_w - 1.0).abs() < 1e-6, "{} sum_w={sum_w}", kind.name());

        for a in 0..d {
            let mut m1 = 0.0_f64;
            for i in 0..q {
                m1 += (w[i] as f64) * (c[i][a] as f64);
            }
            assert!(m1.abs() < 1e-7);

            for b in 0..d {
                let mut m2 = 0.0_f64;
                for i in 0..q {
                    m2 += (w[i] as f64) * (c[i][a] as f64) * (c[i][b] as f64);
                }
                let expected = if a == b { CS2 as f64 } else { 0.0 };
                assert!(
                    (m2 - expected).abs() < 1e-6,
                    "{} m2[{a},{b}]={m2} != {expected}",
                    kind.name()
                );
            }
        }

        // 4th-order isotropy
        for a in 0..d {
            for b in 0..d {
                for g in 0..d {
                    for h in 0..d {
                        let mut m4 = 0.0_f64;
                        for i in 0..q {
                            m4 += (w[i] as f64)
                                * (c[i][a] as f64)
                                * (c[i][b] as f64)
                                * (c[i][g] as f64)
                                * (c[i][h] as f64);
                        }
                        let delta = |x: usize, y: usize| if x == y { 1.0 } else { 0.0 };
                        let expected = (CS2 as f64)
                            * (CS2 as f64)
                            * (delta(a, b) * delta(g, h)
                                + delta(a, g) * delta(b, h)
                                + delta(a, h) * delta(b, g));
                        assert!(
                            (m4 - expected).abs() < 1e-6,
                            "{} m4[{a},{b},{g},{h}]={m4} != {expected}",
                            kind.name()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn hydro_lattices_satisfy_isotropy() {
        verify_hydro_isotropy(LatticeKind::D2Q9);
        verify_hydro_isotropy(LatticeKind::D3Q19);
        verify_hydro_isotropy(LatticeKind::D3Q27);

        let d3q27_m6: f64 = D3Q27_C
            .iter()
            .zip(D3Q27_W.iter())
            .map(|(c, &w)| (w as f64) * ((c[0] * c[1] * c[2]).pow(2) as f64))
            .sum();
        assert!((d3q27_m6 - 1.0 / 27.0).abs() < 1e-6);
    }

    #[test]
    fn thermal_lattices_satisfy_moments() {
        for kind in [ThermalLatticeKind::D2Q5, ThermalLatticeKind::D3Q7] {
            let c = kind.velocities();
            let w = kind.weights();
            let d = kind.dim();
            let sum_w: f64 = w.iter().map(|&x| x as f64).sum();
            assert!((sum_w - 1.0).abs() < 1e-7);

            for a in 0..d {
                for b in 0..d {
                    let m2: f64 = c
                        .iter()
                        .zip(w.iter())
                        .map(|(ci, &wi)| (wi as f64) * (ci[a] as f64) * (ci[b] as f64))
                        .sum();
                    let expected = if a == b { CS2_THERMAL as f64 } else { 0.0 };
                    assert!((m2 - expected).abs() < 1e-7);
                }
            }
        }
    }
}
