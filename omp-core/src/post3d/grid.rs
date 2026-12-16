//! Uniform cell-centered grids: the volume frames of the lattice Boltzmann CFD domains and any
//! structured result. Provides the same gradient / sampling interface as [`super::TetMesh`] so the
//! field calculator, vortex identification and probes work on both.

use super::{Domain3, Sample3, V3};
use std::collections::BTreeMap;

/// Cell-centered fields on a uniform `n[0] x n[1] x n[2]` grid over the box `[lo, lo + size]`.
/// Cell `(i, j, k)` is stored at `i + n0 * (j + n1 * k)` (x fastest), its centre is
/// `lo + (i + 1/2, j + 1/2, k + 1/2) * size / n`.
#[derive(Clone, Debug, Default)]
pub struct Grid3 {
    pub n: [usize; 3],
    pub lo: V3,
    pub size: V3,
    pub fields: BTreeMap<String, Vec<f64>>,
    /// cells inside solid bodies (empty: none); their values are not meaningful
    pub solid: Vec<bool>,
}

impl Grid3 {
    pub fn new(n: [usize; 3], lo: V3, size: V3) -> Grid3 {
        Grid3 { n, lo, size, fields: BTreeMap::new(), solid: Vec::new() }
    }

    pub fn n_cells(&self) -> usize {
        self.n[0] * self.n[1] * self.n[2]
    }

    /// Cell sizes `[dx, dy, dz]`.
    pub fn spacing(&self) -> V3 {
        [self.size[0] / self.n[0] as f64, self.size[1] / self.n[1] as f64, self.size[2] / self.n[2] as f64]
    }

    #[inline]
    pub fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        i + self.n[0] * (j + self.n[1] * k)
    }

    /// Centre of cell `c`.
    pub fn center(&self, c: usize) -> V3 {
        let i = c % self.n[0];
        let j = (c / self.n[0]) % self.n[1];
        let k = c / (self.n[0] * self.n[1]);
        let d = self.spacing();
        [
            self.lo[0] + (i as f64 + 0.5) * d[0],
            self.lo[1] + (j as f64 + 0.5) * d[1],
            self.lo[2] + (k as f64 + 0.5) * d[2],
        ]
    }

    pub fn add_field(&mut self, name: &str, v: Vec<f64>) -> Result<(), String> {
        if v.len() != self.n_cells() {
            return Err(format!("field '{name}' has {} values, grid has {} cells", v.len(), self.n_cells()));
        }
        self.fields.insert(name.to_string(), v);
        Ok(())
    }

    /// Grid of a CFD volume frame (`cfd::viz::VolFrame`): fields `ux`, `uy`, `uz` [m/s], `p` [Pa], `temp` [K]
    /// and `extra0`, `extra1`, ...; `lo` is the lower corner of the box (`FieldFrame::lo`) and `size`
    /// the box size (`DomainViz::size`).
    pub fn from_cfd_volume(vol: &crate::cfd::viz::VolFrame, lo: V3, size: V3) -> Result<Grid3, String> {
        let nb = vol.n[0] * vol.n[1] * vol.n[2];
        if nb == 0 || vol.ux.len() != nb || vol.uy.len() != nb || vol.uz.len() != nb || vol.p.len() != nb {
            return Err("CFD volume frame has no complete velocity / pressure volume".into());
        }
        if size.iter().any(|s| !(*s > 0.0)) {
            return Err("CFD volume frame needs the box size".into());
        }
        let dec = |q: &crate::cfd::viz::QField| -> Vec<f64> { q.decode().into_iter().map(|x| x as f64).collect() };
        let mut g = Grid3::new(vol.n, lo, size);
        g.add_field("ux", dec(&vol.ux))?;
        g.add_field("uy", dec(&vol.uy))?;
        g.add_field("uz", dec(&vol.uz))?;
        g.add_field("p", dec(&vol.p))?;
        if vol.temp.len() == nb {
            g.add_field("temp", dec(&vol.temp))?;
        }
        for (k, q) in vol.extra.iter().enumerate() {
            if q.len() == nb {
                g.add_field(&format!("extra{k}"), dec(q))?;
            }
        }
        if vol.solid.len() == nb {
            g.solid = vol.solid.iter().map(|s| *s >= 128).collect();
        }
        Ok(g)
    }

    /// Derivative of `f` along `axis` (central differences, second-order one-sided at the border).
    fn derivative(&self, f: &[f64], axis: usize) -> Vec<f64> {
        let n = self.n;
        let d = self.spacing()[axis];
        let mut out = vec![0.0; f.len()];
        for k in 0..n[2] {
            for j in 0..n[1] {
                for i in 0..n[0] {
                    let c = [i, j, k];
                    let m = c[axis];
                    let at = |q: usize| -> f64 {
                        let mut cc = c;
                        cc[axis] = q;
                        f[cc[0] + n[0] * (cc[1] + n[1] * cc[2])]
                    };
                    let len = n[axis];
                    let g = if len < 2 {
                        0.0
                    } else if m == 0 {
                        if len >= 3 { (-3.0 * at(0) + 4.0 * at(1) - at(2)) / (2.0 * d) } else { (at(1) - at(0)) / d }
                    } else if m == len - 1 {
                        if len >= 3 {
                            (3.0 * at(m) - 4.0 * at(m - 1) + at(m - 2)) / (2.0 * d)
                        } else {
                            (at(m) - at(m - 1)) / d
                        }
                    } else {
                        (at(m + 1) - at(m - 1)) / (2.0 * d)
                    };
                    out[i + n[0] * (j + n[1] * k)] = g;
                }
            }
        }
        out
    }

    /// Trilinear value of `f` at `x` (None outside the box).
    pub fn trilinear(&self, f: &[f64], x: V3) -> Option<f64> {
        let d = self.spacing();
        let mut i0 = [0usize; 3];
        let mut i1 = [0usize; 3];
        let mut w = [0.0; 3];
        for k in 0..3 {
            let tol = 1e-9 * self.size[k];
            if x[k] < self.lo[k] - tol || x[k] > self.lo[k] + self.size[k] + tol {
                return None;
            }
            let g = ((x[k] - self.lo[k]) / d[k] - 0.5).clamp(0.0, (self.n[k] - 1) as f64);
            let i = (g.floor() as usize).min(self.n[k] - 1);
            i0[k] = i;
            i1[k] = (i + 1).min(self.n[k] - 1);
            w[k] = g - i as f64;
        }
        let at = |i: usize, j: usize, k: usize| f[self.idx(i, j, k)];
        let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
        let x00 = lerp(at(i0[0], i0[1], i0[2]), at(i1[0], i0[1], i0[2]), w[0]);
        let x10 = lerp(at(i0[0], i1[1], i0[2]), at(i1[0], i1[1], i0[2]), w[0]);
        let x01 = lerp(at(i0[0], i0[1], i1[2]), at(i1[0], i0[1], i1[2]), w[0]);
        let x11 = lerp(at(i0[0], i1[1], i1[2]), at(i1[0], i1[1], i1[2]), w[0]);
        Some(lerp(lerp(x00, x10, w[1]), lerp(x01, x11, w[1]), w[2]))
    }
}

impl Domain3 for Grid3 {
    fn n_points(&self) -> usize {
        self.n_cells()
    }
    fn point(&self, i: usize) -> V3 {
        self.center(i)
    }
    fn grad_scalar(&self, f: &[f64]) -> Vec<V3> {
        let gx = self.derivative(f, 0);
        let gy = self.derivative(f, 1);
        let gz = self.derivative(f, 2);
        (0..f.len()).map(|c| [gx[c], gy[c], gz[c]]).collect()
    }
    fn weights(&self) -> Vec<f64> {
        let d = self.spacing();
        vec![d[0] * d[1] * d[2]; self.n_cells()]
    }
}

impl Sample3 for Grid3 {
    fn sample(&self, f: &[f64], x: V3) -> Option<f64> {
        self.trilinear(f, x)
    }
}
