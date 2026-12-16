//! Elastohydrodynamic film thickness of rolling contacts (isothermal, fully flooded, Newtonian).
//!
//! * Point contact (ball bearings), Hamrock & Dowson (1977):
//!   $H_{min} = 3.63\, U^{0.68} G^{0.49} W^{-0.073} (1 - e^{-0.68 k})$,
//!   $H_c = 2.69\, U^{0.67} G^{0.53} W^{-0.067} (1 - 0.61 e^{-0.73 k})$,
//!   with $U = \eta_0 u / (E' R_x)$, $G = \alpha E'$, $W = w / (E' R_x^2)$, $H = h / R_x$ and the
//!   ellipticity $k = 1.0339 (R_y/R_x)^{0.636}$.
//! * Line contact (roller bearings), Pan & Hamrock (1989):
//!   $H_{min} = 1.714\, W'^{-0.128} U^{0.694} G^{0.568}$, $H_c = 2.922\, W'^{-0.166} U^{0.692} G^{0.470}$,
//!   with $W' = w' / (E' R_x)$ (load per unit length $w'$).
//!
//! $u$ is the mean entraining velocity $(u_1 + u_2)/2$, $\eta_0$ the viscosity at ambient pressure,
//! $\alpha$ the pressure-viscosity coefficient and $E'$ the effective modulus
//! $2 / ((1-\nu_1^2)/E_1 + (1-\nu_2^2)/E_2)$.

/// Minimum and central film thickness [m].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Film {
    pub h_min: f64,
    pub h_c: f64,
}

/// Hamrock–Dowson point-contact film thickness. `rx` is the effective radius in the rolling
/// direction, `ry` the transverse one, `w` the contact load [N]. Zero when there is no
/// entrainment or no load.
pub fn point_contact(eta0: f64, alpha_pv: f64, u: f64, rx: f64, ry: f64, w: f64, e_eff: f64) -> Film {
    if !(eta0 > 0.0 && u.abs() > 0.0 && w > 0.0 && rx > 0.0 && ry > 0.0 && e_eff > 0.0) {
        return Film::default();
    }
    let k = 1.0339 * (ry / rx).powf(0.636);
    let uu = eta0 * u.abs() / (e_eff * rx);
    let g = alpha_pv.max(0.0) * e_eff;
    let ww = w / (e_eff * rx * rx);
    Film {
        h_min: rx * 3.63 * uu.powf(0.68) * g.powf(0.49) * ww.powf(-0.073) * (1.0 - (-0.68 * k).exp()),
        h_c: rx * 2.69 * uu.powf(0.67) * g.powf(0.53) * ww.powf(-0.067) * (1.0 - 0.61 * (-0.73 * k).exp()),
    }
}

/// Pan–Hamrock line-contact film thickness for the load per unit length `w_len` [N/m].
pub fn line_contact(eta0: f64, alpha_pv: f64, u: f64, rx: f64, w_len: f64, e_eff: f64) -> Film {
    if !(eta0 > 0.0 && u.abs() > 0.0 && w_len > 0.0 && rx > 0.0 && e_eff > 0.0) {
        return Film::default();
    }
    let uu = eta0 * u.abs() / (e_eff * rx);
    let g = alpha_pv.max(0.0) * e_eff;
    let ww = w_len / (e_eff * rx);
    Film {
        h_min: rx * 1.714 * ww.powf(-0.128) * uu.powf(0.694) * g.powf(0.568),
        h_c: rx * 2.922 * ww.powf(-0.166) * uu.powf(0.692) * g.powf(0.470),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The dimensionless groups and exponents of Hamrock–Dowson, evaluated by hand for a
    /// 12.7 mm ball on the inner race of a 65 mm pitch-diameter bearing (Rx = 5.11 mm,
    /// Ry = 82.6 mm), E' = 228.6 GPa, η0 = 0.04 Pa s, α = 2e-8 1/Pa, u = 10 m/s, w = 1000 N.
    #[test]
    fn hamrock_dowson_point_contact() {
        let (eta0, alpha, u, rx, ry, w, ep) =
            (0.04f64, 2e-8f64, 10.0f64, 5.11e-3f64, 82.6e-3f64, 1000.0f64, 228.6e9f64);
        let f = point_contact(eta0, alpha, u, rx, ry, w, ep);
        let k = 1.0339 * (ry / rx).powf(0.636);
        let (uu, g, ww) = (eta0 * u / (ep * rx), alpha * ep, w / (ep * rx * rx));
        let hc = rx * 2.69 * uu.powf(0.67) * g.powf(0.53) * ww.powf(-0.067) * (1.0 - 0.61 * (-0.73 * k).exp());
        assert!((f.h_c - hc).abs() < 1e-15);
        // central film of the order of 0.5 µm and above the minimum film
        assert!(f.h_c > 0.2e-6 && f.h_c < 2e-6, "h_c = {}", f.h_c);
        assert!(f.h_min < f.h_c);
        // speed exponent 0.67 of the central film, load exponent -0.067
        let f2 = point_contact(eta0, alpha, 2.0 * u, rx, ry, w, ep);
        assert!((f2.h_c / f.h_c - 2f64.powf(0.67)).abs() < 1e-12);
        let f3 = point_contact(eta0, alpha, u, rx, ry, 10.0 * w, ep);
        assert!((f3.h_c / f.h_c - 10f64.powf(-0.067)).abs() < 1e-12);
        assert_eq!(point_contact(eta0, alpha, 0.0, rx, ry, w, ep), Film::default());
    }

    #[test]
    fn pan_hamrock_line_contact() {
        let (eta0, alpha, u, rx, wl, ep) = (0.04f64, 2e-8f64, 10.0f64, 5e-3f64, 1e5f64, 228.6e9f64);
        let f = line_contact(eta0, alpha, u, rx, wl, ep);
        assert!(f.h_min > 0.0 && f.h_min < f.h_c);
        let f2 = line_contact(eta0, alpha, u, rx, 2.0 * wl, ep);
        assert!((f2.h_min / f.h_min - 2f64.powf(-0.128)).abs() < 1e-12);
    }
}
