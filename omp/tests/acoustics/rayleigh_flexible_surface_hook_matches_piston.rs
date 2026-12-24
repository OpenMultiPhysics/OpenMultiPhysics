//! The structural -> acoustic hook of the Rayleigh radiator (`run_flex`): nodal velocities of an FE surface at the
//! analysis frequencies become spectra of radiated power, radiation efficiency, rms velocity and SPL. A synthetic
//! surface (the 16-ring triangle disc of a = 50 mm moving as a rigid piston along +z at 1 m/s) must give the closed-form
//! piston efficiency R1(2ka) and on-axis pressure of the example's radiator (observation point (0, 0, 0.5)).
//! Triangles with the outward normal along the baffle normal radiate (a solid face); the same disc with the opposite
//! winding faces away and must be rejected with a clear message, while "all triangles, normals turned" radiates it.

use crate::common::*;
use num_complex::Complex64 as C;
use omp::acoustics1d::{link, rayleigh as ry};
use omp::wbm_link::FlexSurface;
use std::f64::consts::PI;

fn surface(flip: bool, freqs: &[f64]) -> FlexSurface {
    let (verts, mut tris) = ry::disc_mesh(0.05, 16);
    if flip {
        for t in tris.iter_mut() {
            t.swap(1, 2);
        }
    }
    let vel = freqs.iter().map(|_| vec![[C::new(0.0, 0.0), C::new(0.0, 0.0), C::new(1.0, 0.0)]; verts.len()]).collect();
    FlexSurface { name: "Disc".into(), verts, tris, freqs: freqs.to_vec(), vel }
}

#[test]
fn flexible_surface_hook_reproduces_the_piston_and_selects_faces() {
    let mut p = demo_id("ac1d_baffled_radiation");
    let id = p.components.iter().find(|c| c.name == "Piston").unwrap().id;
    let freqs = [300.0, 1090.0, 3000.0];
    let spectra = link::run_flex(&p, 0, id, &surface(false, &freqs)).unwrap();
    let get = |name: &str| {
        spectra.iter().find(|s| s.name == name).unwrap_or_else(|| panic!("no spectrum {name}")).data.clone()
    };
    let sigma = get("radiation efficiency");
    let sp = get("SPL at point 1");
    let (rho, c, a) = (1.204, 343.2, 0.05);
    for (i, f) in freqs.iter().enumerate() {
        let k = 2.0 * PI * f / c;
        let exact = ry::piston_efficiency(k, a);
        assert_abs_below(sigma[i] / exact, 1.0, 5e-3, &format!("{f} Hz: σ = {} vs {exact}", sigma[i]));
        let pe = ry::piston_axis_pressure(rho, c, a, 1.0, k, 0.5).norm();
        let spl = 20.0 * (pe / std::f64::consts::SQRT_2 / 20e-6).log10();
        assert_abs_below(sp[i], spl, 0.05, &format!("{f} Hz: SPL"));
        assert_abs_below(
            get("surface velocity (rms)")[i],
            1.0 / std::f64::consts::SQRT_2,
            1e-9,
            "rms velocity of a unit amplitude",
        );
    }
    // backward facing winding: rejected for solids, radiating for shells
    let e = link::run_flex(&p, 0, id, &surface(true, &freqs)).unwrap_err();
    assert!(e.contains("faces the baffle"), "{e}");
    let comp = p.components.iter_mut().find(|c| c.id == id).unwrap();
    comp.params.insert("faces".into(), Value::Choice(omp::acoustics1d::FACES_TURNED.into()));
    let s2 = link::run_flex(&p, 0, id, &surface(true, &freqs)).unwrap();
    let sigma2 = s2.iter().find(|s| s.name == "radiation efficiency").unwrap().data.clone();
    for (a, b) in sigma.iter().zip(&sigma2) {
        assert_abs_below(*a, *b, 1e-9, "turned normals");
    }
}
