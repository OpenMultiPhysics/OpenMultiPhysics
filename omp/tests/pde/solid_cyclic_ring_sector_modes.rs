//! Cyclic-symmetry modal analysis: one 30° sector of a thin ring (N = 12) against the full ring.
//!
//! Steel ring (E = 210 GPa, ν = 0.3, ρ = 7850 kg/m³), radii 90–100 mm, in-plane plane stress, Q8
//! (2 × 4 elements per sector). The full ring is the same sector mesh rotated 12 times and merged, so
//! the union of the sector spectra over the harmonic indices k = 0 … 6 (each 0 < k < 6 counted twice)
//! must reproduce the full-ring spectrum to solver precision (1e-6 relative here). The k = 2 lowest
//! frequency is also compared with the inextensional thin-ring flexural mode
//! ω_n = √(E h² / (12 ρ R⁴)) n (n² − 1)/√(n² + 1) (Love 1927; Blevins 1979, Table 12-1) within 3 %.
//! (Prototype: max relative deviation 1.1e-10 over the first 24 elastic modes; n = 2 ring theory −0.39 %.)

use crate::common::assert_abs_below;
use omp::pde::eigen::sym_eigs;
use omp::pde::solid::cyclic::{CyclicSymmetry, pair_sector_nodes, sector_modes};
use omp::pde::solid::mat::{PlaneKind, iso_plane};
use omp::pde::solid::mesh2d::{BlendOptions, ElemKind, Mesh2d, uniform};
use omp::pde::solid::solid2d::Solid2d;
use std::f64::consts::PI;

#[test]
fn solid_cyclic_ring_sector_modes() {
    let (ri, ro, nsec) = (0.09f64, 0.1f64, 12usize);
    let (e, nu, rho) = (210.0e9f64, 0.3f64, 7850.0f64);
    let alpha = 2.0 * PI / nsec as f64;
    let inner = move |t: f64| [ri * (alpha * t).cos(), ri * (alpha * t).sin()];
    let outer = move |t: f64| [ro * (alpha * t).cos(), ro * (alpha * t).sin()];
    let sector = Mesh2d::blended(
        &inner,
        &outer,
        &uniform(0.0, 1.0, 4),
        &uniform(0.0, 1.0, 2),
        ElemKind::Q8,
        BlendOptions::default(),
    );
    let mk = |mesh: Mesh2d| {
        let mut s = Solid2d::new(mesh, vec![iso_plane(e, nu, PlaneKind::Stress)], 0.01);
        s.rho = vec![rho];
        s
    };
    let sec = mk(sector.clone());
    let cyc =
        CyclicSymmetry { n_sectors: nsec, pairs: pair_sector_nodes(&sec.mesh.nodes, nsec, 1e-9), dofs_per_node: 2 };
    assert_eq!(cyc.pairs.len(), 5, "Q8 sector boundary has 5 nodes");
    let (ks, ms) = (sec.stiffness(), sec.mass());
    let mut union: Vec<f64> = Vec::new();
    let mut f_k2 = 0.0f64;
    for k in 0..=nsec / 2 {
        let modes = sector_modes(sec.ndof(), &ks, &ms, &[], &cyc, k, 6).unwrap();
        let mult = if k == 0 || 2 * k == nsec { 1 } else { 2 };
        for &f in &modes.freqs_hz {
            for _ in 0..mult {
                union.push(f);
            }
        }
        if k == 2 {
            f_k2 = modes.freqs_hz[0];
        }
        println!("k = {k}: {:?}", modes.freqs_hz.iter().map(|f| format!("{f:.2}")).collect::<Vec<_>>());
    }
    union.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let mut full_mesh = sector.clone();
    for s in 1..nsec {
        full_mesh.append(&sector.rotated(s as f64 * alpha));
    }
    full_mesh.merge_coincident(1e-9);
    let full = mk(full_mesh);
    let (kf, mf) = (full.stiffness(), full.mass());
    let tk: f64 = kf.iter().filter(|t| t.0 == t.1).map(|t| t.2).sum();
    let tm: f64 = mf.iter().filter(|t| t.0 == t.1).map(|t| t.2).sum();
    // residual tolerance 1e-9: the relative residual ‖Kx − λMx‖ / ((|λ| + |σ| + ..)‖Mx‖) of this SI-unit problem
    // (K ~ 1e9, M ~ 1e-3) does not fall below round-off ~2e-10, which a 1e-10 target never reaches
    let res = sym_eigs(full.ndof(), &kf, &mf, 30, -1e-6 * tk / tm, None, 1e-9, 500).unwrap();
    let mut ff: Vec<f64> = res.values.iter().map(|w| w.max(0.0).sqrt() / (2.0 * PI)).collect();
    ff.sort_by(|a, b| a.partial_cmp(b).unwrap());
    // compare the elastic modes (skip the 3 rigid-body modes) up to the first 24
    let mut worst = 0.0f64;
    for i in 3..27 {
        worst = worst.max((ff[i] - union[i]).abs() / ff[i]);
    }
    let hring = ro - ri;
    let rm = 0.5 * (ri + ro);
    let w2 = (e * hring * hring / (12.0 * rho * rm.powi(4))).sqrt() * 2.0 * 3.0 / 5.0f64.sqrt();
    let f2 = w2 / (2.0 * PI);
    println!(
        "full ring vs sector union: max rel. deviation {worst:.2e}; k = 2: {f_k2:.2} Hz vs ring theory {f2:.2} Hz ({:+.2} %)",
        100.0 * (f_k2 / f2 - 1.0)
    );
    assert!(ff[..3].iter().all(|f| *f < 1.0), "three rigid-body modes");
    assert!(worst < 1e-6, "sector harmonics must reproduce the full ring");
    assert_abs_below(f_k2 / f2, 1.0, 0.03, "n = 2 ring mode");
}


// Merged from pde/solid_component_ring_cyclic_modes.rs
mod merged_solid_component_ring_cyclic_modes {
    // End-to-end run of the `solid_ring_cyclic_modes` example (component `solid_elastic_2d`, Modal):
    // one 30° sector of a thin ring with cyclic-symmetry constraints, solved for every harmonic index
    // k = 0..6, mode shapes expanded to the sector as Fields frames.
    //
    // Expected (thin-ring in-plane bending f_k = f_1 k (k² − 1) / √(k² + 1), Rao 2007, Eq. 13.15;
    // prototype of the same run): k = 2 at 703.8 Hz (−0.39 %), k = 3 −1.2 % (the ring is not thin
    // enough for the higher harmonics: shear and rotary inertia lower them by up to 5 % at k = 6).
    // k = 0 and 1 contain the rigid rotation and translations (≈ 0 Hz). Asserted: k = 2 within 1 %,
    // k = 3 within 2 %, rigid modes below 1 Hz, 7 × 4 mode-shape frames.

    use crate::common::run_case;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn solid_component_ring_cyclic_modes() {
        let d = omp::demos::demos().into_iter().find(|d| d.id == "solid_ring_cyclic_modes").expect("example");
        let r = run_case(&(d.build)(), 0, &AtomicBool::new(false), &mut |_| {});
        assert!(r.error.is_none(), "{:?}\n{}", r.error, r.log.join("\n"));
        let m = |name: &str| -> f64 {
            r.metrics.iter().find(|x| x.0 == "Ring sector" && x.1 == name).unwrap_or_else(|| panic!("metric {name}")).2
        };
        let (d2, d3) = (m("deviation from ring theory k=2"), m("deviation from ring theory k=3"));
        println!("k=2 {:.2} Hz ({d2:+.4}), k=3 {:.2} Hz ({d3:+.4})", m("f k=2 mode 1"), m("f k=3 mode 1"));
        assert!(d2.abs() < 0.01 && d3.abs() < 0.02);
        assert!(m("f k=0 mode 1").abs() < 1.0 && m("f k=1 mode 1").abs() < 1.0);
        let fr =
            r.pde_fields.iter().find(|x| x.comp == "Ring sector" && x.field == "mode shape |u|").expect("mode shapes");
        assert_eq!(fr.frames.len(), 7 * 4);
        assert!(fr.frames.iter().flat_map(|f| &f.values).all(|v| v.is_finite()));
    }
}
