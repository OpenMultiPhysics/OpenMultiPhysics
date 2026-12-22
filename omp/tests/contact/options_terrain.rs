//! Analytic surface presets of the `heightfield` terrain: Flat, Ramp, Bowl and Ridged.
//!
//! Documented definitions of the presets (component help): Flat, z = 0 everywhere; Ramp, rising linearly along x by the
//! `amplitude` (total rise): z(-lx/2, y) = 0, z(0, y) = amplitude / 2, z(+lx/2, y) = amplitude, independent of y; Bowl, a paraboloid with the 'edge rise' `amplitude`, so with
//! the extent (lx, ly): z(0, 0) = 0, z(+-lx/2, 0) = z(0, +-ly/2) = amplitude, z(+-lx/2, +-ly/2) = 2 amplitude, rising
//! monotonically with the distance from the centre; Ridged, `amplitude` times the product of (1 - |sin(k x)|) and
//! (1 - |sin(k y)|), k = 2 pi / wavelength: crests of the height `amplitude` on the lines x = n lambda/2 and y = n lambda/2,
//! the valley floor z = 0 on x = lambda/4 + n lambda/2 and on y = lambda/4 + n lambda/2, never above `amplitude`.
//!
//! The geometry of the surface is read from the collision mesh of the assembled model; a box that rests on the Bowl
//! centre touches the paraboloid z = a (x^2 + y^2) (a = 4 amplitude / lx^2 = 1 for amplitude 1 and lx = 2) with its four
//! bottom corners (+-0.1, +-0.1), the highest points of the footprint, so the centre of the 0.2 m cube rests at
//! 0.1 + 0.02 = 0.12 m (a flat floor gives 0.10 m). The grid spacing 0.02 m puts a node at every corner.

use crate::common::*;
use omp::assemble::{Visual, assemble};
use omp::model::{ContactMethod, LinearSolver, SteppingMode};

/// Vertices (x, y, z) of the collision mesh of the heightfield `Ground` of `p`.
fn surface(p: &Project) -> Vec<[f64; 3]> {
    let built = assemble(p, 0).expect("assembly");
    built
        .visuals
        .iter()
        .find_map(|v| match v {
            Visual::Body { name, surf: Some(s), .. } if name == "Ground" => {
                Some(s.verts.iter().map(|q| [q[0] as f64, q[1] as f64, q[2] as f64]).collect::<Vec<_>>())
            }
            _ => None,
        })
        .expect("terrain surface")
}

fn terrain(preset: &str, n_side: i64, l: f64, amp: f64, wavelength: f64) -> Project {
    let mut bld = B::new("terrain", "");
    bld.add(
        "heightfield",
        "Ground",
        0.0,
        0.0,
        &[
            ("preset", ch(preset)),
            ("nx", i(n_side)),
            ("ny", i(n_side)),
            ("lx", n(l)),
            ("ly", n(l)),
            ("amplitude", n(amp)),
            ("wavelength", n(wavelength)),
            ("swept_radius", n(0.0)),
        ],
    );
    bld.p
}

#[test]
fn flat_ramp_bowl_and_ridged_presets_have_the_documented_heights() {
    let (l, amp, wl) = (8.0, 0.8, 4.0);
    let tol = 1e-6;
    let at = |s: &[[f64; 3]], x: f64, y: f64| -> f64 {
        s.iter().find(|q| (q[0] - x).abs() < 1e-6 && (q[1] - y).abs() < 1e-6).unwrap_or_else(|| panic!("no node at ({x}, {y})"))[2]
    };
    let presets = [
        ("heightfield", "preset", "Flat"),
        ("heightfield", "preset", "Ramp"),
        ("heightfield", "preset", "Bowl"),
        ("heightfield", "preset", "Ridged"),
    ];
    for (kind, key, option) in presets {
        assert_eq!((kind, key), ("heightfield", "preset"));
        let s = surface(&terrain(option, 81, l, amp, wl));
        match option {
            "Flat" => {
                let top = s.iter().map(|q| q[2]).fold(f64::NEG_INFINITY, f64::max);
                let bottom = s.iter().map(|q| q[2]).fold(f64::INFINITY, f64::min);
                assert!(top.abs() < tol && bottom.abs() < tol, "{option}: heights in [{bottom}, {top}] against 0");
            }
            "Ramp" => {
                // linear in x with the total rise `amplitude`, independent of y (grid nodes are exact in f32 at 0.1 m spacing to 1e-6)
                for (x, y, want) in
                    [(-0.5 * l, 0.0, 0.0), (0.0, 0.0, 0.5 * amp), (0.5 * l, 0.0, amp), (1.0, -3.0, amp * (1.0 / l + 0.5)), (1.0, 2.5, amp * (1.0 / l + 0.5))]
                {
                    let z = at(&s, x, y);
                    assert!((z - want).abs() < tol * 10.0, "{option}: z({x}, {y}) = {z} against {want}");
                }
            }
            "Bowl" => {
                assert!(at(&s, 0.0, 0.0).abs() < tol, "centre {}", at(&s, 0.0, 0.0));
                for (x, y, want) in [(0.5 * l, 0.0, amp), (-0.5 * l, 0.0, amp), (0.0, 0.5 * l, amp), (0.5 * l, 0.5 * l, 2.0 * amp)] {
                    let z = at(&s, x, y);
                    assert!((z - want).abs() < tol * 10.0, "{option}: z({x}, {y}) = {z} against {want}");
                }
                // paraboloid: the height is the amplitude times the squared normalised distance, monotonic outwards
                let z1 = at(&s, 1.0, 0.0);
                assert!((z1 - amp * (2.0 * 1.0 / l).powi(2)).abs() < tol * 10.0, "{option}: z(1, 0) = {z1}");
                assert!(at(&s, 2.0, 0.0) > z1 && at(&s, 3.0, 0.0) > at(&s, 2.0, 0.0), "{option}: not rising outwards");
            }
            _ => {
                let crest = at(&s, 0.0, 0.0);
                assert!((crest - amp).abs() < tol * 10.0, "{option}: crest {crest} against the amplitude {amp}");
                for y in [-3.0, -1.0, 0.0, 0.5, 2.0] {
                    assert!(at(&s, 0.5 * wl / 2.0, y).abs() < tol * 10.0, "{option}: valley floor at x = lambda/4, y = {y}");
                }
                let top = s.iter().map(|q| q[2]).fold(f64::NEG_INFINITY, f64::max);
                let bottom = s.iter().map(|q| q[2]).fold(f64::INFINITY, f64::min);
                assert!((top - amp).abs() < tol * 10.0 && bottom > -tol, "{option}: heights in [{bottom}, {top}] against [0, {amp}]");
            }
        }
        // Also run a short transient drop onto each preset to verify live heightfield collision matches z(0, 0).
        let (x0, y0, expected_z) = match option {
            "Flat" => (0.0, 0.0, 0.10),
            "Ramp" => (0.0, 0.0, 0.5 * amp + 0.10 * (1.0 + (amp / l).powi(2)).sqrt()),
            "Bowl" => (0.0, 0.0, 0.10),
            _ => (0.5 * wl / 2.0, 0.5 * wl / 2.0, 0.10), // valley intersection of Ridged
        };
        let mut bld = B::new("terrain_drop", "");
        bld.add(
            kind,
            "Ground",
            0.0,
            0.0,
            &[
                (key, ch(option)),
                ("nx", i(81)),
                ("ny", i(81)),
                ("lx", n(l)),
                ("ly", n(l)),
                ("amplitude", n(amp)),
                ("wavelength", n(wl)),
                ("swept_radius", n(0.0)),
                ("friction", n(0.9)),
                ("restitution", n(0.0)),
                ("young", n(2e7)),
            ],
        );
        let bx = bld.add(
            "body",
            "Cube",
            150.0,
            0.0,
            &[
                ("mass_mode", ch("Given mass (scaled inertia)")),
                ("mass", n(1.0)),
                ("pos", v3(x0, y0, expected_z + 0.05)),
                ("collide", b(true)),
                ("friction", n(0.9)),
                ("restitution", n(0.0)),
                ("young", n(2e7)),
            ],
        );
        bld.set_geom(bx, box_asset("Cube", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0, 0.0, -9.81];
        p.study.contact_method = ContactMethod::Nsc;
        p.study.solver = Some(LinearSolver::BarzilaiBorwein);
        p.study.collision_envelope = 0.005;
        p.study.collision_margin = 0.002;
        p.study.t_end = 0.45;
        p.study.dt = 1e-3;
        p.study.out_dt = 0.05;
        let r = run(&p, 0);
        let from = r.time.iter().position(|&t| t >= 0.30).unwrap();
        let z_avg = channel(&r, "Cube", "position z")[from..].iter().sum::<f64>() / (r.time.len() - from) as f64;
        measure(&format!("terrain_drop_{option}_z"), z_avg, expected_z);
        assert!(
            (z_avg - expected_z).abs() < 0.015,
            "{option}: dropped cube settled at z={z_avg:.4} m vs expected {expected_z:.4} m"
        );
    }
}

#[test]
fn box_on_the_bowl_rests_on_its_corners_above_the_flat_floor_height() {
    let (kind, key, option) = ("heightfield", "preset", "Bowl");
    assert_eq!((kind, key), ("heightfield", "preset"));
    let mut bld = B::new("bowl box", "");
    bld.add(
        kind,
        "Ground",
        0.0,
        0.0,
        &[
            (key, ch(option)),
            ("nx", i(101)),
            ("ny", i(101)),
            ("lx", n(2.0)),
            ("ly", n(2.0)),
            ("amplitude", n(1.0)),
            ("swept_radius", n(0.0)),
            ("friction", n(0.5)),
            ("restitution", n(0.0)),
            ("young", n(2e7)),
        ],
    );
    let bx = bld.add(
        "body",
        "Cube",
        150.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass (scaled inertia)")),
            ("mass", n(1.0)),
            ("pos", v3(0.0, 0.0, 0.16)),
            ("collide", b(true)),
            ("friction", n(0.5)),
            ("restitution", n(0.0)),
            ("young", n(2e7)),
        ],
    );
    bld.set_geom(bx, box_asset("Cube", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.gravity = [0.0, 0.0, -9.81];
    p.study.contact_method = ContactMethod::Nsc;
    p.study.solver = Some(LinearSolver::BarzilaiBorwein);
    p.study.collision_envelope = 0.005;
    p.study.collision_margin = 0.002;
    p.study.t_end = 0.6;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.02;
    let r = run(&p, 0);
    let from = r.time.iter().position(|&t| t >= 0.45).unwrap();
    let z = channel(&r, "Cube", "position z")[from..].iter().sum::<f64>() / (r.time.len() - from) as f64;
    measure("bowl_box_rest_height", z, 0.12);
    // the corners rest on the paraboloid at 0.02 m; the 2 mm contact margin leaves the cube 0.66 mm low (observed), bound 1.2 mm
    assert!((z - 0.12).abs() < 0.0012, "{option}: the cube rests at {z} m, expected 0.1 + 0.02 = 0.12 m on its corners");
    assert!(z > 0.10 + 0.01, "{option}: the cube must sit above the flat-floor height 0.10 m, z = {z} m");
}

#[test]
fn csv_grid_preset_loads_elevations_and_supports_a_resting_box() {
    let (kind, key, option) = ("heightfield", "preset", "CSV Grid");
    let z_plat = 0.05;
    let csv_path = std::env::temp_dir().join("heightfield_csv_grid_flat.csv");
    let row = std::iter::repeat(format!("{z_plat}")).take(5).collect::<Vec<_>>().join(",");
    let content = std::iter::repeat(row).take(5).collect::<Vec<_>>().join("\n");
    std::fs::write(&csv_path, content).expect("write CSV grid");

    let mut bld = B::new("csv_grid_box", "");
    bld.add(
        kind,
        "Ground",
        0.0,
        0.0,
        &[
            (key, ch(option)),
            ("csv_file", Value::Text(csv_path.to_string_lossy().into_owned())),
            ("lx", n(2.0)),
            ("ly", n(2.0)),
            ("swept_radius", n(0.0)),
            ("friction", n(0.5)),
            ("restitution", n(0.0)),
            ("young", n(2e7)),
        ],
    );
    let s = surface(&bld.p);
    assert!(s.iter().all(|q| (q[2] - z_plat).abs() < 1e-6), "CSV Grid surface heights must all be {z_plat} m");

    let bx = bld.add(
        "body",
        "Cube",
        150.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass (scaled inertia)")),
            ("mass", n(1.0)),
            ("pos", v3(0.0, 0.0, z_plat + 0.14)),
            ("collide", b(true)),
            ("friction", n(0.5)),
            ("restitution", n(0.0)),
            ("young", n(2e7)),
        ],
    );
    bld.set_geom(bx, box_asset("Cube", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.gravity = [0.0, 0.0, -9.81];
    p.study.contact_method = ContactMethod::Nsc;
    p.study.solver = Some(LinearSolver::BarzilaiBorwein);
    p.study.collision_envelope = 0.005;
    p.study.collision_margin = 0.002;
    p.study.t_end = 0.6;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.02;
    let r = run(&p, 0);
    let _ = std::fs::remove_file(&csv_path);
    let from = r.time.iter().position(|&t| t >= 0.45).unwrap();
    let z = channel(&r, "Cube", "position z")[from..].iter().sum::<f64>() / (r.time.len() - from) as f64;
    let want = z_plat + 0.10;
    measure("csv_grid_box_rest_height", z, want);
    assert!((z - want).abs() < 0.002, "{option}: cube rests at {z} m, expected {want} m");
}
