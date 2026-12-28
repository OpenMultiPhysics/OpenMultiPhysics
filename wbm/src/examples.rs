//! Built-in example problems.

use crate::build2d::{self, Poly2, Region2, rect, regular_polygon};
use crate::build3d::{self, BoxSpec, ConvexObstacle};
use crate::geom::FaceGeom;
#[allow(unused_imports)]
use crate::model::Baffle;
use crate::model::*;
use num_complex::Complex64 as C64;
use std::f64::consts::PI;

pub struct Example {
    pub id: &'static str,
    pub category: &'static str,
    pub title: &'static str,
    pub build: fn() -> Model,
}

pub fn all() -> Vec<Example> {
    vec![
        Example {
            id: "cyl_rigid",
            category: "2D scattering",
            title: "Rigid cylinder (exact reference)",
            build: cyl_rigid,
        },
        Example {
            id: "cyl_soft",
            category: "2D scattering",
            title: "Sound-soft cylinder (exact reference)",
            build: cyl_soft,
        },
        Example { id: "square_rigid", category: "2D scattering", title: "Rigid square cylinder", build: square_rigid },
        Example {
            id: "two_cylinders",
            category: "2D scattering",
            title: "Two rigid cylinders (multiple scattering)",
            build: two_cylinders,
        },
        Example {
            id: "resonator2d",
            category: "2D scattering",
            title: "Helmholtz resonator scatterer",
            build: resonator2d,
        },
        Example {
            id: "sonic_crystal",
            category: "2D scattering",
            title: "Sonic crystal (3×3 rod array)",
            build: sonic_crystal,
        },
        Example { id: "barrier", category: "2D radiation", title: "Noise barrier with line source", build: barrier },
        Example { id: "bassreflex", category: "2D radiation", title: "Bass-reflex loudspeaker", build: bassreflex },
        Example {
            id: "pulsating_cyl",
            category: "2D radiation",
            title: "Pulsating cylinder (exact reference)",
            build: pulsating_cyl,
        },
        Example { id: "car2d", category: "2D interior", title: "2D car-like cavity", build: car2d },
        Example { id: "duct2d", category: "2D interior", title: "Anechoic duct (exact reference)", build: duct2d },
        Example {
            id: "sphere_rigid",
            category: "3D scattering",
            title: "Rigid sphere (exact reference)",
            build: sphere_rigid,
        },
        Example {
            id: "sphere_soft",
            category: "3D scattering",
            title: "Sound-soft sphere (exact reference)",
            build: sphere_soft,
        },
        Example { id: "cube_rigid", category: "3D scattering", title: "Rigid cube", build: cube_rigid },
        Example {
            id: "cube_source",
            category: "3D radiation",
            title: "Monopole next to a rigid cube",
            build: cube_source,
        },
        Example {
            id: "pulsating_sphere",
            category: "3D radiation",
            title: "Pulsating sphere (exact reference)",
            build: pulsating_sphere,
        },
        Example { id: "room", category: "3D interior", title: "Room with absorbing wall", build: room },
        Example { id: "two_rooms", category: "3D interior", title: "Two rooms coupled by a doorway", build: two_rooms },
        Example { id: "cavity3d", category: "3D interior", title: "Non-convex 3D cavity", build: cavity3d },
        Example { id: "c_shape", category: "2D scattering", title: "C-shaped scatterer", build: c_shape },
        Example {
            id: "impedance_sphere",
            category: "3D scattering",
            title: "Impedance sphere (exact reference)",
            build: impedance_sphere,
        },
        Example {
            id: "ml_transparent",
            category: "Multi-level WBM",
            title: "Cylinder + transparent level (exact reference)",
            build: ml_transparent,
        },
        Example {
            id: "ml_crystal",
            category: "Multi-level WBM",
            title: "Sonic crystal: 5×5 rigid cylinders",
            build: ml_crystal,
        },
        Example {
            id: "ml_squares",
            category: "Multi-level WBM",
            title: "Two square cylinders, one level each",
            build: ml_squares,
        },
        Example { id: "ml_spheres", category: "Multi-level WBM", title: "Three rigid spheres (3D)", build: ml_spheres },
        Example {
            id: "piston_baffle",
            category: "Semi-unbounded",
            title: "Piston in a rigid baffle (exact reference)",
            build: piston_baffle,
        },
        Example {
            id: "hemisphere_baffle",
            category: "Semi-unbounded",
            title: "Hemisphere on a baffle (exact reference)",
            build: hemisphere_baffle,
        },
        Example {
            id: "slit_baffle",
            category: "Semi-unbounded",
            title: "Diffraction through a slit in a baffle",
            build: slit_baffle,
        },
        Example {
            id: "outdoor_barrier",
            category: "Semi-unbounded",
            title: "Outdoor noise barrier on rigid ground",
            build: outdoor_barrier,
        },
        Example {
            id: "engine_block",
            category: "Hybrid FE–WB (meshed 3D)",
            title: "Engine block radiation",
            build: engine_block,
        },
        Example {
            id: "gearbox",
            category: "Hybrid FE–WB (meshed 3D)",
            title: "Ribbed gearbox housing",
            build: gearbox,
        },
        Example {
            id: "cats_eye",
            category: "Hybrid FE–WB (meshed 3D)",
            title: "Cat's eye scattering",
            build: cats_eye,
        },
        Example {
            id: "fe_sphere",
            category: "Hybrid FE–WB (meshed 3D)",
            title: "Rigid sphere via FE–WB (exact reference)",
            build: fe_sphere,
        },
        Example {
            id: "fe_monopole",
            category: "Hybrid FE–WB (meshed 3D)",
            title: "Monopole inside the FE region (exact reference)",
            build: fe_monopole,
        },
    ]
}

pub fn by_id(id: &str) -> Option<Model> {
    all().into_iter().find(|e| e.id == id).map(|e| (e.build)())
}

fn c(re: f64) -> C64 {
    C64::new(re, 0.0)
}

fn base(name: &str, desc: &str, dim: Dim) -> Model {
    Model {
        name: name.into(),
        description: desc.into(),
        dim,
        fluid: Fluid::default(),
        subdomains: vec![],
        exterior: None,
        exteriors: vec![],
        baffle: None,
        fe: None,
        sources: vec![],
        incident: None,
        probes: vec![],
        analytic: None,
        defaults: Defaults::default(),
    }
}

fn pw_x() -> Option<PlaneWave> {
    Some(PlaneWave { dir: [1.0, 0.0, 0.0], amp: c(1.0) })
}

fn ext2(r: f64) -> Option<Exterior> {
    Some(Exterior::new([0.0; 3], r))
}

// ---------------------------------------------------------------- 2D scattering

fn cyl(bc: Bc, soft: bool) -> Model {
    let a = 0.5;
    let mut m = base(
        if soft { "Sound-soft cylinder" } else { "Rigid cylinder" },
        "Plane wave (1 Pa, travelling in +x) scattered by an infinitely long circular cylinder of radius 0.5 m. \
         The unbounded wave functions (Hankel functions, Pluymers 2006, eq. 6.8) are defined on a truncation circle that \
         coincides with the cylinder surface, so the boundary condition is applied directly on it. \
         The exact modal-series solution is available for validation.",
        Dim::Two,
    );
    m.exterior = Some(
        Exterior::new([0.0; 3], a)
            .with_faces(vec![Face { geom: FaceGeom::Arc { c: [0.0, 0.0], r: a, t0: 0.0, t1: 2.0 * PI }, bc }]),
    );
    m.incident = pw_x();
    m.analytic = Some(if soft {
        Analytic::SoftCylinder { center: [0.0, 0.0], a }
    } else {
        Analytic::RigidCylinder { center: [0.0, 0.0], a }
    });
    m.probes = vec![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    m.defaults = Defaults { freq: 500.0, n_trunc: 1.5, f_min: 20.0, f_max: 1000.0, view: vec![-2.5, -2.0, 2.5, 2.0] };
    m
}
fn cyl_rigid() -> Model {
    cyl(Bc::Rigid, false)
}
fn cyl_soft() -> Model {
    cyl(Bc::Pressure { p: c(0.0) }, true)
}

fn square_rigid() -> Model {
    let mut m = base(
        "Rigid square cylinder",
        "Plane wave scattering by a rigid square cylinder (0.6 m side), incident at 30°. The region between \
         the obstacle and a circular truncation curve (R = 0.6 m) is partitioned into convex sector \
         subdomains (Pluymers 2006, fig. 6.8) coupled with the impedance coupling of chapter 5; outside the circle \
         Hankel wave functions satisfy the Sommerfeld condition exactly.",
        Dim::Two,
    );
    let sq = Poly2::uniform(rect(-0.3, -0.3, 0.3, 0.3), Bc::Rigid);
    m.subdomains = build2d::sector_partition(&sq, [0.0, 0.0], 0.6, PI / 4.0).unwrap();
    m.exterior = ext2(0.6);
    let t = 30f64.to_radians();
    m.incident = Some(PlaneWave { dir: [t.cos(), t.sin(), 0.0], amp: c(1.0) });
    m.probes = vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]];
    m.defaults = Defaults { freq: 600.0, n_trunc: 2.0, f_min: 20.0, f_max: 1200.0, view: vec![-2.5, -2.0, 2.5, 2.0] };
    m
}

fn two_cylinders() -> Model {
    let mut m = base(
        "Two rigid cylinders",
        "Multiple scattering of a plane wave by two rigid cylinders (radius 0.2 m, approximated by 16-gons). \
         The fluid inside the truncation circle is partitioned automatically into convex subdomains \
         (ear-clipping triangulation + Hertel–Mehlhorn merging).",
        Dim::Two,
    );
    let h1 = Poly2::uniform(regular_polygon([-0.45, 0.0], 0.2, 16, 0.0), Bc::Rigid);
    let h2 = Poly2::uniform(regular_polygon([0.45, 0.0], 0.2, 16, 0.0), Bc::Rigid);
    let r = 0.85;
    m.subdomains =
        build2d::auto_partition(&Region2 { outer: None, holes: vec![h1, h2], circle: Some(([0.0, 0.0], r, 24)) })
            .unwrap();
    m.exterior = ext2(r);
    m.incident = Some(PlaneWave { dir: [0.0, 1.0, 0.0], amp: c(1.0) });
    m.probes = vec![[0.0, 0.0, 0.0], [0.0, 1.5, 0.0]];
    m.defaults = Defaults { freq: 700.0, n_trunc: 2.0, f_min: 50.0, f_max: 1500.0, view: vec![-2.0, -1.6, 2.0, 1.6] };
    m
}

fn resonator2d() -> Model {
    let mut m = base(
        "Helmholtz resonator",
        "A rigid shell (outer 0.5 m × 0.4 m, wall 4 cm) with a 6 cm wide neck facing the incident plane wave. \
         The enclosed cavity and the neck behave as a Helmholtz resonator: sweep the frequency at the probe \
         inside the cavity to find the resonance (≈ 150 Hz) and look at the strong field inside the neck.",
        Dim::Two,
    );
    // C-shaped shell polygon (opening on the left side, facing −x)
    let (x0, x1, y0, y1, t, w) = (-0.25, 0.25, -0.2, 0.2, 0.04, 0.03);
    let shell = vec![
        [x0, w],
        [x0, y1],
        [x1, y1],
        [x1, y0],
        [x0, y0],
        [x0, -w],
        [x0 + t, -w],
        [x0 + t, y0 + t],
        [x1 - t, y0 + t],
        [x1 - t, y1 - t],
        [x0 + t, y1 - t],
        [x0 + t, w],
    ];
    let r = 0.45;
    m.subdomains = build2d::auto_partition(&Region2 {
        outer: None,
        holes: vec![Poly2::uniform(shell, Bc::Rigid)],
        circle: Some(([0.0, 0.0], r, 24)),
    })
    .unwrap();
    m.exterior = ext2(r);
    m.incident = pw_x();
    m.probes = vec![[0.05, 0.0, 0.0], [-0.6, 0.0, 0.0]];
    m.defaults = Defaults { freq: 150.0, n_trunc: 2.0, f_min: 50.0, f_max: 400.0, view: vec![-1.2, -0.9, 1.2, 0.9] };
    m
}

fn sonic_crystal() -> Model {
    let mut m = base(
        "Sonic crystal",
        "A 3×3 array of rigid square rods (8 cm, lattice constant 20 cm). Below the first Bragg band gap \
         (≈ c/2a = 850 Hz) sound passes; inside the gap the array reflects strongly. Compare the probe \
         behind the array with a frequency sweep.",
        Dim::Two,
    );
    let mut holes = Vec::new();
    for i in -1..=1 {
        for j in -1..=1 {
            let (cx, cy) = (0.2 * i as f64, 0.2 * j as f64);
            holes.push(Poly2::uniform(rect(cx - 0.04, cy - 0.04, cx + 0.04, cy + 0.04), Bc::Rigid));
        }
    }
    let r = 0.42;
    m.subdomains = build2d::auto_partition(&Region2 { outer: None, holes, circle: Some(([0.0, 0.0], r, 28)) }).unwrap();
    m.exterior = ext2(r);
    m.incident = pw_x();
    m.probes = vec![[0.6, 0.0, 0.0], [-0.6, 0.0, 0.0]];
    m.defaults = Defaults { freq: 850.0, n_trunc: 1.5, f_min: 100.0, f_max: 1400.0, view: vec![-1.2, -0.9, 1.2, 0.9] };
    m
}

// ---------------------------------------------------------------- 2D radiation

fn barrier() -> Model {
    let mut m = base(
        "Noise barrier",
        "A line source 0.5 m behind a thin rigid barrier (0.1 m × 1.4 m). The shadow zone behind the \
         barrier and the diffraction over its edges are clearly visible. The source lies in one of the sector \
         subdomains, where its free-field solution is added as a particular solution (Pluymers 2006, eq. A.15).",
        Dim::Two,
    );
    let wall = Poly2::uniform(rect(-0.05, -0.7, 0.05, 0.7), Bc::Rigid);
    let r = 1.0;
    m.subdomains = build2d::sector_partition(&wall, [0.0, 0.0], r, PI / 6.0).unwrap();
    m.exterior = ext2(r);
    m.sources = vec![Source { pos: [-0.5, 0.1, 0.0], strength: c(1.0), kind: SourceKind::Amplitude }];
    m.probes = vec![[1.5, 0.0, 0.0], [-1.5, 0.0, 0.0]];
    m.defaults = Defaults { freq: 500.0, n_trunc: 2.0, f_min: 50.0, f_max: 1000.0, view: vec![-2.5, -2.0, 2.5, 2.0] };
    m
}

fn bassreflex() -> Model {
    let mut m = base(
        "Bass-reflex loudspeaker",
        "2D bass-reflex loudspeaker after Pluymers 2006, §6.4 (fig. 6.27): a closed cabinet (250 × 400 mm, 12 mm \
         walls) with a membrane in the front panel (modelled as a rigid piston vibrating with 1 mm/s) and a \
         reflex port (25 mm × 100 mm channel) along the cabinet floor. The cabinet air and the port form a \
         Helmholtz resonator: near the port tuning frequency the port radiates strongly and in phase with the \
         membrane. Interior and exterior fluid are partitioned automatically into convex subdomains.",
        Dim::Two,
    );
    let v = 1e-3;
    let (w, h, t) = (0.25, 0.4, 0.012);
    let (m0, m1) = (0.225, 0.325); // membrane extent in y
    let (ph, pl) = (0.025, 0.10); // port height and length
    let yp = t + ph;
    // Solid cabinet (walls + membrane + port plate) as a single polygon; edge i: pts[i] → pts[i+1].
    let pts = vec![
        [0.0, 0.0],
        [w, 0.0],
        [w, t],
        [t, t],
        [t, h - t],
        [w - t, h - t],
        [w - t, m1],
        [w - t, m0],
        [w - t, yp + t],
        [w - pl, yp + t],
        [w - pl, yp],
        [w, yp],
        [w, m0],
        [w, m1],
        [w, h],
        [0.0, h],
    ];
    let mut bcs = vec![Bc::Rigid; pts.len()];
    bcs[6] = Bc::Velocity { vn: c(-v) }; // membrane back face: moves away from the cabinet air
    bcs[12] = Bc::Velocity { vn: c(v) }; // membrane front face: pushes the outside air
    let r = 0.5;
    let cx = [w / 2.0, h / 2.0];
    m.subdomains =
        build2d::auto_partition(&Region2 { outer: None, holes: vec![Poly2 { pts, bcs }], circle: Some((cx, r, 28)) })
            .unwrap();
    m.exterior = Some(Exterior::new([cx[0], cx[1], 0.0], r));
    m.probes = vec![[0.1, 0.2, 0.0], [0.6, 0.2, 0.0]];
    m.defaults =
        Defaults { freq: 120.0, n_trunc: 2.0, f_min: 30.0, f_max: 400.0, view: vec![-0.45, -0.35, 0.75, 0.75] };
    m
}

fn pulsating_cyl() -> Model {
    let a = 0.3;
    let mut m = base(
        "Pulsating cylinder",
        "An infinitely long cylinder (radius 0.3 m) whose surface vibrates uniformly with 1 mm/s normal \
         velocity: a line monopole. Exact solution available.",
        Dim::Two,
    );
    m.exterior = Some(Exterior::new([0.0; 3], a).with_faces(vec![Face {
        geom: FaceGeom::Arc { c: [0.0, 0.0], r: a, t0: 0.0, t1: 2.0 * PI },
        bc: Bc::Velocity { vn: c(1e-3) },
    }]));
    m.analytic = Some(Analytic::PulsatingCylinder { center: [0.0, 0.0], a, vn: 1e-3 });
    m.probes = vec![[1.0, 0.0, 0.0]];
    m.defaults = Defaults { freq: 300.0, n_trunc: 1.0, f_min: 20.0, f_max: 1000.0, view: vec![-2.0, -1.6, 2.0, 1.6] };
    m
}

// ---------------------------------------------------------------- 2D interior

fn car2d() -> Model {
    let mut m = base(
        "2D car-like cavity",
        "The 2D car-like cavity of Pluymers 2006, §4.3 (fig. 4.1): air-filled, excited by a 1 mm/s normal velocity \
         on the fire wall (left vertical wall), with an absorbing roof (Z = 441 − 1241j Pa·s/m). The \
         non-convex cavity is partitioned automatically into convex subdomains. The probe p1 corresponds \
         to the driver's ear.",
        Dim::Two,
    );
    let z = Bc::Impedance { z: C64::new(441.0, -1241.0) };
    // vertices: bottom-left, bottom-right, right wall top, roof right, roof left, windscreen bottom
    let pts = vec![[0.0, 0.0], [1.5, 0.0], [1.5, 0.75], [1.25, 1.0], [0.5, 1.0], [0.0, 0.5]];
    let bcs = vec![
        Bc::Rigid,                   // floor
        Bc::Rigid,                   // rear wall
        Bc::Rigid,                   // rear window
        z,                           // roof
        Bc::Rigid,                   // windscreen
        Bc::Velocity { vn: c(0.001) }, // fire wall
    ];
    m.subdomains =
        build2d::auto_partition(&Region2 { outer: Some(Poly2 { pts, bcs }), holes: vec![], circle: None }).unwrap();
    m.probes = vec![[1.0, 0.66, 0.0]];
    m.defaults = Defaults { freq: 400.0, n_trunc: 2.0, f_min: 20.0, f_max: 1000.0, view: vec![-0.1, -0.1, 1.6, 1.1] };
    m
}

fn duct2d() -> Model {
    let mut m = base(
        "Anechoic duct",
        "A 2 m × 0.3 m duct split into two subdomains. A piston (1 mm/s) at x = 0 and an anechoic \
         termination (Z = ρc) at x = 2 m produce a pure travelling plane wave p = ρc v e^{−jkx}.",
        Dim::Two,
    );
    let v = Bc::Velocity { vn: c(1e-3) };
    let p1 = Poly2 { pts: rect(0.0, 0.0, 1.0, 0.3), bcs: vec![Bc::Rigid, Bc::Interface, Bc::Rigid, v] };
    let p2 = Poly2 { pts: rect(1.0, 0.0, 2.0, 0.3), bcs: vec![Bc::Rigid, Bc::Absorbing, Bc::Rigid, Bc::Interface] };
    m.subdomains = vec![build2d::convex_polygon(&p1), build2d::convex_polygon(&p2)];
    m.analytic = Some(Analytic::PlaneWaveDuct { x0: 0.0, vn: 1e-3 });
    m.probes = vec![[1.5, 0.15, 0.0]];
    m.defaults = Defaults { freq: 400.0, n_trunc: 2.0, f_min: 20.0, f_max: 1000.0, view: vec![-0.1, -0.4, 2.1, 0.7] };
    m
}

// ---------------------------------------------------------------- 3D

fn sphere(bc: Bc, soft: bool) -> Model {
    let a = 0.5;
    let mut m = base(
        if soft { "Sound-soft sphere" } else { "Rigid sphere" },
        "Plane wave (1 Pa, travelling in +x) scattered by a sphere of radius 0.5 m. The outgoing spherical \
         wave functions h_n(kr) P_n^m(cosθ)·{cos,sin}(mφ) — the 3D counterpart of the Hankel set of Pluymers (2006) — are \
         defined on a truncation sphere coinciding with the scatterer. Exact solution available.",
        Dim::Three,
    );
    m.exterior =
        Some(Exterior::new([0.0; 3], a).with_faces(vec![Face { geom: FaceGeom::Sphere { c: [0.0; 3], r: a }, bc }]));
    m.incident = pw_x();
    m.analytic = Some(if soft {
        Analytic::SoftSphere { center: [0.0; 3], a }
    } else {
        Analytic::RigidSphere { center: [0.0; 3], a }
    });
    m.probes = vec![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    m.defaults =
        Defaults { freq: 400.0, n_trunc: 1.5, f_min: 20.0, f_max: 800.0, view: vec![-2.0, -2.0, -2.0, 2.0, 2.0, 2.0] };
    m
}
fn sphere_rigid() -> Model {
    sphere(Bc::Rigid, false)
}
fn sphere_soft() -> Model {
    sphere(Bc::Pressure { p: c(0.0) }, true)
}

fn cube_rigid() -> Model {
    let mut m = base(
        "Rigid cube",
        "Plane wave scattering by a rigid cube (0.5 m side) incident along (1, 0.5, 0.3). The region between \
         the cube and the truncation sphere (R = 0.6 m) is split into 6 convex sector subdomains (one per face: \
         planar face, four planar side walls through the centre and a spherical cap), coupled with the \
         impedance coupling of chapter 5.",
        Dim::Three,
    );
    let obs = ConvexObstacle::cuboid([-0.25; 3], [0.25; 3], Bc::Rigid, 1);
    m.subdomains = build3d::sector_partition(&obs, [0.0; 3], 0.6).unwrap();
    m.exterior = Some(Exterior::new([0.0; 3], 0.6));
    let d = crate::geom::V3::new(1.0, 0.5, 0.3).normalized();
    m.incident = Some(PlaneWave { dir: d.arr(), amp: c(1.0) });
    m.probes = vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]];
    m.defaults =
        Defaults { freq: 300.0, n_trunc: 1.0, f_min: 20.0, f_max: 600.0, view: vec![-1.5, -1.5, -1.5, 1.5, 1.5, 1.5] };
    m
}

fn cube_source() -> Model {
    let mut m = base(
        "Monopole next to a rigid cube",
        "A point source (1 Pa at 1 m) located 0.15 m in front of a rigid cube (0.5 m side). The rigid cube \
         creates an acoustic shadow behind it and an interference pattern in front.",
        Dim::Three,
    );
    let obs = ConvexObstacle::cuboid([-0.25; 3], [0.25; 3], Bc::Rigid, 1);
    m.subdomains = build3d::sector_partition(&obs, [0.0; 3], 0.6).unwrap();
    m.exterior = Some(Exterior::new([0.0; 3], 0.6));
    m.sources = vec![Source { pos: [-0.4, 0.05, 0.05], strength: c(1.0), kind: SourceKind::Amplitude }];
    m.probes = vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]];
    m.defaults =
        Defaults { freq: 300.0, n_trunc: 1.0, f_min: 20.0, f_max: 600.0, view: vec![-1.5, -1.5, -1.5, 1.5, 1.5, 1.5] };
    m
}

fn pulsating_sphere() -> Model {
    let a = 0.2;
    let mut m = base(
        "Pulsating sphere",
        "A sphere (radius 0.2 m) whose surface vibrates uniformly with 1 mm/s: a monopole radiator. \
         Exact solution available.",
        Dim::Three,
    );
    m.exterior = Some(
        Exterior::new([0.0; 3], a)
            .with_faces(vec![Face { geom: FaceGeom::Sphere { c: [0.0; 3], r: a }, bc: Bc::Velocity { vn: c(1e-3) } }]),
    );
    m.analytic = Some(Analytic::PulsatingSphere { center: [0.0; 3], a, vn: 1e-3 });
    m.probes = vec![[1.0, 0.0, 0.0]];
    m.defaults =
        Defaults { freq: 500.0, n_trunc: 1.0, f_min: 20.0, f_max: 1000.0, view: vec![-1.5, -1.5, -1.5, 1.5, 1.5, 1.5] };
    m
}

fn room() -> Model {
    let mut m = base(
        "Room with absorbing wall",
        "A 3 × 2 × 2.4 m room with rigid walls except an absorbing wall at x = 3 m (Z = 3ρc). A point source \
         (volume velocity 1e-3 m³/s) near a corner excites the room modes. Single convex subdomain.",
        Dim::Three,
    );
    let zc = 340.0 * 1.225;
    let b = BoxSpec::rigid([0.0, 0.0, 0.0], [3.0, 2.0, 2.4]).with_bc(1, Bc::Impedance { z: c(3.0 * zc) });
    m.subdomains = build3d::boxes(&[b]);
    m.sources = vec![Source { pos: [0.4, 0.3, 0.5], strength: c(1e-3), kind: SourceKind::VolumeVelocity }];
    m.probes = vec![[2.2, 1.4, 1.2]];
    m.defaults =
        Defaults { freq: 120.0, n_trunc: 2.0, f_min: 20.0, f_max: 200.0, view: vec![0.0, 0.0, 0.0, 3.0, 2.0, 2.4] };
    m
}

fn two_rooms() -> Model {
    let mut m = base(
        "Two coupled rooms",
        "Two rooms (3 × 3 × 2.5 m and 2.5 × 2 × 2.5 m) connected through a 0.9 × 2.1 m doorway (0.2 m deep \
         subdomain). Faces of touching boxes are split automatically so that interfaces match. The source \
         is in the left room; the probe in the right room shows the sound transmission.",
        Dim::Three,
    );
    let zc = 340.0 * 1.225;
    let floor = Bc::Impedance { z: c(8.0 * zc) };
    let r1 = BoxSpec::rigid([0.0, 0.0, 0.0], [3.0, 3.0, 2.5]).with_bc(4, floor.clone());
    let door = BoxSpec::rigid([3.0, 1.0, 0.0], [3.2, 1.9, 2.1]);
    let r2 = BoxSpec::rigid([3.2, 0.5, 0.0], [5.7, 2.5, 2.5]).with_bc(4, floor);
    m.subdomains = build3d::boxes(&[r1, door, r2]);
    m.sources = vec![Source { pos: [0.7, 0.6, 1.2], strength: c(1e-3), kind: SourceKind::VolumeVelocity }];
    m.probes = vec![[4.8, 1.8, 1.2], [1.5, 2.0, 1.2]];
    m.defaults =
        Defaults { freq: 90.0, n_trunc: 2.0, f_min: 20.0, f_max: 150.0, view: vec![0.0, 0.0, 0.0, 5.7, 3.0, 2.5] };
    m
}

fn cavity3d() -> Model {
    let mut m = base(
        "Non-convex 3D cavity",
        "The simply shaped, non-convex 3D cavity of Pluymers 2006, fig. 5.2 / table 5.1, built from three convex \
         hexahedral subdomains coupled with impedance coupling. A unit-amplitude monopole at point 17 excites \
         the cavity; point 18 is the response point. The damped variant of Pluymers (2006) uses c = 340 + 6.8j m/s \
         and an absorbing panel (1–4–8–5) with Z = 441 − 1241j Pa·s/m.",
        Dim::Three,
    );
    let p = |i: usize| -> [f64; 3] {
        const T: [[f64; 3]; 16] = [
            [0.0, 0.0, 0.0],
            [1.75, 0.0, 0.0],
            [1.75, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.25, 0.75, 0.0],
            [1.25, 0.75, 0.0],
            [1.25, 0.75, 0.8125],
            [0.25, 0.75, 0.8125],
            [2.5, 1.5, 0.0],
            [4.0, 1.5, 0.0],
            [4.0, 1.5, 0.625],
            [2.5, 1.5, 0.625],
            [2.5, 2.0, 0.0],
            [3.5, 2.0, 0.0],
            [3.5, 2.0, 0.5],
            [2.5, 2.0, 0.5],
        ];
        T[i - 1]
    };
    let z = Bc::Impedance { z: C64::new(441.0, -1241.0) };
    let r = || Bc::Rigid;
    // V1: bottom 1-2-3-4, top 5-6-7-8; faces: bottom, top, (1,2,6,5), (2,3,7,6)=interface, (3,4,8,7), (4,1,5,8)=impedance
    let v1 =
        build3d::hexahedron([p(1), p(2), p(3), p(4), p(5), p(6), p(7), p(8)], [r(), r(), r(), Bc::Interface, r(), z]);
    // V2: 2,3,12,9 (bottom/front loop) and 6,7,16,13 ; faces: (2,3,12,9) loop0, (6,7,16,13) loop1,
    // (2,3,7,6) iface, (3,12,16,7) top, (12,9,13,16) iface to V3, (9,2,6,13) bottom z=0
    let v2 = build3d::hexahedron(
        [p(2), p(3), p(12), p(9), p(6), p(7), p(16), p(13)],
        [r(), r(), Bc::Interface, r(), Bc::Interface, r()],
    );
    // V3: 9,10,11,12 (y=1.5) and 13,14,15,16 (y=2): faces bottom-loop, top-loop, (9,10,14,13) z=0,
    // (10,11,15,14), (11,12,16,15), (12,9,13,16) iface
    let v3 = build3d::hexahedron(
        [p(9), p(10), p(11), p(12), p(13), p(14), p(15), p(16)],
        [r(), r(), r(), r(), r(), Bc::Interface],
    );
    m.subdomains = vec![v1, v2, v3];
    m.fluid = Fluid { c: 340.0, rho: 1.225, eta: 0.02 };
    m.sources = vec![Source { pos: [1.7, 0.9, 0.5], strength: c(1.0), kind: SourceKind::Amplitude }];
    m.probes = vec![[1.15625, 0.375, 0.302083]];
    m.defaults =
        Defaults { freq: 200.0, n_trunc: 2.0, f_min: 20.0, f_max: 400.0, view: vec![0.0, 0.0, 0.0, 4.0, 2.0, 1.0] };
    m
}

// ---------------------------------------------------------------- Bergen (2010) extensions

fn c_shape() -> Model {
    let mut m = base(
        "C-shaped scatterer",
        "Plane wave scattering by a rigid C-shaped object (Bergen 2010, §4.3.2): a thick circular ring (outer radius \
         0.5 m, inner radius 0.35 m) with a 60° opening facing the incident wave. The cavity inside the C \
         resonates; the non-convex fluid region inside the truncation circle is partitioned automatically.",
        Dim::Two,
    );
    let (ro, ri, gap) = (0.5, 0.35, 30f64.to_radians());
    let n = 20;
    let mut pts = Vec::new();
    // outer arc from angle gap to 2π−gap (opening around θ = 0, i.e. facing +x) …
    for i in 0..=n {
        let t = gap + (2.0 * PI - 2.0 * gap) * i as f64 / n as f64;
        pts.push([ro * t.cos(), ro * t.sin()]);
    }
    // … and back along the inner arc
    for i in (0..=n).rev() {
        let t = gap + (2.0 * PI - 2.0 * gap) * i as f64 / n as f64;
        pts.push([ri * t.cos(), ri * t.sin()]);
    }
    let r = 0.62;
    m.subdomains = build2d::auto_partition(&Region2 {
        outer: None,
        holes: vec![Poly2::uniform(pts, Bc::Rigid)],
        circle: Some(([0.0, 0.0], r, 32)),
    })
    .unwrap();
    m.exterior = ext2(r);
    m.incident = Some(PlaneWave { dir: [-1.0, 0.0, 0.0], amp: c(1.0) });
    m.probes = vec![[0.0, 0.0, 0.0], [-1.2, 0.0, 0.0]];
    m.defaults = Defaults { freq: 350.0, n_trunc: 2.0, f_min: 50.0, f_max: 800.0, view: vec![-1.6, -1.2, 1.6, 1.2] };
    m
}

fn impedance_sphere() -> Model {
    let a = 0.5;
    let z = 2.0 * 340.0 * 1.225;
    let mut m = base(
        "Impedance sphere",
        "Plane wave scattering by a sphere (radius 0.5 m) with a locally reacting surface impedance Z = 2ρc \
         (Bergen 2010, §4.3.3). The impedance condition is applied directly on the truncation sphere of the unbounded \
         subdomain. Exact solution available.",
        Dim::Three,
    );
    m.exterior = Some(
        Exterior::new([0.0; 3], a)
            .with_faces(vec![Face { geom: FaceGeom::Sphere { c: [0.0; 3], r: a }, bc: Bc::Impedance { z: c(z) } }]),
    );
    m.incident = pw_x();
    m.analytic = Some(Analytic::ImpedanceSphere { center: [0.0; 3], a, z });
    m.probes = vec![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    m.defaults =
        Defaults { freq: 400.0, n_trunc: 1.5, f_min: 20.0, f_max: 800.0, view: vec![-2.0, -2.0, -2.0, 2.0, 2.0, 2.0] };
    m
}

fn ml_transparent() -> Model {
    let mut m = base(
        "Multi-level: cylinder + transparent level",
        "Validation of the multi-level WBM (Bergen 2010, §6.3.1): a rigid cylinder (radius 0.5 m, level 1) and an \
         acoustically transparent disc (radius 0.4 m at x = 1.5 m, level 2) modelled with one bounded subdomain. \
         Each level has its own truncation circle; outside both, the pressure is the superposition of the two \
         outgoing expansions. The transparent level must not disturb the exact rigid-cylinder solution.",
        Dim::Two,
    );
    let a = 0.5;
    m.exterior =
        Some(Exterior::new([0.0; 3], a).with_faces(vec![Face {
            geom: FaceGeom::Arc { c: [0.0, 0.0], r: a, t0: 0.0, t1: 2.0 * PI },
            bc: Bc::Rigid,
        }]));
    let (cx, r2) = (1.5, 0.4);
    m.exteriors = vec![Exterior::new([cx, 0.0, 0.0], r2)];
    m.subdomains = vec![Subdomain {
        faces: vec![Face { geom: FaceGeom::Arc { c: [cx, 0.0], r: r2, t0: 0.0, t1: 2.0 * PI }, bc: Bc::Interface }],
    }];
    m.incident = Some(PlaneWave { dir: [30f64.to_radians().cos(), 30f64.to_radians().sin(), 0.0], amp: c(1.0) });
    m.analytic = Some(Analytic::RigidCylinder { center: [0.0, 0.0], a });
    m.probes = vec![[1.5, 0.0, 0.0], [-1.0, 0.5, 0.0]];
    m.defaults = Defaults { freq: 400.0, n_trunc: 2.0, f_min: 20.0, f_max: 900.0, view: vec![-2.0, -1.6, 2.6, 1.6] };
    m
}

fn ml_crystal() -> Model {
    let mut m = base(
        "Multi-level sonic crystal",
        "A 5×5 square array of rigid cylinders (radius 5 cm, lattice constant 15 cm). With the multi-level WBM \
         every cylinder is its own level: an unbounded subdomain whose truncation circle coincides with the \
         cylinder surface. No bounded partitioning of the space between the scatterers is needed — the field there \
         is the superposition of 25 outgoing expansions (Bergen 2010, ch. 6). The first band gap lies around \
         c/(2a) ≈ 1130 Hz: compare the probe behind the crystal (P0) with a frequency sweep.",
        Dim::Two,
    );
    let (r, a) = (0.05, 0.15);
    let mut exts = Vec::new();
    for i in 0..5 {
        for j in 0..5 {
            let (x, y) = ((i as f64 - 2.0) * a, (j as f64 - 2.0) * a);
            exts.push(
                Exterior::new([x, y, 0.0], r).with_faces(vec![Face {
                    geom: FaceGeom::Arc { c: [x, y], r, t0: 0.0, t1: 2.0 * PI },
                    bc: Bc::Rigid,
                }]),
            );
        }
    }
    m.exterior = Some(exts.remove(0));
    m.exteriors = exts;
    m.incident = pw_x();
    m.probes = vec![[0.6, 0.0, 0.0], [-0.6, 0.0, 0.0]];
    m.defaults = Defaults { freq: 1130.0, n_trunc: 2.0, f_min: 200.0, f_max: 2000.0, view: vec![-0.9, -0.7, 0.9, 0.7] };
    m
}

fn ml_squares() -> Model {
    let mut m = base(
        "Multi-level: two square cylinders",
        "Two rigid square cylinders far apart. Each is modelled in its own level: sector subdomains between the \
         square and a truncation circle around it, plus the outgoing expansion of that level. A single truncation \
         circle around both would need a much larger bounded region and many more wave functions (Bergen 2010, §6.1).",
        Dim::Two,
    );
    let mut subs = Vec::new();
    let mut exts = Vec::new();
    for (cx, cy, s, rt) in [(-0.8, 0.0, 0.25, 0.32), (0.8, 0.3, 0.2, 0.26)] {
        let sq = Poly2::uniform(rect(cx - s, cy - s, cx + s, cy + s), Bc::Rigid);
        let rt = rt * 1.6;
        subs.extend(build2d::sector_partition(&sq, [cx, cy], rt, PI / 4.0).unwrap());
        exts.push(Exterior::new([cx, cy, 0.0], rt));
    }
    m.subdomains = subs;
    m.exterior = Some(exts.remove(0));
    m.exteriors = exts;
    m.incident = Some(PlaneWave { dir: [1.0, -0.4, 0.0], amp: c(1.0) });
    m.probes = vec![[0.0, 0.0, 0.0], [1.8, 0.0, 0.0]];
    m.defaults = Defaults { freq: 500.0, n_trunc: 2.0, f_min: 50.0, f_max: 900.0, view: vec![-2.0, -1.4, 2.0, 1.4] };
    m
}

fn ml_spheres() -> Model {
    let mut m = base(
        "Multi-level: three rigid spheres",
        "Plane wave scattering by three rigid spheres (radius 0.3 m) at the corners of a triangle (Bergen 2010, §6.3.3). \
         Each sphere is a level with its own spherical truncation; the multiple-scattering field between them is \
         the superposition of three outgoing spherical expansions.",
        Dim::Three,
    );
    let r = 0.3;
    let mut exts: Vec<Exterior> = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.85, 0.0]]
        .iter()
        .map(|c| Exterior::new(*c, r).with_faces(vec![Face { geom: FaceGeom::Sphere { c: *c, r }, bc: Bc::Rigid }]))
        .collect();
    m.exterior = Some(exts.remove(0));
    m.exteriors = exts;
    m.incident = Some(PlaneWave { dir: [0.0, 1.0, 0.0], amp: c(1.0) });
    m.probes = vec![[0.5, 0.3, 0.0], [0.5, 2.0, 0.0]];
    m.defaults =
        Defaults { freq: 300.0, n_trunc: 1.5, f_min: 50.0, f_max: 600.0, view: vec![-0.9, -1.0, -0.9, 1.9, 1.9, 0.9] };
    m
}

fn piston_baffle() -> Model {
    let mut m = base(
        "Piston in a rigid baffle",
        "A 1 m wide piston vibrating with 1 m/s in an infinite rigid baffle y = 0 (Bergen 2010, §5.2.1). The half disc \
         inside the truncation semicircle is one bounded subdomain; outside it, the semi-unbounded subdomain uses \
         only the baffle-symmetric Hankel functions H_n(kr)cos(nθ), which satisfy the rigid baffle condition \
         exactly. The exact solution follows from the Rayleigh integral.",
        Dim::Two,
    );
    let r = 0.6;
    let v = Bc::Velocity { vn: c(1.0) };
    m.subdomains = vec![Subdomain {
        faces: vec![
            Face { geom: FaceGeom::Segment { a: [-r, 0.0], b: [-0.5, 0.0] }, bc: Bc::Rigid },
            Face { geom: FaceGeom::Segment { a: [-0.5, 0.0], b: [0.5, 0.0] }, bc: v },
            Face { geom: FaceGeom::Segment { a: [0.5, 0.0], b: [r, 0.0] }, bc: Bc::Rigid },
            Face { geom: FaceGeom::Arc { c: [0.0, 0.0], r, t0: 0.0, t1: PI }, bc: Bc::Interface },
        ],
    }];
    m.baffle = Some(Baffle { offset: 0.0 });
    let mut ext = Exterior::new([0.0; 3], r);
    ext.half = Some(1.0);
    m.exterior = Some(ext);
    m.analytic = Some(Analytic::BaffledPiston2D { x0: -0.5, x1: 0.5, y0: 0.0, vn: 1.0 });
    m.probes = vec![[0.0, 1.0, 0.0], [1.0, 0.5, 0.0]];
    m.defaults = Defaults { freq: 500.0, n_trunc: 2.0, f_min: 20.0, f_max: 1200.0, view: vec![-2.0, -0.05, 2.0, 2.0] };
    m
}

fn hemisphere_baffle() -> Model {
    let a = 0.5;
    let mut m = base(
        "Rigid hemisphere on a baffle",
        "Oblique plane wave scattering by a rigid hemisphere (radius 0.5 m) on a rigid baffle z = 0 (Bergen 2010, \
         §5.2.2). The semi-unbounded subdomain uses the spherical wave functions with n + m even, which are \
         symmetric about the baffle; the incident wave is complemented by its reflection on the baffle. Exact \
         solution by the image method.",
        Dim::Three,
    );
    m.baffle = Some(Baffle { offset: 0.0 });
    let mut ext = Exterior::new([0.0; 3], a)
        .with_faces(vec![Face { geom: FaceGeom::HalfSphere { c: [0.0; 3], r: a, sign: 1.0 }, bc: Bc::Rigid }]);
    ext.half = Some(1.0);
    m.exterior = Some(ext);
    let d = crate::geom::V3::new(1.0, 0.3, -0.6).normalized();
    m.incident = Some(PlaneWave { dir: d.arr(), amp: c(1.0) });
    m.analytic = Some(Analytic::RigidHemisphere { center: [0.0; 3], a });
    m.probes = vec![[-1.0, 0.0, 0.2], [1.0, 0.0, 0.2]];
    m.defaults =
        Defaults { freq: 400.0, n_trunc: 1.5, f_min: 20.0, f_max: 800.0, view: vec![-1.8, -1.8, 0.0, 1.8, 1.8, 1.8] };
    m
}

fn slit_baffle() -> Model {
    let mut m = base(
        "Slit in a rigid baffle",
        "A plane wave hits an infinitely thin rigid baffle (y = 0) with a 0.6 m wide slit (Bergen 2010, §5.2.3). Two \
         semi-unbounded subdomains — one on each side of the baffle, in separate level groups — are coupled \
         through a bounded disc filling the slit. The incident and reflected waves exist only on the illuminated \
         side; the transmitted field shows the diffraction pattern of the slit.",
        Dim::Two,
    );
    let r = 0.3;
    m.baffle = Some(Baffle { offset: 0.0 });
    m.subdomains = vec![Subdomain {
        faces: vec![
            Face { geom: FaceGeom::Arc { c: [0.0, 0.0], r, t0: 0.0, t1: PI }, bc: Bc::Interface },
            Face { geom: FaceGeom::Arc { c: [0.0, 0.0], r, t0: PI, t1: 2.0 * PI }, bc: Bc::Interface },
        ],
    }];
    let mut up = Exterior::new([0.0; 3], r);
    up.half = Some(1.0);
    let mut down = Exterior::new([0.0; 3], r);
    down.half = Some(-1.0);
    down.group = 1;
    down.incident = false;
    m.exterior = Some(up);
    m.exteriors = vec![down];
    let t = 20f64.to_radians();
    m.incident = Some(PlaneWave { dir: [t.sin(), -t.cos(), 0.0], amp: c(1.0) });
    m.probes = vec![[0.0, -1.5, 0.0], [0.0, 1.0, 0.0]];
    m.defaults = Defaults { freq: 1200.0, n_trunc: 2.0, f_min: 100.0, f_max: 2000.0, view: vec![-2.0, -2.2, 2.0, 1.2] };
    m
}

fn outdoor_barrier() -> Model {
    let mut m = base(
        "Outdoor noise barrier",
        "Outdoor sound propagation over a 1.5 m high, 10 cm thick noise barrier standing on rigid ground \
         (Bergen 2010, §5.2.4). A line source 1.5 m in front of the barrier, 0.3 m above the ground, radiates into the \
         half-space; its image in the ground is added automatically. Three convex subdomains (in front of, \
         above and behind the barrier) fill the semicircular truncation; outside it a semi-unbounded subdomain \
         takes over. Note the shadow zone behind the barrier and the ground interference pattern.",
        Dim::Two,
    );
    let (r, w, h): (f64, f64, f64) = (2.4, 0.05, 1.5);
    let yt = (r * r - w * w).sqrt();
    let ang = |x: f64, y: f64| y.atan2(x);
    let rg = Bc::Rigid;
    let seg = |a: [f64; 2], b: [f64; 2], bc: Bc| Face { geom: FaceGeom::Segment { a, b }, bc };
    let arc = |t0: f64, t1: f64| Face { geom: FaceGeom::Arc { c: [0.0, 0.0], r, t0, t1 }, bc: Bc::Interface };
    m.subdomains = vec![
        Subdomain {
            faces: vec![
                seg([-r, 0.0], [-w, 0.0], rg.clone()),
                seg([-w, 0.0], [-w, h], rg.clone()),
                seg([-w, h], [-w, yt], Bc::Interface),
                arc(ang(-w, yt), PI),
            ],
        },
        Subdomain {
            faces: vec![
                seg([-w, h], [w, h], rg.clone()),
                seg([w, h], [w, yt], Bc::Interface),
                arc(ang(w, yt), ang(-w, yt)),
                seg([-w, yt], [-w, h], Bc::Interface),
            ],
        },
        Subdomain {
            faces: vec![
                seg([w, 0.0], [r, 0.0], rg.clone()),
                arc(0.0, ang(w, yt)),
                seg([w, yt], [w, h], Bc::Interface),
                seg([w, h], [w, 0.0], rg),
            ],
        },
    ];
    m.baffle = Some(Baffle { offset: 0.0 });
    let mut ext = Exterior::new([0.0; 3], r);
    ext.half = Some(1.0);
    m.exterior = Some(ext);
    m.sources = vec![Source { pos: [-1.5, 0.3, 0.0], strength: c(1.0), kind: SourceKind::Amplitude }];
    m.probes = vec![[3.0, 1.0, 0.0], [-3.0, 1.0, 0.0]];
    m.defaults = Defaults { freq: 250.0, n_trunc: 2.0, f_min: 30.0, f_max: 500.0, view: vec![-5.0, -0.05, 5.0, 4.0] };
    m
}

// ---------------------------------------------------------------- hybrid FE-WB

fn hybrid(name: &str, desc: &str, spec: crate::fe::FeSpec, radius: f64) -> Model {
    let mut m = base(name, desc, Dim::Three);
    m.exterior = Some(Exterior::new([0.0; 3], radius));
    m.fe = Some(spec);
    m
}

fn patch(name: &str, bc: Bc) -> crate::fe::PatchBc {
    crate::fe::PatchBc { name: name.into(), bc, vel: None }
}

fn engine_block() -> Model {
    use crate::fe::{FeSpec, MeshSource};
    let mm = 1e-3;
    let spec = FeSpec {
        parts: vec![],
        cuts: vec![],
        mesh: Some(MeshSource::Builtin { name: "engine_block".into() }),
        mesh_scale: 1.0,
        mesh_offset: [0.0; 3],
        patches: vec![
            patch("oil_pan", Bc::Velocity { vn: c(1.0 * mm) }),
            patch("valve_cover", Bc::Velocity { vn: C64::from_polar(0.5 * mm, PI / 2.0) }),
            patch("timing_cover", Bc::Velocity { vn: C64::from_polar(0.3 * mm, -PI / 3.0) }),
            patch("block", Bc::Rigid),
            patch("head", Bc::Rigid),
            patch("intake", Bc::Rigid),
            patch("exhaust", Bc::Rigid),
            patch("bell_housing", Bc::Rigid),
            patch("pulley", Bc::Rigid),
            patch("alternator", Bc::Rigid),
        ],
        core_half: [0.37, 0.30, 0.37],
        h: 0.03,
        layers: 4,
    };
    let mut m = hybrid(
        "Engine block radiation",
        "Sound radiation of an inline-four engine (triangle surface mesh models/engine_block.obj with 10 named \
         patches: block, head, valve cover, oil pan, timing cover, pulley, bell housing, intake plenum and runners, \
         exhaust manifold, alternator). Predefined boundary conditions: the oil pan vibrates with 1 mm/s, the valve \
         cover with 0.5 mm/s (+90°) and the timing cover with 0.3 mm/s (−60°); all other surfaces are rigid. \
         Hybrid FE–WB method (Bergen 2010, ch. 7): the complex geometry is meshed with ~20 000 hexahedral finite \
         elements up to a truncation sphere of radius 0.64 m, outside of which an outgoing spherical wave \
         expansion represents the unbounded field exactly. Edit the patch boundary conditions in the Model tab.",
        spec,
        0.64,
    );
    m.probes = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [0.0, 0.0, 1.0]];
    m.defaults =
        Defaults { freq: 250.0, n_trunc: 1.5, f_min: 50.0, f_max: 600.0, view: vec![-1.2, -1.2, -1.2, 1.2, 1.2, 1.2] };
    m
}

fn gearbox() -> Model {
    use crate::fe::{FeSpec, MeshSource};
    let spec = FeSpec {
        parts: vec![],
        cuts: vec![],
        mesh: Some(MeshSource::Builtin { name: "gearbox".into() }),
        mesh_scale: 1.0,
        mesh_offset: [0.0; 3],
        patches: vec![
            patch("cover", Bc::Velocity { vn: c(2e-3) }),
            patch("casing", Bc::Velocity { vn: C64::from_polar(0.5e-3, PI) }),
            patch("ribs", Bc::Rigid),
            patch("bosses", Bc::Rigid),
            patch("shafts", Bc::Rigid),
        ],
        core_half: [0.26, 0.35, 0.22],
        h: 0.025,
        layers: 4,
    };
    let mut m = hybrid(
        "Ribbed gearbox housing",
        "Noise radiated by a gearbox housing (models/gearbox.obj): main casing with ten stiffening ribs, two \
         bearing bosses, input/output shafts and a top inspection cover. The cover vibrates with 2 mm/s; the casing \
         walls vibrate in anti-phase with 0.5 mm/s; ribs, bosses and shafts are rigid. Hybrid FE–WB model.",
        spec,
        0.5,
    );
    m.probes = vec![[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]];
    m.defaults =
        Defaults { freq: 400.0, n_trunc: 1.5, f_min: 50.0, f_max: 800.0, view: vec![-1.0, -1.0, -1.0, 1.0, 1.0, 1.0] };
    m
}

fn cats_eye() -> Model {
    use crate::fe::{FeSpec, Part, Primitive};
    let spec = FeSpec {
        parts: vec![Part { shape: Primitive::Sphere { c: [0.0; 3], r: 0.5 }, patch: "sphere".into() }],
        cuts: vec![Primitive::Box { min: [0.0, 0.0, 0.0], max: [0.6, 0.6, 0.6] }],
        mesh: None,
        mesh_scale: 1.0,
        mesh_offset: [0.0; 3],
        patches: vec![],
        core_half: [0.56; 3],
        h: 0.05,
        layers: 4,
    };
    let mut m = hybrid(
        "Cat's eye",
        "The \"cat's eye\" benchmark (Bergen 2010, §4.3.4): a rigid sphere of radius 0.5 m with one octant removed, hit by \
         a plane wave travelling into the open octant. The re-entrant corner acts as a retro-reflector. The \
         non-convex geometry is meshed with finite elements (CSG: sphere minus box) and coupled to the unbounded \
         spherical wave expansion.",
        spec,
        1.0,
    );
    let d = crate::geom::V3::new(-1.0, -1.0, -1.0).normalized();
    m.incident = Some(PlaneWave { dir: d.arr(), amp: c(1.0) });
    m.probes = vec![[1.2, 1.2, 1.2], [-1.2, -1.2, -1.2]];
    m.defaults =
        Defaults { freq: 200.0, n_trunc: 1.5, f_min: 20.0, f_max: 400.0, view: vec![-1.5, -1.5, -1.5, 1.5, 1.5, 1.5] };
    m
}

fn fe_sphere() -> Model {
    use crate::fe::{FeSpec, Part, Primitive};
    let a = 0.3;
    let spec = FeSpec {
        parts: vec![Part { shape: Primitive::Sphere { c: [0.0; 3], r: a }, patch: "sphere".into() }],
        cuts: vec![],
        mesh: None,
        mesh_scale: 1.0,
        mesh_offset: [0.0; 3],
        patches: vec![],
        core_half: [0.36; 3],
        h: 0.03,
        layers: 4,
    };
    let mut m = hybrid(
        "Rigid sphere via FE–WB",
        "Validation of the hybrid FE–WB coupling: plane wave scattering by a rigid sphere (radius 0.3 m) whose \
         surface is represented by the voxel faces of the FE mesh. Compare with the exact solution; the remaining \
         error is due to the staircase approximation of the sphere and the FE discretisation.",
        spec,
        0.65,
    );
    m.incident = pw_x();
    m.analytic = Some(Analytic::RigidSphere { center: [0.0; 3], a });
    m.probes = vec![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    m.defaults =
        Defaults { freq: 300.0, n_trunc: 1.5, f_min: 50.0, f_max: 600.0, view: vec![-1.5, -1.5, -1.5, 1.5, 1.5, 1.5] };
    m
}

fn fe_monopole() -> Model {
    use crate::fe::FeSpec;
    let spec = FeSpec {
        parts: vec![],
        cuts: vec![],
        mesh: None,
        mesh_scale: 1.0,
        mesh_offset: [0.0; 3],
        patches: vec![],
        core_half: [0.3; 3],
        h: 0.03,
        layers: 5,
    };
    let mut m = hybrid(
        "Monopole in an FE region",
        "A point source (1 Pa at 1 m) inside an empty FE region coupled to the unbounded WB model. The exact \
         field is the free-field monopole; the difference measures the accuracy of the FE discretisation and of \
         the FE–WB coupling on the truncation sphere.",
        spec,
        0.6,
    );
    m.sources = vec![Source { pos: [0.08, 0.05, -0.03], strength: c(1.0), kind: SourceKind::Amplitude }];
    m.analytic = Some(Analytic::Monopole { pos: [0.08, 0.05, -0.03], amp: 1.0 });
    m.probes = vec![[1.0, 0.0, 0.0]];
    m.defaults =
        Defaults { freq: 250.0, n_trunc: 1.5, f_min: 50.0, f_max: 500.0, view: vec![-1.5, -1.5, -1.5, 1.5, 1.5, 1.5] };
    m
}

/// Build a hybrid FE–WB radiation model around an imported closed surface mesh.
pub fn model_from_mesh(path: &str) -> Result<Model, String> {
    use crate::fe::{FeSpec, MeshSource, PatchBc};
    let src = MeshSource::File { path: path.to_string() };
    let mesh = crate::fe::load_mesh(&src)?;
    let bb = mesh.bbox();
    let size = bb.size();
    let maxd = size.x.max(size.y).max(size.z);
    // meshes exported in millimetres are scaled to metres
    let scale = if maxd > 20.0 { 1e-3 } else { 1.0 };
    let c = bb.center() * (-scale);
    let size = size * scale;
    let maxd = maxd * scale;
    let h = maxd / 24.0;
    let half = [size.x / 2.0 + 2.0 * h, size.y / 2.0 + 2.0 * h, size.z / 2.0 + 2.0 * h];
    let radius = crate::geom::V3::from_arr(half).norm() * 1.08;
    let patches: Vec<PatchBc> = mesh
        .patch_names
        .iter()
        .enumerate()
        .map(|(i, n)| PatchBc {
            name: n.clone(),
            bc: if i == 0 { crate::model::Bc::Velocity { vn: C64::new(1e-3, 0.0) } } else { crate::model::Bc::Rigid },
            vel: None,
        })
        .collect();
    let spec = FeSpec {
        parts: vec![],
        cuts: vec![],
        mesh: Some(src),
        mesh_scale: scale,
        mesh_offset: c.arr(),
        patches,
        core_half: half,
        h,
        layers: 4,
    };
    let name = std::path::Path::new(path).file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let fluid = crate::model::Fluid::default();
    let fmax = fluid.c / (8.0 * h);
    let r2 = 2.0 * radius;
    Ok(Model {
        name: format!("Imported mesh: {name}"),
        description: format!(
            "Hybrid FE–WB radiation model generated from {path} ({} triangles, {} closed shells, patches: {}). \
             The mesh was centred at the origin{}. The first patch vibrates with 1 mm/s, all others are rigid: \
             change the patch boundary conditions in the Model tab.",
            mesh.tris.len(),
            mesh.shells.len(),
            mesh.patch_names.join(", "),
            if scale != 1.0 { " and converted from mm to m" } else { "" }
        ),
        dim: crate::model::Dim::Three,
        fluid,
        subdomains: vec![],
        exterior: Some(crate::model::Exterior::new([0.0; 3], radius)),
        exteriors: vec![],
        baffle: None,
        fe: Some(spec),
        sources: vec![],
        incident: None,
        probes: vec![[r2, 0.0, 0.0], [0.0, r2, 0.0], [0.0, 0.0, r2]],
        analytic: None,
        defaults: crate::model::Defaults {
            freq: (fmax * 0.5).min(500.0).round(),
            n_trunc: 1.5,
            f_min: 20.0,
            f_max: fmax.round(),
            view: vec![-r2, -r2, -r2, r2, r2, r2],
        },
    })
}
