//! Nastran deck constraints, loads and material applied to an FE part (`fe::deck::apply_deck`): example `fea_deck_import`
//! (0.5 x 0.05 x 0.05 m cantilever of 40 x 4 x 4 CHEXA, MAT1 E = 210 GPa, nu = 0.3, SPC1 123 at the root, 25 FORCE cards of
//! 40 N, 1 kN in -z in total, at the tip).
//!
//! Expected: the model gets one fixed support (translations fixed, rotations free) and one force of 1 kN in -z, each on a
//! connection area that lists the deck's nodes (25 root nodes, 25 tip nodes), and the part carries the deck material;
//! the tip deflection is the Timoshenko beam value delta = P L^3 / (3 E I) + P L / (kappa G A) = 0.384 mm within 6 %
//! (Hexa 8, 4 elements over the depth; see solid_cantilever_tip_load). Applying the deck twice does not duplicate the
//! components. A part that is not bound to a geometry is refused.

use crate::common::*;
use omp::fe::deck::{DeckUnits, apply_deck, apply_deck_with_units};

fn deck(l: f64, h: f64, nx: usize, ny: usize, e: &str, p: f64) -> String {
    let id = |i: usize, j: usize, k: usize| 1 + i + (nx + 1) * (j + (ny + 1) * k);
    let mut s = String::from("BEGIN BULK\n");
    for k in 0..=ny {
        for j in 0..=ny {
            for i in 0..=nx {
                s.push_str(&format!(
                    "GRID,{},,{:.9},{:.9},{:.9}\n",
                    id(i, j, k),
                    l * i as f64 / nx as f64,
                    h * j as f64 / ny as f64,
                    h * k as f64 / ny as f64
                ));
            }
        }
    }
    let mut eid = 1;
    for k in 0..ny {
        for j in 0..ny {
            for i in 0..nx {
                let g = [
                    id(i, j, k),
                    id(i + 1, j, k),
                    id(i + 1, j + 1, k),
                    id(i, j + 1, k),
                    id(i, j, k + 1),
                    id(i + 1, j, k + 1),
                    id(i + 1, j + 1, k + 1),
                    id(i, j + 1, k + 1),
                ];
                s.push_str(&format!(
                    "{:<8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}+E{:<6}\n",
                    "CHEXA", eid, 1, g[0], g[1], g[2], g[3], g[4], g[5], eid
                ));
                s.push_str(&format!("{:<8}{:>8}{:>8}\n", format!("+E{eid}"), g[6], g[7]));
                eid += 1;
            }
        }
    }
    s.push_str(&format!("PSOLID,1,7\nMAT1,7,{e},,.3,7850.\n"));
    for k in 0..=ny {
        for j in 0..=ny {
            s.push_str(&format!("SPC1,1,123,{}\n", id(0, j, k)));
            s.push_str(&format!("FORCE,2,{},0,{},0.,0.,-1.\n", id(nx, j, k), p / ((ny + 1) * (ny + 1)) as f64));
        }
    }
    s.push_str("ENDDATA\n");
    s
}

fn count(p: &Project, kind: &str) -> usize {
    p.components.iter().filter(|c| c.kind == kind).count()
}

#[test]
fn deck_import_example_matches_the_beam_and_reapplies_cleanly() {
    let (l, h, e, nu, p) = (0.5f64, 0.05f64, 2.1e11f64, 0.3f64, 1e3f64);
    let mut pr = demo_id("fea_deck_import");
    assert_eq!((count(&pr, "fixed_support"), count(&pr, "force")), (1, 1));
    let part = pr.components.iter().find(|c| c.kind == "fe_solid").unwrap().clone();
    assert_eq!(part.params.get("E"), Some(&Value::Num(e)));
    assert_eq!(part.params.get("nu"), Some(&Value::Num(nu)));
    assert_eq!(part.params.get("rho"), Some(&Value::Num(7850.0)));
    let sup = pr.components.iter().find(|c| c.kind == "fixed_support").unwrap();
    assert_eq!(sup.params.get("cx"), Some(&Value::Bool(true)));
    assert_eq!(sup.params.get("crx"), Some(&Value::Bool(false)));
    let frc = pr.components.iter().find(|c| c.kind == "force").unwrap();
    let Some(Value::Vec3(d)) = frc.params.get("dir") else { panic!("dir") };
    assert!((d[2] + p).abs() < 1e-9 && d[0] == 0.0, "{d:?}");
    // both areas list their 25 deck nodes
    let asset = pr.geometry(part.geom.as_ref().unwrap().asset_id).unwrap();
    assert_eq!(asset.interfaces.len(), 2);
    for o in &asset.node_overrides {
        assert_eq!(o.add_nodes.len(), 25, "{}", o.interface_name);
    }

    // applying the deck again replaces the supports, loads and areas
    let model = omp::fe::nastran::parse(&deck(l, h, 40, 4, "2.1+11", p)).and_then(|d| d.to_model()).unwrap();
    let r = apply_deck(&mut pr, part.id, &model).unwrap();
    assert_eq!((r.supports, r.loads, r.material), (1, 1, true));
    assert_eq!((count(&pr, "fixed_support"), count(&pr, "force")), (1, 1));
    assert_eq!(pr.geometry(part.geom.as_ref().unwrap().asset_id).unwrap().interfaces.len(), 2);

    let i_ = h.powi(4) / 12.0;
    let g = e / (2.0 * (1.0 + nu));
    let exact = p * l.powi(3) / (3.0 * e * i_) + p * l / (5.0 / 6.0 * g * h * h);
    let res = run(&pr, 0);
    // the force's connection area (named after the FORCE set id) is the 25 tip nodes
    let z = -last(&res, "Deck part", "deck_load_force_2 mean displacement z");
    let root = last(&res, "Deck part", "deck_spc_spc_1_123 mean displacement |u|");
    assert!(root < 1e-3 * exact, "clamped root moved by {root}");
    assert_rel_below(z, exact, 0.06, "tip deflection vs beam");
}

#[test]
fn deck_units_and_refusals() {
    // a deck in the mm system (MPa, N): E = 2.1e5 MPa, coordinates in mm, force in N, moment N mm
    let mut pr = demo_id("fea_deck_import");
    let part = pr.components.iter().find(|c| c.kind == "fe_solid").unwrap().id;
    let model = omp::fe::nastran::parse(&deck(500.0, 50.0, 4, 2, "2.1+5", 1e3)).and_then(|d| d.to_model()).unwrap();
    let r = apply_deck_with_units(&mut pr, part, &model, &DeckUnits::MM_N_MPA).unwrap();
    assert!(r.material);
    let c = pr.comp(part).unwrap();
    assert_eq!(c.params.get("E"), Some(&Value::Num(2.1e11)));
    assert_eq!(c.params.get("rho"), Some(&Value::Num(7850.0e12)));
    let frc = pr.components.iter().find(|c| c.kind == "force").unwrap();
    let Some(Value::Vec3(d)) = frc.params.get("dir") else { panic!("dir") };
    assert_abs_below(d[2] + 1e3, 0.0, 1e-9, &format!("forces keep N: {d:?}"));

    // a part without geometry, and a component that is no FE part
    let mut b = B::new("x", "");
    let body = b.add("body", "Body", 100.0, 100.0, &[]);
    let mut p2 = b.p;
    assert!(apply_deck(&mut p2, body, &model).unwrap_err().contains("FE part"));
    assert!(apply_deck(&mut p2, 9999, &model).is_err());
}
