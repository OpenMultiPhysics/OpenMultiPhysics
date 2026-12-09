//! ASTM E1049-85 rainflow counting. The sequence of E1049 Fig. 6 (-2, 1, -3, 5, -1, 3, -4, 4, -2) gives
//! (Table 1 of the standard) ranges 3, 4, 6, 8, 9 with 0.5, 1.5, 0.5, 1.0, 0.5 cycles (4 cycles in total =
//! (9 - 1) / 2). The three-point and the four-point algorithm agree, half cycles of the residue are
//! counted, plateaus and monotone intermediate points are not reversals, a gate removes small
//! reversals, and a sampled sine of 20 periods gives 19.5 cycles of range 2A plus two half cycles of range A.

use crate::common::*;
use omp::life::rainflow::*;

fn table(c: &[Cycle]) -> Vec<(f64, f64)> {
    range_table(c, 1e-12)
}

#[test]
fn astm_e1049_example_counts() {
    let x = [-2.0, 1.0, -3.0, 5.0, -1.0, 3.0, -4.0, 4.0, -2.0];
    let c = rainflow(&x, 0.0);
    let expect = [(3.0, 0.5), (4.0, 1.5), (6.0, 0.5), (8.0, 1.0), (9.0, 0.5)];
    let t = table(&c);
    assert_eq!(t.len(), expect.len(), "{t:?}");
    for (g, e) in t.iter().zip(expect) {
        assert!((g.0 - e.0).abs() < 1e-12 && (g.1 - e.1).abs() < 1e-12, "{g:?} vs {e:?}");
    }
    assert!((total_count(&c) - 4.0).abs() < 1e-12);
    // the one closed cycle is the range 4 between -1 and 3 (mean 1)
    let full: Vec<&Cycle> = c.iter().filter(|c| c.count == 1.0).collect();
    assert_eq!(full.len(), 1);
    assert!((full[0].range - 4.0).abs() < 1e-12 && (full[0].mean - 1.0).abs() < 1e-12);
    // four-point rule gives the same table
    let t4 = table(&rainflow_four_point(&x, 0.0));
    assert_eq!(t4, t);
    // the counts always add up to (reversals - 1) / 2, for both algorithms, on a longer pseudo-random history
    let mut s = 7u64;
    let y: Vec<f64> = (0..400)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f64) / (1u64 << 31) as f64 * 10.0 - 5.0
        })
        .collect();
    let nrev = reversals(&y, 0.0).len() as f64;
    for c in [rainflow(&y, 0.0), rainflow_four_point(&y, 0.0)] {
        assert!((total_count(&c) - (nrev - 1.0) / 2.0).abs() < 1e-9, "{} vs {}", total_count(&c), (nrev - 1.0) / 2.0);
    }
}

#[test]
fn reversals_plateaus_monotone_and_gate() {
    // plateau and monotone intermediate points are dropped; first and last sample are kept
    let r: Vec<f64> = reversals(&[0.0, 1.0, 2.0, 2.0, 2.0, 1.0, 0.0, -1.0, 0.0], 0.0).iter().map(|p| p.1).collect();
    assert_eq!(r, vec![0.0, 2.0, -1.0, 0.0]);
    // a gate of 2 removes the 5 -> 4 -> 5.5 dip
    let g: Vec<f64> = reversals(&[0.0, 5.0, 4.0, 5.5, -1.0, 3.0], 2.0).iter().map(|p| p.1).collect();
    assert_eq!(g, vec![0.0, 5.5, -1.0, 3.0]);
    let ungated: Vec<f64> = reversals(&[0.0, 5.0, 4.0, 5.5, -1.0, 3.0], 0.0).iter().map(|p| p.1).collect();
    assert_eq!(ungated, vec![0.0, 5.0, 4.0, 5.5, -1.0, 3.0]);
    // constant and single-point histories have no cycle
    assert!(rainflow(&[1.0, 1.0, 1.0], 0.0).is_empty());
    assert!(rainflow(&[3.0], 0.0).is_empty());
}

#[test]
fn sampled_sine_gives_half_cycles_at_the_ends() {
    let a = 3.0;
    let x: Vec<f64> = (0..=400).map(|i| a * (2.0 * std::f64::consts::PI * i as f64 / 20.0).sin()).collect();
    for c in [rainflow(&x, 0.0), rainflow_four_point(&x, 0.0)] {
        let t = range_table(&c, 1e-6);
        assert_eq!(t.len(), 2, "{t:?}");
        assert!((t[0].0 - a).abs() < 1e-9 && (t[0].1 - 1.0).abs() < 1e-12, "{t:?}");
        assert!((t[1].0 - 2.0 * a).abs() < 1e-9 && (t[1].1 - 19.5).abs() < 1e-12, "{t:?}");
        assert!((total_count(&c) - 20.5).abs() < 1e-12);
    }
}
