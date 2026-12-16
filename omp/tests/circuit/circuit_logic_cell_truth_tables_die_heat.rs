//! NAND4 gate, D latch and D flip-flop on one rail with the heat interfaces on one thermal mass
//! (example `el_logic_cell_supply_die_heat`).
//!
//! Physics: a 4-bit pattern counts words k = 0 ... 15 at 1 us per word (A = b0, B = b1, C = b2, D = b3) and a clock
//! rises 0.5 us into every word. The expected outputs come from the behavioral definitions of the cells, evaluated
//! here word by word (independent of the engine):
//! - NAND4 = 0 only when A = B = C = D = 1 (word 15);
//! - transparent-high latch with asynchronous-high reset D (priority): q = 0 while D = 1, else q follows A while
//!   B = 1, else holds; it starts at 0;
//! - rising-edge flip-flop with asynchronous-high reset D and asynchronous set C (reset has priority): q = 0 while
//!   D = 1, else q = 1 while C = 1, else q = A sampled at the edge (A is constant over a word);
//! - qn is the complement of q, and no setup / hold violation is reported.
//! Outputs are sampled 0.9 us into the word and judged against half the 1.8 V rail (loaded high level is
//! 1.8 V * 500 / (500 + R_out), far above 0.9 V; the low level far below).
//!
//! Energy: the cells have no storage, so what each dissipates (supply power minus power in the loads, reported as
//! "average heat dissipation" = energy / time) must heat the thermal mass: C * dT = sum(P_avg) * t_end. The
//! tolerance of 1 % covers the staggered exchange (the cell sees the node temperature one Run Setup step late
//! and the metric is an average over the same steps).

use crate::common::*;

#[test]
fn logic_cell_truth_tables_die_heat() {
    let p = demo_id("el_logic_cell_supply_die_heat");
    let r = run(&p, 0);
    let t = &r.time;
    let at = |t_s: f64| t.iter().position(|&x| x >= t_s - 1e-12).expect("sample time");
    let nand = channel(&r, "Nand4", "vout");
    let lq = channel(&r, "Latch", "q");
    let lqn = channel(&r, "Latch", "qn");
    let fq = channel(&r, "FF", "q");
    let fqn = channel(&r, "FF", "qn");
    let viol = channel(&r, "FF", "violations");
    let hi = |v: f64| v > 0.9;
    let mut latch = false;
    for k in 0..16usize {
        let (a, bb, c, d) = (k & 1 == 1, k >> 1 & 1 == 1, k >> 2 & 1 == 1, k >> 3 & 1 == 1);
        // latch state at the end of the word (it settles within 10 ns of the word start)
        latch = if d {
            false
        } else if bb {
            a
        } else {
            latch
        };
        let ff = if d {
            false
        } else if c {
            true
        } else {
            a
        };
        let idx = at(k as f64 * 1e-6 + 0.9e-6);
        assert_eq!(hi(nand[idx]), !(a && bb && c && d), "NAND4 in word {k}: {} V", nand[idx]);
        assert_eq!(hi(lq[idx]), latch, "latch q in word {k}: {} V", lq[idx]);
        assert_eq!(hi(lqn[idx]), !latch, "latch qn in word {k}: {} V", lqn[idx]);
        assert_eq!(hi(fq[idx]), ff, "flip-flop q in word {k}: {} V", fq[idx]);
        assert_eq!(hi(fqn[idx]), !ff, "flip-flop qn in word {k}: {} V", fqn[idx]);
    }
    assert!(viol.iter().all(|&v| v == 0.0), "setup / hold violations reported");

    let t_end = *t.last().unwrap();
    let c_die = 1e-6;
    let d_t = last(&r, "Die", "temperature") - 298.15;
    let q: f64 =
        ["Nand4", "Latch", "FF"].iter().map(|c| metric(&r, c, "average heat dissipation")).sum::<f64>() * t_end;
    assert!(q > 0.0 && d_t > 0.0, "cells must dissipate heat: q = {q} J, dT = {d_t} K");
    assert_rel_close(c_die * d_t, q, 0.01, "die heat C*dT vs summed cell dissipation");
}
