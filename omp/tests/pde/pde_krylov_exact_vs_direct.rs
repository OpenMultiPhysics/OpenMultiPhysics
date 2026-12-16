//! Every Krylov method against the `faer` sparse LU on small systems (n = 300, random sparsity, deterministic):
//! real SPD BᵀB + I (CG, MINRES, GMRES, BiCGStab), real nonsymmetric R + 6I (GMRES, BiCGStab), complex Hermitian
//! positive definite CᴴC + I (CG), complex Hermitian indefinite blockdiag(CᴴC + I, −CᴴC − I) (MINRES), complex
//! symmetric P + iQ with real SPD P, Q (COCG, GMRES). The constructions bound the spectra away from zero
//! (κ ≲ 1e2), so with rtol = 1e-12 every solution must agree with LU to a relative max error ≤ 1e-8.
//! Unrestarted GMRES (m = n) must terminate within n iterations (exact-arithmetic finite termination, Saad 2003
//! Prop. 6.10). Also checks the `faer` round trip and the spec parser of `linsolve`.

use omp::pde::linsolve::{LinearSolverConfig, Method, PrecondKind, solve};
use omp::pde::sparse::gallery;
use omp::pde::{C64, CsrMatrix, IdentityPrecond, Jacobi, Scalar, SolverOptions, bicgstab, cg, cocg, gmres, minres};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

/// Random sparse n × n real matrix with about `per_row` entries in (−1, 1) per row.
fn random_sparse(n: usize, per_row: usize, rng: &mut Lcg) -> CsrMatrix<f64> {
    let mut t = Vec::new();
    for i in 0..n {
        for _ in 0..per_row {
            let j = (rng.next() * n as f64) as usize % n;
            t.push((i, j, 2.0 * rng.next() - 1.0));
        }
    }
    CsrMatrix::from_triplets(n, n, &t).unwrap()
}

fn rel_err<T: Scalar>(x: &[T], xd: &[T]) -> f64 {
    let e = x.iter().zip(xd).map(|(a, b)| (*a - *b).abs()).fold(0.0, f64::max);
    e / xd.iter().map(|v| v.abs()).fold(0.0, f64::max)
}

fn rhs<T: Scalar>(n: usize, rng: &mut Lcg) -> Vec<T> {
    (0..n).map(|_| T::from_f64(rng.next() - 0.5)).collect()
}

#[test]
fn pde_krylov_exact_vs_direct() {
    let n = 300;
    let mut rng = Lcg(12345);
    let tight = SolverOptions { rtol: 1e-12, max_iter: 5000, restart: n, ..Default::default() };
    let restarted = SolverOptions { restart: 20, ..tight.clone() };

    // ---- real SPD: A = BᵀB + I
    let bm = random_sparse(n, 4, &mut rng);
    let spd = bm.transpose().matmul(&bm).add_scaled(1.0, &CsrMatrix::identity(n), 1.0).unwrap();
    let b: Vec<f64> = rhs(n, &mut rng);
    let xd = spd.direct_solve(&b).unwrap();
    let jac = Jacobi::new(&spd).unwrap();
    for name in ["cg", "minres", "gmres(n)", "gmres(20)", "bicgstab"] {
        let mut x = vec![0.0; n];
        let s = match name {
            "cg" => cg(&spd, &b, &mut x, &jac, &tight),
            "minres" => minres(&spd, &b, &mut x, &jac, &tight),
            "gmres(n)" => gmres(&spd, &b, &mut x, &jac, &tight),
            "gmres(20)" => gmres(&spd, &b, &mut x, &jac, &restarted),
            _ => bicgstab(&spd, &b, &mut x, &jac, &tight),
        };
        assert!(s.converged, "SPD {name}: {:?}", s.reason);
        let e = rel_err(&x, &xd);
        assert!(e <= 1e-8, "SPD {name}: error {e:e}");
        if name == "gmres(n)" {
            assert!(s.iterations <= n, "unrestarted GMRES used {} > n iterations", s.iterations);
        }
    }

    // ---- real nonsymmetric, diagonally shifted for nonsingularity
    let ns = random_sparse(n, 5, &mut rng).add_scaled(1.0, &CsrMatrix::identity(n), 6.0).unwrap();
    let xd = ns.direct_solve(&b).unwrap();
    for name in ["gmres(n)", "gmres(20)", "bicgstab"] {
        let mut x = vec![0.0; n];
        let s = match name {
            "gmres(n)" => gmres(&ns, &b, &mut x, &IdentityPrecond, &tight),
            "gmres(20)" => gmres(&ns, &b, &mut x, &IdentityPrecond, &restarted),
            _ => bicgstab(&ns, &b, &mut x, &IdentityPrecond, &tight),
        };
        assert!(s.converged, "nonsymmetric {name}: {:?}", s.reason);
        let e = rel_err(&x, &xd);
        assert!(e <= 1e-8, "nonsymmetric {name}: error {e:e}");
    }

    // ---- complex matrices
    let i1 = C64::new(0.0, 1.0);
    let cre = random_sparse(n, 4, &mut rng);
    let cim = random_sparse(n, 4, &mut rng);
    let c: CsrMatrix<C64> =
        cre.map(|v| C64::new(v, 0.0)).add_scaled(C64::new(1.0, 0.0), &cim.map(|v| C64::new(v, 0.0)), i1).unwrap();
    let eye: CsrMatrix<C64> = CsrMatrix::identity(n);
    let one = C64::new(1.0, 0.0);
    let bc: Vec<C64> = (0..n).map(|_| C64::new(rng.next() - 0.5, rng.next() - 0.5)).collect();

    // Hermitian positive definite: CᴴC + I
    let hpd = c.conj_transpose().matmul(&c).add_scaled(one, &eye, one).unwrap();
    let xd = hpd.direct_solve(&bc).unwrap();
    let mut x = vec![C64::new(0.0, 0.0); n];
    let s = cg(&hpd, &bc, &mut x, &IdentityPrecond, &tight);
    assert!(s.converged && rel_err(&x, &xd) <= 1e-8, "complex HPD CG: {:?} err {:e}", s.reason, rel_err(&x, &xd));

    // Hermitian indefinite: blockdiag(H, −H) with H = CᴴC + I, eigenvalues in [−λmax, −1] ∪ [1, λmax]
    let mut t = Vec::new();
    for i in 0..n {
        let (cols, vals) = hpd.row(i);
        for (&j, &v) in cols.iter().zip(vals) {
            t.push((i, j, v));
            t.push((n + i, n + j, -v));
        }
    }
    let herm_ind = CsrMatrix::from_triplets(2 * n, 2 * n, &t).unwrap();
    let b2: Vec<C64> = (0..2 * n).map(|_| C64::new(rng.next() - 0.5, rng.next() - 0.5)).collect();
    let xd = herm_ind.direct_solve(&b2).unwrap();
    let mut x = vec![C64::new(0.0, 0.0); 2 * n];
    let s = minres(&herm_ind, &b2, &mut x, &IdentityPrecond, &tight);
    assert!(s.converged, "complex Hermitian indefinite MINRES: {:?}", s.reason);
    assert!(rel_err(&x, &xd) <= 1e-8, "MINRES error {:e}", rel_err(&x, &xd));

    // complex symmetric (not Hermitian): S = P + i Q with real SPD P = BᵀB + I, Q = DᵀD + I, nonsingular since
    // xᴴ S x = xᴴPx + i xᴴQx ≠ 0
    let d = random_sparse(n, 4, &mut rng);
    let q = d.transpose().matmul(&d).add_scaled(1.0, &CsrMatrix::identity(n), 1.0).unwrap();
    let csym = spd.map(|v| C64::new(v, 0.0)).add_scaled(one, &q.map(|v| C64::new(v, 0.0)), i1).unwrap();
    let xd = csym.direct_solve(&bc).unwrap();
    for name in ["cocg", "gmres"] {
        let mut x = vec![C64::new(0.0, 0.0); n];
        let s = if name == "cocg" {
            cocg(&csym, &bc, &mut x, &IdentityPrecond, &tight)
        } else {
            gmres(&csym, &bc, &mut x, &IdentityPrecond, &tight)
        };
        assert!(s.converged, "complex symmetric {name}: {:?}", s.reason);
        assert!(rel_err(&x, &xd) <= 1e-8, "complex symmetric {name}: error {:e}", rel_err(&x, &xd));
    }

    // ---- faer round trip
    let f = csym.to_faer();
    assert_eq!(CsrMatrix::<C64>::from_faer(&f), csym, "faer round trip (complex)");
    assert_eq!(CsrMatrix::<f64>::from_faer(&spd.to_faer()), spd, "faer round trip (real)");

    // ---- one-call solve with parsed specs on a 40 × 40 Poisson problem
    let p: CsrMatrix<f64> = gallery::poisson_2d(40, 40);
    let bp = vec![1.0; 1600];
    let xd = p.direct_solve(&bp).unwrap();
    for spec in [
        "direct",
        "cg+amg",
        "cg_ssor(1.2)",
        "pcg+sgs",
        "gmres(40)+ilu(1)",
        "bicgstab+ilu0",
        "minres+jacobi",
        "cocg+jacobi",
        "amg",
    ] {
        let cfg =
            LinearSolverConfig::parse(spec).unwrap_or_else(|e| panic!("parse {spec}: {e}")).with_tolerance(1e-11, 5000);
        let mut x = vec![0.0; 1600];
        let s = solve(&p, &bp, &mut x, &cfg).unwrap_or_else(|e| panic!("{spec}: {e}"));
        assert!(s.converged, "{spec}: {:?} after {} iterations", s.reason, s.iterations);
        let e = rel_err(&x, &xd);
        assert!(e <= 1e-8, "{spec}: error {e:e}");
    }
    let cfg = LinearSolverConfig::parse("GMRES(25)+ILU(2)").unwrap();
    assert_eq!((cfg.method, cfg.precond, cfg.opts.restart), (Method::Gmres, PrecondKind::Ilu { level: 2 }, 25));
    assert!(LinearSolverConfig::parse("cg+ssor(2.5)").is_err());
    assert!(LinearSolverConfig::parse("qmr").is_err());
}
