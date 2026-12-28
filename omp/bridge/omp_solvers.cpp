// =============================================================================
// omp_solvers — direct/iterative linear solvers (OmpDirectCore, SparseQR,
// SparseLU, Pardiso/Accelerate/MUMPS, ADMM/BB/APGD/PSOR, joint-limit active
// set), integrator & contact model setup, modal reduction, and static analysis.
// =============================================================================

#include "omp_internal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/OrderingMethods>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <Eigen/SparseLU>
#include <Eigen/SparseQR>

#include "chrono/fea/ChNodeFEAxyz.h"
#include "chrono/fea/ChNodeFEAxyzrot.h"
#include "chrono/fea/multiphysics/ChFEModelDeformation.h"
#include "chrono/fea/multiphysics/ChFEModelThermoDeformation.h"
#include "chrono/physics/ChLinkRSDA.h"
#include "chrono/physics/ChLinkTSDA.h"
#include "chrono/physics/ChModalAnalysisUndamped.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/solver/ChConstraintNgeneric.h"
#include "chrono/solver/ChConstraintThreeGeneric.h"
#include "chrono/solver/ChConstraintTwoBodies.h"
#include "chrono/solver/ChConstraintTwoGeneric.h"
#include "chrono/solver/ChGeneralizedEigenSolver.h"
#include "chrono/solver/ChGeneralizedEigenSolverSym.h"
#include "chrono/solver/ChIterativeSolver.h"
#include "chrono/solver/ChSolverADMM.h"
#include "chrono/solver/ChSolverAPGD.h"
#include "chrono/solver/ChSolverBB.h"
#include "chrono/solver/ChSolverPSOR.h"
#include "chrono/timestepper/ChTimestepper.h"
#include "chrono/timestepper/ChTimestepperHHT.h"
#include "chrono/timestepper/ChTimestepperImplicit.h"
#include "chrono_modal/ChCmsDamping.h"
#ifdef OMP_HAVE_MULTICORE
#include "chrono_multicore/physics/ChSystemMulticore.h"
#endif
#ifdef OMP_HAVE_PARDISOMKL
#include "chrono_pardisomkl/ChSolverPardisoMKL.h"
#include <mkl_service.h>
#endif
#ifdef OMP_HAVE_MUMPS
#include "chrono_mumps/ChSolverMumps.h"
#endif

using namespace chrono;
using namespace chrono::fea;
using namespace chrono::modal;
using namespace omp;

// ---- the default direct solver (SparseQR in the run setup)
// Rank-revealing sparse QR copes with redundant constraints and with motions a static analysis leaves
// free, but Eigen's SparseQR is a left-looking, non-supernodal factorization: on solid meshes it is two to
// three orders of magnitude slower than a sparse LU / LDLᵀ (10k unknowns: 160 s against 0.04–1 s; 38k:
// not done after 30 min). OmpDirectCore therefore solves [H Cqᵀ; Cq −E] as follows:
// 1. Equilibration: rows and columns are scaled (Ruiz, each with its own factor) until the largest entry of
//    each is close to 1; a symmetric matrix gets equal row and column factors and stays symmetric. Separate
//    factors matter for unsymmetric matrices: with internal states in other units (e.g. the spool position
//    and chamber pressures [Pa] of a hydraulic actuator, dṗ/dU ~ 1e8 against 1 on the diagonal) symmetric
//    scaling cannot balance the large one-sided entries and leaves a condition ~1e10 (reported singular)
//    for a well-posed block-triangular matrix; two-sided scaling brings it to ~10. On the raw matrix Eigen's SparseQR pivot threshold (20·(m+n)·ε·largest column norm) is
//    relative to the stiffest column: with stiff elements (e.g. a 0.2 m steel Euler beam, H ~ 1e12) the
//    unit constraint columns fall below it and supports and joints are silently dropped. One pass of
//    1/√(row max) still leaves the constraint rows at ~1/√H (condition ~1e11 for a steel solid); the
//    iteration brings the condition of the scaled matrix down to that of the model (~1e6).
// 2. Fast factorization of the scaled matrix: Intel oneMKL Pardiso where built, Apple Accelerate (LDLᵀ
//    with threshold partial pivoting for symmetric matrices, else LU or QR), otherwise Eigen SparseLU.
// 3. Singularity test: two steps of inverse iteration estimate ‖A⁻¹‖ (Pardiso perturbs tiny pivots
//    instead of failing, so a failed factorization alone says nothing). A singular matrix (estimate
//    ~1/ε, or a failed factorization) is first tested for redundant constraint rows: a rank-revealing
//    sparse QR of Cqᵀ alone (cheap: Cq is small next to H) finds the dependent rows, which are left out
//    (identity rows, multiplier 0, so the load goes to the equivalent constraints that stay, a
//    deterministic choice), and the reduced matrix is factorized as in 2. Only if it is still singular
//    (motions the constraints leave free) is the whole system factorized by sparse QR, which gives a
//    basic solution, until the sparsity pattern changes.
// 4. Each solution is refined iteratively; its backward error is measured on the whole system. Left-out
//    rows that the solution does not satisfy are contradicting redundant constraints (or no longer
//    redundant ones from an earlier factorization): such systems are solved by QR in the least-squares
//    sense, and the run log says so.

// O(n) diagonal and dense partial-pivoted LU fast path for small systems (n <= 64).
// Avoids sparse symbolic/numeric dispatch overhead on 1D shaft drivetrains and small rigid/FE models.
// Falls back cleanly (returns false) on non-finite entries, near-zero pivots, or rank deficiency.
class SmallDirectFactor : public OmpSparseFactor {
  public:
    static constexpr int kMaxDenseN = 64;

    virtual bool Factor(const ChSparseMatrix& A, bool /*analyze*/) override {
        const int n = (int)A.rows();
        const int nnz = (int)A.nonZeros();
        m_n = n;
        m_diag = false;
        m_valid = false;
        if (n <= 0 || n != (int)A.cols())
            return false;
        // O(n) diagonal fast path when nnz == n and every nonzero lies on the diagonal.
        if (nnz == n) {
            bool all_diag = true;
            m_inv_d.assign(n, 0.0);
            for (int i = 0; i < n && all_diag; ++i) {
                bool found = false;
                for (ChSparseMatrix::InnerIterator it(A, i); it; ++it) {
                    if (it.col() != i) {
                        all_diag = false;
                        break;
                    }
                    const double v = it.value();
                    if (!std::isfinite(v) || v == 0.0) {
                        all_diag = false;
                        break;
                    }
                    m_inv_d[i] = 1.0 / v;
                    found = true;
                }
                if (!found)
                    all_diag = false;
            }
            if (all_diag) {
                m_diag = true;
                m_valid = true;
                return true;
            }
        }
        if (n > kMaxDenseN)
            return false;
        m_lu.assign((size_t)n * (size_t)n, 0.0);
        double max_abs = 0.0;
        for (int i = 0; i < n; ++i) {
            for (ChSparseMatrix::InnerIterator it(A, i); it; ++it) {
                const double v = it.value();
                if (!std::isfinite(v))
                    return false;
                m_lu[(size_t)i * (size_t)n + (size_t)it.col()] = v;
                max_abs = std::max(max_abs, std::abs(v));
            }
        }
        if (!(max_abs > 0.0))
            return false;
        const double piv_tol = 1e-13 * max_abs;
        m_piv.resize(n);
        for (int i = 0; i < n; ++i)
            m_piv[i] = i;
        for (int k = 0; k < n; ++k) {
            int p = k;
            double best = std::abs(m_lu[(size_t)k * (size_t)n + (size_t)k]);
            for (int i = k + 1; i < n; ++i) {
                const double av = std::abs(m_lu[(size_t)i * (size_t)n + (size_t)k]);
                if (av > best) {
                    best = av;
                    p = i;
                }
            }
            if (!(best > piv_tol) || !std::isfinite(best))
                return false;
            if (p != k) {
                std::swap(m_piv[k], m_piv[p]);
                double* rk = m_lu.data() + (size_t)k * (size_t)n;
                double* rp = m_lu.data() + (size_t)p * (size_t)n;
                for (int j = 0; j < n; ++j)
                    std::swap(rk[j], rp[j]);
            }
            const double* rk = m_lu.data() + (size_t)k * (size_t)n;
            const double inv_pk = 1.0 / rk[k];
            for (int i = k + 1; i < n; ++i) {
                double* ri = m_lu.data() + (size_t)i * (size_t)n;
                const double lik = ri[k] * inv_pk;
                ri[k] = lik;
                for (int j = k + 1; j < n; ++j)
                    ri[j] -= lik * rk[j];
            }
        }
        m_valid = true;
        return true;
    }

    virtual bool Solve(const ChVectorDynamic<double>& b, ChVectorDynamic<double>& x) override {
        if (!m_valid || (int)b.size() != m_n)
            return false;
        x.resize(m_n);
        if (m_diag) {
            for (int i = 0; i < m_n; ++i)
                x(i) = b(i) * m_inv_d[i];
            return true;
        }
        for (int i = 0; i < m_n; ++i)
            x(i) = b(m_piv[i]);
        // Forward substitution (unit lower triangular L)
        for (int i = 1; i < m_n; ++i) {
            const double* ri = m_lu.data() + (size_t)i * (size_t)m_n;
            double s = x(i);
            for (int j = 0; j < i; ++j)
                s -= ri[j] * x(j);
            x(i) = s;
        }
        // Back substitution (upper triangular U)
        for (int i = m_n - 1; i >= 0; --i) {
            const double* ri = m_lu.data() + (size_t)i * (size_t)m_n;
            double s = x(i);
            for (int j = i + 1; j < m_n; ++j)
                s -= ri[j] * x(j);
            x(i) = s / ri[i];
        }
        return x.allFinite();
    }

    bool IsDiagonal() const { return m_diag; }

  private:
    int m_n = 0;
    bool m_diag = false;
    bool m_valid = false;
    std::vector<double> m_inv_d;
    std::vector<double> m_lu;
    std::vector<int> m_piv;
};

// Eigen's supernodal sparse LU (COLAMD ordering)
class EigenLUFactor : public OmpSparseFactor {
  public:
    virtual bool Factor(const ChSparseMatrix& A, bool analyze) override {
        m_csc = A;
        m_csc.makeCompressed();
        if (analyze || !m_analyzed) {
            m_lu.analyzePattern(m_csc);
            m_analyzed = true;
        }
        m_lu.factorize(m_csc);
        return m_lu.info() == Eigen::Success;
    }
    virtual bool Solve(const ChVectorDynamic<double>& b, ChVectorDynamic<double>& x) override {
        x = m_lu.solve(b);
        return m_lu.info() == Eigen::Success;
    }

  private:
    Eigen::SparseMatrix<double, Eigen::ColMajor, int> m_csc;
    Eigen::SparseLU<Eigen::SparseMatrix<double, Eigen::ColMajor, int>, Eigen::COLAMDOrdering<int>> m_lu;
    bool m_analyzed = false;
};

#ifdef OMP_HAVE_PARDISOMKL
// Intel oneMKL Pardiso through Eigen (real unsymmetric matrix type 11: METIS ordering, scaling and
// weighted matching, pivots perturbed by 1e-13 instead of failing on singular matrices, up to 2 steps of
// iterative refinement). Each instance has its own Pardiso handle, so separate systems may be solved
// concurrently. Scopes MKL's thread-local pool to the owning system's thread budget to prevent N^2
// oversubscription when cases run in parallel.
class PardisoFactor : public OmpSparseFactor {
  public:
    explicit PardisoFactor(int threads = 1) : m_threads(std::max(1, threads)) {}
    virtual bool Factor(const ChSparseMatrix& A, bool analyze) override {
        MklThreadsGuard guard(m_threads);
        if (analyze || !m_analyzed) {
            m_lu.analyzePattern(A);
            m_analyzed = m_lu.info() == Eigen::Success;
            if (!m_analyzed)
                return false;
        }
        m_lu.factorize(A);
        return m_lu.info() == Eigen::Success;
    }
    virtual bool Solve(const ChVectorDynamic<double>& b, ChVectorDynamic<double>& x) override {
        MklThreadsGuard guard(m_threads);
        x = m_lu.solve(b);
        return m_lu.info() == Eigen::Success;
    }

  private:
    struct MklThreadsGuard {
        int prev;
        explicit MklThreadsGuard(int threads) : prev(mkl_set_num_threads_local(threads)) {}
        ~MklThreadsGuard() { mkl_set_num_threads_local(prev); }
    };
    Eigen::PardisoLU<ChSparseMatrix> m_lu;
    int m_threads;
    bool m_analyzed = false;
};
#endif

// Dependent columns of Ct (one column per constraint row of a Jacobian, one row per variable), by a
// rank-revealing sparse QR. False when there are none, or when that QR would fill in heavily (many
// constraints sharing the same variables, e.g. all nodes of a face tied to one body).
static bool DependentColumns(const Eigen::SparseMatrix<double, Eigen::ColMajor, int>& Ct, std::vector<int>& dep) {
    dep.clear();
    if (Ct.cols() == 0 || Ct.rows() == 0)
        return false;
    std::vector<double> per_row(Ct.rows(), 0.0);
    for (int k = 0; k < Ct.outerSize(); ++k)
        for (Eigen::SparseMatrix<double, Eigen::ColMajor, int>::InnerIterator it(Ct, k); it; ++it)
            per_row[it.row()] += 1;
    double work = 0;
    for (double c : per_row)
        work += c * c;
    if (work > 4e8)
        return false;
    Eigen::SparseQR<Eigen::SparseMatrix<double, Eigen::ColMajor, int>, Eigen::COLAMDOrdering<int>> qr(Ct);
    if (qr.info() != Eigen::Success)
        return false;
    const int rank = (int)qr.rank();
    if (rank >= (int)Ct.cols())
        return false;
    auto& perm = qr.colsPermutation().indices();
    for (int k = rank; k < (int)Ct.cols(); k++)
        dep.push_back(perm(k));
    std::sort(dep.begin(), dep.end());
    return true;
}

namespace omp {

// Redundant rows of the constraint block A(row0 .. row0 + m − 1, col0 .. col0 + nv − 1): local row indices,
// ascending. Each row is scaled to a largest entry of 1 first.
std::vector<int> RedundantConstraintRows(const ChSparseMatrix& A, int row0, int m, int col0, int nv) {
    std::vector<Eigen::Triplet<double>> t;
    for (int k = 0; k < m; k++) {
        double mx = 0;
        for (ChSparseMatrix::InnerIterator it(A, row0 + k); it; ++it)
            if (it.col() >= col0 && it.col() < col0 + nv)
                mx = std::max(mx, std::abs(it.value()));
        for (ChSparseMatrix::InnerIterator it(A, row0 + k); it; ++it)
            if (it.col() >= col0 && it.col() < col0 + nv && it.value() != 0)
                t.emplace_back((int)it.col() - col0, k, it.value() / mx);
    }
    Eigen::SparseMatrix<double, Eigen::ColMajor, int> Ct(nv, m);
    Ct.setFromTriplets(t.begin(), t.end());
    Ct.makeCompressed();
    std::vector<int> dep;
    DependentColumns(Ct, dep);
    return dep;
}

// A without the rows `rows` and the columns `cols` (ascending indices)
ChSparseMatrix WithoutRowsCols(const ChSparseMatrix& A, const std::vector<int>& rows, const std::vector<int>& cols) {
    std::vector<int> rmap(A.rows(), 0), cmap(A.cols(), 0);
    for (int i : rows)
        rmap[i] = -1;
    for (int j : cols)
        cmap[j] = -1;
    int nr = 0, nc = 0;
    for (auto& r : rmap)
        r = r < 0 ? -1 : nr++;
    for (auto& c : cmap)
        c = c < 0 ? -1 : nc++;
    std::vector<Eigen::Triplet<double>> t;
    t.reserve(A.nonZeros());
    for (int k = 0; k < A.outerSize(); ++k)
        for (ChSparseMatrix::InnerIterator it(A, k); it; ++it)
            if (rmap[it.row()] >= 0 && cmap[it.col()] >= 0)
                t.emplace_back(rmap[it.row()], cmap[it.col()], it.value());
    ChSparseMatrix B(nr, nc);
    B.setFromTriplets(t.begin(), t.end());
    B.makeCompressed();
    return B;
}

}  // namespace omp

class OmpDirectCore {
  public:
    explicit OmpDirectCore(std::string* note = nullptr) : m_note(note) {}
    void SetThreads(int threads) { m_threads = std::max(1, threads); }

    // A = [H Cqᵀ; Cq −E] with its nvar variables first (nvar < 0: the constraint rows are the trailing rows
    // with a zero diagonal)
    bool Factorize(const ChSparseMatrix& A, int nvar, bool analyze) {
        (void)analyze;
        const long n = (long)A.rows(), nnz = (long)A.nonZeros();
        if (n == 0) {
            m_nvar = nvar;
            m_path = Path::Empty;
            m_refused = false;
            m_null.resize(0);
            m_last_raw_vals.clear();
            return true;
        }
        // Bit-exact matrix reuse for linear time-invariant systems (e.g. constant-dt Tet4_P scalar PDEs,
        // constant-matrix linear FEA, or unchanged ADMM KKT blocks): when CSR structure and raw values are
        // byte-identical to the last Path::Fast factorization, keep the equilibrated factors untouched.
        if (m_path == Path::Fast && m_fast != nullptr && !m_refused && m_nvar == nvar &&
            n == m_pattern_n && nnz == m_pattern_nnz && m_sym_pattern_valid &&
            A.isCompressed() && m_scaled.isCompressed() &&
            m_scaled.rows() == A.rows() && m_scaled.cols() == A.cols() && m_scaled.nonZeros() == A.nonZeros() &&
            (size_t)nnz == m_last_raw_vals.size() &&
            std::memcmp(m_scaled.outerIndexPtr(), A.outerIndexPtr(), static_cast<size_t>(n + 1) * sizeof(int)) == 0 &&
            (nnz == 0 ||
             (std::memcmp(m_scaled.innerIndexPtr(), A.innerIndexPtr(), static_cast<size_t>(nnz) * sizeof(int)) == 0 &&
              std::memcmp(m_last_raw_vals.data(), A.valuePtr(), static_cast<size_t>(nnz) * sizeof(double)) == 0))) {
            return true;
        }
        // Reject non-finite matrix entries before equilibrating or mutating cached scaling/solver state
        // (e.g. during a diverging modified-Newton trial iteration that will be rolled back).
        for (int i = 0; i < A.outerSize(); ++i) {
            for (ChSparseMatrix::InnerIterator it(A, i); it; ++it) {
                if (!std::isfinite(it.value()))
                    return false;
            }
        }
        const bool had_pattern = (n == m_pattern_n && nnz == m_pattern_nnz && m_sym_pattern_valid);
        if (n != m_pattern_n || nnz != m_pattern_nnz) {
            m_prescale = false;
            m_have_equil = false;
            m_sym_pattern_valid = false;
            m_have_good_solve = false;
        }
        const bool same_pattern = Equilibrate(A, m_prescale);
        m_nvar = nvar;
        m_path = Path::None;
        m_refused = false;
        m_null.resize(0);
        m_last_raw_vals.clear();
        if (!m_rscale.allFinite() || !m_cscale.allFinite() || !std::isfinite(m_norm)) {
            m_have_equil = false;
            return false;
        }
        auto save_raw = [&]() {
            if (A.isCompressed() && nnz > 0)
                m_last_raw_vals.assign(A.valuePtr(), A.valuePtr() + nnz);
        };
        // Even when the caller passes analyze=true (e.g. ChSolverADMM::SetupCurrent()), reuse the symbolic
        // factorization whenever the compressed CSR pattern (outer & inner indices) is byte-identical.
        // Allow up to 2 retries out of m_qr_only so transient step-0 zero-stiffness singularities recover to
        // fast factorization on step 1 without wasting work on permanently singular matrices.
        const bool pattern_changed = !had_pattern || !same_pattern;
        const bool retry_from_qr = m_qr_only && m_n_qr <= 2;
        const bool changed = pattern_changed || retry_from_qr;
        if (changed) {
            m_qr_only = false;
            if (pattern_changed)
                m_qr_analyzed = false;
            m_free = false;
            m_have_good_solve = false;
            m_drop.clear();
            m_pattern_n = n;
            m_pattern_nnz = nnz;
        }
        m_changed = changed;
        if (m_qr_only)
            return FactorizeQR();
        m_symmetric = Symmetric();
        // redundant constraint rows: looked for at every new sparsity pattern (cheap), and kept for the
        // following factorizations of the same pattern while they stay redundant
        m_drop_reused = !changed && !m_drop.empty();
        if (changed)
            FindRedundant(nvar);
        if (!m_drop.empty() ? TryFast(true) : TryFast(false)) {
            save_raw();
            return true;
        }
        // singular: redundant rows that appeared since (or are no longer the right ones)
        if (m_drop_reused || m_drop.empty()) {
            std::vector<int> old = m_drop;
            m_drop_reused = false;
            if (FindRedundant(nvar) && m_drop != old && TryFast(true)) {
                save_raw();
                return true;
            }
        }
        // the Ruiz balance from A can leave a well-posed saddle point nearly singular (see Equilibrate): retry once
        // with the other starting scaling, which is then kept for the following factorizations of this pattern
        {
            m_prescale = !m_prescale;
            m_have_equil = false;
            m_have_good_solve = false;
            Equilibrate(A, m_prescale);
            if (!m_rscale.allFinite() || !m_cscale.allFinite() || !std::isfinite(m_norm)) {
                m_prescale = false;
                m_have_equil = false;
                m_path = Path::None;
                return false;
            }
            m_symmetric = Symmetric();
            m_changed = true;
            m_drop_reused = false;
            FindRedundant(nvar);
            if (!m_drop.empty() ? TryFast(true) : TryFast(false)) {
                save_raw();
                return true;
            }
            m_prescale = false;
            m_have_equil = false;
        }
        m_drop.clear();
        char buf[200];
        if (m_fast_failed)
            std::snprintf(buf, sizeof buf, "the matrix is singular (the %s factorization failed)", m_fast_name.c_str());
        else
            std::snprintf(buf, sizeof buf, "the matrix is singular (condition estimate %.1e after equilibration)", m_cond);
        std::string why = buf;
        why += m_redundant ? ", also without its redundant constraints: motions the constraints and supports leave free"
                           : ": motions the constraints and supports leave free";
        m_free = true;
        m_warn = true;
        if (n > kQRLimit) {
            // Eigen's sparse QR would run for minutes to hours at this size
            m_refused = true;
            char lim[160];
            std::snprintf(lim, sizeof lim, "; not solved: sparse QR of %ld unknowns would take too long (limit %ld)", n,
                          kQRLimit);
            m_reason = why + lim;
            m_path = Path::None;
            m_report_dirty = true;
            FlushReport();
            return false;
        }
        UseQR(why);
        return FactorizeQR();
    }

    bool Solve(const ChVectorDynamic<double>& rhs, ChVectorDynamic<double>& sol) {
        if (m_path == Path::Empty) {
            sol.resize(0);
            return true;
        }
        // no factorization (it failed or was refused): there is nothing to solve with
        if (m_path == Path::None)
            return false;
        if (!rhs.allFinite())
            return false;
        if (rhs.size() != m_rscale.size() || rhs.size() != m_cscale.size() ||
            rhs.size() != m_scaled.rows() || rhs.size() != m_scaled.cols())
            return false;
        m_buf_b.noalias() = m_rscale.cwiseProduct(rhs);
        if (!m_buf_b.allFinite())
            return false;
        if (m_path == Path::Fast) {
            if (!m_fast)
                return false;
            const bool red = !m_drop.empty();
            double eta = std::numeric_limits<double>::infinity(), eta_kept = eta;
            m_buf_bf = m_buf_b;
            if (red)
                for (int i : m_drop)
                    m_buf_bf(i) = 0;
            if (m_fast->Solve(m_buf_bf, m_buf_y) && m_buf_y.allFinite()) {
                const double bn = m_buf_b.lpNorm<Eigen::Infinity>();
                for (int it = 0;; it++) {
                    m_buf_r.noalias() = m_buf_b - m_scaled * m_buf_y;
                    const double den = m_norm * m_buf_y.lpNorm<Eigen::Infinity>() + bn;
                    double e = den > 0 ? m_buf_r.lpNorm<Eigen::Infinity>() / den : 0.0;
                    if (red)
                        for (int i : m_drop)
                            m_buf_r(i) = 0;  // the left-out rows do not take part in the refinement
                    double ek = den > 0 ? m_buf_r.lpNorm<Eigen::Infinity>() / den : 0.0;
                    if (!(ek < eta_kept))
                        break;  // no further progress (keeps the previous iterate)
                    eta_kept = ek;
                    eta = e;
                    m_buf_best = m_buf_y;
                    if (ek < 1e-14 || (it >= 1 && ek < 1e-11) || it == 3 ||
                        !m_fast->Solve(m_buf_r, m_buf_dy) || !m_buf_dy.allFinite())
                        break;
                    m_buf_y += m_buf_dy;
                }
            }
            m_last_eta = eta;
            if (eta <= kBackwardError) {
                m_have_good_solve = true;
                sol.noalias() = m_cscale.cwiseProduct(m_buf_best);
                return true;
            }
            m_have_good_solve = false;
            // left-out rows from an earlier factorization that are no longer redundant: look again
            if (red && eta_kept <= kBackwardError && m_drop_reused) {
                std::vector<int> old = m_drop;
                m_drop_reused = false;
                if (FindRedundant(m_nvar) && m_drop != old && TryFast(true))
                    return Solve(rhs, sol);
            }
            char buf[200];
            m_warn |= red && eta_kept <= kBackwardError;
            if (red && eta_kept <= kBackwardError)
                std::snprintf(buf, sizeof buf,
                              "redundant constraints contradict each other (residual %.1e of the left-out rows after "
                              "equilibration): least-squares solution",
                              eta);
            else
                std::snprintf(buf, sizeof buf, "the %s solution had a backward error of %.1e", m_fast_name.c_str(), eta);
            if (red) {
                m_n_reduced--;  // not used after all
                m_max_drop = m_n_reduced > 0 ? m_max_drop : 0;
            } else
                m_n_fast--;
            UseQR(buf);
            m_drop.clear();
            if (!FactorizeQR())
                return false;
        }
        if (!m_qr_analyzed || m_qr.info() != Eigen::Success ||
            m_qr.rows() != m_buf_b.size() || m_qr.cols() != m_cscale.size())
            return false;
        m_buf_y = m_qr.solve(m_buf_b);
        if (m_qr.info() != Eigen::Success || m_buf_y.size() != m_cscale.size() || !m_buf_y.allFinite())
            return false;
        sol.noalias() = m_cscale.cwiseProduct(m_buf_y);
        return sol.allFinite();
    }

    std::string QRError() const { return m_qr.lastErrorMessage(); }
    bool HasValidFastFactor() const { return m_path == Path::Fast && m_fast != nullptr && !m_refused; }
    bool HasValidFactor() const {
        return m_path == Path::Empty || (m_path == Path::Fast && m_fast != nullptr && !m_refused) ||
               (m_path == Path::QR && m_qr_analyzed && !m_refused);
    }
    // Resets cached equilibration scaling, sparsity pattern, raw-value cache, and factorization engines
    // so a restored checkpoint (`omp_state_restore`) or static solve starts bit-identically to step 0.
    void ResetState() {
        m_path = Path::None;
        m_fast = nullptr;
        m_nvar = -1;
        m_rscale.resize(0);
        m_cscale.resize(0);
        m_scaled.resize(0, 0);
        m_reduced.resize(0, 0);
        m_last_raw_vals.clear();
        m_sym_partner.clear();
        m_sym_cursor.clear();
        m_sym_pattern_valid = false;
        m_is_sym_cached = false;
        m_have_equil = false;
        m_have_good_solve = false;
        m_last_reduced = false;
        m_norm = 0;
        m_cond = 0;
        m_last_eta = 0;
        m_symmetric = false;
        m_qr_only = false;
        m_qr_analyzed = false;
        m_changed = true;
        m_fast_failed = false;
        m_redundant = false;
        m_drop_reused = false;
        m_free = false;
        m_refused = false;
        m_prescale = false;
        m_null.resize(0);
        m_pattern_n = -1;
        m_pattern_nnz = -1;
        m_drop.clear();
        m_engine_drop.clear();
        for (int sy = 0; sy < 2; sy++) {
            for (int rd = 0; rd < 2; rd++) {
                m_engines[sy][rd].reset();
                m_engine_n[sy][rd] = -1;
                m_engine_nnz[sy][rd] = -1;
            }
        }
    }
    // the last factorization found motions the matrix does not resist (free motions)
    bool FreeMotion() const { return m_free; }
    // ... and was not solved: too large for sparse QR
    bool Refused() const { return m_refused; }
    // one such motion in the unknowns of the system (empty when the factorization gave none)
    ChVectorDynamic<double> FreeMotionVector() const {
        if (m_null.size() != m_cscale.size())
            return ChVectorDynamic<double>();
        return m_cscale.cwiseProduct(m_null);
    }
    // Lazily formats the solver note string into *m_note only when queried (omp_solver_note / CheckFreeMotion).
    void FlushReport() const {
        if (!m_report_dirty || !m_note)
            return;
        Report();
        m_report_dirty = false;
    }

  private:
    enum class Path { None, Empty, Fast, QR };
    static constexpr double kSingular = 1e10;
    static constexpr double kBackwardError = 1e-10;
    // largest singular system (free motions) given to sparse QR: about 1–10 s
    static constexpr long kQRLimit = 6000;

    Path m_path = Path::None;
    Eigen::SparseMatrix<double, Eigen::ColMajor, int> m_qr_csc;
    Eigen::SparseQR<Eigen::SparseMatrix<double, Eigen::ColMajor, int>, Eigen::COLAMDOrdering<int>> m_qr;
    std::unique_ptr<OmpSparseFactor> m_engines[2][2];  // [symmetric][reduced]
    std::string m_engine_name[2][2];
    long m_engine_n[2][2] = {{-1, -1}, {-1, -1}}, m_engine_nnz[2][2] = {{-1, -1}, {-1, -1}};
    std::vector<int> m_engine_drop;  // the rows left out at the last analysis of the reduced engines
    int m_nvar = -1;
    OmpSparseFactor* m_fast = nullptr;
    ChVectorDynamic<double> m_rscale, m_cscale;  // row and column equilibration factors
    ChVectorDynamic<double> m_fr, m_fc, m_cmax;  // reusable Ruiz equilibration work vectors
    ChVectorDynamic<double> m_buf_b, m_buf_bf, m_buf_y, m_buf_dy, m_buf_r, m_buf_best;  // reusable Solve() scratch
    SmallDirectFactor m_small_fast;  // O(n) diagonal / dense LU fast path for small systems
    ChSparseMatrix m_scaled, m_reduced;
    std::vector<double> m_last_raw_vals;  // raw CSR values of the last successful Path::Fast matrix
    std::vector<int> m_sym_partner;  // per-nonzero transpose index in m_scaled (-1 if absent), cached per pattern
    std::vector<int> m_sym_cursor;   // reusable work buffer for BuildSymPartner
    bool m_sym_pattern_valid = false, m_is_sym_cached = false;
    bool m_have_equil = false, m_have_good_solve = false, m_last_reduced = false;
    mutable bool m_report_dirty = false;
    double m_norm = 0, m_cond = 0, m_last_eta = 0;
    bool m_symmetric = false, m_qr_only = false, m_qr_analyzed = false, m_changed = true;
    bool m_fast_failed = false, m_redundant = false, m_drop_reused = false;
    bool m_free = false, m_refused = false, m_warn = false;
    bool m_prescale = false;  // the equilibration of this sparsity pattern starts from the saddle-point prescaling
    ChVectorDynamic<double> m_null;  // scaled free motion found by the singularity test
    long m_pattern_n = -1, m_pattern_nnz = -1;
    std::vector<int> m_drop;  // left-out (redundant) constraint rows, ascending
    long m_n_constraints = 0;
    std::string* m_note;
    int m_threads = 1;
    std::string m_fast_name, m_reason;
    long m_n_fast = 0, m_n_reduced = 0, m_n_qr = 0, m_max_drop = 0;
    double m_max_cond = 0;

    // Ruiz equilibration: m_scaled = R·A·C with the row and column maxima of m_scaled within [0.5, 1]
    // (R = C for a symmetric A: its row and column maxima are the same numbers)
    // prescale: start from the symmetric saddle-point scaling D·A·D instead of A. Unknowns with a diagonal entry get
    // d_i = 1/√|a_ii|; the others (rigid constraint rows, and unknowns without stiffness or mass, such as a body in a
    // static solve) get, in two rounds, the factor that brings their largest entry towards already scaled unknowns
    // to 1. From A itself, Ruiz stops at a balance where many rigid constraints sharing a few unknowns (one link per
    // node of a face to the same body, RBE2) keep their node entries at ~1/√k against 1 for the shared body: the rows
    // look nearly dependent (steel solid: condition ~1e11 instead of ~1e8).
    bool Equilibrate(const ChSparseMatrix& A, bool prescale = false) {
        const int n = (int)A.rows();
        const int nnz = (int)A.nonZeros();
        const bool same_pattern =
            A.isCompressed() && m_scaled.isCompressed() && m_scaled.rows() == A.rows() && m_scaled.cols() == A.cols() &&
            m_scaled.nonZeros() == A.nonZeros() &&
            std::memcmp(m_scaled.outerIndexPtr(), A.outerIndexPtr(), static_cast<size_t>(n + 1) * sizeof(int)) == 0 &&
            (nnz == 0 ||
             std::memcmp(m_scaled.innerIndexPtr(), A.innerIndexPtr(), static_cast<size_t>(nnz) * sizeof(int)) == 0);
        if (same_pattern) {
            if (nnz > 0)
                std::memcpy(m_scaled.valuePtr(), A.valuePtr(), static_cast<size_t>(nnz) * sizeof(double));
        } else {
            m_scaled = A;
            m_scaled.makeCompressed();
            m_sym_pattern_valid = false;
            m_have_equil = false;
        }
        bool warm = false;
        if (!prescale && m_have_equil && m_rscale.size() == n && m_cscale.size() == n && n > 0) {
            const double rmin = m_rscale.minCoeff(), rmax = m_rscale.maxCoeff();
            const double cmin = m_cscale.minCoeff(), cmax_v = m_cscale.maxCoeff();
            if (std::isfinite(rmin) && std::isfinite(rmax) && std::isfinite(cmin) && std::isfinite(cmax_v) &&
                rmin > 1e-150 && cmin > 1e-150 && rmax < 1e150 && cmax_v < 1e150) {
                warm = true;
                for (int i = 0; i < n; i++)
                    for (ChSparseMatrix::InnerIterator it(m_scaled, i); it; ++it)
                        it.valueRef() *= m_rscale(i) * m_cscale(it.col());
            }
        }
        if (!warm) {
            m_rscale.setOnes(n);
            m_cscale.setOnes(n);
        }
        if (prescale) {
            ChVectorDynamic<double> d = ChVectorDynamic<double>::Zero(n);
            for (int i = 0; i < n; i++) {
                const double a = std::abs(m_scaled.coeff(i, i));
                if (a > 0)
                    d(i) = 1.0 / std::sqrt(a);
            }
            for (int round = 0; round < 2; round++) {
                ChVectorDynamic<double> next = d;
                for (int i = 0; i < n; i++) {
                    if (d(i) > 0)
                        continue;
                    double m = 0;
                    for (ChSparseMatrix::InnerIterator it(m_scaled, i); it; ++it)
                        if (d(it.col()) > 0)
                            m = std::max(m, std::abs(it.value()) * d(it.col()));
                    if (m > 0)
                        next(i) = 1.0 / m;
                }
                d = next;
            }
            for (int i = 0; i < n; i++)
                if (!(d(i) > 0))
                    d(i) = 1.0;
            for (int i = 0; i < n; i++)
                for (ChSparseMatrix::InnerIterator it(m_scaled, i); it; ++it)
                    it.valueRef() *= d(i) * d(it.col());
            m_rscale = d;
            m_cscale = d;
        }
        if (m_fr.size() != n) {
            m_fr.resize(n);
            m_fc.resize(n);
            m_cmax.resize(n);
        }
        for (int pass = 0; pass < 30; pass++) {
            double worst = 0;
            m_cmax.setZero();
            for (int i = 0; i < n; i++) {
                double r = 0;
                for (ChSparseMatrix::InnerIterator it(m_scaled, i); it; ++it) {
                    const double a = std::abs(it.value());
                    r = std::max(r, a);
                    m_cmax(it.col()) = std::max(m_cmax(it.col()), a);
                }
                m_fr(i) = r > 0 ? 1.0 / std::sqrt(r) : 1.0;
                if (r > 0)
                    worst = std::max(worst, std::abs(std::log(r)));
            }
            for (int j = 0; j < n; j++) {
                m_fc(j) = m_cmax(j) > 0 ? 1.0 / std::sqrt(m_cmax(j)) : 1.0;
                if (m_cmax(j) > 0)
                    worst = std::max(worst, std::abs(std::log(m_cmax(j))));
            }
            if ((warm || pass > 0) && worst < std::log(2.0))
                break;
            for (int i = 0; i < n; i++)
                for (ChSparseMatrix::InnerIterator it(m_scaled, i); it; ++it)
                    it.valueRef() *= m_fr(i) * m_fc(it.col());
            m_rscale.array() *= m_fr.array();
            m_cscale.array() *= m_fc.array();
        }
        m_have_equil = !prescale && n > 0 && m_rscale.allFinite() && m_cscale.allFinite();
        m_norm = Norm(m_scaled);
        return same_pattern;
    }

    static double Norm(const ChSparseMatrix& M) {
        double nm = 0;
        for (int i = 0; i < M.outerSize(); i++) {
            double r = 0;
            for (ChSparseMatrix::InnerIterator it(M, i); it; ++it)
                r += std::abs(it.value());
            nm = std::max(nm, r);
        }
        return nm;
    }

    // Builds an O(nnz) transpose-partner lookup map for the current compressed RowMajor sparsity pattern of m_scaled
    // (zero sparse-matrix allocations). For each nonzero k at (i, j), m_sym_partner[k] is the index of (j, i) or -1.
    void BuildSymPartner() {
        const int n = (int)m_scaled.rows();
        const int nnz = (int)m_scaled.nonZeros();
        const int* outer = m_scaled.outerIndexPtr();
        const int* inner = m_scaled.innerIndexPtr();
        m_sym_partner.assign((size_t)nnz, -1);
        m_sym_cursor.assign(outer, outer + n);
        for (int i = 0; i < n; ++i) {
            int prev_j = -1;
            for (int k = outer[i]; k < outer[i + 1]; ++k) {
                const int j = inner[k];
                if (j == i) {
                    m_sym_partner[k] = k;
                    prev_j = j;
                    continue;
                }
                if (j >= 0 && j < n) {
                    int& c = m_sym_cursor[j];
                    if (j > prev_j) {
                        while (c < outer[j + 1] && inner[c] < i)
                            ++c;
                        if (c < outer[j + 1] && inner[c] == i) {
                            m_sym_partner[k] = c++;
                        } else {
                            m_sym_partner[k] = -1;
                        }
                    } else {
                        // Fallback if inner indices in row i are not strictly sorted
                        int found = -1;
                        for (int p = outer[j]; p < outer[j + 1]; ++p) {
                            if (inner[p] == i) {
                                found = p;
                                break;
                            }
                        }
                        m_sym_partner[k] = found;
                    }
                }
                prev_j = j;
            }
        }
        m_sym_pattern_valid = true;
    }

    // O(nnz) zero-allocation symmetry check using the pattern-cached transpose map (early exit on asymmetry).
    bool Symmetric() {
        const int nnz = (int)m_scaled.nonZeros();
        if (!m_sym_pattern_valid || (int)m_sym_partner.size() != nnz)
            BuildSymPartner();
        const double* vals = m_scaled.valuePtr();
        for (int k = 0; k < nnz; ++k) {
            const int p = m_sym_partner[k];
            if (p >= 0) {
                if (p > k && std::abs(vals[k] - vals[p]) > 1e-10) {
                    m_is_sym_cached = false;
                    return false;
                }
            } else if (std::abs(vals[k]) > 1e-10) {
                m_is_sym_cached = false;
                return false;
            }
        }
        m_is_sym_cached = true;
        return true;
    }

    std::unique_ptr<OmpSparseFactor> NewEngine(bool symmetric, std::string& name) {
#if defined(OMP_HAVE_PARDISOMKL)
        (void)symmetric;
        name = "Intel oneMKL Pardiso LU";
        return std::unique_ptr<OmpSparseFactor>(new PardisoFactor(m_threads));
#elif defined(__APPLE__)
        name = symmetric ? "Apple Accelerate LDLᵀ" : AccelerateHasLU() ? "Apple Accelerate LU" : "Apple Accelerate QR";
        return MakeAccelerateFactor(symmetric ? 1 : 2);
#else
        (void)symmetric;
        name = "Eigen SparseLU";
        return std::unique_ptr<OmpSparseFactor>(new EigenLUFactor());
#endif
    }

    // m_scaled without the rows and columns m_drop (identity there)
    void BuildReduced() {
        const int n = (int)m_scaled.rows();
        std::vector<char> drop(n, 0);
        for (int i : m_drop)
            drop[i] = 1;
        m_reduced.resize(n, n);
        Eigen::VectorXi cnt(n);
        for (int i = 0; i < n; i++) {
            if (drop[i]) {
                cnt(i) = 1;
                continue;
            }
            int c = 0;
            for (ChSparseMatrix::InnerIterator it(m_scaled, i); it; ++it)
                c += !drop[it.col()];
            cnt(i) = c;
        }
        m_reduced.reserve(cnt);
        for (int i = 0; i < n; i++) {
            if (drop[i]) {
                m_reduced.insert(i, i) = 1.0;
                continue;
            }
            for (ChSparseMatrix::InnerIterator it(m_scaled, i); it; ++it)
                if (!drop[it.col()])
                    m_reduced.insert(i, it.col()) = it.value();
        }
        m_reduced.makeCompressed();
    }

    bool FastSolve(const ChVectorDynamic<double>& b, ChVectorDynamic<double>& x) {
        return m_fast->Solve(b, x) && x.size() == b.size() && x.allFinite();
    }

    // lower bound of ‖M⁻¹‖∞ (inverse iteration from a fixed pseudo-random vector)
    double InverseNorm(double norm) {
        const int n = (int)m_scaled.rows();
        ChVectorDynamic<double> x(n), z;
        for (int i = 0; i < n; i++)
            x(i) = ((i * 7919) % 13 < 6 ? -1.0 : 1.0) * (1.0 + ((i * 104729) % 17) / 170.0);
        for (int i : m_drop)
            x(i) = 0;
        double g = 0;
        for (int k = 0; k < 2; k++) {
            x /= x.lpNorm<Eigen::Infinity>();
            if (!FastSolve(x, z))
                return std::numeric_limits<double>::infinity();
            g = std::max(g, z.lpNorm<Eigen::Infinity>());
            if (!(g * norm < kSingular)) {
                m_null = z / z.lpNorm<Eigen::Infinity>();  // ≈ a motion the matrix does not resist
                break;
            }
            x = z;
        }
        return g;
    }

    // fast factorization of m_scaled, or (reduced) of m_scaled without the rows m_drop
    bool TryFast(bool reduced) {
        if (reduced)
            BuildReduced();
        const ChSparseMatrix& M = reduced ? m_reduced : m_scaled;
        // O(n) diagonal fast path (nnz == n) and in-place dense partial-pivoted LU fast path (n <= 64):
        // avoids Accelerate/Pardiso/Eigen sparse symbolic overhead; falls back on tiny pivots.
        const bool try_small =
            (M.nonZeros() == M.rows()) || (M.rows() <= SmallDirectFactor::kMaxDenseN);
        bool used_small = false;
        if (try_small && m_small_fast.Factor(M, false)) {
            m_fast = &m_small_fast;
            m_fast_name = m_small_fast.IsDiagonal() ? "Diagonal O(n)" : "Dense LU (n<=64)";
            m_fast_failed = false;
            used_small = true;
            const double norm = reduced ? Norm(M) : m_norm;
            m_cond = norm * InverseNorm(norm);
            if (!(m_cond < kSingular)) {
                used_small = false;
                m_fast = nullptr;
            }
        }
        if (!used_small) {
            auto& e = m_engines[m_symmetric][reduced];
            if (!e)
                e = NewEngine(m_symmetric, m_engine_name[m_symmetric][reduced]);
            long& an = m_engine_n[m_symmetric][reduced];
            long& annz = m_engine_nnz[m_symmetric][reduced];
            bool analyze = m_changed || an != (long)M.rows() || annz != (long)M.nonZeros();
            if (reduced && m_engine_drop != m_drop) {
                analyze = true;
                m_engine_drop = m_drop;
            }
            m_fast_name = m_engine_name[m_symmetric][reduced];
            m_fast = e.get();
            m_fast_failed = false;
            if (!e->Factor(M, analyze)) {
                an = -1;
                m_fast_failed = true;
                m_have_good_solve = false;
                return false;
            }
            an = (long)M.rows();
            annz = (long)M.nonZeros();
            const bool skip_cond = !m_changed && !analyze && m_have_good_solve && m_last_eta <= kBackwardError &&
                                   m_last_reduced == reduced;
            if (!skip_cond) {
                const double norm = reduced ? Norm(M) : m_norm;
                m_cond = norm * InverseNorm(norm);
                if (!(m_cond < kSingular)) {
                    m_have_good_solve = false;
                    return false;
                }
                m_max_cond = std::max(m_max_cond, m_cond);
            }
        } else {
            m_path = Path::Fast;
            m_last_reduced = reduced;
            m_max_cond = std::max(m_max_cond, m_cond);
            if (reduced) {
                m_n_reduced++;
                m_max_drop = std::max(m_max_drop, (long)m_drop.size());
            } else {
                m_n_fast++;
            }
            m_report_dirty = true;
            return true;
        }
        m_last_reduced = reduced;
        m_path = Path::Fast;
        // the other factorizations are not needed now: free their memory
        for (int sy = 0; sy < 2; sy++)
            for (int rd = 0; rd < 2; rd++)
                if (sy != (int)m_symmetric || rd != (int)reduced) {
                    m_engines[sy][rd].reset();
                    m_engine_n[sy][rd] = -1;
                }
        if (reduced) {
            m_n_reduced++;
            m_max_drop = std::max(m_max_drop, (long)m_drop.size());
        } else
            m_n_fast++;
        m_report_dirty = true;
        return true;
    }

    // Redundant constraint rows: the dependent columns of Cqᵀ (rank-revealing sparse QR of the
    // constraint block only, small next to the whole matrix). False when there are none.
    bool FindRedundant(int nvar) {
        m_drop.clear();
        m_redundant = false;
        const int n = (int)m_scaled.rows();
        if (nvar < 0) {
            nvar = 0;
            for (int i = 0; i < n; i++)
                if (m_scaled.coeff(i, i) != 0)
                    nvar = i + 1;
        }
        std::vector<int> rows;
        for (int i = nvar; i < n; i++)
            if (m_scaled.coeff(i, i) == 0)
                rows.push_back(i);  // rigid constraints (soft ones have a compliance on the diagonal)
        m_n_constraints = (long)rows.size();
        if (rows.empty())
            return false;
        // Cqᵀ: one column per constraint row
        std::vector<Eigen::Triplet<double>> t;
        for (int k = 0; k < (int)rows.size(); k++)
            for (ChSparseMatrix::InnerIterator it(m_scaled, rows[k]); it; ++it)
                if (it.col() < nvar)
                    t.emplace_back((int)it.col(), k, it.value());
        Eigen::SparseMatrix<double, Eigen::ColMajor, int> Ct(nvar, (int)rows.size());
        Ct.setFromTriplets(t.begin(), t.end());
        Ct.makeCompressed();
        std::vector<int> dep;
        if (!DependentColumns(Ct, dep))
            return false;
        for (int k : dep)
            m_drop.push_back(rows[k]);
        std::sort(m_drop.begin(), m_drop.end());
        m_redundant = true;
        return true;
    }

    void Report() const {
        if (!m_note)
            return;
        char buf[300];
        std::string s;
        if (m_n_fast + m_n_reduced > 0) {
            std::snprintf(buf, sizeof buf, "%s of the equilibrated system (%ld factorization%s, condition estimate up to %.1e)",
                          m_fast_name.c_str(), m_n_fast + m_n_reduced, m_n_fast + m_n_reduced == 1 ? "" : "s", m_max_cond);
            s = buf;
            if (m_n_reduced > 0) {
                std::snprintf(buf, sizeof buf,
                              "; redundant constraints: up to %ld of %ld constraint rows left out in %ld factorization%s "
                              "(their reactions are carried by the equivalent constraints)",
                              m_max_drop, m_n_constraints, m_n_reduced, m_n_reduced == 1 ? "" : "s");
                s += buf;
            }
        }
        if (m_refused) {
            s += (s.empty() ? "" : "; ") + m_reason;
        } else if (m_n_qr > 0) {
            std::snprintf(buf, sizeof buf, "%ssparse QR for %ld factorization%s, because ", s.empty() ? "" : "; ", m_n_qr,
                          m_n_qr == 1 ? "" : "s");
            s += buf + m_reason;
        }
        // lines starting with "warning" are shown as warnings in the results
        *m_note = (m_warn ? "warning: direct solver: " : "direct solver: ") + s;
    }

    void UseQR(const std::string& reason) {
        m_reason = reason;
        m_qr_only = true;
        m_have_good_solve = false;
        m_last_raw_vals.clear();
        for (auto& row : m_engines)
            for (auto& e : row)
                e.reset();  // not used until the sparsity pattern changes
        for (auto& row : m_engine_n)
            for (auto& v : row)
                v = -1;
    }

    bool FactorizeQR() {
        const Eigen::Index nr = m_scaled.rows();
        const Eigen::Index nc = m_scaled.cols();
        if (nr <= 0 || nr != nc || m_rscale.size() != nr || m_cscale.size() != nc) {
            m_path = Path::None;
            m_qr_analyzed = false;
            return false;
        }
        for (int i = 0; i < m_scaled.outerSize(); ++i) {
            for (ChSparseMatrix::InnerIterator it(m_scaled, i); it; ++it) {
                if (!std::isfinite(it.value())) {
                    m_path = Path::None;
                    m_qr_analyzed = false;
                    return false;
                }
            }
        }
        m_qr_csc = m_scaled;
        m_qr_csc.makeCompressed();
        // Always re-analyze on pattern change or size mismatch; SparseQR is already the rare fallback path.
        if (!m_qr_analyzed || m_qr.rows() != nr || m_qr.cols() != nc)
            m_qr.analyzePattern(m_qr_csc);
        m_qr.factorize(m_qr_csc);
        m_have_good_solve = false;
        m_n_qr++;
        m_report_dirty = true;
        if (m_qr.info() != Eigen::Success || m_qr.rows() != nr || m_qr.cols() != nc) {
            m_path = Path::None;
            m_qr_analyzed = false;
            return false;
        }
        m_qr_analyzed = true;
        m_path = Path::QR;
        return true;
    }
};

// Chrono direct solver on OmpDirectCore (the SparseQR choice)
class OmpSolverSparseQR : public ChDirectSolverLS {
  public:
    explicit OmpSolverSparseQR(std::string* note = nullptr) : m_core(note) {}
    void SetThreads(int threads) { m_core.SetThreads(threads); }
    virtual Type GetType() const override { return Type::SPARSE_QR; }
    const OmpDirectCore* Core() const { return &m_core; }
    void FlushNote() const { m_core.FlushReport(); }
    bool HasValidFastFactor() const { return m_core.HasValidFastFactor(); }
    bool HasValidFactor() const { return m_core.HasValidFactor(); }
    void SyncForStep(bool can_lock_sparsity, bool is_lti_scalar_pde, double h) {
        if (can_lock_sparsity) {
            LockSparsityPattern(true);
        } else {
            LockSparsityPattern(false);
            ForceSparsityPatternUpdate();
            m_lti_reuse = false;
            m_lti_h = 0.0;
        }
        if (can_lock_sparsity && is_lti_scalar_pde && h > 0.0 && m_lti_h > 0.0 &&
            std::abs(h - m_lti_h) <= 1e-12 * m_lti_h && m_core.HasValidFastFactor()) {
            m_lti_reuse = true;
        } else {
            m_lti_reuse = false;
            m_lti_h = (can_lock_sparsity && is_lti_scalar_pde) ? h : 0.0;
        }
    }
    void ResetStepCache() {
        m_nvar = -1;
        m_ncon = -1;
        m_lti_reuse = false;
        m_lti_h = 0.0;
        m_core.ResetState();
        LockSparsityPattern(false);
        ForceSparsityPatternUpdate();
    }
    virtual bool Setup(ChSystemDescriptor& sysd, bool analyze) override {
        const int nv = (int)sysd.CountActiveVariables();
        const int nc = (int)sysd.CountActiveConstraints();
        if (m_lti_reuse && nv == m_nvar && nc == m_ncon && m_core.HasValidFastFactor())
            return true;
        if (nv != m_nvar || nc != m_ncon) {
            ForceSparsityPatternUpdate();
            analyze = true;
            m_lti_reuse = false;
        }
        m_nvar = nv;
        m_ncon = nc;
        return ChDirectSolverLS::Setup(sysd, analyze);
    }

  private:
    OmpDirectCore m_core;
    int m_nvar = -1;  // unknown when the matrix is set directly (SetupCurrent)
    int m_ncon = -1;
    bool m_lti_reuse = false;
    double m_lti_h = 0.0;

    virtual bool FactorizeMatrix(bool analyze) override { return m_core.Factorize(m_mat, m_nvar, analyze); }
    virtual bool SolveSystem() override { return m_core.Solve(m_rhs, m_sol); }
    virtual void PrintErrorMessage() override {
        std::cerr << "SparseQR (equilibrated) failed: " << m_core.QRError() << std::endl;
    }
};

#if defined(OMP_HAVE_PARDISOMKL) || defined(__APPLE__)
// Hybrid SparseLU when Intel oneMKL Pardiso or Apple Accelerate is available:
// - Large non-diagonal systems (n >= 1200 and nnz > 2*n): route through OmpDirectCore (supernodal
//   LDL^T for symmetric systems, LU for unsymmetric systems, Pardiso where built) for 3-18x speedups
//   on shells, solid FEA, and implicit peridynamics.
// - Small (n < 1200) or nearly-diagonal (nnz <= 2*n, e.g. explicit peridynamics) systems: use direct
//   Eigen::SparseLU directly without Ruiz equilibration / InverseNorm / thread-pool dispatch overhead,
//   falling back to OmpDirectCore automatically on singular matrices.
class OmpSolverSparseLU : public ChDirectSolverLS {
  public:
    explicit OmpSolverSparseLU(std::string* note = nullptr) : m_core(note) {}
    void SetThreads(int threads) { m_core.SetThreads(threads); }
    virtual Type GetType() const override { return Type::SPARSE_LU; }
    const OmpDirectCore* Core() const { return m_use_core ? &m_core : nullptr; }
    void FlushNote() const {
        if (m_core_used)
            m_core.FlushReport();
    }
    bool HasValidFastFactor() const {
        return m_use_core ? m_core.HasValidFastFactor() : (m_lu_analyzed && !m_empty);
    }
    bool HasValidFactor() const {
        return m_empty || (m_use_core ? m_core.HasValidFactor() : m_lu_analyzed);
    }
    void SyncForStep(bool can_lock_sparsity, bool is_lti_scalar_pde, double h) {
        if (can_lock_sparsity) {
            LockSparsityPattern(true);
        } else {
            LockSparsityPattern(false);
            ForceSparsityPatternUpdate();
            m_lti_reuse = false;
            m_lti_h = 0.0;
        }
        if (can_lock_sparsity && is_lti_scalar_pde && h > 0.0 && m_lti_h > 0.0 &&
            std::abs(h - m_lti_h) <= 1e-12 * m_lti_h && HasValidFastFactor()) {
            m_lti_reuse = true;
        } else {
            m_lti_reuse = false;
            m_lti_h = (can_lock_sparsity && is_lti_scalar_pde) ? h : 0.0;
        }
    }
    void ResetStepCache() {
        m_nvar = -1;
        m_ncon = -1;
        m_lti_reuse = false;
        m_lti_h = 0.0;
        m_use_core = false;
        m_lu_analyzed = false;
        m_empty = false;
        m_lu_pattern_n = -1;
        m_lu_pattern_nnz = -1;
        m_lu_outer.clear();
        m_lu_inner.clear();
        m_core.ResetState();
        LockSparsityPattern(false);
        ForceSparsityPatternUpdate();
    }
    virtual bool Setup(ChSystemDescriptor& sysd, bool analyze) override {
        const int nv = (int)sysd.CountActiveVariables();
        const int nc = (int)sysd.CountActiveConstraints();
        if (m_lti_reuse && nv == m_nvar && nc == m_ncon && HasValidFastFactor())
            return true;
        if (nv != m_nvar || nc != m_ncon) {
            ForceSparsityPatternUpdate();
            analyze = true;
            m_lti_reuse = false;
        }
        m_nvar = nv;
        m_ncon = nc;
        return ChDirectSolverLS::Setup(sysd, analyze);
    }

  private:
    OmpDirectCore m_core;
    Eigen::SparseMatrix<double, Eigen::ColMajor, int> m_csc;
    Eigen::SparseLU<Eigen::SparseMatrix<double, Eigen::ColMajor, int>, Eigen::COLAMDOrdering<int>> m_lu;
    std::vector<int> m_lu_outer, m_lu_inner;
    int m_lu_pattern_n = -1, m_lu_pattern_nnz = -1;
    int m_nvar = -1;
    int m_ncon = -1;
    bool m_lti_reuse = false;
    bool m_use_core = false;
    bool m_core_used = false;
    bool m_lu_analyzed = false;
    bool m_empty = false;
    double m_lti_h = 0.0;

    virtual bool FactorizeMatrix(bool analyze) override {
        const int n = (int)m_mat.rows();
        const int nnz = (int)m_mat.nonZeros();
        m_empty = (n == 0);
        if (m_empty) {
            m_use_core = false;
            return true;
        }
        const bool want_core = (n >= 1200 && nnz > 2 * n);
        if (!want_core) {
            for (int i = 0; i < m_mat.outerSize(); ++i) {
                for (ChSparseMatrix::InnerIterator it(m_mat, i); it; ++it) {
                    if (!std::isfinite(it.value())) {
                        m_use_core = false;
                        m_lu_analyzed = false;
                        return false;
                    }
                }
            }
            m_csc = m_mat;
            m_csc.makeCompressed();
            const bool same_pat =
                m_lu_analyzed && n == m_lu_pattern_n && (int)m_csc.nonZeros() == m_lu_pattern_nnz &&
                m_lu_outer.size() == (size_t)(n + 1) &&
                std::memcmp(m_lu_outer.data(), m_csc.outerIndexPtr(), (size_t)(n + 1) * sizeof(int)) == 0 &&
                (m_lu_inner.empty() ||
                 std::memcmp(m_lu_inner.data(), m_csc.innerIndexPtr(), m_lu_inner.size() * sizeof(int)) == 0);
            if (analyze && !same_pat) {
                m_lu.analyzePattern(m_csc);
                m_lu_analyzed = true;
                m_lu_pattern_n = n;
                m_lu_pattern_nnz = (int)m_csc.nonZeros();
                m_lu_outer.assign(m_csc.outerIndexPtr(), m_csc.outerIndexPtr() + n + 1);
                m_lu_inner.assign(m_csc.innerIndexPtr(), m_csc.innerIndexPtr() + m_lu_pattern_nnz);
            } else if (!m_lu_analyzed || !same_pat) {
                m_lu.analyzePattern(m_csc);
                m_lu_analyzed = true;
                m_lu_pattern_n = n;
                m_lu_pattern_nnz = (int)m_csc.nonZeros();
                m_lu_outer.assign(m_csc.outerIndexPtr(), m_csc.outerIndexPtr() + n + 1);
                m_lu_inner.assign(m_csc.innerIndexPtr(), m_csc.innerIndexPtr() + m_lu_pattern_nnz);
            }
            m_lu.factorize(m_csc);
            if (m_lu.info() == Eigen::Success) {
                m_use_core = false;
                return true;
            }
        }
        m_use_core = true;
        m_core_used = true;
        return m_core.Factorize(m_mat, m_nvar, analyze);
    }
    virtual bool SolveSystem() override {
        if (m_empty)
            return true;
        if (!m_use_core) {
            if (!m_lu_analyzed || m_lu.info() != Eigen::Success ||
                m_lu.rows() != m_rhs.size() || m_lu.cols() != m_rhs.size() || !m_rhs.allFinite())
                return false;
            m_sol = m_lu.solve(m_rhs);
            return m_lu.info() == Eigen::Success && m_sol.size() == m_rhs.size() && m_sol.allFinite();
        }
        return m_core.Solve(m_rhs, m_sol);
    }
    virtual void PrintErrorMessage() override {
        if (m_use_core)
            std::cerr << "SparseLU (OmpDirectCore) failed: " << m_core.QRError() << std::endl;
        else
            std::cerr << "SparseLU (Eigen) failed: " << m_lu.lastErrorMessage() << std::endl;
    }
};
#else
// Fallback SparseLU when neither Intel oneMKL Pardiso nor Apple Accelerate is compiled in:
// Eigen's sparse LU of the unscaled matrix, falling back to OmpDirectCore on singular matrices.
class OmpSolverSparseLU : public ChDirectSolverLS {
  public:
    explicit OmpSolverSparseLU(std::string* note = nullptr) : m_note(note) {}
    void SetThreads(int threads) {
        m_threads = std::max(1, threads);
        if (m_core)
            m_core->SetThreads(m_threads);
    }
    virtual Type GetType() const override { return Type::SPARSE_LU; }
    // the robust solver used for the systems SparseLU could not factorize (null before the first)
    const OmpDirectCore* Core() const { return m_use_core ? m_core.get() : nullptr; }
    bool HasValidFactor() const {
        return m_empty || (m_use_core ? (m_core && m_core->HasValidFactor()) : m_analyzed);
    }
    void FlushNote() const {
        if (!m_note_dirty || !m_note || m_failed <= 0)
            return;
        if (m_core)
            m_core->FlushReport();
        char buf[320];
        std::snprintf(buf, sizeof buf,
                      "direct solver: SparseLU could not factorize %ld of %ld system matrices (singular: redundant "
                      "constraints, or a body, shaft or node that nothing holds or gives inertia); those were solved "
                      "by the SparseQR choice (",
                      m_failed, m_n);
        std::string d = m_core_note.rfind("direct solver: ", 0) == 0 ? m_core_note.substr(15) : m_core_note;
        *m_note = buf + d + ")";
        m_note_dirty = false;
    }
    void SyncForStep(bool can_lock_sparsity, bool is_lti_scalar_pde, double h) {
        if (can_lock_sparsity) {
            LockSparsityPattern(true);
        } else {
            LockSparsityPattern(false);
            ForceSparsityPatternUpdate();
            m_lti_reuse = false;
            m_lti_h = 0.0;
        }
        if (can_lock_sparsity && is_lti_scalar_pde && h > 0.0 && m_lti_h > 0.0 &&
            std::abs(h - m_lti_h) <= 1e-12 * m_lti_h && m_analyzed && !m_use_core && !m_empty) {
            m_lti_reuse = true;
        } else {
            m_lti_reuse = false;
            m_lti_h = (can_lock_sparsity && is_lti_scalar_pde) ? h : 0.0;
        }
    }
    void ResetStepCache() {
        m_nvar = -1;
        m_ncon = -1;
        m_lti_reuse = false;
        m_lti_h = 0.0;
        m_analyzed = false;
        m_use_core = false;
        if (m_core)
            m_core->ResetState();
        LockSparsityPattern(false);
        ForceSparsityPatternUpdate();
    }
    virtual bool Setup(ChSystemDescriptor& sysd, bool analyze) override {
        const int nv = (int)sysd.CountActiveVariables();
        const int nc = (int)sysd.CountActiveConstraints();
        if (m_lti_reuse && nv == m_nvar && nc == m_ncon && m_analyzed && !m_use_core && !m_empty)
            return true;
        if (nv != m_nvar || nc != m_ncon) {
            ForceSparsityPatternUpdate();
            analyze = true;
            m_lti_reuse = false;
        }
        m_nvar = nv;
        m_ncon = nc;
        return ChDirectSolverLS::Setup(sysd, analyze);
    }

  private:
    Eigen::SparseLU<ChSparseMatrix, Eigen::COLAMDOrdering<int>> m_lu;
    std::unique_ptr<OmpDirectCore> m_core;
    std::string m_core_note;
    std::string* m_note;
    int m_threads = 1;
    int m_nvar = -1;
    int m_ncon = -1;
    bool m_lti_reuse = false;
    double m_lti_h = 0.0;
    bool m_analyzed = false, m_use_core = false, m_empty = false;
    mutable bool m_note_dirty = false;
    long m_n = 0, m_failed = 0;

    virtual bool FactorizeMatrix(bool analyze) override {
        if (m_mat.rows() == 0) {
            m_use_core = false;
            m_empty = true;
            return true;
        }
        m_empty = false;
        m_n++;
        if (analyze || !m_analyzed) {
            m_lu.analyzePattern(m_mat);
            m_analyzed = true;
        }
        m_lu.factorize(m_mat);
        m_use_core = m_lu.info() != Eigen::Success;
        bool ok = true;
        if (m_use_core) {
            m_failed++;
            if (!m_core) {
                m_core.reset(new OmpDirectCore(&m_core_note));
                m_core->SetThreads(m_threads);
            }
            ok = m_core->Factorize(m_mat, m_nvar, true);
        }
        if (m_note && m_failed > 0)
            m_note_dirty = true;
        return ok;
    }
    virtual bool SolveSystem() override {
        if (m_empty || m_rhs.size() == 0) {
            m_sol.resize(0);
            return true;
        }
        if (m_use_core)
            return m_core->Solve(m_rhs, m_sol);
        m_sol = m_lu.solve(m_rhs);
        return m_lu.info() == Eigen::Success;
    }
    virtual void PrintErrorMessage() override {
        std::cerr << "SparseLU failed: " << (m_core ? m_core->QRError() : m_lu.lastErrorMessage()) << std::endl;
    }
};
#endif

// ChSolverADMM backed by hybrid OmpSolverSparseLU (fast direct Eigen::SparseLU for small KKT
// matrices n < 1200, OmpDirectCore Accelerate LDL^T / Pardiso for large KKT meshes n >= 1200).
class OmpSolverADMM : public ChSolverADMM {
  public:
    explicit OmpSolverADMM(std::shared_ptr<OmpSolverSparseLU> inner)
        : ChSolverADMM(inner), m_inner(std::move(inner)) {}
    OmpSolverSparseLU* Inner() const { return m_inner.get(); }

  private:
    std::shared_ptr<OmpSolverSparseLU> m_inner;
};

// Hybrid Bilateral-Schur Direct + Box/Cone-Projected VI Solver.
// Partitions active constraints into pure bilateral equalities B and unilateral / boxed / frictional
// constraints U. When |U| <= 32 and |B| > 0 (or |U| == 0):
//   1. Factorizes K_B = [H, Cq_B^T; Cq_B, E_B] (where E_B = -diag(cfm_B)) once via OmpDirectCore.
//   2. Forms the small |U| x |U| Schur complement S_UU = Cq_U K_B^{-1} Cq_U^T + diag(cfm_U)
//      and RHS d_U = Cq_U z_{0,v} + b_U by |U| + 1 back-substitutions.
//   3. Solves the complementarity / box / friction-cone VI c_U = S_UU * l_U + d_U in N_Y(l_U)
//      with projected Gauss-Seidel (<= 100 micro-iters, tol 1e-12), respecting Chrono's exact
//      ChConstraint::Project() (including boxed clutches/brakes and 3-row Coulomb friction cones).
//   4. Back-substitutes v and l_B = -u_B directly.
// Falls back cleanly to a warm-started, diagonal-preconditioned ChSolverBB/APGD whenever |U| > 32,
// |B| == 0, factorization fails / is singular, or micro-iterations do not converge.
class OmpSolverHybridVI : public ChSolverVI {
  public:
    static constexpr int kMaxSchurUnilateral = 32;
    static constexpr int kMaxPgsIters = 100;
    static constexpr double kPgsTol = 1e-12;

    explicit OmpSolverHybridVI(std::shared_ptr<ChIterativeSolverVI> fallback, std::string* note = nullptr)
        : m_fallback(std::move(fallback)), m_core(note) {}
    void SetThreads(int threads) { m_core.SetThreads(threads); }

    ChIterativeSolverVI* Fallback() const { return m_fallback.get(); }
    void ResetCache() { m_core.ResetState(); }
    void FlushNote() const { m_core.FlushReport(); }

    virtual Type GetType() const override { return Type::CUSTOM; }
    virtual bool IsIterative() const override { return false; }
    virtual bool IsDirect() const override { return false; }
    virtual bool SolveRequiresMatrix() const override { return true; }

    virtual bool Setup(ChSystemDescriptor& sysd, bool analyze) override {
        return m_fallback ? m_fallback->Setup(sysd, analyze) : true;
    }

    virtual double Solve(ChSystemDescriptor& sysd) override {
        const unsigned int nq_u = sysd.CountActiveVariables();
        const unsigned int nc_u = sysd.CountActiveConstraints();
        const int nq = (int)nq_u;
        const int nc = (int)nc_u;
        if (nq == 0)
            return 0.0;

        auto is_pure_bilateral = [](const ChConstraint* c) -> bool {
            if (c->GetMode() != ChConstraint::Mode::LOCK)
                return false;
            const std::type_info& ti = typeid(*c);
            return ti == typeid(ChConstraintTwoBodies) || ti == typeid(ChConstraintTwoGeneric) ||
                   ti == typeid(ChConstraintThreeGeneric) || ti == typeid(ChConstraintNgeneric);
        };

        std::vector<ChConstraint*> constr_B, constr_U;
        std::vector<int> off_B, off_U;
        auto& all_c = sysd.GetConstraints();
        for (ChConstraint* c : all_c) {
            if (!c || !c->IsActive())
                continue;
            const int off = (int)c->GetOffset();
            if (off < 0 || off >= nc)
                continue;
            if (c->GetMode() == ChConstraint::Mode::FREE) {
                continue;
            }
            if (is_pure_bilateral(c)) {
                constr_B.push_back(c);
                off_B.push_back(off);
            } else {
                constr_U.push_back(c);
                off_U.push_back(off);
            }
        }

        const int nb = (int)constr_B.size();
        const int nu = (int)constr_U.size();
        if (nu > kMaxSchurUnilateral || (nu > 0 && nb == 0) || (nb == 0 && nu == 0))
            return RunFallback(sysd);

        ChSparseMatrix Z_full;
        ChVectorDynamic<double> rhs_full;
        sysd.BuildSystemMatrix(&Z_full, &rhs_full, 1.0);
        if ((int)Z_full.rows() != nq + nc || (int)rhs_full.size() != nq + nc)
            return RunFallback(sysd);

        std::vector<int> map_B((size_t)nc, -1);
        std::vector<int> map_U((size_t)nc, -1);
        for (int i = 0; i < nb; ++i)
            map_B[(size_t)off_B[(size_t)i]] = i;
        for (int j = 0; j < nu; ++j)
            map_U[(size_t)off_U[(size_t)j]] = j;

        const int dim_B = nq + nb;
        std::vector<Eigen::Triplet<double>> trip_B;
        trip_B.reserve((size_t)Z_full.nonZeros());
        Eigen::MatrixXd Cq_U = Eigen::MatrixXd::Zero(nu, nq);
        Eigen::VectorXd cfm_U = Eigen::VectorXd::Zero(nu);
        for (int k = 0; k < Z_full.outerSize(); ++k) {
            for (ChSparseMatrix::InnerIterator it(Z_full, k); it; ++it) {
                const int r = (int)it.row(), c = (int)it.col();
                const double val = it.value();
                if (val == 0.0)
                    continue;
                if (r < nq && c < nq) {
                    trip_B.emplace_back(r, c, val);
                } else if (r >= nq && c < nq) {
                    const int cr = r - nq;
                    if (map_B[(size_t)cr] >= 0)
                        trip_B.emplace_back(nq + map_B[(size_t)cr], c, val);
                    else if (map_U[(size_t)cr] >= 0)
                        Cq_U(map_U[(size_t)cr], c) += val;
                } else if (r < nq && c >= nq) {
                    const int cc = c - nq;
                    if (map_B[(size_t)cc] >= 0)
                        trip_B.emplace_back(r, nq + map_B[(size_t)cc], val);
                } else {
                    const int cr = r - nq, cc = c - nq;
                    if (map_B[(size_t)cr] >= 0 && map_B[(size_t)cc] >= 0)
                        trip_B.emplace_back(nq + map_B[(size_t)cr], nq + map_B[(size_t)cc], val);
                    else if (cr == cc && map_U[(size_t)cr] >= 0)
                        cfm_U(map_U[(size_t)cr]) = -val;  // PasteComplianceMatrixInto stores -cfm
                }
            }
        }

        ChSparseMatrix K_B(dim_B, dim_B);
        K_B.setFromTriplets(trip_B.begin(), trip_B.end());
        K_B.makeCompressed();

        if (!m_core.Factorize(K_B, nq, true) || m_core.FreeMotion() || m_core.Refused())
            return RunFallback(sysd);

        ChVectorDynamic<double> rhs0(dim_B), z0;
        rhs0.head(nq) = rhs_full.head(nq);
        for (int i = 0; i < nb; ++i)
            rhs0(nq + i) = rhs_full(nq + off_B[(size_t)i]);
        if (!m_core.Solve(rhs0, z0) || !z0.allFinite())
            return RunFallback(sysd);

        if (nu == 0) {
            ChVectorDynamic<double> v = z0.head(nq);
            ChVectorDynamic<double> l_all = ChVectorDynamic<double>::Zero(nc);
            for (int i = 0; i < nb; ++i)
                l_all(off_B[(size_t)i]) = -z0(nq + i);
            sysd.FromVectorToVariables(v);
            sysd.FromVectorToConstraints(l_all);
            double max_viol = 0.0;
            for (int i = 0; i < nb; ++i) {
                const double ci = constr_B[(size_t)i]->ComputeResidual();
                max_viol = std::max(max_viol, std::abs(constr_B[(size_t)i]->Violation(ci)));
            }
            return max_viol;
        }

        // Solve K_B * z_j = [Cq_U(j)^T; 0] for each unilateral/box constraint j in U.
        Eigen::MatrixXd Z_v(nq, nu);
        Eigen::MatrixXd Z_B(nb, nu);
        ChVectorDynamic<double> ej(dim_B), zj;
        for (int j = 0; j < nu; ++j) {
            ej.setZero();
            ej.head(nq) = Cq_U.row(j).transpose();
            if (!m_core.Solve(ej, zj) || !zj.allFinite())
                return RunFallback(sysd);
            Z_v.col(j) = zj.head(nq);
            Z_B.col(j) = zj.tail(nb);
        }

        Eigen::MatrixXd S_UU = Cq_U * Z_v;
        for (int i = 0; i < nu; ++i)
            S_UU(i, i) += cfm_U(i);
        S_UU = 0.5 * (S_UU + S_UU.transpose()).eval();

        Eigen::VectorXd b_U(nu);
        for (int i = 0; i < nu; ++i)
            b_U(i) = -rhs_full(nq + off_U[(size_t)i]);
        Eigen::VectorXd d_U = Cq_U * z0.head(nq) + b_U;

        // Detect contiguous 3-row Coulomb friction cone triplets inside U (matching ChSystemDescriptor).
        std::vector<int> fric_start;
        std::vector<char> in_fric((size_t)nu, 0);
        for (int i = 0; i + 2 < nu; ++i) {
            if (constr_U[(size_t)i]->GetMode() == ChConstraint::Mode::FRICTION &&
                constr_U[(size_t)(i + 1)]->GetMode() == ChConstraint::Mode::FRICTION &&
                constr_U[(size_t)(i + 2)]->GetMode() == ChConstraint::Mode::FRICTION &&
                off_U[(size_t)(i + 1)] == off_U[(size_t)i] + 1 &&
                off_U[(size_t)(i + 2)] == off_U[(size_t)i] + 2) {
                fric_start.push_back(i);
                in_fric[(size_t)i] = in_fric[(size_t)(i + 1)] = in_fric[(size_t)(i + 2)] = 1;
                i += 2;
            }
        }

        double s_max = 0.0;
        for (int i = 0; i < nu; ++i)
            s_max = std::max(s_max, S_UU(i, i));
        if (!(s_max > 0.0) || !std::isfinite(s_max))
            return RunFallback(sysd);
        const double diag_floor = 1e-14 * s_max;

        Eigen::VectorXd lU = Eigen::VectorXd::Zero(nu);
        for (int i = 0; i < nu; ++i)
            lU(i) = constr_U[(size_t)i]->GetLagrangeMultiplier();
        // Initial projection onto admissible cone/box set.
        for (int i = 0; i < nu; ++i)
            constr_U[(size_t)i]->SetLagrangeMultiplier(lU(i));
        for (int i = 0; i < nu; ++i) {
            constr_U[(size_t)i]->Project();
            lU(i) = constr_U[(size_t)i]->GetLagrangeMultiplier();
        }

        bool converged = false;
        for (int it = 0; it < kMaxPgsIters; ++it) {
            double max_diff = 0.0;
            for (int i = 0; i < nu; ++i) {
                if (in_fric[(size_t)i])
                    continue;
                if (S_UU(i, i) <= diag_floor) {
                    lU(i) = 0.0;
                    continue;
                }
                const double g_i = S_UU.row(i).dot(lU) + d_U(i);
                const double l_old = lU(i);
                const double l_cand = l_old - g_i / S_UU(i, i);
                constr_U[(size_t)i]->SetLagrangeMultiplier(l_cand);
                constr_U[(size_t)i]->Project();
                const double l_new = constr_U[(size_t)i]->GetLagrangeMultiplier();
                lU(i) = l_new;
                max_diff = std::max(max_diff, std::abs(l_new - l_old));
            }
            for (int i0 : fric_start) {
                const double s_avg = (S_UU(i0, i0) + S_UU(i0 + 1, i0 + 1) + S_UU(i0 + 2, i0 + 2)) / 3.0;
                if (s_avg <= diag_floor) {
                    lU(i0) = lU(i0 + 1) = lU(i0 + 2) = 0.0;
                    continue;
                }
                double l_old[3], l_cand[3];
                for (int k = 0; k < 3; ++k) {
                    const int idx = i0 + k;
                    l_old[k] = lU(idx);
                    const double g_k = S_UU.row(idx).dot(lU) + d_U(idx);
                    l_cand[k] = l_old[k] - g_k / s_avg;
                    constr_U[(size_t)idx]->SetLagrangeMultiplier(l_cand[k]);
                }
                for (int k = 0; k < 3; ++k)
                    constr_U[(size_t)(i0 + k)]->Project();
                for (int k = 0; k < 3; ++k) {
                    const int idx = i0 + k;
                    const double l_new = constr_U[(size_t)idx]->GetLagrangeMultiplier();
                    lU(idx) = l_new;
                    max_diff = std::max(max_diff, std::abs(l_new - l_old[k]));
                }
            }
            if (!lU.allFinite())
                return RunFallback(sysd);
            const double scale = std::max(1.0, lU.lpNorm<Eigen::Infinity>());
            if (max_diff <= kPgsTol * scale) {
                converged = true;
                break;
            }
        }
        if (!converged)
            return RunFallback(sysd);

        ChVectorDynamic<double> v = z0.head(nq) + Z_v * lU;
        ChVectorDynamic<double> u_B = z0.tail(nb) + Z_B * lU;
        if (!v.allFinite() || !u_B.allFinite())
            return RunFallback(sysd);

        ChVectorDynamic<double> l_all = ChVectorDynamic<double>::Zero(nc);
        for (int i = 0; i < nb; ++i)
            l_all(off_B[(size_t)i]) = -u_B(i);
        for (int j = 0; j < nu; ++j)
            l_all(off_U[(size_t)j]) = lU(j);

        sysd.FromVectorToVariables(v);
        sysd.FromVectorToConstraints(l_all);

        double max_viol = 0.0;
        const Eigen::VectorXd c_U = S_UU * lU + d_U;
        for (int j = 0; j < nu; ++j)
            max_viol = std::max(max_viol, std::abs(constr_U[(size_t)j]->Violation(c_U(j))));
        for (int i = 0; i < nb; ++i) {
            const double ci = constr_B[(size_t)i]->ComputeResidual();
            max_viol = std::max(max_viol, std::abs(constr_B[(size_t)i]->Violation(ci)));
        }
        return max_viol;
    }

  private:
    double RunFallback(ChSystemDescriptor& sysd) {
        return m_fallback ? m_fallback->Solve(sysd) : 0.0;
    }

    std::shared_ptr<ChIterativeSolverVI> m_fallback;
    OmpDirectCore m_core;
};

// The VI solvers start every step from zero multipliers (Chrono's default). In velocity-level time
// stepping a warm start carries the error left by the previous step into the next one amplified, so
// that joint chains diverge as soon as the iteration stops short of the tolerance (and ADMM settles
// on wrong reactions).

// Joint end stops are one-sided constraints (c >= 0, reaction >= 0, one of them zero). The direct
// solvers treat every constraint as an equality, which pins a limited joint halfway between its two
// stops. This wrapper solves the complementarity problem around a direct solver by an active-set
// iteration: only the stops in contact are put in the matrix; a stop is added when the solution
// would pass it and released when its reaction would pull. A step needs one factorization, plus one
// for each change of the set of stops in contact.
class LimitDirectSolver : public ChSolver {
  public:
    LimitDirectSolver(std::shared_ptr<ChDirectSolverLS> inner, const std::vector<ChConstraint*>* limits)
        : m_inner(inner), m_limits(limits) {}
    ChDirectSolverLS* Inner() const { return m_inner.get(); }

    virtual bool IsIterative() const override { return false; }
    virtual bool IsDirect() const override { return true; }
    // the matrix is assembled again whenever the set of stops in contact changes
    virtual bool SolveRequiresMatrix() const override { return true; }

    virtual bool Setup(ChSystemDescriptor& sysd, bool analyze) override {
        if (Stops(sysd).empty())
            return m_inner->Setup(sysd, analyze);
        m_analyze |= analyze;
        return true;  // factorized in Solve, once the set of stops in contact is chosen
    }

    virtual double Solve(ChSystemDescriptor& sysd) override {
        auto stops = Stops(sysd);
        if (stops.empty())
            return m_inner->Solve(sysd);
        const int n = (int)stops.size();
        const double tol = 1e-12;
        std::vector<char> on(n);
        for (int i = 0; i < n; i++)
            on[i] = m_engaged.count(stops[i]) ? 1 : 0;  // start from the previous set
        double result = 0;
        bool solved = false;
        for (int it = 0; it < 10 * n + 20; it++) {
            for (int i = 0; i < n; i++)
                stops[i]->SetActive(on[i] != 0);
            sysd.UpdateCountsAndOffsets();
            if (on != m_factorized)
                m_inner->ForceSparsityPatternUpdate();
            if (!m_inner->Setup(sysd, m_analyze || on != m_factorized))
                break;
            m_analyze = false;
            m_factorized = on;
            result = m_inner->Solve(sysd);
            std::vector<int> wrong;
            for (int i = 0; i < n; i++) {
                if (on[i]) {
                    if (stops[i]->GetLagrangeMultiplier() < -tol)
                        wrong.push_back(i);  // pulling: release
                } else {
                    stops[i]->SetLagrangeMultiplier(0);
                    if (stops[i]->ComputeResidual() < -tol)
                        wrong.push_back(i);  // passing the stop: engage
                }
            }
            solved = wrong.empty();
            if (solved)
                break;
            // change all wrong stops at once; if that keeps cycling, one at a time (Murty's rule)
            if (it > n + 5)
                wrong.resize(1);
            for (int i : wrong)
                on[i] = !on[i];
        }
        m_engaged.clear();
        for (int i = 0; i < n; i++) {
            stops[i]->SetActive(true);
            if (on[i])
                m_engaged.insert(stops[i]);
            else
                stops[i]->SetLagrangeMultiplier(0);
        }
        sysd.UpdateCountsAndOffsets();
        if (!solved)
            std::cerr << "joint limits: the active-set iteration did not converge" << std::endl;
        return result;
    }

  private:
    std::vector<ChConstraint*> Stops(ChSystemDescriptor& sysd) const {
        std::set<ChConstraint*> all(m_limits->begin(), m_limits->end());
        std::vector<ChConstraint*> found;
        for (auto c : sysd.GetConstraints())
            if (c->IsActive() && all.count(c))
                found.push_back(c);
        return found;
    }

    std::shared_ptr<ChDirectSolverLS> m_inner;
    const std::vector<ChConstraint*>* m_limits;
    std::set<ChConstraint*> m_engaged;
    std::vector<char> m_factorized;
    bool m_analyze = true;
};


namespace omp {

// Called before a solve: joints with limits need the active-set wrapper around a direct solver
// (the iterative VI solvers handle the one-sided constraints themselves).
void WrapLimitSolver(OmpSys* s) {
    if (s->limits.empty() || s->multicore)
        return;
    if (auto direct = std::dynamic_pointer_cast<ChDirectSolverLS>(s->sys.GetSolver()))
        s->sys.SetSolver(chrono_types::make_shared<LimitDirectSolver>(direct, &s->limits));
}

// Without contacts, a VI solve is given many more iterations: joints and joint chains need them,
// and the solver stops as soon as it reaches its tolerance. Contact problems rarely reach it, so
// they keep the base count (600 for BB / APGD / PSOR: with 300 cold-started iterations the joints and
// motors of a contact-loaded mechanism, e.g. a speed motor stirring bodies, stay ~1e-3 off; 600
// bring that to ~1e-4 at 1.65× the cost; warm starting did not help).
void SetViIterations(OmpSys* s) {
    if (s->vi_iterations <= 0)
        return;
    ChIterativeSolverVI* it = dynamic_cast<ChIterativeSolverVI*>(s->sys.GetSolver().get());
    if (!it) {
        if (auto hyb = dynamic_cast<OmpSolverHybridVI*>(s->sys.GetSolver().get()))
            it = hyb->Fallback();
    }
    if (it) {
        int n = s->sys.GetContactContainer()->GetNumContacts() > 0 ? s->vi_iterations : 2000;
        if (s->vi_iteration_cap > 0)
            n = std::min(n, s->vi_iteration_cap);
        it->SetMaxIterations(n);
        if (it->GetType() == ChSolver::Type::BARZILAIBORWEIN || it->GetType() == ChSolver::Type::APGD) {
            it->EnableDiagonalPreconditioner(true);
            it->EnableWarmStart(false);
        }
    }
}

// Springs and dampers supply their stiffness / damping Jacobians only when flagged stiff. Without
// them the static, modal and frequency analyses see no stiffness at all.
void StiffenSprings(OmpSys* s) {
    for (auto& l : s->sys.GetLinks()) {
        if (auto t = std::dynamic_pointer_cast<ChLinkTSDA>(l))
            t->IsStiff(true);
        else if (auto r = std::dynamic_pointer_cast<ChLinkRSDA>(l))
            r->IsStiff(true);
    }
}

// Under first-order EulerImplicitLinearized on pure rigid-body systems, non-stiff explicit TSDA/RSDA
// springs form Symplectic Euler (zero artificial damping, O(h^2) phase), whereas stiff springs/dampers
// (omega*h > 0.25 or c*h/m > 0.25) exceed explicit stability and require exact implicit Jacobians.
void StiffenStiffSpringsForStep(OmpSys* s, double h) {
    if (h <= 0.0 || (s->solver_kind >= OMP_SOLVER_BB && s->solver_kind <= OMP_SOLVER_PSOR))
        return;
    bool changed = false;
    auto body_inv_mass = [](ChBodyFrame* bf) -> double {
        auto* b = dynamic_cast<ChBody*>(bf);
        if (!b || b->IsFixed())
            return 0.0;
        double m = b->GetMass();
        return (m > 0.0 && std::isfinite(m)) ? 1.0 / m : 0.0;
    };
    auto body_inv_inertia = [](ChBodyFrame* bf) -> double {
        auto* b = dynamic_cast<ChBody*>(bf);
        if (!b || b->IsFixed())
            return 0.0;
        auto I = b->GetInertiaXX();
        double imin = std::min({I.x(), I.y(), I.z()});
        return (imin > 0.0 && std::isfinite(imin)) ? 1.0 / imin : 0.0;
    };
    for (auto& l : s->sys.GetLinks()) {
        if (auto t = std::dynamic_pointer_cast<ChLinkTSDA>(l)) {
            double inv_m = body_inv_mass(t->GetBody1()) + body_inv_mass(t->GetBody2());
            if (inv_m > 0.0) {
                double k = std::abs(t->GetSpringCoefficient());
                double c = std::abs(t->GetDampingCoefficient());
                if (k * h * h * inv_m > 0.0625 || c * h * inv_m > 0.25) {
                    t->IsStiff(true);
                    changed = true;
                }
            }
        } else if (auto r = std::dynamic_pointer_cast<ChLinkRSDA>(l)) {
            double inv_I = body_inv_inertia(r->GetBody1()) + body_inv_inertia(r->GetBody2());
            if (inv_I > 0.0) {
                double k = std::abs(r->GetSpringCoefficient());
                double c = std::abs(r->GetDampingCoefficient());
                if (k * h * h * inv_I > 0.0625 || c * h * inv_I > 0.25) {
                    r->IsStiff(true);
                    changed = true;
                }
            }
        }
    }
    if (changed)
        s->sys.Setup();
}

extern "C" int omp_mesh_set_modal_options(OmpSys* s, int mesh, int static_correction, double modal_zeta) {
    OMP_TRY
    if (!s || mesh < 0 || mesh >= (int)s->mesh_modal.size())
        throw std::runtime_error("invalid mesh id in omp_mesh_set_modal_options");
    const int mi = s->mesh_modal[mesh];
    if (mi < 0 || mi >= (int)s->modal.size())
        throw std::runtime_error("mesh is not a Chrono::Modal reduced mesh");
    auto& mm = s->modal[mi];
    mm.assembly->SetInternalNodesUpdate(true);
    mm.assembly->SetUseStaticCorrection(static_correction != 0);
    mm.modal_zeta = (modal_zeta > 0.0 && std::isfinite(modal_zeta)) ? modal_zeta : 0.0;
    return 0;
    OMP_CATCH(-1)
}

void ReduceModal(OmpSys* s) {
    bool any = false;
    for (auto& mm : s->modal)
        any |= !mm.reduced;
    if (!any)
        return;
    s->sys.Setup();
    s->sys.Update(UpdateFlags::UPDATE_ALL);
    // Some elements (e.g. ChElementShellReissner4) cache the strain measures of their last internal-force evaluation and
    // build the tangent stiffness from them: evaluate the force residual once, so that the stiffness matrix that goes into
    // the reduction is the real one (before this, K of a reduced Reissner shell was empty and the eigensolver failed
    // with "SymShiftInvert: factorization failed with the given shift").
    {
        auto& assembly = const_cast<ChAssembly&>(s->sys.GetAssembly());
        ChVectorDynamic<> R(assembly.GetNumCoordsVelLevel());
        R.setZero();
        assembly.IntLoadResidual_F(0, R, 1.0);
    }
    for (auto& mm : s->modal) {
        if (mm.reduced)
            continue;
        const bool herting = mm.method == 1;
        const int n_int = (int)mm.assembly->GetNumCoordinatesVelInternal();
        const int n_bou = (int)mm.assembly->GetNumCoordinatesVelBoundary();
        // Craig-Bampton solves on internal DOFs (M_II, K_II); Herting solves on full DOFs (boundary + internal).
        // Krylov-Schur requires 2 * nmodes < n_eig - 1.
        const int n_eig = herting ? (n_bou + n_int) : n_int;
        const int max_modes = (n_eig - 2) / 2;
        if (n_int <= 0 || max_modes < (herting ? 6 : 1)) {
            throw std::runtime_error(
                herting ? "Herting modal reduction needs at least 14 active DOFs (6 rigid-body modes) and internal nodes"
                        : "modal reduction needs at least 4 internal DOFs (refine the mesh or reduce boundary nodes)");
        }
        int nmodes = std::min(mm.nmodes, max_modes);
        nmodes = std::max(herting ? 6 : 1, nmodes);
        if (mm.nmodes > max_modes) {
            std::ostringstream oss;
            oss << "warning: modal reduction requested " << mm.nmodes
                << " modes but clamped to " << nmodes
                << " (available Krylov-Schur limit from " << n_eig << " DOFs)";
            std::cerr << oss.str() << std::endl;
            if (!s->solver_note_suffix.empty())
                s->solver_note_suffix += "; ";
            s->solver_note_suffix += oss.str();
        }

        double base_freq = 1e-5;
        ChSparseMatrix full_K, full_M, full_Cq;
        mm.assembly->GetSubassemblyMatrices(&full_K, nullptr, &full_M, &full_Cq);
        if (herting) {
            // Free-free Herting has 6 zero-frequency rigid-body modes: a hardcoded 1e-5 Hz shift
            // is lost in roundoff against stiff K and makes ShiftInvertOperator factorization singular.
            // Scale the shift from the stiffness and mass diagonals (as in UndampedSolve).
            double k_diag = 0.0, m_diag = 0.0;
            for (int k = 0; k < full_K.outerSize(); ++k)
                for (ChSparseMatrix::InnerIterator it(full_K, k); it; ++it)
                    if (it.row() == it.col())
                        k_diag += it.value();
            for (int k = 0; k < full_M.outerSize(); ++k)
                for (ChSparseMatrix::InnerIterator it(full_M, k); it; ++it)
                    if (it.row() == it.col())
                        m_diag += it.value();
            const double scale = m_diag > 0.0 ? std::sqrt(std::abs(k_diag) / m_diag) : 0.0;
            base_freq = std::max(1e-5, 1e-5 * scale / CH_2PI);
        }

        auto eig = chrono_types::make_shared<ChGeneralizedEigenSolverKrylovSchur>();
        ChModalAnalysisUndamped<ChGeneralizedEigenSolverKrylovSchur> solver(nmodes, base_freq, true, false, eig);
        const double zeta = mm.modal_zeta;
        mm.modal_zeta = 0.0;
        // the static modes solve [K_II Cq_IIᵀ; Cq_II 0]: Chrono's default, an unscaled ChSolverSparseQR, drops
        // the constraint columns of stiff parts and is slow on large ones
        mm.assembly->SetModalSolver(chrono_types::make_shared<OmpSolverSparseQR>());
        if (zeta > 0.0) {
            ChVectorDynamic<double> factors = ChVectorDynamic<double>::Constant(nmodes, zeta);
            ChCmsDampingFactorRayleigh damping(factors, mm.alpha, mm.beta);
            mm.assembly->DoModalReduction(full_M, full_K, full_Cq, solver, damping);
        } else {
            ChCmsDampingRayleigh damping(mm.alpha, mm.beta);
            mm.assembly->DoModalReduction(full_M, full_K, full_Cq, solver, damping);
        }
        mm.reduced = true;
    }
}

void FlushSolverNote(const OmpSys* s) {
    if (!s)
        return;
    ChSolver* solver = s->sys.GetSolver().get();
    if (auto lim = dynamic_cast<LimitDirectSolver*>(solver))
        solver = lim->Inner();
    if (auto qr = dynamic_cast<OmpSolverSparseQR*>(solver))
        qr->FlushNote();
    else if (auto lu = dynamic_cast<OmpSolverSparseLU*>(solver))
        lu->FlushNote();
    else if (auto hyb = dynamic_cast<OmpSolverHybridVI*>(solver))
        hyb->FlushNote();
    if (!s->solver_note_suffix.empty() && s->solver_note.find(s->solver_note_suffix) == std::string::npos)
        s->solver_note += s->solver_note_suffix;
}

// The default direct solver of the system (also inside the joint-limit wrapper), or null
static const OmpDirectCore* DirectCore(OmpSys* s) {
    ChSolver* solver = s->sys.GetSolver().get();
    if (auto lim = dynamic_cast<LimitDirectSolver*>(solver))
        solver = lim->Inner();
    if (auto qr = dynamic_cast<OmpSolverSparseQR*>(solver))
        return qr->Core();
    if (auto lu = dynamic_cast<OmpSolverSparseLU*>(solver))
        return lu->Core();
    return nullptr;
}

// Where a free motion (unknowns of the system) moves the model: the FE nodes and bodies that move most,
// their centre and main directions, e.g. "free motion: 120 FE nodes around (0.5, 0.1, 0.1), mostly
// along y and z" (positions in m).
static std::string DescribeMotion(OmpSys* s, const ChVectorDynamic<double>& x) {
    struct Item {
        ChVector3d pos, u;
        std::string body;
    };
    std::vector<Item> items;
    auto take = [&](ChVariables& v, const ChVector3d& pos, const std::string& body) {
        const int o = (int)v.GetOffset();
        if (v.IsActive() && o >= 0 && o + 3 <= x.size())
            items.push_back({pos, ChVector3d(x(o), x(o + 1), x(o + 2)), body});
    };
    for (auto& nd : s->nodes) {
        if (auto nr = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(nd))
            take(nr->Variables(), nr->GetPos(), "");
        else if (auto nx = std::dynamic_pointer_cast<ChNodeFEAxyz>(nd))
            take(nx->Variables(), nx->GetPos(), "");
    }
    for (auto& b : s->bodies)
        if (b && !b->IsFixed())
            take(b->Variables(), b->GetPos(), b->GetName().empty() ? std::string("a body") : "body '" + b->GetName() + "'");
    double umax = 0;
    for (auto& it : items)
        umax = std::max(umax, it.u.Length());
    if (!(umax > 0))
        return "";
    ChVector3d c(0, 0, 0), dir(0, 0, 0);
    int nodes = 0, selected = 0;
    std::string bodies;
    for (auto& it : items) {
        if (it.u.Length() < 0.3 * umax)
            continue;
        selected++;
        c += it.pos;
        dir += ChVector3d(std::abs(it.u.x()), std::abs(it.u.y()), std::abs(it.u.z()));
        if (it.body.empty())
            nodes++;
        else if (bodies.size() < 200)
            bodies += (bodies.empty() ? "" : ", ") + it.body;
    }
    if (selected == 0)
        return "";
    c /= (double)selected;
    // the directions with at least half of the largest motion, e.g. "y and z"
    const double big = std::max(dir.x(), std::max(dir.y(), dir.z()));
    std::vector<std::string> axes;
    for (int k = 0; k < 3; k++)
        if (dir[k] >= 0.5 * big)
            axes.push_back(std::string(1, "xyz"[k]));
    std::string axis = axes[0];
    for (size_t k = 1; k < axes.size(); k++)
        axis += (k + 1 == axes.size() ? " and " : ", ") + axes[k];
    char buf[200];
    std::string who = nodes > 0 ? std::to_string(nodes) + " FE node" + (nodes == 1 ? "" : "s") : "";
    if (!bodies.empty())
        who += (who.empty() ? "" : " and ") + bodies;
    std::snprintf(buf, sizeof buf, " around (%.4g, %.4g, %.4g), mostly along %s", c.x(), c.y(), c.z(), axis.c_str());
    return "free motion: " + who + buf;
}

// After a solve: the free motion found by the default direct solver is named in the run log, and a
// system too large for sparse QR is an error (instead of results from an unsolved system).
void CheckFreeMotion(OmpSys* s) {
    const OmpDirectCore* core = DirectCore(s);
    if (!core || !core->FreeMotion())
        return;
    FlushSolverNote(s);
    const std::string where = DescribeMotion(s, core->FreeMotionVector());
    if (!where.empty() && s->solver_note.find("free motion:") == std::string::npos) {
        s->solver_note_suffix = "; " + where + " (add a support, joint or spring that holds it)";
        s->solver_note += s->solver_note_suffix;
    }
    if (core->Refused())
        throw std::runtime_error(s->solver_note);
}


void CheckFreeMotionIfRefused(OmpSys* s) {
    if (const OmpDirectCore* core = DirectCore(s))
        if (core->Refused())
            CheckFreeMotion(s);  // throws: the step was not solved
}

// True when the system is a purely linear time-invariant scalar PDE (Tetra 4_P electrostatics or
// conduction) under EulerImplicitLinearized with zero contacts, bodies, joints, shafts, or ChLoad items.
// Dirichlet fixed-node sets (omp_node_fix / omp_node_scalar_bc / omp_node_potential_bc) and element
// materials (omp_scalar_part_materials) are configured exclusively at assembly time (only RHS values/rates
// vary via prestep/loads_fn), so M - h*dF/dv - h^2*dF/dx is constant while h and (nv, nc) are unchanged.
static bool IsLtiScalarPde(OmpSys* s) {
    if (!s || s->multicore || s->parts.empty())
        return false;
    if (!s->bodies.empty() || !s->mp.empty() || !s->shafts.empty() || !s->items.empty() ||
        !s->vehicles.empty() || !s->clouds.empty() || !s->peris.empty())
        return false;
    if (s->loads && !s->loads->GetLoadList().empty())
        return false;
    if (s->sys.GetContactContainer() && s->sys.GetContactContainer()->GetNumContacts() > 0)
        return false;
    auto ts = s->sys.GetTimestepper();
    if (!ts || ts->GetType() != ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED)
        return false;
    for (const auto& pt : s->parts) {
        if (pt.code != OMP_ELEM_TETRA_4_P)
            return false;
    }
    return true;
}

// True when the system currently has contacts or contains any collidable entity that could form
// new contacts during DoStepDynamics(h) (before the next SyncSolverForStep runs).
static bool HasActiveOrPotentialContacts(OmpSys* s) {
    if (!s)
        return true;
    if (s->sys.GetContactContainer() && s->sys.GetContactContainer()->GetNumContacts() > 0)
        return true;
    if (!s->vehicles.empty() || !s->clouds.empty() || !s->peris.empty())
        return true;
    for (const auto& b : s->bodies) {
        if (b && b->IsCollisionEnabled())
            return true;
    }
    for (const auto& m : s->meshes) {
        if (m && m->GetNumContactSurfaces() > 0)
            return true;
    }
    for (const auto& it : s->sys.GetOtherPhysicsItems()) {
        if (auto m = std::dynamic_pointer_cast<ChMesh>(it)) {
            if (m->GetNumContactSurfaces() > 0)
                return true;
        }
    }
    return false;
}

void SyncSolverForStep(OmpSys* s, double h) {
    if (!s || s->multicore)
        return;
    // Lock ChDirectSolverLS sparsity pattern only when the system has zero active or potential
    // contacts (e.g. non-contact FEA, shells, beams, scalar PDEs, pure linkages). Whenever contacts
    // are active or possible (including ADMM), keep LockSparsityPattern(false) so dynamic contact
    // pairs never trigger unreserved compressed insertions; OmpDirectCore::Factorize still reuses
    // symbolic factorizations via byte-exact CSR memcmp whenever the assembled pattern is unchanged.
    const bool can_lock = !HasActiveOrPotentialContacts(s);
    const bool lti_pde = can_lock && IsLtiScalarPde(s);
    ChSolver* solver = s->sys.GetSolver().get();
    if (auto lim = dynamic_cast<LimitDirectSolver*>(solver))
        solver = lim->Inner();
    if (auto qr = dynamic_cast<OmpSolverSparseQR*>(solver)) {
        qr->SyncForStep(can_lock, lti_pde, h);
    } else if (auto lu = dynamic_cast<OmpSolverSparseLU*>(solver)) {
        lu->SyncForStep(can_lock, lti_pde, h);
    } else if (auto admm = dynamic_cast<OmpSolverADMM*>(solver)) {
        if (auto inner = admm->Inner())
            inner->SyncForStep(false, false, h);
    }
}

void ResetSolverCache(OmpSys* s) {
    if (!s || s->multicore)
        return;
    ChSolver* solver = s->sys.GetSolver().get();
    if (auto lim = dynamic_cast<LimitDirectSolver*>(solver))
        solver = lim->Inner();
    if (auto qr = dynamic_cast<OmpSolverSparseQR*>(solver)) {
        qr->ResetStepCache();
    } else if (auto lu = dynamic_cast<OmpSolverSparseLU*>(solver)) {
        lu->ResetStepCache();
    } else if (auto admm = dynamic_cast<OmpSolverADMM*>(solver)) {
        if (auto inner = admm->Inner())
            inner->ResetStepCache();
    } else if (auto hyb = dynamic_cast<OmpSolverHybridVI*>(solver)) {
        hyb->ResetCache();
    }
}

bool HasReusableDirectFactor(OmpSys* s) {
    if (!s || s->multicore)
        return true;
    ChSolver* solver = s->sys.GetSolver().get();
    if (auto lim = dynamic_cast<LimitDirectSolver*>(solver))
        solver = lim->Inner();
    if (auto qr = dynamic_cast<OmpSolverSparseQR*>(solver))
        return qr->HasValidFactor();
    if (auto lu = dynamic_cast<OmpSolverSparseLU*>(solver))
        return lu->HasValidFactor();
    if (auto admm = dynamic_cast<OmpSolverADMM*>(solver))
        return admm->Inner() && admm->Inner()->HasValidFactor();
    return true;
}

}  // namespace omp

void PrepareStepSolver(OmpSys* s) {
    WrapLimitSolver(s);
    SetViIterations(s);
}

namespace {
// Load scaling callback for ChStaticNonLinearAnalysisIncremental fallback in omp_static:
// scales all time-dependent nodal/body loads, system gravity, and multiphysics automatic gravity.
class OmpIncrementalLoads : public ChStaticNonLinearAnalysisIncremental::LoadIncrementCallback {
  public:
    OmpIncrementalLoads(OmpSys* sys, const ChVector3d& g0, const std::vector<bool>& mp_grav)
        : s(sys), g0(g0), mp_grav(mp_grav) {}
    void OnLoadScaling(const double load_scaling, const int, ChStaticNonLinearAnalysisIncremental*) override {
        if (s->Cancelled())
            throw std::runtime_error("stopped");
        s->load_scale = load_scaling;
        s->ApplyTimeLoads(s->sys.GetChTime());
        ChVector3d g = g0 * load_scaling;
        s->sys.SetGravitationalAcceleration(g);
        for (size_t i = 0; i < s->mp.size() && i < mp_grav.size(); ++i) {
            if (!mp_grav[i])
                continue;
            if (auto md = std::dynamic_pointer_cast<ChFEModelDeformation>(s->mp[i].model))
                md->SetAutomaticGravity(true, g);
            else if (auto mt = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(s->mp[i].model))
                mt->SetAutomaticGravity(true, g);
        }
    }

  private:
    OmpSys* s;
    ChVector3d g0;
    std::vector<bool> mp_grav;
};

// Detects active FEA contact surfaces (ChContactSurfaceMesh / NodeCloud / SegmentSet) on any
// ChMesh in the system (including multiphysics helper meshes "omp_mp_contact_*").
// Chrono's built-in DoStaticLinear / DoStaticNonlinear never invoke ComputeCollisions(), so
// static analyses containing FEA contact must use quasi-static continuation with live collision
// detection at every increment.
bool HasFeaContactSurfaces(OmpSys* s) {
    if (!s)
        return false;
    for (const auto& item : s->sys.GetOtherPhysicsItems()) {
        if (auto mesh = std::dynamic_pointer_cast<ChMesh>(item)) {
            if (mesh->GetNumContactSurfaces() > 0)
                return true;
        }
    }
    for (const auto& mesh : s->meshes) {
        if (mesh && mesh->GetNumContactSurfaces() > 0)
            return true;
    }
    return false;
}

// Local Euler-implicit timestepper for pseudo-static continuation: exposes ResetPredictor()
// so each velocity-zeroed pseudo-step linearizes about (x_acc, v = 0) instead of extrapolating
// with the previous step's artificial impulse a_vel = v_prev / h_prev, which would otherwise
// fling unilateral SMC contacts into delta_guess < 0 (zero contact Jacobian) or past 2*r_c.
class OmpPseudoStaticEuler : public ChTimestepperEulerImplicit {
  public:
    explicit OmpPseudoStaticEuler(ChIntegrableIIorder* intgr) : ChTimestepperEulerImplicit(intgr) {}
    void ResetPredictor() { a_vel.resize(0); }
};

// Mass-regularized overdamped pseudo-transient continuation for quasi-static 3D FEA contact:
//   (1/h^2 * M + 1/h * C + K_elem + K_contact) * dx = F_ext(lam) - F_int(x) + F_contact(x)
// Zeroing velocities and clearing the implicit velocity-predictor acceleration a_vel before each
// implicit Euler pseudo-step eliminates inertia overshoot/bounce and stale-predictor contact
// unloading, while running full collision detection (ComputeCollisions) and full-Newton SMC
// contact stiffness inside every step. Growing h conservatively once load ramping reaches
// lam = 1 drives M/h^2 -> 0 so the iteration converges smoothly to static force equilibrium.
bool SolveStaticWithFeaContact(OmpSys* s) {
    s->sys.Setup();
    const double t0 = s->sys.GetChTime();
    const ChVector3d g0 = s->sys.GetGravitationalAcceleration();
    const double prev_scale = s->load_scale;
    auto prev_ts = s->sys.GetTimestepper();
    auto* smc = dynamic_cast<ChSystemSMC*>(&s->sys);
    const bool prev_stiff = smc ? smc->IsContactStiff() : false;

    std::vector<bool> mp_grav(s->mp.size(), false);
    for (size_t i = 0; i < s->mp.size(); ++i) {
        if (auto md = std::dynamic_pointer_cast<ChFEModelDeformation>(s->mp[i].model))
            mp_grav[i] = md->GetAutomaticGravity();
        else if (auto mt = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(s->mp[i].model))
            mp_grav[i] = mt->GetAutomaticGravity();
    }

    auto apply_scale = [&](double lam) {
        s->load_scale = lam;
        s->sys.SetChTime(t0);
        const ChVector3d g = g0 * lam;
        s->sys.SetGravitationalAcceleration(g);
        for (size_t i = 0; i < s->mp.size() && i < mp_grav.size(); ++i) {
            if (!mp_grav[i])
                continue;
            if (auto md = std::dynamic_pointer_cast<ChFEModelDeformation>(s->mp[i].model))
                md->SetAutomaticGravity(true, g);
            else if (auto mt = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(s->mp[i].model))
                mt->SetAutomaticGravity(true, g);
        }
        s->ApplyTimeLoads(t0);
    };

    ChState x0, x_acc, x_try;
    ChStateDelta v_zero, v_try;
    double t_tmp = t0;
    x0.setZero(s->sys.GetNumCoordsPosLevel(), &s->sys);
    v_zero.setZero(s->sys.GetNumCoordsVelLevel(), &s->sys);
    s->sys.StateGather(x0, v_zero, t_tmp);
    v_zero.setZero(s->sys.GetNumCoordsVelLevel(), &s->sys);
    x_acc = x0;

    ChVectorDynamic<> L_acc(s->sys.GetNumConstraints());
    ChVectorDynamic<> L_try(s->sys.GetNumConstraints());
    L_acc.setZero();
    L_try.setZero();
    s->sys.StateGatherReactions(L_acc);

    // Reference external force scale at full load (lam = 1) before motion.
    apply_scale(1.0);
    s->sys.Update(UpdateFlags::UPDATE_ALL);
    ChVectorDynamic<> R0(s->sys.GetNumCoordsVelLevel());
    R0.setZero();
    s->sys.LoadResidual_F(R0, 1.0);
    const double f0_inf = R0.size() > 0 ? R0.lpNorm<Eigen::Infinity>() : 0.0;

    auto eval_static_residual = [&](double lam, const ChState& x_eval, const ChVectorDynamic<>& L_eval,
                                    bool refresh_collisions, double& r_inf, double& c_inf, double& f_scale) -> bool {
        if (!x_eval.allFinite() || !L_eval.allFinite())
            return false;
        apply_scale(lam);
        s->sys.StateScatter(x_eval, v_zero, t0, UpdateFlags::UPDATE_ALL);
        s->sys.StateScatterReactions(L_eval);
        if (refresh_collisions)
            s->sys.ComputeCollisions();
        s->sys.Update(UpdateFlags::UPDATE_ALL);
        s->sys.LoadConstraintJacobians();
        ChVectorDynamic<> R(s->sys.GetNumCoordsVelLevel());
        ChVectorDynamic<> Qc(s->sys.GetNumConstraints());
        R.setZero();
        Qc.setZero();
        s->sys.LoadResidual_F(R, 1.0);
        s->sys.LoadConstraint_C(Qc, 1.0, 0.0);
        ChVectorDynamic<> R_act, Qc_act;
        if (auto desc = s->sys.GetSystemDescriptor()) {
            s->sys.IntToDescriptor(0, v_zero, R, 0, L_eval, Qc);
            desc->UpdateCountsAndOffsets();
            desc->BuildFbVector(R_act);
            desc->BuildBiVector(Qc_act);
            s->sys.LoadResidual_CqL(R_act, L_eval, 1.0);
        } else {
            s->sys.LoadResidual_CqL(R, L_eval, 1.0);
            R_act = R;
            Qc_act = Qc;
        }
        r_inf = R_act.size() > 0 ? R_act.lpNorm<Eigen::Infinity>() : 0.0;
        c_inf = Qc_act.size() > 0 ? Qc_act.lpNorm<Eigen::Infinity>() : 0.0;
        const double l_inf = L_eval.size() > 0 ? L_eval.lpNorm<Eigen::Infinity>() : 0.0;
        f_scale = std::max({1.0, f0_inf * std::abs(lam), l_inf});
        return std::isfinite(r_inf) && std::isfinite(c_inf);
    };

    bool keep_step_contacts = false;
    auto restore = [&]() {
        if (smc)
            smc->SetContactStiff(prev_stiff);
        if (prev_ts)
            s->sys.SetTimestepper(prev_ts);
        apply_scale(prev_scale);
        s->sys.StateScatter(x_acc, v_zero, t0, UpdateFlags::UPDATE_ALL);
        s->sys.StateScatterReactions(L_acc);
        if (!keep_step_contacts)
            s->sys.ComputeCollisions();
        s->sys.Update(UpdateFlags::UPDATE_ALL);
        if (auto cc = s->sys.GetContactContainer())
            cc->ComputeContactForces();
        ResetSolverCache(s);
    };

    bool ok = false;
    try {
        std::shared_ptr<OmpPseudoStaticEuler> pseudo_ts;
        std::shared_ptr<ChTimestepperImplicit> ti;
        if (smc) {
            smc->SetContactStiff(true);
            pseudo_ts = chrono_types::make_shared<OmpPseudoStaticEuler>(&s->sys);
            pseudo_ts->SetJacobianUpdateMethod(ChTimestepperImplicit::JacobianUpdate::EVERY_ITERATION);
            pseudo_ts->SetMaxIters(20);
            pseudo_ts->SetAbsTolerances(1e-6);
            pseudo_ts->SetStepControl(false);
            pseudo_ts->AcceptTerminatedStep(true);
            s->sys.SetTimestepper(pseudo_ts);
            ti = pseudo_ts;
        } else {
            s->sys.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED);
            ti = std::dynamic_pointer_cast<ChTimestepperImplicit>(s->sys.GetTimestepper());
            if (ti)
                ti->SetStepControl(false);
        }
        PrepareStepSolver(s);

        const double h_min = 1e-6;
        double last_r_step = std::numeric_limits<double>::infinity();
        double last_c_step = std::numeric_limits<double>::infinity();
        double last_fs_step = 1.0;
        bool last_step_res_ok = false;
        auto try_pseudo_step = [&](double lam, double h, int& iters_out, double& dx_out,
                                   unsigned int& n_before, unsigned int& n_after) -> bool {
            apply_scale(lam);
            s->sys.StateScatter(x_acc, v_zero, t0, UpdateFlags::UPDATE_ALL);
            s->sys.StateScatterReactions(L_acc);
            n_before = s->sys.ComputeCollisions();
            if (pseudo_ts)
                pseudo_ts->ResetPredictor();
            SyncSolverForStep(s, h);
            const unsigned int term_before = ti ? ti->GetNumTerminated() : 0;
            bool stepped = false;
            try {
                s->sys.DoStepDynamics(h);
                stepped = true;
            } catch (const std::exception&) {
                if (s->Cancelled())
                    throw;
                stepped = false;
            }
            if (!stepped)
                return false;
            if (ti && ti->GetNumTerminated() != term_before)
                return false;
            x_try.setZero(s->sys.GetNumCoordsPosLevel(), &s->sys);
            v_try.setZero(s->sys.GetNumCoordsVelLevel(), &s->sys);
            double t_after = t0;
            s->sys.StateGather(x_try, v_try, t_after);
            if (!x_try.allFinite() || !v_try.allFinite())
                return false;
            L_try.setZero(s->sys.GetNumConstraints());
            s->sys.StateGatherReactions(L_try);
            if (!L_try.allFinite())
                return false;
            dx_out = (x_try - x_acc).lpNorm<Eigen::Infinity>();
            iters_out = ti ? static_cast<int>(ti->GetNumStepIterations()) : 1;
            // Measure static equilibrium on the step's active contact set BEFORE re-colliding.
            last_step_res_ok =
                eval_static_residual(lam, x_try, L_try, false, last_r_step, last_c_step, last_fs_step);
            n_after = s->sys.ComputeCollisions();
            // Guard against first-touch Hertzian slam and tunneling across thin swept contact layers:
            // keep free-approach jumps modest and prevent sudden loss of all active contacts.
            if (h > 4.0 * h_min) {
                if (n_before == 0 && n_after > 0 && dx_out > 2.0e-4)
                    return false;
                if (n_before == 0 && n_after == 0 && dx_out > 5.0e-4)
                    return false;
                if (n_before > 0 && n_after == 0 && dx_out > 2.0e-4)
                    return false;
            }
            return true;
        };

        // Phase 1: Smooth load continuation lam: 0 -> 1.
        double lam = 0.0;
        double dlam = 1.0 / 16.0;
        double h = 5e-4;
        const double h_max_ramp = 1e-2;
        const double dlam_min = 1e-3;
        bool ramp_ok = false;
        for (int step = 0; step < 400; ++step) {
            if (s->Cancelled())
                throw std::runtime_error("stopped");
            const double target = std::min(1.0, lam + dlam);
            int iters = 0;
            double dx_step = 0.0;
            unsigned int n_before = 0, n_after = 0;
            if (try_pseudo_step(target, h, iters, dx_step, n_before, n_after)) {
                x_acc = x_try;
                L_acc = L_try;
                lam = target;
                if (iters <= 6 && (n_before > 0 || n_after == 0))
                    h = std::min(h_max_ramp, h * 1.25);
                if (lam >= 1.0 - 1e-12) {
                    ramp_ok = true;
                    break;
                }
            } else {
                s->sys.StateScatter(x_acc, v_zero, t0, UpdateFlags::UPDATE_ALL);
                s->sys.StateScatterReactions(L_acc);
                ResetSolverCache(s);
                if (h > h_min * 2.0) {
                    h *= 0.5;
                } else if (dlam > dlam_min) {
                    dlam *= 0.5;
                } else {
                    break;
                }
            }
        }

        // Phase 2: Safeguarded overdamped equilibrium settling at lam = 1 with moderate M/h^2 -> 0.
        if (ramp_ok) {
            double best_r_inf = std::numeric_limits<double>::infinity();
            double best_c_inf = std::numeric_limits<double>::infinity();
            double best_f_scale = 1.0;
            double best_dx_inf = std::numeric_limits<double>::infinity();
            double disp_inf = (x_acc - x0).lpNorm<Eigen::Infinity>();
            ChState x_best = x_acc;
            ChVectorDynamic<> L_best = L_acc;
            {
                double r0 = 0.0, c0 = 0.0, fs0 = 1.0;
                if (eval_static_residual(1.0, x_acc, L_acc, true, r0, c0, fs0)) {
                    best_r_inf = r0;
                    best_c_inf = c0;
                    best_f_scale = fs0;
                    if (r0 <= 1e-3 * fs0 && c0 <= 1e-3)
                        ok = true;
                }
            }
            double prev_r_inf = best_r_inf;
            const double h_max_settle = 2.0;
            h = std::min(h, 2e-2);
            for (int settle = 0; !ok && settle < 200; ++settle) {
                if (s->Cancelled())
                    throw std::runtime_error("stopped");
                int iters = 0;
                double dx_inf = std::numeric_limits<double>::infinity();
                unsigned int n_before = 0, n_after = 0;
                if (!try_pseudo_step(1.0, h, iters, dx_inf, n_before, n_after)) {
                    s->sys.StateScatter(x_acc, v_zero, t0, UpdateFlags::UPDATE_ALL);
                    s->sys.StateScatterReactions(L_acc);
                    ResetSolverCache(s);
                    h *= 0.5;
                    if (h < h_min)
                        break;
                    continue;
                }
                // Evaluate inertia term ||M * v_try / h||_inf and use step-contact equilibrium
                // measured inside try_pseudo_step before ComputeCollisions().
                ChVectorDynamic<> R_mv(s->sys.GetNumCoordsVelLevel());
                R_mv.setZero();
                s->sys.LoadResidual_Mv(R_mv, v_try, 1.0 / h);
                const double mv_inf = R_mv.size() > 0 ? R_mv.lpNorm<Eigen::Infinity>() : 0.0;
                const double r_step = last_r_step;
                const double c_step = last_c_step;
                const double f_scale_step = last_fs_step;
                const bool step_res_ok = last_step_res_ok;

                double r_try = std::numeric_limits<double>::infinity();
                double c_try = std::numeric_limits<double>::infinity();
                double f_scale_try = 1.0;
                bool finite_res = eval_static_residual(1.0, x_try, L_try, true, r_try, c_try, f_scale_try);
                // Active-set damping: when a full step crosses a discrete triangle-contact switching
                // boundary and causes a 2-cycle (r_try >= prev_r_inf or contact count flips without
                // reducing residual), backtrack along x_acc + omega * (x_try - x_acc) to land smoothly
                // on the continuous zero-penetration equilibrium manifold.
                if (finite_res && std::isfinite(prev_r_inf) &&
                    (r_try >= 0.98 * prev_r_inf || (n_after != n_before && r_try > 1e-3 * f_scale_try))) {
                    double best_d_r = r_try;
                    double best_d_c = c_try;
                    double best_d_fs = f_scale_try;
                    ChState x_d_best = x_try;
                    ChVectorDynamic<> L_d_best = L_try;
                    double best_omega = 1.0;
                    for (double omega : {0.5, 0.25, 0.125, 0.0625}) {
                        ChState x_d = x_acc + omega * (x_try - x_acc);
                        ChVectorDynamic<> L_d = L_acc + omega * (L_try - L_acc);
                        double rd = 0.0, cd = 0.0, fsd = 1.0;
                        if (eval_static_residual(1.0, x_d, L_d, true, rd, cd, fsd) && rd < best_d_r &&
                            cd <= std::max(1e-2, 2.0 * best_d_c)) {
                            best_d_r = rd;
                            best_d_c = cd;
                            best_d_fs = fsd;
                            x_d_best = x_d;
                            L_d_best = L_d;
                            best_omega = omega;
                        }
                    }
                    if (best_omega < 1.0) {
                        x_try = x_d_best;
                        L_try = L_d_best;
                        r_try = best_d_r;
                        c_try = best_d_c;
                        f_scale_try = best_d_fs;
                        dx_inf *= best_omega;
                    }
                }
                // Discrete triangle-triangle active-set chatter plateau: check BEFORE the post-collision
                // spike rejection guard so a 1-contact toggle in ComputeCollisions() cannot collapse h
                // once inertia M*v/h has vanished and the step itself is in static equilibrium (< 1e-2).
                if (settle >= 8 && h >= 0.05 && step_res_ok && r_step <= 1e-2 * f_scale_step && c_step <= 1e-3 &&
                    mv_inf <= 1e-3 * f_scale_step && dx_inf <= 5e-2 * std::max(1e-6, disp_inf)) {
                    // Re-run one final polishing step at current x_acc without post-step re-collision
                    // so the active contact container matches the converged static force balance.
                    apply_scale(1.0);
                    s->sys.StateScatter(x_acc, v_zero, t0, UpdateFlags::UPDATE_ALL);
                    s->sys.StateScatterReactions(L_acc);
                    s->sys.ComputeCollisions();
                    if (pseudo_ts)
                        pseudo_ts->ResetPredictor();
                    SyncSolverForStep(s, h);
                    s->sys.DoStepDynamics(h);
                    double t_fin = t0;
                    s->sys.StateGather(x_acc, v_try, t_fin);
                    s->sys.StateGatherReactions(L_acc);
                    keep_step_contacts = true;
                    ok = true;
                    break;
                }
                if (!finite_res ||
                    (!(step_res_ok && r_step <= 1e-2 * f_scale_step) && std::isfinite(best_r_inf) &&
                     r_try > 5.0 * std::max(best_r_inf, 5e-2 * f_scale_try) && h > 4.0 * h_min)) {
                    s->sys.StateScatter(x_acc, v_zero, t0, UpdateFlags::UPDATE_ALL);
                    s->sys.StateScatterReactions(L_acc);
                    ResetSolverCache(s);
                    h *= 0.5;
                    if (h < h_min)
                        break;
                    continue;
                }
                x_acc = x_try;
                L_acc = L_try;
                disp_inf = (x_acc - x0).lpNorm<Eigen::Infinity>();
                if (r_try < best_r_inf && (!std::isfinite(best_c_inf) || c_try <= std::max(1e-2, 2.0 * best_c_inf))) {
                    best_r_inf = r_try;
                    best_c_inf = c_try;
                    best_f_scale = f_scale_try;
                    best_dx_inf = dx_inf;
                    x_best = x_acc;
                    L_best = L_acc;
                }
                if ((r_try <= 1e-3 * f_scale_try && c_try <= 1e-3) ||
                    (settle >= 4 && r_try <= 1e-2 * f_scale_try && c_try <= 1e-2 &&
                     dx_inf <= 1e-6 * std::max(1.0, disp_inf))) {
                    ok = true;
                    break;
                }
                // Grow h steadily whenever Newton converges cleanly; do not halve h on tiny
                // non-monotonic contact-set readjustments (shrinking h freezes M/h^2).
                if (iters <= 10)
                    h = std::min(h_max_settle, h * 1.35);
                else if (iters >= 16)
                    h = std::max(h_min, h * 0.5);
                prev_r_inf = r_try;
            }
            if (!ok && std::isfinite(best_r_inf)) {
                x_acc = x_best;
                L_acc = L_best;
            }
            if (!ok && std::isfinite(best_r_inf) && std::isfinite(best_c_inf) && best_r_inf <= 2e-2 * best_f_scale &&
                best_c_inf <= 1e-2 && best_dx_inf <= 1e-5 * std::max(1.0, disp_inf)) {
                ok = true;
            }
        }
    } catch (...) {
        restore();
        throw;
    }
    restore();
    return ok;
}
}  // namespace

extern "C" {

void omp_set_integrator(OmpSys* s, int type, int max_iters, double abs_tol) {
    if (!s)
        return;
    try {
        if (s->multicore)
            return;  // ChSystemMulticore: its own half-implicit time stepping
        switch (type) {
            case OMP_INTEGRATOR_EULER_IMPLICIT: s->sys.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT); break;
            case OMP_INTEGRATOR_HHT: s->sys.SetTimestepperType(ChTimestepper::Type::HHT); break;
            case OMP_INTEGRATOR_NEWMARK: s->sys.SetTimestepperType(ChTimestepper::Type::NEWMARK); break;
            case OMP_INTEGRATOR_LEAPFROG:
            case OMP_INTEGRATOR_EULER_EXPLICIT_II:
            case OMP_INTEGRATOR_EULER_SEMI_IMPLICIT:
                omp_set_explicit_integrator(s, type, 0, 0.0, 0.0);
                return;
            default: s->sys.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED); break;
        }
        if (auto ti = std::dynamic_pointer_cast<ChTimestepperImplicit>(s->sys.GetTimestepper())) {
            if (max_iters > 0)
                ti->SetMaxIters(max_iters);
            // one tolerance for states and multipliers: the residual |R| and the multipliers are both forces
            // (N, N·m), so the force-level tolerance of the study applies to both (as in Chrono's default)
            if (abs_tol > 0)
                ti->SetAbsTolerances(abs_tol);
            ti->SetStepControl(false);
        }
        if (auto hht = std::dynamic_pointer_cast<ChTimestepperHHT>(s->sys.GetTimestepper())) {
            hht->SetAlpha(-0.2);
        }
        if (auto nw = std::dynamic_pointer_cast<ChTimestepperNewmark>(s->sys.GetTimestepper())) {
            // DAE-safe Newmark parameters (gamma = 0.6, beta = 0.32):
            // - undamped average acceleration (0.5, 0.25) has a defective double eigenvalue -1 on
            //   index-3 algebraic constraints, causing O(n) multiplier and acceleration blow-up;
            // - (0.6, 0.3) still places one index-3 constraint root at z = -1.0 (marginal stability)
            //   and sits slightly below the ODE stability threshold beta >= (gamma + 0.5)^2 / 4 = 0.3025;
            // - (0.6, 0.32) satisfies both strict ODE unconditional stability and strict index-3
            //   constraint contraction (|z| = sqrt((0.5 - gamma + beta) / beta) = 0.829 < 1).
            nw->SetGammaBeta(0.6, 0.32);
        }
        if (auto ast = AdaptState(s)) {
            ast->last_jac_h = 0.0;
            ast->init_acc_done = false;
            ApplyImplicitAdaptSettings(s, *ast);
        }
    } catch (const std::exception& e) {
        s->err = e.what();
    } catch (...) {
        s->err = "unknown error in omp_set_integrator";
    }
}

void omp_set_newmark_params(OmpSys* s, double gamma, double beta) {
    if (!s)
        return;
    omp_guarded(s, [&]() {
        if (s->multicore)
            return;
        if (auto nw = std::dynamic_pointer_cast<ChTimestepperNewmark>(s->sys.GetTimestepper()))
            nw->SetGammaBeta(gamma, beta);
    });
}

void omp_set_contact(OmpSys* s, int stiff, int model) {
    if (!s)
        return;
    omp_guarded(s, [&]() {
#ifdef OMP_HAVE_MULTICORE
        if (s->multicore) {
            if (s->nsc)
                return;
            auto* st = static_cast<ChSystemMulticore*>(&s->sys)->GetSettings();
            switch (model) {
                case OMP_CONTACT_HOOKE: st->solver.contact_force_model = ChSystemSMC::Hooke; break;
                case OMP_CONTACT_FLORES: st->solver.contact_force_model = ChSystemSMC::Flores; break;
                case OMP_CONTACT_PLAIN_COULOMB: st->solver.contact_force_model = ChSystemSMC::PlainCoulomb; break;
                default: st->solver.contact_force_model = ChSystemSMC::Hertz; break;
            }
            return;
        }
#endif
        auto smc = dynamic_cast<ChSystemSMC*>(&s->sys);
        if (!smc)
            return;  // NSC: no penalty parameters
        // stiff: contact Jacobians enter the implicit integrator (ChSystemSMC::SetContactStiff)
        smc->SetContactStiff(stiff != 0);
        switch (model) {
            case OMP_CONTACT_HOOKE: smc->SetContactForceModel(ChSystemSMC::Hooke); break;
            case OMP_CONTACT_FLORES: smc->SetContactForceModel(ChSystemSMC::Flores); break;
            case OMP_CONTACT_PLAIN_COULOMB: smc->SetContactForceModel(ChSystemSMC::PlainCoulomb); break;
            default: smc->SetContactForceModel(ChSystemSMC::Hertz); break;
        }
    });
}

int omp_solver_available(int kind) {
#if !defined(OMP_HAVE_PARDISOMKL) && !defined(__APPLE__)
    if (kind == OMP_SOLVER_PARDISO_MKL)
        return 0;
#endif
#ifndef OMP_HAVE_MUMPS
    if (kind == OMP_SOLVER_MUMPS)
        return 0;
#endif
    return kind >= OMP_SOLVER_SPARSE_LU && kind <= OMP_SOLVER_HYBRID_VI;
}

const char* omp_solver_note(const OmpSys* s) {
    if (!s)
        return "";
    try {
        FlushSolverNote(s);
        return s->solver_note.c_str();
    } catch (...) {
        return "";
    }
}

void omp_set_solver(OmpSys* s, int kind) {
    if (!s)
        return;
    omp_guarded(s, [&]() {
        s->solver_kind = kind;
        s->vi_iterations = 0;
        s->solver_note.clear();
        s->solver_note_suffix.clear();
        if (s->multicore)
            return;  // ChSystemMulticore: its own iterative solver (APGD for NSC)
#ifdef OMP_HAVE_PARDISOMKL
        if (kind == OMP_SOLVER_PARDISO_MKL) {
            // Intel oneMKL Pardiso (Chrono::PardisoMKL): honor the system's thread budget (avoids oversubscription).
            auto solver = chrono_types::make_shared<ChSolverPardisoMKL>(static_cast<unsigned int>(std::max(1, s->threads)));
            solver->UseSparsityPatternLearner(true);
            solver->LockSparsityPattern(false);
            s->sys.SetSolver(solver);
            return;
        }
#endif
#if !defined(OMP_HAVE_PARDISOMKL) && defined(__APPLE__)
        if (kind == OMP_SOLVER_PARDISO_MKL) {
            // Apple Silicon: OmpSolverSparseQR runs OmpDirectCore backed by Apple Accelerate
            // (Ruiz-equilibrated LDL^T for symmetric matrices, LU on macOS 15.5+ or QR otherwise)
            // with empty-matrix guards, redundant-constraint elimination, iterative refinement,
            // and Eigen SparseQR fallback on rank-deficient systems (e.g. step-0 zero-stiffness DOFs).
            auto solver = chrono_types::make_shared<OmpSolverSparseQR>(&s->solver_note);
            solver->SetThreads(std::max(1, s->threads));
            solver->UseSparsityPatternLearner(true);
            solver->LockSparsityPattern(false);
            s->sys.SetSolver(solver);
            return;
        }
#endif
#ifdef OMP_HAVE_MUMPS
        if (kind == OMP_SOLVER_MUMPS) {
            auto solver = chrono_types::make_shared<ChSolverMumps>();
            solver->UseSparsityPatternLearner(true);
            solver->LockSparsityPattern(false);
            s->sys.SetSolver(solver);
            return;
        }
#endif
        if (kind == OMP_SOLVER_PARDISO_MKL || kind == OMP_SOLVER_MUMPS)
            kind = OMP_SOLVER_SPARSE_LU;  // not built: sparse LU (reported by the model check)
        if (kind == OMP_SOLVER_ADMM) {
            // ADMM: variational inequalities with stiffness / damping blocks (springs, FEA).
            // Route the inner KKT system [M, Cq'; Cq, -diag(sigma+rho)+E] through OmpDirectCore
            // (Apple Accelerate supernodal LDL^T for symmetric indefinite / LU for unsymmetric, or
            // Intel oneMKL Pardiso, with Eigen SparseLU fallback). Keep LockSparsityPattern(false)
            // so contact-topology changes never hit stale sparsity; OmpDirectCore::Factorize reuses
            // symbolic factorizations automatically via byte-exact CSR pattern memcmp.
            auto inner = chrono_types::make_shared<OmpSolverSparseLU>(nullptr);
            inner->SetThreads(std::max(1, s->threads));
            inner->UseSparsityPatternLearner(true);
            inner->LockSparsityPattern(false);
            auto solver = chrono_types::make_shared<OmpSolverADMM>(inner);
            solver->SetMaxIterations(200);
            solver->SetToleranceDual(1e-8);
            solver->SetTolerancePrimal(1e-8);
            s->vi_iterations = 200;
            s->sys.SetSolver(solver);
            return;
        }
        if (kind == OMP_SOLVER_HYBRID_VI) {
            auto fallback = chrono_types::make_shared<ChSolverBB>();
            fallback->SetMaxIterations(600);
            fallback->SetTolerance(1e-10);
            fallback->EnableDiagonalPreconditioner(true);
            fallback->EnableWarmStart(false);
            auto solver = chrono_types::make_shared<OmpSolverHybridVI>(fallback, &s->solver_note);
            solver->SetThreads(std::max(1, s->threads));
            s->vi_iterations = 600;
            s->sys.SetSolver(solver);
            return;
        }
        if (kind >= OMP_SOLVER_BB) {
            // iterative variational-inequality solvers: handle box constraints (clutch slip,
            // brakes, freewheels) that direct solvers treat as rigid
            std::shared_ptr<ChIterativeSolverVI> solver;
            switch (kind) {
                case OMP_SOLVER_APGD: solver = chrono_types::make_shared<ChSolverAPGD>(); break;
                case OMP_SOLVER_PSOR: solver = chrono_types::make_shared<ChSolverPSOR>(); break;
                default: solver = chrono_types::make_shared<ChSolverBB>(); break;
            }
            solver->SetMaxIterations(600);
            solver->SetTolerance(1e-10);
            if (kind == OMP_SOLVER_BB || kind == OMP_SOLVER_APGD) {
                solver->EnableDiagonalPreconditioner(true);
                solver->EnableWarmStart(false);
            }
            s->vi_iterations = 600;
            s->sys.SetSolver(solver);
            return;
        }
        std::shared_ptr<ChDirectSolverLS> solver;
        if (kind == OMP_SOLVER_SPARSE_QR) {
            auto qr = chrono_types::make_shared<OmpSolverSparseQR>(&s->solver_note);
            qr->SetThreads(std::max(1, s->threads));
            solver = qr;
        } else {
            auto lu = chrono_types::make_shared<OmpSolverSparseLU>(&s->solver_note);
            lu->SetThreads(std::max(1, s->threads));
            solver = lu;
        }
        solver->UseSparsityPatternLearner(true);
        solver->LockSparsityPattern(false);
        s->sys.SetSolver(solver);
    });
}

void omp_set_vi_iteration_cap(OmpSys* s, int cap) {
    if (!s || cap <= 0)
        return;
    omp_guarded(s, [&]() {
        s->vi_iteration_cap = cap;
    });
}

void omp_lu_stats(OmpSys* s, uint64_t* total_steps, uint64_t* factorizations) {
    if (total_steps)
        *total_steps = 0;
    if (factorizations)
        *factorizations = 0;
    if (!s)
        return;
    omp_guarded(s, [&]() {
        if (auto* ast = AdaptState(s)) {
            if (total_steps)
                *total_steps = ast->total_steps;
            if (factorizations)
                *factorizations = ast->total_factorizations;
        }
    });
}

void omp_solver_stats(OmpSys* s, double out[5]) {
    for (int i = 0; i < 5; i++)
        out[i] = 0;
    if (!s)
        return;
    try {
        if (auto ti = std::dynamic_pointer_cast<ChTimestepperImplicit>(s->sys.GetTimestepper()))
            out[0] = ti->GetNumStepIterations();
        if (auto it = std::dynamic_pointer_cast<ChIterativeSolver>(s->sys.GetSolver())) {
            out[1] = it->GetIterations();
            // before the first solve some solvers hold a start value (1e30) as their error: no residual yet
            double err = it->GetError();
            out[2] = (out[1] > 0 && std::isfinite(err) && err < 1e29) ? err : 0;
        }
        out[3] = s->sys.GetTimerStep();
        out[4] = s->sys.GetRTF();
    } catch (...) {
    }
}

void omp_solver_detail_timers(OmpSys* s, double timers[10], uint64_t* total_steps, uint64_t* factorizations) {
    if (timers) {
        for (int i = 0; i < 10; i++)
            timers[i] = 0.0;
    }
    if (total_steps)
        *total_steps = 0;
    if (factorizations)
        *factorizations = 0;
    if (!s)
        return;
    try {
        if (timers) {
            timers[0] = s->sys.GetTimerStep();
            timers[1] = s->sys.GetTimerAdvance();
            timers[2] = s->sys.GetTimerSetup();
            timers[3] = s->sys.GetTimerUpdate();
            timers[4] = s->sys.GetTimerCollision();
            timers[5] = s->sys.GetTimerCollisionBroad();
            timers[6] = s->sys.GetTimerCollisionNarrow();
            timers[7] = s->sys.GetTimerJacobian();
            timers[8] = s->sys.GetTimerLSsetup();
            timers[9] = s->sys.GetTimerLSsolve();
        }
        if (auto* ast = AdaptState(s)) {
            if (total_steps)
                *total_steps = ast->total_steps;
            if (factorizations)
                *factorizations = ast->total_factorizations;
        }
    } catch (...) {
    }
}

double omp_max_violation(OmpSys* s) {
    double mx = 0;
    try {
        for (auto& l : s->sys.GetLinks()) {
            auto c = l->GetConstraintViolation();
            if (c.size() > 0) {
                double n = c.norm();
                if (std::isfinite(n))
                    mx = std::max(mx, n);
            }
        }
    } catch (...) {
    }
    return mx;
}

int omp_static(OmpSys* s, int nonlinear) {
    OMP_TRY
    s->lin.on = false;
    // Chrono's multiphysics temperature field keeps T at the velocity level, which a static
    // analysis sets to zero: only parts whose temperatures are all imposed can be solved statically
    for (auto& m : s->mp)
        if (m.tf)
            for (auto& nd : m.nodes)
                if (!m.tf->NodeData(nd).IsFixed())
                    throw std::runtime_error(
                        "a static analysis cannot solve the temperatures of multiphysics thermal / thermo-elastic parts "
                        "(free temperatures would become 0 K): use a Transient study until steady state, a scalar-field "
                        "heat conduction part (Tetra 4_P), or impose the temperature on every node");
    s->ApplyTimeLoads(s->sys.GetChTime());
    s->InitializeSystem();
    PeriSetup(s);
    const bool has_fea_contact = HasFeaContactSurfaces(s);
    // Defer modal reduction on nonlinear static solves (including modal_preload) and FEA contact
    // statics so equilibrium and contact surfaces are resolved on the full unreduced mesh.
    if (!nonlinear && !has_fea_contact)
        ReduceModal(s);
    // the rigid-system VI solvers cannot take stiffness matrices
    if (s->solver_kind < 2 || s->solver_kind > 4)
        StiffenSprings(s);
    WrapLimitSolver(s);
    SetViIterations(s);
    ResetSolverCache(s);
    bool ok;
    if (has_fea_contact) {
        ok = SolveStaticWithFeaContact(s);
    } else if (nonlinear && !s->limits.empty()) {
        // Chrono's nonlinear statics solves for multiplier increments, whose sign says nothing about
        // a one-sided stop. Repeating the linear analysis is the same Newton iteration written in the
        // total multipliers.
        ok = false;
        ChState x, x_prev;
        ChStateDelta v;
        double t;
        for (int it = 0; it < 50 && !ok; it++) {
            if (!s->sys.DoStaticLinear())
                break;
            x.setZero(s->sys.GetNumCoordsPosLevel(), &s->sys);
            v.setZero(s->sys.GetNumCoordsVelLevel(), &s->sys);
            s->sys.StateGather(x, v, t);
            ok = it > 0 && (x - x_prev).lpNorm<Eigen::Infinity>() < 1e-9;
            x_prev = x;
        }
    } else if (nonlinear) {
        s->sys.Setup();
        ChState x0, x;
        ChStateDelta v0, v;
        double t0 = s->sys.GetChTime(), t_after = t0;
        x0.setZero(s->sys.GetNumCoordsPosLevel(), &s->sys);
        v0.setZero(s->sys.GetNumCoordsVelLevel(), &s->sys);
        s->sys.StateGather(x0, v0, t0);
        // Reference applied-force scale at initial state x0 for convergence check
        // (ChSystem::DoStaticNonlinear returns true even when Newton fails to converge).
        ChVectorDynamic<> R0(s->sys.GetNumCoordsVelLevel());
        R0.setZero();
        s->sys.LoadResidual_F(R0, 1.0);
        const double f0_inf = R0.size() > 0 ? R0.lpNorm<Eigen::Infinity>() : 0.0;
        auto static_converged_at = [&](const ChState& xs, double scale_factor) -> bool {
            if (!xs.allFinite())
                return false;
            ChVectorDynamic<> R(s->sys.GetNumCoordsVelLevel());
            ChVectorDynamic<> Qc(s->sys.GetNumConstraints());
            ChVectorDynamic<> L(s->sys.GetNumConstraints());
            R.setZero();
            Qc.setZero();
            L.setZero();
            s->sys.StateGatherReactions(L);
            s->sys.LoadResidual_F(R, 1.0);
            s->sys.LoadConstraint_C(Qc, 1.0, 0.0);
            // Project R from state-vector indexing onto active-DOF descriptor indexing BEFORE
            // calling LoadResidual_CqL: IntLoadResidual_CqL indexes its target vector by
            // variables->GetOffset() (active DOFs), whereas LoadResidual_F uses state offsets
            // which still include disabled DOFs on partially-fixed ANCF nodes (ChNodeFEAxyzD).
            ChVectorDynamic<> R_act, Qc_act;
            if (auto desc = s->sys.GetSystemDescriptor()) {
                ChStateDelta v_zero;
                v_zero.setZero(s->sys.GetNumCoordsVelLevel(), &s->sys);
                s->sys.IntToDescriptor(0, v_zero, R, 0, L, Qc);
                desc->UpdateCountsAndOffsets();
                desc->BuildFbVector(R_act);
                desc->BuildBiVector(Qc_act);
                s->sys.LoadResidual_CqL(R_act, L, 1.0);
            } else {
                s->sys.LoadResidual_CqL(R, L, 1.0);
                R_act = R;
                Qc_act = Qc;
            }
            const double r_inf = R_act.size() > 0 ? R_act.lpNorm<Eigen::Infinity>() : 0.0;
            const double c_inf = Qc_act.size() > 0 ? Qc_act.lpNorm<Eigen::Infinity>() : 0.0;
            const double l_inf = L.size() > 0 ? L.lpNorm<Eigen::Infinity>() : 0.0;
            const double f_scale = std::max({1.0, f0_inf * std::abs(scale_factor), l_inf});
            return std::isfinite(r_inf) && std::isfinite(c_inf) && r_inf <= 1e-2 * f_scale && c_inf <= 1e-2;
        };
        auto static_converged = [&](const ChState& xs) -> bool { return static_converged_at(xs, 1.0); };
        const bool has_hyperelastic =
            std::any_of(s->mp.begin(), s->mp.end(), [](const MpSolid& ms) { return ms.hyperelastic; });
        ok = !has_hyperelastic && s->sys.DoStaticNonlinear(20);
        x.setZero(s->sys.GetNumCoordsPosLevel(), &s->sys);
        v.setZero(s->sys.GetNumCoordsVelLevel(), &s->sys);
        s->sys.StateGather(x, v, t_after);
        if (!ok || !static_converged(x)) {
            // Single-step undamped Newton can overshoot J <= 0 on large-strain near-incompressible solids
            // or diverge on highly flexible nonlinear beams; restore x0 and retry with incremental load
            // ramping and adaptive Newton step halving.
            s->sys.StateScatter(x0, v0, t0, UpdateFlags::UPDATE_ALL);
            s->solver_note.clear();
            s->solver_note_suffix.clear();
            const ChVector3d g0 = s->sys.GetGravitationalAcceleration();
            const double prev_scale = s->load_scale;
            std::vector<bool> mp_grav(s->mp.size(), false);
            for (size_t i = 0; i < s->mp.size(); ++i) {
                if (auto md = std::dynamic_pointer_cast<ChFEModelDeformation>(s->mp[i].model))
                    mp_grav[i] = md->GetAutomaticGravity();
                else if (auto mt = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(s->mp[i].model))
                    mp_grav[i] = mt->GetAutomaticGravity();
            }
            auto restore_loads = [&]() {
                s->load_scale = prev_scale;
                s->sys.SetGravitationalAcceleration(g0);
                for (size_t i = 0; i < s->mp.size(); ++i) {
                    if (!mp_grav[i])
                        continue;
                    if (auto md = std::dynamic_pointer_cast<ChFEModelDeformation>(s->mp[i].model))
                        md->SetAutomaticGravity(true, g0);
                    else if (auto mt = std::dynamic_pointer_cast<ChFEModelThermoDeformation>(s->mp[i].model))
                        mt->SetAutomaticGravity(true, g0);
                }
                s->ApplyTimeLoads(s->sys.GetChTime());
            };
            try {
                // Adaptive load-control continuation: halves the load increment dlam and rolls
                // back to the last converged equilibrium state whenever Newton fails to converge,
                // enabling large-rotation bending (e.g. 360 deg rolled shell strip) up to lambda = 1.
                struct TargetScaleCallback : public ChStaticNonLinearAnalysisIncremental::LoadIncrementCallback {
                    OmpIncrementalLoads* base;
                    double target;
                    TargetScaleCallback(OmpIncrementalLoads* b, double lam) : base(b), target(lam) {}
                    void OnLoadScaling(const double, const int it, ChStaticNonLinearAnalysisIncremental* an) override {
                        base->OnLoadScaling(target, it, an);
                    }
                };
                OmpIncrementalLoads loader(s, g0, mp_grav);
                ChState x_acc = x0, x_try;
                ChStateDelta v_acc = v0, v_try;
                ChVectorDynamic<> L_acc(s->sys.GetNumConstraints());
                L_acc.setZero();
                s->sys.StateGatherReactions(L_acc);
                double lam = 0.0;
                double dlam = 0.125;
                const double dlam_min = 1e-4;
                const double dlam_max = 0.25;
                const int max_steps = 256;
                int consecutive_ok = 0;
                ok = false;
                for (int step = 0; step < max_steps; ++step) {
                    if (s->Cancelled())
                        throw std::runtime_error("stopped");
                    const double target = std::min(1.0, lam + dlam);
                    ChStaticNonLinearAnalysisIncremental inc;
                    inc.SetIncrementalSteps(1);
                    inc.SetMaxIterationsNewton(20);
                    inc.SetAdaptiveNewtonON(1, 1.5);
                    inc.SetCorrectionTolerance(1e-5, 1e-9);
                    inc.SetLoadIncrementCallback(chrono_types::make_shared<TargetScaleCallback>(&loader, target));
                    bool step_ok = false;
                    try {
                        step_ok = s->sys.DoStaticAnalysis(inc);
                    } catch (const std::exception&) {
                        if (s->Cancelled())
                            throw;
                        step_ok = false;
                    }
                    x_try.setZero(s->sys.GetNumCoordsPosLevel(), &s->sys);
                    v_try.setZero(s->sys.GetNumCoordsVelLevel(), &s->sys);
                    double t_try = t0;
                    s->sys.StateGather(x_try, v_try, t_try);
                    if (step_ok && static_converged_at(x_try, target)) {
                        lam = target;
                        x_acc = x_try;
                        v_acc = v_try;
                        s->sys.StateGatherReactions(L_acc);
                        consecutive_ok++;
                        if (lam >= 1.0 - 1e-12) {
                            ok = true;
                            break;
                        }
                        if (consecutive_ok >= 2) {
                            dlam = std::min(dlam_max, dlam * 1.5);
                            consecutive_ok = 0;
                        }
                    } else {
                        // Roll back to last accepted state and halve the load increment
                        s->sys.StateScatter(x_acc, v_acc, t0, UpdateFlags::UPDATE_ALL);
                        s->sys.StateScatterReactions(L_acc);
                        consecutive_ok = 0;
                        dlam *= 0.5;
                        if (dlam < dlam_min)
                            break;
                    }
                }
            } catch (...) {
                restore_loads();
                throw;
            }
            restore_loads();
            s->sys.StateGather(x, v, t_after);
            ok = ok && static_converged(x);
        }
    } else {
        // the state before and after the linear solve: element forces are read as K(x0)·(x1 − x0) afterwards
        // (LinearEval); cleared by every step and state change
        s->sys.Setup();
        auto& L = s->lin;
        L.x0.setZero(s->sys.GetNumCoordsPosLevel(), &s->sys);
        L.v.setZero(s->sys.GetNumCoordsVelLevel(), &s->sys);
        s->sys.StateGather(L.x0, L.v, L.t);
        {
            MpMaterialStiffnessOnly material_stiffness(s);  // small-displacement solution about a prestressed x0
            ok = s->sys.DoStaticLinear();
        }
        L.x1.setZero(s->sys.GetNumCoordsPosLevel(), &s->sys);
        s->sys.StateGather(L.x1, L.v, L.t);
        L.on = ok && L.x0.size() == L.x1.size();
    }
    CheckFreeMotion(s);
    s->engaged_limits.clear();
    for (auto c : s->limits)
        if (c->GetLagrangeMultiplier() > 1e-12)
            s->engaged_limits.insert(c);
    if (!ok) {
        s->err = "static analysis did not converge";
        return -1;
    }
    return 0;
    OMP_CATCH(-1)
}

}  // extern "C"
