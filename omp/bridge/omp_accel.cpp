// Sparse direct solver on Apple's Accelerate framework (Sparse Solvers library): a Chrono
// ChDirectSolverLS that factorizes the system matrix with Accelerate's multithreaded sparse QR, its
// sparse LU (macOS 15.5 and later), or, for symmetric matrices, its supernodal LDL^T (threshold partial
// pivoting, so that indefinite saddle-point matrices [H Cq^T; Cq 0] factorize). Used in place of Intel
// oneMKL Pardiso, which does not exist for Apple Silicon.
#include "omp_internal.h"

#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

#ifdef __APPLE__
#include "chrono/solver/ChDirectSolverLS.h"

#include <Availability.h>
#if defined(__MAC_13_3) && defined(__MAC_OS_X_VERSION_MIN_REQUIRED) && __MAC_OS_X_VERSION_MIN_REQUIRED >= __MAC_13_3
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#endif
#include <Accelerate/Accelerate.h>

#ifdef ACCELERATE_NEW_LAPACK
using AccelLapackInt = __LAPACK_int;
#else
using AccelLapackInt = __CLPK_integer;
#endif

namespace {

#if defined(__MAC_15_5) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_5
bool HaveLU() {
    if (__builtin_available(macOS 15.5, *))
        return true;
    return false;
}
const SparseFactorization_t kLU = SparseFactorizationLUTPP;
#else
bool HaveLU() {
    return false;
}
const SparseFactorization_t kLU = SparseFactorizationQR;
#endif

// The symbolic LU factorization of Accelerate (macOS 15.5+) is not re-entrant: two threads analyzing
// separate matrices at once crash inside libSparse (reproduced with independent matrices and arrays
// per thread; LDL^T, QR, the numeric LU factorization, refactorization and solves run concurrently
// without problems). Models solved in parallel (cases, test threads) take turns for that call only.
std::mutex g_lu_symbolic;

// One factorization of Accelerate's Sparse Solvers library: QR, LU (macOS 15.5+) or, for symmetric
// matrices, LDL^T of the lower triangle. Owns the CSC copy of the matrix it factorizes.
class AccelFactor {
  public:
    // kind: 0 QR, 1 LDL^T, 2 LU (QR where not available)
    explicit AccelFactor(int kind)
        : m_ldlt(kind == 1),
          m_type(kind == 1 ? SparseFactorizationLDLTTPP : kind == 2 && HaveLU() ? kLU : SparseFactorizationQR) {}
    ~AccelFactor() { Release(); }
    AccelFactor(const AccelFactor&) = delete;
    AccelFactor& operator=(const AccelFactor&) = delete;

    bool Factor(const Eigen::SparseMatrix<double, Eigen::RowMajor, int>& M, bool analyze) {
        if (M.rows() == 0 || M.cols() == 0) {
            Clear();
            return true;
        }
        // Fast scalar path for 1×1 systems (e.g. unconstrained 1-DOF flywheel shaft): bypasses
        // Apple Accelerate sparse symbolic/numeric dispatch overhead (~25 µs/step).
        if (M.rows() == 1 && M.cols() == 1) {
            double a00 = 0.0;
            for (Eigen::SparseMatrix<double, Eigen::RowMajor, int>::InnerIterator it(M, 0); it; ++it) {
                if (it.col() == 0)
                    a00 += it.value();
            }
            if (!std::isfinite(a00) || std::abs(a00) == 0.0) {
                Release();
                m_tiny_n = 0;
                m_val_map_valid = false;
                m_n = 1;
                m_nnz = 0;
                m_status = SparseMatrixIsSingular;
                return false;
            }
            if (m_have_sym || (m_have_num && m_tiny_n == 0))
                Release();
            m_tiny_n = 1;
            m_tiny_inv1 = 1.0 / a00;
            m_have_num = true;
            m_n = 1;
            m_nnz = 1;
            m_status = SparseStatusOK;
            return true;
        }
        if (m_tiny_n != 0) {
            m_tiny_n = 0;
            m_have_num = false;
            m_val_map_valid = false;
        }
        bool reused_pattern = false;
        if (!analyze && m_have_sym && m_val_map_valid && M.isCompressed() &&
            (long)M.rows() == m_n && M.cols() == m_csc.cols() &&
            (size_t)M.nonZeros() == m_src_inner.size() &&
            m_src_outer.size() == (size_t)M.rows() + 1 &&
            std::memcmp(M.outerIndexPtr(), m_src_outer.data(), m_src_outer.size() * sizeof(int)) == 0 &&
            (m_src_inner.empty() ||
             std::memcmp(M.innerIndexPtr(), m_src_inner.data(), m_src_inner.size() * sizeof(int)) == 0)) {
            // Pattern unchanged: scatter RowMajor values directly into existing CSC value buffer in O(nnz)
            // with zero makeCompressed() or m_starts allocations.
            const double* src = M.valuePtr();
            double* dst = m_csc.valuePtr();
            const size_t src_nnz = m_val_map.size();
            if (!m_ldlt) {
                for (size_t k = 0; k < src_nnz; ++k)
                    dst[m_val_map[k]] = src[k];
            } else {
                for (size_t k = 0; k < src_nnz; ++k) {
                    const int d = m_val_map[k];
                    if (d >= 0)
                        dst[d] = src[k];
                }
            }
            reused_pattern = true;
        }
        if (!reused_pattern) {
            if (m_ldlt)
                m_csc = M.triangularView<Eigen::Lower>();
            else
                m_csc = M;  // Eigen: row-major -> column-major
            m_csc.makeCompressed();
            if (m_csc.nonZeros() == 0) {
                Release();
                m_val_map_valid = false;
                m_n = (long)m_csc.rows();
                m_nnz = 0;
                m_status = SparseMatrixIsSingular;
                return false;
            }
            m_starts.assign(m_csc.outerIndexPtr(), m_csc.outerIndexPtr() + m_csc.cols() + 1);
            BuildValueMap(M);
        }
        SparseAttributes_t att{};
        att.kind = m_ldlt ? SparseSymmetric : SparseOrdinary;
        att.triangle = SparseLowerTriangle;
        SparseMatrixStructure st{};
        st.rowCount = (int)m_csc.rows();
        st.columnCount = (int)m_csc.cols();
        st.columnStarts = m_starts.data();
        st.rowIndices = m_csc.innerIndexPtr();
        st.attributes = att;
        st.blockSize = 1;
        SparseMatrix_Double A{};
        A.structure = st;
        A.data = m_csc.valuePtr();
        if (!reused_pattern || analyze || !m_have_sym || m_nnz != (long)m_csc.nonZeros() || m_n != (long)m_csc.rows()) {
            Release();
            {
                std::lock_guard<std::mutex> lock(g_lu_symbolic);
                m_sym = SparseFactor(m_type, A.structure);
            }
            m_have_sym = m_sym.status == SparseStatusOK;
            m_nnz = (long)m_csc.nonZeros();
            m_n = (long)m_csc.rows();
            if (!m_have_sym) {
                m_val_map_valid = false;
                return false;
            }
        }
        if (m_have_num) {
            SparseRefactor(A, &m_num);
        } else {
            m_num = SparseFactor(m_sym, A);
            m_have_num = true;
        }
        m_status = m_num.status;
        if (m_status != SparseStatusOK) {
            {
                std::lock_guard<std::mutex> lock(g_lu_symbolic);
                SparseCleanup(m_num);  // a failed factorization is not refactorized
            }
            m_have_num = false;
            return false;
        }
        return true;
    }

    // x = A⁻¹ b (b is copied: Accelerate takes non-const arrays).
    // Returns false without calling SparseSolve if no valid numeric factor exists.
    bool Solve(const double* b, double* x, int n) {
        if (n == 0)
            return true;
        if (!m_have_num || m_n != (long)n)
            return false;
        if (m_tiny_n == 1 && n == 1) {
            x[0] = b[0] * m_tiny_inv1;
            return true;
        }
        m_b.assign(b, b + n);
        DenseVector_Double bb{n, m_b.data()};
        DenseVector_Double xx{n, x};
        SparseSolve(m_num, bb, xx);
        return true;
    }

    void Clear() {
        Release();
        m_tiny_n = 0;
        m_val_map_valid = false;
        m_val_map.clear();
        m_src_outer.clear();
        m_src_inner.clear();
        m_n = 0;
        m_nnz = 0;
        m_status = SparseStatusOK;
    }

    bool HaveFactor() const { return m_have_num; }
    bool LDLT() const { return m_ldlt; }
    bool IsQR() const { return m_type == SparseFactorizationQR; }
    int Status() const { return (int)m_status; }

  private:
    void BuildValueMap(const Eigen::SparseMatrix<double, Eigen::RowMajor, int>& M) {
        m_val_map_valid = false;
        if (!M.isCompressed())
            return;
        const int nrows = (int)M.rows();
        const int ncols = (int)M.cols();
        const int src_nnz = (int)M.nonZeros();
        const int* so = M.outerIndexPtr();
        const int* si = M.innerIndexPtr();
        const int* co = m_csc.outerIndexPtr();
        const int* ci = m_csc.innerIndexPtr();
        m_src_outer.assign(so, so + nrows + 1);
        m_src_inner.assign(si, si + src_nnz);
        m_val_map.assign((size_t)src_nnz, -1);
        m_col_pos.assign(co, co + ncols);
        bool ok = true;
        for (int i = 0; i < nrows && ok; ++i) {
            for (int k = so[i]; k < so[i + 1]; ++k) {
                const int j = si[k];
                if (m_ldlt && i < j) {
                    m_val_map[k] = -1;
                    continue;
                }
                int& p = m_col_pos[j];
                while (p < co[j + 1] && ci[p] < i)
                    ++p;
                if (p < co[j + 1] && ci[p] == i) {
                    m_val_map[k] = p++;
                } else {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) {
            for (int j = 0; j < ncols; ++j) {
                if (m_col_pos[j] != co[j + 1]) {
                    ok = false;
                    break;
                }
            }
        }
        m_val_map_valid = ok;
    }

    void Release() {
        if ((m_have_num && m_tiny_n == 0) || m_have_sym) {
            std::lock_guard<std::mutex> lock(g_lu_symbolic);
            if (m_have_num) {
                if (m_tiny_n == 0)
                    SparseCleanup(m_num);
                m_have_num = false;
                m_tiny_n = 0;
            }
            if (m_have_sym) {
                SparseCleanup(m_sym);
                m_have_sym = false;
            }
        } else {
            m_have_num = false;
            m_tiny_n = 0;
        }
    }

    bool m_ldlt;
    SparseFactorization_t m_type;
    Eigen::SparseMatrix<double, Eigen::ColMajor, int> m_csc;
    std::vector<long> m_starts;
    std::vector<int> m_src_outer;
    std::vector<int> m_src_inner;
    std::vector<int> m_val_map;
    std::vector<int> m_col_pos;
    bool m_val_map_valid = false;
    std::vector<double> m_b;
    SparseOpaqueSymbolicFactorization m_sym{};
    SparseOpaqueFactorization_Double m_num{};
    bool m_have_sym = false, m_have_num = false;
    int m_tiny_n = 0;
    double m_tiny_inv1 = 0.0;
    long m_nnz = -1, m_n = -1;
    SparseStatus_t m_status = SparseStatusOK;
};

// Chrono direct solver on one AccelFactor (the Pardiso choice on macOS)
class ChSolverAccelerate : public chrono::ChDirectSolverLS {
  public:
    explicit ChSolverAccelerate(int kind) : m_f(kind) {}
    virtual Type GetType() const override { return Type::CUSTOM; }

  private:
    virtual bool FactorizeMatrix(bool analyze) override {
        if (m_mat.rows() == 0 || m_mat.cols() == 0) {
            m_f.Clear();
            return true;
        }
        return m_f.Factor(m_mat, analyze);
    }
    virtual bool SolveSystem() override {
        const int n = (int)m_rhs.size();
        m_sol.resize(n);
        if (n == 0)
            return true;
        if (!m_f.HaveFactor() || !m_f.Solve(m_rhs.data(), m_sol.data(), n)) {
            m_sol.setZero();
            return false;
        }
        return true;
    }
    virtual void PrintErrorMessage() override {
        std::cerr << "Apple Accelerate sparse " << (m_f.LDLT() ? "LDL^T" : m_f.IsQR() ? "QR" : "LU")
                  << " factorization failed (status " << m_f.Status() << ")" << std::endl;
    }

    AccelFactor m_f;
};

// OmpSparseFactor on one AccelFactor (the default direct solver)
class AccelerateFactor : public OmpSparseFactor {
  public:
    explicit AccelerateFactor(int kind) : m_f(kind) {}
    virtual bool Factor(const chrono::ChSparseMatrix& A, bool analyze) override { return m_f.Factor(A, analyze); }
    virtual bool Solve(const chrono::ChVectorDynamic<double>& b, chrono::ChVectorDynamic<double>& x) override {
        const int n = (int)b.size();
        x.resize(n);
        if (n == 0)
            return true;
        if (!m_f.HaveFactor() || !m_f.Solve(b.data(), x.data(), n)) {
            x.setZero();
            return false;
        }
        return true;
    }

  private:
    AccelFactor m_f;
};

}  // namespace

std::shared_ptr<chrono::ChDirectSolverLS> MakeAccelerateSolver(int kind) {
    return chrono_types::make_shared<ChSolverAccelerate>(kind);
}
std::unique_ptr<OmpSparseFactor> MakeAccelerateFactor(int kind) {
    return std::unique_ptr<OmpSparseFactor>(new AccelerateFactor(kind));
}
bool AccelerateHasLU() {
    return HaveLU();
}
#else
std::shared_ptr<chrono::ChDirectSolverLS> MakeAccelerateSolver(int) {
    return nullptr;
}
std::unique_ptr<OmpSparseFactor> MakeAccelerateFactor(int) {
    return nullptr;
}
bool AccelerateHasLU() {
    return false;
}
#endif

// =============================================================================
// PDE CPU matrix-engine kernels (Apple Accelerate AMX/SME or Intel oneMKL)
// =============================================================================

#if defined(__APPLE__) || defined(OMP_HAVE_PARDISOMKL)

namespace {

// Fast O(1) header/pointer sanity check for 0-based CSC input; full structural validation
// (monotonic col_ptr, strictly increasing in-bounds row_idx, lower triangle for symmetric modes)
// is performed once on the Rust side in `pde/accel.rs` to avoid scanning O(nnz) twice.
inline bool CheckCscHeader(int32_t n, const int64_t* col_ptr, const int32_t* row_idx, const double* vals,
                           int64_t& out_nnz) {
    if (n <= 0 || !col_ptr || col_ptr[0] != 0)
        return false;
    const int64_t nnz = col_ptr[n];
    if (nnz <= 0 || !row_idx || !vals)
        return false;
    out_nnz = nnz;
    return true;
}

}  // namespace

#endif

#ifdef __APPLE__

namespace {

struct OmpPdeAccelHandle {
    int32_t n = 0;
    bool sym_lower = false;
    std::vector<long> starts;
    std::vector<int> rows;
    std::vector<double> vals;
    SparseOpaqueSymbolicFactorization sym{};
    SparseOpaqueFactorization_Double num{};
    bool have_sym = false;
    bool have_num = false;

    ~OmpPdeAccelHandle() {
        if (have_num || have_sym) {
            std::lock_guard<std::mutex> lock(g_lu_symbolic);
            if (have_num) {
                SparseCleanup(num);
                have_num = false;
            }
            if (have_sym) {
                SparseCleanup(sym);
                have_sym = false;
            }
        }
    }
};

}  // namespace

extern "C" void omp_accel_sym_lock(void) {
    g_lu_symbolic.lock();
}

extern "C" void omp_accel_sym_unlock(void) {
    g_lu_symbolic.unlock();
}

extern "C" int omp_pde_matrix_backend(void) {
    return 1;
}

extern "C" void omp_set_blas_single_threaded(int single) {
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
    if (__builtin_available(macOS 15.0, *)) {
        BLASSetThreading(single ? BLAS_THREADING_SINGLE_THREADED : BLAS_THREADING_MULTI_THREADED);
    }
#else
    (void)single;
#endif
}

extern "C" void* omp_pde_sparse_factor(int32_t n, const int64_t* col_ptr, const int32_t* row_idx, const double* vals,
                                       int32_t kind, int32_t* out_actual_kind) {
    try {
        SparseFactorization_t ftype;
        bool sym_lower = false;
        int32_t actual = 0;
        switch (kind) {
            case 0:
                ftype = SparseFactorizationCholesky;
                sym_lower = true;
                actual = 0;
                break;
            case 1:
                ftype = SparseFactorizationLDLTTPP;
                sym_lower = true;
                actual = 1;
                break;
            case 2:
                if (HaveLU()) {
                    ftype = kLU;
                    actual = 2;
                } else {
                    ftype = SparseFactorizationQR;
                    actual = 3;
                }
                sym_lower = false;
                break;
            default:
                return nullptr;
        }

        int64_t nnz = 0;
        if (!CheckCscHeader(n, col_ptr, row_idx, vals, nnz))
            return nullptr;

        auto h = std::make_unique<OmpPdeAccelHandle>();
        h->n = n;
        h->sym_lower = sym_lower;
        h->starts.resize(static_cast<size_t>(n) + 1);
        for (int32_t j = 0; j <= n; ++j)
            h->starts[static_cast<size_t>(j)] = static_cast<long>(col_ptr[j]);
        h->rows.assign(row_idx, row_idx + nnz);
        h->vals.assign(vals, vals + nnz);

        SparseAttributes_t att{};
        att.kind = sym_lower ? SparseSymmetric : SparseOrdinary;
        att.triangle = SparseLowerTriangle;

        SparseMatrixStructure st{};
        st.rowCount = n;
        st.columnCount = n;
        st.columnStarts = h->starts.data();
        st.rowIndices = h->rows.data();
        st.attributes = att;
        st.blockSize = 1;

        SparseMatrix_Double A{};
        A.structure = st;
        A.data = h->vals.data();

        {
            std::lock_guard<std::mutex> lock(g_lu_symbolic);
            h->sym = SparseFactor(ftype, A.structure);
        }
        h->have_sym = (h->sym.status == SparseStatusOK);
        if (!h->have_sym)
            return nullptr;

        h->num = SparseFactor(h->sym, A);
        h->have_num = true;
        if (h->num.status != SparseStatusOK)
            return nullptr;

        if (out_actual_kind)
            *out_actual_kind = actual;
        return h.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" int omp_pde_sparse_refactor(void* handle, const double* vals, int nnz) {
    try {
        if (!handle || !vals || nnz <= 0)
            return -1;
        auto* h = static_cast<OmpPdeAccelHandle*>(handle);
        if (!h->have_sym || static_cast<size_t>(nnz) != h->vals.size())
            return -1;

        std::memcpy(h->vals.data(), vals, static_cast<size_t>(nnz) * sizeof(double));

        SparseAttributes_t att{};
        att.kind = h->sym_lower ? SparseSymmetric : SparseOrdinary;
        att.triangle = SparseLowerTriangle;

        SparseMatrixStructure st{};
        st.rowCount = h->n;
        st.columnCount = h->n;
        st.columnStarts = h->starts.data();
        st.rowIndices = h->rows.data();
        st.attributes = att;
        st.blockSize = 1;

        SparseMatrix_Double A{};
        A.structure = st;
        A.data = h->vals.data();

        // Numeric-only refactorization: reuses symbolic ordering and factor storage without
        // touching `g_lu_symbolic` or repeating CSC validation.
        if (h->have_num) {
            SparseRefactor(A, &h->num);
        } else {
            h->num = SparseFactor(h->sym, A);
            h->have_num = true;
        }
        if (h->num.status != SparseStatusOK) {
            {
                std::lock_guard<std::mutex> lock(g_lu_symbolic);
                SparseCleanup(h->num);
            }
            h->have_num = false;
            return -2;
        }
        return 0;
    } catch (...) {
        return -3;
    }
}

extern "C" int32_t omp_pde_sparse_solve(void* handle, int32_t n, int32_t nrhs, const double* rhs_col_major,
                                        double* sol_col_major) {
    try {
        if (!handle || n <= 0 || nrhs <= 0 || !rhs_col_major || !sol_col_major)
            return -1;
        auto* h = static_cast<OmpPdeAccelHandle*>(handle);
        if (n != h->n || !h->have_num)
            return -2;

        const size_t total = static_cast<size_t>(n) * static_cast<size_t>(nrhs);
        std::vector<double> b_copy(rhs_col_major, rhs_col_major + total);

        DenseMatrix_Double B{};
        B.rowCount = n;
        B.columnCount = nrhs;
        B.columnStride = n;
        B.attributes = SparseAttributes_t{};
        B.data = b_copy.data();

        DenseMatrix_Double X{};
        X.rowCount = n;
        X.columnCount = nrhs;
        X.columnStride = n;
        X.attributes = SparseAttributes_t{};
        X.data = sol_col_major;

        SparseSolve(h->num, B, X);
        return 0;
    } catch (...) {
        return -3;
    }
}

extern "C" void omp_pde_sparse_free(void* handle) {
    delete static_cast<OmpPdeAccelHandle*>(handle);
}

extern "C" int32_t omp_pde_dense_dgemm(int32_t m, int32_t n, int32_t k, double alpha, const double* a_col, int32_t lda,
                                       const double* b_col, int32_t ldb, double beta, double* c_col, int32_t ldc) {
    try {
        if (m < 0 || n < 0 || k < 0)
            return -1;
        if (m == 0 || n == 0)
            return 0;
        if (!c_col || lda < m || ldc < m || (k > 0 && (ldb < k || !a_col || !b_col)))
            return -1;
        if (k == 0) {
            for (int32_t j = 0; j < n; ++j) {
                double* col = c_col + static_cast<size_t>(j) * static_cast<size_t>(ldc);
                if (beta == 0.0) {
                    std::memset(col, 0, static_cast<size_t>(m) * sizeof(double));
                } else if (beta != 1.0) {
                    for (int32_t i = 0; i < m; ++i)
                        col[i] *= beta;
                }
            }
            return 0;
        }
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, n, k, alpha, a_col, lda, b_col, ldb, beta, c_col,
                    ldc);
        return 0;
    } catch (...) {
        return -3;
    }
}

extern "C" int32_t omp_pde_dense_solve(int32_t n, int32_t nrhs, double* a_col_inout, double* b_col_inout,
                                       int32_t spd) {
    try {
        if (n <= 0 || nrhs <= 0 || !a_col_inout || !b_col_inout)
            return -1;
        AccelLapackInt nn = static_cast<AccelLapackInt>(n);
        AccelLapackInt nnrhs = static_cast<AccelLapackInt>(nrhs);
        AccelLapackInt lda = nn;
        AccelLapackInt ldb = nn;
        AccelLapackInt info = 0;

        if (spd != 0) {
            const size_t mat_len = static_cast<size_t>(n) * static_cast<size_t>(n);
            std::vector<double> a_backup(a_col_inout, a_col_inout + mat_len);
            char uplo = 'L';
            dposv_(&uplo, &nn, &nnrhs, a_col_inout, &lda, b_col_inout, &ldb, &info);
            if (info == 0)
                return 0;
            std::memcpy(a_col_inout, a_backup.data(), mat_len * sizeof(double));
        }

        std::vector<AccelLapackInt> ipiv(static_cast<size_t>(n));
        info = 0;
        dgesv_(&nn, &nnrhs, a_col_inout, &lda, ipiv.data(), b_col_inout, &ldb, &info);
        return static_cast<int32_t>(info);
    } catch (...) {
        return -3;
    }
}

#elif defined(OMP_HAVE_PARDISOMKL)

#include <mkl.h>

namespace {

struct OmpPdeMklHandle {
    MKL_INT n = 0;
    MKL_INT mtype = 11;
    int64_t orig_nnz = 0;
    void* pt[64]{};
    MKL_INT iparm[64]{};
    std::vector<MKL_INT> ia;
    std::vector<MKL_INT> ja;
    std::vector<double> a;
    std::vector<MKL_INT> csc_to_csr;
    std::vector<MKL_INT> perm;
    bool initialized = false;
    std::mutex solve_mu;

    ~OmpPdeMklHandle() {
        if (initialized) {
            MKL_INT maxfct = 1, mnum = 1, phase = -1, nrhs = 0, msglvl = 0, error = 0;
            pardiso(pt, &maxfct, &mnum, &mtype, &phase, &n, nullptr, ia.data(), ja.data(), perm.data(), &nrhs, iparm,
                    &msglvl, nullptr, nullptr, &error);
            initialized = false;
        }
    }
};

}  // namespace

extern "C" int omp_pde_matrix_backend(void) {
    return 2;
}

extern "C" void omp_set_blas_single_threaded(int single) {
    // Limit MKL's thread-local pool to 1 when called from inside parallel outer loops (or restore default with 0).
    mkl_set_num_threads_local(single ? 1 : 0);
}

extern "C" void* omp_pde_sparse_factor(int32_t n, const int64_t* col_ptr, const int32_t* row_idx, const double* vals,
                                       int32_t kind, int32_t* out_actual_kind) {
    try {
        MKL_INT mtype = 11;
        bool sym = false;
        switch (kind) {
            case 0:
                mtype = 2;   // real symmetric positive definite
                sym = true;
                break;
            case 1:
                mtype = -2;  // real symmetric indefinite
                sym = true;
                break;
            case 2:
                mtype = 11;  // real unsymmetric
                sym = false;
                break;
            default:
                return nullptr;
        }

        int64_t nnz = 0;
        if (!CheckCscHeader(n, col_ptr, row_idx, vals, nnz))
            return nullptr;
        if (nnz > std::numeric_limits<MKL_INT>::max())
            return nullptr;

        auto h = std::make_unique<OmpPdeMklHandle>();
        h->n = static_cast<MKL_INT>(n);
        h->mtype = mtype;
        h->orig_nnz = nnz;
        h->perm.assign(static_cast<size_t>(n), 0);
        h->csc_to_csr.resize(static_cast<size_t>(nnz));

        if (sym) {
            // Lower-triangle CSC (row >= col, strictly sorted by row) of a symmetric matrix is
            // identically the upper-triangle CSR (col >= row, strictly sorted by col) expected by
            // MKL Pardiso. Pardiso requires an explicit diagonal entry (even 0.0) at the start of
            // every row for symmetric modes (mtype = 2 / -2), e.g. saddle-point blocks [M, B^T; B, 0].
            int64_t extra_diags = 0;
            for (int32_t j = 0; j < n; ++j) {
                const int64_t s = col_ptr[j];
                const int64_t e = col_ptr[j + 1];
                if (s == e || row_idx[s] > j)
                    ++extra_diags;
            }
            if (nnz + extra_diags > std::numeric_limits<MKL_INT>::max())
                return nullptr;
            const size_t total_nnz = static_cast<size_t>(nnz + extra_diags);
            h->ia.resize(static_cast<size_t>(n) + 1);
            h->ja.reserve(total_nnz);
            h->a.reserve(total_nnz);
            h->ia[0] = 0;
            for (int32_t j = 0; j < n; ++j) {
                const int64_t s = col_ptr[j];
                const int64_t e = col_ptr[j + 1];
                if (s == e || row_idx[s] > j) {
                    h->ja.push_back(static_cast<MKL_INT>(j));
                    h->a.push_back(0.0);
                }
                for (int64_t k = s; k < e; ++k) {
                    h->csc_to_csr[static_cast<size_t>(k)] = static_cast<MKL_INT>(h->a.size());
                    h->ja.push_back(static_cast<MKL_INT>(row_idx[k]));
                    h->a.push_back(vals[k]);
                }
                h->ia[static_cast<size_t>(j) + 1] = static_cast<MKL_INT>(h->ja.size());
            }
        } else {
            // Convert full CSC to CSR (columns in each row come out strictly sorted).
            h->ia.assign(static_cast<size_t>(n) + 1, 0);
            for (int64_t k = 0; k < nnz; ++k)
                h->ia[static_cast<size_t>(row_idx[k]) + 1] += 1;
            for (int32_t i = 0; i < n; ++i)
                h->ia[static_cast<size_t>(i) + 1] += h->ia[static_cast<size_t>(i)];
            std::vector<MKL_INT> next = h->ia;
            h->ja.resize(static_cast<size_t>(nnz));
            h->a.resize(static_cast<size_t>(nnz));
            for (int32_t j = 0; j < n; ++j) {
                for (int64_t k = col_ptr[j]; k < col_ptr[j + 1]; ++k) {
                    const int32_t r = row_idx[k];
                    const MKL_INT dst = next[static_cast<size_t>(r)]++;
                    h->csc_to_csr[static_cast<size_t>(k)] = dst;
                    h->ja[static_cast<size_t>(dst)] = static_cast<MKL_INT>(j);
                    h->a[static_cast<size_t>(dst)] = vals[k];
                }
            }
        }

        std::memset(h->pt, 0, sizeof(h->pt));
        std::memset(h->iparm, 0, sizeof(h->iparm));
        h->iparm[0] = 1;                         // non-default parameters
        h->iparm[1] = 2;                         // METIS fill-in reducing ordering
        h->iparm[5] = 0;                         // write solution into X, leave B unchanged
        h->iparm[7] = 2;                         // up to 2 steps of iterative refinement
        h->iparm[9] = (mtype == 2) ? 0 : 13;     // pivot perturbation 1e-13 for indefinite / unsymmetric
        h->iparm[10] = (mtype == 2) ? 0 : 1;     // scaling
        h->iparm[12] = (mtype == 2) ? 0 : 1;     // maximum weighted matching
        h->iparm[17] = -1;                       // suppress nnz reporting
        h->iparm[18] = -1;                       // suppress Mflops reporting
        h->iparm[20] = (mtype == -2) ? 1 : 0;    // 1x1 and 2x2 Bunch-Kaufman pivoting for sym indefinite
        h->iparm[26] = 0;                        // no matrix checker
        h->iparm[27] = 0;                        // double precision
        h->iparm[34] = 1;                        // 0-based C indexing
        h->iparm[36] = 0;                        // CSR format
        h->iparm[59] = 0;                        // in-core

        MKL_INT maxfct = 1, mnum = 1, phase = 12, nrhs = 0, msglvl = 0, error = 0;
        h->initialized = true;
        pardiso(h->pt, &maxfct, &mnum, &h->mtype, &phase, &h->n, h->a.data(), h->ia.data(), h->ja.data(),
                h->perm.data(), &nrhs, h->iparm, &msglvl, nullptr, nullptr, &error);
        if (error != 0)
            return nullptr;

        if (out_actual_kind)
            *out_actual_kind = kind;
        return h.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" int omp_pde_sparse_refactor(void* handle, const double* vals, int nnz) {
    try {
        if (!handle || !vals || nnz <= 0)
            return -1;
        auto* h = static_cast<OmpPdeMklHandle*>(handle);
        if (!h->initialized || static_cast<int64_t>(nnz) != h->orig_nnz)
            return -1;

        std::lock_guard<std::mutex> lock(h->solve_mu);
        for (size_t k = 0; k < static_cast<size_t>(nnz); ++k)
            h->a[static_cast<size_t>(h->csc_to_csr[k])] = vals[k];

        // Phase 22 performs numerical factorization only, reusing the symbolic analysis from phase 12
        // (phase 23 would additionally execute a solve requiring non-null B/X and nrhs >= 1).
        MKL_INT maxfct = 1, mnum = 1, phase = 22, nrhs = 0, msglvl = 0, error = 0;
        pardiso(h->pt, &maxfct, &mnum, &h->mtype, &phase, &h->n, h->a.data(), h->ia.data(), h->ja.data(),
                h->perm.data(), &nrhs, h->iparm, &msglvl, nullptr, nullptr, &error);
        return static_cast<int>(error);
    } catch (...) {
        return -3;
    }
}

extern "C" int32_t omp_pde_sparse_solve(void* handle, int32_t n, int32_t nrhs, const double* rhs_col_major,
                                        double* sol_col_major) {
    try {
        if (!handle || n <= 0 || nrhs <= 0 || !rhs_col_major || !sol_col_major)
            return -1;
        auto* h = static_cast<OmpPdeMklHandle*>(handle);
        if (static_cast<MKL_INT>(n) != h->n)
            return -2;

        const size_t total = static_cast<size_t>(n) * static_cast<size_t>(nrhs);
        std::vector<double> b_copy(rhs_col_major, rhs_col_major + total);

        std::lock_guard<std::mutex> lock(h->solve_mu);
        MKL_INT maxfct = 1, mnum = 1, phase = 33, nrhs_mkl = static_cast<MKL_INT>(nrhs), msglvl = 0, error = 0;
        pardiso(h->pt, &maxfct, &mnum, &h->mtype, &phase, &h->n, h->a.data(), h->ia.data(), h->ja.data(),
                h->perm.data(), &nrhs_mkl, h->iparm, &msglvl, b_copy.data(), sol_col_major, &error);
        return static_cast<int32_t>(error);
    } catch (...) {
        return -3;
    }
}

extern "C" void omp_pde_sparse_free(void* handle) {
    delete static_cast<OmpPdeMklHandle*>(handle);
}

extern "C" int32_t omp_pde_dense_dgemm(int32_t m, int32_t n, int32_t k, double alpha, const double* a_col, int32_t lda,
                                       const double* b_col, int32_t ldb, double beta, double* c_col, int32_t ldc) {
    try {
        if (m < 0 || n < 0 || k < 0)
            return -1;
        if (m == 0 || n == 0)
            return 0;
        if (!c_col || lda < m || ldc < m || (k > 0 && (ldb < k || !a_col || !b_col)))
            return -1;
        if (k == 0) {
            for (int32_t j = 0; j < n; ++j) {
                double* col = c_col + static_cast<size_t>(j) * static_cast<size_t>(ldc);
                if (beta == 0.0) {
                    std::memset(col, 0, static_cast<size_t>(m) * sizeof(double));
                } else if (beta != 1.0) {
                    for (int32_t i = 0; i < m; ++i)
                        col[i] *= beta;
                }
            }
            return 0;
        }
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, static_cast<MKL_INT>(m), static_cast<MKL_INT>(n),
                    static_cast<MKL_INT>(k), alpha, a_col, static_cast<MKL_INT>(lda), b_col, static_cast<MKL_INT>(ldb),
                    beta, c_col, static_cast<MKL_INT>(ldc));
        return 0;
    } catch (...) {
        return -3;
    }
}

extern "C" int32_t omp_pde_dense_solve(int32_t n, int32_t nrhs, double* a_col_inout, double* b_col_inout,
                                       int32_t spd) {
    try {
        if (n <= 0 || nrhs <= 0 || !a_col_inout || !b_col_inout)
            return -1;
        const lapack_int nn = static_cast<lapack_int>(n);
        const lapack_int nnrhs = static_cast<lapack_int>(nrhs);
        if (spd != 0) {
            const size_t mat_len = static_cast<size_t>(n) * static_cast<size_t>(n);
            std::vector<double> a_backup(a_col_inout, a_col_inout + mat_len);
            const lapack_int info = LAPACKE_dposv(LAPACK_COL_MAJOR, 'L', nn, nnrhs, a_col_inout, nn, b_col_inout, nn);
            if (info == 0)
                return 0;
            std::memcpy(a_col_inout, a_backup.data(), mat_len * sizeof(double));
        }
        std::vector<lapack_int> ipiv(static_cast<size_t>(n));
        const lapack_int info = LAPACKE_dgesv(LAPACK_COL_MAJOR, nn, nnrhs, a_col_inout, nn, ipiv.data(), b_col_inout, nn);
        return static_cast<int32_t>(info);
    } catch (...) {
        return -3;
    }
}

#else

extern "C" int omp_pde_matrix_backend(void) {
    return 0;
}

extern "C" void omp_set_blas_single_threaded(int /*single*/) {}

extern "C" void* omp_pde_sparse_factor(int32_t, const int64_t*, const int32_t*, const double*, int32_t, int32_t*) {
    return nullptr;
}

extern "C" int omp_pde_sparse_refactor(void*, const double*, int) {
    return -1;
}

extern "C" int32_t omp_pde_sparse_solve(void*, int32_t, int32_t, const double*, double*) {
    return -1;
}

extern "C" void omp_pde_sparse_free(void*) {}

extern "C" int32_t omp_pde_dense_dgemm(int32_t, int32_t, int32_t, double, const double*, int32_t, const double*,
                                       int32_t, double, double*, int32_t) {
    return -1;
}

extern "C" int32_t omp_pde_dense_solve(int32_t, int32_t, double*, double*, int32_t) {
    return -1;
}

#endif
