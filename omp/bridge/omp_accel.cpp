// Sparse direct solver on Apple's Accelerate framework (Sparse Solvers library): a Chrono
// ChDirectSolverLS that factorizes the system matrix with Accelerate's multithreaded sparse QR, its
// sparse LU (macOS 15.5 and later), or, for symmetric matrices, its supernodal LDL^T (threshold partial
// pivoting, so that indefinite saddle-point matrices [H Cq^T; Cq 0] factorize). Used in place of Intel
// oneMKL Pardiso, which does not exist for Apple Silicon.
#include "omp_internal.h"

#ifdef __APPLE__
#include "chrono/solver/ChDirectSolverLS.h"

#include <Accelerate/Accelerate.h>

#include <mutex>
#include <vector>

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
        if (m_ldlt)
            m_csc = M.triangularView<Eigen::Lower>();
        else
            m_csc = M;  // Eigen: row-major -> column-major
        m_csc.makeCompressed();
        m_starts.assign(m_csc.outerIndexPtr(), m_csc.outerIndexPtr() + m_csc.cols() + 1);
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
        if (analyze || !m_have_sym || m_nnz != (long)m_csc.nonZeros() || m_n != (long)m_csc.rows()) {
            Release();
            if (m_type == kLU && m_type != SparseFactorizationQR) {
                std::lock_guard<std::mutex> lock(g_lu_symbolic);
                m_sym = SparseFactor(m_type, A.structure);
            } else {
                m_sym = SparseFactor(m_type, A.structure);
            }
            m_have_sym = m_sym.status == SparseStatusOK;
            m_nnz = (long)m_csc.nonZeros();
            m_n = (long)m_csc.rows();
            if (!m_have_sym)
                return false;
        }
        if (m_have_num) {
            SparseRefactor(A, &m_num);
        } else {
            m_num = SparseFactor(m_sym, A);
            m_have_num = true;
        }
        m_status = m_num.status;
        if (m_status != SparseStatusOK) {
            SparseCleanup(m_num);  // a failed factorization is not refactorized
            m_have_num = false;
            return false;
        }
        return true;
    }

    // x = A⁻¹ b (b is copied: Accelerate takes non-const arrays)
    void Solve(const double* b, double* x, int n) {
        m_b.assign(b, b + n);
        DenseVector_Double bb{n, m_b.data()};
        DenseVector_Double xx{n, x};
        SparseSolve(m_num, bb, xx);
    }

    bool LDLT() const { return m_ldlt; }
    bool IsQR() const { return m_type == SparseFactorizationQR; }
    int Status() const { return (int)m_status; }

  private:
    void Release() {
        if (m_have_num) {
            SparseCleanup(m_num);
            m_have_num = false;
        }
        if (m_have_sym) {
            SparseCleanup(m_sym);
            m_have_sym = false;
        }
    }

    bool m_ldlt;
    SparseFactorization_t m_type;
    Eigen::SparseMatrix<double, Eigen::ColMajor, int> m_csc;
    std::vector<long> m_starts;
    std::vector<double> m_b;
    SparseOpaqueSymbolicFactorization m_sym{};
    SparseOpaqueFactorization_Double m_num{};
    bool m_have_sym = false, m_have_num = false;
    long m_nnz = -1, m_n = -1;
    SparseStatus_t m_status = SparseStatusOK;
};

// Chrono direct solver on one AccelFactor (the Pardiso choice on macOS)
class ChSolverAccelerate : public chrono::ChDirectSolverLS {
  public:
    explicit ChSolverAccelerate(int kind) : m_f(kind) {}
    virtual Type GetType() const override { return Type::CUSTOM; }

  private:
    virtual bool FactorizeMatrix(bool analyze) override { return m_f.Factor(m_mat, analyze); }
    virtual bool SolveSystem() override {
        m_sol.resize(m_rhs.size());
        m_f.Solve(m_rhs.data(), m_sol.data(), (int)m_rhs.size());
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
        x.resize(b.size());
        m_f.Solve(b.data(), x.data(), (int)b.size());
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
