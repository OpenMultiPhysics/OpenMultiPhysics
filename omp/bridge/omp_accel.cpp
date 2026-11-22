// Sparse direct solver on Apple's Accelerate framework (Sparse Solvers library): a Chrono
// ChDirectSolverLS that factorizes the system matrix with Accelerate's multithreaded sparse QR.
// Used in place of Intel oneMKL Pardiso, which does not exist for Apple Silicon.
#include "omp_internal.h"

#ifdef __APPLE__
#include "chrono/solver/ChDirectSolverLS.h"

#include <Accelerate/Accelerate.h>

#include <vector>

namespace {

class ChSolverAccelerate : public chrono::ChDirectSolverLS {
  public:
    ChSolverAccelerate() {}
    ~ChSolverAccelerate() override { Release(); }
    virtual Type GetType() const override { return Type::CUSTOM; }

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

    // CSC copy of the row-major Chrono matrix
    void ToCSC() {
        m_csc = m_mat;  // Eigen: row-major -> column-major
        m_csc.makeCompressed();
        m_starts.assign(m_csc.outerIndexPtr(), m_csc.outerIndexPtr() + m_csc.cols() + 1);
    }

    SparseMatrix_Double Matrix() {
        SparseAttributes_t att{};
        att.kind = SparseOrdinary;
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
        return A;
    }

    virtual bool FactorizeMatrix(bool analyze) override {
        ToCSC();
        SparseMatrix_Double A = Matrix();
        if (analyze || !m_have_sym || m_nnz != (long)m_csc.nonZeros() || m_n != (long)m_csc.rows()) {
            Release();
            m_sym = SparseFactor(SparseFactorizationQR, A.structure);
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
        return m_status == SparseStatusOK;
    }

    virtual bool SolveSystem() override {
        DenseVector_Double b{(int)m_rhs.size(), m_rhs.data()};
        DenseVector_Double x{(int)m_sol.size(), m_sol.data()};
        SparseSolve(m_num, b, x);
        return true;
    }

    virtual void PrintErrorMessage() override {
        std::cerr << "Apple Accelerate sparse QR factorization failed (status " << (int)m_status << ")" << std::endl;
    }

    Eigen::SparseMatrix<double, Eigen::ColMajor, int> m_csc;
    std::vector<long> m_starts;
    SparseOpaqueSymbolicFactorization m_sym{};
    SparseOpaqueFactorization_Double m_num{};
    bool m_have_sym = false, m_have_num = false;
    long m_nnz = -1, m_n = -1;
    SparseStatus_t m_status = SparseStatusOK;
};

}  // namespace

std::shared_ptr<chrono::ChDirectSolverLS> MakeAccelerateSolver() {
    return chrono_types::make_shared<ChSolverAccelerate>();
}
#else
std::shared_ptr<chrono::ChDirectSolverLS> MakeAccelerateSolver() {
    return nullptr;
}
#endif
